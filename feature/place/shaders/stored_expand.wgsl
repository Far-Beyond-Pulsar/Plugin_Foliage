//!use helio_foliage_stored
//!use helio_foliage_stored_visible
//!use mesh_draw_rows
//!use mesh_impostor_ready
//!use helio_foliage_stored_layers
//!use helio_foliage_wind
//!use helio_foliage_stored_sway

// Stored foliage as impostor instances. Reads the plants the cull listed
// (`stored_cull.wgsl`) whose class has CLASS_FAR, finds the atlas slot of each
// plant's type, and writes for the impostor G-buffer drawer what it draws from
// (`helio_mesh_api::ImpostorSources`): per depth band and slot, a run of `GpuInstanceData`
// rows and one indirect draw. A lane a listed plant, never a workgroup looping over a
// mesh's instances (the drawer's own cull, `impostor_cull.wgsl`, does that).
//
//   cs_args     one lane   the list's length -> the dispatch of the next stages
//   cs_measure  a lane a plant -> plants a depth bin; with thinning on, a size octave too
//   cs_policy   one lane   -> the draw band of each depth bin; the share of each octave kept
//   cs_count    a lane a plant -> plants an entry (a band and a slot), by workgroup then global
//   cs_layout   a workgroup scan -> each entry's first row and room, nearest band first
//   cs_list     a lane a plant -> rows, visible, the entry's count
//   cs_finish   a lane an entry -> the draws' instance counts, clamped
//
// An entry is a depth band's draw of one atlas slot; the drawer issues the bands nearest first,
// so the depth test rejects the proxies behind what a nearer band already covered. The bands
// are quantiles of this frame's far plants by distance (the cull stamps each plant with a fine
// depth bin, `cs_measure` counts them, `cs_policy` cuts the cumulative count into equal
// bands), so a view from a walk among trees and a view over a forest 4 km below split their
// plants alike; fixed distances would put the whole of the second view in one band. Rows are laid
// out band by band, so when the frame holds more plants than rows it is the farthest band that
// loses them, never a whole atlas slot; the loss is counted in `work[W_OVERFLOW]`. With
// thinning on, plants past the rows are instead thinned smallest first: a plant is kept when its
// rank (a hash of its index, the same every frame) is under its octave's share, and a survivor
// is enlarged by the inverse root of the share so the octave keeps its coverage.
//
// A plant with no atlas resident (its type's key is not in `impostor_ready`) draws nothing here.

struct ExpandUniforms {
    // Entries the visible list holds.
    visible_capacity: u32,
    // Rows of `out_instances`, and of `out_visible`.
    instance_capacity: u32,
    // Slots a band's draw table holds (also the stride of its bands).
    slot_count: u32,
    // Bands in use (`helio_mesh_api::IMPOSTOR_MAX_BANDS` at most).
    band_count: u32,
    // Bit 0: thin the smallest plants when the rows are not enough. Bit 1: cut the depth bands by the
    // plants' width on screen instead of their count (`foliage.impostor_band_balance`).
    thin: u32,
    // The word of `work` where the tables start: the size histogram, the shares, the depth bin
    // histogram, the band of each depth bin.
    tail_word: u32,
    // Thinning by size (`foliage.thin_size`, 0: off): the cull already dropped the plants (they
    // are not listed); here the survivors of a far plant are drawn wider by the inverse root of its octave's share.
    thin_pixels: f32,
    // The far rectangle (`impostors.far_quad_distance`): bits 0..7 the bands drawn as boxes (0: all
    // bands are), bits 8..15 the first depth bin drawn as a rectangle.
    far_split: u32,
    // The frame's world origin: rows are frame-relative like every other drawer's.
    origin: vec4<f32>,
    // The wind clock of the plants' lean (`stored_lean`): t, the previous frame's, the setting's
    // strength (0: nothing leans), unused.
    sway: vec4<f32>,
}

@group(0) @binding(0) var<uniform> expand: ExpandUniforms;
@group(0) @binding(1) var<storage, read> visible: array<StoredVisible>;
@group(0) @binding(2) var<storage, read> counters: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(4) var<storage, read> cells: array<StoredCell>;
@group(0) @binding(5) var<storage, read> types: array<StoredType>;
@group(0) @binding(6) var<storage, read> type_handles: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> type_atlas: array<StoredTypeAtlas>;
@group(0) @binding(8) var<storage, read> ready: array<ImpostorReady>;
// The stages' words (the W_* below): the next dispatch, counters, per entry
// [plants, first row, room, 0], then the size histogram and the shares.
@group(0) @binding(9) var<storage, read_write> work: array<atomic<u32>>;
// Four words an entry (`DrawIndirectArgs`): vertex count, instance count, first
// vertex, first instance.
@group(0) @binding(10) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> out_instances: array<GpuInstanceData>;
@group(0) @binding(12) var<storage, read_write> out_visible: array<u32>;
// The level's wind (the foliage placement's resolved row) and the layers' flags.
@group(0) @binding(13) var<storage, read> level_wind: Wind;
@group(0) @binding(14) var<storage, read> layer_flags: array<u32>;
@group(0) @binding(15) var<storage, read> layer_flag_handles: array<vec2<u32>>;

const WG_SIZE: u32 = 64u;
// Workgroups a dispatch has along x (`maxComputeWorkgroupsPerDimension`'s floor).
const DISPATCH_X: u32 = 65535u;
const NO_SLOT: u32 = 0xffffffffu;
// A box's twelve triangles (`impostor_cull.wgsl`'s `PROXY_VERTICES`).
const PROXY_VERTICES: u32 = 36u;
// The far proxy's two triangles (`helio_mesh_api::IMPOSTOR_FAR_VERTICES`).
const FAR_VERTICES: u32 = 6u;

// `work`'s words.
const W_DISPATCH: u32 = 0u;
const W_THINNED: u32 = 3u;
const W_OVERFLOW: u32 = 4u;
const W_LISTED: u32 = 5u;
const W_NO_ATLAS: u32 = 6u;
// Far plants with an atlas, before thinning.
const W_DEMAND: u32 = 7u;
const W_ENTRIES: u32 = 8u;

// The tail's tables, from `tail_word`: OCTAVES words of size histogram, OCTAVES of shares, then
// STORED_DEPTH_BINS of depth bin histogram and as many of the draw band each bin is cut into.
const T_SHARES: u32 = 16u;
const T_BIN_HIST: u32 = 32u;
const T_BIN_BAND: u32 = 32u + 64u;

// Size octaves, and what a share is: 16.16 fixed point, 65536 keeps every plant.
const OCTAVES: u32 = 16u;
const SHARE_ONE: u32 = 65536u;
// No octave is thinned past a quarter kept: a survivor is at most twice as wide.
const SHARE_MIN: f32 = 0.25;


// The first slots of every band are counted in workgroup memory, the rest in `work` directly.
const FAST_ENTRIES: u32 = 2048u;
const SCAN_LANES: u32 = 256u;

var<workgroup> wg_counts: array<atomic<u32>, FAST_ENTRIES>;
var<workgroup> wg_base: array<u32, FAST_ENTRIES>;
var<workgroup> wg_hist: array<atomic<u32>, OCTAVES>;
var<workgroup> wg_bins: array<atomic<u32>, STORED_DEPTH_BINS>;
var<workgroup> wg_side: atomic<u32>;
var<workgroup> wg_scan: array<u32, SCAN_LANES>;

fn entry_word(entry: u32, word: u32) -> u32 {
    return W_ENTRIES + entry * 4u + word;
}

fn entries() -> u32 {
    return expand.band_count * expand.slot_count;
}

// The entry of a plant: the draw band its depth bin was cut into this frame, and its slot.
fn entry_of_plant(v: StoredVisible, slot: u32) -> u32 {
    let band = min(atomicLoad(&work[expand.tail_word + T_BIN_BAND + stored_depth_bin(v)]), expand.band_count - 1u);
    return band * expand.slot_count + slot;
}

// Slots of each band the workgroup counters cover: the table is shared out over the bands in use.
fn fast_slots() -> u32 {
    return FAST_ENTRIES / expand.band_count;
}

// The workgroup counter of an entry, or FAST_ENTRIES past the first slots.
fn fast_index(entry: u32) -> u32 {
    let band = entry / expand.slot_count;
    let slot = entry % expand.slot_count;
    let fast = fast_slots();
    return select(FAST_ENTRIES, band * fast + slot, slot < fast);
}

// Never called for a counter no entry has: those stay at zero.
fn entry_of_fast(index: u32) -> u32 {
    let fast = fast_slots();
    return (index / fast) * expand.slot_count + index % fast;
}

// Plants the list holds, whatever the cull counted past its capacity.
fn listed() -> u32 {
    return min(counters[C_VISIBLE], min(expand.visible_capacity, arrayLength(&visible)));
}

// Index of the key in `ready`, or NO_SLOT. Rows are sorted ascending.
fn find_ready(key: vec4<u32>) -> u32 {
    let n = arrayLength(&ready);
    var low = 0u;
    var high = n;
    loop {
        if low >= high { break; }
        let mid = low + (high - low) / 2u;
        if content_less(ready[mid].key, key) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    if low < n && all(ready[low].key == key) {
        return low;
    }
    return NO_SLOT;
}

// The atlas slot a listed plant draws from as an impostor: NO_SLOT when it is
// not drawn that way (near only) or its type has no resident atlas.
fn far_slot(v: StoredVisible) -> u32 {
    if ((v.kind_class >> 16u) & CLASS_FAR) == 0u || v.layer >= arrayLength(&type_handles) {
        return NO_SLOT;
    }
    let handle = type_handles[v.layer];
    let kind = v.kind_class & 0xffffu;
    if kind >= handle.y || handle.x + kind >= arrayLength(&type_atlas) {
        return NO_SLOT;
    }
    let key = type_atlas[handle.x + kind].key;
    if all(key == vec4<u32>(0u)) {
        return NO_SLOT;
    }
    let found = find_ready(key);
    if found == NO_SLOT || ready[found].slot >= expand.slot_count {
        return NO_SLOT;
    }
    return ready[found].slot;
}

// The index in the list of the plant this lane takes (past the list: none).
fn entry_index(workgroup: vec3<u32>, lane: u32) -> u32 {
    return (workgroup.y * DISPATCH_X + workgroup.x) * WG_SIZE + lane;
}


fn share_of(v: StoredVisible) -> u32 {
    return atomicLoad(&work[expand.tail_word + T_SHARES + stored_octave(v)]);
}

fn kept(v: StoredVisible) -> bool {
    let share = share_of(v);
    return share >= SHARE_ONE || stored_rank(v.instance) < share;
}

// How much wider than it is a kept plant draws, so that its octave keeps its coverage.
fn boost_of(v: StoredVisible) -> f32 {
    var share = f32(share_of(v)) / f32(SHARE_ONE);
    // What the cull thinned by size (far-only plants; a plant that is also near is never thinned there).
    if ((v.kind_class >> 16u) & CLASS_NEAR) == 0u {
        share *= stored_size_share(stored_octave(v), expand.thin_pixels);
    }
    if share >= 1.0 {
        return 1.0;
    }
    return inverseSqrt(max(share, 1e-4));
}

// A plant as the impostor drawer reads an instance: placed like its record, `boost` times
// wider, leaned in the wind as its geometry is (`stored_lean`), the normal matrix the inverse
// transpose, the bounding sphere the cull's (`stored_sphere`, upright: it keys the dissolve), the
// previous transform the previous frame's lean.
fn instance_of(v: StoredVisible, row: u32, boost: f32) -> GpuInstanceData {
    let record = instances[v.instance];
    let cell = cells[v.cell];
    let info = types[type_handles[v.layer].x + stored_kind(record)];
    let rooted = stored_position(record, cell, cell.edge);
    let position = rooted - expand.origin.xyz;
    var upright = stored_model(record, position);
    let scale = stored_scale(record) * boost;
    upright[0] = vec4<f32>(upright[0].xyz * boost, 0.0);
    upright[1] = vec4<f32>(upright[1].xyz * boost, 0.0);
    upright[2] = vec4<f32>(upright[2].xyz * boost, 0.0);
    let inverse = 1.0 / max(scale * scale, 1e-12);
    // A layer of virtual geometry draws its near plants as Clades, which do not lean yet: neither does
    // its impostor, so the two stay together.
    var lean = StoredLean(vec2<f32>(0.0), vec2<f32>(0.0));
    if !stored_layer_draws_vg(v.layer) {
        lean = stored_lean(level_wind, rooted, expand.sway);
    }
    let model = stored_lean_model(upright, lean.now);
    return GpuInstanceData(
        model,
        vec4<f32>(stored_lean_normal(upright[0].xyz * inverse, lean.now), 0.0),
        vec4<f32>(stored_lean_normal(upright[1].xyz * inverse, lean.now), 0.0),
        vec4<f32>(stored_lean_normal(upright[2].xyz * inverse, lean.now), 0.0),
        stored_sphere(position, scale, info.radius, info.height),
        stored_lean_model(upright, lean.prev),
        // The tint seed of the plant (the record's variant; 0 is untinted): `impostor_tree_tint`.
        stored_variant(record),
        0u,
        // A plant listed far only is drawn by nothing else, however wide it is (past the Clade budget, its
        // geometry not resident): the switch's dissolve band takes no pixel of it.
        INSTANCE_FLAG_IMPOSTOR | INSTANCE_FLAG_IMPOSTOR_READY | INSTANCE_FLAG_RECEIVES_SHADOW
            | select(0u, INSTANCE_FLAG_TINT_SEED, stored_variant(record) != 0u)
            | select(0u, INSTANCE_FLAG_IMPOSTOR_ALONE, ((v.kind_class >> 16u) & CLASS_NEAR) == 0u),
        row,
    );
}

@compute @workgroup_size(1)
fn cs_args() {
    let groups = (listed() + WG_SIZE - 1u) / WG_SIZE;
    atomicStore(&work[W_DISPATCH], min(groups, DISPATCH_X));
    atomicStore(&work[W_DISPATCH + 1u], max((groups + DISPATCH_X - 1u) / DISPATCH_X, 1u));
    atomicStore(&work[W_DISPATCH + 2u], 1u);
}

// The far plants' depth bins, always; with thinning on, also the far plants with an atlas by size
// octave.
@compute @workgroup_size(64)
fn cs_measure(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    atomicStore(&wg_bins[lane], 0u);
    if lane < OCTAVES {
        atomicStore(&wg_hist[lane], 0u);
    }
    if lane == 0u {
        atomicStore(&wg_side, 0u);
    }
    workgroupBarrier();
    let entry = entry_index(workgroup, lane);
    if entry < listed() {
        let v = visible[entry];
        if ((v.kind_class >> 16u) & CLASS_FAR) != 0u {
            // A plant weighs its width octave when the bands are balanced by screen size: big near plants
            // get finer bands, so they are ordered among themselves. The cap keeps the sum in 32 bits.
            let weight = select(1u, 1u << min(stored_octave(v), 9u), (expand.thin & 2u) != 0u);
            atomicAdd(&wg_bins[stored_depth_bin(v)], weight);
            if (expand.thin & 1u) != 0u && far_slot(v) != NO_SLOT {
                atomicAdd(&wg_hist[stored_octave(v)], 1u);
                atomicAdd(&wg_side, 1u);
            }
        }
    }
    workgroupBarrier();
    let bin = atomicLoad(&wg_bins[lane]);
    if bin != 0u {
        atomicAdd(&work[expand.tail_word + T_BIN_HIST + lane], bin);
    }
    if lane < OCTAVES {
        let n = atomicLoad(&wg_hist[lane]);
        if n != 0u {
            atomicAdd(&work[expand.tail_word + lane], n);
        }
    }
    if lane == 0u {
        let n = atomicLoad(&wg_side);
        if n != 0u {
            atomicAdd(&work[W_DEMAND], n);
        }
    }
}

// One lane: the draw band of each depth bin, cutting the far plants by distance into
// `band_count` bands of as many plants each as the bins allow (a bin goes whole into the band
// its middle falls in); then the share of each size octave kept. Every plant when thinning is off
// or the rows are enough; else the smallest octaves give up plants, none keeping less than
// SHARE_MIN, until the rows are enough.
@compute @workgroup_size(1)
fn cs_policy() {
    // With a far rectangle the near bins (boxes) and the far bins (rectangles) are cut apart: the
    // first `near_bands` bands hold the near ones, the rest the far ones.
    let near_bands = expand.far_split & 0xffu;
    let far_bin = (expand.far_split >> 8u) & 0xffu;
    var total_near = 0u;
    var total_far = 0u;
    for (var bin = 0u; bin < STORED_DEPTH_BINS; bin++) {
        let n = atomicLoad(&work[expand.tail_word + T_BIN_HIST + bin]);
        if near_bands != 0u && bin < far_bin {
            total_near += n;
        } else {
            total_far += n;
        }
    }
    var before_near = 0u;
    var before_far = 0u;
    for (var bin = 0u; bin < STORED_DEPTH_BINS; bin++) {
        let n = atomicLoad(&work[expand.tail_word + T_BIN_HIST + bin]);
        var band = 0u;
        if near_bands != 0u && bin < far_bin {
            let middle = f32(before_near) + 0.5 * f32(n);
            band = min(u32(middle * f32(near_bands) / max(f32(total_near), 1.0)), near_bands - 1u);
            before_near += n;
        } else {
            let middle = f32(before_far) + 0.5 * f32(n);
            band = near_bands + u32(middle * f32(expand.band_count - near_bands) / max(f32(total_far), 1.0));
            before_far += n;
        }
        atomicStore(&work[expand.tail_word + T_BIN_BAND + bin], min(band, expand.band_count - 1u));
    }
    var excess = 0u;
    let demand = atomicLoad(&work[W_DEMAND]);
    if (expand.thin & 1u) != 0u && demand > expand.instance_capacity {
        excess = demand - expand.instance_capacity;
    }
    for (var octave = 0u; octave < OCTAVES; octave++) {
        let n = atomicLoad(&work[expand.tail_word + octave]);
        var share = SHARE_ONE;
        if excess != 0u && n != 0u {
            let take = min(excess, u32(f32(n) * (1.0 - SHARE_MIN)));
            share = u32(f32(n - take) / f32(n) * f32(SHARE_ONE));
            excess -= take;
        }
        atomicStore(&work[expand.tail_word + T_SHARES + octave], share);
    }
}

@compute @workgroup_size(64)
fn cs_count(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    for (var i = lane; i < FAST_ENTRIES; i += WG_SIZE) {
        atomicStore(&wg_counts[i], 0u);
    }
    if lane == 0u {
        atomicStore(&wg_side, 0u);
    }
    workgroupBarrier();
    let index = entry_index(workgroup, lane);
    if index < listed() {
        let v = visible[index];
        let slot = far_slot(v);
        if slot == NO_SLOT {
            if ((v.kind_class >> 16u) & CLASS_FAR) != 0u {
                atomicAdd(&work[W_NO_ATLAS], 1u);
            }
        } else if !kept(v) {
            atomicAdd(&wg_side, 1u);
        } else {
            let entry = entry_of_plant(v, slot);
            let fast = fast_index(entry);
            if fast < FAST_ENTRIES {
                atomicAdd(&wg_counts[fast], 1u);
            } else {
                atomicAdd(&work[entry_word(entry, 0u)], 1u);
            }
        }
    }
    workgroupBarrier();
    for (var i = lane; i < FAST_ENTRIES; i += WG_SIZE) {
        let n = atomicLoad(&wg_counts[i]);
        if n != 0u {
            atomicAdd(&work[entry_word(entry_of_fast(i), 0u)], n);
        }
    }
    if lane == 0u {
        let n = atomicLoad(&wg_side);
        if n != 0u {
            atomicAdd(&work[W_THINNED], n);
        }
    }
}

// One workgroup: lays the entries' runs end to end, band by band, as many rows as there is room
// for, and starts each entry's draw empty. Each lane takes a stretch of entries; a scan over the
// stretches' totals gives each its first row.
@compute @workgroup_size(256)
fn cs_layout(@builtin(local_invocation_index) lane: u32) {
    let total = entries();
    let per = (total + SCAN_LANES - 1u) / SCAN_LANES;
    let begin = min(lane * per, total);
    let end = min(begin + per, total);
    var sum = 0u;
    for (var entry = begin; entry < end; entry++) {
        sum += atomicLoad(&work[entry_word(entry, 0u)]);
    }
    wg_scan[lane] = sum;
    workgroupBarrier();
    for (var offset = 1u; offset < SCAN_LANES; offset <<= 1u) {
        var add = 0u;
        if lane >= offset {
            add = wg_scan[lane - offset];
        }
        workgroupBarrier();
        wg_scan[lane] += add;
        workgroupBarrier();
    }
    var before = wg_scan[lane] - sum;
    var lost = 0u;
    let capacity = expand.instance_capacity;
    for (var entry = begin; entry < end; entry++) {
        let count = atomicLoad(&work[entry_word(entry, 0u)]);
        let first = min(before, capacity);
        let room = min(count, capacity - first);
        atomicStore(&work[entry_word(entry, 1u)], first);
        atomicStore(&work[entry_word(entry, 2u)], room);
        let far = (expand.far_split & 0xffu) != 0u && entry / expand.slot_count >= (expand.far_split & 0xffu);
        atomicStore(&args[entry * 4u], select(PROXY_VERTICES, FAR_VERTICES, far));
        atomicStore(&args[entry * 4u + 1u], 0u);
        atomicStore(&args[entry * 4u + 2u], 0u);
        atomicStore(&args[entry * 4u + 3u], first);
        lost += count - room;
        before += count;
    }
    if lost != 0u {
        atomicAdd(&work[W_OVERFLOW], lost);
    }
    if lane == SCAN_LANES - 1u {
        atomicStore(&work[W_LISTED], min(wg_scan[lane], capacity));
    }
}

@compute @workgroup_size(64)
fn cs_list(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    for (var i = lane; i < FAST_ENTRIES; i += WG_SIZE) {
        atomicStore(&wg_counts[i], 0u);
    }
    workgroupBarrier();
    let index = entry_index(workgroup, lane);
    var entry = NO_SLOT;
    var rank = 0u;
    var v: StoredVisible;
    if index < listed() {
        v = visible[index];
        let slot = far_slot(v);
        if slot != NO_SLOT && kept(v) {
            entry = entry_of_plant(v, slot);
            let fast = fast_index(entry);
            if fast < FAST_ENTRIES {
                rank = atomicAdd(&wg_counts[fast], 1u);
            } else {
                rank = atomicAdd(&args[entry * 4u + 1u], 1u);
            }
        }
    }
    workgroupBarrier();
    // This workgroup's run of each entry, reserved in the entry's draw with one add.
    for (var i = lane; i < FAST_ENTRIES; i += WG_SIZE) {
        let n = atomicLoad(&wg_counts[i]);
        if n != 0u {
            wg_base[i] = atomicAdd(&args[entry_of_fast(i) * 4u + 1u], n);
        }
    }
    workgroupBarrier();
    if entry == NO_SLOT {
        return;
    }
    let fast = fast_index(entry);
    var taken = rank;
    if fast < FAST_ENTRIES {
        taken = wg_base[fast] + rank;
    }
    if taken >= atomicLoad(&work[entry_word(entry, 2u)]) {
        return;
    }
    let row = atomicLoad(&work[entry_word(entry, 1u)]) + taken;
    out_instances[row] = instance_of(v, row, boost_of(v));
    out_visible[row] = row;
}

// The lists past an entry's room were counted, not written: the draws take no more than the
// room.
@compute @workgroup_size(64)
fn cs_finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let entry = id.x;
    if entry >= entries() {
        return;
    }
    let room = atomicLoad(&work[entry_word(entry, 2u)]);
    atomicStore(&args[entry * 4u + 1u], min(atomicLoad(&args[entry * 4u + 1u]), room));
}
