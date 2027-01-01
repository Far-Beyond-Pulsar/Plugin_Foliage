//!use helio_foliage_stored
//!use mesh_instance_record
//!use helio_foliage_stored_visible
//!use helio_foliage_stored_geometry
//!use helio_foliage_stored_layers
//!use frame_wind
//!use helio_foliage_sway
//!use helio_foliage_stored_sway
//!use mesh_owned_geometry
//!use mesh_impostor_ready
//!use mesh_object_row
//!use mesh_draw_rows

// Stored foliage near the camera as real geometry for the meshes' classic G-buffer drawer
// (`helio_mesh_api::ClassicSources`). Reads the plants the cull listed with CLASS_NEAR
// (`stored_cull.wgsl`: a plant is near only where the meshes hold its type's sections and its layer
// did not ask for virtual geometry) through the cull's near list (`helio_foliage_api::STORED_NEAR_LIST`:
// the index in the visible list of each near plant), so every stage runs one lane a near plant and none
// scans the visible list, and writes what the drawer reads of an instance source: a
// `GpuInstanceData` row a plant and section, the `visible` list, and one indexed indirect draw a
// section of the meshes' section table (`OWNED_GEOMETRY_SECTIONS`, the draw's index is the section's
// row, so the draws of one type's sections are the table's rows).
//
// The structure is the reference's near drawer (a counting sort of the near plants into one draw per
// variant and part, `refsrc/.../near.rs`): count, lay out, fill.
//
//   cs_args    one lane    the near list's length -> the dispatch of the next stages
//   cs_count   a lane a near plant -> instances a section (`table[row].count`)
//   cs_layout  one lane    -> each section's first row and room, its draw (instance count zero)
//   cs_list    a lane a near plant -> the rows, `visible`, the draws' instance counts
//
// Rows past the capacity are dropped and counted (`work[W_OVERFLOW]`). A plant keeps the
// impostor's bounding sphere (`stored_sphere`) and, where its type's atlas is resident,
// `INSTANCE_FLAG_IMPOSTOR_READY`: the classic vertex stage then dissolves the geometry against
// the impostor with the same sphere, key and level the impostor drawer uses
// (`mesh_dissolve_level`), so a pixel belongs to exactly one of them.

struct NearUniforms {
    // Entries the visible list holds.
    visible_capacity: u32,
    // Rows of `out_instances` and `out_visible`.
    row_capacity: u32,
    // Draws the table and `out_draws` hold (sections of the meshes' table, at most MAX_DRAWS).
    draw_count: u32,
    // Atlas slots the impostor drawer holds (a row of `ready` past it is not resident).
    slot_count: u32,
    // The frame's world origin: rows are frame-relative like every other drawer's.
    origin: vec4<f32>,
    // The view's left, right, bottom, top and near planes in frame space (`helio_core::depth::frustum_planes`).
    planes: array<vec4<f32>, 5>,
    // The wind clock of the plants' lean (`stored_lean`): t, the previous frame's, the setting's
    // strength (0: nothing leans), unused.
    sway: vec4<f32>,
}

@group(0) @binding(0) var<uniform> near: NearUniforms;
@group(0) @binding(1) var<storage, read> visible: array<StoredVisible>;
@group(0) @binding(2) var<storage, read> counters: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(4) var<storage, read> cells: array<StoredCell>;
@group(0) @binding(5) var<storage, read> types: array<StoredType>;
@group(0) @binding(6) var<storage, read> type_handles: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> type_geometry: array<StoredTypeGeometry>;
@group(0) @binding(8) var<storage, read> owned_geometry: array<OwnedGeometry>;
@group(0) @binding(9) var<storage, read> section_rows: array<StaticObjectRow>;
@group(0) @binding(10) var<storage, read> layer_flags: array<u32>;
@group(0) @binding(11) var<storage, read> layer_flag_handles: array<vec2<u32>>;
@group(0) @binding(12) var<storage, read> type_atlas: array<StoredTypeAtlas>;
@group(0) @binding(13) var<storage, read> ready: array<ImpostorReady>;
// The stage's words: the next dispatch, then counters (the W_* below).
@group(0) @binding(14) var<storage, read_write> work: array<atomic<u32>>;
// `TABLE_WORDS` a draw. For the plants near by size: instances asked for, first row, room, instances
// written; for the stand-in fill (`STORED_STAND_IN_FILL`), which takes the rows they leave and lies after
// them: instances asked for, room, instances written.
@group(0) @binding(15) var<storage, read_write> table: array<atomic<u32>>;
// Five words a draw (`DrawIndexedIndirect`): index count, instance count, first index, base vertex,
// first instance.
@group(0) @binding(16) var<storage, read_write> draws: array<atomic<u32>>;
@group(0) @binding(17) var<storage, read_write> out_instances: array<GpuInstanceData>;
@group(0) @binding(18) var<storage, read_write> out_visible: array<u32>;
// The cull's near list: a header, then the index in `visible` of each plant listed with CLASS_NEAR.
@group(0) @binding(19) var<storage, read> near_list: array<u32>;
// The level's wind (the foliage placement's resolved row).
@group(0) @binding(20) var<storage, read> level_wind: FrameWind;

const LANES: u32 = 64u;
const TABLE_WORDS: u32 = 7u;
const GROUPS_X: u32 = 65535u;
const NO_SLOT: u32 = 0xffffffffu;

const W_NEXT_DISPATCH: u32 = 0u;
const W_ROWS_ASKED: u32 = 4u;
const W_OVERFLOW: u32 = 5u;
const W_PLANTS: u32 = 6u;
// Triangles the rows written draw.
const W_TRIANGLES: u32 = 7u;

// Entries of the visible list a near entry may name.
fn plants_listed() -> u32 {
    return min(counters[C_VISIBLE], min(near.visible_capacity, arrayLength(&visible)));
}

// Near plants the cull listed: the near list's count, never past what the list holds.
fn near_listed() -> u32 {
    let words = arrayLength(&near_list);
    let room = min(STORED_NEAR_LIST_CAPACITY, words - min(words, STORED_NEAR_LIST_HEADER_WORDS));
    if words <= STORED_NEAR_LIST_COUNT_WORD {
        return 0u;
    }
    return min(near_list[STORED_NEAR_LIST_COUNT_WORD], room);
}

// The listed plant near entry `entry` names. An entry that names nothing is a plant of no class, which
// no stage draws.
fn near_plant(entry: u32) -> StoredVisible {
    if entry >= near_listed() {
        return StoredVisible(0u, 0u, 0u, 0u);
    }
    let at = near_list[stored_near_list_word(entry)];
    if at >= plants_listed() {
        return StoredVisible(0u, 0u, 0u, 0u);
    }
    return visible[at];
}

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

// Whether the plant's type has its impostor atlas resident: only then does the impostor draw the
// other share of the dissolve band, so only then does the geometry give pixels up.
fn atlas_resident(layer: u32, kind: u32) -> bool {
    let handle = type_handles[layer];
    if kind >= handle.y || handle.x + kind >= arrayLength(&type_atlas) {
        return false;
    }
    let key = type_atlas[handle.x + kind].key;
    if all(key == vec4<u32>(0u)) {
        return false;
    }
    let found = find_ready(key);
    return found != NO_SLOT && ready[found].slot < near.slot_count;
}

// The geometry row a listed plant draws with: OWNED_NONE where it is not drawn here (not near,
// a virtual-geometry layer, or no sections).
// Whether a section's own bounding sphere (the part's `bounds`, in the plant's space) is in the view:
// the reference's per-part test (`near.rs`), so a plant's parts the view does not reach cost no row and
// no draw. The same function in the count and the fill, so they agree.
fn section_visible(at: Placed, bounds: array<f32, 4>) -> bool {
    let center = (at.model * vec4<f32>(bounds[0], bounds[1], bounds[2], 1.0)).xyz;
    // While plants lean, a section moves by at most the lean times its height along the plant.
    let bend = select(0.0, STORED_SWAY_MAX_LEAN, near.sway.z > 0.0);
    let reach = bounds[3] * at.scale;
    let radius = reach + bend * (abs(dot(center - at.model[3].xyz, normalize(at.up))) + reach);
    for (var i = 0u; i < 5u; i++) {
        if dot(near.planes[i].xyz, center) + near.planes[i].w < -radius {
            return false;
        }
    }
    return true;
}

// The plant a listed entry stands for, placed in the frame: its model without the wind's lean, the most it is
// stretched by, its upright axis (`stored_up`) and its root in the world.
struct Placed {
    model: mat4x4<f32>,
    scale: f32,
    up: vec3<f32>,
    rooted: vec3<f32>,
}

fn placed(v: StoredVisible) -> Placed {
    let record = instances[v.instance];
    let cell = cells[v.cell];
    let rooted = stored_position(record, cell, cell.edge);
    let scale = stored_scale(record);
    return Placed(stored_model(v.instance, cell, rooted - near.origin.xyz), scale, stored_up(v.instance, cell, scale), rooted);
}

fn near_geometry(v: StoredVisible) -> u32 {
    if ((v.kind_class >> 16u) & CLASS_NEAR) == 0u || v.layer >= arrayLength(&type_handles) {
        return OWNED_NONE;
    }
    // A layer that asked for virtual geometry draws its near plants as their Clade and as nothing else:
    // none of its plants is drawn here, whatever the cull listed.
    if stored_layer_draws_vg(v.layer) {
        return OWNED_NONE;
    }
    return stored_classic_geometry(v.layer, v.kind_class & 0xffffu);
}

@compute @workgroup_size(1)
fn cs_args() {
    let groups = (near_listed() + LANES - 1u) / LANES;
    atomicStore(&work[W_NEXT_DISPATCH], min(groups, GROUPS_X));
    atomicStore(&work[W_NEXT_DISPATCH + 1u], max((groups + GROUPS_X - 1u) / GROUPS_X, 1u));
    atomicStore(&work[W_NEXT_DISPATCH + 2u], 1u);
}

fn entry_index(workgroup: vec3<u32>, lane: u32) -> u32 {
    return (workgroup.y * GROUPS_X + workgroup.x) * LANES + lane;
}

@compute @workgroup_size(64)
fn cs_count(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let plant = near_plant(entry_index(workgroup, lane));
    let found = near_geometry(plant);
    if found == OWNED_NONE {
        return;
    }
    let geometry = owned_geometry[found];
    let at = placed(plant);
    // No more rounds than the draws there are: a row past them draws nothing.
    for (var s = 0u; s < min(geometry.section_count, near.draw_count); s++) {
        let row = geometry.section_first + s;
        if row < near.draw_count && row < arrayLength(&section_rows) && section_rows[row].index_count != 0u
            && section_visible(at, section_rows[row].bounds) {
            let asked = select(0u, 4u, (plant.kind_class & STORED_STAND_IN_FILL) != 0u);
            atomicAdd(&table[row * TABLE_WORDS + asked], 1u);
        }
    }
}

// One lane over the draws: the sections' rows laid end to end, each with the room the capacity
// leaves it, and its draw with no instances yet. The plants near by size are given their rows first, over
// all draws; the stand-in fill shares what is left.
@compute @workgroup_size(1)
fn cs_layout() {
    var total = 0u;
    for (var row = 0u; row < near.draw_count; row++) {
        let asked = atomicLoad(&table[row * TABLE_WORDS]);
        let room = min(asked, near.row_capacity - total);
        atomicStore(&table[row * TABLE_WORDS + 2u], room);
        total += room;
    }
    var left = near.row_capacity - total;
    var next = 0u;
    for (var row = 0u; row < near.draw_count; row++) {
        let fill_asked = atomicLoad(&table[row * TABLE_WORDS + 4u]);
        let fill_room = min(fill_asked, left);
        left -= fill_room;
        atomicStore(&table[row * TABLE_WORDS + 1u], next);
        atomicStore(&table[row * TABLE_WORDS + 5u], fill_room);
        next += atomicLoad(&table[row * TABLE_WORDS + 2u]) + fill_room;
        atomicAdd(&work[W_ROWS_ASKED], atomicLoad(&table[row * TABLE_WORDS]) + fill_asked);
        var index_count = 0u;
        var first_index = 0u;
        var base_vertex = 0u;
        if row < arrayLength(&section_rows) {
            let part = section_rows[row];
            index_count = part.index_count;
            first_index = part.first_index;
            base_vertex = bitcast<u32>(part.vertex_offset);
        }
        atomicStore(&draws[row * 5u], index_count);
        atomicStore(&draws[row * 5u + 1u], 0u);
        atomicStore(&draws[row * 5u + 2u], first_index);
        atomicStore(&draws[row * 5u + 3u], base_vertex);
        atomicStore(&draws[row * 5u + 4u], atomicLoad(&table[row * TABLE_WORDS + 1u]));
    }
}

@compute @workgroup_size(64)
fn cs_list(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let v = near_plant(entry_index(workgroup, lane));
    let found = near_geometry(v);
    if found == OWNED_NONE {
        return;
    }
    let geometry = owned_geometry[found];
    let record = instances[v.instance];
    let cell = cells[v.cell];
    let kind = stored_kind(record);
    let info = types[type_handles[v.layer].x + kind];
    let still = placed(v);
    // The plant tier of the wind: the same lean as its impostor's (`stored_expand.wgsl`).
    let lean = stored_lean(level_wind, still.rooted, near.origin.xyz, still.up, stored_type_clock(near.sway, info));
    let model = stored_lean_model(still.model, lean.now, lean.up);
    let previous_model = stored_lean_model(still.model, lean.prev, lean.up);
    let normals = stored_lean_normals(stored_normals(cell, still.model, still.scale), lean.now, lean.up);
    let sphere = stored_sphere(still.model[3].xyz, still.up, still.scale, info.radius, info.height);
    // The plant's tint seed (its record's variant, 0 none), as its impostor and far point take it.
    let seed = stored_variant(record);
    var flags = INSTANCE_FLAG_RECEIVES_SHADOW | info.flags | select(0u, INSTANCE_FLAG_TINT_SEED, seed != 0u);
    if atlas_resident(v.layer, kind) {
        flags = flags | INSTANCE_FLAG_IMPOSTOR_READY;
    }
    // The stand-in fill has its own counter and room, after the other plants' rows of the same draw.
    let filler = (v.kind_class & STORED_STAND_IN_FILL) != 0u;
    var written = 0u;
    for (var s = 0u; s < min(geometry.section_count, near.draw_count); s++) {
        let row = geometry.section_first + s;
        if row >= near.draw_count || row >= arrayLength(&section_rows) {
            continue;
        }
        let part = section_rows[row];
        // Without the lean, as the count tested it.
        if part.index_count == 0u || !section_visible(still, part.bounds) {
            continue;
        }
        let rank = atomicAdd(&table[row * TABLE_WORDS + select(3u, 6u, filler)], 1u);
        if rank >= atomicLoad(&table[row * TABLE_WORDS + select(2u, 5u, filler)]) {
            atomicAdd(&work[W_OVERFLOW], 1u);
            continue;
        }
        // The fill lies after the others, whose room is all written whenever the fill has any.
        var place = rank;
        if filler {
            place += atomicLoad(&table[row * TABLE_WORDS + 2u]);
        }
        let at = atomicLoad(&table[row * TABLE_WORDS + 1u]) + place;
        out_instances[at] = GpuInstanceData(
            model,
            vec4<f32>(normals[0], 0.0),
            vec4<f32>(normals[1], 0.0),
            vec4<f32>(normals[2], 0.0),
            sphere,
            previous_model,
            seed,
            part.material_slot,
            flags,
            0xffffffffu,
        );
        out_visible[at] = at;
        atomicMax(&draws[row * 5u + 1u], place + 1u);
        atomicAdd(&work[W_TRIANGLES], part.index_count / 3u);
        written += 1u;
    }
    if written != 0u {
        atomicAdd(&work[W_PLANTS], 1u);
    }
}
