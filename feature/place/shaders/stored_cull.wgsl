//!use helio_prelude
//!use helio_foliage_stored
//!use helio_foliage_visibility
//!use helio_foliage_stored_visible
//!use mesh_representation
//!use mesh_impostor_ready
//!use mesh_owned_geometry
//!use helio_foliage_stored_geometry
//!use mesh_owned_composed

// Stored foliage cull. Two stages on the main encoder (so the Hi-Z is this frame's):
//
//   cs_cells      one lane a cell, one workgroup row a layer -> cell_list, cell_args
//   cs_instances  one workgroup a surviving cell             -> visible, counters
//   cs_clade      one lane                                   -> the next frame's Clade cutoff
//
// A layer is a component row: its plants, cells and type table are ranges of three pools,
// found through the pools' `::handles` rows (offset and count in elements, one per row).
// Plants are in world space (the layer's transform is not applied yet).

struct StoredCullUniforms {
    layer_count: u32,
    screen_width: u32,
    screen_height: u32,
    hiz_mip_count: u32,
    hiz_valid: u32,
    visible_capacity: u32,
    cell_capacity: u32,
    // 1: test cells and plants against the last frame's depth pyramid (`foliage.stored_occlusion`).
    occlusion: u32,
    view_height: f32,
    switch_pixels: f32,
    dissolve_band: f32,
    // Metres past which no plant is listed; 0: no limit.
    draw_distance: f32,
    // The frame's world origin (`ctx.world_origin`, a multiple of 1024 m that steps as the eye
    // travels): the cameras are relative to it, the stored plants are in world metres, so
    // every position is shifted by it before it meets a camera.
    // w: 1 while the virtual-geometry run's pipelines are still compiling (they compile on a
    // worker): every plant it would draw goes to the classic drawer meanwhile (`CLASS_CLASSIC`).
    origin: vec4<f32>,
    // x: the handover size in pixels under which a far plant is a point (`foliage.far_point_pixels`, 0: none),
    // y: the half width of the band over which plants change hands, a fraction of x, z:
    // `foliage.stored_thin_pixels` (0: off), w: the Clade budget in placements (`foliage.clade_max_placements`,
    // 0: no limit).
    points: vec4<f32>,
}

const WG_SIZE: u32 = 64u;
const IDENTITY: mat4x4<f32> = mat4x4<f32>(
    vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 1.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 1.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 1.0));

@group(0) @binding(0)  var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1)  var<uniform> cull: StoredCullUniforms;
@group(0) @binding(2)  var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(3)  var<storage, read> instance_handles: array<vec2<u32>>;
@group(0) @binding(4)  var<storage, read> cells: array<StoredCell>;
@group(0) @binding(5)  var<storage, read> cell_handles: array<vec2<u32>>;
@group(0) @binding(6)  var<storage, read> types: array<StoredType>;
@group(0) @binding(7)  var<storage, read> type_handles: array<vec2<u32>>;
@group(0) @binding(8)  var hiz_tex: texture_2d<f32>;
@group(0) @binding(9)  var hiz_samp: sampler;
// Surviving cells: (layer, cell index in the pool) each.
@group(0) @binding(10) var<storage, read_write> cell_list: array<vec2<u32>>;
// The next stage's dispatch: x = surviving cells, y = z = 1; then the count of surviving cells.
@group(0) @binding(11) var<storage, read_write> cell_args: array<atomic<u32>, 4>;
@group(0) @binding(12) var<storage, read_write> counters: array<atomic<u32>, 8>;
@group(0) @binding(13) var<storage, read_write> visible: array<StoredVisible>;
// The layers' flags (`LAYER_VIRTUAL_GEOMETRY`), the types' geometry keys and the meshes' resolved
// geometry: whether a layer's near plants draw with virtual geometry, and whether their asset is resident.
@group(0) @binding(14) var<storage, read> layer_flags: array<u32>;
@group(0) @binding(15) var<storage, read> layer_flag_handles: array<vec2<u32>>;
@group(0) @binding(16) var<storage, read> type_geometry: array<StoredTypeGeometry>;
@group(0) @binding(17) var<storage, read> owned_geometry: array<OwnedGeometry>;
// The layers to visit: word 0 their count, then their rows (`foliage_stored_layer_rows`). A row is the
// layer's entity index, the index into every pool's `::handles` table, so it is not bounded by the
// number of layers.
@group(0) @binding(18) var<storage, read> layer_rows: array<u32>;
// The meshes' composed plants (`helio_mesh_api::OWNED_COMPOSED`, one a row of `owned_geometry`): a type
// whose row has placements is drawn as them (a Clade) by `stored_vg.wgsl`.
@group(0) @binding(19) var<storage, read> owned_composed: array<OwnedComposed>;
// The Clade budget's words (`CLADE_*`, `helio_pass_foliage_place::CLADE_WORDS`), kept across frames.
@group(0) @binding(20) var<storage, read_write> clade: array<atomic<u32>>;

// The Clade budget. Placements of near Clade plants are counted by depth bin
// (`stored_depth_bin_of`, the bins the impostors are ordered by); after the
// plants are decided, `cs_clade` keeps the nearest bins whose placements fit
// `cull.points.w` and the next frame draws the plants past them with the
// classic drawer (`CLASS_CLASSIC`): the farthest plants give up their
// placements first, the nearest keep their full detail, and the error target
// is never raised for all of them. One frame late, as the depth pyramid is.
// `clade[0..64)`: placements a bin this frame. `CLADE_LAST_BIN`: the last bin
// drawn as placements (from the last frame). `CLADE_ASKED`, `CLADE_KEPT`: the
// placements asked for and kept, last frame (`foliage.stored.clade_*`).
const CLADE_LAST_BIN: u32 = 64u;
const CLADE_ASKED: u32 = 65u;
const CLADE_KEPT: u32 = 66u;

// The placements a type draws as a Clade, 0 when it is not one.
fn clade_placements(found: u32) -> u32 {
    if found == OWNED_NONE || found >= arrayLength(&owned_composed) {
        return 0u;
    }
    return owned_composed[found].placement_count;
}

var<workgroup> wg_planes: array<vec4<f32>, 5>;

// Whether the last frame's depth proves a box hidden, when `foliage.stored_occlusion` is on. Off by default:
// the pyramid is the previous frame's depth, so it is tested with the matrix that frame drew it with
// (`prev_view_proj`, rebased to this frame's origin): a plant that comes into view from behind an occluder
// is listed a frame late. A first frame has no depth (`hiz_valid` 0).
// `model` takes the box into frame space (the identity for a box already there).
fn stored_occluded(model: mat4x4<f32>, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    if cull.occlusion == 0u {
        return false;
    }
    return hiz_box_occluded(cameras[0].prev_view_proj * model, lo, hi);
}

// How much wider than its type's box a plant is tested for occlusion: the type's size is the placement's
// measure of the mesh, and near plants sway.
const OCCLUSION_BOX_MARGIN: f32 = 1.25;

// The world size of a pixel at `away` from the eye. The frustum tests let through what is that much outside,
// which covers the projection's jitter (under half a pixel): the list of a still camera is then right for
// every jittered frame, so it can be kept (`foliage.stored_reuse_lists`).
fn stored_pixel(away: f32) -> f32 {
    let camera = cameras[0];
    return select(away, 1.0, camera.proj[3][3] != 0.0) * 2.0 / (max(abs(camera.proj[1][1]), 1e-6) * cull.view_height);
}

// The sine of the steepest a record can tilt (`STORED_MAX_TILT`): how far a plant's top leans per metre of height.
const OCCLUSION_LEAN: f32 = 0.5;

@compute @workgroup_size(64)
fn cs_cells(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    // One workgroup row a listed layer; its row is the layer's handle table index. The list is a
    // storage load, so the barrier comes before the return it decides.
    if workgroup_id.y >= cull.layer_count {
        return;
    }
    publish_frustum_planes();
    workgroupBarrier();
    if workgroup_id.y >= layer_rows[0] {
        return;
    }
    let layer = layer_rows[1u + workgroup_id.y];
    let handle = cell_handles[layer];
    let index = workgroup_id.x * WG_SIZE + lane;
    if index >= handle.y {
        return;
    }
    atomicAdd(&counters[C_CELLS_TESTED], 1u);
    let at = handle.x + index;
    let cell = cells[at];
    if cell.count == 0u {
        return;
    }
    // A sphere around the cell's box, from the lowest base to the tallest plant.
    let half = cell.edge * 0.5;
    let rise = (cell.top_y - cell.min_y) * 0.5;
    let center = vec3<f32>(
        (f32(cell.coord.x) + 0.5) * cell.edge,
        cell.min_y + rise,
        (f32(cell.coord.y) + 0.5) * cell.edge,
    ) - cull.origin.xyz;
    let radius = sqrt(2.0 * half * half + rise * rise);
    let away = distance(center, cameras[0].position_near.xyz);
    let slack = stored_pixel(away + radius);
    if !sphere_visible(center, radius + slack) {
        return;
    }
    if cull.draw_distance > 0.0 && away - radius > cull.draw_distance {
        return;
    }
    // The sphere of a flat cell is many times its height: the box, widened by how far the layer's widest type
    // reaches past its base, rejects the cells above, below and beside the view that the sphere lets through.
    // Every plant the plant test would keep is inside it.
    var spread = 0.5;
    let type_handle = type_handles[layer];
    for (var t = 0u; t < type_handle.y; t++) {
        spread = max(spread, stored_type_spread(types[type_handle.x + t]));
    }
    let margin = stored_cell_margin(spread, cell.top_y - cell.min_y);
    let box_half = vec3<f32>(half + margin, rise + margin, half + margin);
    for (var p = 0u; p < 5u; p++) {
        if stored_box_outside(wg_planes[p], center, box_half + vec3<f32>(slack)) {
            return;
        }
    }
    // Occlusion: the same box, leaning plants included.
    let lean = vec3<f32>(OCCLUSION_LEAN * max(cell.top_y - cell.min_y, 0.0), 0.0, OCCLUSION_LEAN * max(cell.top_y - cell.min_y, 0.0));
    if stored_occluded(IDENTITY, center - box_half - lean, center + box_half + lean) {
        return;
    }
    let slot = atomicAdd(&cell_args[3], 1u);
    if slot < cull.cell_capacity {
        cell_list[slot] = vec2<u32>(layer, at);
        atomicMax(&cell_args[0], slot + 1u);
    }
    atomicAdd(&counters[C_CELLS], 1u);
}

// What the cull decided for one plant: dropped, a far point (listed from the end of the list), or listed
// for the expansion (from the front).
const STORED_DROPPED: u32 = 0u;
const STORED_POINT: u32 = 1u;
const STORED_LISTED: u32 = 2u;

struct StoredDecision {
    outcome: u32,
    entry: StoredVisible,
}

// The decision for plant `index` (its record's index in the pool) of cell `source.y` of layer `source.x`.
fn stored_decide(source: vec2<u32>, cell: StoredCell, index: u32, type_base: u32, type_count: u32) -> StoredDecision {
    let layer = source.x;
    let dropped = StoredDecision(STORED_DROPPED, StoredVisible(0u, 0u, 0u, 0u));
    let record = instances[index];
    let kind = stored_kind(record);
    if kind >= type_count {
        return dropped;
    }
    let camera = cameras[0];
    let kind_info = types[type_base + kind];
    let scale = stored_scale(record);
    let base = stored_position(record, cell, cell.edge) - cull.origin.xyz;
    // A sphere around the plant: its box's centre, wide as it is tall or broad.
    let reach = max(kind_info.radius, kind_info.height * 0.5) * scale;
    let center = base + vec3<f32>(0.0, kind_info.height * 0.5 * scale, 0.0);
    let away = distance(center, camera.position_near.xyz);
    if !sphere_visible(center, reach + stored_pixel(away)) {
        return dropped;
    }
    if cull.draw_distance > 0.0 && away - reach > cull.draw_distance {
        return dropped;
    }
    // Occlusion: the plant's own box (its type's size, turned, tilted and scaled as the record places it).
    if cull.occlusion != 0u {
        let wide = kind_info.radius * OCCLUSION_BOX_MARGIN;
        let tall = kind_info.height * OCCLUSION_BOX_MARGIN;
        if stored_occluded(stored_model(record, base), vec3<f32>(-wide, -0.1 * kind_info.height, -wide), vec3<f32>(wide, tall, wide)) {
            return dropped;
        }
    }
    var class_ = CLASS_NEAR;
    let ratio = mesh_impostor_switch_ratio(camera, reach, away, cull.view_height, cull.switch_pixels);
    if cull.switch_pixels > 0.0 && ratio >= 0.0 && ratio <= 1.0 + max(cull.dissolve_band, 0.0) {
        class_ = CLASS_FAR;
        if ratio > 1.0 {
            class_ = CLASS_NEAR | CLASS_FAR;
        }
    }
    // Near plants draw as geometry where the meshes hold their type's sections: with virtual
    // geometry for a layer that asked for it and whose asset is resident, else with the classic
    // drawer (`stored_near.wgsl`; a type of such a layer with no resident asset too). Any other
    // plant draws as an impostor at every distance.
    if (class_ & CLASS_NEAR) != 0u {
        var held = stored_classic_geometry(layer, kind);
        let draws_vg = stored_near_draws_vg(layer, kind);
        if draws_vg && cull.origin.w != 0.0 {
            // The run cannot draw yet: the classic drawer does, as past the budget.
            class_ = class_ | CLASS_CLASSIC;
        }
        if draws_vg && cull.origin.w == 0.0 {
            held = stored_ready_geometry(layer, kind);
            // A Clade over the budget: counted where it stands, and drawn by the classic drawer
            // when its bin is past the last one the previous frame kept.
            let placements = clade_placements(held);
            if placements > 0u && cull.points.w > 0.0 {
                let bin = stored_depth_bin_of(away);
                atomicAdd(&clade[bin], placements);
                if bin > atomicLoad(&clade[CLADE_LAST_BIN]) {
                    class_ = class_ | CLASS_CLASSIC;
                    held = stored_classic_geometry(layer, kind);
                }
            }
        }
        if held == OWNED_NONE {
            class_ = CLASS_FAR;
        }
    }
    // Where the plant is in depth and how wide it is on screen: what the impostor expansion
    // orders its draws by (near to far) and widens its survivors by (`stored_expand.wgsl`).
    let width = reach * abs(camera.proj[1][1]) * cull.view_height / select(away, 1.0, camera.proj[3][3] != 0.0);
    let octave = stored_size_octave(width);
    // A far plant under the handover size is a point, listed from the end of the list for the point
    // rasteriser and never expanded; each plant changes hands at its own size inside the band
    // (the web far field's `in_far_field`: `wpx < x (1 + band (2h - 1))`, h a hash of the plant).
    if class_ == CLASS_FAR && cull.points.x > 0.0 {
        let h = f32(stored_rank(index * 7919u + 11u)) / 65535.0;
        if width < cull.points.x * (1.0 + cull.points.y * (2.0 * h - 1.0)) {
            return StoredDecision(STORED_POINT, StoredVisible(index, source.y, layer, kind | (CLASS_FAR << 16u)));
        }
    }
    // Thinning by size, decided here so a thinned plant costs the list and the expansion nothing.
    if class_ == CLASS_FAR {
        let share = stored_size_share(octave, cull.points.z);
        if share < 1.0 && stored_rank(index) >= u32(share * 65536.0) {
            return dropped;
        }
    }
    let band_octave = (stored_depth_bin_of(away) << STORED_DEPTH_BIN_SHIFT) | (octave << STORED_SIZE_SHIFT);
    return StoredDecision(STORED_LISTED, StoredVisible(index, source.y, layer, kind | (class_ << 16u) | band_octave));
}

// The workgroup's share of the list: each round of 64 plants reserves its points and its listed plants
// with one global atomic each (lane 0), not one a plant. A forest view lists millions of far points a
// frame; one global atomic a point on a single counter serialises them in the L2.
var<workgroup> wg_count: u32;
var<workgroup> wg_points: atomic<u32>;
var<workgroup> wg_listed: atomic<u32>;
var<workgroup> wg_near: atomic<u32>;
var<workgroup> wg_far: atomic<u32>;
var<workgroup> wg_point_base: u32;
var<workgroup> wg_listed_base: u32;
// The front of the list (listed plants) when the points were reserved: the points stop before it.
var<workgroup> wg_front: u32;

@compute @workgroup_size(64)
fn cs_instances(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    publish_frustum_planes();
    if lane == 0u {
        var count = 0u;
        if workgroup_id.x < atomicLoad(&cell_args[0]) {
            count = cells[cell_list[workgroup_id.x].y].count;
        }
        wg_count = count;
        atomicStore(&wg_near, 0u);
        atomicStore(&wg_far, 0u);
    }
    // A barrier too: the planes and the counters above are published.
    let count = workgroupUniformLoad(&wg_count);
    if count == 0u {
        return;
    }
    let source = cell_list[workgroup_id.x];
    let layer = source.x;
    let cell = cells[source.y];
    let first = instance_handles[layer].x + cell.first;
    let type_base = type_handles[layer].x;
    let type_count = type_handles[layer].y;
    let capacity = cull.visible_capacity;
    for (var start = 0u; start < count; start += WG_SIZE) {
        var decision = StoredDecision(STORED_DROPPED, StoredVisible(0u, 0u, 0u, 0u));
        if start + lane < count {
            decision = stored_decide(source, cell, first + start + lane, type_base, type_count);
        }
        if lane == 0u {
            atomicStore(&wg_points, 0u);
            atomicStore(&wg_listed, 0u);
        }
        workgroupBarrier();
        var rank_in_group = 0u;
        if decision.outcome == STORED_POINT {
            rank_in_group = atomicAdd(&wg_points, 1u);
        } else if decision.outcome == STORED_LISTED {
            rank_in_group = atomicAdd(&wg_listed, 1u);
        }
        workgroupBarrier();
        if lane == 0u {
            let points = atomicLoad(&wg_points);
            let listed = atomicLoad(&wg_listed);
            var point_base = 0u;
            var listed_base = 0u;
            if listed != 0u {
                listed_base = atomicAdd(&counters[C_VISIBLE], listed);
            }
            if points != 0u {
                point_base = atomicAdd(&counters[C_POINTS], points);
            }
            wg_point_base = point_base;
            wg_listed_base = listed_base;
            wg_front = min(listed_base + listed, capacity);
        }
        workgroupBarrier();
        if decision.outcome == STORED_POINT {
            let point = wg_point_base + rank_in_group;
            if point + wg_front >= capacity {
                atomicAdd(&counters[C_OVERFLOW], 1u);
            } else {
                visible[capacity - 1u - point] = decision.entry;
            }
        } else if decision.outcome == STORED_LISTED {
            let slot = wg_listed_base + rank_in_group;
            if slot >= capacity {
                atomicAdd(&counters[C_OVERFLOW], 1u);
            } else {
                visible[slot] = decision.entry;
                let class_ = (decision.entry.kind_class >> 16u) & 3u;
                if (class_ & CLASS_NEAR) != 0u {
                    atomicAdd(&wg_near, 1u);
                }
                if (class_ & CLASS_FAR) != 0u {
                    atomicAdd(&wg_far, 1u);
                }
            }
        }
    }
    workgroupBarrier();
    if lane == 0u {
        atomicAdd(&counters[C_TESTED], count);
        let near = atomicLoad(&wg_near);
        let far = atomicLoad(&wg_far);
        if near != 0u {
            atomicAdd(&counters[C_NEAR], near);
        }
        if far != 0u {
            atomicAdd(&counters[C_FAR], far);
        }
    }
}

// The Clade budget for the next frame: the last depth bin whose placements, with every nearer
// bin's, fit the budget (the nearest bin is always kept); the counts are cleared.
@compute @workgroup_size(1)
fn cs_clade() {
    let budget = u32(max(cull.points.w, 0.0));
    var sum = 0u;
    var last = 0u;
    var kept = 0u;
    var full = false;
    for (var b = 0u; b < STORED_DEPTH_BINS; b++) {
        let n = atomicExchange(&clade[b], 0u);
        sum += n;
        if !full && (sum <= budget || b == 0u) {
            last = b;
            kept = sum;
        } else {
            full = true;
        }
    }
    atomicStore(&clade[CLADE_LAST_BIN], last);
    atomicStore(&clade[CLADE_ASKED], sum);
    atomicStore(&clade[CLADE_KEPT], kept);
}
