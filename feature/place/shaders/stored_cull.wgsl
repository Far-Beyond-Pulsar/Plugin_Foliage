//!use helio_prelude
//!use helio_foliage_stored
//!use mesh_instance_record
//!use helio_foliage_visibility
//!use helio_foliage_stored_visible
//!use mesh_representation
//!use mesh_impostor_ready
//!use mesh_owned_geometry
//!use helio_foliage_stored_geometry
//!use helio_foliage_stored_layers
//!use mesh_owned_composed
//!use mesh_clade_form
//!use helio_foliage_clade
//!use helio_foliage_stored_atlas

// Stored foliage cull. The first half runs before the G-buffer phase, on the main encoder:
//
//   cs_cell_args  one lane                                   -> the cell stage's dispatch (the layers' real cell counts)
//   cs_cells      one lane a cell, one workgroup row a layer -> cell_list, cell_args; hidden cells -> late_cells
//   cs_instances  one workgroup a surviving cell             -> visible, near_list, counters; hidden plants -> late_plants
//   cs_clade      one lane                                   -> the Clade cut of this frame's budget
//   cs_settle     one lane a Clade listed near               -> near_list, or listed far (past the cut)
//
// Occlusion is two passes, so nothing that shows is ever left out. The first half tests cells and far
// plants against the frame's depth pyramid, which holds the LAST frame's depth, through the last frame's
// view-projection. What that proves hidden is not dropped: it is set aside (`late_cells`, `late_plants`).
// The second half runs inside the G-buffer phase, after the meshes and the near plants are in the depth,
// with a pyramid of THIS frame's depth bound in place of the first:
//
//   cs_late_args       one lane                        -> the late stages' dispatches, the cell list restarted
//   cs_late_cells      one lane a cell set aside       -> cell_list (the cells this frame's depth does not hide)
//   cs_late_instances  one workgroup a recovered cell  -> visible, counters
//   cs_late_plants     one lane a plant set aside      -> visible, counters
//
// and lists what this frame's depth does not hide, in the same list, ahead of the passes that draw far
// plants. A plant is left out only when both depths hide it. A plant drawn with its geometry (the near
// class) is never tested: its drawers read the list before the second half runs, and the cells that can
// hold one are exempt for the same reason.
//
// A layer is a component row: its plants, cells and type table are ranges of three pools,
// found through the pools' `::handles` rows (offset and count in elements, one per row).
// Plants are in world space (the layer's transform is not applied yet).

struct StoredCullUniforms {
    layer_count: u32,
    screen_width: u32,
    screen_height: u32,
    hiz_mip_count: u32,
    // 1: the pyramid bound at `hiz_tex` holds depth the stage may cull by (the first half: the last
    // frame's, in the same frame origin; the second half: this frame's). 0: nothing is tested against it.
    hiz_valid: u32,
    visible_capacity: u32,
    cell_capacity: u32,
    // The most a plant leans in the wind this frame (metres a metre of height; 0: nothing leans):
    // the frustum tests pad their bounds by it.
    sway_lean: f32,
    view_height: f32,
    switch_pixels: f32,
    dissolve_band: f32,
    // Metres past which no plant is listed; 0: no limit.
    draw_distance: f32,
    // The frame's world origin (`ctx.world_origin`, a multiple of 1024 m that steps as the eye
    // travels): the cameras are relative to it, the stored plants are in world metres, so
    // every position is shifted by it before it meets a camera.
    // w: 1 while the virtual-geometry run's pipelines are still compiling (they compile on a
    // worker): every plant it would draw is listed far meanwhile (its impostor), never drawn as its mesh.
    origin: vec4<f32>,
    // x: the handover size in pixels under which a far plant is a point (`foliage.far_point_size`, 0: none),
    // y: the half width of the band over which plants change hands, a fraction of x, z:
    // `foliage.thin_size` (0: off), w: the Clade budget in clusters (0: no Clade is drawn).
    points: vec4<f32>,
    // xyz: the point the Clades' distances are measured from, frame space: where the eye was, held until the
    // eye is a step away from it (`stored_pass.rs`, `held_eye`), w: the projected error in pixels under which
    // a Clade may draw as its proxy (what `stored_vg.wgsl` is given).
    clade_eye: vec4<f32>,
    // The atlas slots the impostors draw from, while a plant whose type has no resident atlas is drawn as its
    // Clade at any size (`foliage.fill_missing_stand_ins`); 0: such a plant is listed far and draws nothing.
    stand_in_slots: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const WG_SIZE: u32 = 64u;

// The bounds of the loops whose trip count the data decides (`helio_foliage_api::MAX_LAYERS`,
// `MAX_CELLS_PER_LAYER`, and the types a cell's spread is taken over; `stored_pass.rs` asserts them).
const STORED_MAX_LAYERS: u32 = 64u;
const STORED_MAX_CELLS_PER_LAYER: u32 = 32768u;

// How much wider than its type's sphere a plant's box is tested against depth: the type's size is the
// placement's measure of the mesh, and the atlas is baked a little past it (`stored_late.wgsl`).
const STORED_OCCLUSION_MARGIN: f32 = 1.25;

@group(0) @binding(0)  var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1)  var<uniform> cull: StoredCullUniforms;
@group(0) @binding(2)  var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(3)  var<storage, read> instance_handles: array<vec2<u32>>;
@group(0) @binding(4)  var<storage, read> cells: array<StoredCell>;
@group(0) @binding(5)  var<storage, read> cell_handles: array<vec2<u32>>;
@group(0) @binding(6)  var<storage, read> types: array<StoredType>;
@group(0) @binding(7)  var<storage, read> type_handles: array<vec2<u32>>;
// The depth pyramid the stage culls by (farthest depth a texel): the frame's, of the last frame's depth,
// in the first half; one of this frame's depth in the second.
@group(0) @binding(8)  var hiz_tex: texture_2d<f32>;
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
// The Clade budget's words (`CLADE_*`, `helio_pass_foliage_place::CLADE_WORDS`): the cut is kept across
// frames, the rest is this frame's.
@group(0) @binding(20) var<storage, read_write> clade: array<atomic<u32>>;
// The near plants, listed again on their own (`helio_foliage_api::STORED_NEAR_LIST`): the header, then
// the index in `visible` of each plant listed with `CLASS_NEAR`.
@group(0) @binding(21) var<storage, read_write> near_list: array<atomic<u32>>;
// The stages' words (`W_*` below; `StoredCullStages::WORK_WORDS` of them).
@group(0) @binding(22) var<storage, read_write> work: array<atomic<u32>, 24>;
// What the first half's depth test set aside for the second: cells as `cell_list` holds them, plants as
// `visible` would (a far point marked `STORED_LATE_POINT`).
@group(0) @binding(23) var<storage, read_write> late_cells: array<vec2<u32>>;
@group(0) @binding(24) var<storage, read_write> late_plants: array<StoredVisible>;
// The types' atlas keys and the resident atlases: whether a plant listed far has anything to be drawn from.
@group(0) @binding(25) var<storage, read> type_atlas: array<StoredTypeAtlas>;
@group(0) @binding(26) var<storage, read> ready: array<ImpostorReady>;

// `work`: three dispatches (x, y, z, then a word of their stage's), counts, then `cs_settle`'s dispatch.
// The cell stage's dispatch.
const W_CELLS_DISPATCH: u32 = 0u;
// Cells the last frame's depth hid (also the next slot of `late_cells`, so it can pass its length).
const W_HIDDEN_CELLS: u32 = 3u;
// The dispatch of `cs_late_cells`.
const W_LATE_CELLS_DISPATCH: u32 = 4u;
// Cells `late_cells` holds.
const W_LATE_CELLS: u32 = 7u;
// The dispatch of `cs_late_plants`.
const W_LATE_PLANTS_DISPATCH: u32 = 8u;
// Plants `late_plants` holds.
const W_LATE_PLANTS: u32 = 11u;
// Plants the last frame's depth hid (also the next slot of `late_plants`).
const W_HIDDEN_PLANTS: u32 = 12u;
// Cells and plants of the lists that this frame's depth does not hide: listed by the second half.
const W_RECOVERED_CELLS: u32 = 13u;
const W_RECOVERED_PLANTS: u32 = 14u;
// Near plants listed (also the next slot of `near_list`).
const W_NEAR_ASKED: u32 = 15u;
// The dispatch of `cs_settle` (three words).
const W_SETTLE_DISPATCH: u32 = 16u;
// Plants in view that nothing draws: no resident atlas, and no Clade within the budget. Counted by the first
// half, and only while plants without an atlas are filled in.
const W_MISSING: u32 = 19u;
// Plants past the switch size listed near because their type has no resident atlas.
const W_FILLED: u32 = 20u;
// Plants in view past the distance their kind is drawn to, those of whole cells included. The first half's.
const W_ENDED: u32 = 21u;

// A bit of a `late_plants` entry's `kind_class`, above the class bits and below the depth bin: the plant
// was decided a far point (listed from the end of the list). Taken off before the entry is listed.
const STORED_LATE_POINT: u32 = 0x80000u;

// The Clade budget. The virtual-geometry cull holds a fixed number of clusters a bin and drops whichever
// arrive past it, other ones each frame, so the Clades drawn must fit it at their coarsest. Each plant that
// could draw as a Clade is counted, in the fewest clusters it can be drawn with (`clade_least_clusters`),
// where it stands in a fine histogram of distance. The cut is the first bin whose plants are not drawn as
// Clades: they are listed far (their impostor, never their mesh), so the nearest plants keep the budget.
//
// The bound holds in every frame, the first after a camera cut included: plants are listed by the last
// frame's cut, `cs_clade` checks this frame's count against the budget, and when it is over, moves the cut in
// and `cs_settle` lists what is now past it far, before anything reads the near list.
//
// The cut is still while it can be. It moves in only when what it holds is over the budget, to where
// `CLADE_FILL` of the budget is used, and out only when what it holds is under `CLADE_LOW`, to the same
// place: between the two the count may change (a turning camera, plants entering the view) and the cut does
// not. With the distances measured from a held eye (`clade_eye`), a plant changes form once as the camera
// passes it by and never flickers at the edge.
const CLADE_BINS: u32 = 1024u;
// Bins a doubling of the distance has, from a metre: each starts 1.1% farther than the one before it, the
// last at 65 km.
const CLADE_BINS_PER_OCTAVE: f32 = 64.0;
// Shares of the budget, in eighths.
const CLADE_FILL: u32 = 7u;
const CLADE_LOW: u32 = 6u;
// A count is held at this: the sum of two never wraps, and it is over any budget.
const CLADE_SATURATED: u32 = 0x40000000u;

// `clade`'s words: `[0, CLADE_BINS)` the clusters asked for a bin, low words, then their high words (a bin
// of a level's millions of plants can pass 32 bits); then the words below, then the candidates. All but the
// cut are cleared before the first stage.
const CLADE_HIGH: u32 = CLADE_BINS;
// Clades listed near by the last cut (also the next candidate's slot, so it can pass the room).
const CLADE_LISTED: u32 = 2048u;
// The clusters asked for, and those of the plants kept, this frame.
const CLADE_ASKED: u32 = 2049u;
const CLADE_KEPT: u32 = 2050u;
// The first bin whose plants are not drawn as Clades: 0, none is; `CLADE_BINS`, every one is.
const CLADE_CUT: u32 = 2051u;
// The candidates: the index in `visible` of each Clade listed near, its bin from `CLADE_CANDIDATE_BIN_SHIFT`.
const CLADE_CANDIDATES: u32 = 2052u;
const CLADE_CANDIDATE_BIN_SHIFT: u32 = 22u;
// No bin: the plant is not a Clade listed near.
const CLADE_NONE: u32 = 0xffffffffu;

fn clade_bin_of(away: f32) -> u32 {
    return u32(clamp(floor(log2(max(away, 1.0)) * CLADE_BINS_PER_OCTAVE), 0.0, f32(CLADE_BINS - 1u)));
}

// Counts `clusters` in `bin`, the carry in the bin's high word.
fn clade_count(bin: u32, clusters: u32) {
    let before = atomicAdd(&clade[bin], clusters);
    if before + clusters < before {
        atomicAdd(&clade[CLADE_HIGH + bin], 1u);
    }
}

// The clusters counted in `bin`, held at `CLADE_SATURATED`.
fn clade_counted(bin: u32) -> u32 {
    if atomicLoad(&clade[CLADE_HIGH + bin]) != 0u {
        return CLADE_SATURATED;
    }
    return min(atomicLoad(&clade[bin]), CLADE_SATURATED);
}

// Candidates the buffer holds.
fn clade_room() -> u32 {
    return arrayLength(&clade) - min(arrayLength(&clade), CLADE_CANDIDATES);
}

// Whether the row of `owned_geometry` is drawn as a Clade.
fn clade_row(found: u32) -> bool {
    return found != OWNED_NONE && found < arrayLength(&owned_composed) && owned_composed[found].placement_count > 0u;
}

var<workgroup> wg_planes: array<vec4<f32>, 5>;

// The world size of a pixel at `away` from the eye. The frustum tests let through what is that much outside,
// which covers the projection's jitter (under half a pixel): the list of a still camera is then right for
// every jittered frame, so it can be kept (`foliage.stored_reuse_lists`).
fn stored_pixel(away: f32) -> f32 {
    let camera = cameras[0];
    return select(away, 1.0, camera.proj[3][3] != 0.0) * 2.0 / (max(abs(camera.proj[1][1]), 1e-6) * cull.view_height);
}

// Whether a plant with the bounding reach `reach`, `away` from the eye, can be listed with `CLASS_NEAR`
// (`stored_decide`'s rule: every plant without a switch size, else one wider than it).
fn stored_may_be_near(reach: f32, away: f32) -> bool {
    if cull.switch_pixels <= 0.0 {
        return true;
    }
    let ratio = mesh_impostor_switch_ratio(cameras[0], reach, max(away, 0.0), cull.view_height, cull.switch_pixels);
    return ratio < 0.0 || ratio > 1.0;
}

// The cell stage's dispatch: one workgroup row a listed layer, as many workgroups across as the layer
// with the most cells needs. A level's cells decide the work, not `MAX_CELLS_PER_LAYER`. The plant stage's
// dispatch is restarted here too, so the CPU writes neither.
@compute @workgroup_size(1)
fn cs_cell_args() {
    let layers = min(min(layer_rows[0], cull.layer_count), STORED_MAX_LAYERS);
    var most = 0u;
    for (var i = 0u; i < layers; i++) {
        if 1u + i >= arrayLength(&layer_rows) {
            break;
        }
        let layer = layer_rows[1u + i];
        if layer < arrayLength(&cell_handles) {
            most = max(most, min(cell_handles[layer].y, STORED_MAX_CELLS_PER_LAYER));
        }
    }
    atomicStore(&work[W_CELLS_DISPATCH], (most + WG_SIZE - 1u) / WG_SIZE);
    atomicStore(&work[W_CELLS_DISPATCH + 1u], layers);
    atomicStore(&work[W_CELLS_DISPATCH + 2u], 1u);
    // The plant stage's dispatch starts empty: x is raised by the cell stage, y and z stay 1.
    atomicStore(&cell_args[0], 0u);
    atomicStore(&cell_args[1], 1u);
    atomicStore(&cell_args[2], 1u);
    atomicStore(&cell_args[3], 0u);
}

// A cell as the cull tests it: the sphere around its box (from the lowest base to the tallest plant), and
// the box widened by how far the layer's widest type reaches past its base. Every plant the plant test
// would keep is inside the box, and no plant of the cell reaches farther than `margin` from its centre.
struct StoredCellBounds {
    center: vec3<f32>,
    radius: f32,
    box_half: vec3<f32>,
    margin: f32,
}

fn stored_cell_bounds(layer: u32, cell: StoredCell) -> StoredCellBounds {
    let half = cell.edge * 0.5;
    let rise = (cell.top_y - cell.min_y) * 0.5;
    let center = vec3<f32>(
        (f32(cell.coord.x) + 0.5) * cell.edge,
        cell.min_y + rise,
        (f32(cell.coord.y) + 0.5) * cell.edge,
    ) - cull.origin.xyz;
    let margin = stored_cell_margin(stored_layer_spread(layer), cell.top_y - cell.min_y);
    // Plants that do not stand upright reach farther, below their bases too.
    let form = stored_form(cell);
    let lean = stored_cell_lean(form, cell.top_y - cell.min_y);
    // Leaning plants reach farther sideways by up to the lean times the tallest one.
    let bend = cull.sway_lean * (cell.top_y - cell.min_y);
    return StoredCellBounds(
        center,
        sqrt(2.0 * half * half + rise * rise) + bend + select(margin + lean, 0.0, form == 0u),
        vec3<f32>(half + margin + bend, rise + margin, half + margin + bend) + vec3<f32>(lean + select(0.0, bend, form != 0u)),
        margin,
    );
}

// Lists a surviving cell for the plant stage.
fn stored_list_cell(layer: u32, at: u32) {
    let slot = atomicAdd(&cell_args[3], 1u);
    if slot < cull.cell_capacity {
        cell_list[slot] = vec2<u32>(layer, at);
        atomicMax(&cell_args[0], slot + 1u);
    }
    atomicAdd(&counters[C_CELLS], 1u);
}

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
    // One lane writes the shared planes: FXC rejects 64 lanes writing them (X3695).
    if lane == 0u {
        publish_frustum_planes();
    }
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
    let bounds = stored_cell_bounds(layer, cell);
    let away = distance(bounds.center, cameras[0].position_near.xyz);
    let slack = stored_pixel(away + bounds.radius);
    if !sphere_visible(bounds.center, bounds.radius + slack) {
        return;
    }
    if cull.draw_distance > 0.0 && away - bounds.radius > cull.draw_distance {
        return;
    }
    // The sphere of a flat cell is many times its height: the box rejects the cells above, below and
    // beside the view that the sphere lets through.
    for (var p = 0u; p < 5u; p++) {
        if stored_box_outside(wg_planes[p], bounds.center, bounds.box_half + vec3<f32>(slack)) {
            return;
        }
    }
    // Every plant of the cell is past its kind's draw distance.
    if away - bounds.radius >= stored_layer_end(layer) {
        atomicAdd(&work[W_ENDED], cell.count);
        return;
    }
    // A cell the last frame's depth hid is set aside for the second half, which lists it unless this
    // frame's depth hides it too. Not a cell that can hold a plant drawn with its geometry (those are
    // listed before the second half runs), and not one the list has no room for: both are listed here.
    if cull.hiz_valid != 0u && !stored_may_be_near(bounds.margin, away - bounds.radius)
        && hiz_box_occluded(cameras[0].prev_view_proj, bounds.center - bounds.box_half, bounds.center + bounds.box_half) {
        let slot = atomicAdd(&work[W_HIDDEN_CELLS], 1u);
        if slot < arrayLength(&late_cells) {
            late_cells[slot] = vec2<u32>(layer, at);
            atomicMax(&work[W_LATE_CELLS], slot + 1u);
            return;
        }
    }
    stored_list_cell(layer, at);
}

// What the cull decided for one plant: dropped, a far point (listed from the end of the list), listed
// for the expansion (from the front), or set aside for the second half (the last frame's depth hid it).
const STORED_DROPPED: u32 = 0u;
const STORED_POINT: u32 = 1u;
const STORED_LISTED: u32 = 2u;
const STORED_DEFERRED: u32 = 3u;

struct StoredDecision {
    outcome: u32,
    entry: StoredVisible,
    // The budget bin of a plant listed near as a Clade, else `CLADE_NONE`.
    clade_bin: u32,
}

// A decision set aside, as it is listed after all: its entry without the late list's mark.
fn stored_undeferred(entry: StoredVisible) -> StoredDecision {
    let outcome = select(STORED_LISTED, STORED_POINT, (entry.kind_class & STORED_LATE_POINT) != 0u);
    return StoredDecision(outcome, StoredVisible(entry.instance, entry.cell, entry.layer, entry.kind_class & ~STORED_LATE_POINT), CLADE_NONE);
}

// Whether the depth bound at `hiz_tex`, drawn with `vp`, proves a plant's box hidden: the box round its
// sphere, `widen` times wider where the expansion draws the survivors of thinning that much wider.
fn stored_plant_hidden(vp: mat4x4<f32>, center: vec3<f32>, reach: f32, widen: f32) -> bool {
    let half_size = vec3<f32>(reach * STORED_OCCLUSION_MARGIN * widen);
    return hiz_box_occluded(vp, center - half_size, center + half_size);
}

// How much wider than its size the expansion draws a far plant of size octave `octave` that thinning kept
// (`stored_size_share`: the kept share's inverse root).
fn stored_thin_widen(octave: u32) -> f32 {
    return 1.0 / sqrt(stored_size_share(octave, cull.points.z));
}

// The decision for plant `index` (its record's index in the pool) of cell `source.y` of layer `source.x`.
// `late_stage`: the second half, deciding the plants of a cell the first half set aside. Its plants are
// tested against this frame's depth and dropped where it hides them, and none is listed near (the near
// plants' drawers have read the list): a cell that can hold a near plant is never set aside, so this
// only guards a type whose size understates its mesh.
fn stored_decide(source: vec2<u32>, cell: StoredCell, index: u32, type_base: u32, type_count: u32, late_stage: bool) -> StoredDecision {
    let layer = source.x;
    let dropped = StoredDecision(STORED_DROPPED, StoredVisible(0u, 0u, 0u, 0u), CLADE_NONE);
    let record = instances[index];
    let kind = stored_kind(record);
    if kind >= type_count {
        return dropped;
    }
    let camera = cameras[0];
    let kind_info = types[type_base + kind];
    let scale = stored_scale(record);
    let base = stored_position(record, cell, cell.edge) - cull.origin.xyz;
    // The sphere every drawer of the plant bounds it by.
    let sphere = stored_sphere(base, stored_up(index, cell, scale), scale, kind_info.radius, kind_info.height);
    let reach = sphere.w;
    let center = sphere.xyz;
    let away = distance(center, camera.position_near.xyz);
    // The lean moves no point of the plant farther than the lean times its height. (The depth tests'
    // margin, `STORED_OCCLUSION_MARGIN`, is wider than that already.)
    if !sphere_visible(center, reach + cull.sway_lean * kind_info.height * scale + stored_pixel(away)) {
        return dropped;
    }
    if cull.draw_distance > 0.0 && away - reach > cull.draw_distance {
        return dropped;
    }
    // Past the distance its kind is drawn to: neither its Clade, its impostor nor its point.
    if away >= stored_draw_end(kind_info, index) {
        atomicAdd(&wg_ended, 1u);
        return dropped;
    }
    var class_ = CLASS_NEAR;
    let ratio = mesh_impostor_switch_ratio(camera, reach, away, cull.view_height, cull.switch_pixels);
    if cull.switch_pixels > 0.0 && ratio >= 0.0 && ratio <= 1.0 + max(cull.dissolve_band, 0.0) {
        class_ = CLASS_FAR;
        if ratio > 1.0 {
            class_ = CLASS_NEAR | CLASS_FAR;
        }
    }
    if late_stage && (class_ & CLASS_NEAR) != 0u {
        class_ = CLASS_FAR;
    }
    // A plant whose impostor has no atlas (being baked or loaded, let go for its budget, or one the mesh cannot
    // have) is drawn as geometry however small it is. A virtual-geometry layer's as its Clade: its proxy or its
    // coarsest placements, counted in the Clade budget where it stands, so the nearest plants keep the budget.
    // Another layer's by the classic drawer, in the rows the plants near by size leave (`STORED_STAND_IN_FILL`).
    // In the switch's band it is all geometry, with no impostor to dissolve into. The second half cannot (the near
    // plants are drawn): a plant it recovers without an atlas shows from the next frame on.
    var filled = false;
    if cull.stand_in_slots != 0u && !late_stage && (class_ & CLASS_FAR) != 0u {
        if stored_atlas_slot(layer, kind) >= cull.stand_in_slots {
            filled = (class_ & CLASS_NEAR) == 0u;
            class_ = CLASS_NEAR;
        }
    }
    // Near plants draw as geometry. A layer that asked for virtual geometry draws its near plants as
    // their Clade (the meshes' composed plant of the type's mesh) and as nothing else: while a type's
    // Clade is not resident (being derived, cooked or streamed, or refused by its gate) or its cost is not
    // known, while the run's pipelines compile, and past the Clade budget's cut, the plant is listed far
    // (its impostor, or nothing where it has no atlas). It is never drawn as its mesh. A layer that did not ask draws
    // its near plants with the classic drawer (`stored_near.wgsl`) where the meshes hold the type's
    // sections; any other plant draws as an impostor at every distance, or nothing where it has none.
    var clade_bin = CLADE_NONE;
    if (class_ & CLASS_NEAR) != 0u {
        var held = OWNED_NONE;
        if stored_layer_draws_vg(layer) {
            if cull.origin.w == 0.0 {
                held = stored_ready_geometry(layer, kind);
                if clade_row(held) {
                    // Counted where it stands, drawn or not: the cut is found from every plant that asks.
                    let composed = owned_composed[held];
                    let as_proxy = clade_draws_proxy(composed, camera, cull.view_height, sphere, scale, cull.clade_eye.w);
                    let clusters = clade_least_clusters(composed, as_proxy);
                    let bin = clade_bin_of(distance(center, cull.clade_eye.xyz));
                    clade_count(bin, clusters);
                    if clusters != 0u && bin < atomicLoad(&clade[CLADE_CUT]) {
                        clade_bin = bin;
                    } else {
                        held = OWNED_NONE;
                    }
                } else if filled {
                    // Not a Clade: what it costs is not known, so nothing would bound a view full of them.
                    held = OWNED_NONE;
                }
            }
        } else {
            held = stored_classic_geometry(layer, kind);
            // The classic drawer's draws have one winding: a mirrored plant keeps its impostor.
            if held != OWNED_NONE && stored_mirrored(index, cell) {
                held = OWNED_NONE;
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
    var decision = dropped;
    var widen = 1.0;
    // The classic drawer alone reads the mark: a Clade's budget is by distance.
    let filler = select(0u, STORED_STAND_IN_FILL, filled && (class_ & CLASS_NEAR) != 0u && !stored_layer_draws_vg(layer));
    // A far plant under the handover size is a point, listed from the end of the list for the point
    // rasteriser and never expanded; each plant changes hands at its own size inside the band
    // (the web far field's `in_far_field`: `wpx < x (1 + band (2h - 1))`, h a hash of the plant).
    var is_point = false;
    if class_ == CLASS_FAR && cull.points.x > 0.0 {
        let h = f32(stored_rank(index * 7919u + 11u)) / 65535.0;
        is_point = width < cull.points.x * (1.0 + cull.points.y * (2.0 * h - 1.0));
    }
    if is_point {
        decision = StoredDecision(STORED_POINT, StoredVisible(index, source.y, layer, kind | (CLASS_FAR << 16u)), CLADE_NONE);
    } else {
        // Thinning by size, decided here so a thinned plant costs the list and the expansion nothing.
        if class_ == CLASS_FAR {
            let share = stored_size_share(octave, cull.points.z);
            if share < 1.0 && stored_rank(index) >= u32(share * 65536.0) {
                return dropped;
            }
            widen = stored_thin_widen(octave);
        }
        let band_octave = (stored_depth_bin_of(away) << STORED_DEPTH_BIN_SHIFT) | (octave << STORED_SIZE_SHIFT);
        decision = StoredDecision(STORED_LISTED, StoredVisible(index, source.y, layer, kind | (class_ << 16u) | filler | band_octave), clade_bin);
    }
    // Depth, for the plants no near drawer takes. The first half sets aside what the last frame's depth
    // hid; the second half drops what this frame's depth hides.
    if cull.hiz_valid != 0u && (class_ & CLASS_NEAR) == 0u {
        if late_stage {
            if stored_plant_hidden(camera.view_proj, center, reach, widen) {
                return dropped;
            }
        } else if stored_plant_hidden(camera.prev_view_proj, center, reach, widen) {
            var entry = decision.entry;
            if is_point {
                entry.kind_class = entry.kind_class | STORED_LATE_POINT;
            }
            return StoredDecision(STORED_DEFERRED, entry, CLADE_NONE);
        }
    }
    if cull.stand_in_slots != 0u && !late_stage {
        if class_ == CLASS_FAR {
            if stored_atlas_slot(layer, kind) >= cull.stand_in_slots {
                atomicAdd(&wg_missing, 1u);
            }
        } else if filled {
            atomicAdd(&wg_filled, 1u);
        }
    }
    return decision;
}

// The workgroup's share of the lists: each round of 64 plants reserves its points, its listed plants and
// the plants it sets aside with one global atomic each (lane 0), not one a plant. A forest view lists
// millions of far points a frame; one global atomic a point on a single counter serialises them in the L2.
var<workgroup> wg_count: u32;
var<workgroup> wg_points: atomic<u32>;
var<workgroup> wg_listed: atomic<u32>;
var<workgroup> wg_deferred: atomic<u32>;
var<workgroup> wg_near: atomic<u32>;
var<workgroup> wg_far: atomic<u32>;
var<workgroup> wg_missing: atomic<u32>;
var<workgroup> wg_filled: atomic<u32>;
var<workgroup> wg_ended: atomic<u32>;
var<workgroup> wg_point_base: u32;
var<workgroup> wg_listed_base: u32;
var<workgroup> wg_deferred_base: u32;
// The front of the list (listed plants) when the points were reserved: the points stop before it.
var<workgroup> wg_front: u32;

// Entries the near list holds.
fn stored_near_room() -> u32 {
    let words = arrayLength(&near_list);
    return min(STORED_NEAR_LIST_CAPACITY, words - min(words, STORED_NEAR_LIST_HEADER_WORDS));
}

// Lists a plant of `visible` in the near list. Near plants are few (each is wider than the switch size): one
// atomic each.
fn stored_list_near(slot: u32) {
    let entry = atomicAdd(&work[W_NEAR_ASKED], 1u);
    if entry < stored_near_room() {
        atomicStore(&near_list[stored_near_list_word(entry)], slot);
        atomicMax(&near_list[STORED_NEAR_LIST_COUNT_WORD], entry + 1u);
    } else {
        atomicAdd(&near_list[STORED_NEAR_LIST_OVERFLOW_WORD], 1u);
    }
}

// `kind_class` of a near plant listed far instead.
fn stored_far_instead(kind_class: u32) -> u32 {
    return (kind_class & ~(CLASS_NEAR << 16u)) | (CLASS_FAR << 16u);
}

// One round of a workgroup's listing: every lane calls it once a round with its plant's decision
// (`STORED_DROPPED` for a lane with none), in uniform control flow. `wg_near` and `wg_far` are the
// workgroup's tallies, cleared by its caller.
fn stored_list_round(lane: u32, offered: StoredDecision) {
    var decision = offered;
    let capacity = cull.visible_capacity;
    if lane == 0u {
        atomicStore(&wg_points, 0u);
        atomicStore(&wg_listed, 0u);
        atomicStore(&wg_deferred, 0u);
    }
    workgroupBarrier();
    // The plants set aside first: one the late list has no room for is listed after all.
    var rank_in_group = 0u;
    if decision.outcome == STORED_DEFERRED {
        rank_in_group = atomicAdd(&wg_deferred, 1u);
    }
    workgroupBarrier();
    if lane == 0u {
        let deferred = atomicLoad(&wg_deferred);
        var deferred_base = 0u;
        if deferred != 0u {
            deferred_base = atomicAdd(&work[W_HIDDEN_PLANTS], deferred);
            atomicMax(&work[W_LATE_PLANTS], min(deferred_base + deferred, arrayLength(&late_plants)));
        }
        wg_deferred_base = deferred_base;
    }
    workgroupBarrier();
    if decision.outcome == STORED_DEFERRED {
        let slot = wg_deferred_base + rank_in_group;
        if slot < arrayLength(&late_plants) {
            late_plants[slot] = decision.entry;
        } else {
            decision = stored_undeferred(decision.entry);
        }
    }
    rank_in_group = 0u;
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
            if decision.clade_bin != CLADE_NONE {
                // A Clade waits for this frame's cut (`cs_settle`); one the candidates have no room for is
                // listed far.
                let candidate = atomicAdd(&clade[CLADE_LISTED], 1u);
                if candidate < clade_room() {
                    atomicStore(&clade[CLADE_CANDIDATES + candidate], slot | (decision.clade_bin << CLADE_CANDIDATE_BIN_SHIFT));
                } else {
                    decision.entry.kind_class = stored_far_instead(decision.entry.kind_class);
                }
            }
            visible[slot] = decision.entry;
            let class_ = (decision.entry.kind_class >> 16u) & 3u;
            if (class_ & CLASS_NEAR) != 0u {
                atomicAdd(&wg_near, 1u);
                if decision.clade_bin == CLADE_NONE {
                    stored_list_near(slot);
                }
            }
            if (class_ & CLASS_FAR) != 0u {
                atomicAdd(&wg_far, 1u);
            }
        }
    }
}

// The workgroup's tallies into the counters, after its last round.
fn stored_tally(lane: u32, tested: u32) {
    workgroupBarrier();
    if lane == 0u {
        if tested != 0u {
            atomicAdd(&counters[C_TESTED], tested);
        }
        let near = atomicLoad(&wg_near);
        let far = atomicLoad(&wg_far);
        if near != 0u {
            atomicAdd(&counters[C_NEAR], near);
        }
        if far != 0u {
            atomicAdd(&counters[C_FAR], far);
        }
        let missing = atomicLoad(&wg_missing);
        let filled = atomicLoad(&wg_filled);
        if missing != 0u {
            atomicAdd(&work[W_MISSING], missing);
        }
        if filled != 0u {
            atomicAdd(&work[W_FILLED], filled);
        }
        let ended = atomicLoad(&wg_ended);
        if ended != 0u {
            atomicAdd(&work[W_ENDED], ended);
        }
    }
}

// The plants of the listed cell `listed_cell`, decided and listed: one workgroup a cell, rounds of 64.
fn stored_cell_plants(listed_cell: u32, lane: u32, late_stage: bool) {
    if lane == 0u {
        publish_frustum_planes();
        var count = 0u;
        if listed_cell < min(atomicLoad(&cell_args[0]), arrayLength(&cell_list)) {
            count = cells[cell_list[listed_cell].y].count;
        }
        wg_count = count;
        atomicStore(&wg_near, 0u);
        atomicStore(&wg_far, 0u);
        atomicStore(&wg_missing, 0u);
        atomicStore(&wg_filled, 0u);
        atomicStore(&wg_ended, 0u);
    }
    // A barrier too: the planes and the counters above are published.
    let count = workgroupUniformLoad(&wg_count);
    if count == 0u {
        return;
    }
    let source = cell_list[listed_cell];
    let layer = source.x;
    let cell = cells[source.y];
    let first = instance_handles[layer].x;
    let type_base = type_handles[layer].x;
    let type_count = type_handles[layer].y;
    for (var start = 0u; start < count; start += WG_SIZE) {
        var decision = StoredDecision(STORED_DROPPED, StoredVisible(0u, 0u, 0u, 0u), CLADE_NONE);
        if start + lane < count {
            decision = stored_decide(source, cell, first + stored_slot(cell, start + lane), type_base, type_count, late_stage);
        }
        stored_list_round(lane, decision);
    }
    stored_tally(lane, count);
}

@compute @workgroup_size(64)
fn cs_instances(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    stored_cell_plants(workgroup_id.x, lane, false);
}

// The Clade cut for this frame's count (the rule is at `CLADE_BINS`), and the dispatch that settles the
// Clades listed by the last one.
@compute @workgroup_size(1)
fn cs_clade() {
    let budget = min(u32(max(cull.points.w, 0.0)), CLADE_SATURATED - 1u);
    let fill = budget / 8u * CLADE_FILL + budget % 8u * CLADE_FILL / 8u;
    let low = budget / 8u * CLADE_LOW;
    let held = min(atomicLoad(&clade[CLADE_CUT]), CLADE_BINS);
    // The clusters inside the held cut, and the cut that fills the budget with the clusters inside it.
    var inside = 0u;
    var filled = 0u;
    var filled_inside = 0u;
    var sum = 0u;
    for (var b = 0u; b < CLADE_BINS; b++) {
        sum = min(sum + clade_counted(b), CLADE_SATURATED);
        if b < held {
            inside = sum;
        }
        if sum <= fill {
            filled = b + 1u;
            filled_inside = sum;
        }
    }
    var kept = inside;
    if inside > budget {
        // Over: in, this frame.
        atomicStore(&clade[CLADE_CUT], filled);
        kept = filled_inside;
    } else if (inside < low) && (filled > held) {
        // Room: out. The plants let in were listed far this frame, so they are drawn from the next.
        atomicStore(&clade[CLADE_CUT], filled);
    }
    atomicStore(&clade[CLADE_ASKED], sum);
    atomicStore(&clade[CLADE_KEPT], kept);
    let candidates = min(atomicLoad(&clade[CLADE_LISTED]), clade_room());
    atomicStore(&work[W_SETTLE_DISPATCH], min((candidates + WG_SIZE - 1u) / WG_SIZE, 65535u));
    atomicStore(&work[W_SETTLE_DISPATCH + 1u], 1u);
    atomicStore(&work[W_SETTLE_DISPATCH + 2u], 1u);
}

// A Clade the last cut listed near goes to the near drawers' list, or past this frame's cut is listed far.
// (Not thinned or drawn as a point for this one frame: from the next, the new cut lists it far like any other.)
@compute @workgroup_size(64)
fn cs_settle(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= min(atomicLoad(&clade[CLADE_LISTED]), clade_room()) {
        return;
    }
    let candidate = atomicLoad(&clade[CLADE_CANDIDATES + id.x]);
    let slot = candidate & ((1u << CLADE_CANDIDATE_BIN_SHIFT) - 1u);
    if (candidate >> CLADE_CANDIDATE_BIN_SHIFT) < atomicLoad(&clade[CLADE_CUT]) {
        stored_list_near(slot);
        return;
    }
    let kind_class = visible[slot].kind_class;
    visible[slot].kind_class = stored_far_instead(kind_class);
    atomicSub(&counters[C_NEAR], 1u);
    if ((kind_class >> 16u) & CLASS_FAR) == 0u {
        atomicAdd(&counters[C_FAR], 1u);
    }
}

// ── The second half: this frame's depth is bound at `hiz_tex` ─────────────────────────────────

// Cells and plants the late lists hold.
fn stored_late_cells() -> u32 {
    return min(atomicLoad(&work[W_LATE_CELLS]), arrayLength(&late_cells));
}

fn stored_late_plants() -> u32 {
    return min(atomicLoad(&work[W_LATE_PLANTS]), arrayLength(&late_plants));
}

// The late stages' dispatches, and the cell list restarted for the cells this frame's depth shows.
@compute @workgroup_size(1)
fn cs_late_args() {
    atomicStore(&work[W_LATE_CELLS_DISPATCH], min((stored_late_cells() + WG_SIZE - 1u) / WG_SIZE, 65535u));
    atomicStore(&work[W_LATE_CELLS_DISPATCH + 1u], 1u);
    atomicStore(&work[W_LATE_CELLS_DISPATCH + 2u], 1u);
    atomicStore(&work[W_LATE_PLANTS_DISPATCH], min((stored_late_plants() + WG_SIZE - 1u) / WG_SIZE, 65535u));
    atomicStore(&work[W_LATE_PLANTS_DISPATCH + 1u], 1u);
    atomicStore(&work[W_LATE_PLANTS_DISPATCH + 2u], 1u);
    atomicStore(&cell_args[0], 0u);
    atomicStore(&cell_args[1], 1u);
    atomicStore(&cell_args[2], 1u);
    atomicStore(&cell_args[3], 0u);
}

// A cell set aside is listed unless this frame's depth hides its box too.
@compute @workgroup_size(64)
fn cs_late_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= stored_late_cells() {
        return;
    }
    let source = late_cells[id.x];
    let bounds = stored_cell_bounds(source.x, cells[source.y]);
    if hiz_box_occluded(cameras[0].view_proj, bounds.center - bounds.box_half, bounds.center + bounds.box_half) {
        return;
    }
    atomicAdd(&work[W_RECOVERED_CELLS], 1u);
    stored_list_cell(source.x, source.y);
}

// The plants of the recovered cells: decided as the first half decides them, less the ones this frame's
// depth hides.
@compute @workgroup_size(64)
fn cs_late_instances(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    stored_cell_plants(workgroup_id.x, lane, true);
}

// A plant set aside is listed, as the first half decided it, unless this frame's depth hides its box too.
// One round of the listing a workgroup.
@compute @workgroup_size(64)
fn cs_late_plants(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if lane == 0u {
        atomicStore(&wg_near, 0u);
        atomicStore(&wg_far, 0u);
        atomicStore(&wg_missing, 0u);
        atomicStore(&wg_filled, 0u);
        atomicStore(&wg_ended, 0u);
    }
    var decision = StoredDecision(STORED_DROPPED, StoredVisible(0u, 0u, 0u, 0u), CLADE_NONE);
    let at = workgroup_id.x * WG_SIZE + lane;
    if at < stored_late_plants() {
        let held = late_plants[at];
        let record = instances[held.instance];
        let cell = cells[held.cell];
        let kind_info = types[type_handles[held.layer].x + (held.kind_class & 0xffffu)];
        let scale = stored_scale(record);
        let base = stored_position(record, cell, cell.edge) - cull.origin.xyz;
        let sphere = stored_sphere(base, stored_up(held.instance, cell, scale), scale, kind_info.radius, kind_info.height);
        var widen = 1.0;
        if (held.kind_class & STORED_LATE_POINT) == 0u {
            widen = stored_thin_widen((held.kind_class >> STORED_SIZE_SHIFT) & 0xfu);
        }
        if !stored_plant_hidden(cameras[0].view_proj, sphere.xyz, sphere.w, widen) {
            decision = stored_undeferred(held);
            atomicAdd(&work[W_RECOVERED_PLANTS], 1u);
        }
    }
    stored_list_round(lane, decision);
    stored_tally(lane, 0u);
}
