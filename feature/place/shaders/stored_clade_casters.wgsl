//!use helio_prelude
//!use helio_foliage_stored
//!use mesh_instance_record
//!use helio_foliage_stored_visible
//!use helio_foliage_stored_geometry
//!use helio_foliage_stored_layers
//!use mesh_owned_geometry
//!use mesh_impostor_ready
//!use mesh_owned_composed
//!use mesh_representation
//!use helio_foliage_clade_caster

// The stored plants that cast the sun's shadow from their clusters (`stored_casts_clade`), listed
// around a held eye point with no frustum test: a plant behind the camera shades what is in front
// of it. The list is the cull's own form (`StoredVisible`, every plant NEAR), so the virtual-geometry
// expansion (`stored_vg.wgsl`) turns it into the composed instances the shadow faces are drawn from.
//
//   cs_begin    one lane   the counters and the next stage's dispatch, cleared
//   cs_cells    one lane a cell, one workgroup row a layer -> cell_list, cell_args
//   cs_plants   one workgroup a surviving cell             -> visible, counters

// `CladeListParams` (Rust).
struct CladeListParams {
    // Layers to visit (the length of `layer_rows`, bounded).
    layer_count: u32,
    // Entries `visible` holds, and cells `cell_list` holds.
    visible_capacity: u32,
    cell_capacity: u32,
    // The view's height in pixels and the impostor switch size in them.
    view_height: f32,
    // The frame's world origin, and the switch size in `w`.
    origin: vec4<f32>,
    // The held eye, frame space; w: the switch size in pixels.
    eye: vec4<f32>,
}

const WG_SIZE: u32 = 64u;

@group(0) @binding(0)  var<uniform> job: CladeListParams;
@group(0) @binding(1)  var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(2)  var<storage, read> instance_handles: array<vec2<u32>>;
@group(0) @binding(3)  var<storage, read> cells: array<StoredCell>;
@group(0) @binding(4)  var<storage, read> cell_handles: array<vec2<u32>>;
@group(0) @binding(5)  var<storage, read> types: array<StoredType>;
@group(0) @binding(6)  var<storage, read> type_handles: array<vec2<u32>>;
@group(0) @binding(7)  var<storage, read> layer_rows: array<u32>;
@group(0) @binding(8)  var<storage, read> layer_flags: array<u32>;
@group(0) @binding(9)  var<storage, read> layer_flag_handles: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read> type_geometry: array<StoredTypeGeometry>;
@group(0) @binding(11) var<storage, read> owned_geometry: array<OwnedGeometry>;
@group(0) @binding(12) var<storage, read> owned_composed: array<OwnedComposed>;
@group(0) @binding(13) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(14) var<storage, read_write> cell_list: array<vec2<u32>>;
// The next stage's dispatch: x = surviving cells, y = z = 1; then the count of surviving cells.
@group(0) @binding(15) var<storage, read_write> cell_args: array<atomic<u32>, 4>;
@group(0) @binding(16) var<storage, read_write> counters: array<atomic<u32>, 8>;
@group(0) @binding(17) var<storage, read_write> visible: array<StoredVisible>;

@compute @workgroup_size(1)
fn cs_begin() {
    atomicStore(&cell_args[0], 0u);
    atomicStore(&cell_args[1], 1u);
    atomicStore(&cell_args[2], 1u);
    atomicStore(&cell_args[3], 0u);
    for (var word = 0u; word < 8u; word++) {
        atomicStore(&counters[word], 0u);
    }
}

@compute @workgroup_size(64)
fn cs_cells(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if workgroup_id.y >= job.layer_count || workgroup_id.y >= layer_rows[0] {
        return;
    }
    let layer = layer_rows[1u + workgroup_id.y];
    if !stored_layer_draws_vg(layer) {
        return;
    }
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
    // The sphere the cull bounds the cell by, its margin the widest plant's reach.
    let half = cell.edge * 0.5;
    let rise = (cell.top_y - cell.min_y) * 0.5;
    let center = vec3<f32>(
        (f32(cell.coord.x) + 0.5) * cell.edge,
        cell.min_y + rise,
        (f32(cell.coord.y) + 0.5) * cell.edge,
    ) - job.origin.xyz;
    let margin = stored_cell_margin(stored_layer_spread(layer), cell.top_y - cell.min_y)
        + stored_cell_lean(stored_form(cell), cell.top_y - cell.min_y);
    let radius = sqrt(2.0 * half * half + rise * rise) + select(margin, 0.0, stored_form(cell) == 0u);
    // No plant of the cell is nearer than the cell's sphere, nor wider than its margin.
    let nearest = max(distance(center, job.eye.xyz) - radius, 0.0);
    let widest = max(margin, radius);
    let ratio = mesh_impostor_switch_ratio(cameras[0], widest, nearest, job.view_height, job.eye.w);
    if job.eye.w > 0.0 && ratio >= 0.0 && ratio <= 1.0 {
        return;
    }
    if nearest >= stored_layer_end(layer) {
        return;
    }
    let slot = atomicAdd(&cell_args[3], 1u);
    if slot < job.cell_capacity {
        cell_list[slot] = vec2<u32>(layer, at);
        atomicMax(&cell_args[0], slot + 1u);
    }
    atomicAdd(&counters[C_CELLS], 1u);
}

@compute @workgroup_size(64)
fn cs_plants(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let entry = workgroup_id.x;
    if entry >= atomicLoad(&cell_args[0]) {
        return;
    }
    let source = cell_list[entry];
    let layer = source.x;
    let cell = cells[source.y];
    let first = instance_handles[layer].x;
    let type_base = type_handles[layer].x;
    let type_count = type_handles[layer].y;
    for (var i = lane; i < cell.count; i += WG_SIZE) {
        let instance = first + stored_slot(cell, i);
        let record = instances[instance];
        let kind = stored_kind(record);
        if kind >= type_count {
            continue;
        }
        let info = types[type_base + kind];
        let scale = stored_scale(record);
        let base = stored_position(record, cell, cell.edge) - job.origin.xyz;
        let sphere = stored_sphere(base, stored_up(instance, cell, scale), scale, info.radius, info.height);
        if !stored_casts_clade(layer, kind, info, instance, sphere, job.eye.xyz, job.view_height, job.eye.w) {
            continue;
        }
        let slot = atomicAdd(&counters[C_VISIBLE], 1u);
        if slot >= job.visible_capacity {
            atomicAdd(&counters[C_OVERFLOW], 1u);
            continue;
        }
        visible[slot] = StoredVisible(instance, source.y, layer, kind | (CLASS_NEAR << 16u));
    }
}
