//!use helio_prelude
//!use shadow_atlas
//!use mesh_frustum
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

// Stored foliage as casters of the sun's shadow faces. The stored plants have no entity, so
// the mesh shadow drawer's caster lists (built from the object batch) never hold them; it asks
// this source, for each static face it draws, to list the plants the face's frustum reaches
// (`helio_mesh_api::ShadowCasterSource`). The list is in the cull's own form (`StoredVisible`,
// every plant FAR), so the impostor expansion (`stored_expand.wgsl`, one band) turns it into the
// rows and draws the impostor shadow caster marches into the face's depth.
//
//   cs_begin    one lane   the face's counters and the next stage's dispatch, cleared
//   cs_cells    one lane a cell, one workgroup row a layer -> cell_list, cell_args
//   cs_plants   one workgroup a surviving cell             -> visible, counters
//
// What a face reaches is the shadow drawer's own test for its casters: a sphere against the
// face's six planes (`mesh_frustum`), so a plant outside the camera's view still shades what
// it stands over. Only a sun's face (orthographic) is listed: a perspective face lists nothing,
// and a face whose layer is not gated on (`gate`, tested against the face's dirty bits as the
// drawer's own casters are) lists nothing.

// One job of a frame: `ShadowCullParams` (Rust), at a dynamic offset of 256 bytes.
struct ShadowCullParams {
    // The face's row in `shadow_matrices`, and the dirty bit its layer is gated on (0: always).
    face: u32,
    gate: u32,
    // Layers to visit (the length of `layer_rows`, bounded).
    layer_count: u32,
    // Entries `visible` holds, and cells `cell_list` holds.
    visible_capacity: u32,
    cell_capacity: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    // The frame's world origin: plants are in world metres, the faces relative to it.
    origin: vec4<f32>,
    // xyz: the point the plants' draw distances are measured from, frame space (held, `stored_shadow.rs`),
    // w: how much farther than its own distance a plant casts, so that none in view lacks its shadow while the
    // point is held.
    eye: vec4<f32>,
    // The cluster casters' held eye, frame space, and the impostor switch in pixels; w under 0: the
    // faces hold none, so every plant is listed (`stored_clade_casters.rs`).
    clade_eye: vec4<f32>,
    // x: the view's height in pixels.
    clade_view: vec4<f32>,
}

const WG_SIZE: u32 = 64u;

@group(0) @binding(0)  var<uniform> job: ShadowCullParams;
@group(0) @binding(1)  var<storage, read> shadow_matrices: array<LightMatrix>;
@group(0) @binding(2)  var<storage, read> face_dirty: array<u32>;
@group(0) @binding(3)  var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(4)  var<storage, read> instance_handles: array<vec2<u32>>;
@group(0) @binding(5)  var<storage, read> cells: array<StoredCell>;
@group(0) @binding(6)  var<storage, read> cell_handles: array<vec2<u32>>;
@group(0) @binding(7)  var<storage, read> types: array<StoredType>;
@group(0) @binding(8)  var<storage, read> type_handles: array<vec2<u32>>;
// The layers to visit: word 0 their count, then their rows (`foliage_stored_layer_rows`).
@group(0) @binding(9)  var<storage, read> layer_rows: array<u32>;
@group(0) @binding(10) var<storage, read_write> cell_list: array<vec2<u32>>;
// The next stage's dispatch: x = surviving cells, y = z = 1; then the count of surviving cells.
@group(0) @binding(11) var<storage, read_write> cell_args: array<atomic<u32>, 4>;
@group(0) @binding(12) var<storage, read_write> counters: array<atomic<u32>, 8>;
@group(0) @binding(13) var<storage, read_write> visible: array<StoredVisible>;
@group(0) @binding(14) var<storage, read> layer_flags: array<u32>;
@group(0) @binding(15) var<storage, read> layer_flag_handles: array<vec2<u32>>;
@group(0) @binding(16) var<storage, read> type_geometry: array<StoredTypeGeometry>;
@group(0) @binding(17) var<storage, read> owned_geometry: array<OwnedGeometry>;
@group(0) @binding(18) var<storage, read> owned_composed: array<OwnedComposed>;
@group(0) @binding(19) var<storage, read> cameras: array<Camera, 2>;

// Whether the job's face is a sun's, and listed this frame.
fn face_listed() -> bool {
    if job.face >= arrayLength(&shadow_matrices) {
        return false;
    }
    if job.gate != 0u && (job.face >= arrayLength(&face_dirty) || (face_dirty[job.face] & job.gate) == 0u) {
        return false;
    }
    let m = shadow_matrices[job.face].mat;
    let row = vec3<f32>(m[0][3], m[1][3], m[2][3]);
    return dot(row, row) <= 1e-12;
}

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
    if workgroup_id.y >= job.layer_count || workgroup_id.y >= layer_rows[0] || !face_listed() {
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
    ) - job.origin.xyz;
    let margin = stored_cell_margin(stored_layer_spread(layer), cell.top_y - cell.min_y)
        + stored_cell_lean(stored_form(cell), cell.top_y - cell.min_y);
    let radius = sqrt(2.0 * half * half + rise * rise) + select(margin, 0.0, stored_form(cell) == 0u);
    let planes = extract_frustum_planes(shadow_matrices[job.face].mat);
    if !sphere_vs_frustum(center, radius, planes) {
        return;
    }
    // The sphere of a flat cell is many times its height: the box, widened by how far the layer's widest type
    // reaches past its base, holds every plant's sphere and rejects more of the cells the face never reaches.
    let box_half = vec3<f32>(half + margin, rise + margin, half + margin);
    for (var p = 0u; p < 6u; p++) {
        if stored_box_outside(planes[p], center, box_half) {
            return;
        }
    }
    if distance(center, job.eye.xyz) - radius >= stored_layer_end(layer) + job.eye.w {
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
    let planes = extract_frustum_planes(shadow_matrices[job.face].mat);
    var tested = 0u;
    for (var i = lane; i < cell.count; i += WG_SIZE) {
        tested += 1u;
        let instance = first + stored_slot(cell, i);
        let record = instances[instance];
        let kind = stored_kind(record);
        if kind >= type_count {
            continue;
        }
        let info = types[type_base + kind];
        if (info.options & STORED_TYPE_NO_SHADOW) != 0u {
            continue;
        }
        let scale = stored_scale(record);
        let base = stored_position(record, cell, cell.edge) - job.origin.xyz;
        // The sphere the impostor expansion draws the plant by (`stored_sphere`).
        let sphere = stored_sphere(base, stored_up(instance, cell, scale), scale, info.radius, info.height);
        if !sphere_vs_frustum(sphere.xyz, sphere.w, planes) {
            continue;
        }
        // A plant past its kind's draw distance casts nothing.
        if distance(sphere.xyz, job.eye.xyz) >= stored_draw_end(info, instance) + job.eye.w {
            continue;
        }
        // Its clusters cast it.
        if job.clade_eye.w >= 0.0 && stored_casts_clade(layer, kind, info, instance, sphere,
            job.clade_eye.xyz, job.clade_view.x, job.clade_eye.w) {
            continue;
        }
        let slot = atomicAdd(&counters[C_VISIBLE], 1u);
        if slot >= job.visible_capacity {
            atomicAdd(&counters[C_OVERFLOW], 1u);
            continue;
        }
        // Far, in the first band: a face has no distance to order its draws by, and no octave
        // to thin by (the expansion runs with thinning off).
        visible[slot] = StoredVisible(instance, source.y, layer, kind | (CLASS_FAR << 16u));
        atomicAdd(&counters[C_FAR], 1u);
    }
    if tested != 0u {
        atomicAdd(&counters[C_TESTED], tested);
    }
}
