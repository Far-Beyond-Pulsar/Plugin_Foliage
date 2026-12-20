//!use helio_foliage_stored
//!use helio_foliage_stored_visible
//!use helio_foliage_stored_geometry
//!use mesh_owned_geometry
//!use mesh_impostor_ready
//!use mesh_object_row
//!use helio_vg_format
//!use mesh_owned_composed

// Stored foliage near the camera as virtual-geometry instances
// (`helio_mesh_api::VgRun::FOLIAGE`). Reads the plants the cull listed with
// CLASS_NEAR (`stored_cull.wgsl`: only layers that asked for virtual geometry
// and types whose asset is resident are listed near) and writes, for the
// meshes' virtual-geometry run, one `VgInstance` a plant and one object row a
// material section: the type's section template (material, draw parameters,
// flags) with the plant's placement, normal matrix and bounding sphere. A lane
// a listed plant, never a loop over the file; the cost follows the plants in
// view.
//
//   cs_args  one lane   the list's length -> the dispatch of the next stage
//   cs_list  a lane a listed plant -> instance, object rows
//   cs_compose_args  one lane   the composed plants queued -> the next dispatch
//   cs_compose       a workgroup a composed plant, lanes over its placements
//                    -> one composed instance and object rows a placement
//
// Rows past the capacities are dropped and counted (`work[W_OVERFLOW]`); the
// totals asked for are in `work[W_INSTANCES]` and `work[W_OBJECTS]`, which the
// host reads back a frame or two later to grow the buffers.

struct VgExpandUniforms {
    // Entries the visible list holds.
    visible_capacity: u32,
    // Rows of `out_instances`.
    instance_capacity: u32,
    // Rows of `out_objects`.
    object_capacity: u32,
    _pad: u32,
    // The frame's world origin: rows are frame-relative like every other drawer's.
    origin: vec4<f32>,
}

@group(0) @binding(0) var<uniform> expand: VgExpandUniforms;
@group(0) @binding(1) var<storage, read> visible: array<StoredVisible>;
@group(0) @binding(2) var<storage, read> counters: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(4) var<storage, read> cells: array<StoredCell>;
@group(0) @binding(5) var<storage, read> types: array<StoredType>;
@group(0) @binding(6) var<storage, read> type_handles: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> type_geometry: array<StoredTypeGeometry>;
@group(0) @binding(8) var<storage, read> owned_geometry: array<OwnedGeometry>;
// The sections' object row templates (`helio_mesh_api::OWNED_GEOMETRY_SECTIONS`).
@group(0) @binding(9) var<storage, read> section_rows: array<StaticObjectRow>;
@group(0) @binding(10) var<storage, read> layer_flags: array<u32>;
@group(0) @binding(11) var<storage, read> layer_flag_handles: array<vec2<u32>>;
// The stage's words (the W_* below): the next dispatch, then counters.
@group(0) @binding(12) var<storage, read_write> work: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> out_instances: array<VgInstance>;
@group(0) @binding(14) var<storage, read_write> out_objects: array<StaticObjectRow>;
// The meshes' composed plants (`helio_mesh_api::OWNED_COMPOSED`, one a row of `owned_geometry`) and
// their placements (`OWNED_PLACEMENTS`); a stand-in row of zeros while none is published.
@group(0) @binding(15) var<storage, read> owned_composed: array<OwnedComposed>;
@group(0) @binding(16) var<storage, read> owned_placements: array<OwnedPlacement>;
// The composed plants listed this frame, for `cs_compose`.
@group(0) @binding(17) var<storage, read_write> jobs: array<ComposeJob>;

const LANES: u32 = 64u;
// Workgroups a dispatch has along x (`maxComputeWorkgroupsPerDimension`'s floor).
const GROUPS_X: u32 = 65535u;

// `work`'s words.
const W_NEXT_DISPATCH: u32 = 0u;
const W_INSTANCES: u32 = 4u;
const W_OBJECTS: u32 = 5u;
const W_OVERFLOW: u32 = 6u;
const W_LISTED: u32 = 7u;
// Composed plants queued, then the compose stage's dispatch (three words).
const W_JOBS: u32 = 8u;
const W_COMPOSE_DISPATCH: u32 = 9u;

// Plants the list holds, whatever the cull counted past its capacity.
fn plants_listed() -> u32 {
    return min(counters[C_VISIBLE], min(expand.visible_capacity, arrayLength(&visible)));
}

// A matrix as the object row holds it: an array of columns.
fn columns_of(m: mat4x4<f32>) -> array<array<f32, 4>, 4> {
    return array<array<f32, 4>, 4>(
        array<f32, 4>(m[0].x, m[0].y, m[0].z, m[0].w),
        array<f32, 4>(m[1].x, m[1].y, m[1].z, m[1].w),
        array<f32, 4>(m[2].x, m[2].y, m[2].z, m[2].w),
        array<f32, 4>(m[3].x, m[3].y, m[3].z, m[3].w),
    );
}

@compute @workgroup_size(1)
fn cs_args() {
    let groups = (plants_listed() + LANES - 1u) / LANES;
    atomicStore(&work[W_NEXT_DISPATCH], min(groups, GROUPS_X));
    atomicStore(&work[W_NEXT_DISPATCH + 1u], max((groups + GROUPS_X - 1u) / GROUPS_X, 1u));
    atomicStore(&work[W_NEXT_DISPATCH + 2u], 1u);
}

@compute @workgroup_size(64)
fn cs_list(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let entry = (workgroup.y * GROUPS_X + workgroup.x) * LANES + lane;
    if entry >= plants_listed() {
        return;
    }
    let v = visible[entry];
    // The geometry draws the near plants; the band's far bit is the impostor's.
    let class_bits = v.kind_class >> 16u;
    if (class_bits & CLASS_NEAR) == 0u {
        return;
    }
    // A layer that did not ask for virtual geometry draws its near plants with the classic drawer,
    // and so does a Clade past the frame's Clade budget (`CLASS_CLASSIC`, `stored_cull.wgsl`).
    if !stored_layer_draws_vg(v.layer) || (class_bits & CLASS_CLASSIC) != 0u {
        return;
    }
    let found = stored_ready_geometry(v.layer, v.kind_class & 0xffffu);
    if found == OWNED_NONE {
        return;
    }
    // A plant drawn as its placements (a Clade): reserved here, written by `cs_compose`.
    if found < arrayLength(&owned_composed) && owned_composed[found].placement_count > 0u {
        if !queue_composed(entry, found, owned_composed[found]) {
            atomicAdd(&work[W_OVERFLOW], 1u);
        }
        return;
    }
    let geometry = owned_geometry[found];
    let sections = min(geometry.section_count, VG_INST_SECTION_MASK);
    let slot = atomicAdd(&work[W_INSTANCES], 1u);
    let first = atomicAdd(&work[W_OBJECTS], sections);
    if slot >= expand.instance_capacity || first + sections > expand.object_capacity
        || first + sections > arrayLength(&out_objects) || slot >= arrayLength(&out_instances)
        || geometry.section_first + sections > arrayLength(&section_rows) {
        atomicAdd(&work[W_OVERFLOW], 1u);
        return;
    }

    let record = instances[v.instance];
    let cell = cells[v.cell];
    let info = types[type_handles[v.layer].x + stored_kind(record)];
    let position = stored_position(record, cell, cell.edge) - expand.origin.xyz;
    let model = stored_model(record, position);
    let scale = stored_scale(record);
    let inverse = 1.0 / max(scale * scale, 1e-12);
    let sphere = stored_sphere(position, scale, info.radius, info.height);
    for (var s = 0u; s < sections; s++) {
        var object = section_rows[geometry.section_first + s];
        object.transform = columns_of(model);
        // No motion of its own: a plant stands still.
        object.prev_transform = object.transform;
        object.normal_mat = array<array<f32, 4>, 3>(
            array<f32, 4>(model[0].x * inverse, model[0].y * inverse, model[0].z * inverse, 0.0),
            array<f32, 4>(model[1].x * inverse, model[1].y * inverse, model[1].z * inverse, 0.0),
            array<f32, 4>(model[2].x * inverse, model[2].y * inverse, model[2].z * inverse, 0.0),
        );
        object.bounds = array<f32, 4>(sphere.x, sphere.y, sphere.z, sphere.w);
        out_objects[first + s] = object;
    }
    // Plants inside the switch's dissolve band are also the impostor's: the
    // geometry keeps its share of each pixel (`VG_INST_IMPOSTOR`, tested
    // against the object row's bounds, the sphere the impostor dithers by).
    var flags = VG_INST_ENABLED | VG_INST_CONE_CULL | (sections << VG_INST_SECTION_SHIFT);
    if (class_bits & CLASS_FAR) != 0u {
        flags = flags | VG_INST_IMPOSTOR;
    }
    out_instances[slot] = VgInstance(geometry.asset_slot, flags, geometry.lod_error_scale, first);
    atomicAdd(&work[W_LISTED], 1u);
}

// ── Composed plants (`helio_mesh_api::OWNED_COMPOSED`) ─────────────────────
// A type whose mesh has a resident cooked plant is drawn as its placements:
// `cs_list` reserves the plant's instances and object rows in one step and
// queues a job; `cs_compose` (a workgroup a job, its lanes over the
// placements) writes per placement one `VG_INST_COMPOSED` instance and one
// object row a section: the section's template placed by the plant's model
// times the placement, `first_index` the prototype's first part row and
// `index_count` the placement's first rank (`helio_vg_format::composed`). The
// rows' bounds are the plant's sphere, so a composed plant dissolves into its
// impostor as one plant does.

struct ComposeJob {
    // The listed entry (`visible`).
    entry: u32,
    // The plant's first instance and object row.
    first_instance: u32,
    first_object: u32,
    // The owned geometry row.
    geometry: u32,
}

// Listed plants of a composed type: reserve and queue. Returns false when
// they do not fit (counted as an overflow).
fn queue_composed(entry: u32, found: u32, composed: OwnedComposed) -> bool {
    let slot = atomicAdd(&work[W_INSTANCES], composed.placement_count);
    let first = atomicAdd(&work[W_OBJECTS], composed.object_rows);
    if slot + composed.placement_count > expand.instance_capacity
        || slot + composed.placement_count > arrayLength(&out_instances)
        || first + composed.object_rows > expand.object_capacity
        || first + composed.object_rows > arrayLength(&out_objects) {
        return false;
    }
    let job = atomicAdd(&work[W_JOBS], 1u);
    if job >= arrayLength(&jobs) {
        return false;
    }
    jobs[job] = ComposeJob(entry, slot, first, found);
    return true;
}

@compute @workgroup_size(1)
fn cs_compose_args() {
    let jobs_listed = min(atomicLoad(&work[W_JOBS]), arrayLength(&jobs));
    atomicStore(&work[W_COMPOSE_DISPATCH], min(jobs_listed, GROUPS_X));
    atomicStore(&work[W_COMPOSE_DISPATCH + 1u], max((jobs_listed + GROUPS_X - 1u) / GROUPS_X, 1u));
    atomicStore(&work[W_COMPOSE_DISPATCH + 2u], 1u);
}

@compute @workgroup_size(64)
fn cs_compose(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = workgroup.y * GROUPS_X + workgroup.x;
    if index >= min(atomicLoad(&work[W_JOBS]), arrayLength(&jobs)) {
        return;
    }
    let job = jobs[index];
    let v = visible[job.entry];
    let class_bits = v.kind_class >> 16u;
    let composed = owned_composed[job.geometry];
    let geometry = owned_geometry[job.geometry];
    let record = instances[v.instance];
    let cell = cells[v.cell];
    let info = types[type_handles[v.layer].x + stored_kind(record)];
    let position = stored_position(record, cell, cell.edge) - expand.origin.xyz;
    let plant = stored_model(record, position);
    let sphere = stored_sphere(position, stored_scale(record), info.radius, info.height);
    var flags = VG_INST_ENABLED | VG_INST_CONE_CULL | VG_INST_COMPOSED;
    if (class_bits & CLASS_FAR) != 0u {
        flags = flags | VG_INST_IMPOSTOR;
    }
    for (var p = lane; p < composed.placement_count; p += LANES) {
        let placement = owned_placements[composed.placement_first + p];
        let slot = job.first_instance + p;
        let sections = min(placement.section_count, VG_INST_SECTION_MASK);
        if placement.asset_slot == OWNED_NOT_READY || sections == 0u
            || placement.section_first + sections > arrayLength(&section_rows) {
            // A disabled row (the instances were cleared).
            continue;
        }
        let model = plant * owned_placement_matrix(placement);
        // The normal matrix: the inverse transpose of the model's 3x3.
        let m3 = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
        let n3 = transpose(inverse3(m3));
        let first = job.first_object + placement.object_offset;
        for (var s = 0u; s < sections; s++) {
            var object = section_rows[placement.section_first + s];
            object.transform = columns_of(model);
            object.prev_transform = object.transform;
            object.normal_mat = array<array<f32, 4>, 3>(
                array<f32, 4>(n3[0].x, n3[0].y, n3[0].z, 0.0),
                array<f32, 4>(n3[1].x, n3[1].y, n3[1].z, 0.0),
                array<f32, 4>(n3[2].x, n3[2].y, n3[2].z, 0.0),
            );
            object.bounds = array<f32, 4>(sphere.x, sphere.y, sphere.z, sphere.w);
            object.first_index = placement.parts_base;
            object.index_count = placement.rank_base;
            out_objects[first + s] = object;
        }
        out_instances[slot] = VgInstance(placement.asset_slot, flags | (sections << VG_INST_SECTION_SHIFT),
            geometry.lod_error_scale, first);
    }
}

fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {
    let a = m[0];
    let b = m[1];
    let c = m[2];
    let r0 = cross(b, c);
    let r1 = cross(c, a);
    let r2 = cross(a, b);
    let det = dot(a, r0);
    let inv_det = select(0.0, 1.0 / det, abs(det) > 1.0e-20);
    return transpose(mat3x3<f32>(r0, r1, r2)) * inv_det;
}
