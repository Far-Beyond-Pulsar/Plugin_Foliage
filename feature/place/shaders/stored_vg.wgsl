//!use helio_prelude
//!use helio_foliage_stored
//!use mesh_instance_record
//!use helio_foliage_stored_visible
//!use helio_foliage_stored_geometry
//!use helio_foliage_stored_layers
//!use helio_foliage_visibility
//!use mesh_owned_geometry
//!use mesh_impostor_ready
//!use mesh_object_row
//!use helio_vg_format
//!use mesh_owned_composed
//!use mesh_crown_sky
//!use mesh_clade_form
//!use helio_foliage_clade
//!use frame_wind
//!use helio_foliage_sway
//!use helio_foliage_stored_sway

// Stored foliage near the camera as virtual-geometry instances
// (`helio_mesh_api::VgPublished`). Reads the plants the cull listed with
// CLASS_NEAR (`stored_cull.wgsl`: only layers that asked for virtual geometry
// and types whose asset is resident are listed near) and writes, for the
// meshes' virtual-geometry run, `VgInstance` rows and one object row a
// material section: the section's template (material, draw parameters, flags)
// with the placement, normal matrix and the plant's bounding sphere.
//
// A plant is one of three things:
//   an ordinary type   one instance of its asset;
//   a composed type (`helio_mesh_api::OWNED_COMPOSED`), small on screen
//                      one instance of its proxy (the whole plant as a few
//                      clusters), where the proxy's error is under
//                      `cull.limits.y` pixels (`clade_draws_proxy`);
//   a composed type, otherwise
//                      one `VG_INST_COMPOSED` instance a placement that passes
//                      the frustum, the last frame's depth pyramid and the
//                      size floor (`placement_hidden`).
//
//   cs_args          one lane   the plants to read -> the dispatch of cs_list
//   cs_list          a lane a near plant -> instance and object rows, or a job
//   cs_compose_args  one lane   the jobs queued -> the dispatch of cs_compose
//   cs_compose       a workgroup a job, its lanes over the plant's placements
//   cs_finish        one lane   the rows written -> the run's count word, and
//                    the dispatch of cs_trim
//   cs_trim          a lane a row the last frame wrote and this one did not
//
// The rows are packed: every row under the count (`run_count`, the run's
// `VgRun::instance_count`) is written this frame, and every row past it is
// zero (a disabled instance), so a reader that walks the whole buffer and one
// that stops at the count draw the same. Nothing is cleared whole: `cs_trim`
// zeroes only the rows between this frame's count and the last one's.
//
// The plant tier of the wind: every row of a plant is leaned about its root by the same shear as its
// impostor's (`stored_lean`), the previous transform by the previous frame's lean, and its instances
// are marked `VG_INST_SWAYS` while the wind blows.
//
// The same stages expand the plants of a shadow face (`cull.near_list` is
// `LIST_FACE`): the list is the face's (`stored_shadow.wgsl`), `cameras[0]` holds
// the face's matrix as its view-projection and the view has no height. Only
// composed types are written (an ordinary type casts its impostor), whatever a
// plant's class: what casts into a face does not depend on where the main view
// looks. With no height nothing draws as a proxy by its size and no placement is
// dropped for its size, so a placement is kept exactly by the face's side planes.
//
// A composed plant there is no job for draws as its proxy, where that is
// resident. Rows past the capacities are dropped and counted (`work[W_OVERFLOW]`); the
// totals asked for are in `work[W_INSTANCES]`, `work[W_OBJECTS]` and
// `work[W_JOBS]`, which the host reads back a frame or two later to grow the
// buffers.

struct VgExpandUniforms {
    // Entries the visible list holds.
    visible_capacity: u32,
    // Rows of `out_instances`.
    instance_capacity: u32,
    // Rows of `out_objects`.
    object_capacity: u32,
    // `LIST_NEAR`: `near_list` is the cull's (`helio_foliage_api::STORED_NEAR_LIST`)
    // and a lane reads one of its entries. 0: a lane reads the visible list.
    // `LIST_FACE`: the visible list too, and it is a shadow face's.
    near_list: u32,
    // What `helio_foliage_visibility` reads: whether `hiz_tex` is the last
    // frame's depth pyramid, the view's height and the pyramid's mips.
    hiz_valid: u32,
    screen_height: u32,
    hiz_mip_count: u32,
    // Rows of `jobs`.
    job_capacity: u32,
    // The frame's world origin: rows are frame-relative like every other drawer's.
    origin: vec4<f32>,
    // x: the view's height in pixels (0: no size is known, and nothing is
    //    decided by one: no proxy, no placement dropped for its size);
    // y: the projected error, in pixels, under which a proxy may draw;
    // z: the width, in pixels, under which a placement is not written (0: none);
    // w: how far, in pixels, a placement's parts may reach past its sphere
    //    (the part rules' enlargement), allowed for in the frustum and depth tests.
    limits: vec4<f32>,
    // The wind clock of the plants' lean (`stored_lean`): t, the previous frame's, the setting's
    // strength (0: nothing leans), unused.
    sway: vec4<f32>,
    // w over 0: the rows are shadow casters (`stored_clade_casters.rs`): every placement is
    // written, whatever any camera sees, and a plant's form is chosen from the eye in xyz.
    eye: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cull: VgExpandUniforms;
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
// The stage's words (the W_* below): dispatches, then counters.
@group(0) @binding(12) var<storage, read_write> work: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> out_instances: array<VgInstance>;
@group(0) @binding(14) var<storage, read_write> out_objects: array<StaticObjectRow>;
// The meshes' composed plants (`helio_mesh_api::OWNED_COMPOSED`, one a row of `owned_geometry`) and
// their placements (`OWNED_PLACEMENTS`); a stand-in row of zeros while none is published.
@group(0) @binding(15) var<storage, read> owned_composed: array<OwnedComposed>;
@group(0) @binding(16) var<storage, read> owned_placements: array<OwnedPlacement>;
// The composed plants listed this frame, for `cs_compose`: (the listed entry, the owned geometry row).
@group(0) @binding(17) var<storage, read_write> jobs: array<vec2<u32>>;
@group(0) @binding(18) var<storage, read> cameras: array<Camera, 2>;
// The last frame's depth pyramid (`helio_frame_api::depth::HIZ`); a stand-in while `cull.hiz_valid` is 0.
@group(0) @binding(19) var hiz_tex: texture_2d<f32>;
// The cull's near list (`helio_foliage_api::STORED_NEAR_LIST`); a stand-in header while `cull.near_list` is 0.
@group(0) @binding(20) var<storage, read> near_list: array<u32>;
// The run's instance count (`helio_vg_format::VgRun::instance_count`, the RUN_* words below).
@group(0) @binding(21) var<storage, read_write> run_count: array<u32>;
// The level's wind (the foliage placement's resolved row).
@group(0) @binding(23) var<storage, read> level_wind: FrameWind;

var<workgroup> wg_planes: array<vec4<f32>, 5>;

const LANES: u32 = 64u;
// `cull.near_list`'s values past 0.
const LIST_NEAR: u32 = 1u;
const LIST_FACE: u32 = 2u;
// Workgroups a dispatch has along x (`maxComputeWorkgroupsPerDimension`'s floor).
const GROUPS_X: u32 = 65535u;
// Placements of one plant `cs_compose` walks at most (`MAX_PLACEMENTS_PER_PLANT` of the pass): the bound
// of its loop, `MAX_PLACEMENTS / LANES` rounds. The placements past it are counted in `work[W_CUT]`.
const MAX_PLACEMENTS: u32 = 65536u;

// `work`'s words.
const W_NEXT_DISPATCH: u32 = 0u;
const W_INSTANCES: u32 = 4u;
const W_OBJECTS: u32 = 5u;
const W_OVERFLOW: u32 = 6u;
const W_LISTED: u32 = 7u;
// Composed plants queued, then the compose stage's dispatch (three words).
const W_JOBS: u32 = 8u;
const W_COMPOSE_DISPATCH: u32 = 9u;
// The trim stage's dispatch (three words).
const W_TRIM_DISPATCH: u32 = 12u;
// Placements not written: outside the view, hidden by the last frame's depth, or under the size floor.
const W_CULLED: u32 = 15u;
// Plants drawn as their proxy.
const W_PROXIES: u32 = 16u;
// Placements past `MAX_PLACEMENTS` of their plant.
const W_CUT: u32 = 17u;

// `run_count`'s words: the rows written this frame (`VG_INSTANCE_COUNT_WORD`, what the run's cull seeds
// from), the row the next frame trims from (this frame's count), and the row this frame trims to (the
// last frame's count).
const RUN_NEXT_TRIM: u32 = 1u;
const RUN_TRIM_END: u32 = 2u;

// Plants the list holds, whatever the cull counted past its capacity.
fn plants_listed() -> u32 {
    return min(counters[C_VISIBLE], min(cull.visible_capacity, arrayLength(&visible)));
}

// Entries the near list holds.
fn near_listed() -> u32 {
    let words = arrayLength(&near_list);
    let room = words - min(words, STORED_NEAR_LIST_HEADER_WORDS);
    return min(near_list[STORED_NEAR_LIST_COUNT_WORD], min(STORED_NEAR_LIST_CAPACITY, room));
}

// Lanes `cs_list` runs: a near plant each with the near list, else a listed plant each.
fn plants_to_read() -> u32 {
    if cull.near_list == LIST_NEAR {
        return near_listed();
    }
    return plants_listed();
}

// Rows of `out_instances` a frame can write.
fn instance_room() -> u32 {
    return min(cull.instance_capacity, arrayLength(&out_instances));
}

fn object_room() -> u32 {
    return min(cull.object_capacity, arrayLength(&out_objects));
}

fn jobs_queued() -> u32 {
    return min(atomicLoad(&work[W_JOBS]), min(cull.job_capacity, arrayLength(&jobs)));
}

// A dispatch of `groups` workgroups as (x, y, 1): rows of `GROUPS_X`.
fn store_dispatch(word: u32, groups: u32) {
    atomicStore(&work[word], min(groups, GROUPS_X));
    atomicStore(&work[word + 1u], max((groups + GROUPS_X - 1u) / GROUPS_X, 1u));
    atomicStore(&work[word + 2u], 1u);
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

// Pixels a metre covers at `away` from the eye (`clade_pixels_per_metre`, for this frame's view).
fn pixels_per_metre(away: f32) -> f32 {
    return clade_pixels_per_metre(cameras[0], cull.limits.x, away);
}

// Whether a placement of a plant placed by `plant` (stretched by `scale` at most) draws nothing this frame: its
// sphere, grown by what the part rules may enlarge its parts by, is outside the view or behind the depth
// the last frame drew, or it is narrower than the size floor. A sphere that is not known (radius 0) is
// never hidden. Called after `publish_frustum_planes` and a barrier.
fn placement_hidden(placement: OwnedPlacement, plant: mat4x4<f32>, scale: f32, lean: StoredLean) -> bool {
    if !(placement.sphere.w > 0.0) || cull.eye.w > 0.0 {
        return false;
    }
    let centre = (plant * vec4<f32>(placement.sphere.xyz, 1.0)).xyz;
    let radius = placement.sphere.w * scale;
    let per_metre = pixels_per_metre(distance(centre, cameras[0].position_near.xyz) - radius);
    if 2.0 * radius * per_metre < cull.limits.z {
        return true;
    }
    // `plant` is leaned: the shear stretches the sphere by at most the lean, and the last frame's depth
    // saw it where it then stood. Without a lean both terms are zero.
    let above = abs(dot(centre - plant[3].xyz, lean.up)) + radius;
    let swayed = radius * length(lean.now) + above * length(lean.now - lean.prev);
    let reach = radius + swayed + cull.limits.w / per_metre;
    if !sphere_visible(centre, reach) {
        return true;
    }
    return hiz_box_occluded(cameras[0].prev_view_proj, centre - vec3<f32>(reach), centre + vec3<f32>(reach));
}

@compute @workgroup_size(1)
fn cs_args() {
    store_dispatch(W_NEXT_DISPATCH, (plants_to_read() + LANES - 1u) / LANES);
}

@compute @workgroup_size(64)
fn cs_list(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = (workgroup.y * GROUPS_X + workgroup.x) * LANES + lane;
    if index >= plants_to_read() {
        return;
    }
    var entry = index;
    if cull.near_list == LIST_NEAR {
        entry = near_list[stored_near_list_word(index)];
    }
    if entry >= plants_listed() {
        return;
    }
    let v = visible[entry];
    // The geometry draws the near plants; the band's far bit is the impostor's.
    let class_bits = v.kind_class >> 16u;
    let of_face = cull.near_list == LIST_FACE;
    if !of_face && (class_bits & CLASS_NEAR) == 0u {
        return;
    }
    // A layer that did not ask for virtual geometry draws its near plants with the classic drawer.
    if !stored_layer_draws_vg(v.layer) {
        return;
    }
    let found = stored_ready_geometry(v.layer, v.kind_class & 0xffffu);
    if found == OWNED_NONE {
        return;
    }
    let geometry = owned_geometry[found];
    let record = instances[v.instance];
    let cell = cells[v.cell];
    let info = types[type_handles[v.layer].x + stored_kind(record)];
    let position = stored_position(record, cell, cell.edge) - cull.origin.xyz;
    let scale = stored_scale(record);
    let up = stored_up(v.instance, cell, scale);
    let sphere = stored_sphere(position, up, scale, info.radius, info.height);

    // What the plant's one instance draws: its asset and sections, or its proxy's.
    var asset_slot = geometry.asset_slot;
    var section_first = geometry.section_first;
    var section_count = geometry.section_count;
    // The sky its crown hides (`crown_sky_words`); an ordinary type has none.
    var sky = vec2<u32>(0u);
    let is_composed = found < arrayLength(&owned_composed) && owned_composed[found].placement_count > 0u;
    // A face takes geometry from composed types only; the rest cast their impostors.
    if of_face && !is_composed {
        return;
    }
    if is_composed {
        let composed = owned_composed[found];
        var view = cameras[0];
        if cull.eye.w > 0.0 {
            view.position_near = vec4<f32>(cull.eye.xyz, view.position_near.w);
        }
        if !clade_draws_proxy(composed, view, cull.limits.x, sphere, scale, cull.limits.y) {
            // Drawn as its placements: queued here, written by `cs_compose`.
            let job = atomicAdd(&work[W_JOBS], 1u);
            if job < min(cull.job_capacity, arrayLength(&jobs)) {
                jobs[job] = vec2<u32>(entry, found);
                return;
            }
            // No room to compose it: its proxy, the coarser form, until the jobs have grown.
            if !owned_composed_has_proxy(composed) || composed.proxy_asset_slot == OWNED_NOT_READY {
                atomicAdd(&work[W_OVERFLOW], 1u);
                return;
            }
        }
        asset_slot = composed.proxy_asset_slot;
        section_first = composed.proxy_section_first;
        section_count = composed.proxy_section_count;
        let plane = composed.proxy_sky;
        sky = crown_sky_words(vec4<f32>(plane[0], plane[1], plane[2], plane[3]));
        atomicAdd(&work[W_PROXIES], 1u);
    }
    let sections = min(section_count, VG_INST_SECTION_MASK);
    if section_first + sections > arrayLength(&section_rows) {
        // Nothing reserved: the rows stay packed.
        atomicAdd(&work[W_OVERFLOW], 1u);
        return;
    }
    let slot = atomicAdd(&work[W_INSTANCES], 1u);
    let first = atomicAdd(&work[W_OBJECTS], sections);
    if slot >= instance_room() {
        atomicAdd(&work[W_OVERFLOW], 1u);
        return;
    }
    if first + sections > object_room() {
        // The row is under the count: written, as a disabled instance.
        out_instances[slot] = VgInstance(0u, 0u, 0.0, 0u);
        atomicAdd(&work[W_OVERFLOW], 1u);
        return;
    }

    let still = stored_model(v.instance, cell, position);
    // The plant tier of the wind: the same lean as its impostor's (`stored_expand.wgsl`).
    let lean = stored_lean(level_wind, stored_position(record, cell, cell.edge), cull.origin.xyz, up, stored_type_clock(cull.sway, info));
    let model = stored_lean_model(still, lean.now, lean.up);
    let previous_model = stored_lean_model(still, lean.prev, lean.up);
    let normals = stored_lean_normals(stored_normals(cell, still, scale), lean.now, lean.up);
    let n0 = normals[0];
    let n1 = normals[1];
    let n2 = normals[2];
    for (var s = 0u; s < sections; s++) {
        var object = object_row_tinted(section_rows[section_first + s], stored_variant(record));
        object.flags |= info.flags;
        object.transform = columns_of(model);
        // A plant's only motion of its own is its lean.
        object.prev_transform = columns_of(previous_model);
        object.normal_mat = array<array<f32, 4>, 3>(
            array<f32, 4>(n0.x, n0.y, n0.z, bitcast<f32>(sky.x)),
            array<f32, 4>(n1.x, n1.y, n1.z, bitcast<f32>(sky.y)),
            array<f32, 4>(n2.x, n2.y, n2.z, 0.0),
        );
        object.bounds = array<f32, 4>(sphere.x, sphere.y, sphere.z, sphere.w);
        out_objects[first + s] = object;
    }
    // No normal-cone cull: a plant is thin leaves seen from both sides, so a cone test would hide a
    // cluster by the angle it faces the camera (a flash that follows the view direction).
    // Plants inside the switch's dissolve band are also the impostor's: the
    // geometry keeps its share of each pixel (`VG_INST_IMPOSTOR`, tested
    // against the object row's bounds, the sphere the impostor dithers by).
    var flags = VG_INST_ENABLED | VG_INST_PUBLISHED | (sections << VG_INST_SECTION_SHIFT);
    if !of_face && (class_bits & CLASS_FAR) != 0u {
        flags = flags | VG_INST_IMPOSTOR;
    }
    if cull.sway.z > 0.0 {
        flags = flags | VG_INST_SWAYS;
    }
    out_instances[slot] = VgInstance(asset_slot, flags, geometry.lod_error_scale, first);
    atomicAdd(&work[W_LISTED], 1u);
}

// ── Composed plants (`helio_mesh_api::OWNED_COMPOSED`) ─────────────────────
// A type whose mesh has a resident cooked plant is drawn as its placements
// (unless its proxy draws, `cs_list`): `cs_list` queues a job a plant, and
// `cs_compose` (a workgroup a job, its lanes over the placements) writes, per
// placement that passes `placement_hidden`, one `VG_INST_COMPOSED` instance
// and one object row a section: the section's template placed by the plant's
// model times the placement, `first_index` the prototype's first part row and
// `index_count` the placement's first rank (`helio_vg_format::composed`), and
// the sky the crown hides from it (`crown_sky_words`) beside the normal matrix. The
// rows' bounds are the plant's sphere, so a composed plant dissolves into its
// impostor as one plant does.
//
// Rows are reserved for the placements that pass only, a round of 64 with one
// atomic of the shared counters each (lane 0), not one a placement.

// Placements of the workgroup's plant (0: no job).
var<workgroup> wg_count: u32;
// The plant's lean.
var<workgroup> wg_lean: StoredLean;
// This round's rows: instances and object rows asked for, and where they start.
var<workgroup> wg_instances: atomic<u32>;
var<workgroup> wg_objects: atomic<u32>;
var<workgroup> wg_instance_base: u32;
var<workgroup> wg_object_base: u32;
// Placements the workgroup did not write (`W_CULLED`) and rows it found no room for.
var<workgroup> wg_culled: atomic<u32>;
var<workgroup> wg_dropped: atomic<u32>;

@compute @workgroup_size(1)
fn cs_compose_args() {
    store_dispatch(W_COMPOSE_DISPATCH, jobs_queued());
}

@compute @workgroup_size(64)
fn cs_compose(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = workgroup.y * GROUPS_X + workgroup.x;
    if lane == 0u {
        publish_frustum_planes();
        var placements = 0u;
        if index < jobs_queued() && jobs[index].y < arrayLength(&owned_composed) {
            placements = owned_composed[jobs[index].y].placement_count;
        }
        wg_count = placements;
        // Once a plant, not once a lane.
        var lean = StoredLean(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0));
        if placements != 0u {
            let listed = visible[jobs[index].x];
            let record = instances[listed.instance];
            let cell = cells[listed.cell];
            let up = stored_up(listed.instance, cell, stored_scale(record));
            let info = types[type_handles[listed.layer].x + stored_kind(record)];
            lean = stored_lean(level_wind, stored_position(record, cell, cell.edge), cull.origin.xyz, up, stored_type_clock(cull.sway, info));
        }
        wg_lean = lean;
        atomicStore(&wg_culled, 0u);
        atomicStore(&wg_dropped, 0u);
    }
    // A barrier too: the planes and the counts above are published.
    let listed = workgroupUniformLoad(&wg_count);
    if listed == 0u {
        return;
    }
    let count = min(listed, MAX_PLACEMENTS);
    let job = jobs[index];
    let v = visible[job.x];
    let class_bits = v.kind_class >> 16u;
    let composed = owned_composed[job.y];
    let geometry = owned_geometry[job.y];
    let record = instances[v.instance];
    let cell = cells[v.cell];
    let info = types[type_handles[v.layer].x + stored_kind(record)];
    let position = stored_position(record, cell, cell.edge) - cull.origin.xyz;
    let still = stored_model(v.instance, cell, position);
    let lean = wg_lean;
    let plant = stored_lean_model(still, lean.now, lean.up);
    let previous_plant = stored_lean_model(still, lean.prev, lean.up);
    let scale = stored_scale(record);
    let up = stored_up(v.instance, cell, scale);
    let sphere = stored_sphere(position, up, scale, info.radius, info.height);
    var flags = VG_INST_ENABLED | VG_INST_PUBLISHED | VG_INST_COMPOSED;
    if cull.near_list != LIST_FACE && (class_bits & CLASS_FAR) != 0u {
        flags = flags | VG_INST_IMPOSTOR;
    }
    if cull.sway.z > 0.0 {
        flags = flags | VG_INST_SWAYS;
    }
    // At most `MAX_PLACEMENTS / LANES` rounds.
    for (var start = 0u; start < count; start += LANES) {
        let p = start + lane;
        var placement: OwnedPlacement;
        var sections = 0u;
        var keep = false;
        if p < count && composed.placement_first + p < arrayLength(&owned_placements) {
            placement = owned_placements[composed.placement_first + p];
            sections = min(placement.section_count, VG_INST_SECTION_MASK);
            // A placement whose prototype is not resident, or that names no section, has nothing to draw.
            keep = placement.asset_slot != OWNED_NOT_READY && sections != 0u
                && placement.section_first + sections <= arrayLength(&section_rows);
            if keep && placement_hidden(placement, plant, scale, lean) {
                keep = false;
                atomicAdd(&wg_culled, 1u);
            }
        }
        if lane == 0u {
            atomicStore(&wg_instances, 0u);
            atomicStore(&wg_objects, 0u);
        }
        workgroupBarrier();
        var rank = 0u;
        var object_rank = 0u;
        if keep {
            rank = atomicAdd(&wg_instances, 1u);
            object_rank = atomicAdd(&wg_objects, sections);
        }
        workgroupBarrier();
        if lane == 0u {
            let asked = atomicLoad(&wg_instances);
            var instance_base = 0u;
            var object_base = 0u;
            if asked != 0u {
                instance_base = atomicAdd(&work[W_INSTANCES], asked);
                object_base = atomicAdd(&work[W_OBJECTS], atomicLoad(&wg_objects));
            }
            wg_instance_base = instance_base;
            wg_object_base = object_base;
        }
        workgroupBarrier();
        if keep {
            let slot = wg_instance_base + rank;
            let first = wg_object_base + object_rank;
            if slot >= instance_room() {
                atomicAdd(&wg_dropped, 1u);
            } else if first + sections > object_room() {
                // The row is under the count: written, as a disabled instance.
                out_instances[slot] = VgInstance(0u, 0u, 0.0, 0u);
                atomicAdd(&wg_dropped, 1u);
            } else {
                let place = owned_placement_matrix(placement);
                let model = plant * place;
                let sky = crown_sky_words(crown_sky_plane(placement.sky, placement.sphere, place));
                // The normal matrix: the inverse transpose of the model's 3x3.
                let m3 = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
                let n3 = transpose(inverse3(m3));
                for (var s = 0u; s < sections; s++) {
                    var object = object_row_tinted(section_rows[placement.section_first + s], stored_variant(record));
                    object.flags |= info.flags;
                    object.transform = columns_of(model);
                    object.prev_transform = columns_of(previous_plant * place);
                    object.normal_mat = array<array<f32, 4>, 3>(
                        array<f32, 4>(n3[0].x, n3[0].y, n3[0].z, bitcast<f32>(sky.x)),
                        array<f32, 4>(n3[1].x, n3[1].y, n3[1].z, bitcast<f32>(sky.y)),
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
    }
    workgroupBarrier();
    if lane == 0u {
        let culled = atomicLoad(&wg_culled);
        let dropped = atomicLoad(&wg_dropped);
        if culled != 0u {
            atomicAdd(&work[W_CULLED], culled);
        }
        if dropped != 0u {
            atomicAdd(&work[W_OVERFLOW], dropped);
        }
        if listed > count {
            atomicAdd(&work[W_CUT], listed - count);
        }
    }
}

// ── The count and the trim ─────────────────────────────────────────────────
// `cs_finish` publishes the rows written (the run's cull seeds from the count)
// and sizes `cs_trim`, which zeroes the rows the last frame wrote past it: a
// frame that writes fewer rows leaves none of the last frame's, at the cost of
// the difference and never of the buffer.

@compute @workgroup_size(1)
fn cs_finish() {
    let room = instance_room();
    let written = min(atomicLoad(&work[W_INSTANCES]), room);
    let end = min(max(run_count[RUN_NEXT_TRIM], written), room);
    run_count[VG_INSTANCE_COUNT_WORD] = written;
    run_count[RUN_NEXT_TRIM] = written;
    run_count[RUN_TRIM_END] = end;
    store_dispatch(W_TRIM_DISPATCH, (end - written + LANES - 1u) / LANES);
}

@compute @workgroup_size(64)
fn cs_trim(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = run_count[VG_INSTANCE_COUNT_WORD] + (workgroup.y * GROUPS_X + workgroup.x) * LANES + lane;
    if row >= min(run_count[RUN_TRIM_END], arrayLength(&out_instances)) {
        return;
    }
    out_instances[row] = VgInstance(0u, 0u, 0.0, 0u);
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
