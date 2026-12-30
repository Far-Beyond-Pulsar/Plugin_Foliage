//!use helio_prelude
//!use mesh_instance_record
//!use helio_foliage_stored
//!use helio_foliage_stored_visible
//!use frame_wind
//!use helio_foliage_sway
//!use helio_foliage_stored_sway

// The selected stored plants' depth into the editor's selection mask
// (`helio_frame_api::selection::MASK_DEPTH`): each plant's whole mesh, placed and leaned in the wind
// as its drawers place it, without the temporal jitter, so the outline holds still while the scene
// resolves temporally. The same silhouette whether the plant draws as geometry or as an impostor.

// `helio_foliage_api::StoredSelected`: a selected plant.
struct SelectedPlant {
    layer: u32,
    cell: u32,
    place: u32,
    kind: u32,
}

struct SelectionUniforms {
    // The frame's world origin: plants are in world metres, the camera relative to it.
    origin: vec4<f32>,
    // The wind clock of the plants' lean (`stored_lean`).
    sway: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> frame: SelectionUniforms;
@group(0) @binding(2) var<storage, read> selected: array<SelectedPlant>;
@group(0) @binding(3) var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(4) var<storage, read> instance_handles: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> cells: array<StoredCell>;
@group(0) @binding(6) var<storage, read> cell_handles: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> types: array<StoredType>;
@group(0) @binding(8) var<storage, read> type_handles: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read> level_wind: FrameWind;

// `slot` is per-instance vertex data, offset by the draw's `first_instance`
// on every backend (`helio_mesh_api::draw_slots`): a row of `selected`.
@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(15) slot: u32,
) -> @invariant @builtin(position) vec4<f32> {
    let plant = selected[slot];
    let cell = cells[cell_handles[plant.layer].x + plant.cell];
    let instance = instance_handles[plant.layer].x + stored_slot(cell, plant.place);
    let record = instances[instance];
    let info = types[type_handles[plant.layer].x + plant.kind];
    let rooted = stored_position(record, cell, cell.edge);
    let up = stored_up(instance, cell, stored_scale(record));
    let still = stored_model(instance, cell, rooted - frame.origin.xyz);
    let lean = stored_lean(level_wind, rooted, frame.origin.xyz, up, stored_type_clock(frame.sway, info));
    let world = stored_lean_model(still, lean.now, lean.up) * vec4<f32>(position, 1.0);
    let clip = cameras[0].proj * (cameras[0].view * world);
    // The jitter is a translation in NDC (`jitter_frame.xy`): take it out.
    return vec4<f32>(clip.xy - cameras[0].jitter_frame.xy * clip.w, clip.zw);
}

// The plants are the local selection (`helio_frame_api::selection::MASK_OWNER`).
@fragment
fn fs_main() -> @location(0) u32 {
    return 1u;
}
