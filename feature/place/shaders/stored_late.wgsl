//!use helio_prelude
//!use helio_foliage_visibility
//!use mesh_draw_rows

// The late half of the stored impostors' occlusion (`foliage.stored_occlusion`). The drawer has
// drawn the nearest depth bands of the rows the expansion wrote, and a pyramid was built from the
// depth as it then stood: this frame's terrain, near geometry and near impostors. Every row of the
// later bands whose box that pyramid proves hidden is left out of the draw; the others are packed
// into a second visible list and draw list, which the drawer's late node draws. The test is against
// this frame's depth, so nothing that would have shown is dropped.
//
// A few workgroups a draw (a late band's slot), their lanes striding over the draw's rows.

struct LateUniforms {
    // What `helio_foliage_visibility` reads.
    hiz_valid: u32,
    screen_height: u32,
    hiz_mip_count: u32,
    // The first band tested here; the ones before it are drawn whole.
    early_bands: u32,
    // Bands the draw list holds.
    bands: u32,
    // Draws a band holds.
    slot_count: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> cull: LateUniforms;
@group(0) @binding(2) var<storage, read> rows: array<GpuInstanceData>;
@group(0) @binding(3) var<storage, read> listed: array<u32>;
// Four words a draw: vertex count, instance count, first vertex, first instance.
@group(0) @binding(4) var<storage, read> draws: array<u32>;
@group(0) @binding(5) var hiz_tex: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> out_draws: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> out_listed: array<u32>;
// Named by the visibility snippet; unused here, so not bound.
@group(0) @binding(8) var hiz_samp: sampler;
var<workgroup> wg_planes: array<vec4<f32>, 5>;

const LANES: u32 = 64u;
// Workgroups a draw is shared out over.
const GROUPS: u32 = 4u;
// How much wider than the plant's sphere its box is tested: the type's size is the placement's
// measure of the mesh, and the atlas is baked a little past it.
const BOX_MARGIN: f32 = 1.25;

@compute @workgroup_size(64)
fn cs_late(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let band = cull.early_bands + workgroup.y;
    if band >= cull.bands || workgroup.x >= cull.slot_count {
        return;
    }
    let entry = band * cull.slot_count + workgroup.x;
    let count = draws[entry * 4u + 1u];
    let first = draws[entry * 4u + 3u];
    if lane == 0u && workgroup.z == 0u {
        atomicStore(&out_draws[entry * 4u], draws[entry * 4u]);
        atomicStore(&out_draws[entry * 4u + 2u], draws[entry * 4u + 2u]);
        atomicStore(&out_draws[entry * 4u + 3u], first);
    }
    for (var k = workgroup.z * LANES + lane; k < count; k += GROUPS * LANES) {
        let row = listed[first + k];
        let sphere = rows[row].bounds;
        let half_size = vec3<f32>(sphere.w * BOX_MARGIN);
        if !hiz_box_occluded(cameras[0].view_proj, sphere.xyz - half_size, sphere.xyz + half_size) {
            let at = atomicAdd(&out_draws[entry * 4u + 1u], 1u);
            out_listed[first + at] = row;
        }
    }
}
