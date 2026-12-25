// Helio foliage visibility: the frustum planes of the main camera, the sphere test against
// them, and the farthest-depth Hi-Z occlusion test. Shared by the streamed placement cull and
// the stored foliage cull, so there is one copy.
//
// A shader including this declares: `cameras: array<Camera, 2>` (storage), `cull` (a uniform
// with `hiz_valid`, `screen_height` and `hiz_mip_count` u32 fields), `hiz_tex`, `hiz_samp`, and
// `var<workgroup> wg_planes: array<vec4<f32>, 5>`; and includes `helio_prelude` (for `Camera`
// and `helio_hiz_occludes`/`helio_depth_farthest`).

/// Left, right, bottom, top and near planes (helio_core::depth::frustum_planes).
/// There is no far plane: the camera projection has none, and the textbook one
/// (row 2 alone) is `(0, 0, 0, near)` under it — normalizing that divides by zero
/// and the NaN culls everything.
///
/// One lane of a workgroup calls it, and a barrier comes before the planes are read: FXC
/// rejects a shader whose every lane writes them (X3695).
fn publish_frustum_planes() {
    let vp = cameras[0].view_proj;
    let p0 = vec4<f32>(vp[0][3] + vp[0][0], vp[1][3] + vp[1][0], vp[2][3] + vp[2][0], vp[3][3] + vp[3][0]);
    let p1 = vec4<f32>(vp[0][3] - vp[0][0], vp[1][3] - vp[1][0], vp[2][3] - vp[2][0], vp[3][3] - vp[3][0]);
    let p2 = vec4<f32>(vp[0][3] + vp[0][1], vp[1][3] + vp[1][1], vp[2][3] + vp[2][1], vp[3][3] + vp[3][1]);
    let p3 = vec4<f32>(vp[0][3] - vp[0][1], vp[1][3] - vp[1][1], vp[2][3] - vp[2][1], vp[3][3] - vp[3][1]);
    let p4 = vec4<f32>(vp[0][3] - vp[0][2], vp[1][3] - vp[1][2], vp[2][3] - vp[2][2], vp[3][3] - vp[3][2]);
    wg_planes[0] = p0 / length(p0.xyz);
    wg_planes[1] = p1 / length(p1.xyz);
    wg_planes[2] = p2 / length(p2.xyz);
    wg_planes[3] = p3 / length(p3.xyz);
    wg_planes[4] = p4 / length(p4.xyz);
}

fn sphere_visible(center: vec3<f32>, radius: f32) -> bool {
    return (dot(wg_planes[0].xyz, center) + wg_planes[0].w >= -radius)
        && (dot(wg_planes[1].xyz, center) + wg_planes[1].w >= -radius)
        && (dot(wg_planes[2].xyz, center) + wg_planes[2].w >= -radius)
        && (dot(wg_planes[3].xyz, center) + wg_planes[3].w >= -radius)
        && (dot(wg_planes[4].xyz, center) + wg_planes[4].w >= -radius);
}

/// Conservative farthest-depth Hi-Z test, transcribed from `vg_cull.wgsl` (the block around
/// lines 199-252) including the `hiz_valid` frame-0 guard.
///
/// Rejects only when the *complete* projected sphere is on screen and all four corners of
/// its footprint are behind existing depth at the chosen mip. Every early `return false`
/// below is "cannot prove occlusion" — the conservative answer — not "visible".
fn hiz_occluded(center_ws: vec3<f32>, world_radius: f32) -> bool {
    return hiz_occluded_in(cameras[0].view_proj, center_ws, world_radius);
}

/// The same test with the view-projection `vp` the Hi-Z's depth was drawn with (`cameras[0].prev_view_proj`
/// for the pyramid built from the last frame's depth), which is what a test of that pyramid needs.
fn hiz_occluded_in(vp: mat4x4<f32>, center_ws: vec3<f32>, world_radius: f32) -> bool {
    if cull.hiz_valid == 0u {
        return false;
    }
    let cull_clip = vp * vec4<f32>(center_ws, 1.0);
    if cull_clip.w <= 0.0 {
        return false;
    }
    let cull_ndc = cull_clip.xyz / cull_clip.w;
    let cull_uv = vec2<f32>(cull_ndc.x * 0.5 + 0.5, cull_ndc.y * -0.5 + 0.5);
    let nearest_view_depth = cull_clip.w - world_radius;
    if nearest_view_depth <= cameras[0].position_near.w {
        return false;
    }

    // Each axis by its own projection scale: a footprint widened to the larger one spaces the four samples
    // farther apart than a texel of the chosen mip and skips the texels between them.
    let ndc_radius = abs(vec2<f32>(cameras[0].proj[0][0], cameras[0].proj[1][1])) * (world_radius / nearest_view_depth);
    let uv_radius = ndc_radius * 0.5;
    let uv_min = cull_uv - uv_radius;
    let uv_max = cull_uv + uv_radius;
    if !(all(uv_min >= vec2<f32>(0.0)) && all(uv_max <= vec2<f32>(1.0))) {
        return false;
    }

    let cam_to_center = center_ws - cameras[0].position_near.xyz;
    let dist_sq = dot(cam_to_center, cam_to_center);
    // Reversed depth: the near plane (1) unless the sphere is wholly in front of the eye.
    var near_z = 1.0;
    if dist_sq > world_radius * world_radius {
        let direction = cam_to_center / sqrt(dist_sq);
        let near_ws = center_ws - direction * world_radius;
        let near_clip = vp * vec4<f32>(near_ws, 1.0);
        if near_clip.w > 0.0 {
            near_z = clamp(near_clip.z / near_clip.w, 0.0, 1.0);
        }
    }

    // Pixels are square, so the vertical extent is the footprint's width in pixels on both axes.
    let diameter_px = max(ndc_radius.y * f32(cull.screen_height), 1.0);
    let mip = clamp(u32(ceil(log2(diameter_px))), 0u, max(cull.hiz_mip_count, 1u) - 1u);
    let hiz_00 = textureSampleLevel(hiz_tex, hiz_samp, uv_min, f32(mip)).r;
    let hiz_01 = textureSampleLevel(hiz_tex, hiz_samp, vec2<f32>(uv_max.x, uv_min.y), f32(mip)).r;
    let hiz_10 = textureSampleLevel(hiz_tex, hiz_samp, vec2<f32>(uv_min.x, uv_max.y), f32(mip)).r;
    let hiz_11 = textureSampleLevel(hiz_tex, hiz_samp, uv_max, f32(mip)).r;
    let hiz_depth = helio_depth_farthest(helio_depth_farthest(hiz_00, hiz_01), helio_depth_farthest(hiz_10, hiz_11));
    return helio_hiz_occludes(hiz_depth, near_z);
}

/// Whether the depth drawn with `vp` proves the box `lo`..`hi` (in the space `vp` maps from) hidden. Tighter
/// than the sphere test for boxes that are flat or tall (a cell, a tree).
///
/// The box's screen rectangle, a pixel wider each way (the depth was jittered), is read from the mip whose texel
/// holds it: four texels then cover all of it. A texel `t` of mip `m` holds the pixels `[t << m, (t + 1) << m)`,
/// so it is loaded, not sampled (the odd rows and columns a mip drops would shift a sampled one). Every early
/// `return false` is "cannot prove occlusion": a corner before the near plane, a rectangle leaving the screen,
/// one larger than the pyramid's last mip, or one reaching a dropped row or column.
fn hiz_box_occluded(vp: mat4x4<f32>, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    if cull.hiz_valid == 0u {
        return false;
    }
    var uv_lo = vec2<f32>(1e30);
    var uv_hi = vec2<f32>(-1e30);
    var nearest = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let pick = vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u);
        let clip = vp * vec4<f32>(select(lo, hi, pick), 1.0);
        if clip.w <= cameras[0].position_near.w {
            return false;
        }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, ndc.y * -0.5 + 0.5);
        uv_lo = min(uv_lo, uv);
        uv_hi = max(uv_hi, uv);
        nearest = helio_depth_nearest(nearest, ndc.z);
    }
    if !(all(uv_lo >= vec2<f32>(0.0)) && all(uv_hi <= vec2<f32>(1.0))) {
        return false;
    }
    let dims = textureDimensions(hiz_tex, 0);
    let size = vec2<f32>(dims);
    let last = vec2<i32>(dims) - vec2<i32>(1);
    let a = vec2<u32>(clamp(vec2<i32>(floor(uv_lo * size - vec2<f32>(1.0))), vec2<i32>(0), last));
    let b = vec2<u32>(clamp(vec2<i32>(floor(uv_hi * size + vec2<f32>(1.0))), vec2<i32>(0), last));
    let span = max(b.x - a.x, b.y - a.y) + 1u;
    // ceil(log2(span)). The pyramid's builder fills at most 12 mips (`helio-pass-hiz`, `MAX_MIP_LEVELS`).
    let mip = 32u - countLeadingZeros(span - 1u);
    if mip >= min(textureNumLevels(hiz_tex), 12u) {
        return false;
    }
    let ta = a >> vec2<u32>(mip);
    let tb = b >> vec2<u32>(mip);
    if any(tb >= max(dims >> vec2<u32>(mip), vec2<u32>(1u))) {
        return false;
    }
    let d00 = textureLoad(hiz_tex, ta, mip).r;
    let d10 = textureLoad(hiz_tex, vec2<u32>(tb.x, ta.y), mip).r;
    let d01 = textureLoad(hiz_tex, vec2<u32>(ta.x, tb.y), mip).r;
    let d11 = textureLoad(hiz_tex, tb, mip).r;
    let farthest = helio_depth_farthest(helio_depth_farthest(d00, d10), helio_depth_farthest(d01, d11));
    return helio_hiz_occludes(farthest, nearest);
}
