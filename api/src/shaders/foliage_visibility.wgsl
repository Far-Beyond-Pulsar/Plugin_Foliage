// Helio foliage visibility: the frustum planes of the main camera, the sphere test against
// them, and the farthest-depth Hi-Z occlusion test. Shared by the streamed placement cull and
// the stored foliage cull, so there is one copy.
//
// A shader including this declares: `cameras: array<Camera, 2>` (storage), `cull` (a uniform
// with a `hiz_valid` u32 field), `hiz_tex`, and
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

/// Whether the depth on screen proves the sphere hidden.
///
/// The rectangle and the nearest depth are those of every point whose clip coordinates are within the sphere's
/// reach of its centre's: they hold the sphere wherever it stands in the view. (A sphere to the side reaches
/// farther out than its radius over its depth.) Every early `return false` is "cannot prove occlusion": here, a
/// sphere that reaches the near plane.
fn hiz_occluded(center: vec3<f32>, radius: f32) -> bool {
    if cull.hiz_valid == 0u {
        return false;
    }
    let vp = cameras[0].view_proj;
    let clip = vp * vec4<f32>(center, 1.0);
    let reach = radius * vec4<f32>(
        length(vec3<f32>(vp[0].x, vp[1].x, vp[2].x)),
        length(vec3<f32>(vp[0].y, vp[1].y, vp[2].y)),
        length(vec3<f32>(vp[0].z, vp[1].z, vp[2].z)),
        length(vec3<f32>(vp[0].w, vp[1].w, vp[2].w)));
    let w = vec2<f32>(clip.w - reach.w, clip.w + reach.w);
    if w.x <= cameras[0].position_near.w {
        return false;
    }
    let lo = min((clip.xy - reach.xy) / w.x, (clip.xy - reach.xy) / w.y);
    let hi = max((clip.xy + reach.xy) / w.x, (clip.xy + reach.xy) / w.y);
    let nearest = helio_depth_nearest((clip.z + reach.z) / w.x, (clip.z + reach.z) / w.y);
    return hiz_rect_hides(
        vec2<f32>(lo.x * 0.5 + 0.5, hi.y * -0.5 + 0.5),
        vec2<f32>(hi.x * 0.5 + 0.5, lo.y * -0.5 + 0.5),
        clamp(nearest, 0.0, 1.0));
}

/// Whether the depth drawn with `vp` proves the box `lo`..`hi` (in the space `vp` maps from) hidden. Tighter
/// than the sphere test for boxes that are flat or tall (a cell, a tree).
///
/// Every early `return false` is "cannot prove occlusion": here, a corner before the near plane.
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
    return hiz_rect_hides(uv_lo, uv_hi, nearest);
}

/// Whether everything the depth pyramid holds in the rectangle `uv_lo`..`uv_hi` of the screen is nearer than
/// `nearest`.
///
/// The rectangle, a pixel wider each way (the depth was jittered), is read from the mip whose texel holds it:
/// four texels then cover all of it. A pixel is looked up by its number, `pixel >> m` in mip `m`, not by its
/// share of the screen: a mip's size is rounded down, and its last texel also holds the odd row or column below
/// (`helio-pass-hiz`, `reduce`). A rectangle leaving the screen, or larger than the pyramid's last mip, proves
/// nothing.
fn hiz_rect_hides(uv_lo: vec2<f32>, uv_hi: vec2<f32>, nearest: f32) -> bool {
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
    let end = max(dims >> vec2<u32>(mip), vec2<u32>(1u)) - vec2<u32>(1u);
    let ta = min(a >> vec2<u32>(mip), end);
    let tb = min(b >> vec2<u32>(mip), end);
    let d00 = textureLoad(hiz_tex, ta, mip).r;
    let d10 = textureLoad(hiz_tex, vec2<u32>(tb.x, ta.y), mip).r;
    let d01 = textureLoad(hiz_tex, vec2<u32>(ta.x, tb.y), mip).r;
    let d11 = textureLoad(hiz_tex, tb, mip).r;
    let farthest = helio_depth_farthest(helio_depth_farthest(d00, d10), helio_depth_farthest(d01, d11));
    return helio_hiz_occludes(farthest, nearest);
}
