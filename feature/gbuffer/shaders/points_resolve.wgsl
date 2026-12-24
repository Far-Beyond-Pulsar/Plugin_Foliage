//!use gbuffer_output
//!use frame_motion
//!use helio_prelude
//!use frame_surface
//!use mesh_impostor_mean

// The resolve of the stored foliage's far points (`helio_pass_foliage_place::StoredPointsPass`): a full-screen
// draw that writes, where a point owns the pixel, the surface the compute stages packed (the texel of the
// plant's thumb there: colour, normal, occlusion; its view's roughness, spread, transmission) and its depth
// into the G-buffer, so the lighting shadows and lights it like anything else. The hardware depth test keeps
// what the geometry drew nearer. Like a web far field's resolve (`far_gbuf.wgsl` fs_gbuf), with the thumb's
// texel in place of an atlas texel.

struct ResolveUniforms {
    screen: vec2<u32>,
    _pad: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> res: ResolveUniforms;
@group(0) @binding(2) var<storage, read> depthbuf: array<u32>;
@group(0) @binding(3) var<storage, read> pixels: array<vec4<u32>>;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return vec4<f32>(p, 0.0, 1.0);
}

fn unpack_rgb9e5(w: u32) -> vec3<f32> {
    let s = exp2(f32(w >> 27u) - 16.0 - 9.0);
    return vec3<f32>(f32(w & 511u), f32((w >> 9u) & 511u), f32((w >> 18u) & 511u)) * s;
}

@fragment
fn fs_points(@builtin(position) pos: vec4<f32>) -> GBufferDepthOutput {
    let p = vec2<u32>(pos.xy);
    if p.x >= res.screen.x || p.y >= res.screen.y {
        discard;
    }
    let i = p.y * res.screen.x + p.x;
    let packed = pixels[i];
    if packed.x == 0u {
        discard;
    }
    let depth = bitcast<f32>(depthbuf[i]);
    let albedo = unpack_rgb9e5(packed.x);
    let nxz = unpack2x16snorm(packed.y);
    // The normal's y, or its sign and the atlas's own light through (`cs_pack`).
    var ny = bitcast<f32>(packed.z & ~3u);
    var through = 0u;
    if (packed.z & 2u) != 0u {
        ny = sqrt(max(1.0 - dot(nxz, nxz), 0.0)) * select(1.0, -1.0, (packed.z & 4u) != 0u);
        // The share's highest bits again below it, so that all of it stays all.
        let share = (packed.z >> 3u) & 31u;
        through = ((packed.z >> 1u) & 0x7fffff80u) | (share << 2u) | (share >> 3u);
    }
    let normal = normalize(vec3<f32>(nxz.x, ny, nxz.y));
    // Roughness, occlusion, spread, transmission.
    let look = unpack4x8unorm(packed.w);
    let camera = cameras[0];
    // The surface point, frame-relative, from the pixel and its depth.
    let ndc = vec4<f32>(pos.x / f32(res.screen.x) * 2.0 - 1.0, 1.0 - pos.y / f32(res.screen.y) * 2.0, depth, 1.0);
    let h = camera.view_proj_inv * ndc;
    let world = h.xyz / h.w;
    let prev = camera.prev_view_proj * vec4<f32>(world, 1.0);
    let motion = gbuffer_motion(camera.proj, camera.view, pos.xy, depth, world, prev, vec2<f32>(res.screen), 0u);
    var surface = surface_data(albedo, normal, clamp(look.x, 0.045, 1.0), 0.0, vec3<f32>(0.0));
    // The views' baked occlusion, and their light through, as the impostor's texel carries them.
    surface.ao = look.y;
    let light = impostor_light_through(through);
    surface = surface_with_transmission(surface, albedo * light.rgb * (look.w * IMPOSTOR_TRANSMISSION_SCALE));
    surface = surface_with_directional_transmission(surface, light.w);
    surface = surface_as_crown(surface);
    // The texel's normal shortened to its view's mean spread: Lambert on it is the crown's mean diffuse.
    surface = surface_with_crown_spread(surface, look.z);
    // The plant takes no decals: the last bit of its normal's word (`cs_pack`).
    surface.flags |= select(0u, SURFACE_FLAG_NO_OVERLAYS, (packed.z & 1u) != 0u);
    return gbuffer_depth_output(surface, GBUFFER_TAG_PLAIN, motion, depth);
}
