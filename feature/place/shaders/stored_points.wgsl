//!use helio_prelude
//!use helio_foliage_stored
//!use mesh_instance_record
//!use helio_foliage_stored_visible
//!use mesh_impostor_ready
//!use mesh_impostor_mean
//!use mesh_impostor_view_mapping
//!use mesh_draw_rows

// Far points: stored plants too small to march (the cull listed them from the end of the visible
// list, `C_POINTS` of them) drawn without a row, a box or an atlas read: an impostor of 16 x 16 texels a view
// (`IMPOSTOR_THUMBS`: coverage, colour, occlusion, normal, depth), read once a pixel. Each plant is the
// rectangle of its atlas frame facing the camera; a pixel whose sample point lies in it takes one of the three
// views round the eye's direction by chance, as the march does, and is covered with the probability of the
// foliage share of that view's texel there. The texel's depth toward the eye is the sample's, so a crown is
// round: it meets the ground and shades itself as the impostor's does. The nearest sample per pixel wins, found
// in two passes over the same plants because WGSL has only 32-bit atomics: the first keeps the largest depth
// (reversed Z) per pixel with `atomicMax` on the float's bits, the second writes the plant where
// its depth is the one that was kept. A third packs each pixel's surface for the resolve, a
// full-screen draw into the G-buffer.
//
//   cs_args     one lane    the point count -> the dispatch of the next two stages
//   cs_depth    a lane a point  -> depth per pixel
//   cs_ids      a lane a point  -> the point that owns each pixel
//   cs_pack     a lane a pixel  -> the pixel's surface (colour, normal, roughness)
//
// Ported from a web far field's compute rasteriser: the per-sample test, the view rectangle
// and the two-pass nearest-sample are its own (`tf_far_core.wgsl` tree_view / eval_sample /
// pixel_span, `tf_far_compute.wgsl` cs_raster), with the thumb's texel in place of the atlas's.

struct PointUniforms {
    // Target size in pixels.
    screen: vec2<u32>,
    // Entries of the visible list (the points are its last `C_POINTS`).
    capacity: u32,
    frame: u32,
    // The frame's world origin, xyz.
    origin: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<uniform> pts: PointUniforms;
@group(0) @binding(2) var<storage, read> visible: array<StoredVisible>;
@group(0) @binding(3) var<storage, read> counters: array<u32>;
@group(0) @binding(4) var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(5) var<storage, read> cells: array<StoredCell>;
@group(0) @binding(6) var<storage, read> types: array<StoredType>;
@group(0) @binding(7) var<storage, read> type_handles: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read> type_atlas: array<StoredTypeAtlas>;
@group(0) @binding(9) var<storage, read> ready: array<ImpostorReady>;
@group(0) @binding(10) var<storage, read> means: array<ImpostorMean>;
// Per pixel: the nearest sample's depth bits, the point that owns the pixel (index + 1; 0 none),
// and the packed surface the resolve draws.
@group(0) @binding(11) var<storage, read_write> depthbuf: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> ids: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> pixels: array<vec4<u32>>;
// The dispatch of the point stages (x, y, z).
@group(0) @binding(14) var<storage, read_write> dispatch: array<u32>;
@group(0) @binding(15) var<storage, read> thumbs: array<ImpostorThumbTexel>;

const WG_SIZE: u32 = 64u;
const DISPATCH_X: u32 = 65535u;
// The most pixels a point is tested at along each axis, a bound on the loops only: over the width of the widest
// handover the setting allows, at the side of a wide view (`the_span_holds_the_widest_point`), so no plant is cut.
const MAX_SPAN: i32 = 128;
// Two evaluations of one sample's depth, in two pipelines, are the same depth within this many steps of a float.
const DEPTH_STEPS: u32 = 2u;
const NO_SLOT: u32 = 0xffffffffu;

// Entries the list holds (`foliage.stored_list_capacity_k`): the points are listed from its end.
fn list_capacity() -> u32 {
    return min(pts.capacity, arrayLength(&visible));
}

fn point_count() -> u32 {
    let front = min(counters[C_VISIBLE], list_capacity());
    return min(counters[C_POINTS], list_capacity() - front);
}

fn find_ready(key: vec4<u32>) -> u32 {
    let n = arrayLength(&ready);
    var low = 0u;
    var high = n;
    loop {
        if low >= high { break; }
        let mid = low + (high - low) / 2u;
        if content_less(ready[mid].key, key) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    if low < n && all(ready[low].key == key) {
        return low;
    }
    return NO_SLOT;
}

// The atlas slot of a type, or NO_SLOT (no key, not resident).
fn type_slot(layer: u32, kind: u32) -> u32 {
    if layer >= arrayLength(&type_handles) {
        return NO_SLOT;
    }
    let handle = type_handles[layer];
    if kind >= handle.y || handle.x + kind >= arrayLength(&type_atlas) {
        return NO_SLOT;
    }
    let key = type_atlas[handle.x + kind].key;
    if all(key == vec4<u32>(0u)) {
        return NO_SLOT;
    }
    let found = find_ready(key);
    if found == NO_SLOT {
        return NO_SLOT;
    }
    return ready[found].slot;
}

struct PointView {
    ok: bool,
    // The view rectangle: centre in pixels, the inverse of (right, up) edge vectors in pixels, and the
    // pixels it can touch.
    c_px: vec2<f32>,
    inv: vec4<f32>,
    bound: vec2<f32>,
    // Clip-space z and w of the plant's centre, and what they gain to the rectangle's right and upper edges
    // and an atlas radius toward the eye.
    centre: vec2<f32>,
    across: vec2<f32>,
    up: vec2<f32>,
    toward: vec2<f32>,
    // The atlas's views round the eye's direction, its grid and its first view row.
    blend: ImpostorViewBlend,
    grid: u32,
    first: u32,
    // The inverse transpose of the plant's matrix, for the normals.
    normals: mat3x3<f32>,
    // The plant's index: keys its samples.
    seed: u32,
    // The record's tint seed (`impostor_tree_tint`; 0: none).
    tint: u32,
    // The type's row flags (`StoredType::flags`).
    flags: u32,
}

fn clip_to_px(c: vec4<f32>) -> vec2<f32> {
    let ndc = c.xy / c.w;
    return vec2<f32>((ndc.x * 0.5 + 0.5) * f32(pts.screen.x), (0.5 - ndc.y * 0.5) * f32(pts.screen.y));
}

// The view rectangle of the point listed `index` among the points (0 is the last entry of the list).
fn point_view(index: u32) -> PointView {
    var v: PointView;
    v.ok = false;
    let listed = visible[list_capacity() - 1u - index];
    let record = instances[listed.instance];
    let kind = stored_kind(record);
    let slot = type_slot(listed.layer, kind);
    if slot == NO_SLOT || slot >= arrayLength(&means) {
        return v;
    }
    let whole = means[slot].views;
    // No views published yet: nothing to draw it as.
    v.first = whole.x;
    v.grid = whole.y;
    let last = v.first + v.grid * v.grid - 1u;
    if v.grid < 2u || last >= arrayLength(&means) || impostor_thumb_texel(last, vec2<f32>(1.0)) >= arrayLength(&thumbs) {
        return v;
    }
    let cell = cells[listed.cell];
    let info = types[type_handles[listed.layer].x + kind];
    let scale = stored_scale(record);
    let base = stored_position(record, cell, cell.edge) - pts.origin.xyz;
    let placed = stored_model(listed.instance, cell, base);
    let model = mat3x3<f32>(placed[0].xyz, placed[1].xyz, placed[2].xyz);
    v.normals = stored_normals(cell, placed, scale);
    let home = transpose(v.normals);
    let centre = base + model * vec3<f32>(0.0, info.height * 0.5, 0.0);
    let camera = cameras[0];
    let rel = centre - camera.position_near.xyz;
    let dist = length(rel);
    if dist < 1e-3 {
        return v;
    }
    let cc = camera.view_proj * vec4<f32>(centre, 1.0);
    if cc.w <= 0.1 {
        return v;
    }
    // The rectangle faces the camera in the plant's own space, where the atlas was baked: right and up are across
    // the view direction, as the atlas's frames hold a view (`impostor_frame`), and it is the frame's size. The
    // plant's matrix then turns, stretches and mirrors it as it does the plant.
    let dir = normalize(home * rel);
    let extent = unpack2x16float(whole.w);
    var right = cross(dir, home * stored_up(listed.instance, cell, scale));
    if dot(right, right) < 1e-6 {
        right = vec3<f32>(1.0, 0.0, 0.0);
    }
    right = normalize(right);
    let up = cross(right, dir);
    let ca = camera.view_proj * vec4<f32>(centre + model * (right * extent.x), 1.0);
    let cb = camera.view_proj * vec4<f32>(centre + model * (up * extent.y), 1.0);
    let ct = camera.view_proj * vec4<f32>(model * -dir * unpack2x16float(whole.z).y, 0.0);
    if ca.w <= 0.1 || cb.w <= 0.1 {
        return v;
    }
    v.c_px = clip_to_px(cc);
    let ex = clip_to_px(ca) - v.c_px;
    let ey = clip_to_px(cb) - v.c_px;
    let det = ex.x * ey.y - ex.y * ey.x;
    if abs(det) < 1e-12 {
        return v;
    }
    v.inv = vec4<f32>(ey.y, -ey.x, -ex.y, ex.x) / det;
    v.bound = abs(ex) + abs(ey);
    v.centre = cc.zw;
    v.across = ca.zw - cc.zw;
    v.up = cb.zw - cc.zw;
    v.toward = ct.zw;
    v.blend = impostor_view_blend(whole.z & 0xffffu, v.grid, -dir);
    v.seed = listed.instance;
    v.tint = stored_variant(record);
    v.flags = info.flags;
    v.ok = true;
    return v;
}

// What a plant shows at a pixel: nothing (`depth` 0), or the sample's reversed-Z depth, the row of the view it is
// of and its thumb's texel.
struct PointSample {
    depth: f32,
    row: u32,
    texel: u32,
}

// The sample of the plant at pixel `p`: inside its rectangle and let through by the foliage share there. The draws
// (the impostors', so the temporal resolve reaches the share in fewer frames than by chance) are keyed by the
// plant, not its place in the cull's list, so a plant has the same samples whatever else is listed and whichever
// order the cull wrote.
fn point_sample(v: PointView, p: vec2<i32>) -> PointSample {
    let d = vec2<f32>(p) + vec2<f32>(0.5) - v.c_px;
    let ab = vec2<f32>(v.inv.x * d.x + v.inv.y * d.y, v.inv.z * d.x + v.inv.w * d.y);
    if any(abs(ab) > vec2<f32>(1.0)) {
        return PointSample(0.0, 0u, 0u);
    }
    let draws = impostor_stratified(vec2<u32>(p), pts.frame, v.seed);
    var blend = v.blend;
    let cell = blend.cells[impostor_view_drawn(blend, draws.x)];
    let row = v.first + cell.y * v.grid + cell.x;
    let texel = impostor_thumb_texel(row, ab * 0.5 + 0.5);
    if draws.y >= unpack4x8unorm(thumbs[texel].look).w {
        return PointSample(0.0, 0u, 0u);
    }
    let lift = unpack4x8unorm(thumbs[texel].shape).w * 2.0 - 1.0;
    let zw = v.centre + v.across * ab.x + v.up * ab.y + v.toward * lift;
    return PointSample(clamp(zw.x / zw.y, 0.0, 1.0), row, texel);
}

// The pixels whose sample points can fall in the rectangle, lo..hi inclusive, on screen (hi < lo: none).
fn point_span(v: PointView) -> array<vec2<i32>, 2> {
    let lo = vec2<i32>(ceil(v.c_px - v.bound - vec2<f32>(0.5)));
    let hi = vec2<i32>(floor(v.c_px + v.bound - vec2<f32>(0.5)));
    let size = vec2<i32>(pts.screen);
    let a = max(lo, vec2<i32>(0));
    let b = min(min(hi, size - vec2<i32>(1)), a + vec2<i32>(MAX_SPAN - 1));
    return array<vec2<i32>, 2>(a, b);
}

fn entry_index(workgroup: vec3<u32>, lane: u32) -> u32 {
    return (workgroup.y * DISPATCH_X + workgroup.x) * WG_SIZE + lane;
}

@compute @workgroup_size(1)
fn cs_args() {
    let groups = (point_count() + WG_SIZE - 1u) / WG_SIZE;
    dispatch[0] = min(groups, DISPATCH_X);
    dispatch[1] = max((groups + DISPATCH_X - 1u) / DISPATCH_X, 1u);
    dispatch[2] = 1u;
}

@compute @workgroup_size(64)
fn cs_depth(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = entry_index(workgroup, lane);
    if index >= point_count() {
        return;
    }
    let v = point_view(index);
    if !v.ok {
        return;
    }
    let span = point_span(v);
    let width = pts.screen.x;
    for (var y = span[0].y; y <= span[1].y; y++) {
        for (var x = span[0].x; x <= span[1].x; x++) {
            let depth = point_sample(v, vec2<i32>(x, y)).depth;
            if depth > 0.0 {
                atomicMax(&depthbuf[u32(y) * width + u32(x)], bitcast<u32>(depth));
            }
        }
    }
}

@compute @workgroup_size(64)
fn cs_ids(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = entry_index(workgroup, lane);
    if index >= point_count() {
        return;
    }
    let v = point_view(index);
    if !v.ok {
        return;
    }
    let span = point_span(v);
    let width = pts.screen.x;
    for (var y = span[0].y; y <= span[1].y; y++) {
        for (var x = span[0].x; x <= span[1].x; x++) {
            let depth = point_sample(v, vec2<i32>(x, y)).depth;
            if depth > 0.0 {
                let i = u32(y) * width + u32(x);
                if bitcast<u32>(depth) + DEPTH_STEPS >= atomicLoad(&depthbuf[i]) {
                    atomicMax(&ids[i], index + 1u);
                }
            }
        }
    }
}

// Linear colour in 32 bits (9 bits a channel, a shared 5 bit exponent), never 0.
fn pack_rgb9e5(c_in: vec3<f32>) -> u32 {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(65000.0));
    let m = max(max(c.r, c.g), max(c.b, 1e-6));
    let e = clamp(ceil(log2(m)) + 16.0, 0.0, 31.0);
    let s = exp2(e - 16.0 - 9.0);
    let q = min(vec3<u32>(c / s + vec3<f32>(0.5)), vec3<u32>(511u));
    return q.r | (q.g << 9u) | (q.b << 18u) | (u32(e) << 27u) | 1u;
}

@compute @workgroup_size(64)
fn cs_pack(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * DISPATCH_X * WG_SIZE;
    let total = pts.screen.x * pts.screen.y;
    if i >= total {
        return;
    }
    let owner = atomicLoad(&ids[i]);
    if owner == 0u {
        pixels[i] = vec4<u32>(0u);
        return;
    }
    let v = point_view(owner - 1u);
    let hit = point_sample(v, vec2<i32>(vec2<u32>(i % pts.screen.x, i / pts.screen.x)));
    if !v.ok || hit.depth <= 0.0 {
        pixels[i] = vec4<u32>(0u);
        return;
    }
    let look = unpack4x8unorm(thumbs[hit.texel].look).rgb;
    let shape = unpack4x8unorm(thumbs[hit.texel].shape);
    let n = normalize(v.normals * impostor_oct_decode(IMPOSTOR_SPHERE, shape.xy));
    // How coherent the leaves are is the view's mean spread, which the lighting takes as the crown's
    // (`surface_with_crown_spread`).
    let s = means[hit.row].surface;
    // The atlas's own light through (`impostor_light_through`; 0: none) takes the place of the normal's y, of
    // which the sign stays: its tint's 24 bits over 5 of its directional share, then the sign and two marks. Their
    // last says that the plant takes no decals, the one before it which of the two the word is.
    let through = means[hit.row].views.x;
    let own = ((through & 0x7fffff80u) << 1u) | ((through & 0x7cu) << 1u) | select(0u, 4u, n.y < 0.0) | 2u;
    pixels[i] = vec4<u32>(
        pack_rgb9e5(impostor_tree_tint(v.tint, look * look)),
        pack2x16snorm(n.xz),
        select(bitcast<u32>(n.y) & ~3u, own, through != 0u) | select(0u, 1u, (v.flags & INSTANCE_FLAG_NO_DECALS) != 0u),
        // Roughness, occlusion, spread and transmission (no metallic: leaves, as the reference's shading).
        pack4x8unorm(vec4<f32>(clamp(s.y, 0.045, 1.0), shape.z, s.x, s.w / IMPOSTOR_TRANSMISSION_SCALE)),
    );
}
