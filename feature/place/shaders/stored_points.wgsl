//!use helio_prelude
//!use helio_foliage_stored
//!use helio_foliage_stored_visible
//!use mesh_impostor_ready
//!use mesh_impostor_mean
//!use mesh_impostor_view_mapping

// Far points: stored plants too small to march (the cull listed them from the end of the visible
// list, `C_POINTS` of them) drawn without a row, a box or an atlas read. Each plant is the
// rectangle of its crown frame facing the camera; every pixel whose sample point lies in the
// rectangle is covered with the probability of the foliage share of the views facing the eye, and
// its surface is those views' mean look (`impostor_mean`'s view rows: albedo, occlusion, normal,
// spread, roughness, transmission), blended by the views' sharpened weights round the eye's
// direction in the plant's space. The nearest sample per pixel wins, found in two passes
// over the same plants because WGSL has only 32-bit atomics: the first keeps the largest depth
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
// pixel_span, `tf_far_compute.wgsl` cs_raster); the surface is its "mean" mode (`colour_mean`, COL 1:
// the view's mean texel, the tree's tint on its leaves), with the three views' expected look in place of
// one view picked by chance per sample, and the coverage of a sample from the views' foliage share in
// place of the atlas texel's (no atlas is bound here).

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

const WG_SIZE: u32 = 64u;
const DISPATCH_X: u32 = 65535u;
// The most pixels a point covers along each axis: a point is under a few pixels by the handover.
const MAX_SPAN: i32 = 4;
const NO_SLOT: u32 = 0xffffffffu;

// Entries the list holds (`foliage.stored_list_capacity_k`): the points are listed from its end.
fn list_capacity() -> u32 {
    return min(pts.capacity, arrayLength(&visible));
}

fn point_count() -> u32 {
    let front = min(counters[C_VISIBLE], list_capacity());
    return min(counters[C_POINTS], list_capacity() - front);
}

fn rnd01(h: u32) -> f32 {
    return f32(h >> 8u) / 16777216.0;
}

// A number in [0, 1) for (pixel, frame, point, channel): white noise, new every frame, so the
// temporal resolve integrates the estimator (the reference's NOISE 0).
fn rand(p: vec2<u32>, key: u32, channel: u32) -> f32 {
    return rnd01(helio_pcg(p.x * 1973u + p.y * 9277u) ^ helio_pcg(pts.frame * 2654435761u + key * 97u + channel));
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
    // Reversed-Z depth of the plant's centre.
    depth: f32,
    mean: ImpostorMean,
    // The plant's rotation and scale, columns, for the mean normal.
    model: mat3x3<f32>,
    // From the plant to the eye, unit, frame space.
    toward: vec3<f32>,
    // The plant's index: keys its samples.
    seed: u32,
    // The record's tint seed (`impostor_tree_tint`; 0: none).
    tint: u32,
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
    let whole = means[slot];
    // No mean published yet: nothing to draw it as.
    if whole.albedo.w <= 0.0 {
        return v;
    }
    let cell = cells[listed.cell];
    let info = types[type_handles[listed.layer].x + kind];
    let scale = stored_scale(record);
    let base = stored_position(record, cell, cell.edge) - pts.origin.xyz;
    let reach = max(info.radius, info.height * 0.5) * scale;
    let centre = base + vec3<f32>(0.0, info.height * 0.5 * scale, 0.0);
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
    // The rectangle faces the camera: right and up are across the view direction.
    let dir = rel / dist;
    var right = cross(vec3<f32>(0.0, 1.0, 0.0), dir);
    if dot(right, right) < 1e-6 {
        right = vec3<f32>(1.0, 0.0, 0.0);
    }
    right = normalize(right);
    let up = cross(dir, right);
    let ca = camera.view_proj * vec4<f32>(centre + right * reach, 1.0);
    let cb = camera.view_proj * vec4<f32>(centre + up * reach, 1.0);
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
    v.depth = cc.z / cc.w;
    let m = stored_model(record, base);
    v.model = mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);
    v.toward = -dir;
    v.mean = view_mean(whole, v.model, -dir);
    v.seed = listed.instance;
    v.tint = stored_variant(record);
    v.ok = v.depth > 0.0 && v.depth < 1.0 && v.mean.albedo.w > 0.0;
    return v;
}

// The look of the views of `whole`'s atlas facing `toward` (frame space, unit, from the plant to the eye),
// `model` the plant's rotation and scale: the three views round the direction in the plant's space, their
// means weighted as the march picks them. An atlas without view rows reads as its whole mean.
fn view_mean(whole: ImpostorMean, model: mat3x3<f32>, toward: vec3<f32>) -> ImpostorMean {
    let first = whole.views.x;
    let grid = whole.views.y;
    if grid < 2u || first + grid * grid > arrayLength(&means) {
        return whole;
    }
    // Rotation and uniform scale (tilts are rotations): the transpose takes the direction home.
    let local = normalize(transpose(model) * toward);
    let blend = impostor_view_blend(whole.views.z, grid, local);
    let row = vec3<u32>(
        blend.cells[0].y * grid + blend.cells[0].x,
        blend.cells[1].y * grid + blend.cells[1].x,
        blend.cells[2].y * grid + blend.cells[2].x,
    ) + vec3<u32>(first);
    return impostor_mean_blend(means[row.x], means[row.y], means[row.z], blend.sharpened);
}

// Whether the sample point of pixel `p` is on the plant: inside its rectangle and let through by
// the mean foliage share. The draw is keyed by the plant (its index), not its place in the cull's list, so a
// plant has the same samples whatever else is listed and whichever order the cull wrote.
fn sample_hits(v: PointView, p: vec2<i32>, key: u32) -> bool {
    let d = vec2<f32>(p) + vec2<f32>(0.5) - v.c_px;
    let ab = vec2<f32>(v.inv.x * d.x + v.inv.y * d.y, v.inv.z * d.x + v.inv.w * d.y);
    if any(abs(ab) > vec2<f32>(1.0)) {
        return false;
    }
    return rand(vec2<u32>(p), key, 7u) < v.mean.albedo.w;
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
    let bits = bitcast<u32>(v.depth);
    for (var y = span[0].y; y <= span[1].y; y++) {
        for (var x = span[0].x; x <= span[1].x; x++) {
            if sample_hits(v, vec2<i32>(x, y), v.seed) {
                atomicMax(&depthbuf[u32(y) * width + u32(x)], bits);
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
    let bits = bitcast<u32>(v.depth);
    for (var y = span[0].y; y <= span[1].y; y++) {
        for (var x = span[0].x; x <= span[1].x; x++) {
            if sample_hits(v, vec2<i32>(x, y), v.seed) {
                let i = u32(y) * width + u32(x);
                if atomicLoad(&depthbuf[i]) == bits {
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

// A plant's own colour: its record's tint seed as the impostor takes it; a plant without one a brightness
// of its own, so a stand is not one flat tone (the same plant the same every frame).
fn tinted(v: PointView) -> vec3<f32> {
    if v.tint != 0u {
        return impostor_tree_tint(v.tint, v.mean.albedo.rgb);
    }
    return v.mean.albedo.rgb * (0.9 + 0.2 * rnd01(helio_pcg(v.seed * 7919u + 11u)));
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
    if !v.ok {
        pixels[i] = vec4<u32>(0u);
        return;
    }
    // The views' mean normal, unit and facing the eye (the reference's `n_dir`); how coherent the leaves are
    // is the mean spread, which the lighting takes as the crown's (`surface_with_crown_spread`).
    let normal = v.model * v.mean.normal.xyz;
    var n = v.toward;
    if dot(normal, normal) > 1e-12 {
        n = normalize(normal);
        if dot(n, v.toward) < 0.0 {
            n = -n;
        }
    }
    let s = v.mean.surface;
    pixels[i] = vec4<u32>(
        pack_rgb9e5(tinted(v)),
        pack2x16snorm(n.xz),
        bitcast<u32>(n.y),
        // Roughness, occlusion, spread and transmission (no metallic: leaves, as the reference's shading).
        pack4x8unorm(vec4<f32>(clamp(s.y, 0.045, 1.0), v.mean.normal.w, s.x, s.w / IMPOSTOR_TRANSMISSION_SCALE)),
    );
}
