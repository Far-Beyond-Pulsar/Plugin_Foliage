// How a stored plant leans in the level's wind: the plant tier of the wind (the whole plant), one
// rule for every representation of it, so its geometry and its impostor move alike and the
// hand-over between them does not jump. The motion is the sway band of the foliage wind model
// (`//!use helio_foliage_wind`, which this needs), read at the plant's root: a shear about the base,
// each point moving by `lean` a metre of its height, horizontally. A shear is a linear map, so a
// drawer gets it from the plant's model and normal matrices alone, and last frame's lean gives the
// previous model its motion vectors are made from. A still plant (no wind, or
// `foliage.stored_sway` 0) keeps its model bit for bit.

// The most a plant leans (metres a metre of height). The bound its culling pads by.
const STORED_SWAY_MAX_LEAN: f32 = 0.08;
// Lean for a metre of the wind model's offset at unit response, at `foliage.stored_sway` 1.
const STORED_SWAY_PER_OFFSET: f32 = 0.25;

struct StoredLean {
    // This frame's lean (world x and z), and the previous frame's.
    now: vec2<f32>,
    prev: vec2<f32>,
}

fn stored_lean_limit(lean: vec2<f32>) -> vec2<f32> {
    return lean * (STORED_SWAY_MAX_LEAN / max(length(lean), STORED_SWAY_MAX_LEAN));
}

// The lean of the plant rooted at `root` (world metres, so the pattern does not step with the frame's
// origin). `clock`: x the wind clock t, y the previous frame's, z `foliage.stored_sway` (0: no wind
// blows or the setting is off; the clock is then not read).
fn stored_lean(wind: Wind, root: vec3<f32>, clock: vec4<f32>) -> StoredLean {
    if !(clock.z > 0.0) || wind.direction_speed.w <= 0.0 {
        return StoredLean(vec2<f32>(0.0), vec2<f32>(0.0));
    }
    let pair = helio_wind_offset_pair(
        wind, root + vec3<f32>(0.0, 1.0, 0.0), root, 1.0, 0u, vec3<f32>(1.0, 0.0, 0.0), clock.x, clock.y);
    let k = clock.z * STORED_SWAY_PER_OFFSET;
    return StoredLean(stored_lean_limit(pair.now.xz * k), stored_lean_limit(pair.prev.xz * k));
}

// `model` (rotation and scale, then the root as its translation) leaned about the root.
fn stored_lean_model(model: mat4x4<f32>, lean: vec2<f32>) -> mat4x4<f32> {
    if all(lean == vec2<f32>(0.0)) {
        return model;
    }
    return mat4x4<f32>(
        model[0] + vec4<f32>(lean.x * model[0].y, 0.0, lean.y * model[0].y, 0.0),
        model[1] + vec4<f32>(lean.x * model[1].y, 0.0, lean.y * model[1].y, 0.0),
        model[2] + vec4<f32>(lean.x * model[2].y, 0.0, lean.y * model[2].y, 0.0),
        model[3],
    );
}

// A column of the normal matrix (the inverse transpose) of the leaned model, from the same column of
// the upright one.
fn stored_lean_normal(n: vec3<f32>, lean: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(n.x, n.y - (lean.x * n.x + lean.y * n.z), n.z);
}
