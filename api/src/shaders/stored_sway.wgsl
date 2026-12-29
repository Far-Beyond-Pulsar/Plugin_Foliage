// How a stored plant leans in the level's wind: the plant tier of the wind (the whole plant), one
// rule for every representation of it, so its geometry and its impostor move alike and the
// hand-over between them does not jump. The motion is the sway band of the foliage wind model
// (`//!use helio_foliage_sway`, which this needs), read at the plant's root: a shear about the base,
// each point moving by `lean` a metre of its height along the plant's own upright axis, square to that
// axis: a standing plant's top goes with the wind, and so does the tip of one that hangs. A shear is a linear map, so a
// drawer gets it from the plant's model and normal matrices alone, and last frame's lean gives the
// previous model its motion vectors are made from. A still plant (no wind, or
// `foliage.stored_sway` 0) keeps its model bit for bit.

// The most a plant leans (metres a metre of height). The bound its culling pads by.
const STORED_SWAY_MAX_LEAN: f32 = 0.08;
// Lean for a metre of the wind model's offset at unit response, at `foliage.stored_sway` 1.
const STORED_SWAY_PER_OFFSET: f32 = 0.25;

struct StoredLean {
    // This frame's lean, and the previous frame's.
    now: vec3<f32>,
    prev: vec3<f32>,
    // The plant's upright axis (unit).
    up: vec3<f32>,
}

// How long the plants are taken to be, for how often they swing (metres).
const STORED_SWAY_HEIGHT: f32 = 8.0;
// How many metres lie between plants that swing by themselves (1/m). A phase from the place and not
// from the record: every representation works it out alike, whatever it rounds.
const STORED_SWAY_APART: f32 = 0.3;

// The lean for the wind model's offset `offset` along the ground: what of it is square to `up`.
fn stored_lean_limit(offset: vec3<f32>, up: vec3<f32>) -> vec3<f32> {
    let lean = offset * (STORED_SWAY_MAX_LEAN / max(length(offset), STORED_SWAY_MAX_LEAN));
    return lean - up * dot(lean, up);
}

// The lean of the plant rooted at `root` (world metres, so its phase does not step with the frame's
// origin, `origin`). `clock`: x the wind clock t, y the previous frame's, z `foliage.stored_sway` (0: no wind
// blows or the setting is off; the clock is then not read). `up`: `stored_up`, of any length.
fn stored_lean(wind: FrameWind, root: vec3<f32>, origin: vec3<f32>, up: vec3<f32>, clock: vec4<f32>) -> StoredLean {
    if !(clock.z > 0.0) || all(wind.velocity == vec3<f32>(0.0)) {
        return StoredLean(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0));
    }
    let axis = up / max(length(up), 1e-12);
    let phase = 0.5 + 0.5 * helio_wind_noise(root.xz * STORED_SWAY_APART);
    let plant = HelioWindPlant(root - origin, STORED_SWAY_HEIGHT, mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)), phase, 0.5);
    let pair = helio_wind_offset_pair(wind, plant, 0.0, 1.0, 0u, vec3<f32>(1.0, 0.0, 0.0), clock.x, clock.y);
    let k = clock.z * STORED_SWAY_PER_OFFSET;
    return StoredLean(stored_lean_limit(pair.now * k, axis), stored_lean_limit(pair.prev * k, axis), axis);
}

// `model` (rotation and scale, then the root as its translation) leaned by `lean` along `up` about the root.
fn stored_lean_model(model: mat4x4<f32>, lean: vec3<f32>, up: vec3<f32>) -> mat4x4<f32> {
    if all(lean == vec3<f32>(0.0)) {
        return model;
    }
    return mat4x4<f32>(
        model[0] + vec4<f32>(lean * dot(up, model[0].xyz), 0.0),
        model[1] + vec4<f32>(lean * dot(up, model[1].xyz), 0.0),
        model[2] + vec4<f32>(lean * dot(up, model[2].xyz), 0.0),
        model[3],
    );
}

// The normal matrix (the inverse transpose) of the leaned model, from the still one's.
fn stored_lean_normals(n: mat3x3<f32>, lean: vec3<f32>, up: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(n[0] - up * dot(lean, n[0]), n[1] - up * dot(lean, n[1]), n[2] - up * dot(lean, n[2]));
}
