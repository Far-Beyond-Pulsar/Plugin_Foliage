// What presses foliage down (feet, wheels, bodies), and the trail it leaves: shared by the
// pass that gathers who presses and lays the trail (foliage_interactors.wgsl) and by the
// draw that reads both (foliage_pressed.wgsl).
//
// The trail is a table of the places somebody trod, not of blades (they are placed again
// at every step between bands) and not a map around the eye (which way is the ground on a
// planet?): the world is cut into cells, and a cell somebody trod has an entry, found by
// its hash. It has no edge and no up, and costs the same wherever the eye goes. The
// oldest places are forgotten when it is full.

/// Interactors a blade looks at, at most (`FOLIAGE_MAX_INTERACTORS`).
const FOLIAGE_MAX_INTERACTORS: u32 = 16u;
/// The angle (radians) foliage lies over at most under an interactor.
const FOLIAGE_PRESS_ANGLE: f32 = 1.35;
/// The share of it that is left once nobody stands on it.
const FOLIAGE_TRAIL_STAYS: f32 = 0.85;
/// Seconds until foliage of stiffness 1 stands again; stiffer foliage is as much faster.
const FOLIAGE_TRAIL_RISES: f32 = 300.0;
/// How large a cell is (m).
const FOLIAGE_TRAIL_CELL: f32 = 0.2;
/// The table's cells (`FOLIAGE_TRAIL_CELLS`), and those a place may be in.
const FOLIAGE_TRAIL_CELLS: u32 = 131072u;
const FOLIAGE_TRAIL_WAYS: u32 = 4u;

/// One gathered interactor: render-space position and radius, velocity and wake
/// (seconds), and strength (x).
struct Interactor {
    at_radius: vec4<f32>,
    velocity_wake: vec4<f32>,
    strength: vec4<f32>,
}

/// How much something of `radius` presses what is `far` from its middle.
fn foliage_press_weight(radius: f32, far: f32) -> f32 {
    return 1.0 - smoothstep(0.5 * radius, radius, far);
}

/// Where to foliage lies, `across` from the path of what presses it, which goes `moving`:
/// away from it, and on along with it where it walks over the blade. Not unit length.
fn foliage_press_way(across: vec3<f32>, radius: f32, moving: vec3<f32>) -> vec3<f32> {
    let far = length(across);
    let away = select(vec3<f32>(0.0), across / far, far > 1.0e-4) * min(far / (0.3 * radius), 1.0);
    let ahead = select(vec3<f32>(0.0), normalize(moving), dot(moving, moving) > 1.0e-6);
    return away + 0.6 * ahead;
}

/// The share of a trail that is left after `age` seconds.
fn foliage_trail_left(age: f32, stiffness: f32) -> f32 {
    return 1.0 - smoothstep(0.0, 1.0, age * stiffness / FOLIAGE_TRAIL_RISES);
}

fn foliage_trail_hash(cell: vec3<i32>, seed: u32) -> u32 {
    let c = bitcast<vec3<u32>>(cell);
    var h = seed ^ (c.x * 0x9e3779b1u) ^ (c.y * 0x85ebca77u) ^ (c.z * 0xc2b2ae3du);
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    return h ^ (h >> 15u);
}

/// What an entry says it is of (never 0: nobody's), and the first place it may be in.
fn foliage_trail_key(cell: vec3<i32>) -> u32 {
    return foliage_trail_hash(cell, 0x5bd1e995u) | 1u;
}

fn foliage_trail_first(cell: vec3<i32>) -> u32 {
    return (foliage_trail_hash(cell, 0u) % (FOLIAGE_TRAIL_CELLS / FOLIAGE_TRAIL_WAYS)) * FOLIAGE_TRAIL_WAYS;
}
