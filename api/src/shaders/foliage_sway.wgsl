// Helio foliage sway — the three-band displacement model, shared.
//
// Prepended to any shader whose source contains `//!use helio_foliage_sway`.
// Needs `//!use frame_wind`: the wind it sways in is the frame's
// (helio_frame_api::wind), whose gusts pass from plant to plant.
//
// This exists because grass blades, tree world-position-offset and impostor cards
// are three different rasterisation paths that draw the *same plant* at different
// distances, and two of them are on screen simultaneously inside every LOD
// cross-fade band. If those paths each grew their own `sin(time)` the silhouettes
// would shear against each other across the fade, which is exactly the artefact
// the stochastic cross-fade is supposed to hide. One implementation, included
// everywhere, is the only way the three stay in phase.
//
// ── Two times ───────────────────────────────────────────────────────────────
//
// The model is evaluated for this frame and the one before
// (`helio_wind_offset_pair`): the second fills the G-buffer's velocity target.
// Without it a moving blade reports no motion, TAA reprojects it onto what was
// behind it, and every blade of grass in the frame smears.
//
// ── No bindings ─────────────────────────────────────────────────────────────
//
// This module declares no bindings and samples no textures, for the same reason
// the prelude does not declare `camera`: group and binding are the caller's
// business, and a wind model that needed a bind group could not be called from a
// vertex stage that has already spent its groups on the scene database. The
// including shader declares its own:
//
//     //!use frame_wind
//     //!use helio_foliage_sway
//     @group(0) @binding(3) var<uniform> wind: FrameWind;
//
// Consequently the noise below is arithmetic, not a texture fetch.

// ── What makes it look like wind ────────────────────────────────────────────
//
// The gusts are the waves. Every plant leans as far as the air at its root pushes
// it, so a gust is seen crossing a meadow, at the wind's speed and over its own
// width. Whatever else a plant does it does by itself: it swings about its lean at
// the rate its own length gives it, out of step with its neighbours, and its tip
// flutters. A phase that runs along the ground (a sine of the place) makes rows
// that march through a field at one speed, in a calm and in a storm alike.

// ── Tuning ──────────────────────────────────────────────────────────────────
// All amplitudes are in metres per (m/s) of the wind at the plant, so doubling it
// doubles the displacement. Nothing here is per-foliage-type: per-type authoring
// goes through `response`, which is `GpuFoliageType::wind_response`.

const HELIO_WIND_TAU: f32 = 6.28318530718;

// Harder wind moves everything further and never faster: a rate that hung on the wind
// would throw every phase about whenever the weather changed it, the more the longer
// the game runs.

/// How far a stem's top leans.
const HELIO_WIND_LEAN_METRES_PER_MPS: f32 = 0.024;
/// The swing about the lean, as a share of it: in even air, and what a gust adds,
/// whose air is rough.
const HELIO_WIND_SWING_CALM: f32 = 0.16;
const HELIO_WIND_SWING_GUST: f32 = 0.24;
/// Swinging sideways, as a share of downwind. A stem that only moves in the wind
/// plane reads as a hinge, not a plant.
const HELIO_WIND_SWING_LATERAL: f32 = 0.6;
/// How often a stem of a metre swings, in Hz. A longer one swings slower, by the
/// square root of its length: short grass 1.7 times a second, a tree of 10 m once
/// in four seconds.
const HELIO_WIND_SWING_HZ: f32 = 0.85;
/// How much plants of one length differ in it, so that those that start together
/// do not stay together.
const HELIO_WIND_SWING_SPREAD: f32 = 0.3;

const HELIO_WIND_FLUTTER_HZ: f32 = 1.2;
const HELIO_WIND_FLUTTER_METRES_PER_MPS: f32 = 0.008;
/// Flutter phase accumulated per metre along the stem (rad/m).
const HELIO_WIND_FLUTTER_ALONG_STEM: f32 = 5.5;
/// The flutter there is without a gust, as a share of it in the strongest.
const HELIO_WIND_FLUTTER_CALM: f32 = 0.4;

const HELIO_WIND_JITTER_HZ: f32 = 3.0;
const HELIO_WIND_JITTER_METRES_PER_MPS: f32 = 0.0025;

// ── Deterministic hashing ───────────────────────────────────────────────────
// Integer bit-mixing, not `fract(sin(x) * 43758.5453)`. The sine trick is the
// usual shader-hash shortcut and it is wrong for this use: `sin` is only
// guaranteed to a few ULP and vendors disagree on large arguments, so the same
// blade hashes differently on two GPUs — and worse, the blade geometry path and
// the impostor path can disagree *on the same GPU* if the compiler contracts the
// multiply differently in each. Wind phase must be bit-stable, because the
// cross-fade blends two representations of one plant and any phase difference
// between them shows up as a shearing silhouette.

/// Bit-mixer (the "lowbias32" finaliser). Avalanches well enough that adjacent
/// seeds produce unrelated phases, which is the entire requirement.
fn helio_wind_hash_u32(x: u32) -> u32 {
    var h = x;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

/// Hash to [0, 1).
fn helio_wind_hash_unorm(x: u32) -> f32 {
    return f32(helio_wind_hash_u32(x)) * (1.0 / 4294967296.0);
}

/// Hash one integer lattice cell to [0, 1).
///
/// The coordinates are *bitcast*, not converted. Foliage tiles have negative
/// world coordinates as a matter of course, and converting a negative `i32` to
/// `u32` in WGSL yields an indeterminate value — which would make the noise
/// field differ across the world origin depending on the backend.
fn helio_wind_lattice(cell: vec2<i32>) -> f32 {
    let c = bitcast<vec2<u32>>(cell);
    return helio_wind_hash_unorm((c.x * 73856093u) ^ (c.y * 19349663u));
}

/// Smooth value noise over the XZ plane, in [-1, 1].
///
/// Two dimensions, not three, deliberately: a wind field varies horizontally,
/// and adding a Y axis would only decorrelate two plants standing at different
/// altitudes — while doubling the lattice taps from four to eight in a function
/// that runs twice per vertex (once at `t`, once at `t - dt`).
///
/// Value noise rather than a hash of the floored cell because the phase field
/// must be *continuous*: a hard phase step at a cell boundary draws a visible
/// seam straight across a meadow, with the plants either side of it swaying
/// against each other.
fn helio_wind_noise(p: vec2<f32>) -> f32 {
    let base = floor(p);
    let f = p - base;
    // Hermite fade, so the field is C1 across cell boundaries. Plain linear
    // interpolation is C0 and its derivative discontinuity is visible as a
    // faint grid in the sway pattern.
    let w = f * f * (3.0 - 2.0 * f);

    let c = vec2<i32>(base);
    let n00 = helio_wind_lattice(c);
    let n10 = helio_wind_lattice(c + vec2<i32>(1, 0));
    let n01 = helio_wind_lattice(c + vec2<i32>(0, 1));
    let n11 = helio_wind_lattice(c + vec2<i32>(1, 1));

    return mix(mix(n00, n10, w.x), mix(n01, n11, w.x), w.y) * 2.0 - 1.0;
}

// ── Frames ──────────────────────────────────────────────────────────────────

/// `velocity` along the ground of a plant with `axes`, in them, as fast as it is: on
/// the side of a planet the level's wind would else blow into the ground.
fn helio_wind_over(axes: mat3x3<f32>, velocity: vec3<f32>) -> vec3<f32> {
    let v = velocity * axes;
    let across = length(v.xz);
    return vec3<f32>(v.x, 0.0, v.z) * (length(v) / max(across, 1e-4)) * step(1e-4, across);
}

/// A unit axis perpendicular to the wind, in the horizontal plane.
///
/// Falls back to +X when the wind points straight up: `cross` degenerates there
/// and normalising it would put a NaN into the vertex position, which discards
/// the primitive. "All vegetation vanished, no shader error" is the worst
/// failure mode available, so it is guarded rather than assumed away.
fn helio_wind_side_axis(dir: vec3<f32>) -> vec3<f32> {
    let side = cross(dir, vec3<f32>(0.0, 1.0, 0.0));
    let len2 = dot(side, side);
    return select(
        vec3<f32>(1.0, 0.0, 0.0),
        side * inverseSqrt(max(len2, 1e-12)),
        len2 > 1e-8,
    );
}

// ── The bands (sway, flutter, jitter), composed ────────────────────────────

struct HelioWindPair {
    now: vec3<f32>,
    prev: vec3<f32>,
}

/// A plant as the wind finds it.
struct HelioWindPlant {
    /// Its root, metres from the frame's origin: where its gust is read.
    root: vec3<f32>,
    /// Its height as it grew (metres), whatever a drawer scales it by: its swing's
    /// rate hangs on it.
    height: f32,
    /// Its axes in the space `root` is in (y up it). What it is moved by is in them.
    axes: mat3x3<f32>,
    /// Where in its swing it is, and how fast it swings among its like (0 to 1 each):
    /// one for all of it, and for all ways it is drawn.
    phase: f32,
    pace: f32,
}

/// The wind's offset, in the plant's axes, of a point of it (`along` metres from its
/// root, `height_frac` of the way up, on a blade or leaf of `seed`) now (`time_now`) and
/// a frame ago (`time_prev`): the pair a vertex needs for its motion vector. Three bands,
/// scaled by `response` (sway, flutter, jitter): the whole plant leaning with the gusts
/// and swinging, tips more; a ripple up the stem; a shiver.
fn helio_wind_offset_pair(
    wind: FrameWind,
    plant: HelioWindPlant,
    along: f32,
    height_frac: f32,
    seed: u32,
    response: vec3<f32>,
    time_now: f32,
    time_prev: f32,
) -> HelioWindPair {
    var out = HelioWindPair(vec3<f32>(0.0), vec3<f32>(0.0));
    if !(length(wind.velocity) > 0.0) {
        return out;
    }
    // Clamped rather than trusted: `height_frac` usually arrives from a packed u8 or a
    // divide by a per-type height, and an out-of-range value would be squared into a
    // large sway amplitude and throw the vertex across the scene.
    let h = clamp(height_frac, 0.0, 1.0);
    let air = wind_air(wind, plant.root);
    let gusts = vec2<f32>(air.gust, air.gust_before);
    // The air along the ground the plant stands on, at its whole speed.
    var blows = array<vec3<f32>, 2>(
        helio_wind_over(plant.axes, air.velocity), helio_wind_over(plant.axes, air.velocity_before));
    var sides = array<vec3<f32>, 2>(helio_wind_side_axis(blows[0]), helio_wind_side_axis(blows[1]));
    let times = vec2<f32>(time_now, time_prev);
    let own = plant.phase * HELIO_WIND_TAU;

    // Sway: the lean the air there gives it, and a swing about that at the plant's own
    // rate, a fundamental and an incommensurate second mode (2.17, not 2: no loop).
    if response.x > 0.0 {
        let hz = HELIO_WIND_SWING_HZ * (1.0 + HELIO_WIND_SWING_SPREAD * (plant.pace - 0.5))
            / sqrt(max(plant.height, 0.05));
        let reach = response.x * h * h * HELIO_WIND_LEAN_METRES_PER_MPS;
        for (var i = 0u; i < 2u; i++) {
            let t = HELIO_WIND_TAU * hz * times[i] + own;
            let swing = HELIO_WIND_SWING_CALM + HELIO_WIND_SWING_GUST * gusts[i];
            let ahead = (sin(t) * 0.75 + sin(t * 2.17 + 1.3) * 0.25) * swing;
            let sideways = sin(t * 0.83 + own * 1.7) * HELIO_WIND_SWING_LATERAL * swing;
            let sway = (blows[i] * (1.0 + ahead) + sides[i] * (sideways * length(blows[i]))) * reach;
            if i == 0u { out.now += sway; } else { out.prev += sway; }
        }
    }
    // Flutter: a ripple up the stem, each blade's its own.
    if response.y > 0.0 {
        let phase = own + helio_wind_hash_unorm(seed ^ 0x2545f491u) * HELIO_WIND_TAU - along * HELIO_WIND_FLUTTER_ALONG_STEM;
        let amplitude = response.y * h * HELIO_WIND_FLUTTER_METRES_PER_MPS;
        for (var i = 0u; i < 2u; i++) {
            let t = HELIO_WIND_TAU * HELIO_WIND_FLUTTER_HZ * times[i] + phase;
            let rough = length(blows[i]) * mix(HELIO_WIND_FLUTTER_CALM, 1.0, gusts[i]);
            let flutter = (sides[i] * sin(t) + vec3<f32>(0.0, 1.0, 0.0) * (cos(t * 1.37) * 0.35)) * (amplitude * rough);
            if i == 0u { out.now += flutter; } else { out.prev += flutter; }
        }
    }
    // Jitter: three decorrelated phases from the plant's seed, so the axes do not share
    // a phase and collapse the shiver onto a diagonal.
    if response.z > 0.0 {
        let px = helio_wind_hash_unorm(seed) * HELIO_WIND_TAU;
        let py = helio_wind_hash_unorm(seed ^ 0x9e3779b9u) * HELIO_WIND_TAU;
        let pz = helio_wind_hash_unorm(seed ^ 0x85ebca6bu) * HELIO_WIND_TAU;
        let amplitude = response.z * h * length(wind.velocity) * HELIO_WIND_JITTER_METRES_PER_MPS;
        for (var i = 0u; i < 2u; i++) {
            let w = HELIO_WIND_TAU * HELIO_WIND_JITTER_HZ * times[i];
            let jitter = vec3<f32>(sin(w + px), sin(w * 0.83 + py) * 0.5, sin(w * 1.19 + pz)) * amplitude;
            if i == 0u { out.now += jitter; } else { out.prev += jitter; }
        }
    }

    // Arc-length correction. The bands displace horizontally without shortening the
    // stem, so a strongly bent blade would be longer than it is and its tip would climb
    // as it leans; dropping the tip by the arc's sagitta keeps its distance from the root
    // (clamped: a displacement past the stem's length is fully flattened).
    if along > 1e-4 {
        let reach_now = min(length(out.now.xz), along);
        let reach_prev = min(length(out.prev.xz), along);
        out.now.y -= along - sqrt(max(along * along - reach_now * reach_now, 0.0));
        out.prev.y -= along - sqrt(max(along * along - reach_prev * reach_prev, 0.0));
    }
    return out;
}

/// The farthest [`helio_wind_offset_pair`] moves any point of any plant of this `response`
/// from where it stands in still air (metres), in the strongest gust there is: what the
/// bounds of a thing that sways are wider by.
fn helio_wind_farthest(wind: FrameWind, response: vec3<f32>) -> f32 {
    // Air that goes round what it runs into (`WIND_SIDEWAYS`) is faster than the gust itself.
    let fastest = length(wind.velocity) * (1.0 + 1.75 * max(wind.gusts, 0.0));
    let swing = HELIO_WIND_SWING_CALM + HELIO_WIND_SWING_GUST;
    let sway = HELIO_WIND_LEAN_METRES_PER_MPS * length(vec2<f32>(1.0 + swing, HELIO_WIND_SWING_LATERAL * swing));
    return fastest * dot(max(response, vec3<f32>(0.0)), vec3<f32>(
        sway,
        // Sideways, and up by 0.35 of it; the jitter's three axes, the middle one's half.
        HELIO_WIND_FLUTTER_METRES_PER_MPS * 1.06,
        HELIO_WIND_JITTER_METRES_PER_MPS * 1.5));
}

/// A `normal` at a point `along` metres up a stem that grew along `up`, once the wind has
/// moved that point by `offset` (all in one space): turned as the stem there is. A bend that
/// grows with the square of the height leans its stem twice as steeply as its point moved.
/// It is what makes a gust shine as it crosses a meadow: its blades lie over together, and
/// throw the sky and the sun another way.
fn helio_wind_leant(normal: vec3<f32>, up: vec3<f32>, offset: vec3<f32>, along: f32) -> vec3<f32> {
    let across = offset - up * dot(offset, up);
    let stem = normalize(up + across * (2.0 / max(along, 1e-3)));
    let axis = cross(up, stem);
    let turned = cross(axis, normal);
    // `stem` is less than a right angle from `up`, so the divisor is over one.
    return normal + turned + cross(axis, turned) / (1.0 + dot(up, stem));
}
