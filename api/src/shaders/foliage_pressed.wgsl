// How foliage lies over under who presses it now and where somebody trod. The including
// shader declares `interactors: Interactors` (storage, read) and includes
// foliage_press.wgsl.

/// A place somebody trod: whose entry it is, the way foliage lies there and how much
/// (`pack4x8snorm`), and when that was (the frame clock).
struct TrailCell {
    key: u32,
    lies: u32,
    at: f32,
}

/// `Interactors` of foliage_interactors.wgsl.
struct Interactors {
    count: u32,
    /// Whether anybody ever trod.
    trodden: u32,
    _pad0: u32,
    _pad1: u32,
    /// The cell the frame's origin is in, and where in it (cells).
    origin_cell: vec4<i32>,
    origin_within: vec4<f32>,
    rows: array<Interactor, FOLIAGE_MAX_INTERACTORS>,
    trail: array<TrailCell>,
}

/// How foliage rooted at `root` (render space, `up` its ground's up) lies over under the
/// interactors `back` seconds ago: xyz the unit direction across the ground it leans to, w
/// the angle (radians). Each interactor presses a capsule: from where it is back along its
/// wake (`velocity × wake`), fully at its centre and less along the wake, so grass springs
/// back behind it to what the trail keeps. Plain arithmetic in render space about the
/// ground's own up: any ground, any planet.
fn foliage_press_now(root: vec3<f32>, up: vec3<f32>, back: f32, response: f32) -> vec4<f32> {
    var push = vec3<f32>(0.0);
    let count = min(interactors.count, FOLIAGE_MAX_INTERACTORS);
    for (var i = 0u; i < count; i++) {
        let it = interactors.rows[i];
        let radius = it.at_radius.w;
        if radius <= 0.0 {
            continue;
        }
        let velocity = it.velocity_wake.xyz;
        let at = it.at_radius.xyz - velocity * back;
        let track = -velocity * clamp(it.velocity_wake.w, 0.0, 10.0);
        let length2 = dot(track, track);
        let t = select(0.0, clamp(dot(root - at, track) / max(length2, 1.0e-8), 0.0, 1.0), length2 > 1.0e-6);
        let d = root - (at + track * t);
        let rise = dot(d, up);
        let across = d - up * rise;
        let weight = foliage_press_weight(radius, length(across))
            * (1.0 - smoothstep(0.5 * radius, 1.5 * radius, abs(rise)))
            * (1.0 - smoothstep(0.0, 1.0, t));
        if weight <= 0.0 {
            continue;
        }
        var direction = foliage_press_way(across, radius, velocity - up * dot(velocity, up));
        if dot(direction, direction) < 1.0e-6 {
            direction = cross(up, vec3<f32>(0.37, 0.0, 0.93));
        }
        push += normalize(direction) * weight * it.strength.x;
    }
    let amount = length(push);
    if amount <= 0.0 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(push / amount, FOLIAGE_PRESS_ANGLE * min(amount * response, 1.0));
}

/// The same where somebody trod, at `clock`.
fn foliage_trail(root: vec3<f32>, up: vec3<f32>, clock: f32, response: f32, stiffness: f32) -> vec4<f32> {
    if interactors.trodden == 0u {
        return vec4<f32>(0.0);
    }
    let cell = interactors.origin_cell.xyz + vec3<i32>(floor(root / FOLIAGE_TRAIL_CELL + interactors.origin_within.xyz));
    let key = foliage_trail_key(cell);
    let first = foliage_trail_first(cell);
    for (var i = first; i < first + FOLIAGE_TRAIL_WAYS; i++) {
        let trod = interactors.trail[i];
        if trod.key != key {
            continue;
        }
        let age = clock - trod.at;
        let lies = unpack4x8snorm(trod.lies);
        let way = lies.xyz - up * dot(lies.xyz, up);
        // What is pressed in this frame did not lie there in the last one.
        if age < 0.0 || dot(way, way) < 1.0e-4 {
            break;
        }
        return vec4<f32>(normalize(way), FOLIAGE_PRESS_ANGLE * FOLIAGE_TRAIL_STAYS
            * min(lies.w * response, 1.0) * foliage_trail_left(age, stiffness));
    }
    return vec4<f32>(0.0);
}

/// Both, `back` seconds before `clock`, for foliage of `stiffness` that is pressed over
/// `strength` times as far.
fn foliage_press(root: vec3<f32>, up: vec3<f32>, clock: f32, back: f32, strength: f32, stiffness: f32) -> vec4<f32> {
    let response = strength / stiffness;
    let now = foliage_press_now(root, up, back, response);
    let trod = foliage_trail(root, up, clock - back, response, stiffness);
    let way = now.xyz * now.w * now.w + trod.xyz * trod.w * trod.w;
    if dot(way, way) < 1.0e-12 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(normalize(way), max(now.w, trod.w));
}
