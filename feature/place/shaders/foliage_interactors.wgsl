// The frame's interactors (`FoliageInteractorRow` rows: feet, wheels, bodies), gathered for
// the foliage draw: SceneDB keeps a row at its entity's index, so the live ones (a radius
// over 0) are scattered through the column. Each is appended to a small table in render
// space (its world position in f32 halves less the frame's origin) if it is near enough to
// the eye to be seen, at most `FOLIAGE_MAX_INTERACTORS`, after the count was cleared this
// frame. And every one of them lays its trail where it went in this frame.

//!use scene_join_common
//!use helio_foliage_press

struct Gather {
    /// The frame's world origin in f32 halves (`hi + lo`), and the source's rows.
    origin_hi: vec4<f32>,
    origin_lo: vec4<f32>,
    rows: u32,
    /// The frame clock, and the frame before's.
    clock: f32,
    before: f32,
    /// How far from the eye (m) trails are laid.
    trails: f32,
    /// The eye in render space, and how far from it (m) something pressed is seen.
    eye: vec4<f32>,
}

/// `FoliageInteractorRow`.
struct Row {
    hi_radius: vec4<f32>,
    lo_strength: vec4<f32>,
    velocity_wake: vec4<f32>,
}

/// `TrailCell` of foliage_pressed.wgsl, as it is written.
struct TrailCell {
    key: atomic<u32>,
    lies: u32,
    at: f32,
}

/// `Interactors` of foliage_pressed.wgsl, as it is written (the origin by the CPU).
struct Interactors {
    count: atomic<u32>,
    trodden: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    origin_cell: vec4<i32>,
    origin_within: vec4<f32>,
    rows: array<Interactor, FOLIAGE_MAX_INTERACTORS>,
    trail: array<TrailCell>,
}

@group(0) @binding(0) var<uniform> gather: Gather;
@group(0) @binding(1) var<storage, read> source: array<Row>;
@group(0) @binding(2) var<storage, read_write> live: Interactors;

/// Foliage in `cell` lies over by `depth` towards `way`, unless it lies deeper already.
fn tread(cell: vec3<i32>, way: vec3<f32>, depth: f32) {
    let key = foliage_trail_key(cell);
    let first = foliage_trail_first(cell);
    var at = first;
    var had = 0u;
    var oldest = 1.0e30;
    for (var i = first; i < first + FOLIAGE_TRAIL_WAYS; i++) {
        let whose = atomicLoad(&live.trail[i].key);
        if whose == key {
            at = i;
            had = key;
            break;
        }
        // An empty place before anybody's.
        let since = select(live.trail[i].at, -1.0e30, whose == 0u);
        if since < oldest {
            oldest = since;
            at = i;
            had = whose;
        }
    }
    if had == key {
        let left = unpack4x8snorm(live.trail[at].lies).w * foliage_trail_left(gather.clock - live.trail[at].at, 1.0);
        if depth < left {
            return;
        }
    } else if !atomicCompareExchangeWeak(&live.trail[at].key, had, key).exchanged {
        // Somebody else took it in this very frame.
        return;
    }
    live.trail[at].lies = pack4x8snorm(vec4<f32>(way, depth));
    live.trail[at].at = gather.clock;
}

/// The trail of what is at `at` now and goes with `velocity`.
fn lay_trail(at: vec3<f32>, radius: f32, strength: f32, velocity: vec3<f32>) {
    let went = velocity * clamp(gather.clock - gather.before, 0.0, 0.25);
    let wide = clamp(radius, FOLIAGE_TRAIL_CELL, 6.0 * FOLIAGE_TRAIL_CELL);
    let along = select(vec3<f32>(0.0), normalize(velocity), dot(velocity, velocity) > 1.0e-6);
    let steps = clamp(u32(ceil(length(went) / wide)), 1u, 16u);
    let reach = i32(ceil(wide / FOLIAGE_TRAIL_CELL));
    for (var s = 0u; s < steps; s++) {
        let on = at - went * (f32(s) / f32(steps));
        let place = on / FOLIAGE_TRAIL_CELL + live.origin_within.xyz;
        let middle = floor(place);
        for (var x = -reach; x <= reach; x++) {
            for (var y = -reach; y <= reach; y++) {
                for (var z = -reach; z <= reach; z++) {
                    let cell = middle + vec3<f32>(vec3<i32>(x, y, z));
                    let across = (cell + 0.5 - place) * FOLIAGE_TRAIL_CELL;
                    let depth = min(strength, 1.0) * foliage_press_weight(wide, length(across));
                    // Beside its path, not behind it: what it went over lies along with it.
                    let way = foliage_press_way(across - along * dot(across, along), wide, velocity);
                    if depth > 0.05 && dot(way, way) > 1.0e-6 {
                        tread(live.origin_cell.xyz + vec3<i32>(cell), normalize(way), depth);
                    }
                }
            }
        }
    }
    atomicStore(&live.trodden, 1u);
}

@compute @workgroup_size(64)
fn cs_gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= gather.rows || id.x >= arrayLength(&source) {
        return;
    }
    let row = source[id.x];
    let radius = row.hi_radius.w;
    let strength = max(row.lo_strength.w, 0.0);
    if !(radius > 0.0) {
        return;
    }
    let at = less_origin(row.hi_radius.xyz, row.lo_strength.xyz, gather.origin_hi, gather.origin_lo.xyz);
    let far = distance(at, gather.eye.xyz) - radius;
    if far <= gather.trails && strength > 0.0 {
        lay_trail(at, radius, strength, row.velocity_wake.xyz);
    }
    // The table is small: those that nobody sees leave it to the others.
    if far > gather.eye.w {
        return;
    }
    let slot = atomicAdd(&live.count, 1u);
    if slot >= FOLIAGE_MAX_INTERACTORS {
        return;
    }
    live.rows[slot] = Interactor(vec4<f32>(at, radius), row.velocity_wake, vec4<f32>(strength, 0.0, 0.0, 0.0));
}
