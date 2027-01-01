// What the stored foliage cull lists (`helio_foliage_api::StoredVisible`,
// `StoredCounters`, `StoredTypeGpu`) and the atlas key of each type
// (`StoredTypeAtlas`), for the cull that writes them and the drawers that read
// them. The reader binds `types: array<StoredType>` and `type_handles: array<vec2<u32>>`.

// `helio_foliage_api::StoredTypeGpu` (24 bytes): one type of plant.
struct StoredType {
    radius: f32,
    height: f32,
    // Where its plants stop being drawn (`helio_foliage_api::pack_draw_ends`): the first at the low half's
    // metres, all by the high half's; 0: at no distance.
    draw_ends: u32,
    // `helio_mesh_api::INSTANCE_FLAG_*` bits every row drawn for a plant of the type carries.
    flags: u32,
    // How much its plants lean in the wind, times the setting (1: as authored).
    sway: f32,
    // `STORED_TYPE_*` bits.
    options: u32,
}

// `helio_foliage_api::STORED_TYPE_NO_SHADOW`.
const STORED_TYPE_NO_SHADOW: u32 = 1u;

// A pass's wind clock (`stored_lean`'s `clock`) for a plant of the type: its strength scaled by the volume's.
fn stored_type_clock(clock: vec4<f32>, info: StoredType) -> vec4<f32> {
    return vec4<f32>(clock.xy, clock.z * info.sway, clock.w);
}

// `helio_foliage_api::StoredVisible` (16 bytes): a plant that survived the cull.
struct StoredVisible {
    // The plant's first slot in the instances pool.
    instance: u32,
    // Its cell's index in the cells pool.
    cell: u32,
    // The layer: the component's row.
    layer: u32,
    // `kind | class << 16`.
    kind_class: u32,
}

// `helio_foliage_api::StoredTypeAtlas` (16 bytes): the key of the impostor
// atlas a type's mesh was baked to, low word first (`impostor_ready`'s key);
// all zero: the type has none yet.
struct StoredTypeAtlas {
    key: vec4<u32>,
}

// `helio_foliage_api::CLASS_NEAR` and `CLASS_FAR`.
const CLASS_NEAR: u32 = 1u;
const CLASS_FAR: u32 = 2u;
// A bit of `kind_class` above the class bits and below the depth bin: a plant listed near only because its
// type has no resident atlas yet (the cull's stand-in fill). Its near drawer gives it what room the plants
// that are near by size leave.
const STORED_STAND_IN_FILL: u32 = 0x40000u;

// `kind_class`'s depth bin and size octave (`helio_foliage_api::DEPTH_BIN_SHIFT`,
// `SIZE_SHIFT`, `DEPTH_BINS`, `DEPTH_BIN_FIRST_METRES`, `DEPTH_BIN_LOG2`, `depth_bin_of_distance`,
// `size_octave`).
const STORED_DEPTH_BIN_SHIFT: u32 = 20u;
const STORED_SIZE_SHIFT: u32 = 26u;
const STORED_DEPTH_BINS: u32 = 64u;
const STORED_DEPTH_BIN_FIRST_METRES: f32 = 8.0;
const STORED_DEPTH_BIN_LOG2: f32 = 0.2;

fn stored_depth_bin_of(away: f32) -> u32 {
    return u32(clamp(floor(log2(max(away, 1e-3) / STORED_DEPTH_BIN_FIRST_METRES) / STORED_DEPTH_BIN_LOG2 + 1.0), 0.0, f32(STORED_DEPTH_BINS - 1u)));
}

fn stored_size_octave(pixels: f32) -> u32 {
    return u32(clamp(floor(log2(max(pixels, 1.0))), 0.0, 15.0));
}

// Thinning by size (the size schedule of the far field's own references: a plant narrower than `thin_pixels`
// is kept in proportion to its area, the kept ones drawn that much wider). The cull decides it, so a thinned
// plant is never listed; the expansion reads the same share to widen the survivors. Never fewer than a
// four-thousandth are kept (only a guard against a zero share: the reference has no cap).
const STORED_SIZE_SHARE_MIN: f32 = 0.0002441;

// The share of a size octave kept: its middle width over `thin_pixels`, squared. 1: every plant (also off, 0).
fn stored_size_share(octave: u32, thin_pixels: f32) -> f32 {
    if thin_pixels <= 0.0 {
        return 1.0;
    }
    let ratio = exp2(f32(octave) + 0.5) / thin_pixels;
    return clamp(ratio * ratio, STORED_SIZE_SHARE_MIN, 1.0);
}

// A plant's rank in 0..65535: a hash of its index, so the same plants are thinned every frame and a plant
// kept at some share is kept at every larger one.
fn stored_rank(instance: u32) -> u32 {
    var h = instance * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return ((h >> 22u) ^ h) & 0xffffu;
}

// No draw distance.
const STORED_NO_END: f32 = 1e30;

// The distance plant `instance` of a type is drawn to: its own place in the type's fade, by a rank that has
// nothing to do with the one it is thinned by, so a kind thins out plant by plant and every reader leaves
// out the same ones (`helio_foliage_api::plant_draw_end`).
fn stored_draw_end(info: StoredType, instance: u32) -> f32 {
    if info.draw_ends == 0u {
        return STORED_NO_END;
    }
    let share = (f32(stored_rank(instance * 31337u + 5u)) + 0.5) / 65536.0;
    return mix(f32(info.draw_ends & 0xffffu), f32(info.draw_ends >> 16u), share);
}

fn stored_depth_bin(v: StoredVisible) -> u32 {
    return (v.kind_class >> STORED_DEPTH_BIN_SHIFT) & (STORED_DEPTH_BINS - 1u);
}

fn stored_octave(v: StoredVisible) -> u32 {
    return (v.kind_class >> STORED_SIZE_SHIFT) & 0xfu;
}

// How far a plant of the type can reach from its base, as a share of its height (`stored_sphere`'s reach is
// `max(radius, height / 2) * scale`, and a cell's `top_y - min_y` is at least every plant's `height * scale`).
// So the widest of a layer's types times a cell's rise bounds how far the cell's plants reach past their bases.
// A type with no height is unbounded (never culled by a box).
fn stored_type_spread(info: StoredType) -> f32 {
    if info.height <= 0.0 {
        return 1e30;
    }
    return max(info.radius / info.height, 0.5);
}

// A layer with more types than this is not bounded by a box (its cells are culled by their sphere alone,
// and never by depth): the spread of its widest type is not searched for.
const STORED_SPREAD_TYPES: u32 = 256u;

// The widest spread of a layer's types.
fn stored_layer_spread(layer: u32) -> f32 {
    let handle = type_handles[layer];
    if handle.y > STORED_SPREAD_TYPES {
        // Too many types to search: unbounded, as a type with no height is.
        return 1e30;
    }
    var spread = 0.5;
    for (var t = 0u; t < handle.y; t++) {
        spread = max(spread, stored_type_spread(types[handle.x + t]));
    }
    return spread;
}

// The distance past which no plant of a layer is drawn: its types' farthest end, `STORED_NO_END` as soon as
// one has none (so a layer without draw distances reads one type).
fn stored_layer_end(layer: u32) -> f32 {
    let handle = type_handles[layer];
    if handle.y > STORED_SPREAD_TYPES {
        return STORED_NO_END;
    }
    var end = 0u;
    for (var t = 0u; t < handle.y; t++) {
        let ends = types[handle.x + t].draw_ends;
        if ends == 0u {
            return STORED_NO_END;
        }
        end = max(end, ends >> 16u);
    }
    return f32(end);
}

// How far a cell's plants can reach past the box of their bases, for the widest type spread `spread`: the rise
// with a little for the records' quantised scale and position.
fn stored_cell_margin(spread: f32, rise: f32) -> f32 {
    return spread * max(rise * 1.001 + 0.05, 0.0);
}

// How much farther than `stored_cell_margin` the plants of a cell of `form` (`stored_form`) reach, for
// not standing upright: a sphere's centre is half the plant's height from its base, along an axis that
// leans by at most 42 degrees (both tilts at `STORED_MAX_TILT`) or points anywhere.
fn stored_cell_lean(form: u32, rise: f32) -> f32 {
    return select(select(0.0, 0.35, form == 1u), 0.5, form == 2u) * max(rise * 1.001 + 0.05, 0.0);
}

// Whether a box (centre and half size) is wholly outside a plane whose normal points into the frustum
// (not necessarily unit): even its corner nearest the inside is behind it.
fn stored_box_outside(plane: vec4<f32>, center: vec3<f32>, half_size: vec3<f32>) -> bool {
    return dot(plane.xyz, center) + plane.w + dot(abs(plane.xyz), half_size) < 0.0;
}

// The counters' words (`helio_foliage_api::StoredCounters`).
const C_VISIBLE: u32 = 0u;
const C_OVERFLOW: u32 = 1u;
const C_CELLS: u32 = 2u;
const C_CELLS_TESTED: u32 = 3u;
const C_TESTED: u32 = 4u;
const C_NEAR: u32 = 5u;
const C_FAR: u32 = 6u;
const C_POINTS: u32 = 7u;

// The near list (`helio_foliage_api::STORED_NEAR_LIST`): `u32` words, a header of
// `STORED_NEAR_LIST_HEADER_WORDS`, then entries, each the index in the visible list of a plant
// listed with `CLASS_NEAR`. The cull binds it `array<atomic<u32>>` (it counts into the header),
// a reader `array<u32>`; entry `i` is word `stored_near_list_word(i)`, for `i` under the count
// word, which a reader clamps to `STORED_NEAR_LIST_CAPACITY` and to the buffer's length.
const STORED_NEAR_LIST_HEADER_WORDS: u32 = 4u;
// The header word holding the entries written.
const STORED_NEAR_LIST_COUNT_WORD: u32 = 0u;
// The header word counting near plants that found no room.
const STORED_NEAR_LIST_OVERFLOW_WORD: u32 = 1u;
const STORED_NEAR_LIST_CAPACITY: u32 = 1048576u;

// The word of the near list holding entry `entry`.
fn stored_near_list_word(entry: u32) -> u32 {
    return STORED_NEAR_LIST_HEADER_WORDS + entry;
}

// `helio_foliage_api::StoredTypeGeometry` (16 bytes): the key of a type's
// geometry in the meshes' `owned_geometry` rows, low word first; zero: none.
struct StoredTypeGeometry {
    key: vec4<u32>,
}

// `helio_foliage_api::LAYER_VIRTUAL_GEOMETRY`: a bit of a layer's flags.
const LAYER_VIRTUAL_GEOMETRY: u32 = 1u;
// `helio_foliage_api::LAYER_KEEP_CLASSIC`: a bit of a layer's flags.
const LAYER_KEEP_CLASSIC: u32 = 2u;
