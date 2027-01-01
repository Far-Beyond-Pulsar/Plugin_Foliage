// Helio foliage common — the records placement, the cull and the draw share, and the
// bands' functions.
//
// Prepended to any shader whose source contains `//!use helio_foliage_common` (see
// helio_core::shader). One copy instead of one per pass: three hand-kept mirrors of a
// 128-byte table drift.
//
// A shader including this declares `foliage_bands: FoliageBands` (a uniform, the
// pass's band table): the bands' functions below read it. It also includes the
// frame's hash (`//!use frame_hash`): a tuft's blades are drawn from it.

/// Mirrors `GpuFoliageType` (Rust, 128 bytes). Every field a scalar — see the struct's
/// doc in `contract/gpu_types.rs` (a `vec3` would shift every field after it).
struct FoliageType {
    density:               f32,
    height_min:            f32,
    height_max:            f32,
    width_min:             f32,
    width_max:             f32,
    slope_min:             f32,
    slope_max:             f32,
    altitude_min:          f32,
    altitude_max:          f32,
    lod0:                  f32,
    lod1:                  f32,
    lod2:                  f32,
    lod3:                  f32,
    wind_trunk:            f32,
    wind_branch:           f32,
    wind_leaf:             f32,
    interaction_stiffness: f32,
    material_id:           u32,
    seed:                  u32,
    kind_and_flags:        u32,
    mesh_or_impostor_id:   u32,
    base_color:            u32,
    roughness_metallic:    u32,
    ground_mask:           u32,
    blades_per_tuft:       u32,
    lean_min:              f32,
    lean_max:              f32,
    curve:                 f32,
    fall_chance:           f32,
    tip_color:             u32,
    patch_scale:           f32,
    patch_strength:        f32,
}

/// Mirrors `GpuFoliageTile` (Rust, 32 bytes).
struct FoliageTile {
    tile_coord_x:  i32,
    tile_coord_z:  i32,
    blade_offset:  u32,
    blade_count:   u32,
    bounds_center: f32,
    bounds_half:   f32,
    state:         u32,
    _pad:          u32,
}

/// Mirrors `GpuTileFrame` (Rust, 64 bytes): where a tile's blades stand.
struct TileFrame {
    origin: vec3<f32>,
    axis_u: vec3<f32>,
    axis_v: vec3<f32>,
    up:     vec3<f32>,
}

/// Mirrors `GpuBladeInstance` (Rust, 16 bytes).
struct BladeInstance {
    packed_pos:         u32,
    packed_height_tuft: u32,
    packed_scale_type:  u32,
    packed_colour_seed: u32,
}

/// Mirrors `GpuFoliageBand` (Rust, 64 bytes).
struct FoliageBand {
    slot_base:      u32,
    slot_count:     u32,
    arena_base:     u32,
    slab:           u32,
    tile_size:      f32,
    tile_span:      u32,
    inner:          f32,
    outer:          f32,
    fade_in:        f32,
    fade_out:       f32,
    share:          f32,
    candidate_grid: u32,
    probe_blocks:   u32,
    lod:            u32,
    grid_density:   f32,
    _pad:           u32,
}

/// Mirrors `GpuFoliageBands` (Rust, 480 bytes).
struct FoliageBands {
    count:         u32,
    keep_distance: f32,
    keep_power:    f32,
    growth_power:  f32,
    growth_max:    f32,
    range:         f32,
    keep_knee:     f32,
    keep_far_power: f32,
    bands:         array<FoliageBand, 7>,
}

// `FoliageKind` and the `FOLIAGE_FLAG_*` bits.
const FOLIAGE_KIND_BLADE: u32 = 0u;
const FOLIAGE_KIND_CARD: u32 = 1u;
const FOLIAGE_KIND_MESH: u32 = 2u;
const FOLIAGE_KIND_BLOCK: u32 = 3u;
const FOLIAGE_TYPE_FLAG_RECEIVES_INTERACTION: u32 = 1024u;
const FOLIAGE_TYPE_FLAG_GROUND_COLOUR: u32 = 2048u;
const FOLIAGE_TYPE_FLAG_PATCH_GROWTH: u32 = 4096u;
/// How much of a tuft's height the ground's richness sets, the rest its own draw.
const FOLIAGE_VIGOUR_HEIGHT: f32 = 0.75;

// `BAND_LOD_*`: how a band's records are stored and drawn.
const FOLIAGE_BAND_LOD_BLADES: u32 = 0u;
const FOLIAGE_BAND_LOD_TUFT_BLADES: u32 = 2u;
const FOLIAGE_BAND_LOD_TUFT: u32 = 3u;

/// A live portal chain as foliage draws it (`GpuChainView`, a row per row of
/// `helio_portal_api::PORTAL_CHAINS`): the camera in the chain's content (frame
/// space) and the eye set whose tiles it draws (`FOLIAGE_NO_EYE_SET`: none).
struct FoliageChainView {
    eye: vec3<f32>,
    eye_set: u32,
}
const FOLIAGE_NO_EYE_SET: u32 = 0xffffffffu;

/// The slots one eye set holds: every band's, laid out from 0. The tile table
/// holds one set per eye foliage keeps resident around (the camera, and the
/// places portals show), one after another.
fn foliage_slots_per_set() -> u32 {
    let count = clamp(foliage_bands.count, 1u, 6u);
    let last = foliage_bands.bands[count - 1u];
    return max(last.slot_base + last.slot_count, 1u);
}

/// The eye set tile-table slot `slot` belongs to.
fn foliage_set_of_slot(slot: u32) -> u32 {
    return slot / foliage_slots_per_set();
}

/// The band tile-table slot `slot` belongs to (in its eye set).
fn foliage_band_of_slot(slot: u32) -> u32 {
    let local = slot % foliage_slots_per_set();
    let count = min(foliage_bands.count, 6u);
    for (var b = 0u; b < count; b++) {
        let band = foliage_bands.bands[b];
        if local < band.slot_base + band.slot_count {
            return b;
        }
    }
    return max(count, 1u) - 1u;
}

/// Share of the tufts drawn at `d` metres (`bands::keep`).
fn foliage_keep(d: f32) -> f32 {
    let b = foliage_bands;
    if d <= b.keep_knee {
        return min(pow(b.keep_distance / max(d, 1.0e-3), b.keep_power), 1.0);
    }
    return min(pow(b.keep_distance / b.keep_knee, b.keep_power), 1.0) * pow(b.keep_knee / d, b.keep_far_power);
}

/// How much a surviving tuft grows at `d` metres (`bands::growth`).
fn foliage_growth(d: f32) -> f32 {
    return clamp(pow(foliage_keep(d), -foliage_bands.growth_power), 1.0, max(foliage_bands.growth_max, 1.0));
}

/// Band `band`'s weight at `d` metres: 1 inside it, fading across its boundaries
/// (`bands::band_weight`).
fn foliage_band_weight(band: FoliageBand, d: f32) -> f32 {
    var w = 1.0;
    if band.inner > 0.0 {
        w = smoothstep(band.inner - band.fade_in, band.inner, d);
    }
    return w * (1.0 - smoothstep(band.outer - band.fade_out, band.outer, d));
}

/// The scale a tuft of `rank` draws at in `band` at `d` metres (0: not drawn): the band's
/// weight, the tuft shrinking out as the kept share falls to its rank, and its growth
/// (`bands::tuft_scale`).
fn foliage_tuft_scale(band: FoliageBand, d: f32, rank: f32) -> f32 {
    let w = foliage_band_weight(band, d);
    if w <= 0.0 {
        return 0.0;
    }
    let rel = foliage_keep(d) / max(band.share, 1.0e-6);
    let fade = clamp((rel - rank) / max(0.2 * rel, 1.0e-3), 0.0, 1.0);
    return w * fade * foliage_growth(d);
}

/// Metres from a tuft's middle to its outermost blades' roots.
const FOLIAGE_TUFT_BASE: f32 = 0.03;

/// The farthest any point of a tuft of `ty` stands from the tuft's root in still air, metres
/// (what `tuft_blade` and `blade_spine` of the G-buffer shader make at most, grown by the
/// bands, or a blocky blade's cubes, which step out as far and end half a cube past it).
fn foliage_tuft_farthest(ty: FoliageType) -> f32 {
    let scale = max(foliage_bands.growth_max, 1.0);
    let height = 1.25 * max(ty.height_max, 0.0);
    let curve = 1.4 * max(ty.curve, 0.0);
    let lean = 1.25 * max(ty.lean_max, ty.lean_min);
    let stands = length(vec2<f32>(1.0, lean + curve));
    // A blade that lies over: shorter, and leaning much farther.
    let lies = 0.6 * length(vec2<f32>(1.0, 2.5 * max(lean, 1.0) + curve));
    let blade = height * select(stands, max(stands, lies), ty.fall_chance > 0.0);
    // The far tuft as one shape is as wide as all of its blades.
    let blades = f32(clamp(ty.blades_per_tuft >> 16u, 1u, 15u));
    let spread = (FOLIAGE_TUFT_BASE + 0.25 * height * max(ty.lean_max, ty.lean_min)) * sqrt(blades);
    return scale * (max(blade + FOLIAGE_TUFT_BASE, spread) + 2.0 * max(ty.width_min, ty.width_max));
}

/// A type's range end (`lod3`): a fifth of it fading out.
fn foliage_type_reach(ty: FoliageType, d: f32) -> f32 {
    let end = select(1.0e30, ty.lod3, ty.lod3 > 0.0);
    return 1.0 - smoothstep(0.8 * end, end, d);
}

/// The record's tile-local `(u, v)` (unorm16 each).
fn foliage_blade_uv(blade: BladeInstance) -> vec2<f32> {
    return vec2<f32>(f32(blade.packed_pos & 0xffffu), f32(blade.packed_pos >> 16u)) * (1.0 / 65535.0);
}

/// A height offset as the record's f16 bits, to the nearest (ties to even), as
/// `packing::f32_to_f16_bits`. `pack2x16float` may cut the last bits off instead, and does on
/// DirectX 12: a blade 4 m from its tile's middle then stood up to 4 mm off the ground, not 2.
fn foliage_height_bits(height: f32) -> u32 {
    let bits = pack2x16float(vec2<f32>(height, 0.0)) & 0xffffu;
    // The half-float the driver gave and the next one further from zero.
    let under = abs(height) - abs(unpack2x16float(bits).x);
    let over = abs(unpack2x16float(bits + 1u).x) - abs(height);
    let next = under > over || (under == over && (bits & 1u) == 1u);
    return select(bits, bits + 1u, next);
}

/// Its height offset from the tile's `bounds_center` (f16).
fn foliage_blade_height(blade: BladeInstance) -> f32 {
    return unpack2x16float(blade.packed_height_tuft & 0xffffu).x;
}

/// The blade's index in its tuft, the tuft's blade count and its rank.
fn foliage_blade_index(blade: BladeInstance) -> u32 {
    return (blade.packed_height_tuft >> 16u) & 15u;
}

fn foliage_tuft_blades(blade: BladeInstance) -> u32 {
    return max((blade.packed_height_tuft >> 20u) & 15u, 1u);
}

fn foliage_tuft_rank(blade: BladeInstance) -> f32 {
    return f32(blade.packed_height_tuft >> 24u) * (1.0 / 255.0);
}

/// The ground colour under the tuft (linear, RGB565), `w` 0 where the ground gave none.
fn foliage_ground_colour(blade: BladeInstance) -> vec4<f32> {
    let c = blade.packed_colour_seed & 0xffffu;
    if c == 0u {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(f32(c & 31u) / 31.0, f32((c >> 5u) & 63u) / 63.0, f32(c >> 11u) / 31.0, 1.0);
}

/// The tuft's world root: its tile's frame at the record's `(u, v)` and height.
fn foliage_blade_root(tile: FoliageTile, frame: TileFrame, blade: BladeInstance) -> vec3<f32> {
    let uv = foliage_blade_uv(blade);
    return frame.origin + frame.axis_u * uv.x + frame.axis_v * uv.y
        + frame.up * (tile.bounds_center + foliage_blade_height(blade));
}

// ── A tuft's blades (`crate::blade`): shared by placement and the draw ──────────

const FOLIAGE_TAU: f32 = 6.283185307179586;
/// Cubes a blocky blade rises by at most (`FOLIAGE_STACK_CUBES`), and steps sideways by
/// at most (L0's strip; `blade::FOLIAGE_STACK_STEPS`).
const FOLIAGE_STACK_CUBES: u32 = 24u;
const FOLIAGE_STACK_STEPS: u32 = 4u;

/// One blade of a tuft, from its tuft's seed, its index `j` of `n` and its type: how far
/// out it stands (0 the centre blade, 1 the rim), its direction (radians, and as one of
/// the grid's eight compass steps for blocky blades), its lean (run over rise), its curve
/// (extra lean at the tip), whether it lies over, its height and width (metres, before
/// the tuft's scale) and a tint.
struct Blade {
    rim: f32,
    angle: f32,
    compass: u32,
    lean: f32,
    curve: f32,
    fallen: bool,
    height: f32,
    width: f32,
    tint: vec2<f32>,
    seed: u32,
}

fn tuft_blade(ty: FoliageType, record: BladeInstance, j: u32, n: u32) -> Blade {
    let seed = record.packed_colour_seed >> 16u;
    let h = frame_hash(seed * 0x9e3779b1u + j * 0x85ebca6bu + 0x27d4eb2fu);
    let h2 = frame_hash(h ^ 0x165667b1u);
    let turn = f32((record.packed_scale_type >> 8u) & 0xffu) / 256.0;
    var b: Blade;
    // The first blade is the tuft's centre; the others spread over the rim.
    b.rim = select(0.35 + 0.65 * frame_unit(h), 0.0, j == 0u);
    b.angle = FOLIAGE_TAU * (turn + (f32(j) + 0.35 * frame_unit(h2)) / f32(max(n, 1u)));
    // Eight compass steps, the blades taking every third so up to eight point apart.
    b.compass = (u32(turn * 8.0) + j * 3u) % 8u;
    b.fallen = frame_unit(frame_hash(h ^ 0x9e3779b9u)) < ty.fall_chance && j != 0u;
    b.lean = mix(ty.lean_min, ty.lean_max, b.rim) * (0.75 + 0.5 * frame_unit(h2 >> 3u));
    b.curve = ty.curve * (0.6 + 0.8 * frame_unit(h >> 5u));
    let tuft_height = mix(ty.height_min, ty.height_max, f32(record.packed_scale_type & 0xffu) / 255.0);
    b.height = tuft_height * (1.0 - 0.35 * b.rim) * (0.75 + 0.5 * frame_unit(h >> 11u));
    if b.fallen {
        b.lean = max(b.lean, 1.0) * 2.5;
        b.height = b.height * 0.6;
    }
    b.width = mix(ty.width_min, ty.width_max, frame_unit(h2 >> 7u));
    b.tint = vec2<f32>(frame_unit(h2 >> 13u), frame_unit(h >> 17u));
    b.seed = frame_hash(h2) & 0xffffu;
    return b;
}

/// How many cubes a blocky blade rises and steps sideways (`v`, `h`), for cubes of edge
/// `cube`: its height in cubes, and its lean (and curve) over that rise, at most `steps`.
fn block_steps(b: Blade, cube: f32, scale: f32, steps: u32) -> vec2<u32> {
    let rise = min(u32(round(b.height * scale / cube)), FOLIAGE_STACK_CUBES);
    if rise == 0u {
        return vec2<u32>(0u);
    }
    let side = min(u32(round(f32(rise) * max(b.lean + b.curve, 0.0))), steps);
    return vec2<u32>(rise, side);
}
