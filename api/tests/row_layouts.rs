//! The foliage rows have the layout their WGSL twins declare.
//!
//! naga lays out each struct as the shader declares it, and every member and
//! the size are compared with the Rust row's.

use std::mem::{offset_of, size_of};

use helio_foliage_api::*;

/// Check struct `name` of `source` against a Rust row: its members in order with
/// their offsets, and its size. Only the structs named in `with` and `name` are
/// parsed, so a shader's bindings and functions are not needed.
fn check(source: &str, with: &[&str], name: &str, size: usize, rust: &[(&str, usize)]) {
    let code: String = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    let declaration = |name: &str| {
        let start = code
            .match_indices(&format!("struct {name}"))
            .find(|(at, found)| {
                let next = code[at + found.len()..].chars().next();
                next.is_some_and(|c| c == '{' || c.is_whitespace())
            })
            .unwrap_or_else(|| panic!("no struct {name}"))
            .0;
        let end = start + code[start..].find('}').expect("the struct closes");
        format!("{}}}\n", &code[start..end])
    };
    let structs: String = with.iter().chain([&name]).map(|n| declaration(n)).collect();
    let module = naga::front::wgsl::parse_str(&structs)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&structs)));
    let (members, span) = module
        .types
        .iter()
        .find_map(|(_, ty)| match &ty.inner {
            naga::TypeInner::Struct { members, span } if ty.name.as_deref() == Some(name) => {
                Some((members, *span))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("no struct {name}"));
    let wgsl: Vec<(&str, usize)> = members
        .iter()
        .map(|m| (m.name.as_deref().unwrap_or_default(), m.offset as usize))
        .collect();
    assert_eq!(wgsl, rust, "{name}: member offsets");
    assert_eq!(span as usize, size, "{name}: size");
}

const COMMON_WGSL: &str = include_str!("../src/shaders/foliage_common.wgsl");
const GROUND_WGSL: &str = include_str!("../src/shaders/foliage_ground.wgsl");
const INSTANCE_WGSL: &str = include_str!("../src/shaders/stored_instance.wgsl");
const VISIBLE_WGSL: &str = include_str!("../src/shaders/stored_visible.wgsl");
const PLACE_WGSL: &str = include_str!("../../feature/place/shaders/foliage_place.wgsl");

#[test]
fn the_type_row() {
    check(
        COMMON_WGSL,
        &[],
        "FoliageType",
        size_of::<GpuFoliageType>(),
        &[
            ("density", offset_of!(GpuFoliageType, density)),
            ("height_min", offset_of!(GpuFoliageType, height_range)),
            ("height_max", offset_of!(GpuFoliageType, height_range) + 4),
            ("width_min", offset_of!(GpuFoliageType, width_range)),
            ("width_max", offset_of!(GpuFoliageType, width_range) + 4),
            ("slope_min", offset_of!(GpuFoliageType, slope_range)),
            ("slope_max", offset_of!(GpuFoliageType, slope_range) + 4),
            ("altitude_min", offset_of!(GpuFoliageType, altitude_range)),
            (
                "altitude_max",
                offset_of!(GpuFoliageType, altitude_range) + 4,
            ),
            ("lod0", offset_of!(GpuFoliageType, lod_distances)),
            ("lod1", offset_of!(GpuFoliageType, lod_distances) + 4),
            ("lod2", offset_of!(GpuFoliageType, lod_distances) + 8),
            ("lod3", offset_of!(GpuFoliageType, lod_distances) + 12),
            ("wind_trunk", offset_of!(GpuFoliageType, wind_response)),
            ("wind_branch", offset_of!(GpuFoliageType, wind_response) + 4),
            ("wind_leaf", offset_of!(GpuFoliageType, wind_response) + 8),
            (
                "interaction_stiffness",
                offset_of!(GpuFoliageType, interaction_stiffness),
            ),
            ("material_id", offset_of!(GpuFoliageType, material_id)),
            ("seed", offset_of!(GpuFoliageType, seed)),
            ("kind_and_flags", offset_of!(GpuFoliageType, kind_and_flags)),
            (
                "mesh_or_impostor_id",
                offset_of!(GpuFoliageType, mesh_or_impostor_id),
            ),
            ("base_color", offset_of!(GpuFoliageType, base_color)),
            (
                "roughness_metallic",
                offset_of!(GpuFoliageType, roughness_metallic),
            ),
            ("ground_mask", offset_of!(GpuFoliageType, ground_mask)),
            (
                "blades_per_tuft",
                offset_of!(GpuFoliageType, blades_per_tuft),
            ),
            ("lean_min", offset_of!(GpuFoliageType, lean_range)),
            ("lean_max", offset_of!(GpuFoliageType, lean_range) + 4),
            ("curve", offset_of!(GpuFoliageType, curve)),
            ("fall_chance", offset_of!(GpuFoliageType, fall_chance)),
            ("tip_color", offset_of!(GpuFoliageType, tip_color)),
            ("patch_scale", offset_of!(GpuFoliageType, patch_scale)),
            ("patch_strength", offset_of!(GpuFoliageType, patch_strength)),
        ],
    );
}

#[test]
fn the_layer_row() {
    check(
        PLACE_WGSL,
        &[],
        "FoliageLayer",
        size_of::<GpuFoliageLayer>(),
        &[
            ("bounds_min", offset_of!(GpuFoliageLayer, bounds_min)),
            ("bounds_max", offset_of!(GpuFoliageLayer, bounds_max)),
        ],
    );
}

#[test]
fn the_tile_row() {
    check(
        COMMON_WGSL,
        &[],
        "FoliageTile",
        size_of::<GpuFoliageTile>(),
        &[
            ("tile_coord_x", offset_of!(GpuFoliageTile, tile_coord)),
            ("tile_coord_z", offset_of!(GpuFoliageTile, tile_coord) + 4),
            ("blade_offset", offset_of!(GpuFoliageTile, blade_offset)),
            ("blade_count", offset_of!(GpuFoliageTile, blade_count)),
            ("bounds_center", offset_of!(GpuFoliageTile, bounds_center)),
            ("bounds_half", offset_of!(GpuFoliageTile, bounds_half)),
            ("state", offset_of!(GpuFoliageTile, state)),
            ("_pad", offset_of!(GpuFoliageTile, _pad)),
        ],
    );
}

#[test]
fn the_tile_frame_row() {
    check(
        COMMON_WGSL,
        &[],
        "TileFrame",
        size_of::<GpuTileFrame>(),
        &[
            ("origin", offset_of!(GpuTileFrame, origin)),
            ("axis_u", offset_of!(GpuTileFrame, axis_u)),
            ("axis_v", offset_of!(GpuTileFrame, axis_v)),
            ("up", offset_of!(GpuTileFrame, up)),
        ],
    );
}

#[test]
fn the_blade_row() {
    check(
        COMMON_WGSL,
        &[],
        "BladeInstance",
        size_of::<GpuBladeInstance>(),
        &[
            ("packed_pos", offset_of!(GpuBladeInstance, packed_pos)),
            (
                "packed_height_tuft",
                offset_of!(GpuBladeInstance, packed_height_tuft),
            ),
            (
                "packed_scale_type",
                offset_of!(GpuBladeInstance, packed_scale_type),
            ),
            (
                "packed_colour_seed",
                offset_of!(GpuBladeInstance, packed_colour_seed),
            ),
        ],
    );
}

#[test]
fn the_band_row() {
    check(
        COMMON_WGSL,
        &[],
        "FoliageBand",
        size_of::<GpuFoliageBand>(),
        &[
            ("slot_base", offset_of!(GpuFoliageBand, slot_base)),
            ("slot_count", offset_of!(GpuFoliageBand, slot_count)),
            ("arena_base", offset_of!(GpuFoliageBand, arena_base)),
            ("slab", offset_of!(GpuFoliageBand, slab)),
            ("tile_size", offset_of!(GpuFoliageBand, tile_size)),
            ("tile_span", offset_of!(GpuFoliageBand, tile_span)),
            ("inner", offset_of!(GpuFoliageBand, inner)),
            ("outer", offset_of!(GpuFoliageBand, outer)),
            ("fade_in", offset_of!(GpuFoliageBand, fade_in)),
            ("fade_out", offset_of!(GpuFoliageBand, fade_out)),
            ("share", offset_of!(GpuFoliageBand, share)),
            ("candidate_grid", offset_of!(GpuFoliageBand, candidate_grid)),
            ("probe_blocks", offset_of!(GpuFoliageBand, probe_blocks)),
            ("lod", offset_of!(GpuFoliageBand, lod)),
            ("grid_density", offset_of!(GpuFoliageBand, grid_density)),
            ("_pad", offset_of!(GpuFoliageBand, _pad)),
        ],
    );
}

#[test]
fn the_bands_row() {
    check(
        COMMON_WGSL,
        &["FoliageBand"],
        "FoliageBands",
        size_of::<GpuFoliageBands>(),
        &[
            ("count", offset_of!(GpuFoliageBands, count)),
            ("keep_distance", offset_of!(GpuFoliageBands, keep_distance)),
            ("keep_power", offset_of!(GpuFoliageBands, keep_power)),
            ("growth_power", offset_of!(GpuFoliageBands, growth_power)),
            ("growth_max", offset_of!(GpuFoliageBands, growth_max)),
            ("range", offset_of!(GpuFoliageBands, range)),
            ("keep_knee", offset_of!(GpuFoliageBands, keep_knee)),
            (
                "keep_far_power",
                offset_of!(GpuFoliageBands, keep_far_power),
            ),
            ("bands", offset_of!(GpuFoliageBands, bands)),
        ],
    );
}

#[test]
fn the_ground_query_row() {
    check(
        GROUND_WGSL,
        &[],
        "GroundQuery",
        size_of::<GpuGroundQuery>(),
        &[
            ("start", offset_of!(GpuGroundQuery, start)),
            ("length", offset_of!(GpuGroundQuery, length)),
            ("up", offset_of!(GpuGroundQuery, up)),
            ("pad", offset_of!(GpuGroundQuery, _pad)),
        ],
    );
}

#[test]
fn the_ground_hit_row() {
    check(
        GROUND_WGSL,
        &[],
        "GroundHit",
        size_of::<GpuGroundHit>(),
        &[
            ("distance", offset_of!(GpuGroundHit, distance)),
            ("normal", offset_of!(GpuGroundHit, normal)),
            ("ground", offset_of!(GpuGroundHit, ground)),
            ("colour", offset_of!(GpuGroundHit, colour)),
        ],
    );
}

#[test]
fn the_ground_args_row() {
    check(
        GROUND_WGSL,
        &[],
        "GroundArgs",
        size_of::<GpuGroundArgs>(),
        &[
            ("groups", offset_of!(GpuGroundArgs, groups)),
            ("count", offset_of!(GpuGroundArgs, count)),
        ],
    );
}

#[test]
fn the_stored_instance_row() {
    check(
        INSTANCE_WGSL,
        &[],
        "StoredInstance",
        size_of::<StoredInstance>(),
        &[
            ("xz", offset_of!(StoredInstance, x)),
            ("y_yaw", offset_of!(StoredInstance, y)),
            ("tilt_scale", offset_of!(StoredInstance, tilt)),
            ("kind_variant", offset_of!(StoredInstance, kind)),
        ],
    );
}

#[test]
fn the_stored_cell_row() {
    check(
        INSTANCE_WGSL,
        &[],
        "StoredCell",
        size_of::<StoredCell>(),
        &[
            ("coord", offset_of!(StoredCell, coord)),
            ("first", offset_of!(StoredCell, first)),
            ("count", offset_of!(StoredCell, count)),
            ("min_y", offset_of!(StoredCell, min_y)),
            ("max_y", offset_of!(StoredCell, max_y)),
            ("top_y", offset_of!(StoredCell, top_y)),
            ("edge", offset_of!(StoredCell, edge)),
        ],
    );
}

#[test]
fn the_stored_type_row() {
    check(
        VISIBLE_WGSL,
        &[],
        "StoredType",
        size_of::<StoredTypeGpu>(),
        &[
            ("radius", offset_of!(StoredTypeGpu, radius)),
            ("height", offset_of!(StoredTypeGpu, height)),
            ("draw_ends", offset_of!(StoredTypeGpu, draw_ends)),
            ("flags", offset_of!(StoredTypeGpu, flags)),
            ("sway", offset_of!(StoredTypeGpu, sway)),
            ("options", offset_of!(StoredTypeGpu, options)),
        ],
    );
}

#[test]
fn the_stored_visible_row() {
    check(
        VISIBLE_WGSL,
        &[],
        "StoredVisible",
        size_of::<StoredVisible>(),
        &[
            ("instance", offset_of!(StoredVisible, instance)),
            ("cell", offset_of!(StoredVisible, cell)),
            ("layer", offset_of!(StoredVisible, layer)),
            ("kind_class", offset_of!(StoredVisible, kind_class)),
        ],
    );
}

#[test]
fn the_stored_atlas_row() {
    check(
        VISIBLE_WGSL,
        &[],
        "StoredTypeAtlas",
        size_of::<StoredTypeAtlas>(),
        &[("key", offset_of!(StoredTypeAtlas, key))],
    );
}

#[test]
fn the_stored_geometry_row() {
    check(
        VISIBLE_WGSL,
        &[],
        "StoredTypeGeometry",
        size_of::<StoredTypeGeometry>(),
        &[("key", offset_of!(StoredTypeGeometry, key))],
    );
}
