//! The foliage modules validate with every snippet their passes compile them
//! with: placement, the culls (the frame's and the portal chains'), and the
//! G-buffer draw and boxes (both draws).

use helio_pass_foliage_place::{
    CULL_SNIPPETS, INTERACTOR_SNIPPETS, PLACE_SNIPPETS, STORED_CULL_SNIPPETS,
    STORED_EXPAND_SNIPPETS, STORED_SHADOW_SNIPPETS, STORED_VG_SNIPPETS,
};

/// WGSL's reserved words (the spec's list): the editor's shader front end refuses them as names, which naga
/// alone does not, so a composed source is scanned for them too (`binding_array` is a type naga knows).
const RESERVED: &[&str] = &[
    "NULL",
    "Self",
    "abstract",
    "active",
    "alignas",
    "alignof",
    "as",
    "asm",
    "asm_fragment",
    "async",
    "attribute",
    "auto",
    "await",
    "become",
    "cast",
    "catch",
    "class",
    "co_await",
    "co_return",
    "co_yield",
    "coherent",
    "column_major",
    "common",
    "compile",
    "compile_fragment",
    "concept",
    "const_cast",
    "consteval",
    "constexpr",
    "constinit",
    "crate",
    "debugger",
    "decltype",
    "delete",
    "demote",
    "demote_to_helper",
    "do",
    "dynamic_cast",
    "enum",
    "explicit",
    "export",
    "extends",
    "extern",
    "external",
    "fallthrough",
    "filter",
    "final",
    "finally",
    "friend",
    "from",
    "fxgroup",
    "get",
    "goto",
    "groupshared",
    "highp",
    "impl",
    "implements",
    "import",
    "inline",
    "instanceof",
    "interface",
    "layout",
    "lowp",
    "macro",
    "macro_rules",
    "match",
    "mediump",
    "meta",
    "mod",
    "module",
    "move",
    "mut",
    "mutable",
    "namespace",
    "new",
    "nil",
    "noexcept",
    "noinline",
    "nointerpolation",
    "noperspective",
    "null",
    "nullptr",
    "of",
    "operator",
    "package",
    "packoffset",
    "partition",
    "pass",
    "patch",
    "pixelfragment",
    "precise",
    "precision",
    "premerge",
    "priv",
    "protected",
    "pub",
    "public",
    "readonly",
    "ref",
    "regardless",
    "register",
    "reinterpret_cast",
    "require",
    "resource",
    "restrict",
    "self",
    "set",
    "shared",
    "sizeof",
    "smooth",
    "snorm",
    "static",
    "static_assert",
    "static_cast",
    "std",
    "subroutine",
    "super",
    "target",
    "template",
    "this",
    "thread_local",
    "throw",
    "trait",
    "try",
    "type",
    "typedef",
    "typeid",
    "typename",
    "typeof",
    "union",
    "unless",
    "unorm",
    "unsafe",
    "unsized",
    "use",
    "using",
    "varying",
    "virtual",
    "volatile",
    "wgsl",
    "where",
    "with",
    "writeonly",
    "yield",
];

/// The reserved words a source uses as names (comments left out).
fn reserved_names(source: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut in_block = false;
    for (number, line) in source.lines().enumerate() {
        let mut text = String::new();
        let mut rest = line;
        loop {
            if in_block {
                match rest.find("*/") {
                    Some(end) => {
                        rest = &rest[end + 2..];
                        in_block = false;
                    }
                    None => break,
                }
            } else {
                let line_comment = rest.find("//");
                let block = rest.find("/*");
                match (line_comment, block) {
                    (Some(l), b) if b.is_none_or(|b| l < b) => {
                        text.push_str(&rest[..l]);
                        break;
                    }
                    (_, Some(b)) => {
                        text.push_str(&rest[..b]);
                        rest = &rest[b + 2..];
                        in_block = true;
                    }
                    _ => {
                        text.push_str(rest);
                        break;
                    }
                }
            }
        }
        for word in text
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|w| !w.is_empty())
        {
            if RESERVED.contains(&word) {
                found.push(format!("line {}: `{word}`", number + 1));
            }
        }
    }
    found
}

/// Each module with the snippet list its pass compiles it with (the passes'
/// own constants, so a snippet a pass adds is validated here too).
#[test]
fn the_foliage_shaders_validate() {
    let place = PLACE_SNIPPETS;
    let cull = CULL_SNIPPETS;
    let stored = STORED_CULL_SNIPPETS;
    let expand = STORED_EXPAND_SNIPPETS;
    let shadow = STORED_SHADOW_SNIPPETS;
    let stored_vg = STORED_VG_SNIPPETS;
    let clade_casters = helio_pass_foliage_place::STORED_CLADE_CASTERS_SNIPPETS;
    let traced = helio_pass_foliage_place::STORED_TRACED_SNIPPETS;
    let draw = helio_pass_foliage_gbuffer::SHADER_SNIPPETS;
    for (name, text, snippets) in [
        (
            "foliage_place.wgsl",
            include_str!("../../place/shaders/foliage_place.wgsl"),
            &place[..],
        ),
        (
            "foliage_cull.wgsl",
            include_str!("../../place/shaders/foliage_cull.wgsl"),
            &cull[..],
        ),
        (
            "stored_clade_casters.wgsl",
            helio_pass_foliage_place::STORED_CLADE_CASTERS_SOURCE,
            &clade_casters[..],
        ),
        (
            "foliage_interactors.wgsl",
            include_str!("../../place/shaders/foliage_interactors.wgsl"),
            &INTERACTOR_SNIPPETS[..],
        ),
        (
            "stored_cull.wgsl",
            include_str!("../../place/shaders/stored_cull.wgsl"),
            &stored[..],
        ),
        (
            "stored_expand.wgsl",
            include_str!("../../place/shaders/stored_expand.wgsl"),
            &expand[..],
        ),
        (
            "stored_shadow.wgsl",
            include_str!("../../place/shaders/stored_shadow.wgsl"),
            &shadow[..],
        ),
        (
            "stored_traced.wgsl",
            include_str!("../../place/shaders/stored_traced.wgsl"),
            &traced[..],
        ),
        (
            "stored_vg.wgsl",
            include_str!("../../place/shaders/stored_vg.wgsl"),
            &stored_vg[..],
        ),
        (
            "foliage_gbuffer.wgsl",
            include_str!("../shaders/foliage_gbuffer.wgsl"),
            &draw[..],
        ),
        (
            "stored_late.wgsl",
            helio_pass_foliage_place::STORED_LATE_SOURCE,
            &helio_pass_foliage_place::STORED_LATE_SNIPPETS[..],
        ),
        (
            "stored_points.wgsl",
            helio_pass_foliage_place::STORED_POINTS_SOURCE,
            &helio_pass_foliage_place::STORED_POINTS_SNIPPETS[..],
        ),
        (
            "stored_selection.wgsl",
            helio_pass_foliage_place::STORED_SELECTION_SOURCE,
            &helio_pass_foliage_place::STORED_SELECTION_SNIPPETS[..],
        ),
        (
            "stored_near.wgsl",
            helio_pass_foliage_place::STORED_NEAR_SOURCE,
            &helio_pass_foliage_place::STORED_NEAR_SNIPPETS[..],
        ),
        (
            "stored_near_ground.wgsl",
            helio_pass_foliage_place::STORED_NEAR_GROUND_SOURCE,
            &helio_pass_foliage_place::STORED_NEAR_GROUND_SNIPPETS[..],
        ),
        (
            "points_resolve.wgsl",
            include_str!("../shaders/points_resolve.wgsl"),
            &helio_pass_foliage_gbuffer::POINTS_RESOLVE_SNIPPETS[..],
        ),
    ] {
        let source = helio_core::shader::resolve_with(text, snippets);
        let reserved = reserved_names(&source);
        assert!(
            reserved.is_empty(),
            "{name}: reserved words used as names: {reserved:?}"
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
}

/// The forward draw validates with every set of parts a device may have room for, and
/// with either form of the scene's textures.
#[test]
fn the_forward_foliage_shader_validates() {
    use helio_light_api::{ForwardLightParts, ForwardLighting};
    use helio_mats::{MaterialBindingConfig, MaterialBindingMode};
    use helio_pass_foliage_gbuffer::{forward_program, forward_snippets};
    for (shadows, probes) in [(false, false), (true, false), (true, true)] {
        for mode in [
            MaterialBindingMode::BindingArray,
            MaterialBindingMode::Expanded,
        ] {
            let name = format!("shadows {shadows}, probes {probes}, {mode:?}");
            let program = forward_program(MaterialBindingConfig {
                mode,
                max_textures: 4,
            });
            let parts = ForwardLightParts { shadows, probes };
            let light = ForwardLighting::snippets(parts, &Default::default());
            let source = helio_core::shader::resolve_with(&program, &forward_snippets(light));
            let reserved = reserved_names(&source);
            assert!(reserved.is_empty(), "{name}: {reserved:?}");
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        }
    }
}

/// The WGSL of the stored foliage rows has the sizes of the Rust rows the pools and lists hold,
/// and the expansion's words are the ones the Rust names.
#[test]
fn the_stored_foliage_rows_match_the_rust() {
    use helio_foliage_api::{StoredCounters, StoredTypeAtlas, StoredTypeGpu, StoredVisible};
    let source = helio_core::shader::resolve_with(
        include_str!("../../place/shaders/stored_expand.wgsl"),
        &helio_pass_foliage_place::STORED_EXPAND_SNIPPETS,
    );
    let module = naga::front::wgsl::parse_str(&source).expect("parses");
    let size = |name: &str| -> usize {
        module
            .types
            .iter()
            .find_map(|(_, ty)| match ty.inner {
                naga::TypeInner::Struct { span, .. } if ty.name.as_deref() == Some(name) => {
                    Some(span as usize)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("no struct {name}"))
    };
    let constant = |name: &str| -> u32 {
        let (_, c) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no constant {name}"));
        match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::U32(v)) => v,
            ref other => panic!("{name}: {other:?}"),
        }
    };
    assert_eq!(size("StoredType"), std::mem::size_of::<StoredTypeGpu>());
    assert_eq!(size("StoredVisible"), std::mem::size_of::<StoredVisible>());
    assert_eq!(
        size("StoredTypeAtlas"),
        std::mem::size_of::<StoredTypeAtlas>()
    );
    assert_eq!(
        size("ImpostorReady"),
        std::mem::size_of::<helio_mesh_api::ImpostorReadyRow>()
    );
    assert_eq!(
        size("GpuInstanceData"),
        std::mem::size_of::<helio_mesh_api::GpuInstanceData>()
    );
    assert_eq!(
        size("ExpandUniforms"),
        std::mem::size_of::<helio_pass_foliage_place::StoredExpandUniforms>()
    );
    assert_eq!(constant("CLASS_NEAR"), helio_foliage_api::CLASS_NEAR);
    assert_eq!(constant("CLASS_FAR"), helio_foliage_api::CLASS_FAR);
    assert_eq!(constant("C_VISIBLE"), 0);
    assert_eq!(
        constant("C_FAR") as usize * 4,
        std::mem::offset_of!(StoredCounters, far)
    );
    assert_eq!(
        constant("C_OVERFLOW") as usize * 4,
        std::mem::offset_of!(StoredCounters, overflow)
    );
    assert_eq!(constant("W_OVERFLOW"), helio_pass_foliage_place::W_OVERFLOW);
    assert_eq!(constant("W_LISTED"), helio_pass_foliage_place::W_LISTED);
    assert_eq!(constant("W_NO_ATLAS"), helio_pass_foliage_place::W_NO_ATLAS);
    assert_eq!(
        constant("W_ENTRIES"),
        helio_pass_foliage_place::WORK_HEADER_WORDS
    );
    assert_eq!(constant("W_THINNED"), helio_pass_foliage_place::W_THINNED);
    assert_eq!(constant("W_DEMAND"), helio_pass_foliage_place::W_DEMAND);
    assert_eq!(constant("OCTAVES"), helio_pass_foliage_place::OCTAVES);
    assert_eq!(constant("PROXY_VERTICES"), 36);
    // The band and the size octave of a listed plant: where they sit and how they are made.
    assert_eq!(
        constant("STORED_DEPTH_BIN_SHIFT"),
        helio_foliage_api::DEPTH_BIN_SHIFT
    );
    assert_eq!(constant("STORED_DEPTH_BINS"), helio_foliage_api::DEPTH_BINS);
    assert_eq!(constant("STORED_SIZE_SHIFT"), helio_foliage_api::SIZE_SHIFT);
    let float = |name: &str| -> f32 {
        let (_, c) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .expect(name);
        match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::F32(v)) => v,
            ref other => panic!("{name}: {other:?}"),
        }
    };
    assert_eq!(
        float("STORED_DEPTH_BIN_FIRST_METRES"),
        helio_foliage_api::DEPTH_BIN_FIRST_METRES
    );
    assert_eq!(
        float("STORED_DEPTH_BIN_LOG2"),
        helio_foliage_api::DEPTH_BIN_LOG2
    );
    // The tail tables of the expansion: the size histogram, the shares, the depth bins, their bands.
    assert_eq!(constant("T_SHARES"), helio_pass_foliage_place::OCTAVES);
    assert_eq!(
        constant("T_BIN_HIST"),
        2 * helio_pass_foliage_place::OCTAVES
    );
    assert_eq!(
        constant("T_BIN_BAND"),
        2 * helio_pass_foliage_place::OCTAVES + helio_foliage_api::DEPTH_BINS
    );
    assert_eq!(
        constant("DISPATCH_X"),
        helio_pass_foliage_place::dispatch_of(u32::MAX)[0]
    );
}

/// The virtual-geometry expansion's WGSL rows have the sizes of the Rust rows (the stored foliage's,
/// the meshes' geometry rows and object rows, the run's instances), and its words and flags are the
/// ones the Rust names.
#[test]
fn the_stored_virtual_geometry_rows_match_the_rust() {
    use helio_foliage_api::{StoredTypeGeometry, StoredVisible};
    let source = helio_core::shader::resolve_with(
        include_str!("../../place/shaders/stored_vg.wgsl"),
        &helio_pass_foliage_place::STORED_VG_SNIPPETS,
    );
    let module = naga::front::wgsl::parse_str(&source).expect("parses");
    let size = |name: &str| -> usize {
        module
            .types
            .iter()
            .find_map(|(_, ty)| match ty.inner {
                naga::TypeInner::Struct { span, .. } if ty.name.as_deref() == Some(name) => {
                    Some(span as usize)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("no struct {name}"))
    };
    let constant = |name: &str| -> u32 {
        let (_, c) = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no constant {name}"));
        match module.global_expressions[c.init] {
            naga::Expression::Literal(naga::Literal::U32(v)) => v,
            ref other => panic!("{name}: {other:?}"),
        }
    };
    assert_eq!(
        size("StoredTypeGeometry"),
        std::mem::size_of::<StoredTypeGeometry>()
    );
    assert_eq!(size("StoredVisible"), std::mem::size_of::<StoredVisible>());
    assert_eq!(
        size("OwnedGeometry"),
        std::mem::size_of::<helio_mesh_api::OwnedGeometryRow>()
    );
    assert_eq!(
        size("StaticObjectRow"),
        std::mem::size_of::<helio_mesh_api::StaticObjectRow>()
    );
    assert_eq!(
        size("VgInstance"),
        std::mem::size_of::<helio_mesh_api::GpuVgInstance>()
    );
    assert_eq!(
        size("VgExpandUniforms"),
        std::mem::size_of::<helio_pass_foliage_place::StoredVgUniforms>()
    );
    assert_eq!(
        constant("LAYER_VIRTUAL_GEOMETRY"),
        helio_foliage_api::LAYER_VIRTUAL_GEOMETRY
    );
    assert_eq!(
        constant("LAYER_KEEP_CLASSIC"),
        helio_foliage_api::LAYER_KEEP_CLASSIC
    );
    assert_eq!(
        constant("OWNED_NOT_READY"),
        helio_mesh_api::OWNED_GEOMETRY_NOT_READY
    );
    assert_eq!(constant("VG_INST_ENABLED"), helio_mesh_api::INST_ENABLED);
    assert_eq!(
        constant("VG_INST_CONE_CULL"),
        helio_mesh_api::INST_CONE_CULL
    );
    assert_eq!(constant("VG_INST_IMPOSTOR"), helio_mesh_api::INST_IMPOSTOR);
    assert_eq!(
        constant("VG_INST_SECTION_SHIFT"),
        helio_mesh_api::INST_SECTION_SHIFT
    );
    assert_eq!(
        constant("VG_INST_SECTION_MASK"),
        helio_mesh_api::INST_SECTION_MASK
    );
    assert_eq!(
        constant("W_INSTANCES"),
        helio_pass_foliage_place::VG_W_INSTANCES
    );
    assert_eq!(
        constant("W_OBJECTS"),
        helio_pass_foliage_place::VG_W_OBJECTS
    );
    assert_eq!(
        constant("W_OVERFLOW"),
        helio_pass_foliage_place::VG_W_OVERFLOW
    );
    assert_eq!(constant("W_LISTED"), helio_pass_foliage_place::VG_W_LISTED);
    assert_eq!(
        constant("GROUPS_X"),
        helio_pass_foliage_place::dispatch_of(u32::MAX)[0]
    );
}

/// The shadow casters' cull has the parameter row of the Rust that writes it, and the counters' words
/// the cull and the expansion share.
#[test]
fn the_stored_shadow_cull_matches_the_rust() {
    let source = helio_core::shader::resolve_with(
        include_str!("../../place/shaders/stored_shadow.wgsl"),
        &STORED_SHADOW_SNIPPETS,
    );
    let module = naga::front::wgsl::parse_str(&source).expect("parses");
    let size = |name: &str| -> usize {
        module
            .types
            .iter()
            .find_map(|(_, ty)| match ty.inner {
                naga::TypeInner::Struct { span, .. } if ty.name.as_deref() == Some(name) => {
                    Some(span as usize)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("no struct {name}"))
    };
    assert_eq!(
        size("ShadowCullParams"),
        std::mem::size_of::<helio_pass_foliage_place::StoredShadowParams>()
    );
    assert_eq!(
        size("StoredVisible"),
        std::mem::size_of::<helio_foliage_api::StoredVisible>()
    );
    assert_eq!(size("LightMatrix"), 96, "the shadow drawer's rows");
}
