//! The foliage modules validate with every snippet their passes compile them
//! with: placement, the culls (the frame's and the portal chains'), and the
//! G-buffer draw and boxes (both draws).

use helio_pass_foliage_place::{CULL_SNIPPETS, PLACE_SNIPPETS};

/// Each module with the snippet list its pass compiles it with (the passes'
/// own constants, so a snippet a pass adds is validated here too).
#[test]
fn the_foliage_shaders_validate() {
    let place = PLACE_SNIPPETS;
    let cull = CULL_SNIPPETS;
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
            "foliage_interactors.wgsl",
            include_str!("../../place/shaders/foliage_interactors.wgsl"),
            &[][..],
        ),
        (
            "foliage_gbuffer.wgsl",
            include_str!("../shaders/foliage_gbuffer.wgsl"),
            &draw[..],
        ),
    ] {
        let source = helio_core::shader::resolve_with(text, snippets);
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
