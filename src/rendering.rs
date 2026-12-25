//! What the foliage plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::helio_bridge::SceneRowsRegistration;
use engine_backend::subsystems::render::helio_renderer::{
    PickRegistration, RayTest, RenderHostPartRegistration,
};
use engine_backend::subsystems::render::{AnimatedContentRegistration, RenderFeatureRegistration};
use foliage_component::{FoliageComponent, WindComponent};
use helio_component::asset_component::AssetLoaderRegistration;
use pulsar_settings::project::rendering::SettingsGroupRegistration;

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // A stored layer's file decodes on a SceneDB worker; the binding hands the
    // finished layer to the component on the frame thread.
    foliage_component::stored::register_binding();
    p.add(AssetLoaderRegistration {
        origin: p.origin(),
        kind: foliage_component::STORED_FOLIAGE_ASSET_KIND,
        load: foliage_component::stored::load,
        size: Some(foliage_component::stored::payload_size),
        compose: None,
    });

    // A stored layer is clickable in the viewport: its cells are its pick shape.
    p.add(PickRegistration {
        origin: p.origin(),
        name: "foliage.stored",
        shape: foliage_component::stored_pick_shape,
        hit: Some(|world, object, ray| {
            foliage_component::stored_hit(world, object, ray.origin, ray.direction)
                .map(RayTest::Done)
        }),
        triangles: None,
        sub_objects: Some(&foliage_component::STORED_SUB_OBJECTS),
    });

    // Placement (before the G-buffer) and the foliage drawer, configured from the
    // project's foliage settings.
    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: foliage_component::render_features,
        configure: foliage_component::configure_renderer,
    });

    // Stored layers: the atlas wants of their types and the atlas key each type has.
    p.add(RenderHostPartRegistration {
        origin: p.origin(),
        name: "foliage",
        new: || Box::new(foliage_component::stored_host::FoliageHostPart::new()),
    });

    // The foliage and wind source rows and the row join that places them.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "foliage.foliage_and_wind",
        register_columns: foliage_component::register_columns,
        derivation: Some(foliage_component::derivation),
    });

    // Foliage in a wind faster than calm keeps a realtime viewport drawing. The
    // answer reads both components: re-checked when either changes.
    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "foliage.foliage_changes",
        watch: |world| world.open_change_cursor::<FoliageComponent>(),
        animated: foliage_component::foliage_in_wind,
    });

    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "foliage.wind_changes",
        watch: |world| world.open_change_cursor::<WindComponent>(),
        animated: foliage_component::foliage_in_wind,
    });

    // The project's foliage settings (`helio_pass_foliage_place::FOLIAGE`).
    p.add(SettingsGroupRegistration {
        origin: p.origin(),
        group: &helio_pass_foliage_place::FOLIAGE,
    });
}
