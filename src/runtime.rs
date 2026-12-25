//! What the foliage plugin registers for a game (and the editor): every
//! runtime contribution, grouped by the engine seam it plugs into.

use engine_backend::scene::level_rules::LevelSingletonRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use foliage_component::{
    BLADES_PLANT_KIND, BLOCKS_PLANT_KIND, FoliageVolume, MESH_PLANT_KIND, PlantKindRegistration,
    WIND_CLASS_NAME, WindComponent,
};
use helio_foliage_api::FoliageKind;

/// Everything the plugin registers for a game (and the editor).
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // Older editors do not know the foliage volume: the first save that adds one to a level
    // keeps a copy of the level as it was.
    p.add(pulsar_class::records::NewerFormatClassRegistration {
        origin: p.origin(),
        class_name: foliage_component::FOLIAGE_VOLUME_CLASS_NAME,
    });

    // ── Component classes ───────────────────────────────────────────────────

    p.components()
        .class::<WindComponent>(ClassSpec::default())
        .class::<FoliageVolume>(ClassSpec::default());

    // ── Plant kinds ─────────────────────────────────────────────────────────

    for (id, label, procedural) in [
        (MESH_PLANT_KIND, "Mesh", None),
        (BLADES_PLANT_KIND, "Blades", Some(FoliageKind::Blade)),
        (BLOCKS_PLANT_KIND, "Blocks", Some(FoliageKind::Block)),
    ] {
        p.add(PlantKindRegistration {
            origin: p.origin(),
            id,
            label,
            procedural,
        });
    }

    // ── Level rules ─────────────────────────────────────────────────────────

    // A level has one global wind, edited in World Settings like the sky.
    p.add(LevelSingletonRegistration {
        origin: p.origin(),
        class_name: WIND_CLASS_NAME,
        refusal: foliage_component::ONE_WIND,
        instances: foliage_component::winds,
        is: |value| value.is::<WindComponent>(),
        held: |world, instance| world.get::<WindComponent>(instance).is_some(),
        default_is: true,
        enabled_only: false,
        edits_checked: false,
    });

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu")]
    #[test]
    fn registers_its_features_settings_and_level_rule() {
        let features =
            engine_backend::subsystems::render::helio_renderer::render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.foliage"),
            "features: {:?}",
            features.ids()
        );
        assert!(
            pulsar_settings::project::rendering::groups()
                .iter()
                .any(|group| std::ptr::eq(*group, &helio_pass_foliage_place::FOLIAGE))
        );
        assert!(
            pulsar_plugins::registered::<LevelSingletonRegistration>()
                .any(|rule| rule.class_name == WIND_CLASS_NAME)
        );
    }

    #[test]
    fn registers_its_plant_kinds() {
        for id in [MESH_PLANT_KIND, BLADES_PLANT_KIND, BLOCKS_PLANT_KIND] {
            let kind = foliage_component::plant_kind(id).expect("registered");
            assert_eq!(kind.origin, pulsar_plugins::origin!());
        }
    }

    #[test]
    fn registers_under_its_class_name() {
        assert_eq!(
            pulsar_world_registry::component_id_for_class("FoliageVolume"),
            Some(pulsar_scenedb::component_id::<FoliageVolume>())
        );
    }

    /// Every registration of the plugin names this root, so it resolves to
    /// the plugin's id.
    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(
            ours.iter()
                .any(|summary| summary.category == "component.class")
        );
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.foliage"),
                "{summary:?}"
            );
        }
    }
}
