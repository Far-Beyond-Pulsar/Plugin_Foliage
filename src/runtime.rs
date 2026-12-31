//! What the foliage plugin registers for a game (and the editor): every
//! runtime contribution, grouped by the engine seam it plugs into.

#[cfg(feature = "gpu")]
use std::ops::ControlFlow;

#[cfg(feature = "gpu")]
use engine_backend::scene::game_hooks::TickPhaseRegistration;
use engine_backend::scene::level_rules::LevelSingletonRegistration;
#[cfg(feature = "gpu")]
use engine_backend::scene::level_streaming::sources::AreaReadyRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use foliage_component::{
    BLADES_PLANT_KIND, BLOCKS_PLANT_KIND, FoliageVolume, MESH_PLANT_KIND, PlantKindRegistration,
    WIND_CLASS_NAME, WindComponent,
};
use helio_component::asset_component::AssetLoaderRegistration;
use helio_foliage_api::FoliageKind;
use pulsar_world_registry::{System, systems::COMPONENTS};

/// Carries the wind's gusts on, after the scripts changed it. In the editor it
/// only takes the weather's wind.
const WIND: System = System::new("pulsar.foliage.wind", foliage_component::step)
    .after(&[COMPONENTS, "pulsar.sky.weather"])
    .while_editing(|_| false);

/// Tells the renderer who treads on grass, after everybody moved.
#[cfg(feature = "gpu")]
const TRODDEN: System =
    System::new("pulsar.foliage.trodden", foliage_component::trodden::step).after(&[COMPONENTS]);

#[cfg(not(all(feature = "gpu", not(feature = "editor"))))]
use foliage_component::stored::load as STORED_LOADER;
/// A game reads a layer by distance. The editor, which edits every plant, reads it whole, and so
/// does a server, which draws none.
#[cfg(all(feature = "gpu", not(feature = "editor")))]
use foliage_component::stored::load_by_distance as STORED_LOADER;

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
        .class::<WindComponent>(ClassSpec {
            systems: &[WIND],
            actor: Some(foliage_component::wind_actor()),
            ..ClassSpec::default()
        })
        .class::<FoliageVolume>(ClassSpec {
            #[cfg(feature = "gpu")]
            systems: &[TRODDEN],
            ..ClassSpec::default()
        });

    // ── Stored plants ───────────────────────────────────────────────────────

    // A stored layer's file decodes on a SceneDB worker; the binding hands the
    // finished layer to the component on the frame thread.
    foliage_component::stored::register_binding();
    p.add(AssetLoaderRegistration {
        origin: p.origin(),
        kind: foliage_component::STORED_FOLIAGE_ASSET_KIND,
        // A game reads a layer by distance; the editor, which edits every plant, reads it whole.
        load: STORED_LOADER,
        size: Some(foliage_component::stored::payload_size),
        compose: None,
    });

    // A game reads the cells near its viewers and bodies, before anything asks
    // what stands on the ground, and a teleport waits for them.
    #[cfg(feature = "gpu")]
    {
        p.add(TickPhaseRegistration {
            origin: p.origin(),
            name: "foliage.stored",
            before_systems: Some(|_delta_seconds| {
                Box::new(|world| {
                    foliage_component::stored::step(world);
                    ControlFlow::Break(())
                })
            }),
            after_scripts: None,
        });
        p.add(AreaReadyRegistration {
            origin: p.origin(),
            name: "foliage.stored",
            is_ready: foliage_component::stored::is_ready,
        });
    }

    // Its trunks and rocks, for what collides and what walks.
    p.add(pulsar_solids::SolidsRegistration {
        origin: p.origin(),
        name: "foliage.stored",
        sources: foliage_component::solid::sources,
    });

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

    // Whatever else the wind moves asks for it there.
    p.add(pulsar_air::WindRegistration {
        origin: p.origin(),
        name: "foliage.wind",
        wind: foliage_component::blowing,
        carried: foliage_component::carried,
        watch: |world| world.open_change_cursor::<WindComponent>(),
    });

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

#[cfg(test)]
mod tests {
    use super::*;
    use foliage_component::{FoliageSourceRow, PlantType};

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

    /// Which kinds are procedural is the registrations' to say, so this lives beside them.
    #[test]
    fn a_volume_holds_a_record_a_procedural_type() {
        let mut volume = FoliageVolume::default();
        volume.enabled = true;
        let mut plant = PlantType::default();
        plant.general.density = 12.0;
        plant.placement.layer_extent = 25.0;
        let mut off = PlantType::default();
        off.general.enabled = false;
        let mut stored = PlantType::default();
        stored.kind = MESH_PLANT_KIND.to_string();
        volume.plants = vec![off, plant.clone(), stored];
        let row = FoliageSourceRow::of(&volume);
        let foliage_type = plant.type_row().expect("blades are procedural");
        let type_bytes = bytemuck::bytes_of(&foliage_type);
        assert_eq!(
            &bytemuck::bytes_of(&row.records[0])[..type_bytes.len()],
            type_bytes
        );
        assert_eq!(
            row.records[0][0],
            12.0_f32.to_bits(),
            "density first: the join's gate"
        );
        assert_eq!(
            row.records[0][32],
            25.0_f32.to_bits(),
            "the layer after the type"
        );
        assert!(
            row.records[1].iter().all(|word| *word == 0),
            "a stored kind is no record"
        );
        volume.enabled = false;
        let row = FoliageSourceRow::of(&volume);
        assert!(bytemuck::bytes_of(&row).iter().all(|byte| *byte == 0));
    }
}
