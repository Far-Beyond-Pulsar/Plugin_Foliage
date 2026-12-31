//! Foliage (`pulsar.foliage`): the component crate of the plugin that owns
//! scattered foliage and the level's wind.
//!
//! - The components: [`FoliageVolume`] (all foliage: plants stored one by one
//!   in a file, and procedural [`PlantType`]s grown around the camera; a level
//!   may hold any number of them) and [`WindComponent`] (the level's global
//!   wind, at most one a level).
//! - Their rows ([`FoliageSourceRow`], [`GlobalWindSourceRow`]): the foliage
//!   type, layer and wind rows SceneDB derives from the authored values; the
//!   plugin's row join places them (`helio_pass_foliage_place::scene_rows`).
//!   The wind rows are the foliage api's (`helio_foliage_api::
//!   WIND_SOURCES_BUFFER`), which the sky reads too.
//! - What the engine runs for them, each through a generic registration
//!   (the engine names no foliage type): the plugin's Helio features
//!   ([`render_features`]: placement and the G-buffer drawer,
//!   `helio_pass_foliage_gbuffer::FoliageFeature`) and their settings
//!   ([`configure_renderer`], `helio_pass_foliage_place::FOLIAGE`), its
//!   scene rows ([`register_columns`], [`derivation`]), the one-wind level
//!   rule ([`winds`], [`ONE_WIND`]) and the realtime redraw while foliage
//!   sways ([`foliage_in_wind`]).
//!
//! This crate registers nothing itself: the plugin's root crate
//! (`foliage_plugin`) submits every registration above, in one place.

#[cfg(feature = "gpu")]
mod rows;
#[cfg(feature = "gpu")]
pub use rows::*;

#[cfg(feature = "gpu")]
pub mod canopy;
#[cfg(feature = "gpu")]
mod moved_findings;
pub mod plant;
#[cfg(feature = "gpu")]
pub mod ray_plants;
#[cfg(feature = "gpu")]
mod settings_findings;
#[cfg(feature = "gpu")]
mod small_vg_findings;
/// What of the stored plants is solid.
pub mod solid;
pub mod stored;
#[cfg(feature = "gpu")]
pub mod stored_host;
#[cfg(feature = "gpu")]
pub mod stored_instances;
#[cfg(feature = "gpu")]
pub mod stored_level;
pub mod stored_pick;
#[cfg(feature = "gpu")]
mod stored_selection;
/// What feet and wheels do to grass.
#[cfg(feature = "gpu")]
pub mod trodden;
pub mod wind;

pub use plant::{
    BLADES_PLANT_KIND, BLOCKS_PLANT_KIND, GeneralFoliageProps, InteractionFoliageProps,
    MAX_PLANT_TYPES, MESH_PLANT_KIND, PlacementFoliageProps, PlantKindRegistration, PlantType,
    RegisteredPlantType, RenderingFoliageProps, TuftFoliageProps, WindFoliageProps, plant_kind,
};
pub use stored::{
    FOLIAGE_VOLUME_CLASS_NAME, FoliageVolume, MAX_WIND_STRENGTH, STORED_FOLIAGE_ASSET_KIND,
    StoredLayerKey,
};
#[cfg(feature = "gpu")]
pub use stored_instances::STORED_SUB_OBJECTS;
#[cfg(feature = "gpu")]
pub use stored_pick::stored_hit;
pub use stored_pick::{StoredPickGrid, stored_local_bounds, stored_pick_shape};
pub use wind::*;

use pulsar_scenedb::{Entity, World};

/// Why adding a second global wind is refused.
pub const ONE_WIND: &str = "This level already has a global wind (a WindComponent); a level has one. Edit it in World Settings.";

/// Every attached [`WindComponent`] instance, enabled or not, in level
/// order.
pub fn winds(world: &World) -> Vec<Entity> {
    engine_backend::scene::level_rules::attached_in_level_order(
        world,
        world
            .query::<&WindComponent>()
            .map(|(instance, _)| instance),
    )
}

/// The wind that blows in the level (`pulsar_air`): its enabled
/// [`WindComponent`]'s, or the weather's where that follows it.
pub fn blowing(world: &World) -> Option<pulsar_air::Wind> {
    let instance = blowing_instance(world)?;
    let mut wind = world.get::<WindComponent>(instance)?.now();
    // A gust a script asked for blows the way the wind does.
    if let Some(squall) = world.get::<Squall>(instance) {
        let toward = wind.velocity.normalize_or(glam::Vec3::X);
        wind.velocity += toward * squall.adds();
    }
    Some(wind)
}

/// The instance of the enabled [`WindComponent`] of the level.
pub(crate) fn blowing_instance(world: &World) -> Option<Entity> {
    world
        .query::<&WindComponent>()
        .find(|(instance, wind)| {
            wind.enabled && pulsar_scene_model::attachments::is_enabled(world, *instance)
        })
        .map(|(instance, _)| instance)
}

/// The level's global wind: its first [`WindComponent`] instance and that
/// instance's owner object.
pub fn level_wind(world: &World) -> Option<(Entity, Entity)> {
    let instance = *winds(world).first()?;
    Some((
        instance,
        pulsar_scene_model::attachments::owner_of(world, instance)?,
    ))
}
