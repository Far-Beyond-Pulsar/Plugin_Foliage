//! Foliage (`pulsar.foliage`): the component crate of the plugin that owns
//! scattered foliage and the level's wind.
//!
//! - The components: [`FoliageComponent`] (a foliage type grown over its
//!   layer) and [`WindComponent`] (the level's global wind, at most one a
//!   level).
//! - [`FoliageVolume`]: plants stored one by one in a file. A level may hold
//!   any number of them.
//! - Their rows ([`FoliageSourceRow`], [`GlobalWindSourceRow`]): the foliage
//!   type, layer and wind rows SceneDB derives from the authored values; the
//!   plugin's row join places them (`helio_pass_foliage_place::scene_rows`).
//!   The wind rows are the foliage api's (`helio_foliage_api::
//!   WIND_SOURCES_BUFFER`), which water reads too.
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
pub mod foliage;
pub mod plant_kind;
#[cfg(feature = "gpu")]
mod settings_findings;
#[cfg(feature = "gpu")]
mod small_vg_findings;
pub mod stored;
#[cfg(feature = "gpu")]
pub mod stored_host;
#[cfg(feature = "gpu")]
pub mod stored_instances;
#[cfg(feature = "gpu")]
pub mod stored_level;
pub mod stored_pick;
pub mod wind;

pub use foliage::*;
pub use plant_kind::{MESH_PLANT_KIND, PlantKindRegistration, plant_kind};
pub use stored::{
    FOLIAGE_VOLUME_CLASS_NAME, FoliageVolume, STORED_FOLIAGE_ASSET_KIND, StoredLayerKey,
};
#[cfg(feature = "gpu")]
pub use stored_instances::STORED_SUB_OBJECTS;
pub use stored_pick::{StoredPickGrid, stored_hit, stored_local_bounds, stored_pick_shape};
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

/// The level's global wind: its first [`WindComponent`] instance and that
/// instance's owner object.
pub fn level_wind(world: &World) -> Option<(Entity, Entity)> {
    let instance = *winds(world).first()?;
    Some((
        instance,
        pulsar_scene_model::attachments::owner_of(world, instance)?,
    ))
}
