//! A procedural plant type of a volume (`FoliageVolume::plants`): blades or
//! blocky grass placed on the GPU around the camera, nothing stored. Each
//! plant kind is a registration ([`PlantKindRegistration`]), not an enum: the
//! plugin that owns a kind registers it from its root.

mod general;
mod interaction;
mod kind;
mod placement;
mod rendering;
#[cfg(feature = "gpu")]
pub(crate) mod row;
mod tufts;
mod wind;

use engine_class_derive::engine_class;
use helio_component::components::reflected_list::ReflectedListItem;
use pulsar_reflection::{ReflectError, ReflectResult, pulsar_type};

pub use general::GeneralFoliageProps;
pub use interaction::InteractionFoliageProps;
pub use kind::{
    BLADES_PLANT_KIND, BLOCKS_PLANT_KIND, MESH_PLANT_KIND, PlantKindRegistration, plant_kind,
};
pub use placement::PlacementFoliageProps;
pub use rendering::RenderingFoliageProps;
pub use tufts::TuftFoliageProps;
pub use wind::WindFoliageProps;

/// Procedural plant types one volume holds at most (the size of its source row).
pub const MAX_PLANT_TYPES: usize = helio_foliage_api::FOLIAGE_VOLUME_PLANT_TYPES;

/// One procedural plant type of a volume: grown inside its layer (or
/// everywhere), pushed aside by a follower interactor and swaying in the
/// level's global wind (or its own). On voxel ground a type may grow on chosen
/// terrain materials only, as tufts of blocky blades coloured by the turf.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Plant", category_color = "#F4C542")]
#[category("General", category_color = "#F4C542")]
#[category("Placement", category_color = "#6EC5FF")]
#[category("Tufts", category_color = "#9BD45A")]
#[category("Wind", category_color = "#7EE787")]
#[category("Interaction", category_color = "#A78BFA", default_collapsed = true)]
#[category("Rendering", category_color = "#FB7185", default_collapsed = true)]
// Two categories collapse by default: the lint reads the repeated `default_collapsed` key of
// two different `category` attributes as one attribute written twice.
#[expect(clippy::duplicated_attributes)]
#[serde(default)]
pub struct PlantType {
    /// What the type is called in the list.
    #[property(category = "Plant")]
    pub name: String,
    /// The id of a registered plant kind: `blades` (smooth strips) or `blocks`
    /// (stacks of cubes on voxel ground, edge Width min).
    #[property(category = "Plant")]
    pub kind: String,
    #[sub_props]
    pub general: GeneralFoliageProps,
    #[sub_props]
    pub placement: PlacementFoliageProps,
    #[sub_props]
    pub tufts: TuftFoliageProps,
    #[sub_props]
    pub wind: WindFoliageProps,
    #[sub_props]
    pub interaction: InteractionFoliageProps,
    #[sub_props]
    pub rendering: RenderingFoliageProps,
}

impl Default for PlantType {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: BLADES_PLANT_KIND.to_string(),
            general: GeneralFoliageProps::default(),
            placement: PlacementFoliageProps::default(),
            tufts: TuftFoliageProps::default(),
            wind: WindFoliageProps::default(),
            interaction: InteractionFoliageProps::default(),
            rendering: RenderingFoliageProps::default(),
        }
    }
}

impl ReflectedListItem for PlantType {
    const CLASS_NAME: &'static str = "PlantType";
    const NOUN: &'static str = "plant type";
    const MAX_ITEMS: usize = MAX_PLANT_TYPES;

    fn title(&self, index: usize) -> String {
        let label = plant_kind(&self.kind).map_or(self.kind.as_str(), |kind| kind.label);
        if self.name.trim().is_empty() {
            format!("{label} {}", index + 1)
        } else {
            format!("{} ({label})", self.name.trim())
        }
    }
}

fn write_plant(value: &PlantType) -> ReflectResult<serde_json::Value> {
    serde_json::to_value(value).map_err(|e| ReflectError::SerializationFailed(e.to_string()))
}

fn read_plant(value: serde_json::Value) -> ReflectResult<PlantType> {
    serde_json::from_value(value).map_err(|e| ReflectError::DeserializationFailed(e.to_string()))
}

/// Read and written as JSON, in the inspector's list and in history.
#[pulsar_type(serialize_json_with = write_plant, deserialize_json_with = read_plant)]
pub type RegisteredPlantType = PlantType;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plant_type_takes_defaults_for_what_data_leaves_out() {
        let plant: PlantType =
            serde_json::from_value(serde_json::json!({ "kind": "blocks" })).unwrap();
        assert_eq!(plant.kind, BLOCKS_PLANT_KIND);
        assert_eq!(plant.general.density, 256.0);
        assert!(plant.general.enabled);
    }
}
