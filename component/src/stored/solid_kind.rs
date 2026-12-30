//! Which kinds of a volume's plants are in the way ([`FoliageVolume::solid_kinds`]).

use super::*;

use helio_component::components::reflected_list::ReflectedListItem;
use pulsar_reflection::{ReflectError, ReflectResult, pulsar_type};

/// Whether the plants of one kind are in the way of what moves.
#[engine_class(no_register, default, clone, debug, serialize, deserialize)]
pub struct PlantSolidity {
    /// The kind: its mesh as the foliage file names it (`assets/meshes/fern.mesh`). Empty: every
    /// kind of the volume that has no entry of its own.
    #[property]
    #[serde(default)]
    pub mesh: String,

    /// On: the trunk of a tree and all of a rock are solid, as thick as they are in the mesh. Leaves,
    /// grass and thin twigs never are.
    #[property]
    #[serde(default)]
    pub solid: bool,
}

impl ReflectedListItem for PlantSolidity {
    const CLASS_NAME: &'static str = "PlantSolidity";
    const NOUN: &'static str = "kind of plant";

    fn title(&self, _index: usize) -> String {
        let name = self.mesh.rsplit(['/', '\\']).next().unwrap_or_default();
        let kind = if name.is_empty() {
            "Other plants"
        } else {
            name
        };
        if self.solid {
            format!("{kind}: solid")
        } else {
            format!("{kind}: not solid")
        }
    }
}

fn write_solidity(value: &PlantSolidity) -> ReflectResult<serde_json::Value> {
    serde_json::to_value(value).map_err(|e| ReflectError::SerializationFailed(e.to_string()))
}

fn read_solidity(value: serde_json::Value) -> ReflectResult<PlantSolidity> {
    serde_json::from_value(value).map_err(|e| ReflectError::DeserializationFailed(e.to_string()))
}

/// Read and written as JSON, in the inspector's list and in history.
#[pulsar_type(serialize_json_with = write_solidity, deserialize_json_with = read_solidity)]
pub type RegisteredPlantSolidity = PlantSolidity;

impl FoliageVolume {
    /// Whether the plants of `mesh` are in the way: what the first entry that names the mesh says,
    /// else the first that names none, else yes, all as long as the volume is solid.
    pub fn is_solid(&self, mesh: &str) -> bool {
        let entry = |name: &str| self.solid_kinds.iter().find(|k| k.mesh.trim() == name);
        self.solid && entry(mesh).or_else(|| entry("")).is_none_or(|k| k.solid)
    }
}
