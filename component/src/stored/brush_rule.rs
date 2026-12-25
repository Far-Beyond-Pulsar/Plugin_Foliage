//! How the Foliage brush puts each mesh of a volume's file down ([`FoliageVolume::brush_rules`]):
//! saved with the volume, edited in its inspector.

use super::*;

use helio_component::components::reflected_list::ReflectedListItem;
use pulsar_reflection::{ReflectError, ReflectResult, pulsar_type};

/// The brush's rules for one mesh of a volume.
#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[serde(default)]
pub struct PlantBrushRule {
    /// The mesh as the foliage file names it (`assets/meshes/fern.mesh`).
    #[property]
    pub mesh: String,
    /// Plants per 100 m² at full brush density.
    #[property(min = 0.0, max = 500.0, step = 1.0)]
    pub per_100_m2: f32,
    /// Uniform scale, at least and at most.
    #[property(min = 0.05, max = 20.0, step = 0.05)]
    pub scale_min: f32,
    #[property(min = 0.05, max = 20.0, step = 0.05)]
    pub scale_max: f32,
    /// Turns each plant to a random yaw.
    #[property]
    pub random_yaw: bool,
    /// Leans each plant with the ground under it.
    #[property]
    pub align_to_normal: bool,
    /// Metres above the ground (negative sinks the mesh into it).
    #[property(min = -10.0, max = 10.0, step = 0.1)]
    pub ground_offset: f32,
}

impl Default for PlantBrushRule {
    fn default() -> Self {
        Self {
            mesh: String::new(),
            per_100_m2: 4.0,
            scale_min: 0.8,
            scale_max: 1.2,
            random_yaw: true,
            align_to_normal: false,
            ground_offset: 0.0,
        }
    }
}

impl ReflectedListItem for PlantBrushRule {
    const CLASS_NAME: &'static str = "PlantBrushRule";
    const NOUN: &'static str = "brush rule";

    fn title(&self, _index: usize) -> String {
        let name = self.mesh.rsplit(['/', '\\']).next().unwrap_or_default();
        if name.is_empty() {
            "Choose a mesh".to_string()
        } else {
            format!("{name}: {} per 100 m²", self.per_100_m2)
        }
    }
}

fn write_rule(value: &PlantBrushRule) -> ReflectResult<serde_json::Value> {
    serde_json::to_value(value).map_err(|e| ReflectError::SerializationFailed(e.to_string()))
}

fn read_rule(value: serde_json::Value) -> ReflectResult<PlantBrushRule> {
    serde_json::from_value(value).map_err(|e| ReflectError::DeserializationFailed(e.to_string()))
}

/// Read and written as JSON, in the inspector's list and in history.
#[pulsar_type(serialize_json_with = write_rule, deserialize_json_with = read_rule)]
pub type RegisteredPlantBrushRule = PlantBrushRule;

/// The meshes the brush can put down: those of every volume's file, each once, sorted.
pub fn plant_meshes(world: &pulsar_scenedb::World) -> Vec<String> {
    let mut meshes: Vec<String> = world
        .query::<&FoliageVolume>()
        .flat_map(|(_, volume)| volume.types.iter().map(|kind| kind.mesh.clone()))
        .collect();
    meshes.sort();
    meshes.dedup();
    meshes
}

/// The rules the brush uses for `mesh`: the first volume's that has one, else the defaults.
pub fn brush_rule(world: &pulsar_scenedb::World, mesh: &str) -> PlantBrushRule {
    world
        .query::<&FoliageVolume>()
        .find_map(|(_, volume)| {
            volume
                .brush_rules
                .iter()
                .find(|rule| rule.mesh.trim() == mesh)
                .cloned()
        })
        .unwrap_or_else(|| PlantBrushRule {
            mesh: mesh.to_string(),
            ..PlantBrushRule::default()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rule_takes_defaults_for_what_data_leaves_out() {
        let rule: PlantBrushRule =
            serde_json::from_value(serde_json::json!({ "mesh": "a.mesh", "per_100_m2": 9.0 }))
                .unwrap();
        assert_eq!(
            (rule.per_100_m2, rule.scale_min, rule.random_yaw),
            (9.0, 0.8, true)
        );
    }
}
