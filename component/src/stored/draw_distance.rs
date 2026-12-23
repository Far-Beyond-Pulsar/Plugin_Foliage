//! How far a volume draws the plants of each kind ([`FoliageVolume::draw_distances`]).

use super::*;

use helio_component::components::reflected_list::ReflectedListItem;
use pulsar_reflection::{ReflectError, ReflectResult, pulsar_type};

/// How far a volume draws the plants of one kind.
#[engine_class(no_register, default, clone, debug, serialize, deserialize)]
pub struct PlantDrawDistance {
    /// The kind: its mesh as the foliage file names it (`assets/meshes/fern.mesh`). Empty: every
    /// kind of the volume that has no entry of its own.
    #[property]
    #[serde(default)]
    pub mesh: String,

    /// Metres from the camera where the first plants of the kind leave. From here to
    /// `draw_distance` they leave one by one. At or past `draw_distance` they all leave there.
    #[property(min = 0.0, max = 65535.0, step = 1.0)]
    #[serde(default)]
    pub fade_start: f32,

    /// Metres from the camera past which no plant of the kind is drawn, nor its shadow; 0: drawn
    /// at any distance. Whole metres.
    #[property(min = 0.0, max = 65535.0, step = 1.0)]
    #[serde(default)]
    pub draw_distance: f32,
}

impl ReflectedListItem for PlantDrawDistance {
    const CLASS_NAME: &'static str = "PlantDrawDistance";
    const NOUN: &'static str = "draw distance";

    fn title(&self, _index: usize) -> String {
        let name = self.mesh.rsplit(['/', '\\']).next().unwrap_or_default();
        let kind = if name.is_empty() {
            "Other plants"
        } else {
            name
        };
        if self.draw_distance > 0.0 {
            format!("{kind} up to {} m", self.draw_distance)
        } else {
            format!("{kind} at any distance")
        }
    }
}

fn write_distance(value: &PlantDrawDistance) -> ReflectResult<serde_json::Value> {
    serde_json::to_value(value).map_err(|e| ReflectError::SerializationFailed(e.to_string()))
}

fn read_distance(value: serde_json::Value) -> ReflectResult<PlantDrawDistance> {
    serde_json::from_value(value).map_err(|e| ReflectError::DeserializationFailed(e.to_string()))
}

/// Read and written as JSON, in the inspector's list and in history.
#[pulsar_type(serialize_json_with = write_distance, deserialize_json_with = read_distance)]
pub type RegisteredPlantDrawDistance = PlantDrawDistance;

impl FoliageVolume {
    /// Where the plants of `mesh` stop being drawn (`helio_foliage_api::pack_draw_ends`): the first entry that
    /// names the mesh, else the first that names none; 0 with neither.
    pub fn draw_ends_of(&self, mesh: &str) -> u32 {
        let entry = |name: &str| self.draw_distances.iter().find(|d| d.mesh.trim() == name);
        entry(mesh).or_else(|| entry("")).map_or(0, |d| {
            helio_foliage_api::pack_draw_ends(d.fade_start, d.draw_distance)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_foliage_api::draw_ends;

    fn volume(distances: serde_json::Value) -> FoliageVolume {
        decode(&serde_json::json!({ "file": "a.foliage", "draw_distances": distances })).unwrap()
    }

    #[test]
    fn a_volume_draws_at_any_distance_unless_a_level_says_so() {
        let silent = decode(&serde_json::json!({ "file": "a.foliage" })).unwrap();
        assert!(silent.draw_distances.is_empty());
        assert_eq!(silent.draw_ends_of("a.mesh"), 0);
        let zero = volume(serde_json::json!([{ "mesh": "a.mesh", "fade_start": 100.0 }]));
        assert_eq!(zero.draw_ends_of("a.mesh"), 0, "an entry of 0 is no limit");
    }

    #[test]
    fn a_kinds_own_entry_goes_before_the_one_for_the_others() {
        let volume = volume(serde_json::json!([
            { "draw_distance": 50.0 },
            { "mesh": "a.mesh", "fade_start": 128.0, "draw_distance": 256.0 },
            { "mesh": "a.mesh", "draw_distance": 9.0 },
            { "mesh": "b.mesh" },
        ]));
        assert_eq!(
            draw_ends(volume.draw_ends_of("a.mesh")),
            Some([128.0, 256.0])
        );
        assert_eq!(
            draw_ends(volume.draw_ends_of("b.mesh")),
            None,
            "its own entry has no limit"
        );
        assert_eq!(draw_ends(volume.draw_ends_of("c.mesh")), Some([0.0, 50.0]));
    }
}
