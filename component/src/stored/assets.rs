//! What a stored layer's file names, for packaging and for the editor's References view.

use std::collections::BTreeSet;
use std::path::Path;

use helio_foliage_api::StoredFoliage;

/// The meshes of the plants in the stored foliage file at `path`, and the materials they have in
/// place of the meshes' own, as the file names them. `None` when it cannot be read.
pub fn named_assets(path: &Path) -> Option<Vec<String>> {
    let bytes = engine_fs::virtual_fs::read_file(path).ok()?;
    let layer = StoredFoliage::decode(&bytes).ok()?;
    let mut named = BTreeSet::new();
    for plant in layer.types {
        named.extend(slot_materials(&plant.materials));
        named.insert(plant.mesh);
    }
    named.retain(|asset| !asset.trim().is_empty());
    Some(named.into_iter().collect())
}

/// The material of each slot in a type's `materials`.
fn slot_materials(materials: &str) -> Vec<String> {
    #[derive(serde::Deserialize)]
    struct Overrides {
        #[serde(default)]
        slots: Vec<Slot>,
    }
    #[derive(serde::Deserialize)]
    struct Slot {
        #[serde(default)]
        material_asset: String,
    }
    serde_json::from_str::<Overrides>(materials).map_or_else(
        |_| Vec::new(),
        |all| {
            all.slots
                .into_iter()
                .map(|slot| slot.material_asset)
                .collect()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_foliage_api::StoredType;

    #[test]
    fn a_layer_names_its_plants_meshes_and_materials() {
        let plant = |mesh: &str, materials: &str| StoredType {
            mesh: mesh.into(),
            materials: materials.into(),
            ..StoredType::default()
        };
        let bark =
            r#"{"slots":[{"name":"bark","material_asset":"trees/bark.material"},{"name":"leaf"}]}"#;
        let layer = StoredFoliage {
            cell_edge: 16.0,
            types: vec![
                plant("trees/oak.mesh", bark),
                plant("trees/oak.mesh", ""),
                plant("plants/fern.mesh", "{\"slots\":[]}"),
            ],
            ..StoredFoliage::default()
        };
        let dir = std::env::temp_dir().join(format!("foliage_named_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("wood.foliage");
        std::fs::write(&file, layer.encode()).unwrap();
        let named = named_assets(&file);
        std::fs::write(&file, b"no foliage").unwrap();
        let damaged = named_assets(&file);
        std::fs::remove_dir_all(&dir).unwrap();
        let expected = ["plants/fern.mesh", "trees/bark.material", "trees/oak.mesh"];
        assert_eq!(named.unwrap(), expected);
        assert_eq!(damaged, None);
    }
}
