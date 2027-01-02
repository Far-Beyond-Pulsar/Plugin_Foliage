//! What a stored layer's file names, for packaging and for the editor's References view.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::collections::BTreeSet;
use std::path::Path;

use helio_foliage_api::StoredFoliage;
use serde_json::{Value, json};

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

/// Each kind of plant that the volume with the saved `data` draws, as the static mesh that would
/// draw it alone (the saved form of its component): the mesh, the materials it has in the volume's
/// file, and an impostor. A plant far away is drawn from the impostor of exactly these.
pub fn plants_as_meshes(project: &Path, data: &Value) -> Result<Vec<Value>, String> {
    let file = data.get("file").and_then(Value::as_str).unwrap_or_default();
    let path = super::source_path(&project.to_string_lossy(), file);
    // A missing file is the cook's unresolved asset to report.
    if file.trim().is_empty() || !engine_fs::virtual_fs::is_file(Path::new(&path)) {
        return Ok(Vec::new());
    }
    let bytes = engine_fs::virtual_fs::read_file(Path::new(&path))
        .map_err(|error| format!("{file}: {error}"))?;
    let layer = StoredFoliage::decode(&bytes).map_err(|error| format!("{file}: {error}"))?;
    let kinds: BTreeSet<_> = layer
        .types
        .into_iter()
        .filter(|plant| !plant.mesh.trim().is_empty())
        .map(|plant| (plant.mesh, plant.materials))
        .collect();
    let mesh = |(mesh, materials): (String, String)| {
        let mut data = json!({ "mesh_asset": mesh, "impostor": true });
        if !matches!(materials.trim(), "" | "null") {
            data["material_slots"] = serde_json::from_str(&materials)
                .map_err(|error| format!("{file}: the materials of {mesh}: {error}"))?;
        }
        Ok(data)
    };
    kinds.into_iter().map(mesh).collect()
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
        let volume = json!({ "file": "wood.foliage", "enabled": true });
        let plants = plants_as_meshes(&dir, &volume);
        let lost = plants_as_meshes(&dir, &json!({ "file": "gone.foliage" }));
        std::fs::write(&file, b"no foliage").unwrap();
        let damaged = named_assets(&file);
        let unread = plants_as_meshes(&dir, &volume);
        std::fs::remove_dir_all(&dir).unwrap();
        let expected = ["plants/fern.mesh", "trees/bark.material", "trees/oak.mesh"];
        assert_eq!(named.unwrap(), expected);
        assert_eq!(damaged, None);
        let slots: Value = serde_json::from_str(bark).unwrap();
        assert_eq!(
            plants.unwrap(),
            [
                json!({ "mesh_asset": "plants/fern.mesh", "impostor": true, "material_slots": { "slots": [] } }),
                json!({ "mesh_asset": "trees/oak.mesh", "impostor": true }),
                json!({ "mesh_asset": "trees/oak.mesh", "impostor": true, "material_slots": slots }),
            ]
        );
        assert_eq!(lost.unwrap(), Vec::<Value>::new());
        assert!(unread.unwrap_err().contains("wood.foliage"));
    }
}
