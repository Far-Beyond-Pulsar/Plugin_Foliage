//! Moving a level's plants into stored foliage layers.
//!
//! A level that placed every plant as an object (a mesh component on an
//! otherwise empty object) is rewritten: those objects are removed and their
//! placements go to stored layers, one per plant category (trees, shrubs,
//! ground cover, ...), each its own [`StoredFoliage`] file and its own
//! `FoliageVolume` object, so a category has its own settings. The
//! level keeps everything else (terrain, rivers, rocks, lights, whatever is
//! not a plant).
//!
//! What is a plant, and which category it belongs to, is [`PlantRules`]: mesh
//! path fragments per category, paths that never are plants, and a size rule
//! for meshes a level flags as streamed plants that no path rule names.

use glam::{EulerRot, Quat, Vec3};
use helio_foliage_api::{
    DEFAULT_CELL_EDGE, MAX_CELLS_PER_LAYER, MAX_LAYERS, PlacedInstance, StoredFoliage, StoredType,
};
use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Value, value::RawValue};
use std::collections::{BTreeMap, HashMap, HashSet};

/// What the level's `StaticMeshComponent` class is called.
const MESH_CLASS: &str = "StaticMeshComponent";

/// One category of plant: it becomes one stored layer.
#[derive(Clone, Debug, Deserialize)]
pub struct PlantCategory {
    /// Names the layer (`trees`), its file (`<level>_trees.foliage`) and its object.
    pub name: String,
    /// A mesh path (lower case, `/` separated) that contains any of these belongs to the category.
    pub path_contains: Vec<String>,
}

/// Which level objects are plants, and of which category. The default covers the `assets/fab` and
/// `assets/forest_demo` plant folders; a rules file (JSON of this shape, missing fields default)
/// replaces it.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct PlantRules {
    /// In order: the first category whose fragment the mesh path contains takes the mesh.
    pub categories: Vec<PlantCategory>,
    /// A mesh path containing any of these is never a plant (terrain, ground, rivers, rocks).
    pub never: Vec<String>,
    /// A mesh no category names, flagged by its level as a streamed plant (`virtual_geometry` and
    /// `impostor` on), takes the category of its height: `(largest height in metres, category)`,
    /// ascending; taller than every tier takes the last. A category named here must exist.
    pub by_height: Vec<(f32, String)>,
}

impl Default for PlantRules {
    fn default() -> Self {
        let category = |name: &str, fragments: &[&str]| PlantCategory {
            name: name.to_string(),
            path_contains: fragments.iter().map(|f| f.to_string()).collect(),
        };
        Self {
            categories: vec![
                category("trees", &["/trees/", "/tree_"]),
                category("shrubs", &["/shrub", "/bush"]),
                category(
                    "ground_cover",
                    &[
                        "/fern", "/grass", "/flower", "/plant", "/weed", "/moss", "/clover",
                    ],
                ),
            ],
            never: [
                "/ground/", "/terrain", "/river", "/rock", "/stone", "/cliff", "/far/", "/water",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
            by_height: vec![
                (1.5, "ground_cover".into()),
                (5.0, "shrubs".into()),
                (1.0e9, "trees".into()),
            ],
        }
    }
}

impl PlantRules {
    /// The category index of a mesh, `None` for what is not a plant. `flagged`: the level marks the
    /// mesh as a streamed plant. `height` is asked only when the size rule decides.
    fn classify(
        &self,
        mesh: &str,
        flagged: bool,
        height: &mut dyn FnMut(&str) -> f32,
    ) -> Option<usize> {
        let path = mesh.to_lowercase().replace('\\', "/");
        if self.never.iter().any(|n| path.contains(n.as_str())) {
            return None;
        }
        if let Some(i) = self
            .categories
            .iter()
            .position(|c| c.path_contains.iter().any(|f| path.contains(f.as_str())))
        {
            return Some(i);
        }
        if !flagged {
            return None;
        }
        let h = height(mesh);
        let tier = self
            .by_height
            .iter()
            .find(|(max, _)| h <= *max)
            .or(self.by_height.last())?;
        self.categories.iter().position(|c| c.name == tier.1)
    }
}

/// One stored layer made by [`extract`].
pub struct ExtractedLayer {
    /// The category's name.
    pub category: String,
    pub stored: StoredFoliage,
    /// Objects moved into the layer.
    pub moved: usize,
}

/// The outcome of [`extract`]: the layers in the rules' category order, empty ones left out.
pub struct Extracted {
    pub layers: Vec<ExtractedLayer>,
    /// Objects moved in all.
    pub moved: usize,
}

/// Size of a plant at scale 1 from its mesh asset: (radius, height), metres.
pub type TypeSize<'a> = &'a dyn Fn(&str) -> (f32, f32);

/// (radius, height) of a glTF's meshes at scale 1, metres: from the `POSITION` accessors' bounds (the
/// other accessors, normals and the like, carry no bounds or unrelated ones). The radius is the widest
/// distance of the bounds from the vertical axis through the origin, the height the top above it; `None`
/// when the file names no positions with bounds or the mesh has no height. A mesh that hangs from its
/// origin (more of it below than above) gets the radius of the sphere that holds it below too: a
/// type's sphere is centred half its height up.
pub fn gltf_size(json: &Value) -> Option<(f32, f32)> {
    let accessors = json["accessors"].as_array()?;
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    let mut any = false;
    for mesh in json["meshes"].as_array()? {
        for primitive in mesh["primitives"].as_array()? {
            let Some(accessor) = primitive["attributes"]["POSITION"]
                .as_u64()
                .and_then(|i| accessors.get(i as usize))
            else {
                continue;
            };
            let (Some(min), Some(max)) = (accessor["min"].as_array(), accessor["max"].as_array())
            else {
                continue;
            };
            for i in 0..3 {
                lo[i] = lo[i].min(min.get(i)?.as_f64()? as f32);
                hi[i] = hi[i].max(max.get(i)?.as_f64()? as f32);
            }
            any = true;
        }
    }
    if !any {
        return None;
    }
    size_of_bounds(lo, hi)
}

/// (radius, height) of a plant mesh whose local bounds are `lo` to `hi`, as a stored type holds
/// them; `None` for a mesh with no height. The radius is the widest distance of the bounds from
/// the vertical axis through the origin, the height the top above it. A mesh that hangs from its
/// origin gets the radius of the sphere that holds it below too: a type's sphere is centred half
/// its height up.
pub fn size_of_bounds(lo: [f32; 3], hi: [f32; 3]) -> Option<(f32, f32)> {
    let wide = lo[0]
        .abs()
        .max(hi[0].abs())
        .max(lo[2].abs())
        .max(hi[2].abs());
    let height = hi[1].max(0.0);
    let radius = if -lo[1] > height {
        wide.max(height * 0.5 - lo[1])
    } else {
        wide
    };
    (hi[1] > lo[1]).then_some((radius, height))
}

/// (radius, height) of the mesh `mesh` (project-relative) from the glTF beside it (`<mesh>.gltf`,
/// else `<folder>.gltf`); a placeholder of 8 m by 16 m, with a warning, when there is none.
pub fn mesh_size(root: &std::path::Path, mesh: &str) -> (f32, f32) {
    let read = |path: std::path::PathBuf| {
        gltf_size(&serde_json::from_slice(&engine_fs::virtual_fs::read_file(&path).ok()?).ok()?)
    };
    let path = root.join(mesh);
    read(path.with_extension("gltf"))
        .or_else(|| {
            let folder = path.parent()?;
            read(folder.join(folder.file_name()?).with_extension("gltf"))
        })
        .unwrap_or_else(|| {
            tracing::warn!(
                "no glTF size for {}: placeholder 8 m radius, 16 m height",
                path.display()
            );
            (8.0, 16.0)
        })
}

/// Writes each layer to a new file beside `level` (`<level>_<category>.foliage`, numbered where
/// that exists) and returns `(category, file)`, the file relative to the project `root` when it is
/// inside it. A file that already exists is never written over; on an error the files written
/// before it stay.
pub fn write_layers(
    root: &std::path::Path,
    level: &std::path::Path,
    layers: &[ExtractedLayer],
) -> Result<Vec<(String, String)>, String> {
    if !engine_fs::sync_status::store().owns_files() {
        return Err("another machine writes this shared project's files".into());
    }
    let folder = level.parent().ok_or("the level has no folder")?;
    let stem = level
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or("the level has no name")?;
    let mut written = Vec::new();
    for layer in layers {
        let mut path = folder.join(format!("{stem}_{}.foliage", layer.category));
        let mut number = 2;
        while engine_fs::virtual_fs::exists(&path)
            .map_err(|error| format!("looking for '{}': {error}", path.display()))?
        {
            path = folder.join(format!("{stem}_{}_{number}.foliage", layer.category));
            number += 1;
        }
        crate::stored::save(&path.to_string_lossy(), &layer.stored)?;
        let named = path.strip_prefix(root).unwrap_or(&path);
        written.push((
            layer.category.clone(),
            named.to_string_lossy().replace('\\', "/"),
        ));
    }
    Ok(written)
}

/// A layer's cells must fit what the cull visits ([`MAX_CELLS_PER_LAYER`]): the cell edge doubles
/// until they do.
fn build_fitting(
    mut edge: f32,
    types: Vec<StoredType>,
    placed: &[PlacedInstance],
) -> StoredFoliage {
    loop {
        let layer = StoredFoliage::build(edge, types.clone(), placed.iter().copied());
        if layer.cells.len() as u32 <= MAX_CELLS_PER_LAYER {
            return layer;
        }
        edge *= 2.0;
    }
}

/// A level as [`extract`] and [`add_layer`] read and change it: a JSON value (small levels), or a
/// [`RawLevel`] (levels with millions of objects, which a JSON value holds in tens of GB).
pub trait LevelDoc {
    /// Every object with its components array, in file order.
    fn for_each_object(&self, f: &mut dyn FnMut(&Value, Option<&Value>));
    /// Drops the objects of these ids and their components.
    fn remove_objects(&mut self, ids: &HashSet<String>);
    /// The highest `object_<n>` number in use (0 when none).
    fn highest_object_number(&self) -> u64;
    /// Appends an object and its components.
    fn push_object(&mut self, id: &str, object: Value, components: Value);
    /// Calls `f` on every component record that may name an old foliage class.
    fn for_each_foliage_record(&mut self, f: &mut dyn FnMut(&mut Value));
}

fn object_number(id: &str) -> Option<u64> {
    id.strip_prefix("object_").and_then(|n| n.parse().ok())
}

impl LevelDoc for Value {
    fn for_each_object(&self, f: &mut dyn FnMut(&Value, Option<&Value>)) {
        let components = self.get("components");
        for object in self
            .get("objects")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let own = object
                .get("id")
                .and_then(Value::as_str)
                .and_then(|id| components?.get(id));
            f(object, own);
        }
    }

    fn remove_objects(&mut self, ids: &HashSet<String>) {
        if let Some(objects) = self.get_mut("objects").and_then(Value::as_array_mut) {
            objects.retain(|o| {
                !o.get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| ids.contains(id))
            });
        }
        if let Some(map) = self.get_mut("components").and_then(Value::as_object_mut) {
            map.retain(|id, _| !ids.contains(id.as_str()));
        }
    }

    fn highest_object_number(&self) -> u64 {
        let objects = self.get("objects").and_then(Value::as_array);
        objects
            .into_iter()
            .flatten()
            .filter_map(|o| o.get("id").and_then(Value::as_str).and_then(object_number))
            .max()
            .unwrap_or(0)
    }

    fn push_object(&mut self, id: &str, object: Value, components: Value) {
        if let Some(objects) = self.get_mut("objects").and_then(Value::as_array_mut) {
            objects.push(object);
        }
        if self.get("components").is_none() {
            self["components"] = serde_json::json!({});
        }
        if let Some(map) = self.get_mut("components").and_then(Value::as_object_mut) {
            map.insert(id.to_string(), components);
        }
    }

    fn for_each_foliage_record(&mut self, f: &mut dyn FnMut(&mut Value)) {
        let map = self.get_mut("components").and_then(Value::as_object_mut);
        for (_, records) in map.into_iter().flatten() {
            records
                .as_array_mut()
                .into_iter()
                .flatten()
                .for_each(&mut *f);
        }
    }
}

/// A level whose objects and components stay JSON text, parsed one at a time: about the size of the
/// file in memory (a JSON value of a 4-million-object level is ten times that). Read with
/// `serde_json::from_reader`, written with `serde_json::to_writer`; every other top-level field
/// is kept as a value.
#[derive(Default)]
pub struct RawLevel {
    rest: serde_json::Map<String, Value>,
    objects: Vec<Box<RawValue>>,
    components: BTreeMap<String, Box<RawValue>>,
}

impl<'de> Deserialize<'de> for RawLevel {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Reader;
        impl<'de> Visitor<'de> for Reader {
            type Value = RawLevel;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a level object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<RawLevel, A::Error> {
                let mut level = RawLevel::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "objects" => level.objects = map.next_value()?,
                        "components" => level.components = map.next_value()?,
                        _ => {
                            level.rest.insert(key, map.next_value()?);
                        }
                    }
                }
                Ok(level)
            }
        }
        deserializer.deserialize_map(Reader)
    }
}

impl Serialize for RawLevel {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        for (key, value) in &self.rest {
            map.serialize_entry(key, value)?;
        }
        map.serialize_entry("objects", &self.objects)?;
        map.serialize_entry("components", &self.components)?;
        map.end()
    }
}

/// Just the id of an object, for a pass that needs nothing else.
#[derive(Deserialize)]
struct IdOnly {
    id: String,
}

impl LevelDoc for RawLevel {
    fn for_each_object(&self, f: &mut dyn FnMut(&Value, Option<&Value>)) {
        for raw in &self.objects {
            let Ok(object) = serde_json::from_str::<Value>(raw.get()) else {
                continue;
            };
            let components = object
                .get("id")
                .and_then(Value::as_str)
                .and_then(|id| self.components.get(id))
                .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok());
            f(&object, components.as_ref());
        }
    }

    fn remove_objects(&mut self, ids: &HashSet<String>) {
        self.objects.retain(|raw| {
            !serde_json::from_str::<IdOnly>(raw.get()).is_ok_and(|o| ids.contains(&o.id))
        });
        self.components.retain(|id, _| !ids.contains(id));
    }

    fn highest_object_number(&self) -> u64 {
        self.objects
            .iter()
            .filter_map(|raw| serde_json::from_str::<IdOnly>(raw.get()).ok())
            .filter_map(|o| object_number(&o.id))
            .max()
            .unwrap_or(0)
    }

    fn push_object(&mut self, id: &str, object: Value, components: Value) {
        let raw = |value: Value| RawValue::from_string(value.to_string()).expect("a value is JSON");
        self.objects.push(raw(object));
        self.components.insert(id.to_string(), raw(components));
    }

    fn for_each_foliage_record(&mut self, f: &mut dyn FnMut(&mut Value)) {
        for raw in self.components.values_mut() {
            // Both old class names hold this; the others stay unparsed text.
            if !raw.get().contains("FoliageComponent") {
                continue;
            }
            let Ok(mut records) = serde_json::from_str::<Value>(raw.get()) else {
                continue;
            };
            records
                .as_array_mut()
                .into_iter()
                .flatten()
                .for_each(&mut *f);
            *raw = RawValue::from_string(records.to_string()).expect("a value is JSON");
        }
    }
}

/// What one category collects.
#[derive(Default)]
struct Collected {
    kinds: HashMap<(String, String), u16>,
    types: Vec<StoredType>,
    placed: Vec<PlacedInstance>,
}

/// Moves the plant objects of `level` into stored layers, one per category of `rules`.
///
/// A plant object is one with no parent and no children, no props, that is visible, and has exactly
/// one component: an enabled mesh that is not ground cover of the foliage placement
/// (`foliage_ground`) and that the rules call a plant. The level value loses those objects and
/// their components.
pub fn extract(
    level: &mut impl LevelDoc,
    rules: &PlantRules,
    cell_edge: Option<f32>,
    size: TypeSize,
) -> Extracted {
    assert!(
        rules.categories.len() as u32 <= MAX_LAYERS,
        "at most {MAX_LAYERS} layers (categories)"
    );
    let edge = cell_edge.unwrap_or(DEFAULT_CELL_EDGE);
    let mut collected: Vec<Collected> = rules
        .categories
        .iter()
        .map(|_| Collected::default())
        .collect();
    let mut taken: Vec<String> = Vec::new();
    let mut heights: HashMap<String, f32> = HashMap::new();
    let mut height = |mesh: &str| {
        *heights
            .entry(mesh.to_string())
            .or_insert_with(|| size(mesh).1)
    };

    level.for_each_object(&mut |object, components| {
        let Some(id) = object.get("id").and_then(Value::as_str) else {
            return;
        };
        let plain = object.get("parent").map_or(true, Value::is_null)
            && object
                .get("children")
                .and_then(Value::as_array)
                .map_or(true, Vec::is_empty)
            && object
                .get("props")
                .and_then(Value::as_object)
                .map_or(true, |p| p.is_empty())
            && object.get("visible").and_then(Value::as_bool) != Some(false);
        if !plain {
            return;
        }
        let Some([component]) = components.and_then(Value::as_array).map(Vec::as_slice) else {
            return;
        };
        if component.get("class_name").and_then(Value::as_str) != Some(MESH_CLASS)
            || component.get("enabled").and_then(Value::as_bool) == Some(false)
        {
            return;
        }
        let data = &component["data"];
        if data["foliage_ground"].as_bool() == Some(true) {
            return;
        }
        let Some(mesh) = data["mesh_asset"].as_str() else {
            return;
        };
        let flagged = data["virtual_geometry"].as_bool() == Some(true)
            && data["impostor"].as_bool() == Some(true);
        let Some(category) = rules.classify(mesh, flagged, &mut height) else {
            return;
        };
        let layer = &mut collected[category];
        let materials = data
            .get("material_slots")
            .map(Value::to_string)
            .unwrap_or_default();
        let kind = match layer.kinds.get(&(mesh.to_string(), materials.clone())) {
            Some(kind) => *kind,
            None => {
                let (radius, height) = size(mesh);
                layer.types.push(StoredType {
                    mesh: mesh.to_string(),
                    materials: materials.clone(),
                    radius,
                    height,
                });
                let kind = (layer.types.len() - 1) as u16;
                layer.kinds.insert((mesh.to_string(), materials), kind);
                kind
            }
        };
        let transform = &object["transform"];
        let triple = |key: &str, fill: f64| -> [f64; 3] {
            let mut out = [fill; 3];
            if let Some(a) = transform.get(key).and_then(Value::as_array) {
                for (slot, v) in out.iter_mut().zip(a) {
                    *slot = v.as_f64().unwrap_or(fill);
                }
            }
            out
        };
        let position = triple("position", 0.0);
        let rotation = triple("rotation", 0.0);
        let scale = triple("scale", 1.0);
        // The level's own order of the three turns (`pulsar_scene_model::hierarchy_transform`).
        let [pitch, yaw, roll] = rotation.map(|degrees| (degrees as f32).to_radians());
        let turn = Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll);
        layer.placed.push(PlacedInstance {
            variant: (layer.placed.len() & 0xffff) as u16,
            ..PlacedInstance::new(
                kind,
                position,
                turn,
                Vec3::from_array(scale.map(|s| s as f32)),
            )
        });
        taken.push(id.to_string());
    });
    let gone: HashSet<String> = taken.iter().cloned().collect();
    level.remove_objects(&gone);
    let moved = taken.len();
    let layers = rules
        .categories
        .iter()
        .zip(collected)
        .filter(|(_, c)| !c.placed.is_empty())
        .map(|(category, c)| ExtractedLayer {
            category: category.name.clone(),
            moved: c.placed.len(),
            stored: build_fitting(edge, c.types, &c.placed),
        })
        .collect();
    Extracted { layers, moved }
}

/// Appends the object that makes a level read a stored file: one empty object named for its
/// `category` with a `FoliageVolume` naming `file` (project-relative), impostors only
/// (`virtual_geometry` off, written explicitly). Returns the new object's id. A level converted by
/// [`extract`] is not self-contained without one per layer.
pub fn add_layer(level: &mut impl LevelDoc, category: &str, file: &str) -> String {
    let next = level.highest_object_number() + 1;
    let id = format!("object_{next}");
    let name = format!("Stored foliage: {category}");
    let object = serde_json::json!({
        "id": id, "name": name, "object_type": "Empty",
        "transform": {"position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]},
        "visible": true, "locked": false, "parent": null, "children": [],
        "scene_path": name, "props": {}
    });
    let component = serde_json::json!([{
        "class_name": crate::stored::FOLIAGE_VOLUME_CLASS_NAME, "enabled": true,
        "data": {"file": file, "enabled": true, "virtual_geometry": false}
    }]);
    level.push_object(&id, object, component);
    id
}

/// The classes `FoliageVolume` replaced. A level keeps their records, and nothing draws them.
const OLD_STORED_CLASS: &str = "StoredFoliageComponent";
const OLD_PROCEDURAL_CLASS: &str = "FoliageComponent";

/// Rewrites the records of the replaced classes as `FoliageVolume` records and returns how many.
/// A stored layer keeps its data. A procedural component becomes a volume without a file and with
/// one plant type holding its settings.
pub fn upgrade_old_records(level: &mut impl LevelDoc) -> usize {
    let mut upgraded = 0;
    level.for_each_foliage_record(&mut |record| {
        match record.get("class_name").and_then(Value::as_str) {
            Some(OLD_STORED_CLASS) => {}
            Some(OLD_PROCEDURAL_CLASS) => {
                let data = procedural_volume(&record["data"]);
                record["data"] = data;
            }
            _ => return,
        }
        record["class_name"] = crate::stored::FOLIAGE_VOLUME_CLASS_NAME.into();
        upgraded += 1;
    });
    upgraded
}

/// The volume data that draws what a `FoliageComponent`'s data drew.
fn procedural_volume(old: &Value) -> Value {
    let block = old["general"]["kind"].as_str() == Some("Block");
    let kind = if block {
        crate::BLOCKS_PLANT_KIND
    } else {
        crate::BLADES_PLANT_KIND
    };
    // The old record's values over a default type, so that a field it left out keeps a value.
    let mut plant =
        serde_json::to_value(crate::PlantType::default()).expect("a plant type is JSON");
    plant["kind"] = kind.into();
    for group in [
        "general",
        "placement",
        "tufts",
        "wind",
        "interaction",
        "rendering",
    ] {
        if let (Some(into), Some(values)) = (plant[group].as_object_mut(), old[group].as_object()) {
            for (name, value) in values {
                if into.contains_key(name) || name == "grows_on" {
                    into.insert(name.clone(), value.clone());
                }
            }
        }
    }
    serde_json::json!({"file": "", "enabled": true, "virtual_geometry": false, "plants": [plant]})
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3;
    use serde_json::json;

    /// A plant object: a mesh on an otherwise empty object at (x, 1, 5), scale 0.5.
    fn plant(id: &str, mesh: &str, x: f64, flagged: bool) -> (Value, Value) {
        (
            json!({"id": id, "name": "t", "transform": {"position": [x, 1.0, 5.0], "rotation": [1.0, 90.0, -2.0], "scale": [0.5, 0.5, 0.5]},
                   "parent": null, "children": [], "props": {}, "visible": true}),
            json!([{"class_name": "StaticMeshComponent", "enabled": true,
                    "data": {"mesh_asset": mesh, "virtual_geometry": flagged, "impostor": flagged, "material_slots": {"slots": []}}}]),
        )
    }

    fn level_of(meshes: &[(&str, bool)]) -> Value {
        let mut objects =
            vec![json!({"id": "ground", "parent": null, "children": [], "props": {}})];
        let mut components = serde_json::Map::new();
        for (i, (mesh, flagged)) in meshes.iter().enumerate() {
            let (o, c) = plant(&format!("t{i}"), mesh, 10.0 * i as f64, *flagged);
            objects.push(o);
            components.insert(format!("t{i}"), c);
        }
        json!({"objects": objects, "components": components})
    }

    #[test]
    fn plants_go_to_their_category_and_the_rest_stays() {
        let mut level = level_of(&[
            ("assets/fab/trees/beech/beech.mesh", false),
            ("assets/fab/trees/hazel/hazel.mesh", true),
            ("assets/ph/shrub_02/shrub_02_Plane.mesh", false),
            ("assets/ph/fern_02/fern_02_Plane.mesh", false),
            ("assets/ph/fern_02/fern_02_Plane.mesh", false),
            ("assets/fab/ground/terrain.mesh", true),
            ("assets/fab/rocks/boulder.mesh", true),
            ("assets/fab/river/river_0.mesh", false),
            ("assets/props/crate.mesh", false),
        ]);
        let out = extract(&mut level, &PlantRules::default(), None, &|_| (3.0, 9.0));
        let by_name: Vec<(&str, usize, usize)> = out
            .layers
            .iter()
            .map(|l| (l.category.as_str(), l.moved, l.stored.types.len()))
            .collect();
        assert_eq!(
            by_name,
            [("trees", 2, 2), ("shrubs", 1, 1), ("ground_cover", 2, 1)],
            "two ferns share a type"
        );
        assert_eq!(out.moved, 5);
        // The ground object, the terrain, the rocks, the river and the crate stay.
        assert_eq!(level["objects"].as_array().unwrap().len(), 5);
        assert_eq!(level["components"].as_object().unwrap().len(), 4);
        for layer in &out.layers {
            let p: Vec<_> = layer.stored.iter_placed().collect();
            // The pose the level gives an object of those angles.
            let turn = Mat3::from_rotation_y(90f32.to_radians())
                * Mat3::from_rotation_x(1f32.to_radians())
                * Mat3::from_rotation_z(-2f32.to_radians());
            assert!(p.iter().all(|p| (p.matrix() * 2.0).abs_diff_eq(turn, 0.004)
                && (p.position[1] - 1.0).abs() < 0.01));
        }
    }

    /// An object that hangs upside down, is stretched and mirrored keeps all of it.
    #[test]
    fn a_plant_keeps_its_whole_transform() {
        let mut level = level_of(&[("assets/fab/trees/a/a.mesh", true)]);
        level["objects"][1]["transform"]["rotation"] = json!([170.0, 40.0, -75.0]);
        level["objects"][1]["transform"]["scale"] = json!([-1.0, 2.0, 0.5]);
        let out = extract(&mut level, &PlantRules::default(), None, &|_| (3.0, 9.0));
        let kept = out.layers[0].stored.iter_placed().next().unwrap();
        let want = Mat3::from_rotation_y(40f32.to_radians())
            * Mat3::from_rotation_x(170f32.to_radians())
            * Mat3::from_rotation_z(-75f32.to_radians())
            * Mat3::from_diagonal(Vec3::new(-1.0, 2.0, 0.5));
        assert!(
            kept.matrix().abs_diff_eq(want, 1e-3),
            "{} {want}",
            kept.matrix()
        );
    }

    #[test]
    fn an_unnamed_flagged_mesh_takes_its_height_and_an_unflagged_one_stays() {
        let rules = PlantRules::default();
        for (height, expected) in [(0.8, "ground_cover"), (3.0, "shrubs"), (20.0, "trees")] {
            let mut level = level_of(&[("assets/misc/thing.mesh", true)]);
            let out = extract(&mut level, &rules, None, &|_| (1.0, height));
            assert_eq!(out.layers[0].category, expected, "height {height}");
        }
        let mut level = level_of(&[("assets/misc/thing.mesh", false)]);
        assert_eq!(extract(&mut level, &rules, None, &|_| (1.0, 1.0)).moved, 0);
    }

    #[test]
    fn what_is_not_plain_or_is_foliage_ground_stays() {
        let mut level = level_of(&[
            ("assets/fab/trees/a/a.mesh", true),
            ("assets/fab/trees/b/b.mesh", true),
            ("assets/fab/trees/c/c.mesh", true),
            ("assets/fab/trees/d/d.mesh", true),
        ]);
        level["objects"][2]["parent"] = json!("t0");
        level["objects"][3]["visible"] = json!(false);
        level["components"]["t3"][0]["data"]["foliage_ground"] = json!(true);
        let out = extract(&mut level, &PlantRules::default(), None, &|_| (3.0, 9.0));
        assert_eq!(
            out.moved, 1,
            "a parented, an invisible and a foliage_ground object stay"
        );
    }

    #[test]
    fn the_same_level_gives_the_same_bytes() {
        let meshes: Vec<(String, bool)> = (0..300)
            .map(|i| {
                (
                    [
                        "assets/fab/trees/a/a.mesh",
                        "assets/ph/fern_02/f.mesh",
                        "assets/ph/shrub_02/s.mesh",
                    ][i % 3]
                        .to_string(),
                    i % 2 == 0,
                )
            })
            .collect();
        let refs: Vec<(&str, bool)> = meshes.iter().map(|(m, f)| (m.as_str(), *f)).collect();
        let (mut a, mut b) = (level_of(&refs), level_of(&refs));
        let (x, y) = (
            extract(&mut a, &PlantRules::default(), None, &|_| (3.0, 9.0)),
            extract(&mut b, &PlantRules::default(), None, &|_| (3.0, 9.0)),
        );
        assert_eq!(x.layers.len(), 3);
        for (l, r) in x.layers.iter().zip(&y.layers) {
            assert_eq!(l.stored.encode(), r.stored.encode());
        }
        assert_eq!(x.layers.iter().map(|l| l.moved).sum::<usize>(), 300);
        assert_eq!(a, b);
    }

    #[test]
    fn a_layer_with_too_many_cells_gets_larger_cells() {
        const COUNT: usize = MAX_CELLS_PER_LAYER as usize + 1000;
        let placed: Vec<PlacedInstance> = (0..COUNT)
            .map(|i| PlacedInstance::upright(0, [i as f64 * 1.5, 1.0, 0.5], 0.0, 1.0))
            .collect();
        let types = vec![StoredType {
            mesh: "a.mesh".into(),
            materials: String::new(),
            radius: 1.0,
            height: 2.0,
        }];
        let layer = build_fitting(1.0, types, &placed);
        assert!(layer.cells.len() as u32 <= MAX_CELLS_PER_LAYER && layer.cell_edge > 1.0);
        assert_eq!(layer.instances.len(), COUNT, "no plant lost");
    }

    #[test]
    fn rules_read_from_json_and_fall_back_to_the_defaults() {
        let rules: PlantRules = serde_json::from_str(
            r#"{"categories": [{"name": "palms", "path_contains": ["/palm"]}], "by_height": []}"#,
        )
        .unwrap();
        assert_eq!(rules.categories.len(), 1);
        assert_eq!(
            rules.never,
            PlantRules::default().never,
            "missing fields keep the defaults"
        );
        let mut level = level_of(&[
            ("assets/x/palm_a.mesh", false),
            ("assets/fab/trees/a/a.mesh", true),
        ]);
        assert_eq!(
            extract(&mut level, &rules, None, &|_| (3.0, 9.0)).moved,
            1,
            "only the palm; no height tier names a category"
        );
        assert!(PlantRules::default().by_height.iter().all(|(_, n)| {
            PlantRules::default()
                .categories
                .iter()
                .any(|c| &c.name == n)
        }));
    }

    #[test]
    fn a_raw_level_gives_the_same_layers_and_the_same_level_as_a_value() {
        let meshes: Vec<(String, bool)> = (0..60)
            .map(|i| {
                (
                    [
                        "assets/fab/trees/a/a.mesh",
                        "assets/ph/fern_02/f.mesh",
                        "assets/fab/ground/terrain.mesh",
                        "assets/ph/shrub_02/s.mesh",
                    ][i % 4]
                        .to_string(),
                    i % 2 == 0,
                )
            })
            .collect();
        let refs: Vec<(&str, bool)> = meshes.iter().map(|(m, f)| (m.as_str(), *f)).collect();
        let mut value = level_of(&refs);
        value["version"] = json!("2.2");
        let mut raw: RawLevel = serde_json::from_str(&value.to_string()).unwrap();
        let (a, b) = (
            extract(&mut value, &PlantRules::default(), None, &|_| (3.0, 9.0)),
            extract(&mut raw, &PlantRules::default(), None, &|_| (3.0, 9.0)),
        );
        assert_eq!(a.moved, b.moved);
        for (x, y) in a.layers.iter().zip(&b.layers) {
            assert_eq!(
                (&x.category, x.stored.encode()),
                (&y.category, y.stored.encode())
            );
        }
        assert_eq!(
            add_layer(&mut value, "trees", "f.foliage"),
            add_layer(&mut raw, "trees", "f.foliage")
        );
        // Written and read back as a value: the same level.
        let written: Value = serde_json::from_slice(&serde_json::to_vec(&raw).unwrap()).unwrap();
        assert_eq!(written, value);
    }

    #[test]
    fn records_of_the_replaced_classes_become_volumes() {
        let mut value = json!({
            "objects": [{"id": "object_1"}, {"id": "object_2"}],
            "components": {
                "object_1": [{"class_name": "StoredFoliageComponent", "enabled": true,
                              "data": {"file": "a.foliage", "enabled": true}}],
                "object_2": [
                    {"class_name": "FoliageComponent", "enabled": true, "data": {
                        "general": {"enabled": true, "density": 6, "kind": "Block"},
                        "placement": {"layer_extent": 120}}},
                    {"class_name": "LightComponent", "data": {"intensity": 2}}
                ]
            }
        });
        let mut raw: RawLevel = serde_json::from_str(&value.to_string()).unwrap();
        assert_eq!(upgrade_old_records(&mut value), 2);
        assert_eq!(upgrade_old_records(&mut raw), 2);
        assert_eq!(serde_json::to_value(&raw).unwrap(), value);
        assert_eq!(upgrade_old_records(&mut value), 0);

        let records = &value["components"];
        assert_eq!(records["object_1"][0]["class_name"], "FoliageVolume");
        assert_eq!(records["object_1"][0]["data"]["file"], "a.foliage");
        assert_eq!(records["object_2"][1]["class_name"], "LightComponent");
        let volume: crate::stored::FoliageVolume =
            serde_json::from_value(records["object_2"][0]["data"].clone()).unwrap();
        assert_eq!(volume.plants.len(), 1);
        assert_eq!(volume.plants[0].kind, "blocks");
        assert_eq!(volume.plants[0].general.density, 6.0);
        assert_eq!(volume.plants[0].placement.layer_extent, 120.0);
    }

    #[test]
    fn each_layer_is_one_object_naming_its_file() {
        let mut level = json!({"objects": [{"id": "object_7", "parent": null, "children": [], "props": {}}, {"id": "other"}],
                               "components": {"object_7": []}});
        let first = add_layer(&mut level, "trees", "scene/f_trees.foliage");
        let second = add_layer(&mut level, "shrubs", "scene/f_shrubs.foliage");
        assert_eq!((first.as_str(), second.as_str()), ("object_8", "object_9"));
        assert_eq!(level["objects"].as_array().unwrap().len(), 4);
        assert_eq!(level["objects"][3]["name"], "Stored foliage: shrubs");
        let component = &level["components"][&second][0];
        assert_eq!(component["class_name"], "FoliageVolume");
        assert_eq!(component["data"]["file"], "scene/f_shrubs.foliage");
        assert_eq!(component["data"]["virtual_geometry"], false);
        // The component decodes from exactly this data.
        let decoded: crate::stored::FoliageVolume =
            serde_json::from_value(component["data"].clone()).unwrap();
        assert_eq!(
            (
                decoded.file.as_str(),
                decoded.enabled,
                decoded.virtual_geometry
            ),
            ("scene/f_shrubs.foliage", true, false)
        );
    }

    #[test]
    fn a_plants_size_is_the_bounds_of_its_positions_not_of_its_other_accessors() {
        // A normals accessor without bounds used to make the whole read fail, and every type took the default.
        let json = serde_json::json!({
            "accessors": [
                { "type": "VEC3", "min": [-6.0, 0.0, -6.2], "max": [6.1, 23.7, 5.7] },
                { "type": "VEC3" },
                { "type": "VEC3", "min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0] },
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "NORMAL": 1 } }] }],
        });
        assert_eq!(gltf_size(&json), Some((6.2, 23.7)));
        assert_eq!(
            gltf_size(&serde_json::json!({ "accessors": [], "meshes": [] })),
            None
        );
    }
}
