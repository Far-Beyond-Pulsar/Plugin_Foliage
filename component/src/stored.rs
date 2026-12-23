//! A stored foliage layer in a level: the component that names the file, the
//! asset kind that decodes it on a SceneDB worker, and the binding that hands
//! the decoded layer to the component.
//!
//! The file is `helio_foliage_api::stored`'s format, beside the level (or
//! anywhere in the project). Decoding is the worker's job; the frame thread
//! only takes the finished `Arc` ([`bind`] runs during `World::pump_assets`),
//! so a level's trees never cost a frame.

use engine_class_derive::{engine_class, world_component};
use helio_foliage_api::{StoredTypeGeometry, StoredTypeGpu, LAYER_VIRTUAL_GEOMETRY, StoredCell, StoredError, StoredFoliage, StoredInstance, StoredType};
use pulsar_scenedb::{AssetId, AssetPayload, AssetView};
use std::sync::Arc;

/// The class name level files use.
pub const STORED_FOLIAGE_CLASS_NAME: &str = "StoredFoliageComponent";
/// The SceneDB asset kind of a stored foliage file.
pub const STORED_FOLIAGE_ASSET_KIND: &str = "pulsar.foliage.stored";

/// Which loaded file a component's `instances` and `cells` hold: the content id
/// SceneDB interns their GPU copy under (zero until the file is bound).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StoredLayerKey(pub u128);

/// Plants stored one by one in a binary file (trees, bushes, rocks), drawn
/// from their packed records without a level object each.
#[engine_class(category = "Rendering", default, clone, debug, serialize, deserialize, scene_store)]
pub struct StoredFoliageComponent {
    /// The foliage file, relative to the project (`assets/forest.foliage`).
    #[property]
    #[serde(default)]
    pub file: String,

    /// Off: the layer draws nothing and its file is not read.
    #[property]
    #[serde(default = "enabled")]
    pub enabled: bool,

    /// Draw near plants with virtual geometry; off: plants draw as impostors at every distance.
    /// Virtual geometry is opt-in per layer: off, no geometry is asked of the meshes' host for the
    /// layer's types and nothing of it enters the virtual-geometry run.
    #[property]
    #[serde(default)]
    pub virtual_geometry: bool,

    /// The file as the world resolves it: set from `file`, never saved.
    #[serde(skip)]
    pub asset: AssetId,

    /// Which file the fields below hold; the id their GPU copy is interned under.
    #[serde(skip)]
    pub key: StoredLayerKey,

    /// The plants, packed 16 bytes each (`helio_foliage_api::StoredInstance`).
    #[gpu(buffer = "foliage_stored_instances", mirror = Once, content_id = "key")]
    #[serde(skip)]
    pub instances: Arc<[StoredInstance]>,

    /// The cells, 32 bytes each (`helio_foliage_api::StoredCell`).
    #[gpu(buffer = "foliage_stored_cells", mirror = Once, content_id = "key")]
    #[serde(skip)]
    pub cells: Arc<[StoredCell]>,

    /// The types' sizes for the cull, one `StoredTypeGpu` each.
    #[gpu(buffer = "foliage_stored_types", mirror = Once, content_id = "key")]
    #[serde(skip)]
    pub type_params: Arc<[StoredTypeGpu]>,

    /// The layer's flags for the cull (`helio_foliage_api::LAYER_VIRTUAL_GEOMETRY`), a word a layer
    /// in a column of its own: all zero when no layer asked for virtual geometry, which keeps the
    /// virtual-geometry run out of the graph. Derived from `virtual_geometry`, never saved.
    #[gpu(buffer = "foliage_stored_layer_flags")]
    #[serde(skip)]
    pub layer_flags: Vec<u32>,

    /// Each type's geometry key for the meshes' host (`helio_mesh_api::owned_geometry_key` of its mesh
    /// and materials), one `StoredTypeGeometry` each.
    #[gpu(buffer = "foliage_stored_type_geometry", mirror = Once, content_id = "key")]
    #[serde(skip)]
    pub type_geometry: Arc<[StoredTypeGeometry]>,

    /// What the types are (mesh, materials, size), for the CPU side.
    #[serde(skip)]
    pub types: Arc<Vec<StoredType>>,

    /// How many plants there are of each type, in the types' order: counted by the loader.
    #[serde(skip)]
    pub kind_counts: Arc<[u32]>,

    /// Edge of a cell in metres.
    #[serde(skip)]
    pub cell_edge: f32,

    /// The cell table the viewport pick walks, built on the first pick (stored_pick); a new file resets it.
    #[serde(skip)]
    pub pick: crate::stored_pick::LazyPickGrid,
}

fn enabled() -> bool {
    true
}

#[world_component(decode = decode, property_written = property_written)]
impl StoredFoliageComponent {}

impl StoredFoliageComponent {
    /// The meshes' geometry the layer asks for: `(mesh asset, materials)` of each type, keyed by
    /// `helio_mesh_api::owned_geometry_key`. Empty unless the layer draws near plants with virtual
    /// geometry (`virtual_geometry`), so a layer without it asks the meshes' host for nothing.
    pub fn geometry_wants(&self) -> Vec<(&str, &str)> {
        if !self.virtual_geometry || !self.enabled {
            return Vec::new();
        }
        self.types.iter().map(|t| (t.mesh.as_str(), t.materials.as_str())).collect()
    }
}

/// Points the component at the file `file` names; the world loads and binds it.
fn attach(component: &mut StoredFoliageComponent) {
    component.layer_flags = vec![if component.virtual_geometry { LAYER_VIRTUAL_GEOMETRY } else { 0 }];
    component.asset = if component.enabled && !component.file.trim().is_empty() {
        match engine_state::get_project_path() {
            Some(root) => asset_of(&source_path(&root, &component.file)),
            None => {
                tracing::warn!("StoredFoliageComponent: no project path, cannot resolve '{}'", component.file);
                AssetId::ZERO
            }
        }
    } else {
        AssetId::ZERO
    };
}

/// The absolute path of a project-relative file (an absolute one stays).
pub fn source_path(project_root: &str, file: &str) -> String {
    let path = std::path::Path::new(file.trim());
    let abs = if path.is_absolute() { path.to_path_buf() } else { std::path::Path::new(project_root).join(path) };
    abs.to_string_lossy().into_owned()
}

fn decode(data: &serde_json::Value) -> Result<StoredFoliageComponent, String> {
    let mut component: StoredFoliageComponent = pulsar_world_registry::decode_json(data)?;
    attach(&mut component);
    Ok(component)
}

/// A write to `file` or `enabled` (or the whole value) loads the file it now names.
fn property_written(component: &mut StoredFoliageComponent, property: Option<&str>) {
    if matches!(property, None | Some("file") | Some("enabled") | Some("virtual_geometry")) {
        attach(component);
    }
}

/// A decoded stored file as SceneDB keeps it: the arrays a component holds are
/// these ones, shared, so a bound layer costs no second copy of its plants.
pub(crate) struct LoadedFoliage {
    pub(crate) cell_edge: f32,
    pub(crate) types: Arc<Vec<StoredType>>,
    pub(crate) cells: Arc<[StoredCell]>,
    pub(crate) instances: Arc<[StoredInstance]>,
    /// Plants of each type ([`StoredFoliageComponent::kind_counts`]).
    pub(crate) kind_counts: Arc<[u32]>,
    /// The content id the GPU copy is interned under.
    pub(crate) key: u128,
}

/// Decodes a stored foliage file (the asset loader; runs on a worker).
pub fn load(source: &str) -> Result<AssetPayload, String> {
    let bytes = engine_fs::virtual_fs::read_file(std::path::Path::new(source)).map_err(|e| format!("reading '{source}': {e}"))?;
    let layer = StoredFoliage::decode(&bytes).map_err(|e: StoredError| format!("'{source}': {e}"))?;
    // The cull visits at most this many cells a layer: a larger file would lose the rest without a word.
    if layer.cells.len() as u64 > u64::from(helio_foliage_api::MAX_CELLS_PER_LAYER) {
        return Err(format!(
            "'{source}': {} cells, more than the {} a layer may have: write it with wider cells",
            layer.cells.len(),
            helio_foliage_api::MAX_CELLS_PER_LAYER
        ));
    }
    let key = content_key(&bytes);
    // The file's bytes go before the arrays are moved into their shared form, so
    // the load never holds three copies.
    drop(bytes);
    // Counted here, on the worker, so the frame thread never walks the plants.
    let mut kind_counts = vec![0u32; layer.types.len()];
    for plant in &layer.instances {
        if let Some(count) = kind_counts.get_mut(usize::from(plant.kind)) {
            *count += 1;
        }
    }
    Ok(Arc::new(LoadedFoliage {
        cell_edge: layer.cell_edge,
        types: Arc::new(layer.types),
        cells: Arc::from(layer.cells),
        instances: Arc::from(layer.instances),
        kind_counts: Arc::from(kind_counts),
        key,
    }))
}

/// Bytes a decoded layer holds, for the cache budget.
pub fn payload_size(payload: &AssetPayload) -> usize {
    payload.downcast_ref::<LoadedFoliage>().map_or(0, |layer| {
        layer.instances.len() * std::mem::size_of::<helio_foliage_api::StoredInstance>()
            + layer.cells.len() * helio_foliage_api::STORED_CELL_BYTES
    })
}

/// Takes in the loaded (or failed) file.
pub fn bind(component: &mut StoredFoliageComponent, view: &AssetView) {
    if view.id != component.asset {
        return;
    }
    let Some(layer) = view.payload::<LoadedFoliage>() else {
        tracing::warn!("StoredFoliageComponent: '{}' is unavailable ({:?})", component.file, view.state);
        component.key = StoredLayerKey::default();
        component.instances = Arc::from([]);
        component.cells = Arc::from([]);
        component.type_params = Arc::from([]);
        component.type_geometry = Arc::from([]);
        component.types = Arc::default();
        component.kind_counts = Arc::from([]);
        component.pick = Arc::default();
        return;
    };
    take(component, &layer);
}

/// Hands `layer` to the component. Runs on the frame thread during a level
/// load: it shares the loaded arrays and does no work per plant.
fn take(component: &mut StoredFoliageComponent, layer: &LoadedFoliage) {
    // The key names this content: a rewritten file is a new key.
    component.key = StoredLayerKey(layer.key);
    component.instances = Arc::clone(&layer.instances);
    component.cells = Arc::clone(&layer.cells);
    component.types = Arc::clone(&layer.types);
    component.kind_counts = Arc::clone(&layer.kind_counts);
    component.type_params = layer
        .types
        .iter()
        .map(|t| StoredTypeGpu { radius: t.radius, height: t.height, asset_slot: u32::MAX, flags: 0 })
        .collect();
    component.type_geometry = layer
        .types
        .iter()
        .map(|t| StoredTypeGeometry::new(helio_mesh_api::owned_geometry_key(&t.mesh, &t.materials)))
        .collect();
    component.cell_edge = layer.cell_edge;
    component.pick = Arc::default();
}

/// The content id of a decoded file: its stored checksum (its last eight bytes,
/// which the decode verified against the contents) and its length.
fn content_key(file: &[u8]) -> u128 {
    let tail = &file[file.len() - 8..];
    (u64::from_le_bytes(tail.try_into().expect("eight bytes")) as u128) << 64 | file.len() as u128
}

/// Registers the asset kind's binding with SceneDB. The loader is the plugin
/// root's `AssetLoaderRegistration`.
pub fn register_binding() {
    pulsar_scenedb::register_binding::<StoredFoliageComponent>(STORED_FOLIAGE_ASSET_KIND, bind);
}

/// The asset a component names, declared so the world loads it.
pub fn asset_of(file: &str) -> AssetId {
    helio_component::asset_component::declared_asset_id(STORED_FOLIAGE_ASSET_KIND, file)
}

impl pulsar_scenedb::handle_ledger::ContentAddressed for StoredLayerKey {
    fn content_id(&self) -> pulsar_scenedb::handle_ledger::HandleId {
        pulsar_scenedb::handle_ledger::HandleId(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_foliage_api::{PlacedInstance, StoredType};

    fn typed(virtual_geometry: bool) -> StoredFoliageComponent {
        let mut layer = StoredFoliageComponent { virtual_geometry, enabled: true, ..Default::default() };
        layer.types = Arc::new(vec![StoredType { mesh: "a.mesh".into(), materials: String::new(), radius: 2.0, height: 5.0 }]);
        layer
    }

    #[test]
    fn virtual_geometry_is_off_unless_a_level_says_so() {
        let off = decode(&serde_json::json!({ "file": "a.foliage" })).unwrap();
        assert!(!off.virtual_geometry);
        assert_eq!(off.layer_flags, vec![0], "no flag reaches the GPU, so the run never joins the graph");
        let on = decode(&serde_json::json!({ "file": "a.foliage", "virtual_geometry": true })).unwrap();
        assert!(on.virtual_geometry);
        assert_eq!(on.layer_flags, vec![LAYER_VIRTUAL_GEOMETRY]);
    }

    #[test]
    fn a_layer_asks_the_meshes_for_geometry_only_with_the_flag() {
        assert!(typed(false).geometry_wants().is_empty());
        assert_eq!(typed(true).geometry_wants(), vec![("a.mesh", "")]);
        let mut disabled = typed(true);
        disabled.enabled = false;
        assert!(disabled.geometry_wants().is_empty());
    }

    #[test]
    fn a_property_write_updates_the_flag_word() {
        let mut layer = typed(false);
        layer.virtual_geometry = true;
        property_written(&mut layer, Some("virtual_geometry"));
        assert_eq!(layer.layer_flags, vec![LAYER_VIRTUAL_GEOMETRY]);
    }

    #[test]
    fn the_loader_decodes_a_file_and_rejects_a_damaged_one() {
        let layer = StoredFoliage::build(
            128.0,
            vec![StoredType { mesh: "a.mesh".into(), materials: String::new(), radius: 2.0, height: 5.0 }],
            [PlacedInstance { kind: 0, position: [3.0, 1.0, 4.0], yaw_degrees: 10.0, tilt_degrees: [0.0; 2], scale: 1.0, variant: 0 }],
        );
        let dir = std::env::temp_dir().join(format!("stored_foliage_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.foliage");
        std::fs::write(&good, layer.encode()).unwrap();
        let payload = load(good.to_str().unwrap()).unwrap();
        let loaded = payload.downcast_ref::<LoadedFoliage>().unwrap();
        assert_eq!(loaded.cell_edge, layer.cell_edge);
        assert_eq!(*loaded.types, layer.types);
        assert_eq!(loaded.cells[..], layer.cells[..]);
        assert_eq!(loaded.instances[..], layer.instances[..]);
        assert_eq!(loaded.kind_counts[..], [1]);
        assert_eq!(loaded.key, content_key(&layer.encode()));
        assert_eq!(payload_size(&payload), 16 + 32);

        let bad = dir.join("bad.foliage");
        let mut bytes = layer.encode();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        std::fs::write(&bad, bytes).unwrap();
        assert!(load(bad.to_str().unwrap()).is_err());
        assert!(load(dir.join("missing.foliage").to_str().unwrap()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn binding_shares_the_loaded_arrays_instead_of_copying_them() {
        let layer = StoredFoliage::build(
            128.0,
            vec![StoredType { mesh: "a.mesh".into(), materials: String::new(), radius: 2.0, height: 5.0 }],
            [PlacedInstance { kind: 0, position: [3.0, 1.0, 4.0], yaw_degrees: 10.0, tilt_degrees: [0.0; 2], scale: 1.0, variant: 0 }],
        );
        let loaded = LoadedFoliage {
            cell_edge: layer.cell_edge,
            types: Arc::new(layer.types),
            cells: Arc::from(layer.cells),
            instances: Arc::from(layer.instances),
            kind_counts: Arc::from([1]),
            key: 7,
        };
        let mut first = typed(false);
        let mut second = typed(false);
        take(&mut first, &loaded);
        take(&mut second, &loaded);
        for bound in [&first, &second] {
            assert!(Arc::ptr_eq(&bound.instances, &loaded.instances));
            assert!(Arc::ptr_eq(&bound.cells, &loaded.cells));
            assert!(Arc::ptr_eq(&bound.types, &loaded.types));
            assert!(Arc::ptr_eq(&bound.kind_counts, &loaded.kind_counts));
            assert_eq!(bound.key, StoredLayerKey(7));
        }
    }

    #[test]
    fn a_relative_file_is_under_the_project_and_an_absolute_one_stays() {
        let root = std::env::temp_dir();
        let under = source_path(root.to_str().unwrap(), "assets/f.foliage");
        assert!(std::path::Path::new(&under).starts_with(&root));
        let abs = root.join("elsewhere.foliage");
        assert_eq!(source_path("ignored", abs.to_str().unwrap()), abs.to_string_lossy());
    }
}
