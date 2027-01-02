//! A stored layer's file: decoded on a SceneDB worker and handed to the component. A dedicated server reads it
//! too: it draws no plant, and they are in the way of its players.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use super::*;

use helio_foliage_api::{StoredError, StoredFoliage, stored_content_key};
use pulsar_scenedb::{AssetPayload, AssetView};

/// A decoded stored file as SceneDB keeps it: the arrays a component holds are
/// these ones, shared, so a bound layer costs no second copy of its plants.
pub(crate) struct LoadedFoliage {
    pub(crate) cell_edge: f32,
    pub(crate) types: Arc<Vec<StoredType>>,
    pub(crate) cells: Arc<[StoredCell]>,
    pub(crate) instances: Arc<[StoredInstance]>,
    /// Plants of each type ([`FoliageVolume::kind_counts`]).
    pub(crate) kind_counts: Arc<[u32]>,
    /// The content id the GPU copy is interned under.
    pub(crate) key: u128,
}

/// Decodes a stored foliage file (the asset loader; runs on a worker).
pub fn load(source: &str) -> Result<AssetPayload, String> {
    let bytes = engine_fs::virtual_fs::read_file(std::path::Path::new(source))
        .map_err(|e| format!("reading '{source}': {e}"))?;
    // The counts come with the layer, so neither this worker nor the frame thread walks the
    // plants again for them.
    let (layer, kind_counts) = StoredFoliage::decode_counted(&bytes)
        .map_err(|e: StoredError| format!("'{source}': {e}"))?;
    check_cells(source, &layer)?;
    let key = content_key(source, &bytes)?;
    // The file's bytes go before the arrays are moved into their shared form, so
    // the load never holds three copies.
    drop(bytes);
    Ok(Arc::new(LoadedFoliage {
        cell_edge: layer.cell_edge,
        types: Arc::new(layer.types),
        cells: Arc::from(layer.cells),
        instances: Arc::from(layer.instances),
        kind_counts: Arc::from(kind_counts),
        key,
    }))
}

/// Writes `layer` over the stored file at `source`, or leaves the file as it was: the bytes go to
/// a staging file that takes its place only once whole. A layer a volume could not load is refused
/// before anything is written. Returns the content key the written file loads as.
#[cfg(feature = "gpu")]
pub fn save(source: &str, layer: &StoredFoliage) -> Result<u128, String> {
    save_announced(source, layer, |_| {})
}

/// [`save`], telling `about_to_write` the content key before the file is touched: a watcher may
/// load the new file before this returns.
#[cfg(feature = "gpu")]
pub(super) fn save_announced(
    source: &str,
    layer: &StoredFoliage,
    about_to_write: impl FnOnce(u128),
) -> Result<u128, String> {
    check_cells(source, layer)?;
    let bytes = layer.encode();
    let key = content_key(source, &bytes)?;
    about_to_write(key);
    engine_fs::virtual_fs::write_file_atomically(std::path::Path::new(source), &bytes)
        .map_err(|e| format!("writing '{source}': {e}"))?;
    Ok(key)
}

/// The cull visits at most this many cells a layer: a larger file would lose the rest without a word.
fn check_cells(source: &str, layer: &StoredFoliage) -> Result<(), String> {
    if layer.cells.len() as u64 > u64::from(helio_foliage_api::MAX_CELLS_PER_LAYER) {
        return Err(format!(
            "'{source}': {} cells, more than the {} a layer may have: write it with wider cells",
            layer.cells.len(),
            helio_foliage_api::MAX_CELLS_PER_LAYER
        ));
    }
    Ok(())
}

/// Bytes a decoded layer holds, for the cache budget.
pub fn payload_size(payload: &AssetPayload) -> usize {
    #[cfg(feature = "gpu")]
    if let Some(bytes) = super::head_size(payload) {
        return bytes;
    }
    payload.downcast_ref::<LoadedFoliage>().map_or(0, |layer| {
        layer.instances.len() * std::mem::size_of::<helio_foliage_api::StoredInstance>()
            + layer.cells.len() * helio_foliage_api::STORED_CELL_BYTES
    })
}

/// Takes in the loaded (or failed) file.
pub fn bind(component: &mut FoliageVolume, view: &AssetView) {
    if view.id != component.asset {
        return;
    }
    component.stream = None;
    #[cfg(feature = "gpu")]
    if super::bind_head(component, view) {
        component.replay_shared();
        return;
    }
    let Some(layer) = view.payload::<LoadedFoliage>() else {
        tracing::warn!(
            "FoliageVolume: '{}' is unavailable ({:?})",
            component.file,
            view.state
        );
        component.key = StoredLayerKey::default();
        component.instances = Arc::from([]);
        component.cells = Arc::from([]);
        component.types = Arc::default();
        #[cfg(feature = "gpu")]
        component.lay_out_types();
        component.kind_counts = Arc::from([]);
        component.pick = Arc::default();
        return;
    };
    #[cfg(feature = "gpu")]
    if component.keeps_edits(layer.key) {
        component.replay_shared();
        return;
    }
    take(component, &layer);
    // Changes of a shared session that came before the file did.
    #[cfg(feature = "gpu")]
    component.replay_shared();
}

#[cfg(feature = "gpu")]
impl FoliageVolume {
    /// Lays out the types' GPU tables from `types`, `key` and what the volume chose for its plants.
    pub(crate) fn lay_out_types(&mut self) {
        let flags = if self.receives_decals {
            0
        } else {
            helio_mesh_api::INSTANCE_FLAG_NO_DECALS
        };
        let options = if self.casts_shadows {
            0
        } else {
            helio_foliage_api::STORED_TYPE_NO_SHADOW
        };
        // A level's file may hold anything.
        let sway = if self.wind_strength.is_finite() {
            self.wind_strength.clamp(0.0, crate::MAX_WIND_STRENGTH)
        } else {
            1.0
        };
        self.type_params = self
            .types
            .iter()
            .map(|t| StoredTypeGpu {
                radius: t.radius,
                height: t.height,
                draw_ends: self.draw_ends_of(&t.mesh),
                flags,
                sway,
                options,
            })
            .collect();
        self.type_geometry = self
            .types
            .iter()
            .map(|t| {
                StoredTypeGeometry::new(helio_mesh_api::owned_geometry_key(&t.mesh, &t.materials))
            })
            .collect();
        self.type_key = StoredLayerKey(if self.key == StoredLayerKey::default() {
            0
        } else {
            // The rows' own choices, over the file's key: the same choices are the same table.
            let ends = self.type_params.iter().map(|row| row.draw_ends);
            // Nothing for the plain choices, so such a table is the file's own.
            let lean = sway.to_bits() ^ 1.0f32.to_bits();
            self.key.0
                ^ u128::from(flags)
                ^ u128::from(ends_id(ends)) << 32
                ^ u128::from(lean) << 96
                ^ u128::from(options) << 30
        });
    }
}

/// What a type table's draw distances add to its key: 0 without any, so such a table is the file's own.
#[cfg(feature = "gpu")]
pub(crate) fn ends_id(ends: impl Iterator<Item = u32> + Clone) -> u64 {
    if ends.clone().all(|ends| ends == 0) {
        return 0;
    }
    // FNV-1a over the words.
    ends.fold(0xcbf2_9ce4_8422_2325, |hash: u64, ends| {
        (hash ^ u64::from(ends)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Hands `layer` to the component. Runs on the frame thread during a level
/// load: it shares the loaded arrays and does no work per plant.
fn take(component: &mut FoliageVolume, layer: &LoadedFoliage) {
    // The key names this content: a rewritten file is a new key.
    component.key = StoredLayerKey(layer.key);
    component.instances = Arc::clone(&layer.instances);
    component.cells = Arc::clone(&layer.cells);
    component.types = Arc::clone(&layer.types);
    component.kind_counts = Arc::clone(&layer.kind_counts);
    #[cfg(feature = "gpu")]
    component.lay_out_types();
    component.cell_edge = layer.cell_edge;
    component.pick = Arc::default();
    component.bound_file.clone_from(&component.file);
}

/// The content id of a file just decoded or encoded, which always has one.
fn content_key(source: &str, file: &[u8]) -> Result<u128, String> {
    stored_content_key(file).ok_or_else(|| format!("'{source}': no checksum"))
}

/// Registers the asset kind's binding with SceneDB. The loader is the plugin
/// root's `AssetLoaderRegistration`.
pub fn register_binding() {
    pulsar_scenedb::register_binding::<FoliageVolume>(STORED_FOLIAGE_ASSET_KIND, bind);
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use helio_foliage_api::{PlacedInstance, StoredType};

    fn typed(virtual_geometry: bool) -> FoliageVolume {
        let mut layer = FoliageVolume {
            virtual_geometry,
            enabled: true,
            ..Default::default()
        };
        layer.types = Arc::new(vec![StoredType {
            mesh: "a.mesh".into(),
            materials: String::new(),
            radius: 2.0,
            height: 5.0,
        }]);
        layer
    }

    #[test]
    fn virtual_geometry_is_off_unless_a_level_says_so() {
        let off = decode(&serde_json::json!({ "file": "a.foliage" })).unwrap();
        assert!(!off.virtual_geometry);
        assert_eq!(
            off.layer_flags,
            vec![0],
            "no flag reaches the GPU, so the run never joins the graph"
        );
        let on =
            decode(&serde_json::json!({ "file": "a.foliage", "virtual_geometry": true })).unwrap();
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
            vec![StoredType {
                mesh: "a.mesh".into(),
                materials: String::new(),
                radius: 2.0,
                height: 5.0,
            }],
            [PlacedInstance::upright(0, [3.0, 1.0, 4.0], 10.0, 1.0)],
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
        assert_eq!(Some(loaded.key), stored_content_key(&layer.encode()));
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
            vec![StoredType {
                mesh: "a.mesh".into(),
                materials: String::new(),
                radius: 2.0,
                height: 5.0,
            }],
            [PlacedInstance::upright(0, [3.0, 1.0, 4.0], 10.0, 1.0)],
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

    /// A volume that takes no decals says so in every type's row flags, under a table of its own;
    /// the plants stay the file's.
    #[test]
    fn a_volume_that_takes_no_decals_has_its_own_type_table() {
        let loaded = LoadedFoliage {
            cell_edge: 128.0,
            types: typed(false).types,
            cells: Arc::from([]),
            instances: Arc::from([]),
            kind_counts: Arc::from([0]),
            key: 7,
        };
        let mut takes = decode(&serde_json::json!({ "file": "a.foliage" })).unwrap();
        let mut refuses =
            decode(&serde_json::json!({ "file": "a.foliage", "receives_decals": false })).unwrap();
        take(&mut takes, &loaded);
        take(&mut refuses, &loaded);
        let no_decals = helio_mesh_api::INSTANCE_FLAG_NO_DECALS;
        assert_eq!((takes.type_params[0].flags, takes.type_key), (0, takes.key));
        assert_eq!(refuses.type_params[0].flags, no_decals);
        assert_eq!(refuses.key, takes.key);
        assert_ne!(refuses.type_key, takes.type_key);

        refuses.receives_decals = true;
        property_written(&mut refuses, Some("receives_decals"));
        assert_eq!(refuses.type_params, takes.type_params);
        assert_eq!(refuses.type_key, takes.type_key);
    }

    /// Two volumes of one file that end their plants at different distances keep a type table each and
    /// share the plants; an edit lays the table out again, and without a distance it is the file's.
    #[test]
    fn a_volumes_draw_distances_are_in_a_type_table_of_its_own() {
        let loaded = LoadedFoliage {
            cell_edge: 128.0,
            types: typed(false).types,
            cells: Arc::from([]),
            instances: Arc::from([]),
            kind_counts: Arc::from([0]),
            key: 7,
        };
        let bound = |end: f32| {
            let mut volume = decode(&serde_json::json!({
                "file": "a.foliage",
                "draw_distances": [{ "mesh": "a.mesh", "draw_distance": end }],
            }))
            .unwrap();
            take(&mut volume, &loaded);
            volume
        };
        let (any, mut near, far) = (bound(0.0), bound(100.0), bound(200.0));
        assert_eq!((any.type_params[0].draw_ends, any.type_key), (0, any.key));
        assert_eq!(
            near.type_params[0].draw_ends,
            helio_foliage_api::pack_draw_ends(0.0, 100.0)
        );
        assert!(near.type_key != any.type_key && near.type_key != far.type_key);
        assert!(near.key == any.key && Arc::ptr_eq(&near.instances, &far.instances));

        near.draw_distances.clear();
        property_written(&mut near, Some("draw_distances"));
        assert_eq!(
            (&near.type_params, near.type_key),
            (&any.type_params, any.type_key)
        );
    }

    #[test]
    fn a_relative_file_is_under_the_project_and_an_absolute_one_stays() {
        let root = std::env::temp_dir();
        let under = source_path(root.to_str().unwrap(), "assets/f.foliage");
        assert!(std::path::Path::new(&under).starts_with(&root));
        let abs = root.join("elsewhere.foliage");
        assert_eq!(
            source_path("ignored", abs.to_str().unwrap()),
            abs.to_string_lossy()
        );
    }
}

#[cfg(all(test, feature = "gpu"))]
mod save_tests {
    use super::*;
    use helio_foliage_api::{PlacedInstance, PlantEdits, PlantId, StoredType};

    #[test]
    fn a_saved_edit_replaces_the_file_whole() {
        let folder =
            std::env::temp_dir().join(format!("pulsar_foliage_save_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("forest.foliage");
        let source = file.to_string_lossy().into_owned();
        let types = vec![StoredType {
            mesh: "a.mesh".into(),
            materials: String::new(),
            radius: 2.0,
            height: 5.0,
        }];
        let base = StoredFoliage::build(
            128.0,
            types,
            (0..20).map(|i| PlacedInstance::upright(0, [f64::from(i), 0.0, 0.0], 0.0, 1.0)),
        );
        save(&source, &base).unwrap();
        let mut edits = PlantEdits::default();
        edits.remove(&base, [PlantId::Base { cell: 0, index: 0 }]);
        save(&source, &edits.apply(&base)).unwrap();
        let read = StoredFoliage::decode(&std::fs::read(&file).unwrap()).unwrap();
        assert_eq!(read.plants(), 19);
        let entries: Vec<_> = std::fs::read_dir(&folder)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("forest.foliage")]);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn an_old_file_is_written_as_the_new_version_at_the_next_save() {
        const OLD: &[u8] = include_bytes!("../../../tests/fixtures/v1_layer.foliage");
        let folder =
            std::env::temp_dir().join(format!("pulsar_foliage_convert_{}", std::process::id()));
        engine_fs::virtual_fs::create_dir_all(&folder).unwrap();
        let file = folder.join("old.foliage");
        let source = file.to_string_lossy().into_owned();
        std::fs::write(&file, OLD).unwrap();
        let before = load(&source).unwrap();
        let before = before.downcast_ref::<LoadedFoliage>().unwrap();

        let key = save(&source, &StoredFoliage::decode(OLD).unwrap()).unwrap();
        let written = engine_fs::virtual_fs::read_file(&file).unwrap();
        assert_eq!(
            written[8..12],
            helio_foliage_api::STORED_VERSION_CELLS.to_le_bytes()
        );
        let after = load(&source).unwrap();
        let after = after.downcast_ref::<LoadedFoliage>().unwrap();
        assert_eq!(after.types, before.types);
        assert_eq!(after.cells, before.cells);
        assert_eq!(after.instances, before.instances);
        assert_eq!(after.kind_counts, before.kind_counts);
        assert_eq!(after.key, key, "a watcher knows the file it was told of");
        assert_ne!(after.key, before.key);
        engine_fs::virtual_fs::delete_path(&folder).unwrap();
    }
}
