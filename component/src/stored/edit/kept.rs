//! Unsaved plant edits kept outside the files: the editor's recovery copies of a level, and the
//! hand-over to the editor that starts next. Each entry is a volume's whole layer as a save would
//! write it, with the content key of the file it was made on: it is taken back only while the
//! file is still that.

use serde::{Deserialize, Serialize};

use pulsar_scene_model::attachments::{instances, owner_of};
use pulsar_scenedb::Entity;

use super::super::file::content_key;
use super::*;

/// What is said of one kept layer.
#[derive(Serialize, Deserialize)]
struct Entry {
    /// The volume's object.
    object: String,
    /// The file the layer is a copy of, as the volume names it.
    file: String,
    /// Which of the object's foliage volumes held it, in list order.
    #[serde(default)]
    volume: usize,
    /// The content key of that file when the copy was made, in hex.
    disk: String,
    /// Bytes of the encoded layer.
    len: usize,
}

/// The entries' length in four bytes, the entries, then each layer as a file holds it.
fn pack(parts: &[(String, usize, String, u128, Vec<u8>)]) -> Vec<u8> {
    let entries: Vec<Entry> = parts
        .iter()
        .map(|(object, volume, file, disk, layer)| Entry {
            object: object.clone(),
            file: file.clone(),
            volume: *volume,
            disk: format!("{disk:032x}"),
            len: layer.len(),
        })
        .collect();
    let head = serde_json::to_vec(&entries).unwrap_or_default();
    let mut out = (head.len() as u32).to_le_bytes().to_vec();
    out.extend_from_slice(&head);
    for (.., layer) in parts {
        out.extend_from_slice(layer);
    }
    out
}

/// What [`pack`] was given; `None` for anything else.
fn unpack(bytes: &[u8]) -> Option<Vec<(String, usize, String, u128, &[u8])>> {
    let (length, rest) = bytes.split_first_chunk::<4>()?;
    let (head, mut rest) = rest.split_at_checked(u32::from_le_bytes(*length) as usize)?;
    let entries: Vec<Entry> = serde_json::from_slice(head).ok()?;
    entries
        .into_iter()
        .map(|entry| {
            let (layer, after) = rest.split_at_checked(entry.len)?;
            rest = after;
            let disk = u128::from_str_radix(&entry.disk, 16).ok()?;
            Some((entry.object, entry.volume, entry.file, disk, layer))
        })
        .collect()
}

/// Every volume's unsaved layers, for a recovery copy; `None` with nothing unsaved.
pub fn keep_unsaved(scene: &SharedScene) -> Option<Vec<u8>> {
    // Another machine writes these files, and holds these edits.
    if !engine_fs::sync_status::store().owns_files() {
        return None;
    }
    // The edits are shared out under the lock and applied outside it.
    let held: Vec<(String, usize, Arc<VolumeEdit>)> = {
        let scene = scene.write();
        let world = &scene.world;
        world
            .query::<&FoliageVolume>()
            .filter_map(|(entity, volume)| {
                let edits: Vec<_> = volume
                    .edit
                    .iter()
                    .chain(&volume.aside)
                    .filter(|edit| edit.unsaved)
                    .map(Arc::clone)
                    .collect();
                if edits.is_empty() {
                    return None;
                }
                let owner = owner_of(world, entity)?;
                let object = world.stable_id_of(owner)?.to_string();
                let index = volumes_of(world, owner)
                    .iter()
                    .position(|instance| *instance == entity)?;
                Some(
                    edits
                        .into_iter()
                        .map(move |edit| (object.clone(), index, edit)),
                )
            })
            .flatten()
            .collect()
    };
    if held.is_empty() {
        return None;
    }
    let parts: Vec<_> = held
        .into_iter()
        .map(|(object, index, edit)| {
            let layer = edit.edits.apply(&edit.base).encode();
            let disk = edit.saved_key.unwrap_or(edit.base_key);
            (object, index, edit.file.clone(), disk, layer)
        })
        .collect();
    Some(pack(&parts))
}

/// Takes back what [`keep_unsaved`] gave, onto the volumes of the objects it names. A layer whose
/// file is not what it was made on is left out, with a warning.
pub fn restore_unsaved(scene: &SharedScene, bytes: &[u8]) {
    let Some(root) = engine_state::get_project_path() else {
        return;
    };
    let Some(parts) = unpack(bytes) else {
        tracing::warn!("The unsaved plant edits cannot be read");
        return;
    };
    for (object, index, file, disk, layer) in parts {
        // Read before the lock: a large file takes a while.
        let on_disk =
            engine_fs::virtual_fs::read_file(std::path::Path::new(&source_path(&root, &file)))
                .ok()
                .filter(|bytes| bytes.len() >= 8);
        if on_disk.as_deref().map(content_key) != Some(disk) {
            tracing::warn!("'{file}' changed since the copy: its unsaved plant edits are dropped");
            continue;
        }
        let layer = match StoredFoliage::decode(layer) {
            Ok(layer) => layer,
            Err(error) => {
                tracing::warn!("The unsaved plant edits of '{file}' are not read: {error}");
                continue;
            }
        };
        let mut scene = scene.write();
        let world = &mut scene.world;
        let Some(instance) = volume_for(world, &object, index, &file) else {
            tracing::warn!("No foliage volume of '{object}' is left for '{file}'");
            continue;
        };
        if let Some(mut volume) = world.get_mut::<FoliageVolume>(instance) {
            // Someone who joins has the file on disk: what the copy changed is told to them.
            if let Some(Ok(was)) = on_disk.as_deref().map(StoredFoliage::decode)
                && volume.file == file
            {
                volume.note_difference(&was, &layer);
            }
            volume.recover(file, disk, layer);
        }
    }
}

/// `owner`'s foliage volumes in list order. A disabled one too: it keeps its edits, and a save
/// writes them.
fn volumes_of(world: &World, owner: Entity) -> Vec<Entity> {
    instances(world, owner)
        .into_iter()
        .filter(|instance| world.get::<FoliageVolume>(*instance).is_some())
        .collect()
}

/// The volume of `object` at `index`, else the one that names `file`, else its first one.
fn volume_for(world: &World, object: &str, index: usize, file: &str) -> Option<Entity> {
    let volumes = volumes_of(world, world.entity_for(object)?);
    let names_file = |instance: &&Entity| {
        world
            .get::<FoliageVolume>(**instance)
            .is_some_and(|volume| volume.file == file)
    };
    volumes
        .get(index)
        .or_else(|| volumes.iter().find(names_file))
        .or_else(|| volumes.first())
        .copied()
}

impl FoliageVolume {
    /// Holds `layer` as unsaved edits of `file`, whose content key is `disk`.
    fn recover(&mut self, file: String, disk: u128, layer: StoredFoliage) {
        let base = Arc::new(layer);
        let edits = PlantEdits::default();
        let (_, map) = edits.apply_mapped(&base);
        let edit = Arc::new(VolumeEdit {
            numbers: Arc::new(PlantNumbers::of(&base)),
            base,
            base_key: disk,
            edits,
            map: Arc::new(map),
            saved_key: None,
            saving_key: None,
            file,
            unsaved: true,
            revision: 1,
            pending: true,
            added_types: 0,
            recovered: true,
            published: Instant::now(),
            stroke: HandleSet::new(),
            journal: Vec::new(),
        });
        if edit.file != self.file {
            self.set_aside(edit);
            return;
        }
        self.edit = Some(edit);
        // Shown now when the file is bound already; a later bind shows them (`keeps_edits`).
        if self.key != StoredLayerKey::default() {
            self.publish();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_foliage_api::{PlacedInstance, StoredType};

    fn layer(plants: u32) -> StoredFoliage {
        StoredFoliage::build(
            128.0,
            vec![StoredType {
                mesh: "a.mesh".into(),
                materials: String::new(),
                radius: 1.0,
                height: 2.0,
            }],
            (0..plants).map(|i| PlacedInstance::upright(0, [f64::from(i), 0.0, 1.0], 0.0, 1.0)),
        )
    }

    #[test]
    fn kept_layers_come_back_as_they_were() {
        let (one, two) = (layer(3).encode(), layer(5).encode());
        let parts = vec![
            (
                "object_1".to_string(),
                0,
                "a.foliage".to_string(),
                7u128,
                one.clone(),
            ),
            (
                "object_2".to_string(),
                1,
                "b.foliage".to_string(),
                u128::MAX,
                two.clone(),
            ),
        ];
        let packed = pack(&parts);
        let back = unpack(&packed).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!((back[1].1, back[1].3), (1, u128::MAX));
        assert_eq!((back[0].4, back[1].4), (one.as_slice(), two.as_slice()));
        assert!(unpack(&packed[..packed.len() - 1]).is_none());
        assert!(unpack(&[1, 2]).is_none());
    }

    #[test]
    fn recovered_plants_show_over_the_bound_file_and_are_saved() {
        let mut volume = FoliageVolume {
            enabled: true,
            file: "a.foliage".into(),
            key: StoredLayerKey(42),
            ..Default::default()
        };
        volume.recover("a.foliage".into(), 42, layer(4));
        assert_eq!(volume.kind_counts.as_ref(), [4]);
        assert_ne!(volume.key, StoredLayerKey(42), "not the file's arrays");
        assert!(volume.keeps_edits(42), "the file it was made on");
        assert_eq!(volume.unsaved_layers()[0].1.plants(), 4);
    }
}
