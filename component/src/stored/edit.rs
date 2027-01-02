//! Edits to a volume's plants: what the editor's delete, move and erase do, and what a level save
//! writes back to the file.
//!
//! A volume keeps the layer it was loaded with and what was changed over it
//! (`helio_foliage_api::PlantEdits`). The arrays the component holds are that layer with the edits
//! in it, under a content key of their own, so the GPU copy of a file other volumes share is never
//! touched. A plant keeps its number through every edit and every save, so a selection and an undo
//! step stay valid for as long as the volume does.
//!
//! An edit leaves every other cell's records where they were (`StoredFoliage::keep_places`), so
//! the upload of the new arrays, which SceneDB compares block by block with the ones it holds for
//! this volume (`#[gpu(patch)]`), writes the edited cells only. The first edit of a file several
//! volumes draw uploads this volume's own copy whole.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use engine_backend::scene::pick::{InstanceEdit, sync_instance_proxy};
use engine_backend::scene::{SceneWorldExt, SharedScene};
use glam::{DMat3, DMat4, DVec3, Vec2, Vec3};
use helio_foliage_api::{
    MAX_CELLS_PER_LAYER, MAX_EDITED_PLANTS, PlacedInstance, PlantEdits, PlantId, PlantMap,
    PlantNumbers, StoredFoliage, placed_instance,
};
use pulsar_scene_model::HandleSet;
use pulsar_scene_model::attachments::{enabled_components_of, is_enabled, owner_of};
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scene_model::shown::is_shown;
use pulsar_scenedb::{Entity, World};

use super::file::save_announced;
use super::*;
use crate::stored_pick::StoredPickGrid;

mod paint;
pub use paint::*;
mod types;
pub use types::*;
mod kept;
pub use kept::*;
mod shared;
pub use shared::*;

/// How often an erase stroke in progress puts what it has removed on the screen.
const STROKE_PUBLISH: Duration = Duration::from_millis(100);

/// Makes the content key of an edited layer differ from the file's and every other edit's.
static REVISION: AtomicU64 = AtomicU64::new(1);

/// A content key that is `base`'s plants with other contents than any given before.
pub(super) fn revised_key(base: u128) -> u128 {
    let revision = u128::from(REVISION.fetch_add(1, Ordering::Relaxed));
    base ^ revision.wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835)
}

/// An erase stroke has removed plants no undo step holds yet: asked every frame, so it is a flag
/// and not a look at the scene.
static STROKES: AtomicBool = AtomicBool::new(false);

/// What has been done to a volume's plants since its file was loaded.
#[derive(Clone, Debug)]
pub struct VolumeEdit {
    base: Arc<StoredFoliage>,
    base_key: u128,
    numbers: Arc<PlantNumbers>,
    edits: PlantEdits,
    /// Where each plant stands in the arrays the component holds.
    map: Arc<PlantMap>,
    /// The key of the file as last saved.
    saved_key: Option<u128>,
    /// The key of the file being written now, which may be loaded before the write returns.
    saving_key: Option<u128>,
    /// The `file` the arrays these edits go over were loaded for.
    file: String,
    unsaved: bool,
    /// Counts changes, so a save knows whether the file it wrote is still what is held.
    revision: u64,
    /// `edits` has changes the arrays do not show yet.
    pending: bool,
    /// Types added to the file's table since it was loaded, at the end of `base`'s.
    added_types: usize,
    /// `base` is not what the file holds: it was taken back from a recovery copy.
    recovered: bool,
    published: Instant,
    /// The plants the erase stroke in progress has removed.
    stroke: HandleSet,
    /// Changes not yet taken for a shared session ([`take_shared_changes`]).
    journal: Vec<shared::Change>,
}

impl VolumeEdit {
    /// Whether a file of content `key` is the one the edits were made on, or saved as.
    fn goes_over(&self, key: u128) -> bool {
        self.base_key == key || self.saved_key == Some(key) || self.saving_key == Some(key)
    }

    /// Notes that a plant now stands at `plant`, or no longer does.
    fn note_plant(&mut self, plant: PlacedInstance, present: bool) {
        if let Some(mesh) = self.base.types.get(usize::from(plant.kind)) {
            self.journal.push(shared::Change::Plant {
                mesh: mesh.clone(),
                plant,
                present,
            });
        }
    }

    /// Whether `change` would give the layer more cells than the cull visits, which no save
    /// takes. A change that adds no cell is never refused. `most` is an upper bound of the
    /// cells after it, so the layer is laid out to count them only near the cap.
    fn passes_cell_cap(&self, most: usize, change: impl FnOnce(&mut PlantEdits)) -> bool {
        let cap = MAX_CELLS_PER_LAYER as usize;
        if most <= cap {
            return false;
        }
        let mut trial = self.edits.clone();
        change(&mut trial);
        let after = trial.apply(&self.base).cells.len();
        after > cap && after > self.edits.apply(&self.base).cells.len()
    }
}

/// A handle set of `numbers`.
fn set_of(numbers: impl Iterator<Item = u64>) -> HandleSet {
    HandleSet::from_ranges(numbers.map(|number| (number, 1)).collect())
}

impl FoliageVolume {
    /// The number of the plant `place` of cell `cell`, which no edit changes.
    pub(crate) fn number_at(&self, grid: &StoredPickGrid, cell: u32, place: u32) -> u64 {
        match &self.edit {
            Some(edit) => edit.map.number_at(cell, place),
            None => u64::from(grid.first_plant(cell) + place),
        }
    }

    /// The number of cell `cell`'s first plant, where its plants are numbered on from it.
    pub(crate) fn run_of(&self, grid: &StoredPickGrid, cell: u32) -> Option<u64> {
        match &self.edit {
            Some(edit) => edit.map.run_of(cell),
            None => Some(u64::from(grid.first_plant(cell))),
        }
    }

    /// The cell and place of the plant numbered `number`, if the arrays hold it.
    pub(crate) fn slot_of(&self, grid: &StoredPickGrid, number: u64) -> Option<(u32, u32)> {
        let (cell, place) = match &self.edit {
            Some(edit) => edit.map.slot_of(number)?,
            None => grid.cell_of(u32::try_from(number).ok()?)?,
        };
        (place < self.cells.get(cell as usize)?.count).then_some((cell, place))
    }

    /// The edits, begun from the bound file when there are none; `None` without a file.
    fn edit_mut(&mut self) -> Option<&mut VolumeEdit> {
        // An edit goes over every plant of the file, not only those that are in.
        if !plants_editable() || !self.bring_all_in() {
            return None;
        }
        // The arrays (and edits) are still another file's: edits begun or grown now would be
        // saved over the one `file` names.
        let held_for = self
            .edit
            .as_ref()
            .map_or(self.bound_file.as_str(), |edit| edit.file.as_str());
        if !held_for.is_empty() && held_for != self.file {
            return None;
        }
        if self.edit.is_none() {
            if self.key == StoredLayerKey::default() {
                return None;
            }
            let base = Arc::new(StoredFoliage {
                cell_edge: self.cell_edge,
                types: self.types.as_ref().clone(),
                cells: self.cells.to_vec(),
                instances: self.instances.to_vec(),
            });
            let edits = PlantEdits::default();
            let (_, map) = edits.apply_mapped(&base);
            self.edit = Some(Arc::new(VolumeEdit {
                numbers: Arc::new(PlantNumbers::of(&base)),
                base,
                base_key: self.key.0,
                edits,
                map: Arc::new(map),
                saved_key: None,
                saving_key: None,
                file: self.file.clone(),
                unsaved: false,
                revision: 0,
                pending: false,
                added_types: 0,
                recovered: false,
                published: Instant::now(),
                stroke: HandleSet::new(),
                journal: Vec::new(),
            }));
        }
        self.edit.as_mut().map(Arc::make_mut)
    }

    /// Puts the edits in the arrays the component holds.
    fn publish(&mut self) {
        let Some(edit) = self.edit.as_mut().map(Arc::make_mut) else {
            return;
        };
        let (mut layer, map) = edit.edits.apply_mapped(&edit.base);
        // With nothing changed the arrays are the file's, byte for byte.
        if !edit.edits.is_empty() {
            layer.keep_places(&self.cells, &self.instances);
        }
        // A value that has not been bound holds no types yet, and one that had a type added or
        // taken back holds the table of before.
        if *self.types != layer.types {
            self.types = Arc::new(layer.types.clone());
        }
        self.cell_edge = layer.cell_edge;
        edit.map = Arc::new(map);
        edit.pending = false;
        edit.published = Instant::now();
        // With nothing changed the arrays are the file's, and so is their key.
        let as_loaded = edit.edits.is_empty() && edit.added_types == 0 && !edit.recovered;
        self.key = StoredLayerKey(if as_loaded {
            edit.base_key
        } else {
            revised_key(edit.base_key)
        });
        self.kind_counts = Arc::from(layer.kind_counts());
        self.cells = Arc::from(layer.cells);
        self.instances = Arc::from(layer.instances);
        self.lay_out_types();
        self.pick = Arc::default();
        // An edit that reaches a volume switched off is taken in, and drawn when it is on again.
        if !self.enabled {
            self.unload();
        }
    }

    /// Takes over the plant edits of `previous`, the value this one replaces: an undo step, an
    /// assistant tool, a remote write or a class rebuild makes a value that has the file's plants
    /// or older edits. Plants are changed by their own undo steps only, so the edits held now are
    /// the ones to keep. A value naming another file takes the file it names.
    pub(super) fn take_edits(&mut self, previous: &Self) {
        self.aside.clone_from(&previous.aside);
        self.shared.clone_from(&previous.shared);
        let Some(edit) = &previous.edit else {
            return;
        };
        if edit.file != self.file {
            // Any this value holds are an older copy of what is aside or on disk.
            self.edit = None;
            if edit.unsaved {
                self.set_aside(Arc::clone(edit));
            }
            return;
        }
        self.edit = Some(Arc::clone(edit));
        self.pick = Arc::default();
        // Off: nothing is drawn; turning it on binds the file and shows the edits.
        if !self.enabled || previous.key == StoredLayerKey::default() {
            self.unload();
            if self.enabled {
                self.publish();
                self.replay_shared();
            }
            return;
        }
        self.key = previous.key;
        self.instances = Arc::clone(&previous.instances);
        self.cells = Arc::clone(&previous.cells);
        self.types = Arc::clone(&previous.types);
        self.bound_file.clone_from(&previous.bound_file);
        self.kind_counts = Arc::clone(&previous.kind_counts);
        self.cell_edge = previous.cell_edge;
        // With this value's own choices (draw distances, decals).
        self.lay_out_types();
        self.flush_edits();
    }

    /// The content key of the file the plants' numbers are counted over.
    pub(crate) fn base_key(&self) -> u128 {
        let held = self.stream.as_ref().map_or(self.key.0, |file| file.key());
        self.edit.as_ref().map_or(held, |edit| edit.base_key)
    }

    /// Puts changes that are still waiting on the screen.
    pub fn flush_edits(&mut self) {
        if self.edit.as_ref().is_some_and(|edit| edit.pending) {
            self.publish();
        }
    }

    /// Removes `plants` (by number) and says which there were.
    fn remove_numbers(&mut self, plants: &HandleSet) -> HandleSet {
        let Some(edit) = self.edit_mut() else {
            return HandleSet::new();
        };
        let mut removed = Vec::new();
        for plant in plants.iter() {
            let id = edit.numbers.id(plant.0);
            let placed = edit.edits.plant(&edit.base, id);
            if !edit.edits.remove(&edit.base, [id]).is_empty() {
                if let Some(placed) = placed {
                    edit.note_plant(placed, false);
                }
                removed.push(id);
            }
        }
        if !removed.is_empty() {
            edit.unsaved = true;
            edit.revision += 1;
            edit.pending = true;
        }
        set_of(removed.into_iter().map(|id| edit.numbers.number(id)))
    }

    /// Removes `plants` and says which there were.
    pub fn remove_plants(&mut self, plants: &HandleSet) -> HandleSet {
        let removed = self.remove_numbers(plants);
        self.flush_edits();
        removed
    }

    /// Brings removed `plants` back and says which there were. `None`, with nothing restored,
    /// when the layer would pass [`MAX_CELLS_PER_LAYER`] (plants painted since took the room):
    /// they stay removed and can be restored once there is room.
    pub fn restore_plants(&mut self, plants: &HandleSet) -> Option<HandleSet> {
        let Some(edit) = self.edit_mut() else {
            return Some(HandleSet::new());
        };
        let ids: Vec<PlantId> = plants
            .iter()
            .map(|plant| edit.numbers.id(plant.0))
            .collect();
        // Only a plant held (added or moved) can stand outside the base's cells.
        let most = edit.base.cells.len() + edit.edits.held();
        if edit.passes_cell_cap(most, |edits| {
            edits.restore(ids.iter().copied());
        }) {
            tracing::warn!(
                "FoliageVolume: restoring {} plants would pass the {MAX_CELLS_PER_LAYER} cells a \
                 layer may have",
                ids.len()
            );
            return None;
        }
        let restored = edit.edits.restore(ids);
        for &id in &restored {
            if let Some(placed) = edit.edits.plant(&edit.base, id) {
                edit.note_plant(placed, true);
            }
        }
        let back = set_of(restored.into_iter().map(|id| edit.numbers.number(id)));
        if !back.is_empty() {
            edit.unsaved = true;
            edit.revision += 1;
            edit.pending = true;
        }
        self.flush_edits();
        Some(back)
    }

    /// Moves `plants` as `delta` moves the volume's space, and says which there were. `None`, with
    /// nothing moved, when the session would hold more than [`MAX_EDITED_PLANTS`] or the layer
    /// more cells than [`MAX_CELLS_PER_LAYER`].
    pub fn move_plants(&mut self, plants: &HandleSet, delta: DMat4) -> Option<HandleSet> {
        let edit = self.edit_mut()?;
        // Plants already held take no more room, so a move can always be taken back.
        let new = plants
            .iter()
            .filter(|plant| !edit.edits.holds(edit.numbers.id(plant.0)))
            .count();
        if edit.edits.held().saturating_add(new) > MAX_EDITED_PLANTS {
            tracing::warn!(
                "Moving {} plants would pass the {MAX_EDITED_PLANTS} edited plants a session holds: \
                 save and open the level again to go on",
                plants.len()
            );
            return None;
        }
        let turn = DMat3::from_mat4(delta);
        let mut moved = Vec::new();
        for plant in plants.iter() {
            let id: PlantId = edit.numbers.id(plant.0);
            let Some(mut placed) = edit.edits.plant(&edit.base, id) else {
                continue;
            };
            placed.position = delta
                .transform_point3(DVec3::from_array(placed.position))
                .to_array();
            placed.axes = (turn * placed.matrix().as_dmat3())
                .as_mat3()
                .to_cols_array_2d();
            moved.push((plant.0, id, placed));
        }
        let most = edit.base.cells.len() + edit.edits.held() + moved.len();
        if edit.passes_cell_cap(most, |edits| {
            for &(_, id, placed) in &moved {
                edits.place(&edit.base, id, placed);
            }
        }) {
            tracing::warn!(
                "FoliageVolume: moving {} plants there would pass the {MAX_CELLS_PER_LAYER} cells \
                 a layer may have",
                moved.len()
            );
            return None;
        }
        let mut done = Vec::with_capacity(moved.len());
        for (number, id, placed) in moved {
            let from = edit.edits.plant(&edit.base, id);
            if edit.edits.place(&edit.base, id, placed) {
                if let Some(from) = from {
                    edit.note_plant(from, false);
                    edit.note_plant(placed, true);
                }
                done.push(number);
            }
        }
        let moved = done;
        if !moved.is_empty() {
            edit.unsaved = true;
            edit.revision += 1;
            edit.pending = true;
        }
        self.flush_edits();
        Some(set_of(moved.into_iter()))
    }

    /// Removes `plants` as part of the erase stroke in progress: they show within
    /// [`STROKE_PUBLISH`], and [`take_strokes`] gives the stroke as one undo step.
    fn erase_plants(&mut self, plants: &HandleSet) {
        let removed = self.remove_numbers(plants);
        let Some(edit) = self.edit.as_mut().map(Arc::make_mut) else {
            return;
        };
        for &(start, len) in removed.ranges() {
            edit.stroke.insert_range(start, len);
            STROKES.store(true, Ordering::Relaxed);
        }
        if edit.pending && edit.published.elapsed() >= STROKE_PUBLISH {
            self.publish();
        }
    }

    /// The layer of the file `file` names when that file is behind, and what to tell
    /// [`Self::mark_saved`].
    #[cfg(test)]
    fn unsaved_layer(&mut self) -> Option<(StoredFoliage, u64)> {
        self.flush_edits();
        // Nothing while `file` names one not loaded yet (or unreadable): these edits are of the
        // file before, and must not be written over it.
        let edit = self
            .edit
            .as_ref()
            .filter(|edit| edit.unsaved && edit.file == self.file)?;
        // Packed again: the arrays drawn have gaps, which a file does not.
        Some((edit.edits.apply(&edit.base), edit.revision))
    }

    fn begin_save(&mut self, key: u128) {
        if let Some(edit) = self.edit.as_mut().map(Arc::make_mut) {
            edit.saving_key = Some(key);
        }
    }

    /// The write failed: the file is as it was.
    fn abort_save(&mut self) {
        if let Some(edit) = self.edit.as_mut().map(Arc::make_mut) {
            edit.saving_key = None;
        }
    }

    fn mark_saved(&mut self, key: u128, revision: u64) {
        if let Some(edit) = self.edit.as_mut().map(Arc::make_mut) {
            edit.saving_key = None;
            edit.saved_key = Some(key);
            edit.unsaved = edit.revision != revision;
        }
    }

    /// Whether edits go over a file of content `key` just loaded: those held or set aside for it
    /// were made on it, or it is what they were (or are being) saved as. Otherwise the file is
    /// taken: unsaved edits of another file are set aside, those of a file changed on disk dropped.
    pub(crate) fn keeps_edits(&mut self, key: u128) -> bool {
        if let Some(edit) = self.edit.clone() {
            // Someone who does not write the files keeps theirs while a session is on: it holds
            // what the others did, and the file saved by the host adds nothing to that.
            let ours = edit.file == self.file
                && shared::in_shared_session()
                && !engine_fs::sync_status::store().owns_files();
            if edit.goes_over(key) || ours {
                if edit.file != self.file
                    && let Some(edit) = self.edit.as_mut().map(Arc::make_mut)
                {
                    edit.file.clone_from(&self.file);
                }
                self.bound_file.clone_from(&self.file);
                // A load that failed in between emptied the arrays.
                if self.key == StoredLayerKey::default() {
                    self.publish();
                }
                return true;
            }
            self.edit = None;
            if edit.unsaved && edit.file != self.file {
                self.set_aside(edit);
            } else if edit.unsaved {
                tracing::warn!(
                    "FoliageVolume: '{}' changed on disk; the unsaved plant edits are dropped",
                    self.file
                );
            }
        }
        let Some(at) = self.aside.iter().position(|edit| edit.file == self.file) else {
            return false;
        };
        let edit = self.aside.remove(at);
        if !edit.goes_over(key) {
            if edit.unsaved {
                tracing::warn!(
                    "FoliageVolume: '{}' changed on disk; the unsaved plant edits are dropped",
                    self.file
                );
            }
            return false;
        }
        self.edit = Some(edit);
        self.bound_file.clone_from(&self.file);
        // Laid out afresh: the arrays held are another file's.
        self.key = StoredLayerKey::default();
        self.instances = Arc::from([]);
        self.cells = Arc::from([]);
        self.types = Arc::default();
        self.publish();
        true
    }

    fn set_aside(&mut self, edit: Arc<VolumeEdit>) {
        tracing::warn!(
            "FoliageVolume: the unsaved plant edits of '{}' are set aside: saving the level writes \
             them, and naming the file again shows them",
            edit.file
        );
        self.aside.retain(|other| other.file != edit.file);
        self.aside.push(edit);
    }

    /// What a save has to write: `(file, layer, revision)` of the edits held and set aside, each
    /// to the file it was made on, which `file` may no longer name.
    fn unsaved_layers(&self) -> Vec<(String, StoredFoliage, u64)> {
        self.edit
            .iter()
            .chain(&self.aside)
            .filter(|edit| edit.unsaved)
            .map(|edit| {
                let layer = edit.edits.apply(&edit.base);
                (edit.file.clone(), layer, edit.revision)
            })
            .collect()
    }

    /// Runs `change` with the edits of `file` as the volume's, whether held or set aside.
    fn with_edit(&mut self, file: &str, change: &mut dyn FnMut(&mut FoliageVolume)) {
        if self.edit.as_ref().is_some_and(|edit| edit.file == file) {
            change(self);
        } else if let Some(at) = self.aside.iter().position(|edit| edit.file == file) {
            let held = self.edit.replace(self.aside.remove(at));
            change(self);
            let done = std::mem::replace(&mut self.edit, held);
            self.aside.extend(done);
        }
    }

    /// Names `to`, a saved copy of `from`, wherever `from` was named: the edits go with it.
    fn move_to_copy(&mut self, from: &str, to: &str) {
        self.with_edit(from, &mut |volume| {
            if let Some(edit) = volume.edit.as_mut().map(Arc::make_mut) {
                edit.file = to.to_string();
            }
        });
        if self.file == from {
            self.file = to.to_string();
            self.bound_file = to.to_string();
            attach(self);
        }
    }
}

/// A file beside `file` that does not exist yet, named as `file` is in the level.
fn free_copy_of(root: &str, file: &str) -> Result<String, String> {
    let path = std::path::Path::new(file.trim());
    let stem = path.file_stem().and_then(|stem| stem.to_str());
    let stem = stem.ok_or_else(|| format!("'{file}' has no file name"))?;
    for number in 2.. {
        let copy = path.with_file_name(format!("{stem}_{number}.foliage"));
        let copy = copy.to_string_lossy().replace('\\', "/");
        let taken = engine_fs::virtual_fs::exists(std::path::Path::new(&source_path(root, &copy)))
            .map_err(|error| format!("looking for '{copy}': {error}"))?;
        if !taken {
            return Ok(copy);
        }
    }
    Err(format!("no free name for a copy of '{file}'"))
}

/// Writes one volume's `layer` to `source`. The volume learns the new file's key before the
/// write, so a watcher that binds the file before [`FoliageVolume::mark_saved`] keeps its edits.
/// `on_volume` runs a change on the volume, if it is still there.
fn write_back(
    source: &str,
    layer: &StoredFoliage,
    revision: u64,
    mut on_volume: impl FnMut(&mut dyn FnMut(&mut FoliageVolume)),
) -> Result<(), String> {
    let written = save_announced(source, layer, |key| {
        on_volume(&mut |volume| volume.begin_save(key));
    });
    match written {
        Ok(key) => {
            on_volume(&mut |volume| volume.mark_saved(key, revision));
            Ok(())
        }
        Err(error) => {
            on_volume(&mut |volume| volume.abort_save());
            Err(error)
        }
    }
}

/// Whether plants are edited on this machine. In a shared project one machine writes the files:
/// anyone else's edits reach it over a level session ([`set_shared_session`]) and would be lost
/// without one, so then they are refused.
pub fn plants_editable() -> bool {
    engine_fs::sync_status::store().owns_files() || shared::in_shared_session()
}

/// Whether this machine writes the project's files, which a new volume's file takes.
pub fn writes_project_files() -> bool {
    engine_fs::sync_status::store().owns_files()
}

/// Whether a level save has plant edits to write ([`save_edits`]).
pub fn has_unsaved_edits(scene: &SharedScene) -> bool {
    // Another machine writes these files: nothing here waits to be saved.
    if !engine_fs::sync_status::store().owns_files() {
        return false;
    }
    let scene = scene.write();

    scene.world.query::<&FoliageVolume>().any(|(_, volume)| {
        let mut edits = volume.edit.iter().chain(&volume.aside);
        edits.any(|edit| edit.unsaved)
    })
}

/// Writes every edited volume's plants back to its file (a level's save hook). Where volumes of
/// one file were edited apart, the first writes it and each other one writes a copy beside it,
/// which it names from then on.
pub fn save_edits(scene: &SharedScene) {
    // One machine writes a shared project's files.
    if !engine_fs::sync_status::store().owns_files() {
        return;
    }
    let Some(root) = engine_state::get_project_path() else {
        return;
    };
    let unsaved: Vec<_> = {
        let scene = scene.write();
        let volumes: Vec<Entity> = scene
            .world
            .query::<&FoliageVolume>()
            .filter(|(_, volume)| {
                volume
                    .edit
                    .iter()
                    .chain(&volume.aside)
                    .any(|edit| edit.unsaved)
            })
            .map(|(entity, _)| entity)
            .collect();
        let mut unsaved = Vec::new();
        for entity in volumes {
            let Some(volume) = scene.world.get::<FoliageVolume>(entity) else {
                continue;
            };
            for (file, layer, revision) in volume.unsaved_layers() {
                unsaved.push((entity, file, layer, revision));
            }
        }
        unsaved
    };
    // One name for one file, however its path is written.
    let same_file = |file: &str| {
        let path = source_path(&root, file).replace('\\', "/");
        if cfg!(windows) {
            path.to_lowercase()
        } else {
            path
        }
    };
    let mut first: HashMap<String, &StoredFoliage> = HashMap::new();
    let (mut originals, mut copies) = (Vec::new(), Vec::new());
    for part in &unsaved {
        match first.entry(same_file(&part.1)) {
            Entry::Vacant(free) => {
                free.insert(&part.2);
                originals.push(part);
            }
            Entry::Occupied(taken) if **taken.get() == part.2 => originals.push(part),
            Entry::Occupied(_) => copies.push(part),
        }
    }
    let on_volume = |entity: Entity, change: &mut dyn FnMut(&mut FoliageVolume)| {
        let mut scene = scene.write();
        if let Some(mut volume) = scene.world.get_mut::<FoliageVolume>(entity) {
            change(&mut volume);
        };
    };
    // Copies first: repointed while the file they leave is still unchanged.
    let parts = copies.into_iter().map(|part| (part, true));
    for ((entity, file, layer, revision), copy) in
        parts.chain(originals.into_iter().map(|part| (part, false)))
    {
        let to = if copy {
            free_copy_of(&root, file)
        } else {
            Ok(file.clone())
        };
        let saved = to.and_then(|to| {
            write_back(&source_path(&root, &to), layer, *revision, |change| {
                on_volume(*entity, &mut |volume| volume.with_edit(file, change));
            })?;
            Ok(to)
        });
        match saved {
            Ok(to) if copy => {
                tracing::warn!(
                    "'{file}' was edited through two foliage volumes: one now has its own copy, \
                     '{to}'"
                );
                on_volume(*entity, &mut |volume| volume.move_to_copy(file, &to));
            }
            Ok(_) => {}
            Err(error) => tracing::error!("The plant edits are not saved: {error}"),
        }
    }
}

/// One sample of an erase stroke along the pointer ray: from every shown volume, the plants within
/// `radius` metres (measured over the ground) of the point the ray meets it at, `fraction` of them
/// (1: all).
fn erase_along(world: &mut World, origin: DVec3, direction: DVec3, radius: f32, fraction: f32) {
    let volumes: Vec<Entity> = world
        .query::<&FoliageVolume>()
        .filter(|(entity, volume)| {
            !volume.cells.is_empty()
                && is_enabled(world, *entity)
                && owner_of(world, *entity).is_some_and(|owner| is_shown(world, owner))
        })
        .map(|(entity, _)| entity)
        .collect();
    for entity in volumes {
        let Some(erased) = (|| {
            let owner = owner_of(world, entity)?;
            let into = world_matrix_of(world, owner)?.inverse();
            let local_origin = into.transform_point3(origin).as_vec3();
            let local_direction = into.transform_vector3(direction).as_vec3().normalize();
            let volume = world.get::<FoliageVolume>(entity)?;
            let centre = brush_point(volume, local_origin, local_direction)?;
            Some(under_brush(volume, centre, radius, fraction))
        })() else {
            continue;
        };
        if erased.is_empty() {
            continue;
        }
        if let Some(mut volume) = world.get_mut::<FoliageVolume>(entity) {
            volume.erase_plants(&erased);
        }
    }
}

/// Where the brush stands on a volume: the nearest plant the ray hits, else the ground of the
/// first cell it goes down into.
fn brush_point(volume: &FoliageVolume, origin: Vec3, direction: Vec3) -> Option<Vec3> {
    if let Some(distance) = crate::stored_instances::nearest_plant(volume, origin, direction) {
        return Some(origin + direction * distance);
    }
    volume
        .pick_grid()
        .walk(origin, direction, f32::MAX, |i, t_in, t_out| {
            let ground = volume.cells[i as usize].min_y;
            let t = (ground - origin.y) / direction.y;
            if t.is_finite() && t >= t_in.max(0.0) && t <= t_out {
                return std::ops::ControlFlow::Break(origin + direction * t);
            }
            std::ops::ControlFlow::Continue(())
        })
}

/// The numbers of the plants whose base is within `radius` of `centre` over the ground.
fn under_brush(volume: &FoliageVolume, centre: Vec3, radius: f32, fraction: f32) -> HandleSet {
    let grid = volume.pick_grid();
    let centre = Vec2::new(centre.x, centre.z);
    let mut numbers = Vec::new();
    for (i, cell) in volume.cells.iter().enumerate() {
        let low = Vec2::new(cell.coord[0] as f32, cell.coord[1] as f32) * cell.edge;
        if centre.clamp(low, low + cell.edge).distance(centre) > radius {
            continue;
        }
        for place in 0..cell.count {
            let Some(placed) = placed_instance(cell, &volume.instances, place) else {
                break;
            };
            let base = Vec2::new(placed.position[0] as f32, placed.position[2] as f32);
            if base.distance(centre) > radius {
                continue;
            }
            let number = volume.number_at(grid, i as u32, place);
            // A fixed share by number, so a stroke held still takes no more of the rest.
            let share = (number.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / 16_777_216.0;
            if share < fraction {
                numbers.push(number);
            }
        }
    }
    set_of(numbers.into_iter())
}

/// What an erase stroke removed, by object, ready to be one undo step.
#[derive(Clone, Debug, Default)]
pub struct ErasedStroke {
    parts: Vec<(String, HandleSet)>,
    files: StrokeFiles,
}

/// The files a stroke's plant numbers are counted over: `(object, layer, file key)`. A volume
/// that has since taken another file numbers other plants, so the step is refused.
#[derive(Clone, Debug, Default)]
pub(super) struct StrokeFiles(Vec<(String, usize, u128)>);

impl StrokeFiles {
    pub(super) fn note(&mut self, object: &str, layer: usize, volume: &FoliageVolume) {
        if !self.0.iter().any(|(o, l, _)| o == object && *l == layer) {
            self.0.push((object.to_string(), layer, volume.base_key()));
        }
    }

    /// Whether every volume is still numbered as it was.
    pub(super) fn hold(&self, world: &World) -> bool {
        let held = self.0.iter().all(|(object, layer, key)| {
            world.entity_for(object).is_some_and(|owner| {
                enabled_components_of::<FoliageVolume>(world, owner)
                    .get(*layer)
                    .and_then(|(instance, _)| world.get::<FoliageVolume>(*instance))
                    .is_some_and(|volume| volume.base_key() == *key)
            })
        });
        if !held {
            tracing::warn!(
                "FoliageVolume: the plant step is not applied: the volume's file has changed \
                 since, so its plant numbers are other plants"
            );
        }
        held
    }
}

impl ErasedStroke {
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Brings the plants back (`redo`: removes them again).
    pub fn apply(&self, world: &mut World, redo: bool) -> bool {
        if !self.files.hold(world) {
            return false;
        }
        for (object, set) in &self.parts {
            let Some(entity) = world.entity_for(object) else {
                return false;
            };
            let edit = if redo {
                InstanceEdit::Delete { set: set.clone() }
            } else {
                InstanceEdit::Restore { set: set.clone() }
            };
            if crate::stored_instances::stored_apply(world, entity, &edit).is_err() {
                return false;
            }
        }
        sync_instance_proxy(world);
        true
    }
}

/// Whether an erase stroke has removed plants no undo step holds yet.
pub fn has_strokes() -> bool {
    STROKES.load(Ordering::Relaxed)
}

/// Takes what the erase stroke removed, and puts it on the screen.
pub fn take_strokes(world: &mut World) -> ErasedStroke {
    STROKES.store(false, Ordering::Relaxed);
    let volumes: Vec<Entity> = world
        .query::<&FoliageVolume>()
        .filter(|(_, volume)| {
            volume
                .edit
                .as_ref()
                .is_some_and(|edit| !edit.stroke.is_empty())
        })
        .map(|(entity, _)| entity)
        .collect();
    let mut stroke = ErasedStroke::default();
    for entity in volumes {
        let Some(owner) = owner_of(world, entity) else {
            continue;
        };
        // The volume's place among its object's, which the handles carry.
        let Some(layer) = enabled_components_of::<FoliageVolume>(world, owner)
            .iter()
            .position(|(instance, _)| *instance == entity)
        else {
            continue;
        };
        let Some(object) = world.stable_id_of(owner).map(str::to_string) else {
            continue;
        };
        let Some(mut volume) = world.get_mut::<FoliageVolume>(entity) else {
            continue;
        };
        volume.flush_edits();
        let Some(edit) = volume.edit.as_mut().map(Arc::make_mut) else {
            continue;
        };
        let taken = std::mem::take(&mut edit.stroke);
        stroke.files.note(&object, layer, &volume);
        let set = crate::stored_instances::in_layer(layer, &taken);
        match stroke.parts.iter_mut().find(|(id, _)| *id == object) {
            Some((_, whole)) => {
                for &(start, len) in set.ranges() {
                    whole.insert_range(start, len);
                }
            }
            None => stroke.parts.push((object, set)),
        }
    }
    stroke
}

#[cfg(test)]
mod tests {
    use super::super::file::{LoadedFoliage, load};
    use super::*;
    use helio_foliage_api::{PlacedInstance, StoredType};

    fn volume(plants: u32) -> FoliageVolume {
        let types = vec![StoredType {
            mesh: "a.mesh".into(),
            materials: String::new(),
            radius: 2.0,
            height: 5.0,
        }];
        let file = StoredFoliage::build(
            128.0,
            types,
            (0..plants)
                .map(|i| PlacedInstance::upright(0, [f64::from(i) * 4.0, 0.0, 1.0], 0.0, 1.0)),
        );
        FoliageVolume {
            enabled: true,
            file: "a.foliage".into(),
            key: StoredLayerKey(42),
            cells: Arc::from(file.cells.as_slice()),
            instances: Arc::from(file.instances.as_slice()),
            types: Arc::new(file.types.clone()),
            cell_edge: file.cell_edge,
            ..Default::default()
        }
    }

    fn held(volume: &FoliageVolume) -> usize {
        volume.cells.iter().map(|cell| cell.count as usize).sum()
    }

    #[test]
    fn removing_and_restoring_plants_changes_the_arrays_and_their_key() {
        let mut volume = volume(100);
        let set = HandleSet::from_ranges(vec![(10, 5), (40, 1)]);
        assert_eq!(volume.remove_plants(&set), set);
        assert_eq!(held(&volume), 94);
        assert_eq!(volume.kind_counts.as_ref(), [94]);
        assert_ne!(volume.key, StoredLayerKey(42));
        assert!(volume.remove_plants(&set).is_empty());
        assert_eq!(volume.restore_plants(&set), Some(set.clone()));
        assert_eq!(held(&volume), 100);
        assert_eq!(volume.key, StoredLayerKey(42), "the file's arrays again");
    }

    #[test]
    fn an_edit_leaves_the_other_cells_where_they_were_and_saves_packed() {
        let mut volume = volume(400);
        let before: Vec<StoredInstance> = volume.instances.to_vec();
        let first = volume.cells[1].first_slot();
        volume.remove_plants(&HandleSet::from_ranges(vec![(0, 3)]));
        assert_eq!(volume.instances.len(), before.len());
        assert_eq!(volume.cells[1].first_slot(), first);
        let rest = volume.cells[1].first_slot() as usize..before.len();
        assert_eq!(volume.instances[rest.clone()], before[rest]);
        let (layer, _) = volume.unsaved_layer().unwrap();
        assert_eq!(StoredFoliage::decode(&layer.encode()), Ok(layer));
    }

    #[test]
    fn a_moved_plant_keeps_its_number() {
        let mut volume = volume(100);
        let set = HandleSet::from_ranges(vec![(3, 2)]);
        let delta = DMat4::from_translation(DVec3::new(0.0, 0.0, 500.0));
        assert_eq!(volume.move_plants(&set, delta), Some(set.clone()));
        let (cell, place) = volume.slot_of(volume.pick_grid(), 3).unwrap();
        let placed =
            placed_instance(&volume.cells[cell as usize], &volume.instances, place).unwrap();
        assert!(
            (placed.position[2] - 501.0).abs() < 0.05,
            "{:?}",
            placed.position
        );
        assert_eq!(held(&volume), 100);
    }

    #[test]
    fn a_save_is_remembered_and_the_saved_file_keeps_the_edits() {
        let mut volume = volume(20);
        volume.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        let (layer, revision) = volume.unsaved_layer().unwrap();
        assert_eq!(layer.plants(), 19);
        volume.mark_saved(7, revision);
        assert!(volume.unsaved_layer().is_none());
        assert!(volume.keeps_edits(7) && volume.keeps_edits(42));
        assert_eq!(held(&volume), 19);
        assert!(!volume.keeps_edits(8), "another file replaces the edits");
        assert!(volume.edit.is_none());
    }

    #[test]
    fn a_watcher_binding_the_written_file_before_the_save_ends_keeps_the_edits() {
        let folder =
            std::env::temp_dir().join(format!("pulsar_foliage_race_{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let source = folder.join("a.foliage").to_string_lossy().into_owned();
        let mut volume = volume(20);
        volume.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        let (layer, revision) = volume.unsaved_layer().unwrap();
        let mut calls = 0;
        write_back(&source, &layer, revision, |change| {
            calls += 1;
            // Between the write and `mark_saved`: what `bind` asks of the new file.
            if calls == 2 {
                let loaded = load(&source).unwrap();
                let key = loaded.downcast_ref::<LoadedFoliage>().unwrap().key;
                assert!(volume.keeps_edits(key), "the edits are dropped");
            }
            change(&mut volume);
        })
        .unwrap();
        assert_eq!(calls, 2);
        assert!(volume.edit.is_some() && volume.unsaved_layer().is_none());
        assert_eq!(held(&volume), 19);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn edits_are_not_written_to_a_file_they_were_not_loaded_for() {
        let mut volume = volume(20);
        volume.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        volume.file = "b.foliage".into();
        assert!(volume.unsaved_layer().is_none());
        // A copy of the same content, once loaded, takes them.
        assert!(volume.keeps_edits(42));
        assert!(volume.unsaved_layer().is_some());
    }

    /// The value an undo step, the assistant's tool or a remote write makes: the data decoded
    /// again, with no plants and no edits.
    fn decoded(file: &str) -> FoliageVolume {
        FoliageVolume {
            enabled: true,
            file: file.into(),
            ..Default::default()
        }
    }

    #[test]
    fn a_value_replacing_an_edited_one_keeps_its_plant_edits() {
        let mut edited = volume(20);
        let removed = HandleSet::from_ranges(vec![(4, 2)]);
        edited.remove_plants(&removed);
        let mut next = decoded("a.foliage");
        next.take_edits(&edited);
        assert_eq!((held(&next), next.key), (18, edited.key));
        assert_eq!(next.types, edited.types);
        assert!(next.unsaved_layer().is_some());
        assert_eq!(
            next.restore_plants(&removed),
            Some(removed),
            "the same numbers"
        );
    }

    #[test]
    fn edits_of_a_file_named_no_more_wait_for_it_to_be_named_again() {
        let mut edited = volume(20);
        edited.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        let mut other = decoded("b.foliage");
        other.take_edits(&edited);
        assert!(other.edit.is_none());
        assert_eq!(other.unsaved_layers()[0].0, "a.foliage", "still saved");
        let mut back = decoded("a.foliage");
        back.take_edits(&other);
        assert!(back.keeps_edits(42));
        assert_eq!(held(&back), 19);
    }

    #[test]
    fn an_older_snapshot_takes_the_edits_held_now() {
        let mut current = volume(20);
        current.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        let mut snapshot = current.clone();
        current.remove_plants(&HandleSet::from_ranges(vec![(1, 1)]));
        let (_, revision) = current.unsaved_layer().unwrap();
        current.mark_saved(7, revision);
        snapshot.take_edits(&current);
        assert_eq!(held(&snapshot), 18);
        assert!(
            snapshot.unsaved_layer().is_none(),
            "what was saved stays saved"
        );
        assert!(snapshot.keeps_edits(7), "the saved file is still ours");
    }

    #[test]
    fn a_disabled_or_unbound_replacement_shows_the_edits_when_it_can() {
        let mut edited = volume(20);
        edited.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        let mut off = decoded("a.foliage");
        off.enabled = false;
        off.take_edits(&edited);
        assert_eq!((held(&off), off.key), (0, StoredLayerKey::default()));
        assert!(off.unsaved_layer().is_some(), "still saved with the level");
        let mut on = decoded("a.foliage");
        on.take_edits(&off);
        assert_eq!(held(&on), 19);
        assert_eq!(on.types.len(), 1);
    }

    #[test]
    fn switching_a_volume_off_unloads_its_plants_and_keeps_its_edits() {
        let mut volume = volume(20);
        volume.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        volume.enabled = false;
        crate::stored::property_written(&mut volume, Some("enabled"));
        assert_eq!((held(&volume), volume.key), (0, StoredLayerKey::default()));
        assert_eq!(volume.types.len(), 1);
        assert!(volume.unsaved_layer().is_some());
    }

    #[test]
    fn a_replacement_naming_another_file_takes_no_edits() {
        let mut edited = volume(20);
        edited.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        let mut next = decoded("b.foliage");
        next.take_edits(&edited);
        assert!(next.edit.is_none() && next.cells.is_empty());
    }

    #[test]
    fn a_stroke_is_refused_once_the_volume_numbers_another_file() {
        let mut files = StrokeFiles::default();
        let mut edited = volume(20);
        edited.remove_plants(&HandleSet::from_ranges(vec![(0, 1)]));
        files.note("trees", 0, &edited);
        assert!(edited.keeps_edits(42));
        assert_eq!(files.0, [("trees".to_string(), 0, 42)]);
        assert!(!edited.keeps_edits(8));
        edited.key = StoredLayerKey(8);
        assert_ne!(edited.base_key(), files.0[0].2);
        // No such object in the world: nothing to apply to.
        assert!(!files.hold(&World::new()));
    }

    #[test]
    fn a_brush_takes_the_plants_inside_it() {
        let volume = volume(100);
        let taken = under_brush(&volume, Vec3::new(40.0, 0.0, 1.0), 9.0, 1.0);
        assert_eq!(taken.len(), 5, "{taken:?}");
        assert!(under_brush(&volume, Vec3::new(40.0, 0.0, 1.0), 9.0, 0.0).is_empty());
    }
}
