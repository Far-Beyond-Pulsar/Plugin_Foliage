//! A stored layer of a game, loaded by distance.
//!
//! The head of a version 4 file is read at once and kept ([`load_by_distance`]); the component
//! is bound with every cell of the file in its table and none of their plants. [`step`] then
//! reads the cells near a streaming source or a body and lays them into the component's
//! `instances` (`run`). A cell that is out has a count of 0, so whoever reads plants through
//! the cells, a shader or the CPU, meets none there.
//!
//! Cells stay as far as the plants are drawn: only where every type of the volume has a draw
//! distance is there a distance at which one is not missed. Otherwise all of them are read.
//! An edit needs the whole layer: it is read at once and stays ([`FoliageVolume::bring_all_in`]).
//!
//! The editor, and a file that cannot be read in parts or has no checksum per cell, load whole
//! ([`super::load`]).

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, MutexGuard, PoisonError};

use helio_foliage_api::{
    HEADER_BYTES, MAX_CELLS_PER_LAYER, StoredCell, StoredHead, StoredHeadRead, decode_head,
};
use pulsar_scenedb::AssetPayload;

use super::*;

mod pace;
mod pool;
mod run;
pub use run::*;
#[cfg(test)]
mod tests;

/// What is kept of a file whose cells are read as they are needed.
#[derive(Debug)]
pub struct StreamedFile {
    path: PathBuf,
    pub(crate) head: StoredHead,
    /// Cells whose records fail their checksum: nobody waits for them.
    damaged: Mutex<HashSet<usize>>,
    /// A read of it has failed, and that was said.
    unread: AtomicBool,
}

impl StreamedFile {
    /// The content key of the file: what the plants' numbers are counted over.
    pub(crate) fn key(&self) -> u128 {
        self.head.content_key()
    }

    /// Whether cell `index` of the file has plants that `cells`, the component's table, has not.
    fn lacks(&self, cells: &[StoredCell], index: usize) -> bool {
        self.head.cells[index].count > 0
            && cells.get(index).is_none_or(|cell| cell.count == 0)
            && !self.damaged().contains(&index)
    }

    fn damaged(&self) -> MutexGuard<'_, HashSet<usize>> {
        self.damaged.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The squares of the ground with plants that are not in.
    pub(crate) fn absent(&self, cells: &[StoredCell]) -> HashSet<[i32; 2]> {
        let out = (0..self.head.cells.len()).filter(|&index| self.lacks(cells, index));
        out.map(|index| self.head.cells[index].coord).collect()
    }
}

/// The payload of a file that loads by distance.
struct Payload(Arc<StreamedFile>);

/// The asset loader of a game: the head alone of a file that can be read in parts, and the whole
/// file of any other ([`super::load`]).
pub fn load_by_distance(source: &str) -> Result<AssetPayload, String> {
    match head_of(Path::new(source)) {
        Ok(Some(head)) => Ok(Arc::new(Payload(Arc::new(StreamedFile {
            path: source.into(),
            head,
            damaged: Mutex::default(),
            unread: AtomicBool::default(),
        })))),
        Ok(None) => super::load(source),
        Err(error) => Err(format!("'{source}': {error}")),
    }
}

/// The head of the file at `path`; `None` where it has to be read whole.
fn head_of(path: &Path) -> Result<Option<StoredHead>, String> {
    if !engine_fs::virtual_fs::open_read_streams(path) {
        return Ok(None);
    }
    let mut file = engine_fs::virtual_fs::open_read(path).map_err(|e| e.to_string())?;
    let mut first = Vec::new();
    let mut wanted = HEADER_BYTES;
    loop {
        let more = (wanted - first.len()) as u64;
        let read = file.by_ref().take(more).read_to_end(&mut first);
        if read.map_err(|e| e.to_string())? as u64 != more {
            // Too short for a head: the whole read says what is wrong with it.
            return Ok(None);
        }
        match decode_head(&first).map_err(|e| e.to_string())? {
            StoredHeadRead::Need(bytes) => wanted = bytes,
            StoredHeadRead::Whole => return Ok(None),
            StoredHeadRead::Head(head) if head.cells.len() > MAX_CELLS_PER_LAYER as usize => {
                return Ok(None);
            }
            StoredHeadRead::Head(head) => return Ok(Some(head)),
        }
    }
}

/// The bytes a head's payload holds, for the cache budget.
pub(super) fn head_size(payload: &AssetPayload) -> Option<usize> {
    let file = &payload.downcast_ref::<Payload>()?.0;
    Some(file.head.cells.len() * (helio_foliage_api::STORED_CELL_BYTES + 8))
}

/// Takes in a head ([`super::bind`]); false for a payload of the whole file.
pub(super) fn bind_head(component: &mut FoliageVolume, view: &pulsar_scenedb::AssetView) -> bool {
    let Some(payload) = view.payload::<Payload>() else {
        return false;
    };
    let file = Arc::clone(&payload.0);
    if component.keeps_edits(file.key()) {
        return true;
    }
    component.take_head(file);
    true
}

impl FoliageVolume {
    /// Loads `path` by distance as a game's loader would, over what the volume holds: for a test
    /// that draws a game's way in a build whose loader reads files whole, as the editor's.
    pub fn load_cells_by_distance(&mut self, path: &str) -> Result<(), String> {
        let payload = load_by_distance(path)?;
        let head = payload.downcast_ref::<Payload>();
        let head = head.ok_or_else(|| format!("'{path}' can only be read whole"))?;
        self.take_head(Arc::clone(&head.0));
        Ok(())
    }

    /// Binds the head: the file's cells and types with no plant in yet.
    pub(crate) fn take_head(&mut self, file: Arc<StreamedFile>) {
        let head = &file.head;
        self.key = StoredLayerKey(revised_key(file.key()));
        self.instances = Arc::from([]);
        self.cells = head.cells.iter().map(|cell| cell.placed_at(0, 0)).collect();
        self.types = Arc::new(head.types.clone());
        self.kind_counts = head.kind_counts.as_slice().into();
        self.cell_edge = head.cell_edge;
        self.stream = Some(file);
        self.lay_out_types();
        self.pick = Arc::default();
        self.bound_file.clone_from(&self.file);
    }

    /// Reads the whole layer of a volume that loads by distance, for what needs every plant, and
    /// keeps it. False, with the volume as it was, when the file cannot be read.
    pub(crate) fn bring_all_in(&mut self) -> bool {
        let Some(file) = &self.stream else {
            return true;
        };
        let source = file.path.to_string_lossy();
        let whole = super::load(&source);
        let whole = whole.as_ref().map(|p| p.downcast_ref::<LoadedFoliage>());
        match whole {
            // The numbers a game holds are counted over the file it was bound to.
            Ok(Some(layer)) if layer.key == file.key() => {
                self.key = StoredLayerKey(layer.key);
                self.instances = Arc::clone(&layer.instances);
                self.cells = Arc::clone(&layer.cells);
                self.stream = None;
                self.lay_out_types();
                self.pick = Arc::default();
                true
            }
            Ok(_) => {
                tracing::error!(
                    "'{source}' changed while it was played: its plants stay as they are"
                );
                false
            }
            Err(error) => {
                tracing::error!("the plants cannot be changed: {error}");
                false
            }
        }
    }
}
