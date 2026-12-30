//! A volume's plant types: the meshes its file holds, which the brush puts down. A type is added
//! at the end of the table, so no plant's number or kind changes, and is written with the level
//! like a painted plant.

use pulsar_scene_model::attachments::{enabled_components_of, is_enabled, owner_of};
use pulsar_scene_model::shown::is_shown;
use pulsar_scenedb::{Entity, World};

use super::*;

/// The most types one volume's file is given from the editor.
pub const MAX_VOLUME_TYPES: usize = 256;

/// Why a type was not added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddTypeError {
    /// The volume's file is not loaded (yet, or it cannot be read).
    NotLoaded,
    /// The file already holds this mesh.
    Held,
    /// The file holds [`MAX_VOLUME_TYPES`] types.
    Full,
}

impl FoliageVolume {
    /// Adds `kind` to the types of the volume's file.
    pub fn add_type(&mut self, kind: StoredType) -> Result<(), AddTypeError> {
        if self.types.iter().any(|held| held.mesh == kind.mesh) {
            return Err(AddTypeError::Held);
        }
        if self.types.len() >= MAX_VOLUME_TYPES {
            return Err(AddTypeError::Full);
        }
        let edit = self.edit_mut().ok_or(AddTypeError::NotLoaded)?;
        // The base is shared with the loaded file: its records are copied once here.
        edit.journal.push(shared::Change::Type {
            kind: kind.clone(),
            present: true,
        });
        Arc::make_mut(&mut edit.base).types.push(kind);
        edit.added_types += 1;
        edit.unsaved = true;
        edit.revision += 1;
        edit.pending = true;
        self.flush_edits();
        Ok(())
    }

    /// Takes back the type `mesh` added last: only while it is the last of the table and no plant
    /// is of it, so every other plant keeps its kind.
    pub fn remove_added_type(&mut self, mesh: &str) -> bool {
        self.flush_edits();
        if self.kind_counts.last().is_some_and(|&plants| plants > 0) {
            return false;
        }
        let last = self.types.last().is_some_and(|kind| kind.mesh == mesh);
        let Some(edit) = self.edit.as_mut().map(Arc::make_mut) else {
            return false;
        };
        if !last || edit.added_types == 0 || edit.file != self.file {
            return false;
        }
        if let Some(kind) = Arc::make_mut(&mut edit.base).types.pop() {
            edit.journal.push(shared::Change::Type {
                kind,
                present: false,
            });
        }
        edit.added_types -= 1;
        // The file may have been saved with it.
        edit.unsaved = true;
        edit.revision += 1;
        edit.pending = true;
        self.flush_edits();
        true
    }
}

/// The volume a type is added to, as the brush chooses one to paint on: the selected object's,
/// else the first shown one.
pub fn type_target(world: &World) -> Option<Entity> {
    let selected = world.selected_entity();
    let mut found = None;
    for (entity, _) in world.query::<&FoliageVolume>() {
        if !is_enabled(world, entity) {
            continue;
        }
        let Some(owner) = owner_of(world, entity).filter(|owner| is_shown(world, *owner)) else {
            continue;
        };
        if Some(owner) == selected {
            return Some(entity);
        }
        found = found.or(Some(entity));
    }
    found
}

/// The volume of object `object` that names `file`.
pub fn volume_naming(world: &World, object: &str, file: &str) -> Option<Entity> {
    let owner = world.entity_for(object)?;
    enabled_components_of::<FoliageVolume>(world, owner)
        .into_iter()
        .find(|(_, volume)| volume.file == file)
        .map(|(instance, _)| instance)
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_foliage_api::PlacedInstance;

    fn kind(mesh: &str) -> StoredType {
        StoredType {
            mesh: mesh.into(),
            materials: String::new(),
            radius: 1.0,
            height: 2.0,
        }
    }

    fn empty() -> FoliageVolume {
        FoliageVolume {
            enabled: true,
            file: "a.foliage".into(),
            key: StoredLayerKey(42),
            cell_edge: 128.0,
            ..Default::default()
        }
    }

    #[test]
    fn a_type_added_to_an_empty_file_is_saved_and_takes_plants() {
        let mut volume = empty();
        assert_eq!(volume.add_type(kind("a.mesh")), Ok(()));
        assert_eq!(volume.add_type(kind("a.mesh")), Err(AddTypeError::Held));
        assert_eq!(volume.types.len(), 1);
        assert_eq!(volume.kind_counts.as_ref(), [0]);
        assert_ne!(volume.key, StoredLayerKey(42), "a new type table");
        let edit = volume.edit.as_ref().unwrap();
        let layer = edit.edits.apply(&edit.base);
        assert!(edit.unsaved);
        assert_eq!(StoredFoliage::decode(&layer.encode()), Ok(layer));

        let edit = volume.edit.as_mut().map(Arc::make_mut).unwrap();
        let plant = PlacedInstance::upright(0, [1.0, 0.0, 1.0], 0.0, 1.0);
        assert!(edit.edits.add(&edit.base, [plant]).is_ok());
    }

    #[test]
    fn only_an_added_type_without_plants_is_taken_back() {
        let mut volume = empty();
        assert!(!volume.remove_added_type("a.mesh"));
        volume.add_type(kind("a.mesh")).unwrap();
        volume.add_type(kind("b.mesh")).unwrap();
        assert!(!volume.remove_added_type("a.mesh"), "not the last");
        assert!(volume.remove_added_type("b.mesh"));
        assert!(volume.remove_added_type("a.mesh"));
        assert!(volume.types.is_empty());
        assert_eq!(volume.key, StoredLayerKey(42), "the file's table again");
    }
}
