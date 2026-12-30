//! A volume's file and its meshes, made from the Foliage panel: a new volume with an empty file
//! beside the level, and a mesh added to a volume's file for the brush to put down. An added
//! mesh is written with the level, as painted plants are, and each is one undo step.

use std::path::Path;

use foliage_component::FoliageVolume;
use foliage_component::stored::{AddTypeError, source_path, type_target, volume_naming};
use foliage_component::stored_level::{ExtractedLayer, size_of_bounds, write_layers};
use helio_foliage_api::{DEFAULT_CELL_EDGE, StoredFoliage, StoredType};
use pulsar_scene_model::SceneWorldExt as _;
use pulsar_scene_model::attachments::owner_of;
use ui_level_editor::LevelEditorState;
use ui_level_editor::commands::{CommandResult, TypedComponent};
use ui_level_editor::extend::{ExtensionUndo, add_object};
use ui_level_editor::scene_edit::{ObjectType, Transform};
use ui_level_editor::state::SceneDomain;

/// Name of the object [`new_volume`] adds.
const VOLUME_OBJECT_NAME: &str = "Foliage";

/// Adds a volume with an empty file of its own, `<level>_foliage.foliage` (numbered where that
/// exists), as one undo step, and selects it. Undoing it leaves the file on disk.
pub fn new_volume(state: &mut LevelEditorState) -> CommandResult {
    let Some(root) = engine_state::get_project_path() else {
        return CommandResult::noop("No project is open");
    };
    let Some(level) = state.scene.current_scene.clone() else {
        return CommandResult::noop("Save the level before adding a foliage volume");
    };
    let empty = ExtractedLayer {
        category: "foliage".into(),
        stored: StoredFoliage {
            cell_edge: DEFAULT_CELL_EDGE,
            ..StoredFoliage::default()
        },
        moved: 0,
    };
    let file = match write_layers(Path::new(&root), &level, &[empty]) {
        Ok(mut files) => match files.pop() {
            Some((_, file)) => file,
            None => return CommandResult::noop("The foliage file was not written"),
        },
        Err(error) => {
            tracing::error!("Could not write the foliage file: {error}");
            return CommandResult::noop("The foliage file could not be written");
        }
    };
    add_object(
        state,
        VOLUME_OBJECT_NAME,
        ObjectType::Empty,
        Transform::default(),
        vec![TypedComponent::new(FoliageVolume::naming(file))],
    )
}

/// Adds the native mesh `mesh` (project-relative) to the types of the volume the brush works on
/// ([`type_target`]), sized by the mesh's bounds.
pub fn add_mesh(state: &mut LevelEditorState, mesh: &str) -> Result<(), String> {
    let root = engine_state::get_project_path().ok_or("No project is open")?;
    let bounds =
        meshes_component::mesh_cache::read_local_bounds(Path::new(&source_path(&root, mesh)))
            .filter(|bounds| !bounds.is_empty)
            .ok_or_else(|| format!("'{mesh}' is not a mesh with geometry"))?;
    let (radius, height) =
        size_of_bounds(bounds.min, bounds.max).ok_or_else(|| format!("'{mesh}' has no height"))?;
    let kind = StoredType {
        mesh: mesh.to_string(),
        materials: String::new(),
        radius,
        height,
    };
    let (object, file) = {
        let mut world = state.scene.world_mut();
        let instance = type_target(&world).ok_or("No foliage volume to add the mesh to")?;
        let object = owner_of(&world, instance)
            .and_then(|owner| world.stable_id_of(owner).map(|id| id.to_string()))
            .ok_or("The foliage volume has no object")?;
        let mut volume = world
            .get_mut::<FoliageVolume>(instance)
            .ok_or("The foliage volume is gone")?;
        volume.add_type(kind.clone()).map_err(|error| match error {
            AddTypeError::NotLoaded => "The volume's foliage file is not loaded yet".to_string(),
            AddTypeError::Held => format!("The volume already has '{mesh}'"),
            AddTypeError::Full => "The volume's file holds no more meshes".to_string(),
        })?;
        (object, volume.file.clone())
    };
    state
        .scene
        .commit_extension_edit(Box::new(TypeUndo { object, file, kind }));
    state.scene.bump_revision(true);
    Ok(())
}

/// The undo step of an added mesh.
#[derive(Debug)]
struct TypeUndo {
    /// The volume's object and the file the mesh was added to.
    object: String,
    file: String,
    kind: StoredType,
}

impl TypeUndo {
    fn change(
        &self,
        scene: &mut SceneDomain,
        change: impl FnOnce(&mut FoliageVolume) -> bool,
    ) -> bool {
        let mut world = scene.world_mut();
        let Some(instance) = volume_naming(&world, &self.object, &self.file) else {
            return false;
        };
        world
            .get_mut::<FoliageVolume>(instance)
            .is_some_and(|mut volume| change(&mut volume))
    }
}

impl ExtensionUndo for TypeUndo {
    fn label(&self) -> String {
        rust_i18n::t!("LevelEditor.Undo.AddFoliageMesh").to_string()
    }
    fn undo(&mut self, scene: &mut SceneDomain) -> bool {
        self.change(scene, |volume| volume.remove_added_type(&self.kind.mesh))
    }
    fn redo(&mut self, scene: &mut SceneDomain) -> bool {
        self.change(scene, |volume| volume.add_type(self.kind.clone()).is_ok())
    }
}
