//! "Convert trees to foliage volumes": plant objects (one mesh on an otherwise empty object,
//! the rules of `foliage_component::stored_level`) become stored layers with a volume each, as
//! one undo step. The selection is converted, or the whole level with nothing selected. The
//! foliage files stay when the step is undone.

use std::collections::HashSet;

use foliage_component::stored_level::{PlantRules, extract, mesh_size, write_layers};
use pulsar_scenedb::World;
use serde_json::{Map, Value, json};
use ui_level_editor::LevelEditorState;
use ui_level_editor::commands::CommandResult;
use ui_level_editor::extend::ExtensionCommand;
use ui_level_editor::scene_edit::{ObjectType, SceneObjectData, Transform, components, objects};

pub struct ConvertTrees;

/// The objects that may be plants: the selection (or all), holding one mesh and nothing else.
fn candidates(world: &World) -> Vec<String> {
    let selected = objects::selected_object_ids(world);
    let ids = if selected.is_empty() {
        objects::get_all_objects(world)
            .into_iter()
            .map(|object| object.id)
            .collect()
    } else {
        selected
    };
    ids.into_iter()
        .filter(|id| components::get_component_class_names(world, id) == ["StaticMeshComponent"])
        .collect()
}

impl ExtensionCommand for ConvertTrees {
    fn label(&self) -> String {
        rust_i18n::t!("LevelEditor.Undo.ConvertFoliage").to_string()
    }

    fn scope(&self, world: &World) -> Vec<String> {
        candidates(world)
    }

    fn apply(self: Box<Self>, state: &mut LevelEditorState) -> CommandResult {
        let Some(root) = engine_state::get_project_path() else {
            return CommandResult::noop("No project is open");
        };
        let root = std::path::PathBuf::from(root);
        let Some(level) = state.scene.current_scene.clone() else {
            return CommandResult::noop("Save the level before converting its trees");
        };
        // The level as the converter reads it, holding only the candidates.
        let ids = candidates(&state.scene.world());
        let mut listed = Vec::new();
        let mut records_by_id = Map::new();
        {
            let world = state.scene.world();
            for id in &ids {
                let Some(object) = objects::get_object(&world, id) else {
                    continue;
                };
                let records = components::get_components(&world, id);
                let (Ok(object), Ok(records)) =
                    (serde_json::to_value(object), serde_json::to_value(records))
                else {
                    continue;
                };
                listed.push(object);
                records_by_id.insert(id.clone(), records);
            }
        }
        let held: HashSet<String> = records_by_id.keys().cloned().collect();
        let mut document = json!({ "objects": listed, "components": records_by_id });
        let size = |mesh: &str| mesh_size(&root, mesh);
        let extracted = extract(&mut document, &PlantRules::default(), None, &size);
        if extracted.layers.is_empty() {
            return CommandResult::noop("No object here is a plant");
        }
        let kept: HashSet<&str> = document["objects"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|object| object.get("id").and_then(Value::as_str))
            .collect();
        // Only what the converter read: an object it was not given stays.
        let gone: Vec<String> = ids
            .iter()
            .filter(|id| held.contains(id.as_str()) && !kept.contains(id.as_str()))
            .cloned()
            .collect();
        // The files first: nothing of the level changes unless they are all written.
        let files = match write_layers(&root, &level, &extracted.layers) {
            Ok(files) => files,
            Err(error) => {
                tracing::error!("Could not write the foliage files: {error}");
                return CommandResult::noop("The foliage files could not be written");
            }
        };
        // The volumes first: the plant objects go only once every file has its volume.
        let mut added = Vec::new();
        {
            let mut world = state.scene.world_mut();
            for (category, file) in files {
                let id = objects::add_object(
                    &mut world,
                    SceneObjectData {
                        id: String::new(),
                        name: format!("Foliage: {category}"),
                        object_type: ObjectType::Empty,
                        transform: Transform::default(),
                        visible: true,
                        locked: false,
                        parent: None,
                        children: vec![],
                        scene_path: String::new(),
                        props: Default::default(),
                        component_instances: None,
                    },
                    None,
                );
                let attached = !id.is_empty()
                    && components::add_component_value(
                        &mut world,
                        &id,
                        foliage_component::FOLIAGE_VOLUME_CLASS_NAME,
                        Some(Box::new(foliage_component::FoliageVolume::naming(file))),
                    )
                    .is_some();
                if !id.is_empty() {
                    added.push(id);
                }
                if !attached {
                    for id in &added {
                        objects::remove_object(&mut world, id);
                    }
                    return CommandResult::noop("A foliage volume could not be added");
                }
            }
            for id in &gone {
                objects::remove_object(&mut world, id);
            }
        }
        let first = added.first().cloned();
        let mut affected = gone;
        affected.extend(added);
        state.scene.select_object(first);
        state.scene.pending_selection_sync = true;
        state.scene.bump_revision(true);
        tracing::info!(
            "Converted {} plants into {} foliage volumes",
            extracted.moved,
            extracted.layers.len()
        );
        CommandResult::ok(affected)
    }

    fn describe(&self) -> String {
        "ConvertTrees".into()
    }
}
