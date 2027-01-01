//! What the foliage plugin registers for the editor (the `editor` feature):
//! the Foliage tool mode, and the level wind's Create entry
//! and World Settings section.

use foliage_editor::labels;
use foliage_editor::level_editor::{self, wind};
use ui_level_editor::extend::{
    CreateEntry, Interaction, KeptEdits, LevelComponentSection, SaveHook, SharedEdits,
    ToolModeRegistration, UnsavedEdits,
};

/// Everything the plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Foliage mode ────────────────────────────────────────────────────────

    // The Foliage tool mode: the brush over the volumes' meshes.
    p.add(ToolModeRegistration {
        origin: p.origin(),
        id: "foliage.mode",
        order: 30,
        make: level_editor::foliage_mode,
    });

    // ── Assets ──────────────────────────────────────────────────────────────

    // The meshes and materials of a layer's plants: a package brings them, and deleting one says
    // who uses it.
    p.add(pulsar_content::AssetReferenceReader {
        origin: p.origin(),
        extension: "foliage",
        read: foliage_component::stored::named_assets,
    });

    // Packaging makes the impostors of the plants, with the materials they have in the layer: a
    // game cannot, and draws no distant plant without one.
    p.add(asset_preparation::PlacingClass {
        origin: p.origin(),
        class_name: foliage_component::FOLIAGE_VOLUME_CLASS_NAME,
        places: |project, volume| {
            let plants = foliage_component::stored::plants_as_meshes(project, volume)?;
            Ok(plants
                .into_iter()
                .map(|data| asset_preparation::Placed {
                    class_name: foliage_component::stored_level::MESH_CLASS.into(),
                    data,
                })
                .collect())
        },
    });

    // ── Edited plants ───────────────────────────────────────────────────────

    // A brush stroke (paint, scatter, replace, erase) is one undo step once done.
    p.add(Interaction {
        origin: p.origin(),
        id: "foliage.stroke",
        in_progress: level_editor::stroke::in_progress,
        finish: level_editor::stroke::finish,
    });

    // Deleted, moved, painted and erased plants go to the volumes' files with the level.
    p.add(SaveHook {
        origin: p.origin(),
        id: "foliage.plants",
        before_save: |scene, _level| foliage_component::stored::save_edits(scene),
    });

    p.add(UnsavedEdits {
        origin: p.origin(),
        id: "foliage.plants",
        pending: |scene| foliage_component::stored::has_unsaved_edits(scene).then_some("foliage"),
    });

    // Autosave and the hand-over to the next editor keep them too.
    p.add(KeptEdits {
        origin: p.origin(),
        id: "foliage.plants",
        keep: foliage_component::stored::keep_unsaved,
        restore: foliage_component::stored::restore_unsaved,
    });

    // In a shared level session, everyone's plant edits reach everyone.
    p.add(SharedEdits {
        origin: p.origin(),
        id: "foliage.plants",
        sharing: foliage_component::stored::set_shared_session,
        take: foliage_component::stored::take_shared_changes,
        apply: foliage_component::stored::apply_shared_change,
        state: foliage_component::stored::shared_state,
        sub_objects: foliage_component::stored::has_shared_sub_objects,
    });

    // ── The level's wind ────────────────────────────────────────────────────

    // Create > Wind: the level's global wind.
    p.add(CreateEntry {
        origin: p.origin(),
        id: "wind",
        menu_label: Some(wind::wind_menu_label),
        environment_label: None,
        quick_add: None,
        offered: None,
        order: 310,
        create: wind::create_wind,
    });

    // The wind's World Settings section (and its place in the environment
    // mixer): its properties, or a button that creates it.
    p.add(LevelComponentSection {
        origin: p.origin(),
        title: labels::wind_title,
        sidebar_title: labels::wind_sidebar_title,
        sidebar_missing: labels::wind_sidebar_missing,
        order: 10,
        class_name: foliage_component::WIND_CLASS_NAME,
        find: foliage_component::level_wind,
        missing_note: labels::wind_missing_note,
        create_label: labels::create_wind,
        create: wind::create_wind,
        describe: wind::describe_wind,
    });
}
