//! Foliage (`pulsar.foliage`): the editor crate -- the Foliage tool mode (the
//! brush over the meshes the level's volumes hold) and the level's global wind
//! (its Create entry and World Settings section) ([`level_editor`]), over the
//! plugin's component crate. It registers nothing itself: the plugin's root
//! crate (`foliage_plugin`, with its `editor` feature) submits these through
//! the level editor's extension points. The inspector edits the components
//! through their reflected properties.

// The level editor UI's text (`locales/`).
rust_i18n::i18n!("locales", fallback = "en");

/// The names the level editor shows for this plugin's entries.
pub mod labels;
pub mod level_editor;

// A volume's draw distances edit as cards (a type attachment, no origin: it stays with the type it hints).
ui_common::register_reflected_list_editor!(foliage_component::stored::PlantDrawDistance);
ui_common::register_reflected_list_editor!(foliage_component::PlantType);
ui_common::register_reflected_list_editor!(foliage_component::stored::PlantBrushRule);
