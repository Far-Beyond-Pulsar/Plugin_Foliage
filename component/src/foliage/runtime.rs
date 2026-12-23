//! Foliage reaches the foliage passes through its derived source row
//! (`environment_rows::FoliageSourceRow`), built from the mappings here.

use engine_class_derive::world_component;

use super::FoliageComponent;

// The plugin's root crate registers the class (`submit_world_component!`).
#[world_component]
impl FoliageComponent {}
