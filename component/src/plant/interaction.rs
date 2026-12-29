use engine_class_derive::engine_class;

#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Interaction", category_color = "#A78BFA", default_collapsed = true)]
pub struct InteractionFoliageProps {
    /// Whether it lies over under feet, wheels and bodies.
    #[property(category = "Interaction")]
    pub receives_interaction: bool,
}

impl Default for InteractionFoliageProps {
    fn default() -> Self {
        Self {
            receives_interaction: true,
        }
    }
}
