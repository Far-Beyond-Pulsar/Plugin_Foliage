use engine_class_derive::engine_class;

#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("General", category_color = "#F4C542")]
pub struct GeneralFoliageProps {
    #[property(category = "General")]
    pub enabled: bool,
    /// Instances per square metre at full density weight.
    #[property(min = 0.0, max = 2048.0, step = 1.0, category = "General")]
    pub density: f32,
    /// Moves this type's patches. 0: they follow its colours, height, blades
    /// and ground, so changing those moves them too.
    #[serde(default)]
    #[property(min = 0.0, max = 65535.0, step = 1.0, category = "General")]
    pub seed: u32,
}

impl Default for GeneralFoliageProps {
    fn default() -> Self {
        Self {
            enabled: true,
            density: 256.0,
            seed: 0,
        }
    }
}
