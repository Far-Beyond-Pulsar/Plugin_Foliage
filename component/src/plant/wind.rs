use engine_class_derive::engine_class;

#[engine_class(no_register, clone, debug, serialize, deserialize)]
#[category("Wind", category_color = "#7EE787")]
#[serde(default)]
pub struct WindFoliageProps {
    /// Per-band wind gain: trunk sway.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Wind")]
    pub trunk_sway: f32,
    /// Per-band wind gain: branch flutter.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Wind")]
    pub branch_flutter: f32,
    /// Per-band wind gain: leaf jitter.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Wind")]
    pub leaf_jitter: f32,
    /// How little feet and wheels press it down, and how soon it stands again. At 1 it lies flat
    /// and takes five minutes, at 6 a sixth of both.
    #[property(min = 0.0, max = 100.0, step = 0.1, category = "Wind")]
    pub interaction_stiffness: f32,
    /// Sway in the level's global wind (World Settings), scaled per band
    /// above. Off: this component's own wind (below) applies instead. A
    /// level without a global wind uses the components' own wind.
    #[property(category = "Wind")]
    pub use_global_wind: bool,
    /// Whether this component's own wind blows (speed 0 when off).
    #[property(category = "Wind")]
    pub wind_enabled: bool,
    /// World-space wind direction (need not be normalised).
    #[property(category = "Wind")]
    pub wind_direction: [f32; 3],
    /// Base wind speed in m/s.
    #[property(min = 0.0, max = 30.0, step = 0.1, category = "Wind")]
    pub wind_speed: f32,
    /// Peak additional sway during a gust, as a multiple of the base amplitude.
    #[property(min = 0.0, max = 10.0, step = 0.01, category = "Wind")]
    pub gust_amplitude: f32,
    /// Gust rate in Hz.
    #[property(min = 0.0, max = 5.0, step = 0.01, category = "Wind")]
    pub gust_frequency: f32,
    /// Spatial frequency of the gust noise in 1/m.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Wind")]
    pub turbulence_scale: f32,
}

impl Default for WindFoliageProps {
    fn default() -> Self {
        Self {
            trunk_sway: 0.0,
            branch_flutter: 0.35,
            leaf_jitter: 1.0,
            interaction_stiffness: 6.0,
            use_global_wind: true,
            wind_enabled: true,
            wind_direction: [1.0, 0.0, 0.35],
            wind_speed: 2.0,
            gust_amplitude: 0.6,
            gust_frequency: 0.25,
            turbulence_scale: 0.05,
        }
    }
}
