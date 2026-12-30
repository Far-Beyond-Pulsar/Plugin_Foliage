//! The level's global wind (Pulsar-Native #1123): one wind every foliage
//! component sways in, each foliage type by its own per-band response
//! (a plant type's trunk sway, branch flutter and leaf jitter).
//!
//! A level has at most one (`engine_backend::scene::level_rules`), edited
//! in World Settings like the sky. The wind is a world-space direction and
//! speed with a travelling gust; the owner object's transform does not
//! move it. A foliage component may still blow in its own wind instead
//! (`use_global_wind` off), and a level without a global wind uses the
//! components' own wind.
//!
//! SceneDB derives a `GlobalWindSourceRow` (`environment_rows`) from the
//! authored value; the environment join places it as the foliage passes'
//! wind row (`"foliage_wind"`).
//!
//! Its gusts travel, for all that it blows about ([`step`]): the renderer's
//! frame has them from here (`helio_frame_api::wind`), and a game asks
//! `pulsar_air`.

mod blowing;
#[cfg(feature = "gpu")]
mod row;
mod script;
#[cfg(feature = "gpu")]
pub(crate) use blowing::Word;
pub use blowing::{WindBlows, actor as wind_actor, carried, step};
pub use script::Squall;

use engine_class_derive::{engine_class, world_component};

/// The class name scripts and level files use.
pub const WIND_CLASS_NAME: &str = "WindComponent";

#[engine_class(category = "Rendering", clone, debug, serialize, deserialize)]
#[category("Wind", category_color = "#7EE787")]
#[serde(default)]
pub struct WindComponent {
    #[property(category = "Wind")]
    pub enabled: bool,
    /// Where the sky's weather is simulated, the wind is the weather's: its
    /// direction and speed where the player is. The gusts then go as much
    /// faster as it blows harder than the speed below.
    #[property(category = "Wind")]
    pub follows_weather: bool,
    /// World-space direction the wind blows toward (need not be
    /// normalised).
    #[property(category = "Wind")]
    pub direction: [f32; 3],
    /// Base wind speed in m/s; 0 is calm.
    #[property(min = 0.0, max = 60.0, step = 0.1, category = "Wind")]
    pub speed: f32,
    /// What the strongest gust adds to the wind, as a multiple of it.
    #[property(min = 0.0, max = 10.0, step = 0.01, category = "Wind")]
    pub gust_amplitude: f32,
    /// Gusts per second, at one place. With their size it says how fast they
    /// travel.
    #[property(min = 0.0, max = 5.0, step = 0.01, category = "Wind")]
    pub gust_frequency: f32,
    /// How close the gusts are, in 1/m: 0.05 is one every 20 m, larger makes
    /// them smaller, 0 makes every plant gust together.
    #[property(min = 0.0, max = 2.0, step = 0.01, category = "Wind")]
    pub turbulence_scale: f32,
    /// The weather's wind, m/s, while this follows it ([`step`]). No level has
    /// it.
    #[serde(skip)]
    pub weathers: Option<glam::Vec3>,
}

impl Default for WindComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            follows_weather: true,
            direction: [1.0, 0.0, 0.35],
            speed: 2.0,
            gust_amplitude: 0.6,
            gust_frequency: 0.25,
            turbulence_scale: 0.05,
            weathers: None,
        }
    }
}

impl WindComponent {
    /// The wind that it is now: the weather's while it follows that, or its own.
    pub fn now(&self) -> pulsar_air::Wind {
        let direction = glam::Vec3::from_array(self.direction).normalize_or(glam::Vec3::X);
        let speed = self.speed.max(0.0);
        let weathers = self.weathers.filter(|_| self.follows_weather);
        // Gusts go with the air: half as fast in half the wind.
        let faster = weathers
            .filter(|_| speed > 0.0)
            .map_or(1.0, |wind| wind.length() / speed);
        pulsar_air::Wind {
            velocity: weathers.unwrap_or(direction * speed),
            gust_amplitude: self.gust_amplitude.max(0.0),
            gust_frequency: self.gust_frequency.max(0.0) * faster,
            gust_size: helio_foliage_api::gust_size(self.turbulence_scale),
        }
    }
}

// The plugin's root crate registers the class (`submit_world_component!`).
#[world_component]
impl WindComponent {}
