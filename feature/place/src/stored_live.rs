//! The stored foliage settings that apply to the next frame ([`StoredLive`]).
//!
//! A pass built from [`FoliageSettings`] holds the values its graph was built with: a change rebuilds the
//! graph off the frame, which takes seconds, and one made while it builds starts it again. The settings here
//! are only numbers the passes hand their shaders, so the passes ask for them every frame instead
//! (`helio_settings::live`), and a change draws in the next one.

use std::sync::Arc;

use crate::FoliageSettings;

/// The values, as the passes use them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoredLiveValues {
    /// `foliage.clade_max_clusters`; 0: what the run's bins allow ([`crate::clade_clusters`]).
    pub clade_max_clusters: u32,
    /// `foliage.clade_placement_depth_cull`.
    pub clade_placement_depth_cull: bool,
    /// `foliage.fill_missing_stand_ins`.
    pub fill_missing_stand_ins: bool,
    /// `foliage.thin_size`, in render pixels ([`Self::at_scale`]); 0: off.
    pub thin_pixels: f32,
    /// `foliage.far_point_size`, in render pixels ([`Self::at_scale`]); 0: no far point, and the passes that draw them leave the frame.
    pub point_pixels: f32,
}

impl From<&FoliageSettings> for StoredLiveValues {
    fn from(settings: &FoliageSettings) -> Self {
        Self {
            clade_max_clusters: settings.clade_max_clusters,
            clade_placement_depth_cull: settings.clade_placement_depth_cull,
            fill_missing_stand_ins: settings.fill_missing_stand_ins,
            thin_pixels: settings.thin_size,
            point_pixels: settings.far_point_size,
        }
    }
}

impl StoredLiveValues {
    /// These values for frames rendered at `scale` of the display's resolution: the settings' sizes on
    /// screen are in display pixels, the passes' in the pixels they draw.
    pub fn at_scale(self, scale: f32) -> Self {
        Self { thin_pixels: self.thin_pixels * scale, point_pixels: self.point_pixels * scale, ..self }
    }
}

/// Where the passes read [`StoredLiveValues`]. A host whose settings change while the renderer runs puts one
/// in its renderer's configuration ([`Self::from_source`]); without it the passes read the values the graph
/// was built with ([`Self::fixed`]).
#[derive(Clone)]
pub struct StoredLive(Arc<dyn Fn() -> StoredLiveValues + Send + Sync>);

impl StoredLive {
    /// Reads `source`, asked a few times a frame.
    pub fn from_source(source: impl Fn() -> StoredLiveValues + Send + Sync + 'static) -> Self {
        Self(Arc::new(source))
    }

    /// Always the values of `settings`, for frames rendered at `scale` of the display's resolution.
    pub fn fixed(settings: &FoliageSettings, scale: f32) -> Self {
        let values = StoredLiveValues::from(settings).at_scale(scale);
        Self::from_source(move || values)
    }

    /// The values now.
    pub fn get(&self) -> StoredLiveValues {
        (self.0)()
    }
}

impl Default for StoredLive {
    fn default() -> Self {
        Self::fixed(&FoliageSettings::default(), 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_settings::{Applies, Value};

    /// The settings the passes ask for every frame are the ones the host is told not to rebuild for, and a
    /// change of any of them reaches the values.
    #[test]
    fn the_live_settings_are_the_ones_the_passes_ask_for() {
        // The front page's choices are live by themselves: what follows them rebuilds or not.
        let live: Vec<&str> = crate::FOLIAGE
            .settings
            .iter()
            .filter(|s| s.advanced && s.applies == Applies::Live)
            .map(|s| s.key)
            .collect();
        assert_eq!(live, ["clade_max_clusters", "fill_missing_stand_ins", "clade_placement_depth_cull", "far_point_size", "thin_size"]);
        let defaults = StoredLiveValues::from(&FoliageSettings::default());
        for key in live {
            let other = match crate::FOLIAGE.setting(key).expect("listed").default {
                Value::Bool(on) => Value::Bool(!on),
                _ => Value::Number(7.0),
            };
            let changed = crate::FOLIAGE.resolve(|k| (k == key).then(|| other.clone()));
            assert!(changed.same_graph(&crate::FOLIAGE.defaults()), "`{key}` rebuilds the graph");
            assert_ne!(StoredLiveValues::from(&FoliageSettings::from_settings(&changed)), defaults, "`{key}` reaches nothing");
        }
    }

    /// A plant becomes a point at the same width on the display at every render scale.
    #[test]
    fn sizes_follow_the_display() {
        let settings = FoliageSettings { thin_size: 8.0, far_point_size: 4.0, ..Default::default() };
        let half = StoredLive::fixed(&settings, 0.5).get();
        assert_eq!((half.thin_pixels, half.point_pixels), (4.0, 2.0));
        assert_eq!(half.clade_max_clusters, settings.clade_max_clusters);
    }

    /// The source is asked each time: a change is seen by every clone without a new graph.
    #[test]
    fn a_change_is_read_the_next_time() {
        let settings = Arc::new(std::sync::Mutex::new(FoliageSettings::default()));
        let held = Arc::clone(&settings);
        let live = StoredLive::from_source(move || StoredLiveValues::from(&*held.lock().unwrap()));
        let pass = live.clone();
        assert_eq!(pass.get(), StoredLive::default().get());
        settings.lock().unwrap().clade_max_clusters = 500;
        assert_eq!(pass.get().clade_max_clusters, 500);
    }
}
