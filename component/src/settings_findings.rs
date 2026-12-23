//! What the Problems panel says about foliage settings that contradict each other.

use std::sync::atomic::{AtomicU32, Ordering};

use helio_pass_foliage_place::{FOLIAGE, FoliageSettings};
use pulsar_findings::{Action, Category, Finding, Location, SettingsWindow, Severity};

/// One host's findings about the settings, published when the settings change and withdrawn with it.
pub(crate) struct SettingsFindings {
    source: String,
    seen: Option<(FoliageSettings, bool)>,
}

impl Default for SettingsFindings {
    fn default() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            source: format!("Foliage settings#{}", NEXT.fetch_add(1, Ordering::Relaxed)),
            seen: None,
        }
    }
}

impl SettingsFindings {
    /// `plants`: whether the level has a stored layer whose near trees are to be drawn leaf by leaf.
    pub(crate) fn update(&mut self, settings: &FoliageSettings, plants: bool) {
        if self.seen.as_ref() == Some(&(*settings, plants)) {
            return;
        }
        self.seen = Some((*settings, plants));
        pulsar_findings::publish(&self.source, findings(settings, plants));
    }
}

impl Drop for SettingsFindings {
    fn drop(&mut self) {
        pulsar_findings::publish(&self.source, Vec::new());
    }
}

fn finding(key: &'static str, severity: Severity, title: &str, detail: String) -> Finding {
    Finding::new(
        format!("settings:{key}"),
        Category::Project,
        severity,
        title,
    )
    .detail(detail)
    .subject(FOLIAGE.title)
    .location(Location::Setting {
        window: SettingsWindow::Project,
        namespace: engine_state::settings::NS_PROJECT.into(),
        owner: FOLIAGE.key.into(),
        key: key.into(),
    })
    .action(
        "Open Foliage settings",
        Action::OpenSettings {
            window: SettingsWindow::Project,
            page: Some(FOLIAGE.title.into()),
        },
    )
}

fn findings(settings: &FoliageSettings, plants: bool) -> Vec<Finding> {
    let mut found = Vec::new();
    if !settings.enabled {
        return found;
    }
    if plants && !settings.near_geometry {
        found.push(finding(
            "near_geometry",
            Severity::Warning,
            "A foliage layer asks for near trees leaf by leaf, but Full Trees Up Close is off",
            "The layer has Virtual Geometry on, but with Full Trees Up Close off every tree is its flat stand-in, \
             however close you are. Turn Full Trees Up Close on, or Virtual Geometry off on the layer."
                .into(),
        ));
    }
    if settings.thin_size > 0.0 && settings.thin_size <= settings.far_point_size {
        found.push(finding(
            "thin_size",
            Severity::Info,
            "Fewer Plants Below does nothing",
            format!(
                "It is {} display pixels, and plants narrower than {} are already drawn as dots (Dots Below), which \
                 are never thinned. Raise it above Dots Below, or set it to 0.",
                settings.thin_size, settings.far_point_size
            ),
        ));
    }
    if settings.stored_occlusion && settings.impostor_depth_bands < 2 {
        found.push(finding(
            "stored_occlusion",
            Severity::Info,
            "Skip Plants Behind Plants does nothing with one Near-to-Far Step",
            "It draws the nearest steps first and checks the later ones against them, so it needs at least two. \
             Raise Near-to-Far Steps, or turn it off."
                .into(),
        ));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(settings: FoliageSettings, plants: bool) -> Vec<String> {
        findings(&settings, plants)
            .into_iter()
            .map(|f| f.key)
            .collect()
    }

    #[test]
    fn only_settings_that_contradict_each_other_are_reported() {
        let fine = FoliageSettings::default();
        assert!(keys(fine, true).is_empty());
        let flat = FoliageSettings {
            near_geometry: false,
            ..fine
        };
        assert!(
            keys(flat, false).is_empty(),
            "a choice, while no layer asks for more"
        );
        assert_eq!(keys(flat, true), ["settings:near_geometry"]);
        assert_eq!(
            keys(
                FoliageSettings {
                    thin_size: 2.0,
                    ..fine
                },
                false
            ),
            ["settings:thin_size"]
        );
        assert!(
            keys(
                FoliageSettings {
                    thin_size: 8.0,
                    ..fine
                },
                false
            )
            .is_empty()
        );
        let one_step = FoliageSettings {
            stored_occlusion: true,
            impostor_depth_bands: 1,
            ..fine
        };
        assert_eq!(keys(one_step, false), ["settings:stored_occlusion"]);
        assert!(
            keys(
                FoliageSettings {
                    enabled: false,
                    ..one_step
                },
                true
            )
            .is_empty()
        );
    }
}
