//! The Clade budget: how many clusters the stored plants drawn as Clades (`helio_mesh_api::OWNED_COMPOSED`)
//! may ask of the virtual-geometry run that draws them.
//!
//! The run's cull holds a fixed number of clusters a bin and drops what arrives past it. It coarsens its cut
//! until the bins fit, which works only while the coarsest cut fits. So the stored cull keeps the plants whose
//! coarsest cut does, nearest first (`shaders/stored_cull.wgsl`, `cs_clade`), counted in the clusters the
//! meshes publish for each type (`OwnedComposedRow::placement_clusters`, `proxy_clusters`); the plants past it
//! are listed far, as their impostors.
//!
//! The budget is a share of what one bin holds (`VgRunOffers::cluster_capacity`, asked of the run each frame),
//! which `foliage.clade_max_clusters` can only lower ([`clade_clusters`]).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use glam::DVec3;

/// What a Clade is drawn as and the fewest clusters it costs (`//!use helio_foliage_clade`): the one rule the
/// cull counts by and the expansion draws by.
pub const CLADE_FORM_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use helio_foliage_clade", "../shaders/clade_form.wgsl");

/// Bins of distance the Clades are counted in (`CLADE_BINS` of `stored_cull.wgsl`).
pub const CLADE_BINS: u32 = 1024;
/// Words of the budget buffer (`clade` of the shader): the Clades listed near by the last cut (candidates),
/// the clusters asked for and those of the plants kept, this frame.
pub const CLADE_LISTED: u32 = 2 * CLADE_BINS;
pub const CLADE_ASKED: u32 = CLADE_LISTED + 1;
pub const CLADE_KEPT: u32 = CLADE_LISTED + 2;
/// The cut: the first bin whose plants are not drawn as Clades. The one word kept from frame to frame; those
/// before it are cleared each frame.
pub const CLADE_CUT: u32 = CLADE_LISTED + 3;
/// Words before the candidates.
pub const CLADE_WORDS: u32 = CLADE_CUT + 1;
/// Candidates the buffer holds (4 bytes each, 4 MiB): as many as the near list they go to. A Clade past it is
/// listed far.
pub const CLADE_CANDIDATES: u32 = helio_foliage_api::STORED_NEAR_LIST_CAPACITY;
/// A candidate is an index in the visible list, with its bin from this bit up.
pub const CLADE_CANDIDATE_BIN_SHIFT: u32 = 22;

const _: () = assert!(helio_foliage_api::VISIBLE_CAPACITY <= 1 << CLADE_CANDIDATE_BIN_SHIFT);
const _: () = assert!(CLADE_BINS <= 1 << (32 - CLADE_CANDIDATE_BIN_SHIFT));

/// The share of a bin the budget may take is one over this. The budget counts each plant at its coarsest, so
/// what is left of the bin is what the cut has for detail; and the run's cull lets its cut refine again only
/// while the fullest bin is under half full, so with the coarsest cut under half, it can always come back.
pub const CLADE_BIN_DIVISOR: u32 = 2;

/// The clusters the Clades of a frame may cost at their coarsest, all in one bin: the share of `capacity` (the
/// clusters one bin of the run holds, 0 where no run draws them) they may take, or `limit`
/// (`foliage.clade_max_clusters`, 0: not set) where that is less.
pub fn clade_clusters(limit: u32, capacity: u32) -> u32 {
    let most = capacity / CLADE_BIN_DIVISOR;
    if limit == 0 {
        most
    } else {
        limit.min(most)
    }
}

/// What the stored cull and the virtual-geometry expansion share so that the Clades' rows stay within
/// what the device can bind. The cluster budget bounds the parts the run walks, not the object rows a
/// frame writes (one a material section of every placement); where those pass the device's buffer
/// limit, the cluster budget is lowered, so the nearest plants keep their Clade and the rest are listed
/// far, never an arbitrary plant left out.
#[derive(Clone, Debug)]
pub struct CladeRowBudget(Arc<RowShared>);

#[derive(Debug)]
struct RowShared {
    /// The clusters of the Clades the cull kept, as last read back.
    kept: AtomicU32,
    /// The most clusters the rows allow; `u32::MAX`: no limit.
    cap: AtomicU32,
    /// Read-backs still to pass over, after the cap was lowered: they count rows of the old cap.
    hold: AtomicU32,
}

/// Read-backs passed over after the cap is lowered.
const CAP_SETTLES: u32 = 4;

impl Default for CladeRowBudget {
    fn default() -> Self {
        Self(Arc::new(RowShared {
            kept: AtomicU32::new(0),
            cap: AtomicU32::new(u32::MAX),
            hold: AtomicU32::new(0),
        }))
    }
}

impl CladeRowBudget {
    /// The most clusters the Clades may cost for their rows to fit (`u32::MAX`: any).
    pub fn cap(&self) -> u32 {
        self.0.cap.load(Ordering::Relaxed)
    }

    /// What the cull kept as Clades, in clusters.
    pub fn set_kept(&self, clusters: u32) {
        self.0.kept.store(clusters, Ordering::Relaxed);
    }

    /// Follows the object rows a frame asked for (`asked`) against what the device holds (`limit`).
    pub fn follow_rows(&self, asked: u32, limit: u32) {
        let hold = self.0.hold.load(Ordering::Relaxed);
        if hold > 0 {
            self.0.hold.store(hold - 1, Ordering::Relaxed);
            return;
        }
        let held = self.cap();
        let cap = row_capped(held, self.0.kept.load(Ordering::Relaxed), asked, limit);
        if cap < held {
            self.0.hold.store(CAP_SETTLES, Ordering::Relaxed);
        }
        self.0.cap.store(cap, Ordering::Relaxed);
    }
}

/// The cluster cap after a frame that kept `kept` clusters of Clades and asked for `asked` object rows of
/// the `limit` there are, under the cap `cap`. Over the limit: what would have asked for seven eighths of
/// it. Under five eighths: an eighth more, until no cap is left. Between: unchanged, so no plant changes
/// form twice.
pub fn row_capped(cap: u32, kept: u32, asked: u32, limit: u32) -> u32 {
    if asked > limit {
        if kept == 0 {
            return cap;
        }
        let fits = u64::from(kept) * u64::from(limit) * 7 / 8 / u64::from(asked);
        return u32::try_from(fits).unwrap_or(u32::MAX).min(cap);
    }
    if asked == 0 {
        u32::MAX
    } else if asked < limit / 8 * 5 {
        cap.saturating_add(cap / 8 + 1)
    } else {
        cap
    }
}

/// How far, in metres, the eye goes before the Clades' distances are measured from where it is. Under this a
/// moving camera (a drift, a sway, a head) changes no plant's distance, so a plant at the budget's edge keeps
/// its form; a plant is ordered wrongly by at most this, which is less than a plant is wide.
pub const CLADE_EYE_STEP: f64 = 1.0;

/// The point the Clades' distances are measured from, in world space, for an eye at `eye`: `held`, the last
/// one, until the eye is [`CLADE_EYE_STEP`] away from it.
pub fn held_eye(held: Option<DVec3>, eye: DVec3) -> DVec3 {
    held_within(held, eye, CLADE_EYE_STEP)
}

/// `held`, until `eye` is more than `step` metres away from it: then `eye`.
pub(crate) fn held_within(held: Option<DVec3>, eye: DVec3, step: f64) -> DVec3 {
    held.filter(|held| held.distance_squared(eye) <= step * step)
        .unwrap_or(eye)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever a bin holds and whatever the setting, the budget fits the bin with the margin: the plants
    /// drawn as Clades cannot overflow it at their coarsest. The setting only lowers it.
    #[test]
    fn the_budget_always_fits_a_bin_and_the_setting_only_lowers_it() {
        for capacity in [0, 1, 16, 4096, 1 << 20] {
            let default = clade_clusters(
                crate::FoliageSettings::default().clade_max_clusters,
                capacity,
            );
            assert_eq!(
                default,
                capacity / CLADE_BIN_DIVISOR,
                "by default what the bin allows"
            );
            for limit in [0, 1, 1000, 1 << 19, u32::MAX] {
                assert!(
                    clade_clusters(limit, capacity) <= default,
                    "{limit} of {capacity}"
                );
            }
        }
        assert_eq!(clade_clusters(1000, 1 << 20), 1000);
        assert_eq!(clade_clusters(0, 0), 0, "no run: no Clade");
        // The uniform carries it as a float: exact for every budget.
        assert_eq!(
            (clade_clusters(0, 1 << 20) - 1) as f32 as u32,
            (1 << 19) - 1
        );
    }

    /// Rows within the device's limit cap nothing. Past it the cap is what fits, it holds while the rows
    /// sit near the limit, and it lifts again when they fall well under.
    #[test]
    fn the_rows_cap_the_clusters_only_past_the_device_s_limit() {
        assert_eq!(
            row_capped(u32::MAX, 1000, 500, 800),
            u32::MAX,
            "within the limit: no cap"
        );
        assert_eq!(
            row_capped(u32::MAX, 1000, 1600, 800),
            437,
            "half of seven eighths"
        );
        assert_eq!(row_capped(437, 437, 700, 800), 437, "near the limit: held");
        assert!(row_capped(437, 437, 400, 800) > 437, "well under: raised");
        assert_eq!(
            row_capped(437, 437, 0, 800),
            u32::MAX,
            "nothing asked: no cap"
        );
        assert_eq!(
            row_capped(u32::MAX, 0, 900, 800),
            u32::MAX,
            "no Clade kept: the rows are not the Clades'"
        );

        let budget = CladeRowBudget::default();
        assert_eq!(budget.cap(), u32::MAX);
        budget.set_kept(1000);
        budget.follow_rows(1600, 800);
        assert_eq!(budget.cap(), 437);
        // The read-backs of the frames drawn under the old cap lower nothing more.
        for _ in 0..CAP_SETTLES {
            budget.follow_rows(1600, 800);
            assert_eq!(budget.cap(), 437);
        }
    }

    /// A camera that drifts or sways within a step measures from the same point, so no plant moves in the
    /// order; one that travels takes a new point a step at a time, and does not go back for a small return.
    #[test]
    fn the_eye_is_held_until_the_camera_is_a_step_away() {
        let start = DVec3::new(6_371_000.0, 2.0, -40.0);
        let mut held = held_eye(None, start);
        assert_eq!(held, start, "the first eye is taken as it is");
        for i in 0..200 {
            let sway = DVec3::new(
                (f64::from(i) * 0.37).sin(),
                0.1,
                (f64::from(i) * 0.21).cos(),
            ) * 0.6;
            held = held_eye(Some(held), start + sway);
            assert_eq!(held, start, "a sway of under a step");
        }
        let far = start + DVec3::X * 1.5;
        held = held_eye(Some(held), far);
        assert_eq!(held, far);
        assert_eq!(
            held_eye(Some(held), far - DVec3::X * 0.9),
            far,
            "a small return does not flip it back"
        );
    }
}
