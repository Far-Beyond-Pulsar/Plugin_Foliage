//! The Foliage tool's state (a plugin state of the level editor,
//! `ui_level_editor::extend::PluginState`). What the brush paints with is in the volumes
//! (`foliage_component::stored::PlantBrushRule`); this is only the tool: its action, size and
//! which meshes are left out of a stroke. None of it is saved with the level.

use std::collections::BTreeSet;

/// A brush density multiplier, 0 to 1. A newtype so `Default` is 1: a bare `f32` field
/// would default to 0 and silently paint nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushDensity(pub f32);

impl Default for BrushDensity {
    fn default() -> Self {
        Self(1.0)
    }
}

impl BrushDensity {
    pub fn set(&mut self, value: f32) {
        self.0 = value.clamp(0.0, 1.0);
    }
}

/// Foliage brush action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FoliageTool {
    /// Fills the brush to each mesh's density, a drag at a time.
    #[default]
    Paint,
    /// Drops the meshes at random, a click at a time.
    Scatter,
    /// Turns the plants under the brush into the selected mesh.
    Replace,
    Erase,
}

/// The foliage tool's configuration state.
#[derive(Clone, Debug)]
pub struct FoliageDomain {
    pub radius_m: f32,
    pub tool: FoliageTool,
    /// Applied on top of each mesh's density (0 paints nothing).
    pub paint_density: BrushDensity,
    /// The share of the plants inside the brush an erase stroke removes.
    pub erase_density: BrushDensity,
    /// Meshes a paint or scatter stroke leaves out.
    pub skipped: BTreeSet<String>,
    /// The mesh a replace stroke turns plants into.
    pub selected: Option<String>,
    /// A brush stroke's button is down.
    pub stroking: bool,
    /// Metres between plants placed along a spline.
    pub along_spacing_m: f32,
    /// Metres they stand to the right of the curve (negative: left).
    pub along_offset_m: f32,
    /// Each stands up to this many metres either side of that.
    pub along_jitter_m: f32,
}

impl Default for FoliageDomain {
    fn default() -> Self {
        Self {
            radius_m: 4.0,
            tool: FoliageTool::default(),
            paint_density: BrushDensity::default(),
            erase_density: BrushDensity::default(),
            skipped: BTreeSet::new(),
            selected: None,
            stroking: false,
            along_spacing_m: 4.0,
            along_offset_m: 0.0,
            along_jitter_m: 0.0,
        }
    }
}

impl FoliageDomain {
    pub fn set_radius(&mut self, radius: f32) {
        self.radius_m = radius.clamp(1.0, 64.0);
    }

    pub fn set_along_spacing(&mut self, spacing: f32) {
        self.along_spacing_m = spacing.clamp(0.25, 100.0);
    }

    pub fn set_along_offset(&mut self, offset: f32) {
        self.along_offset_m = offset.clamp(-50.0, 50.0);
    }

    pub fn set_along_jitter(&mut self, jitter: f32) {
        self.along_jitter_m = jitter.clamp(0.0, 20.0);
    }

    /// Put `mesh` in or out of paint and scatter strokes.
    pub fn toggle(&mut self, mesh: &str) {
        if !self.skipped.remove(mesh) {
            self.skipped.insert(mesh.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erase_and_paint_density_default_to_full_strength() {
        let domain = FoliageDomain::default();
        assert_eq!((domain.paint_density.0, domain.erase_density.0), (1.0, 1.0));
    }

    #[test]
    fn a_mesh_toggles_out_and_back_in() {
        let mut domain = FoliageDomain::default();
        domain.toggle("a.mesh");
        assert!(domain.skipped.contains("a.mesh"));
        domain.toggle("a.mesh");
        assert!(domain.skipped.is_empty());
    }
}
