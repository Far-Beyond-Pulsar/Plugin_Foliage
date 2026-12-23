//! A stored layer's canopy as coarse volumes for the ray-traced scene (`helio_mesh_api::CanopyVolumes`):
//! one box a cell, from the cell's own bounds, so global illumination's rays meet the forest (bounce
//! light, are blocked) without an entity or a ray-scene instance a plant.
//!
//! A cell's box covers its footprint (grown by the types' mean radius, crowns reach over the edge)
//! and, from the plants' bases to the highest point, the part where leaves are: a cell holding tall
//! plants has open trunk space under its crown, so its box starts a [`CANOPY_BASE_FRACTION`] of the
//! way up; a cell of low plants (shrubs, ferns, rocks) is solid from the ground. Its density is the
//! share of the footprint the plants' discs cover (`count * pi * r^2 / edge^2`, at most one), with `r`
//! the mean radius of the layer's types: an estimate from the cell's count alone, so building the
//! summary reads the cells and never the plants. A cell with a density under [`MIN_DENSITY`] is left
//! out. Its crowns (`CanopyVolume::crowns`, what hides the sky from the ground) are the same discs'
//! area per area of ground, not capped, spread over the box's grown footprint so that neighbouring
//! boxes, which overlap by the radius, add up to the plants' own area.
//!
//! A cell is also summarised finer, [`SUBDIVISIONS`] x [`SUBDIVISIONS`] boxes from where its plants
//! actually stand, so the darkening under a forest follows its density (clearings, edges) rather than
//! stepping at the cell's edges: a whole cell is one density, and neighbouring cells of 150 and 900
//! trees made square blocks on the ground seen from above. The fine boxes go to the canopy cover grid
//! (`CanopyVolumeSource::fine_volumes_near`, a top-down splat, cheap per box); the ray scene traces the
//! cell boxes as before (it keeps only its nearest volumes, so far forest keeps its reach). Each fine
//! box is grown by the plants' mean radius like a cell's, so neighbours overlap and feather.
//!
//! The summary is built the first time the ray scene asks (a level without ray tracing pays
//! nothing) and kept; asking walks the cells in range. The fine boxes read each plant's position once.

use std::sync::{Arc, OnceLock};

use helio_foliage_api::{StoredCell, StoredInstance, StoredType};
use helio_mesh_api::{CanopyVolume, CanopyVolumeSource, volume_within};

/// How far up a tall cell's box starts, of the way from the plants' bases to its highest point.
pub const CANOPY_BASE_FRACTION: f32 = 0.35;
/// Plants taller than this (metres, base to top of the cell) leave open trunk space under their crown.
pub const TALL_CELL: f32 = 4.0;
/// Cells that cover less than this of their footprint are not traced.
pub const MIN_DENSITY: f32 = 0.02;
/// A cell's fine boxes on a side (a 128 m cell: 32 m boxes).
pub const SUBDIVISIONS: usize = 4;

/// The volume of `cell` with plants of mean radius `mean_radius`, or none for a cell with no
/// canopy to speak of.
pub fn cell_volume(cell: &StoredCell, mean_radius: f32) -> Option<CanopyVolume> {
    if cell.edge <= 0.0 {
        return None;
    }
    let east = (f64::from(cell.coord[0]) + 0.5) * f64::from(cell.edge);
    let north = (f64::from(cell.coord[1]) + 0.5) * f64::from(cell.edge);
    area_volume(cell, cell.count, [east, north], cell.edge, mean_radius)
}

/// The volume of `count` plants of mean radius `mean_radius` on the square of side `side` centred at
/// `centre` (east, north) inside `cell`, with the cell's heights.
fn area_volume(
    cell: &StoredCell,
    count: u32,
    centre: [f64; 2],
    side: f32,
    mean_radius: f32,
) -> Option<CanopyVolume> {
    if count == 0 || side <= 0.0 {
        return None;
    }
    let area = side * side;
    let crowns = count as f32 * std::f32::consts::PI * mean_radius * mean_radius / area;
    let density = crowns.min(1.0);
    if density < MIN_DENSITY {
        return None;
    }
    let height = (cell.top_y - cell.min_y).max(0.0);
    let base = if height >= TALL_CELL {
        cell.min_y + height * CANOPY_BASE_FRACTION
    } else {
        cell.min_y
    };
    let top = cell.top_y.max(base + 0.1);
    let half_edge = side * 0.5 + mean_radius;
    let [east, north] = centre;
    Some(CanopyVolume {
        center: [east, f64::from(base + top) * 0.5, north],
        half_extents: [half_edge, (top - base) * 0.5, half_edge],
        density,
        // Over the footprint the box covers (grown by the radius), as the density is over the cell's.
        crowns: crowns * area / (4.0 * half_edge * half_edge),
    })
}

/// The mean radius of a layer's types (one when it has none).
pub fn mean_radius(types: &[StoredType]) -> f32 {
    if types.is_empty() {
        return 1.0;
    }
    types.iter().map(|t| t.radius.max(0.0)).sum::<f32>() / types.len() as f32
}

/// `cell`'s fine boxes from its plants (`plants`, the layer's records, `cell.first` onwards).
pub fn fine_volumes(
    cell: &StoredCell,
    plants: &[StoredInstance],
    mean_radius: f32,
    out: &mut Vec<CanopyVolume>,
) {
    let n = SUBDIVISIONS;
    let mut counts = [0u32; SUBDIVISIONS * SUBDIVISIONS];
    let first = cell.first as usize;
    let end = (first + cell.count as usize).min(plants.len());
    for plant in plants.get(first..end).unwrap_or(&[]) {
        let ix = (usize::from(plant.x) * n / 65536).min(n - 1);
        let iz = (usize::from(plant.z) * n / 65536).min(n - 1);
        counts[iz * n + ix] += 1;
    }
    let side = cell.edge / n as f32;
    for iz in 0..n {
        for ix in 0..n {
            let east = f64::from(cell.coord[0]) * f64::from(cell.edge)
                + (ix as f64 + 0.5) * f64::from(side);
            let north = f64::from(cell.coord[1]) * f64::from(cell.edge)
                + (iz as f64 + 0.5) * f64::from(side);
            out.extend(area_volume(
                cell,
                counts[iz * n + ix],
                [east, north],
                side,
                mean_radius,
            ));
        }
    }
}

/// A layer's canopy, as the ray scene asks for it.
pub struct StoredCanopy {
    cells: Arc<[StoredCell]>,
    plants: Arc<[StoredInstance]>,
    radius: f32,
    volumes: OnceLock<Summary>,
}

/// Every cell's box, and its fine boxes (`fine[ranges[i]]` for cell `i`, empty for a cell left out).
struct Summary {
    coarse: Vec<(usize, CanopyVolume)>,
    fine: Vec<CanopyVolume>,
    ranges: Vec<std::ops::Range<usize>>,
}

impl StoredCanopy {
    pub fn new(
        cells: Arc<[StoredCell]>,
        plants: Arc<[StoredInstance]>,
        types: &[StoredType],
    ) -> Self {
        Self {
            cells,
            plants,
            radius: mean_radius(types),
            volumes: OnceLock::new(),
        }
    }

    fn summary(&self) -> &Summary {
        self.volumes.get_or_init(|| {
            let started = std::time::Instant::now();
            let mut summary = Summary {
                coarse: Vec::new(),
                fine: Vec::new(),
                ranges: Vec::with_capacity(self.cells.len()),
            };
            for (i, cell) in self.cells.iter().enumerate() {
                let start = summary.fine.len();
                if let Some(volume) = cell_volume(cell, self.radius) {
                    summary.coarse.push((i, volume));
                    fine_volumes(cell, &self.plants, self.radius, &mut summary.fine);
                }
                summary.ranges.push(start..summary.fine.len());
            }
            tracing::info!(
                cells = summary.coarse.len(),
                fine = summary.fine.len(),
                plants = self.plants.len(),
                ms = started.elapsed().as_secs_f64() * 1000.0,
                "stored canopy summary built"
            );
            summary
        })
    }

    /// Every cell's box, built on first use.
    pub fn volumes(&self) -> Vec<CanopyVolume> {
        self.summary()
            .coarse
            .iter()
            .map(|(_, volume)| *volume)
            .collect()
    }

    /// Whether the summary has been built (nothing asked: it has not).
    pub fn built(&self) -> bool {
        self.volumes.get().is_some()
    }
}

impl CanopyVolumeSource for StoredCanopy {
    fn revision(&self) -> u64 {
        // A layer's cells are fixed for the component's life: a new file is a new source.
        0
    }

    fn volumes_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<CanopyVolume>) {
        out.extend(
            self.summary()
                .coarse
                .iter()
                .map(|(_, v)| *v)
                .filter(|v| volume_within(v, eye, radius)),
        );
    }

    fn fine_volumes_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<CanopyVolume>) {
        let summary = self.summary();
        for (cell, volume) in &summary.coarse {
            if volume_within(volume, eye, radius) {
                out.extend(summary.fine[summary.ranges[*cell].clone()].iter().copied());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(coord: [i32; 2], count: u32, min_y: f32, top_y: f32) -> StoredCell {
        StoredCell {
            coord,
            first: 0,
            count,
            min_y,
            max_y: top_y,
            top_y,
            edge: 128.0,
        }
    }

    #[test]
    fn a_tall_cell_has_open_trunk_space_and_a_low_one_is_solid_from_the_ground() {
        let tall = cell_volume(&cell([0, 0], 2000, 100.0, 130.0), 3.0).expect("dense");
        let (base, top) = (
            tall.center[1] as f32 - tall.half_extents[1],
            tall.center[1] as f32 + tall.half_extents[1],
        );
        assert!(
            (base - (100.0 + 30.0 * CANOPY_BASE_FRACTION)).abs() < 1e-3,
            "base {base}"
        );
        assert!((top - 130.0).abs() < 1e-3);
        let low = cell_volume(&cell([0, 0], 5000, 100.0, 102.0), 1.0).expect("dense");
        assert!(
            (low.center[1] as f32 - low.half_extents[1] - 100.0).abs() < 1e-3,
            "from the ground"
        );
    }

    #[test]
    fn the_footprint_is_the_cells_grown_by_the_mean_radius_in_world_metres() {
        let v = cell_volume(&cell([2, -1], 1000, 0.0, 20.0), 4.0).expect("dense");
        assert_eq!(v.center[0], 2.5 * 128.0);
        assert_eq!(v.center[2], -0.5 * 128.0);
        assert_eq!(v.half_extents[0], 64.0 + 4.0);
        assert_eq!(v.half_extents[2], 64.0 + 4.0);
    }

    #[test]
    fn density_is_the_discs_share_of_the_footprint_and_never_over_one() {
        let sparse = cell_volume(&cell([0, 0], 100, 0.0, 20.0), 2.0).expect("above the floor");
        let expected = 100.0 * std::f32::consts::PI * 4.0 / (128.0 * 128.0);
        assert!((sparse.density - expected).abs() < 1e-5);
        assert_eq!(
            cell_volume(&cell([0, 0], 1_000_000, 0.0, 20.0), 2.0)
                .unwrap()
                .density,
            1.0
        );
    }

    #[test]
    fn crowns_are_the_discs_area_uncapped_over_the_grown_footprint() {
        let dense = cell_volume(&cell([0, 0], 2000, 0.0, 20.0), 4.0).expect("dense");
        let index = 2000.0 * std::f32::consts::PI * 16.0 / (128.0 * 128.0);
        assert!(
            index > 1.0 && dense.density == 1.0,
            "the density caps, the index does not"
        );
        let footprint = 4.0 * dense.half_extents[0] * dense.half_extents[2];
        assert!(
            (dense.crowns * footprint - index * 128.0 * 128.0).abs() < 1.0,
            "the crown area is kept"
        );
    }

    #[test]
    fn empty_and_barely_planted_cells_are_left_out() {
        assert!(cell_volume(&cell([0, 0], 0, 0.0, 20.0), 2.0).is_none());
        assert!(
            cell_volume(&cell([0, 0], 3, 0.0, 20.0), 2.0).is_none(),
            "under the density floor"
        );
    }

    #[test]
    fn a_flat_cell_still_has_a_box_of_some_height() {
        let v = cell_volume(&cell([0, 0], 3000, 50.0, 50.0), 2.0).expect("dense");
        assert!(v.half_extents[1] > 0.0);
    }

    #[test]
    fn the_mean_radius_is_the_types_and_one_without_any() {
        let t = |radius| StoredType {
            radius,
            ..Default::default()
        };
        assert_eq!(mean_radius(&[t(1.0), t(3.0)]), 2.0);
        assert_eq!(mean_radius(&[]), 1.0);
    }

    #[test]
    fn nothing_is_built_until_asked_and_only_cells_in_range_are_answered() {
        let cells: Arc<[StoredCell]> = Arc::from(vec![
            cell([0, 0], 2000, 0.0, 25.0),
            cell([100, 0], 2000, 0.0, 25.0),
            cell([1, 0], 0, 0.0, 0.0),
        ]);
        let plants: Arc<[StoredInstance]> = Arc::from(vec![StoredInstance::default(); 0]);
        let canopy = StoredCanopy::new(
            cells,
            plants,
            &[StoredType {
                radius: 3.0,
                height: 25.0,
                ..Default::default()
            }],
        );
        assert!(!canopy.built(), "a level that never traces pays nothing");
        let mut near = Vec::new();
        canopy.volumes_near([64.0, 10.0, 64.0], 200.0, &mut near);
        assert!(canopy.built());
        assert_eq!(
            near.len(),
            1,
            "the far cell and the empty one are not answered"
        );
        assert_eq!(
            canopy.volumes().len(),
            2,
            "the summary holds every planted cell"
        );
    }

    /// The fine boxes follow where the plants stand: a cell planted only in its west half gives boxes
    /// there and none in the east, and the fine boxes keep the cell's crown area.
    #[test]
    fn fine_boxes_follow_the_plants_and_keep_the_crown_area() {
        let plant = |x: u16, z: u16| StoredInstance {
            x,
            z,
            ..Default::default()
        };
        let mut plants = Vec::new();
        for i in 0..4000u32 {
            plants.push(plant((i * 7 % 32000) as u16, (i * 13 % 65000) as u16));
        }
        let c = StoredCell {
            coord: [0, 0],
            first: 0,
            count: 4000,
            min_y: 0.0,
            max_y: 20.0,
            top_y: 20.0,
            edge: 128.0,
        };
        let mut fine = Vec::new();
        fine_volumes(&c, &plants, 2.0, &mut fine);
        assert!(!fine.is_empty());
        assert!(
            fine.iter().all(|v| v.center[0] < 64.0),
            "no box over the empty east half"
        );
        let area = |v: &CanopyVolume| v.crowns * 4.0 * v.half_extents[0] * v.half_extents[2];
        let whole = cell_volume(&c, 2.0).unwrap();
        let total: f32 = fine.iter().map(area).sum();
        assert!(
            (total - area(&whole)).abs() / area(&whole) < 1e-3,
            "{total} vs {}",
            area(&whole)
        );
    }

    /// The ray scene gets a cell's box, the cover grid its fine boxes.
    #[test]
    fn traced_volumes_are_the_cells_and_the_cover_reads_the_fine_boxes() {
        let plants: Arc<[StoredInstance]> = Arc::from(
            (0..2000u32)
                .map(|i| StoredInstance {
                    x: (i * 31) as u16,
                    z: (i * 97) as u16,
                    ..Default::default()
                })
                .collect::<Vec<_>>(),
        );
        let near_cell = StoredCell {
            coord: [0, 0],
            first: 0,
            count: 2000,
            min_y: 0.0,
            max_y: 20.0,
            top_y: 25.0,
            edge: 128.0,
        };
        let far_cell = StoredCell {
            coord: [100, 0],
            ..near_cell
        };
        let canopy = StoredCanopy::new(
            Arc::from(vec![near_cell, far_cell]),
            plants,
            &[StoredType {
                radius: 3.0,
                ..Default::default()
            }],
        );
        let mut traced = Vec::new();
        canopy.volumes_near([64.0, 10.0, 64.0], 20_000.0, &mut traced);
        assert_eq!(traced.len(), 2, "one box a cell is traced");
        let mut fine = Vec::new();
        canopy.fine_volumes_near([64.0, 10.0, 64.0], 20_000.0, &mut fine);
        assert!(fine.len() > 2, "the cover grid gets the finer boxes");
    }
}
