//! A stored layer's canopy as coarse volumes for the canopy cover grid (`helio_mesh_api::CanopyVolumes`: what
//! the far sun and the canopy's sky occlusion read), from the cells' own bounds and where their plants stand.
//! The ray-traced scene meets the plants themselves ([`crate::ray_plants`]).
//!
//! A cell's box covers its footprint (grown by the types' mean radius, crowns reach over the edge)
//! and, from the plants' bases to the highest point, the part where leaves are: a cell holding tall
//! plants has open trunk space under its crown, so its box starts a [`CANOPY_BASE_FRACTION`] of the
//! way up; a cell of low plants (shrubs, ferns, rocks) is solid from the ground. Its density is the
//! share of the footprint the plants' discs cover (`count * pi * r^2 / edge^2`, at most one), with `r`
//! the mean radius of the layer's types: an estimate from the cell's count, each plant by its share
//! ([`canopy_share`], below). A cell with a density under [`MIN_DENSITY`] is left out. Its crowns
//! (`CanopyVolume::crowns`, what hides the sky from the ground) are the same discs' area per area of ground, not capped, spread over the box's grown footprint so that neighbouring
//! boxes, which overlap by the radius, add up to the plants' own area.
//!
//! What is offered is finer, [`SUBDIVISIONS`] x [`SUBDIVISIONS`] such boxes from where a cell's plants
//! actually stand, so the darkening under a forest follows its density (clearings, edges) rather than
//! stepping at the cell's edges: a whole cell is one density, and neighbouring cells of 150 and 900
//! trees made square blocks on the ground seen from above. Each fine box is grown by the plants' mean
//! radius like a cell's, so neighbours overlap and feather.
//!
//! Only what a point can stand under is canopy. Grass, moss and flowers are part of the ground's own
//! surface: the cover grid holds one bottom and top a cell and would take them for crowns up to the
//! cell's treetops. So each plant counts by how much of a crown it has over a point beside its stem
//! ([`canopy_share`]): nothing up to [`MIN_CANOPY_HEIGHT`], all of it from [`FULL_CANOPY_HEIGHT`] up, where
//! plants have open trunk space, and evenly between, by its own height and scale, so that of two
//! shrubs a little either side of a limit neither jumps.
//!
//! Plants that hang, on a cliff or a ledge, reach below their bases: their cell's box spans as much
//! below them as above, and what lies under it has all of their crowns over it.
//!
//! A kind with a draw distance (`FoliageVolume::draw_distances`) leaves the canopy where it leaves the
//! picture: the kinds that end alike are summarised together, apart from the others, and a box of theirs is as
//! dense as the share of its plants still drawn at its distance from the eye.
//!
//! The summary is built the first time the grid asks (a level without it pays nothing) and kept; asking
//! walks the cells in range. The fine boxes read each plant's position once.

use std::sync::{Arc, OnceLock};

use helio_foliage_api::{
    SCALE_STEPS, StoredCell, StoredForm, StoredInstance, StoredType, share_drawn,
};
use helio_mesh_api::{CanopyVolume, CanopyVolumeSource, volume_within};

/// How far up a tall cell's box starts, of the way from the plants' bases to its highest point.
pub const CANOPY_BASE_FRACTION: f32 = 0.35;
/// Plants taller than this (metres, base to top of the cell) leave open trunk space under their crown.
pub const TALL_CELL: f32 = 4.0;
/// Cells that cover less than this of their footprint are left out.
pub const MIN_DENSITY: f32 = 0.02;
/// Plants up to this tall (metres) are ground cover, not canopy. It is the least depth the cover grid's
/// readers resolve (`canopy_sky.wgsl`, `canopy_cover.wgsl`: a canopy is at least a metre deep).
pub const MIN_CANOPY_HEIGHT: f32 = 1.0;
/// Plants from this tall (metres) count as a whole crown. It is the height at which a cell's box leaves
/// the ground ([`TALL_CELL`]): from here on a person stands under the leaves, below it beside them.
pub const FULL_CANOPY_HEIGHT: f32 = TALL_CELL;
/// A cell's fine boxes on a side (a 128 m cell: 32 m boxes).
pub const SUBDIVISIONS: usize = 4;

/// The volume of `cell` with `count` crowns (its plants, each by its share) of mean radius
/// `mean_radius`, or none for a cell with no canopy to speak of.
pub fn cell_volume(cell: &StoredCell, count: f32, mean_radius: f32) -> Option<CanopyVolume> {
    if cell.edge <= 0.0 {
        return None;
    }
    let east = (f64::from(cell.coord[0]) + 0.5) * f64::from(cell.edge);
    let north = (f64::from(cell.coord[1]) + 0.5) * f64::from(cell.edge);
    area_volume(cell, count, [east, north], cell.edge, mean_radius)
}

/// The volume of `count` crowns of mean radius `mean_radius` on the square of side `side` centred at
/// `centre` (east, north) inside `cell`, with the cell's heights.
fn area_volume(
    cell: &StoredCell,
    count: f32,
    centre: [f64; 2],
    side: f32,
    mean_radius: f32,
) -> Option<CanopyVolume> {
    if count <= 0.0 || side <= 0.0 {
        return None;
    }
    let area = side * side;
    let crowns = count * std::f32::consts::PI * mean_radius * mean_radius / area;
    let density = crowns.min(1.0);
    if density < MIN_DENSITY {
        return None;
    }
    let height = (cell.top_y - cell.min_y).max(0.0);
    let base = if cell.form() == StoredForm::Free {
        // Plants that hang: as much of them below their bases as above.
        cell.min_y - (cell.top_y - cell.max_y).max(0.0)
    } else if height >= TALL_CELL {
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

/// How much of a crown a plant `height` metres tall is over what stands beside it, 0..=1: none for
/// ground cover ([`MIN_CANOPY_HEIGHT`]), all of one for a plant with open space under it
/// ([`FULL_CANOPY_HEIGHT`]).
pub fn canopy_share(height: f32) -> f32 {
    ((height - MIN_CANOPY_HEIGHT) / (FULL_CANOPY_HEIGHT - MIN_CANOPY_HEIGHT)).clamp(0.0, 1.0)
}

/// The share of a plant of `kind` at `scale`; a type that states no height is a crown.
fn type_share(kind: &StoredType, scale: f32) -> f32 {
    if kind.height > 0.0 {
        canopy_share(kind.height * scale)
    } else {
        1.0
    }
}

/// The mean radius of a layer's types, each by its share at scale 1 so that grass does not narrow the
/// trees' crowns (of all of them where none is a crown; one when it has none).
pub fn mean_radius(types: &[StoredType]) -> f32 {
    if types.is_empty() {
        return 1.0;
    }
    let (area, all) = types.iter().fold((0.0, 0.0), |(sum, all), t| {
        let share = type_share(t, 1.0);
        (sum + t.radius.max(0.0) * share, all + share)
    });
    if all > 0.0 {
        area / all
    } else {
        types.iter().map(|t| t.radius.max(0.0)).sum::<f32>() / types.len() as f32
    }
}

/// The kinds of a layer that stop being drawn at the same distance.
#[derive(Clone, Copy)]
pub struct KindsEnding<'a> {
    /// Every type of the layer.
    pub types: &'a [StoredType],
    /// Where each type's plants end (`helio_foliage_api::pack_draw_ends`); a type past it: at no distance.
    pub ends: &'a [u32],
    /// The end of the ones meant.
    pub at: u32,
}

impl KindsEnding<'_> {
    fn has(&self, kind: usize) -> bool {
        self.ends.get(kind).copied().unwrap_or(0) == self.at
    }

    /// How much of a crown `plant` is ([`canopy_share`]); none of another end's kinds.
    pub fn share(&self, plant: &StoredInstance) -> Option<f32> {
        let kind = usize::from(plant.kind);
        let scale = f32::from(plant.scale) / SCALE_STEPS;
        self.has(kind).then(|| {
            self.types
                .get(kind)
                .map_or(1.0, |kind| type_share(kind, scale))
        })
    }
}

/// `cell`'s plants of `kinds` (`plants`, the layer's records), each with its share.
fn crowns<'a>(
    cell: &StoredCell,
    plants: &'a [StoredInstance],
    kinds: KindsEnding<'a>,
) -> impl Iterator<Item = (&'a StoredInstance, f32)> {
    cell.records(plants)
        .filter_map(move |plant| Some((plant, kinds.share(plant)?)))
}

/// `cell`'s fine boxes from its plants of `kinds` (`plants`, the layer's records), each
/// plant by its share ([`canopy_share`]).
pub fn fine_volumes(
    cell: &StoredCell,
    plants: &[StoredInstance],
    kinds: KindsEnding<'_>,
    mean_radius: f32,
    out: &mut Vec<CanopyVolume>,
) {
    let n = SUBDIVISIONS;
    let mut counts = [0f32; SUBDIVISIONS * SUBDIVISIONS];
    for (plant, share) in crowns(cell, plants, kinds) {
        let ix = (usize::from(plant.x) * n / 65536).min(n - 1);
        let iz = (usize::from(plant.z) * n / 65536).min(n - 1);
        counts[iz * n + ix] += share;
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

/// A layer's canopy, as the cover grid asks for it.
pub struct StoredCanopy {
    cells: Arc<[StoredCell]>,
    plants: Arc<[StoredInstance]>,
    types: Vec<StoredType>,
    /// Where each type's plants end, and the distinct ends of them.
    ends: Vec<u32>,
    parts: Vec<Part>,
    /// Stands for the contents (`keyed`).
    key: u128,
}

/// The kinds that end at one distance.
struct Part {
    /// `helio_foliage_api::pack_draw_ends`.
    ends: u32,
    /// Their crowns' mean radius.
    radius: f32,
    volumes: OnceLock<Arc<Summary>>,
    /// The summary of the source before this one, for the cells both have in.
    before: Option<Before>,
}

/// A summary and the cells it was made of.
#[derive(Clone)]
struct Before {
    cells: Arc<[StoredCell]>,
    summary: Arc<Summary>,
}

/// Each cell with a canopy, in the cells' order: its index, its box, and which of `fine` are its own.
struct Summary {
    cells: Vec<(usize, CanopyVolume, std::ops::Range<usize>)>,
    fine: Vec<CanopyVolume>,
}

impl Summary {
    /// Takes over cell `index` of `other`, if it has a canopy there.
    fn take_over(&mut self, other: &Summary, index: usize) {
        let Ok(at) = other.cells.binary_search_by_key(&index, |(at, ..)| *at) else {
            return;
        };
        let (_, volume, fine) = &other.cells[at];
        let start = self.fine.len();
        self.fine.extend_from_slice(&other.fine[fine.clone()]);
        self.cells.push((index, *volume, start..self.fine.len()));
    }
}

/// `volume` with the share of its plants still drawn where it stands from `eye`; none when too few are left.
fn still_drawn(volume: &CanopyVolume, ends: u32, eye: [f64; 3]) -> Option<CanopyVolume> {
    if ends == 0 {
        return Some(*volume);
    }
    let away = glam::DVec3::from_array(volume.center).distance(eye.into());
    let share = share_drawn(ends, away as f32);
    let density = volume.density * share;
    (density >= MIN_DENSITY).then_some(CanopyVolume {
        density,
        crowns: volume.crowns * share,
        ..*volume
    })
}

impl StoredCanopy {
    /// `ends`: where each type's plants stop being drawn (`helio_foliage_api::pack_draw_ends`), in the types'
    /// order; a type past the slice's end is drawn at any distance.
    pub fn new(
        cells: Arc<[StoredCell]>,
        plants: Arc<[StoredInstance]>,
        types: &[StoredType],
        ends: &[u32],
    ) -> Self {
        let mut ends = ends.to_vec();
        ends.resize(types.len(), 0);
        let mut distinct = ends.clone();
        distinct.sort_unstable();
        distinct.dedup();
        if distinct.is_empty() {
            distinct.push(0);
        }
        let parts = distinct
            .into_iter()
            .map(|at| {
                let of: Vec<StoredType> = types
                    .iter()
                    .zip(&ends)
                    .filter(|(_, end)| **end == at)
                    .map(|(kind, _)| kind.clone())
                    .collect();
                Part {
                    ends: at,
                    radius: mean_radius(&of),
                    volumes: OnceLock::new(),
                    before: None,
                }
            })
            .collect();
        Self {
            cells,
            plants,
            types: types.to_vec(),
            ends,
            parts,
            key: 0,
        }
    }

    /// Takes over what `before` summed of the cells that stay in: for the same layer with other cells
    /// in, never after an edit or with other types or draw distances.
    pub fn following(mut self, before: &StoredCanopy) -> Self {
        for (part, was) in self.parts.iter_mut().zip(&before.parts) {
            // One that was never asked passes on what it was given.
            part.before = match was.volumes.get() {
                Some(summary) => Some(Before {
                    cells: Arc::clone(&before.cells),
                    summary: Arc::clone(summary),
                }),
                None => was.before.clone(),
            };
        }
        self
    }

    /// Moves the revision when the contents are others: the ray scene keeps its boxes until then.
    pub fn keyed(mut self, key: u128) -> Self {
        self.key = key;
        self
    }

    fn summary<'a>(&self, part: &'a Part) -> &'a Summary {
        part.volumes.get_or_init(|| {
            let started = std::time::Instant::now();
            let mut summary = Summary {
                cells: Vec::new(),
                fine: Vec::new(),
            };
            let kinds = KindsEnding {
                types: &self.types,
                ends: &self.ends,
                at: part.ends,
            };
            // A layer of trees alone (whole crowns down to the smallest scale worth planting) that end alike needs
            // no look at its plants for a cell's count.
            let tall =
                self.parts.len() == 1 && self.types.iter().all(|t| type_share(t, 0.25) >= 1.0);
            for (index, cell) in self.cells.iter().enumerate() {
                let before = part.before.as_ref().filter(|before| {
                    let was_in = before.cells.get(index).is_some_and(|was| was.count > 0);
                    was_in && cell.count > 0
                });
                if let Some(before) = before {
                    summary.take_over(&before.summary, index);
                    continue;
                }
                let count = if tall {
                    cell.count as f32
                } else {
                    crowns(cell, &self.plants, kinds)
                        .map(|(_, share)| share)
                        .sum()
                };
                if let Some(volume) = cell_volume(cell, count, part.radius) {
                    let start = summary.fine.len();
                    fine_volumes(cell, &self.plants, kinds, part.radius, &mut summary.fine);
                    let range = start..summary.fine.len();
                    summary.cells.push((index, volume, range));
                }
            }
            tracing::info!(
                cells = summary.cells.len(),
                fine = summary.fine.len(),
                plants = self.plants.len(),
                ms = started.elapsed().as_secs_f64() * 1000.0,
                "stored canopy summary built"
            );
            Arc::new(summary)
        })
    }

    /// Every cell's box as planted.
    #[cfg(test)]
    fn volumes(&self) -> Vec<CanopyVolume> {
        self.parts
            .iter()
            .flat_map(|part| &self.summary(part).cells)
            .map(|(_, volume, _)| *volume)
            .collect()
    }

    /// Whether the summary has been built (nothing asked: it has not).
    pub fn built(&self) -> bool {
        self.parts.iter().any(|part| part.volumes.get().is_some())
    }
}

impl CanopyVolumeSource for StoredCanopy {
    fn revision(&self) -> u64 {
        // The contents (their key) and the draw distances: the ray scene keeps the old boxes until this
        // differs or the eye moves.
        let ends = crate::stored::ends_id(self.ends.iter().copied());
        ends ^ (self.key as u64) ^ (self.key >> 64) as u64
    }

    fn volumes_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<CanopyVolume>) {
        for part in &self.parts {
            let summary = self.summary(part);
            for (_, volume, fine) in &summary.cells {
                if volume_within(volume, eye, radius) {
                    let fine = &summary.fine[fine.clone()];
                    out.extend(fine.iter().filter_map(|v| still_drawn(v, part.ends, eye)));
                }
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

    /// Every kind of a layer without draw distances.
    fn all(types: &[StoredType]) -> KindsEnding<'_> {
        KindsEnding {
            types,
            ends: &[],
            at: 0,
        }
    }

    /// The cell's volume when all its plants are whole crowns.
    fn volume_of(cell: StoredCell, radius: f32) -> Option<CanopyVolume> {
        cell_volume(&cell, cell.count as f32, radius)
    }

    #[test]
    fn a_tall_cell_has_open_trunk_space_and_a_low_one_is_solid_from_the_ground() {
        let tall = volume_of(cell([0, 0], 2000, 100.0, 130.0), 3.0).expect("dense");
        let (base, top) = (
            tall.center[1] as f32 - tall.half_extents[1],
            tall.center[1] as f32 + tall.half_extents[1],
        );
        assert!(
            (base - (100.0 + 30.0 * CANOPY_BASE_FRACTION)).abs() < 1e-3,
            "base {base}"
        );
        assert!((top - 130.0).abs() < 1e-3);
        let low = volume_of(cell([0, 0], 5000, 100.0, 102.0), 1.0).expect("dense");
        assert!(
            (low.center[1] as f32 - low.half_extents[1] - 100.0).abs() < 1e-3,
            "from the ground"
        );
    }

    #[test]
    fn the_footprint_is_the_cells_grown_by_the_mean_radius_in_world_metres() {
        let v = volume_of(cell([2, -1], 1000, 0.0, 20.0), 4.0).expect("dense");
        assert_eq!(v.center[0], 2.5 * 128.0);
        assert_eq!(v.center[2], -0.5 * 128.0);
        assert_eq!(v.half_extents[0], 64.0 + 4.0);
        assert_eq!(v.half_extents[2], 64.0 + 4.0);
    }

    #[test]
    fn density_is_the_discs_share_of_the_footprint_and_never_over_one() {
        let sparse = volume_of(cell([0, 0], 100, 0.0, 20.0), 2.0).expect("above the floor");
        let expected = 100.0 * std::f32::consts::PI * 4.0 / (128.0 * 128.0);
        assert!((sparse.density - expected).abs() < 1e-5);
        assert_eq!(
            volume_of(cell([0, 0], 1_000_000, 0.0, 20.0), 2.0)
                .unwrap()
                .density,
            1.0
        );
    }

    #[test]
    fn crowns_are_the_discs_area_uncapped_over_the_grown_footprint() {
        let dense = volume_of(cell([0, 0], 2000, 0.0, 20.0), 4.0).expect("dense");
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
        assert!(volume_of(cell([0, 0], 0, 0.0, 20.0), 2.0).is_none());
        assert!(
            volume_of(cell([0, 0], 3, 0.0, 20.0), 2.0).is_none(),
            "under the density floor"
        );
    }

    #[test]
    fn a_flat_cell_still_has_a_box_of_some_height() {
        let v = volume_of(cell([0, 0], 3000, 50.0, 50.0), 2.0).expect("dense");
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
        let plants: Arc<[StoredInstance]> = Arc::from(
            (0..2000u32)
                .map(|i| StoredInstance {
                    x: (i * 31) as u16,
                    z: (i * 97) as u16,
                    scale: SCALE_STEPS as u16,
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
        let empty = StoredCell {
            coord: [1, 0],
            count: 0,
            ..near_cell
        };
        let canopy = StoredCanopy::new(
            Arc::from(vec![near_cell, far_cell, empty]),
            plants,
            &[StoredType {
                radius: 3.0,
                height: 25.0,
                ..Default::default()
            }],
            &[],
        );
        assert!(!canopy.built(), "a level that never asks pays nothing");
        let mut near = Vec::new();
        canopy.volumes_near([64.0, 10.0, 64.0], 200.0, &mut near);
        assert!(canopy.built());
        let mut whole = Vec::new();
        fine_volumes(
            &near_cell,
            &canopy.plants,
            all(&canopy.types),
            canopy.parts[0].radius,
            &mut whole,
        );
        assert!(whole.len() > 2);
        assert_eq!(
            near, whole,
            "the near cell's fine boxes, none of the far cell or the empty one"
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
        fine_volumes(&c, &plants, all(&[]), 2.0, &mut fine);
        assert!(!fine.is_empty());
        assert!(
            fine.iter().all(|v| v.center[0] < 64.0),
            "no box over the empty east half"
        );
        let area = |v: &CanopyVolume| v.crowns * 4.0 * v.half_extents[0] * v.half_extents[2];
        let whole = volume_of(c, 2.0).unwrap();
        let total: f32 = fine.iter().map(area).sum();
        assert!(
            (total - area(&whole)).abs() / area(&whole) < 1e-3,
            "{total} vs {}",
            area(&whole)
        );
    }

    /// Grass is ground, not a canopy over it: a layer of it offers no volume, and among trees only the
    /// trees count.
    #[test]
    fn ground_cover_is_no_canopy_and_does_not_thicken_the_trees_over_it() {
        let cell = StoredCell {
            coord: [0, 0],
            first: 0,
            count: 3000,
            // The relief of a hilly cell, far taller than the grass on it.
            min_y: 150.0,
            max_y: 164.0,
            top_y: 190.0,
            edge: 128.0,
        };
        let plants = |kind: fn(u32) -> u16| -> Arc<[StoredInstance]> {
            (0..3000u32)
                .map(|i| StoredInstance {
                    x: (i * 7919) as u16,
                    z: (i * 104_729) as u16,
                    kind: kind(i),
                    scale: SCALE_STEPS as u16,
                    ..Default::default()
                })
                .collect()
        };
        let plant = |radius, height| StoredType {
            radius,
            height,
            ..Default::default()
        };
        let (tree, grass) = (plant(4.0, 24.0), plant(1.7, 0.5));
        let volumes = |records, types: &[StoredType]| {
            let canopy = StoredCanopy::new(Arc::from(vec![cell]), records, types, &[]);
            let mut fine = Vec::new();
            canopy.volumes_near([64.0, 160.0, 64.0], 500.0, &mut fine);
            (canopy.volumes(), fine)
        };

        let (coarse, fine) = volumes(plants(|_| 0), std::slice::from_ref(&grass));
        assert!(
            coarse.is_empty() && fine.is_empty(),
            "a meadow shades nothing"
        );

        // One plant in three is a tree.
        let (coarse, fine) = volumes(plants(|i| u16::from(i % 3 != 0)), &[tree, grass]);
        assert_eq!(coarse, vec![cell_volume(&cell, 1000.0, 4.0).unwrap()]);
        let area = |v: &CanopyVolume| v.crowns * 4.0 * v.half_extents[0] * v.half_extents[2];
        let total: f32 = fine.iter().map(area).sum();
        assert!((total / area(&coarse[0]) - 1.0).abs() < 1e-3, "{total}");
    }

    /// No plant is on or off the canopy by a hair: a shrub's share grows with its own height, scale
    /// included, from nothing for ground cover to a whole crown for a small tree.
    #[test]
    fn a_shrubs_share_grows_with_its_height() {
        let shrub = |scale: f32| StoredInstance {
            scale: (scale * SCALE_STEPS) as u16,
            ..Default::default()
        };
        let types = [StoredType {
            radius: 1.0,
            height: 2.0,
            ..Default::default()
        }];
        let records = [0.25, 0.45, 0.55, 1.0, 1.5, 2.0, 3.0].map(shrub);
        let c = cell([0, 0], records.len() as u32, 0.0, 6.0);
        let shares: Vec<f32> = crowns(&c, &records, all(&types))
            .map(|(_, share)| share)
            .collect();
        assert_eq!(shares[..2], [0.0, 0.0], "ground cover");
        assert!(
            shares[2] > 0.0 && shares[2] < 0.05,
            "just over a metre: {}",
            shares[2]
        );
        assert!(shares.windows(2).all(|w| w[0] <= w[1]));
        assert!((shares[3] - 1.0 / 3.0).abs() < 1e-3);
        assert_eq!(shares[5..], [1.0, 1.0]);
    }

    /// A cell of hanging plants (two slots each) covers from under their tips to above their bases, and
    /// each of its plants counts once.
    #[test]
    fn hanging_plants_are_canopy_down_to_their_tips() {
        let types = vec![StoredType {
            radius: 3.0,
            height: 10.0,
            ..Default::default()
        }];
        let turn = glam::Quat::from_rotation_x(std::f32::consts::PI);
        let hanging = (0..400).map(|i| {
            let at = [f64::from(i % 20) * 6.0, 40.0, f64::from(i / 20) * 6.0];
            helio_foliage_api::PlacedInstance::new(0, at, turn, glam::Vec3::ONE)
        });
        let file = helio_foliage_api::StoredFoliage::build(128.0, types.clone(), hanging);
        assert_eq!((file.cells.len(), file.instances.len()), (1, 800));
        let canopy = StoredCanopy::new(
            Arc::from(file.cells.clone()),
            Arc::from(file.instances),
            &types,
            &[],
        );
        let [volume] = canopy.volumes()[..] else {
            panic!("one cell")
        };
        let bottom = volume.center[1] as f32 - volume.half_extents[1];
        assert!(bottom <= 30.0 && bottom > 25.0, "{bottom}");
        let whole = cell_volume(&file.cells[0], 400.0, 3.0).unwrap();
        assert!((volume.crowns - whole.crowns).abs() < 1e-5);
        let mut fine = Vec::new();
        canopy.volumes_near([64.0, 40.0, 64.0], 500.0, &mut fine);
        let area = |v: &CanopyVolume| v.crowns * 4.0 * v.half_extents[0] * v.half_extents[2];
        let total: f32 = fine.iter().map(area).sum();
        assert!((total / area(&volume) - 1.0).abs() < 1e-3, "{total}");
    }

    /// A kind with a draw distance thins out of the canopy over its fade and is gone past its end; the
    /// kinds without one keep theirs.
    #[test]
    fn a_kind_past_its_draw_distance_is_no_canopy() {
        let plants: Arc<[StoredInstance]> = (0..2000u32)
            .map(|i| StoredInstance {
                x: (i * 7919) as u16,
                z: (i * 104_729) as u16,
                kind: (i % 2) as u16,
                scale: SCALE_STEPS as u16,
                ..Default::default()
            })
            .collect();
        let tree = |radius| StoredType {
            radius,
            height: 20.0,
            ..Default::default()
        };
        let types = [tree(4.0), tree(2.0)];
        let cells: Arc<[StoredCell]> = Arc::from(vec![cell([0, 0], 2000, 0.0, 20.0)]);
        let packed = helio_foliage_api::pack_draw_ends(100.0, 300.0);
        let canopy = StoredCanopy::new(cells.clone(), plants.clone(), &types, &[0, packed]);
        let crowns_from = |away: f64| {
            let mut near = Vec::new();
            let eye = [64.0, canopy.volumes()[0].center[1] + away, 64.0];
            canopy.volumes_near(eye, 10_000.0, &mut near);
            // A kind's boxes are as wide as its crowns: the trees' of 4 m, then those of 2 m.
            [4.0, 2.0].map(|radius: f32| {
                let of_kind = near.iter().filter(|v| v.half_extents[0] == 16.0 + radius);
                of_kind
                    .map(|v| v.crowns * v.half_extents[0] * v.half_extents[2])
                    .sum::<f32>()
            })
        };
        let whole = |radius| {
            let of = cell_volume(&cells[0], 1000.0, radius).unwrap();
            of.crowns * of.half_extents[0] * of.half_extents[2]
        };
        let (large, small) = (whole(4.0), whole(2.0));
        let close = |found: f32, wanted: f32| (found / wanted - 1.0).abs() < 1e-3;
        let near = crowns_from(0.0);
        assert!(close(near[0], large) && close(near[1], small), "{near:?}");
        let half = crowns_from(200.0);
        assert!(
            close(half[0], large) && half[1] > small * 0.3 && half[1] < small * 0.5,
            "{half:?}"
        );
        let gone = crowns_from(300.0);
        assert!(close(gone[0], large) && gone[1] == 0.0, "{gone:?}");
        let unlimited = StoredCanopy::new(cells, plants, &types, &[]);
        assert_eq!(unlimited.revision(), 0);
        assert_ne!(canopy.revision(), 0, "the grid is made anew");
    }

    /// Cells that stay in are not summed again when others come.
    #[test]
    fn volumes_of_cells_that_stay_in_are_taken_over() {
        let types = vec![StoredType {
            radius: 3.0,
            height: 30.0,
            ..Default::default()
        }];
        let trees = (0..4000).map(|i| {
            let at = [
                f64::from(i % 100) + 0.5 + f64::from(i / 2000) * 128.0,
                1.0,
                f64::from(i / 100 % 20) * 6.0 + 0.5,
            ];
            helio_foliage_api::PlacedInstance::upright(0, at, 0.0, 1.0)
        });
        let file = helio_foliage_api::StoredFoliage::build(128.0, types.clone(), trees);
        assert_eq!(file.cells.len(), 2);
        let of = |cells: &[StoredCell]| {
            let plants: Arc<[StoredInstance]> = file.instances.clone().into();
            StoredCanopy::new(cells.to_vec().into(), plants, &types, &[])
        };
        let one_in = [file.cells[0], file.cells[1].placed_at(0, 0)];
        let before = of(&one_in).keyed(1);
        let first = before.volumes();
        assert_eq!(first.len(), 1);
        // A table that would sum the first cell otherwise: taken over, it is not looked at.
        let mut cells = file.cells.clone();
        cells[0].count /= 2;
        let after = of(&cells).keyed(2).following(&before);
        let both = after.volumes();
        assert_eq!((both.len(), both[0]), (2, first[0]));
        assert_ne!(of(&cells).volumes()[0], first[0]);
        assert_ne!(after.revision(), before.revision());
        // One that was not asked passes on what it was given.
        let unasked = of(&cells).following(&before);
        let last = of(&cells).following(&unasked);
        assert_eq!(last.volumes()[0], first[0]);
    }
}
