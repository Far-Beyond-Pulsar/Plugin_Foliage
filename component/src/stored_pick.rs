//! Viewport picking of a stored layer: the layer's cell grid answers a ray.
//!
//! A plant has no hitbox object. The layer already holds its plants in cells
//! (a box of ground, `min_y` to `top_y` high), so a ray walks the cells it
//! crosses and tests only those. The cost depends on the plants along the
//! ray, never on the layer's size (`.agents/INSTANCE_PICKING_PLAN.md`,
//! section 4). The table that maps a cell coordinate to its index is built on
//! the first pick and shared by clones of the component.

use engine_backend::scene::pick::{PickShape, SelectionVolume, VolumeRelation};
use glam::Vec3;
use helio_foliage_api::StoredCell;
use pulsar_scenedb::{Entity, World};
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};

use crate::StoredFoliageComponent;
use pulsar_scene_model::shown::is_shown;

/// The cell table of one loaded layer: coordinate to index, and the layer's box.
#[derive(Debug, Default)]
pub struct StoredPickGrid {
    edge: f32,
    index: HashMap<[i32; 2], u32>,
    /// Lowest and highest cell coordinate (inclusive).
    lo: [i32; 2],
    hi: [i32; 2],
    /// The layer's box in its local space; `None` for a layer without cells.
    bounds: Option<(Vec3, Vec3)>,
}

/// The table, built when first asked for. Cloning shares it; binding a new file replaces it.
pub type LazyPickGrid = Arc<OnceLock<StoredPickGrid>>;

impl StoredPickGrid {
    /// Indexes `cells` (the layer's, in file order).
    pub fn build(cells: &[StoredCell]) -> Self {
        let Some(first) = cells.first() else {
            return Self::default();
        };
        let edge = first.edge;
        let mut index = HashMap::with_capacity(cells.len());
        let (mut lo, mut hi) = (first.coord, first.coord);
        let (mut low_y, mut high_y) = (f32::MAX, f32::MIN);
        for (i, cell) in cells.iter().enumerate() {
            index.insert(cell.coord, i as u32);
            for axis in 0..2 {
                lo[axis] = lo[axis].min(cell.coord[axis]);
                hi[axis] = hi[axis].max(cell.coord[axis]);
            }
            low_y = low_y.min(cell.min_y);
            high_y = high_y.max(cell.top_y);
        }
        let bounds = (edge > 0.0 && low_y <= high_y).then(|| {
            (
                Vec3::new(lo[0] as f32 * edge, low_y, lo[1] as f32 * edge),
                Vec3::new((hi[0] + 1) as f32 * edge, high_y, (hi[1] + 1) as f32 * edge),
            )
        });
        Self {
            edge,
            index,
            lo,
            hi,
            bounds,
        }
    }

    /// The layer's box in its local space.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        self.bounds
    }

    /// The index of the cell at `coord`, when the layer has one.
    pub fn cell_at(&self, coord: [i32; 2]) -> Option<u32> {
        self.index.get(&coord).copied()
    }

    /// Visits the layer's cells along the ray `origin + t * direction` from the
    /// nearest to the farthest, within `0..=max_t`, calling
    /// `visit(cell index, t_in, t_out)` with the parameters at which the ray
    /// enters and leaves the cell's ground square (its height is the
    /// visitor's to test). `Break` stops the walk. A 2D grid walk: the cost is
    /// the number of cells the ray crosses.
    pub fn walk<B>(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_t: f32,
        mut visit: impl FnMut(u32, f32, f32) -> ControlFlow<B>,
    ) -> Option<B> {
        let (bmin, bmax) = self.bounds?;
        // Clip the ray to the layer's box (slabs), so the walk starts at the layer.
        let (mut t0, mut t1) = (0.0_f32, max_t);
        for axis in 0..3 {
            let (o, d) = (origin[axis], direction[axis]);
            if d.abs() < 1e-12 {
                if o < bmin[axis] || o > bmax[axis] {
                    return None;
                }
                continue;
            }
            let (a, b) = ((bmin[axis] - o) / d, (bmax[axis] - o) / d);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        if t0 > t1 {
            return None;
        }
        let edge = self.edge;
        let start = [origin.x + direction.x * t0, origin.z + direction.z * t0];
        let mut cell = [0_i32; 2];
        let mut step = [0_i32; 2];
        let mut t_next = [f32::INFINITY; 2];
        let mut t_delta = [f32::INFINITY; 2];
        for axis in 0..2 {
            let d = if axis == 0 { direction.x } else { direction.z };
            let o = if axis == 0 { origin.x } else { origin.z };
            cell[axis] = ((start[axis] / edge).floor() as i32).clamp(self.lo[axis], self.hi[axis]);
            if d > 1e-12 {
                step[axis] = 1;
                t_next[axis] = ((cell[axis] + 1) as f32 * edge - o) / d;
                t_delta[axis] = edge / d;
            } else if d < -1e-12 {
                step[axis] = -1;
                t_next[axis] = (cell[axis] as f32 * edge - o) / d;
                t_delta[axis] = -edge / d;
            }
        }
        let mut t_in = t0;
        loop {
            let t_out = t_next[0].min(t_next[1]).min(t1);
            if let Some(&i) = self.index.get(&cell) {
                if let ControlFlow::Break(b) = visit(i, t_in, t_out) {
                    return Some(b);
                }
            }
            if t_out >= t1 {
                return None;
            }
            let axis = if t_next[0] <= t_next[1] { 0 } else { 1 };
            cell[axis] += step[axis];
            if cell[axis] < self.lo[axis] || cell[axis] > self.hi[axis] {
                return None;
            }
            t_in = t_next[axis];
            t_next[axis] += t_delta[axis];
        }
    }

    /// Visits the layer's cells that are not outside `volume`, nearest to its eye first, until
    /// `visit` breaks. Blocks of the grid are cut in four and dropped whole when outside, so the
    /// cost follows the cells the volume covers, not the layer's.
    pub fn query_volume(
        &self,
        volume: &SelectionVolume,
        visit: &mut dyn FnMut(u32) -> ControlFlow<()>,
    ) {
        if let Some((low, high)) = self.bounds {
            let _ = self.query_block(volume, self.lo, self.hi, (low.y, high.y), visit);
        }
    }

    fn query_block(
        &self,
        volume: &SelectionVolume,
        lo: [i32; 2],
        hi: [i32; 2],
        heights: (f32, f32),
        visit: &mut dyn FnMut(u32) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        let edge = self.edge;
        let min = Vec3::new(lo[0] as f32 * edge, heights.0, lo[1] as f32 * edge);
        let max = Vec3::new(
            (hi[0] + 1) as f32 * edge,
            heights.1,
            (hi[1] + 1) as f32 * edge,
        );
        if volume.relation(min, max) == VolumeRelation::Outside {
            return ControlFlow::Continue(());
        }
        if lo == hi {
            return match self.cell_at(lo) {
                Some(i) => visit(i),
                None => ControlFlow::Continue(()),
            };
        }
        let mid = [lo[0] + (hi[0] - lo[0]) / 2, lo[1] + (hi[1] - lo[1]) / 2];
        let halves = |axis: usize| {
            let second = (mid[axis] < hi[axis]).then(|| (mid[axis] + 1, hi[axis]));
            [Some((lo[axis], mid[axis])), second].into_iter().flatten()
        };
        let mut blocks: Vec<([i32; 2], [i32; 2])> = halves(0)
            .flat_map(|x| halves(1).map(move |z| ([x.0, z.0], [x.1, z.1])))
            .collect();
        let away = |(lo, hi): &([i32; 2], [i32; 2])| {
            let x = (lo[0] + hi[0] + 1) as f32 * 0.5 * edge - volume.eye().x;
            let z = (lo[1] + hi[1] + 1) as f32 * 0.5 * edge - volume.eye().z;
            x * x + z * z
        };
        blocks.sort_by(|a, b| away(a).total_cmp(&away(b)));
        for (lo, hi) in blocks {
            self.query_block(volume, lo, hi, heights, visit)?;
        }
        ControlFlow::Continue(())
    }

    /// The nearest parameter at which the ray enters a cell's box (ground square, `min_y` to `top_y`).
    pub fn hit(&self, cells: &[StoredCell], origin: Vec3, direction: Vec3) -> Option<f32> {
        self.walk(
            origin,
            direction,
            f32::MAX,
            |i, t_in, t_out| match cell_enter(&cells[i as usize], origin, direction, t_in, t_out) {
                Some(t) => ControlFlow::Break(t),
                None => ControlFlow::Continue(()),
            },
        )
    }
}

/// Where a ray, inside a cell's ground square from `t_in` to `t_out`, first meets the cell's heights
/// (`min_y` to `top_y`): `None` when it passes above or below every plant of the cell.
pub fn cell_enter(
    cell: &StoredCell,
    origin: Vec3,
    direction: Vec3,
    t_in: f32,
    t_out: f32,
) -> Option<f32> {
    let (y_in, y_out) = (
        origin.y + direction.y * t_in,
        origin.y + direction.y * t_out,
    );
    let (lo, hi) = (y_in.min(y_out), y_in.max(y_out));
    if hi < cell.min_y || lo > cell.top_y {
        return None;
    }
    // Enter at the later of the ground square's entry and the height slab's entry.
    let mut enter = t_in;
    if direction.y.abs() > 1e-12 {
        let (a, b) = (
            (cell.min_y - origin.y) / direction.y,
            (cell.top_y - origin.y) / direction.y,
        );
        enter = enter.max(a.min(b));
    }
    Some(enter.max(0.0))
}

impl StoredFoliageComponent {
    /// The cell table, built on first use.
    pub fn pick_grid(&self) -> &StoredPickGrid {
        self.pick.get_or_init(|| StoredPickGrid::build(&self.cells))
    }
}

/// The box around the object's enabled stored layers, in its local space
/// (`ContentGeometryRegistration::local_bounds`).
pub fn stored_local_bounds(world: &World, object: Entity) -> Option<(Vec3, Vec3)> {
    // Hidden plants are not drawn, so they are not picked (without a shape the hit is never asked).
    if !is_shown(world, object) {
        return None;
    }
    let layers = pulsar_scene_model::attachments::enabled_components_of::<StoredFoliageComponent>(
        world, object,
    );
    let mut union: Option<(Vec3, Vec3)> = None;
    for (_, layer) in layers {
        let Some((lo, hi)) = layer.pick_grid().bounds() else {
            continue;
        };
        union = Some(match union {
            Some((a, b)) => (a.min(lo), b.max(hi)),
            None => (lo, hi),
        });
    }
    union
}

/// A local ray against the object's stored layers' cells
/// (`ContentGeometryRegistration::hit`): `None` without a loaded layer.
pub fn stored_hit(
    world: &World,
    object: Entity,
    origin: Vec3,
    direction: Vec3,
) -> Option<Option<f32>> {
    let layers = pulsar_scene_model::attachments::enabled_components_of::<StoredFoliageComponent>(
        world, object,
    );
    let mut any = false;
    let mut nearest: Option<f32> = None;
    for (_, layer) in layers {
        if layer.cells.is_empty() {
            continue;
        }
        any = true;
        if let Some(t) = layer.pick_grid().hit(&layer.cells, origin, direction) {
            nearest = Some(nearest.map_or(t, |n| n.min(t)));
        }
    }
    any.then_some(nearest)
}

/// The layer's pick shape: its cells' box, refined by [`stored_hit`] (`PickRegistration::shape`).
pub fn stored_pick_shape(world: &World, object: Entity) -> Option<PickShape> {
    stored_local_bounds(world, object).map(|(min, max)| PickShape::Custom { min, max })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use helio_foliage_api::{PlacedInstance, StoredFoliage, StoredType};

    pub(crate) fn fixture(cells_per_side: i32, per_cell: usize) -> StoredFoliage {
        let types = vec![StoredType {
            mesh: "tree".into(),
            materials: String::new(),
            radius: 2.0,
            height: 10.0,
        }];
        let edge = 128.0_f64;
        let mut placed = Vec::new();
        for cz in 0..cells_per_side {
            for cx in 0..cells_per_side {
                for k in 0..per_cell {
                    let f = (k as f64 + 0.5) / per_cell as f64;
                    placed.push(PlacedInstance {
                        kind: 0,
                        position: [
                            (cx as f64 + f) * edge,
                            3.0,
                            (cz as f64 + (f * 7.0) % 1.0) * edge,
                        ],
                        yaw_degrees: 0.0,
                        tilt_degrees: [0.0, 0.0],
                        scale: 1.0,
                        variant: 0,
                    });
                }
            }
        }
        StoredFoliage::build(128.0, types, placed)
    }

    #[test]
    fn a_ray_from_above_hits_the_cell_below_it() {
        let layer = fixture(4, 4);
        let grid = StoredPickGrid::build(&layer.cells);
        let t = grid
            .hit(
                &layer.cells,
                Vec3::new(200.0, 100.0, 200.0),
                Vec3::new(0.0, -1.0, 0.0),
            )
            .expect("hit");
        assert!((t - 87.0).abs() < 0.5, "the cell's top is about 13 m: {t}");
    }

    #[test]
    fn a_ray_beside_the_layer_misses_and_one_past_its_top_misses() {
        let layer = fixture(4, 4);
        let grid = StoredPickGrid::build(&layer.cells);
        assert!(
            grid.hit(
                &layer.cells,
                Vec3::new(-50.0, 100.0, 200.0),
                Vec3::new(0.0, -1.0, 0.0)
            )
            .is_none()
        );
        assert!(
            grid.hit(
                &layer.cells,
                Vec3::new(200.0, 100.0, 200.0),
                Vec3::new(0.0, 1.0, 0.0)
            )
            .is_none()
        );
    }

    #[test]
    fn a_grazing_ray_walks_cells_in_order_and_stops_at_the_nearest() {
        let layer = fixture(4, 4);
        let grid = StoredPickGrid::build(&layer.cells);
        let mut seen = Vec::new();
        grid.walk(Vec3::new(-10.0, 5.0, 64.0), Vec3::X, 1000.0, |i, a, b| {
            seen.push((layer.cells[i as usize].coord, a, b));
            ControlFlow::<()>::Continue(())
        });
        let coords: Vec<_> = seen.iter().map(|s| s.0).collect();
        assert_eq!(coords, vec![[0, 0], [1, 0], [2, 0], [3, 0]]);
        assert!(
            seen.windows(2).all(|w| w[0].2 <= w[1].1 + 1e-3),
            "each cell starts where the last ended"
        );
        let t = grid
            .hit(&layer.cells, Vec3::new(-10.0, 5.0, 64.0), Vec3::X)
            .unwrap();
        assert!(
            (t - 10.0).abs() < 1e-3,
            "enters the first cell at the layer's edge: {t}"
        );
    }

    #[test]
    fn a_diagonal_ray_crosses_the_diagonal_cells() {
        let layer = fixture(3, 2);
        let grid = StoredPickGrid::build(&layer.cells);
        let mut cells = Vec::new();
        grid.walk(
            Vec3::new(1.0, 5.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            10_000.0,
            |i, _, _| {
                cells.push(layer.cells[i as usize].coord);
                ControlFlow::<()>::Continue(())
            },
        );
        assert!(
            cells.starts_with(&[[0, 0]]) && cells.ends_with(&[[2, 2]]),
            "{cells:?}"
        );
    }

    #[test]
    fn an_empty_layer_has_no_bounds_and_no_hit() {
        let grid = StoredPickGrid::build(&[]);
        assert!(grid.bounds().is_none());
        assert!(grid.hit(&[], Vec3::ZERO, Vec3::Y).is_none());
    }

    /// The per-click cost on a layer the size of the bench's trees layer (about 4 M plants,
    /// 10 k cells), printed for three rays: a click that hits at once (a camera over the
    /// layer looking down), the worst miss (a ray above every plant crossing the whole layer,
    /// so every cell on its line is visited) and a long horizontal ray at plant height that
    /// hits in the far cell. The bound only catches a walk that scales with the layer.
    #[test]
    fn click_cost_on_a_four_million_plant_layer() {
        let layer = fixture(103, 376); // 10,609 cells, 3.99 M plants
        assert!(layer.instances.len() > 3_900_000);
        let built = std::time::Instant::now();
        let grid = StoredPickGrid::build(&layer.cells);
        let build_ms = built.elapsed().as_secs_f64() * 1e3;
        let rays = 20_000;
        let mut time = |name: &str, ray: &dyn Fn(f32) -> (Vec3, Vec3)| {
            let started = std::time::Instant::now();
            let mut hits = 0_u32;
            for k in 0..rays {
                let (o, d) = ray(k as f32 / rays as f32);
                if grid
                    .hit(
                        &layer.cells,
                        std::hint::black_box(o),
                        std::hint::black_box(d),
                    )
                    .is_some()
                {
                    hits += 1;
                }
            }
            let micros = started.elapsed().as_secs_f64() * 1e6 / f64::from(rays);
            eprintln!("stored pick, {name}: {micros:.2} us per ray ({hits} hits of {rays})");
            micros
        };
        eprintln!(
            "stored pick: {} cells, {} plants, table built in {build_ms:.2} ms",
            layer.cells.len(),
            layer.instances.len()
        );
        let down = time("hits at once", &|f| {
            (
                Vec3::new(f * 13_000.0, 100.0, 6_000.0),
                Vec3::new(0.0, -1.0, 0.0),
            )
        });
        // The walk's own cost with nothing to stop it: every cell along a line across the layer (103).
        let walk_started = std::time::Instant::now();
        let mut visited = 0_u32;
        for k in 0..rays {
            let o = Vec3::new(-100.0, 8.0, k as f32 / rays as f32 * 13_000.0);
            grid.walk(std::hint::black_box(o), Vec3::X, f32::MAX, |_, _, _| {
                visited += 1;
                ControlFlow::<()>::Continue(())
            });
        }
        let above = walk_started.elapsed().as_secs_f64() * 1e6 / f64::from(rays);
        eprintln!(
            "stored pick, walking every cell across the layer: {above:.2} us per ray ({} cells a ray)",
            visited / rays
        );
        let low = time("plant height, hits far", &|f| {
            (
                Vec3::new(-100.0, 20.0, f * 13_000.0),
                Vec3::new(1.0, -0.001, 0.0),
            )
        });
        assert!(
            down < 50.0 && above < 2_000.0 && low < 2_000.0,
            "{down} {above} {low}"
        );
    }
}
