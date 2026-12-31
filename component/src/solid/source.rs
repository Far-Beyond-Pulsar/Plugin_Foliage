//! A volume's plants as solid things ([`pulsar_solids`]): what collides asks for
//! the plants round it, and only those become triangles.
//!
//! The layer's cells are 128 m wide. Those somebody comes near are split into
//! blocks of [`BLOCK`] metres, once, and a block is made of its plants' shapes
//! when it is asked for. A forest of millions costs what is walked in.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use glam::{DVec3, Mat3, Vec3};
use helio_foliage_api::{
    PlacedInstance, SCALE_STEPS, StoredCell, StoredForm, StoredInstance, StoredType,
    placed_instance,
};
use pulsar_solids::{
    Block, BlockId, ChangeLog, ColumnArea, Footing, Met, Placement, Ray, Region, SolidColumns,
    SolidSource, Surface,
};

use super::shape::PlantShape;

/// Metres of a block's side.
const BLOCK: f64 = 8.0;
/// Plants that changed in a cell up to which each is told of by itself.
const TOLD_APART: usize = 64;
/// Metres between the lines that look for what is solid in a column: what is
/// thinner than a column must not stand between two.
const LINES_APART: f64 = 0.1;

/// The solid part of one kind of plant, `None` when nothing of it is.
pub(super) type Shape = Option<Arc<PlantShape>>;

/// The plants a volume holds, and what of each kind is solid.
pub(super) struct Layer {
    pub cells: Arc<[StoredCell]>,
    pub instances: Arc<[StoredInstance]>,
    /// One for each type.
    pub shapes: Vec<Shape>,
    grid: Grid,
    /// Of a layer that loads by distance: the squares with plants that are not in.
    absent: Option<HashSet<[i32; 2]>>,
}

/// Metres a plant of a square that is not in may reach out of it, at most: what is not read
/// has no size of its own.
const ABSENT_REACH: f64 = 16.0;

/// Where the layer's cells are.
struct Grid {
    edge: f64,
    /// By coordinate: a square may have two (`StoredForm`).
    cells: HashMap<[i32; 2], Vec<u32>>,
    low: [i32; 2],
    high: [i32; 2],
    /// How far a plant reaches from its base, at most.
    reach: f64,
    /// Those that were split up.
    split: Mutex<HashMap<[i32; 2], Arc<Split>>>,
}

/// A square of the grid, split into blocks.
#[derive(Default)]
struct Split {
    /// By id, and only those with a solid plant.
    blocks: Vec<(i32, Region, Vec<Plant>)>,
    /// Around all of them.
    bounds: Option<Region>,
}

/// A plant's cell and its place in it.
#[derive(Clone, Copy)]
struct Plant {
    cell: u32,
    place: u32,
}

/// A solid plant where it stands.
struct Standing {
    base: DVec3,
    matrix: Mat3,
    shape: Arc<PlantShape>,
}

impl Standing {
    fn bounds(&self) -> Region {
        around(
            self.base,
            self.shape.vertices.iter().map(|&v| self.matrix * v),
        )
    }

    fn is_mirrored(&self) -> bool {
        self.matrix.determinant() < 0.0
    }
}

fn around(base: DVec3, corners: impl Iterator<Item = Vec3>) -> Region {
    let ends = (Vec3::MAX, Vec3::MIN);
    let (low, high) = corners.fold(ends, |(low, high), v| (low.min(v), high.max(v)));
    Region {
        min: base + low.as_dvec3(),
        max: base + high.as_dvec3(),
    }
}

fn joined(a: Region, b: Region) -> Region {
    Region {
        min: a.min.min(b.min),
        max: a.max.max(b.max),
    }
}

/// The most a plant is stretched.
fn stretch(cell: &StoredCell, record: &StoredInstance, placed: impl Fn() -> f32) -> f32 {
    if cell.form() == StoredForm::Free {
        placed()
    } else {
        f32::from(record.scale) / SCALE_STEPS
    }
}

impl Grid {
    fn new(
        cells: &[StoredCell],
        instances: &[StoredInstance],
        types: usize,
        shapes: &[Shape],
    ) -> Self {
        let mut grid = Self {
            edge: cells.first().map_or(1.0, |cell| f64::from(cell.edge)),
            cells: HashMap::with_capacity(cells.len()),
            low: [i32::MAX; 2],
            high: [i32::MIN; 2],
            reach: 0.0,
            split: Mutex::default(),
        };
        let mut most = vec![0.0_f32; types];
        for (i, cell) in cells.iter().enumerate() {
            grid.cells.entry(cell.coord).or_default().push(i as u32);
            for axis in 0..2 {
                grid.low[axis] = grid.low[axis].min(cell.coord[axis]);
                grid.high[axis] = grid.high[axis].max(cell.coord[axis]);
            }
            for (place, record) in cell.records(instances).enumerate() {
                let Some(most) = most.get_mut(usize::from(record.kind)) else {
                    continue;
                };
                let placed = || {
                    placed_instance(cell, instances, place as u32)
                        .map_or(0.0, |placed| placed.stretch())
                };
                *most = most.max(stretch(cell, record, placed));
            }
        }
        let reaches = shapes.iter().zip(most);
        let reaches = reaches.map(|(shape, most)| {
            let reach = shape.as_ref().map_or(0.0, |shape| shape.reach);
            f64::from(reach * most)
        });
        grid.reach = reaches.fold(0.0, f64::max);
        grid
    }
}

impl Layer {
    /// Reads every record: not for the frame.
    pub fn new(
        cells: Arc<[StoredCell]>,
        instances: Arc<[StoredInstance]>,
        types: &[StoredType],
        shapes: Vec<Shape>,
    ) -> Self {
        Self {
            grid: Grid::new(&cells, &instances, types.len(), &shapes),
            cells,
            instances,
            shapes,
            absent: None,
        }
    }

    /// Without the plants of the squares `absent`, which are yet to be read.
    pub fn lacking(mut self, absent: Option<HashSet<[i32; 2]>>) -> Self {
        self.absent = absent;
        self
    }

    /// Whether plants that may stand in `region` are yet to be read.
    fn lacks(&self, region: &Region) -> bool {
        let edge = self.grid.edge;
        self.absent.iter().flatten().any(|&[x, z]| {
            let [x, z] = [x, z].map(|v| f64::from(v) * edge);
            region.max.x > x - ABSENT_REACH
                && region.min.x < x + edge + ABSENT_REACH
                && region.max.z > z - ABSENT_REACH
                && region.min.z < z + edge + ABSENT_REACH
        })
    }

    pub fn has_solids(&self) -> bool {
        !self.cells.is_empty() && self.shapes.iter().any(Option::is_some)
    }

    /// Everything in it, with room for its plants' reach.
    fn bounds(&self) -> Option<Region> {
        let grid = &self.grid;
        let cells = self.cells.iter().map(|cell| Region {
            min: DVec3::new(
                f64::from(cell.coord[0]) * grid.edge,
                f64::from(cell.min_y),
                f64::from(cell.coord[1]) * grid.edge,
            ),
            max: DVec3::new(
                f64::from(cell.coord[0] + 1) * grid.edge,
                f64::from(cell.max_y),
                f64::from(cell.coord[1] + 1) * grid.edge,
            ),
        });
        cells.reduce(joined).map(|all| Region {
            min: all.min - grid.reach,
            max: all.max + grid.reach,
        })
    }

    fn placed(&self, plant: Plant) -> Option<PlacedInstance> {
        let cell = self.cells.get(plant.cell as usize)?;
        placed_instance(cell, &self.instances, plant.place)
    }

    fn standing(&self, plant: Plant) -> Option<Standing> {
        let placed = self.placed(plant)?;
        let shape = self.shapes.get(usize::from(placed.kind))?.clone()?;
        let matrix = placed.matrix();
        // One of no size is drawn as a point.
        (matrix.determinant() != 0.0).then(|| Standing {
            base: DVec3::from_array(placed.position),
            matrix,
            shape,
        })
    }

    /// The square at `coord`.
    fn split(&self, coord: [i32; 2]) -> Option<Arc<Split>> {
        let grid = &self.grid;
        let cells = grid.cells.get(&coord)?;
        let kept = || grid.split.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(split) = kept().get(&coord) {
            return Some(split.clone());
        }
        let across = (grid.edge / BLOCK).ceil().max(1.0) as i32;
        let mut blocks: HashMap<i32, (Region, Vec<Plant>)> = HashMap::new();
        for &cell in cells {
            for place in 0..self.cells[cell as usize].count {
                let plant = Plant { cell, place };
                let Some(standing) = self.standing(plant) else {
                    continue;
                };
                let at = [standing.base.x, standing.base.z];
                let [x, z] = [0, 1].map(|axis| {
                    let inside = at[axis] - f64::from(coord[axis]) * grid.edge;
                    ((inside / BLOCK) as i32).clamp(0, across - 1)
                });
                let bounds = standing.bounds();
                let block = blocks.entry(z * across + x);
                let (region, plants) = block.or_insert((bounds, Vec::new()));
                *region = joined(*region, bounds);
                plants.push(plant);
            }
        }
        let mut blocks: Vec<_> = blocks
            .into_iter()
            .map(|(id, (bounds, plants))| (id, bounds, plants))
            .collect();
        blocks.sort_unstable_by_key(|block| block.0);
        let split = Arc::new(Split {
            bounds: blocks.iter().map(|block| block.1).reduce(joined),
            blocks,
        });
        kept().insert(coord, split.clone());
        Some(split)
    }

    /// The squares whose plants may reach between `low` and `high` over the
    /// ground.
    fn squares(&self, low: [f64; 2], high: [f64; 2]) -> impl Iterator<Item = [i32; 2]> + use<> {
        let grid = &self.grid;
        let first = |axis: usize| {
            let at = ((low[axis] - grid.reach) / grid.edge).floor() as i32;
            at.max(grid.low[axis])
        };
        let last = |axis: usize| {
            let at = ((high[axis] + grid.reach) / grid.edge).floor() as i32;
            at.min(grid.high[axis])
        };
        let x = first(0)..=last(0);
        (first(1)..=last(1)).flat_map(move |z| x.clone().map(move |x| [x, z]))
    }

    /// Visits every block that may reach into `region`.
    fn near(&self, region: &Region, mut visit: impl FnMut([i32; 2], &(i32, Region, Vec<Plant>))) {
        let ends = [region.min, region.max].map(|end| [end.x, end.z]);
        for coord in self.squares(ends[0], ends[1]) {
            let Some(split) = self.split(coord) else {
                continue;
            };
            if split.bounds.is_none_or(|bounds| !bounds.meets(region)) {
                continue;
            }
            let near = split.blocks.iter().filter(|(_, at, _)| at.meets(region));
            near.for_each(|block| visit(coord, block));
        }
    }

    fn surface(&self, plants: &[Plant]) -> Option<Surface> {
        let mut surface = Surface::default();
        for standing in plants.iter().filter_map(|&plant| self.standing(plant)) {
            if surface.vertices.is_empty() {
                surface.origin = standing.base;
            }
            let from = (standing.base - surface.origin).as_vec3();
            let first = surface.vertices.len() as u32;
            let vertices = standing.shape.vertices.iter();
            surface
                .vertices
                .extend(vertices.map(|&v| from + standing.matrix * v));
            let is_mirrored = standing.is_mirrored();
            let triangles = standing.shape.triangles.iter().map(|&[a, b, c]| {
                let [b, c] = if is_mirrored { [c, b] } else { [b, c] };
                [first + a, first + b, first + c]
            });
            surface.triangles.extend(triangles);
        }
        (!surface.triangles.is_empty()).then_some(surface)
    }

    fn raycast(&self, ray: &Ray) -> Option<Met> {
        let grid = &self.grid;
        let end = ray.at(ray.reach);
        if !(end.is_finite() && ray.from.is_finite()) || grid.cells.is_empty() {
            return None;
        }
        let mut best = Line {
            from: ray.from,
            way: ray.way,
            reach: ray.reach,
            normal: None,
        };
        // Row by row of squares along the longer way over the ground, each as
        // wide as the line is in it.
        let (from, way) = ([ray.from.x, ray.from.z], [ray.way.x, ray.way.z]);
        let long = usize::from(way[1].abs() > way[0].abs());
        let ends = [from[long], from[long] + way[long] * ray.reach];
        let row = |at: f64, by: f64| {
            let row = ((at + by) / grid.edge).floor();
            (row as i32).clamp(grid.low[long], grid.high[long])
        };
        let [low, high] = [ends[0].min(ends[1]), ends[0].max(ends[1])];
        let rows = row(low, -grid.reach)..=row(high, grid.reach);
        let is_back = way[long] < 0.0;
        for n in 0..rows.clone().count() as i32 {
            let row = if is_back {
                rows.end() - n
            } else {
                rows.start() + n
            };
            // How far along the line the row's plants are.
            let sides = [f64::from(row), f64::from(row + 1)].map(|side| side * grid.edge);
            let sides = [sides[0] - grid.reach, sides[1] + grid.reach];
            let within = if way[long].abs() < 1e-12 {
                [0.0, best.reach]
            } else {
                let [a, b] = sides.map(|side| (side - from[long]) / way[long]);
                [a.min(b).max(0.0), a.max(b).min(best.reach)]
            };
            if within[0] > within[1] {
                if within[0] > best.reach {
                    break;
                }
                continue;
            }
            let beside = within.map(|t| from[1 - long] + way[1 - long] * t);
            let cells = [
                beside[0].min(beside[1]) - grid.reach,
                beside[0].max(beside[1]) + grid.reach,
            ]
            .map(|at| (at / grid.edge).floor() as i32);
            let cells = cells[0].max(grid.low[1 - long])..=cells[1].min(grid.high[1 - long]);
            for cell in cells {
                let coord = if long == 0 { [row, cell] } else { [cell, row] };
                if let Some(split) = self.split(coord) {
                    best.meet(self, &split);
                }
            }
        }
        best.normal.map(|normal| Met {
            distance: best.reach,
            normal,
        })
    }

    fn footing(&self, area: &ColumnArea, out: &mut SolidColumns) {
        let over = over(area);
        self.near(&over, |_, (_, _, plants)| {
            for standing in plants.iter().filter_map(|&plant| self.standing(plant)) {
                if standing.bounds().meets(&over) {
                    standing_in(&standing, area, out);
                }
            }
        });
    }
}

/// The part of the world over which `area` is.
fn over(area: &ColumnArea) -> Region {
    let far = [0, 1].map(|axis| area.min[axis] + f64::from(area.size[axis]) * area.cell);
    Region {
        min: DVec3::new(area.min[0], f64::NEG_INFINITY, area.min[1]),
        max: DVec3::new(far[0], f64::INFINITY, far[1]),
    }
}

/// Adds the columns of `area` that a plant stands in, however thin it is.
fn standing_in(plant: &Standing, area: &ColumnArea, out: &mut SolidColumns) {
    let lines = (area.cell / LINES_APART).ceil().clamp(1.0, 4.0) as u32;
    let apart = area.cell / f64::from(lines);
    let base = plant.base - DVec3::new(area.min[0], 0.0, area.min[1]);
    let size = area.size.map(|size| size * lines);
    for tube in &plant.shape.tubes {
        let mut columns: HashMap<usize, [f64; 2]> = HashMap::new();
        for triangle in &plant.shape.triangles[tube.triangles.clone()] {
            let [a, b, c] = triangle
                .map(|i| base + (plant.matrix * plant.shape.vertices[i as usize]).as_dvec3());
            let normal = (b - a).cross(c - a);
            if normal.y == 0.0 {
                continue;
            }
            let range = |axis: usize, last: u32| {
                let at = [a[axis], b[axis], c[axis]].map(|v| v / apart - 0.5);
                let low = at.into_iter().fold(f64::MAX, f64::min);
                let high = at.into_iter().fold(f64::MIN, f64::max);
                (low.ceil().max(0.0) as u32)..((high.floor() + 1.0).clamp(0.0, last.into()) as u32)
            };
            for j in range(2, size[1]) {
                for i in range(0, size[0]) {
                    let [x, z] = [i, j].map(|v| (f64::from(v) + 0.5) * apart);
                    let side = |from: DVec3, to: DVec3| {
                        (to.x - from.x) * (z - from.z) - (to.z - from.z) * (x - from.x)
                    };
                    let sides = [side(a, b), side(b, c), side(c, a)];
                    let is_in = sides.iter().all(|&s| s >= 0.0) || sides.iter().all(|&s| s <= 0.0);
                    if !is_in {
                        continue;
                    }
                    let y = a.y - (normal.x * (x - a.x) + normal.z * (z - a.z)) / normal.y;
                    let column =
                        (j / lines) as usize * area.size[0] as usize + (i / lines) as usize;
                    let ends = columns.entry(column).or_insert([y; 2]);
                    *ends = [ends[0].min(y), ends[1].max(y)];
                }
            }
        }
        for (column, [bottom, top]) in columns {
            out.add(column, bottom, top);
        }
    }
}

/// A line up to what it met first so far.
struct Line {
    from: DVec3,
    way: DVec3,
    reach: f64,
    normal: Option<DVec3>,
}

impl Line {
    fn enters(&self, region: &Region) -> bool {
        // A way of nothing along an axis is a very small one: 0 / 0 is no place.
        let way = self.way.to_array();
        let inverse = way.map(|v| if v.abs() < 1e-200 { 1e200 } else { v.recip() });
        let inverse = DVec3::from_array(inverse);
        let (a, b) = (
            (region.min - self.from) * inverse,
            (region.max - self.from) * inverse,
        );
        let enter = a.min(b).max_element().max(0.0);
        enter <= a.max(b).min_element().min(self.reach)
    }

    fn meet(&mut self, layer: &Layer, split: &Split) {
        if split.bounds.is_none_or(|bounds| !self.enters(&bounds)) {
            return;
        }
        for (_, bounds, plants) in &split.blocks {
            if !self.enters(bounds) {
                continue;
            }
            for plant in plants.iter().filter_map(|&plant| layer.standing(plant)) {
                if self.enters(&plant.bounds()) {
                    self.meet_plant(&plant);
                }
            }
        }
    }

    fn meet_plant(&mut self, plant: &Standing) {
        // In the mesh's space, where a metre of the line stays one.
        let home = plant.matrix.inverse().as_dmat3();
        let (from, way) = (home * (self.from - plant.base), home * self.way);
        for tube in &plant.shape.tubes {
            let mut crossed = 0;
            for triangle in &plant.shape.triangles[tube.triangles.clone()] {
                let corners = triangle.map(|i| plant.shape.vertices[i as usize].as_dvec3());
                let Some((distance, normal)) = crosses(from, way, corners) else {
                    continue;
                };
                crossed += 1;
                if normal.dot(way) < 0.0 && distance <= self.reach {
                    self.reach = distance;
                    self.normal = Some((home.transpose() * normal).normalize_or_zero());
                }
            }
            // An odd number ahead: it starts inside.
            if crossed % 2 == 1 {
                (self.reach, self.normal) = (0.0, Some(DVec3::ZERO));
                return;
            }
        }
    }
}

/// Where a line ahead goes through a triangle, and the triangle's normal.
fn crosses(from: DVec3, way: DVec3, [a, b, c]: [DVec3; 3]) -> Option<(f64, DVec3)> {
    let normal = (b - a).cross(c - a);
    let facing = normal.dot(way);
    if facing == 0.0 {
        return None;
    }
    // The same sign on all three sides. A side two triangles share gives both
    // the same number, turned round, so exactly one of them has the line.
    let side = |p: DVec3, q: DVec3| {
        let is_turned = p.to_array() > q.to_array();
        let (p, q) = if is_turned { (q, p) } else { (p, q) };
        ((p - from).cross(q - from).dot(way) >= 0.0) != is_turned
    };
    let first = side(a, b);
    if side(b, c) != first || side(c, a) != first {
        return None;
    }
    let distance = normal.dot(a - from) / facing;
    (distance >= 0.0).then_some((distance, normal))
}

/// A volume's solid plants, as long as the volume is in the scene.
#[derive(Default)]
pub struct VolumeSolids(Mutex<State>);

#[derive(Default)]
struct State {
    /// `None` until its first is read.
    layer: Option<Arc<Layer>>,
    /// The last layer that was asked for.
    asked: u64,
    changes: ChangeLog,
    /// Of its blocks: any change may bring new ones, or move the ends of old
    /// ones, so each is one of all of them. Only those near a body are read
    /// again.
    block_changes: ChangeLog,
    /// Where someone was told that the plants are not known yet: a change follows once they
    /// are, and a layer that loads by distance reads them for it.
    waiting: Vec<Region>,
}

impl VolumeSolids {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes that `area` was asked about and not answered.
    fn wait(&self, area: &ColumnArea) {
        if area.size.contains(&0) {
            return;
        }
        let region = over(area);
        let waiting = &mut self.state().waiting;
        if !waiting.contains(&region) {
            waiting.push(region);
        }
    }

    /// Adds the places that are waited for.
    #[cfg(feature = "gpu")]
    pub(super) fn waiting(&self, out: &mut Vec<Region>) {
        out.extend_from_slice(&self.state().waiting);
    }

    fn layer(&self) -> Option<Arc<Layer>> {
        self.state().layer.clone()
    }

    /// Whether it has, or may turn out to have, anything solid.
    pub(super) fn may_be_solid(&self) -> bool {
        self.layer().is_none_or(|layer| layer.has_solids())
    }

    /// The number of a layer that is about to be made, for [`Self::show`].
    pub(super) fn ask(&self) -> u64 {
        let mut state = self.state();
        state.asked += 1;
        state.asked
    }

    /// Answers for `layer` from now on, unless a later one was asked for.
    /// Compares it with the one before: not for the frame.
    pub(super) fn show(&self, asked: u64, layer: &Arc<Layer>) {
        loop {
            let before = self.layer();
            let mut changed = Vec::new();
            match &before {
                Some(old) => changes_between(old, layer, &mut changed),
                None => changed.extend(layer.bounds()),
            }
            let state = &mut *self.state();
            if state.asked != asked {
                return;
            }
            // Another may have come first.
            if before.as_ref().map(Arc::as_ptr) != state.layer.as_ref().map(Arc::as_ptr) {
                continue;
            }
            if !changed.is_empty() {
                state.block_changes.push(Region::EVERYWHERE);
            }
            // Plants that come and go with the distance were there all along: only who was
            // waiting for them is told.
            if layer.absent.is_none() {
                for region in changed {
                    state.changes.push(region);
                }
            }
            let State {
                waiting, changes, ..
            } = state;
            waiting.retain(|region| {
                let is_waiting = layer.lacks(region);
                if !is_waiting {
                    changes.push(*region);
                }
                is_waiting
            });
            state.layer = Some(layer.clone());
            return;
        }
    }
}

/// Where `new` has other plants than `old`.
fn changes_between(old: &Layer, new: &Layer, out: &mut Vec<Region>) {
    let same_kinds = old.shapes.iter().zip(&new.shapes);
    let same_kinds = same_kinds.take_while(|(a, b)| a == b).count();
    if same_kinds < old.shapes.len().min(new.shapes.len()) {
        out.push(Region::EVERYWHERE);
        return;
    }
    let reach = old.grid.reach.max(new.grid.reach);
    let coords = old.grid.cells.keys().chain(new.grid.cells.keys());
    let mut seen = HashSet::new();
    for &coord in coords.filter(|&&coord| seen.insert(coord)) {
        let cells = |layer: &Layer| -> Vec<u32> {
            let cells = layer.grid.cells.get(&coord);
            cells.cloned().unwrap_or_default()
        };
        let (before, after) = (cells(old), cells(new));
        let is_same = before.len() == after.len()
            && before.iter().zip(&after).all(|(&a, &b)| {
                let (a, b) = (&old.cells[a as usize], &new.cells[b as usize]);
                a.count == b.count
                    && a.min_y == b.min_y
                    && a.max_y == b.max_y
                    && a.form() == b.form()
                    && slots(old, a) == slots(new, b)
            });
        if is_same {
            continue;
        }
        let plants = |layer: &Layer, cells: &[u32]| -> HashSet<[u64; 4]> {
            let of_cell = |&cell: &u32| {
                (0..layer.cells[cell as usize].count).map(move |place| Plant { cell, place })
            };
            let plants = cells.iter().flat_map(of_cell);
            // To the centimetre: a cell packs its heights anew when they reach
            // further.
            let named = |plant: PlacedInstance| {
                let [x, y, z] = plant
                    .position
                    .map(|metres| (metres * 100.0).round() as i64 as u64);
                [x, y, z, plant.kind.into()]
            };
            plants.filter_map(|p| layer.placed(p)).map(named).collect()
        };
        let (before, after) = (plants(old, &before), plants(new, &after));
        let other: Vec<_> = before.symmetric_difference(&after).collect();
        let place = |[x, y, z, _]: &[u64; 4]| {
            DVec3::from_array([x, y, z].map(|&v| v as i64 as f64 / 100.0))
        };
        let regions = other
            .iter()
            .map(|plant| Region::around(place(plant), DVec3::splat(reach + 0.02)));
        if (1..=TOLD_APART).contains(&other.len()) {
            out.extend(regions);
            continue;
        }
        // Turned or sized anew where it stood, or many.
        let edge = new.grid.edge;
        let [x, z] = coord.map(|v| f64::from(v) * edge);
        out.push(Region {
            min: DVec3::new(x - reach, f64::NEG_INFINITY, z - reach),
            max: DVec3::new(x + edge + reach, f64::INFINITY, z + edge + reach),
        });
    }
}

fn slots<'a>(layer: &'a Layer, cell: &StoredCell) -> &'a [StoredInstance] {
    let end = cell.end_slot().unwrap_or(0) as usize;
    let slots = cell.first_slot() as usize..end;
    layer.instances.get(slots).unwrap_or_default()
}

impl SolidSource for VolumeSolids {
    /// Trees and rocks are [footing](Self::footing): a simulation does without.
    fn columns(&self, _area: &ColumnArea, _out: &mut SolidColumns) -> bool {
        true
    }

    fn footing(&self, area: &ColumnArea, out: &mut SolidColumns) -> Footing {
        let layer = self.layer();
        match layer {
            Some(layer) if !layer.lacks(&over(area)) => layer.footing(area, out),
            _ => {
                self.wait(area);
                return Footing::Loading;
            }
        }
        Footing::Known
    }

    fn changes(&self, cursor: u64, out: &mut Vec<Region>) -> u64 {
        self.state().changes.since(cursor, out)
    }

    /// Plants stand where the file has them, whatever holds the volume.
    fn frame(&self) -> Option<Placement> {
        Some(Placement::IDENTITY)
    }

    fn block_changes(&self, cursor: u64, out: &mut Vec<Region>) -> u64 {
        self.state().block_changes.since(cursor, out)
    }

    fn blocks(&self, region: &Region, out: &mut Vec<(BlockId, Region)>) {
        // Told of once they are read ([`Self::show`]).
        let Some(layer) = self.layer() else {
            return;
        };
        layer.near(region, |[x, z], &(block, bounds, _)| {
            out.push((BlockId([x, z, block, 0]), bounds));
        });
    }

    fn block(&self, BlockId([x, z, block, _]): BlockId) -> Block {
        let Some(layer) = self.layer() else {
            return Block::Loading;
        };
        let split = layer.split([x, z]);
        let plants = split.as_ref().and_then(|split| {
            let at = split.blocks.binary_search_by_key(&block, |known| known.0);
            Some(&split.blocks[at.ok()?].2)
        });
        let surface = plants.and_then(|plants| layer.surface(plants));
        surface.map_or(Block::Open, Block::Surface)
    }

    fn raycast(&self, ray: &Ray) -> Option<Met> {
        self.layer()?.raycast(ray)
    }
}
