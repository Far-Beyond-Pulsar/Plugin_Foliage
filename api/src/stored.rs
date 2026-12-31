//! Stored foliage: plants kept one by one (trees, bushes, rocks), packed 16
//! bytes each (32 for one that hangs, is stretched or mirrored: [`crate::stored_record`]),
//! grouped in cells, and saved as one binary file beside a level.
//!
//! A level object per tree costs a SceneDB entity, a transform row and a
//! component each, and a load that grows with the count. A stored layer is a
//! list: 4 million trees are about 64 MB, with no per-tree entity. The GPU
//! reads the records directly ([`crate::STORED_SNIPPET`] decodes one) and culls
//! cells first, then instances.
//!
//! Grass and other ground cover are not stored: they are placed on the GPU
//! around the camera (`helio-pass-foliage-place`).
//!
//! The file's layout and versions are in [`crate::stored_file`].

use bytemuck::{Pod, Zeroable};

use crate::stored_record::pack;
use crate::{placed_instance, PlacedInstance, StoredForm, StoredInstance};

/// Bytes of one cell in the file and on the GPU.
pub const STORED_CELL_BYTES: usize = 32;
/// Edge of a cell in metres, unless a writer picks another.
pub const DEFAULT_CELL_EDGE: f32 = 128.0;
/// A group of instances: a square of ground and what stands on it.
///
/// The cull tests the cell's box first and only then its instances.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct StoredCell {
    /// The cell's grid coordinate; it covers `coord * edge` to `(coord + 1) * edge`.
    pub coord: [i32; 2],
    /// The 16-byte slot its first plant starts at ([`StoredCell::first_slot`]), and in the top two
    /// bits its plants' form ([`StoredCell::form`]).
    pub first: u32,
    /// Its instance count.
    pub count: u32,
    /// Lowest instance base, metres (what [`StoredInstance::y`] counts from).
    pub min_y: f32,
    /// Highest instance base, metres.
    pub max_y: f32,
    /// Highest point of any plant: base plus its type's height times scale. A plant that does not
    /// stand upright reaches this far from its base in any direction ([`StoredCell::margin`]).
    pub top_y: f32,
    /// Edge of the cell in metres (the file's cell edge, repeated so a shader needs no side table).
    pub edge: f32,
}

const _: () = assert!(std::mem::size_of::<StoredCell>() == STORED_CELL_BYTES);
// SAFETY: plain integers and floats, explicit padding word, every bit pattern valid.
unsafe impl pulsar_scenedb::Pod for StoredCell {}

/// What a type of stored plant is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StoredType {
    /// The mesh asset, as the level names it.
    pub mesh: String,
    /// The material slot overrides as the level saved them (JSON); empty: the mesh's own.
    pub materials: String,
    /// Radius of a sphere around the plant at scale 1, from its base, metres.
    pub radius: f32,
    /// Height of the plant at scale 1, metres.
    pub height: f32,
}

/// A whole stored layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StoredFoliage {
    pub cell_edge: f32,
    pub types: Vec<StoredType>,
    pub cells: Vec<StoredCell>,
    pub instances: Vec<StoredInstance>,
}

impl StoredFoliage {
    /// Groups `placed` into cells of `cell_edge` metres and packs them.
    ///
    /// Within a cell, instances are sorted by type, then by position, so the
    /// same input always gives the same file. A square of ground whose plants need
    /// more than one slot each beside others that do not is two cells, one after the
    /// other.
    pub fn build(
        cell_edge: f32,
        types: Vec<StoredType>,
        placed: impl IntoIterator<Item = PlacedInstance>,
    ) -> Self {
        assert!(cell_edge > 0.0, "a cell needs an edge");
        let mut out = Self {
            cell_edge,
            types,
            cells: Vec::new(),
            instances: Vec::new(),
        };
        out.append(placed);
        out
    }

    /// Groups `placed` into cells after the ones already held ([`Self::build`] on an empty layer).
    pub(crate) fn append(&mut self, placed: impl IntoIterator<Item = PlacedInstance>) {
        self.append_tagged(placed.into_iter().map(|p| ((), p)), |_| {});
    }

    /// [`Self::append`] of plants that each carry a tag: `cell_tags` is told the tags of every new
    /// cell, in the order its records are written.
    pub(crate) fn append_tagged<T: Copy>(
        &mut self,
        placed: impl IntoIterator<Item = (T, PlacedInstance)>,
        mut cell_tags: impl FnMut(Vec<T>),
    ) {
        // Whether the plant is free, then its cell's other form: decided over the whole cell below.
        let mut placed: Vec<([i32; 2], StoredForm, PlacedInstance, T)> = placed
            .into_iter()
            .map(|(tag, p)| {
                let cell = [
                    (p.position[0] / self.cell_edge as f64).floor() as i32,
                    (p.position[2] / self.cell_edge as f64).floor() as i32,
                ];
                (cell, p.form(), p, tag)
            })
            .collect();
        let free = |form: StoredForm| form == StoredForm::Free;
        placed.sort_by(|(ca, fa, a, _), (cb, fb, b, _)| {
            (ca[1], ca[0], free(*fa), a.kind)
                .cmp(&(cb[1], cb[0], free(*fb), b.kind))
                .then(a.position[0].total_cmp(&b.position[0]))
                .then(a.position[2].total_cmp(&b.position[2]))
        });
        self.instances.reserve(placed.len());
        let mut start = 0;
        while start < placed.len() {
            let (coord, form, ..) = placed[start];
            let end = start
                + placed[start..]
                    .iter()
                    .take_while(|(c, f, ..)| *c == coord && free(*f) == free(form))
                    .count();
            let run = &placed[start..end];
            let form = run
                .iter()
                .map(|(_, form, ..)| *form)
                .max()
                .expect("the run has a plant");
            let min_y = run
                .iter()
                .map(|(_, _, p, _)| p.position[1])
                .fold(f64::MAX, f64::min) as f32;
            let max_y = run
                .iter()
                .map(|(_, _, p, _)| p.position[1])
                .fold(f64::MIN, f64::max) as f32;
            let top_y = run
                .iter()
                .map(|(_, _, p, _)| {
                    let height = self.types.get(p.kind as usize).map_or(0.0, |t| t.height);
                    p.position[1] as f32 + height * p.stretch()
                })
                .fold(f32::MIN, f32::max);
            let cell = StoredCell {
                coord,
                first: StoredCell::pack_first(form, self.instances.len() as u32),
                count: run.len() as u32,
                min_y,
                max_y,
                top_y,
                edge: self.cell_edge,
            };
            for (_, _, p, _) in run {
                pack(p, &cell, form, &mut self.instances);
            }
            cell_tags(run.iter().map(|(.., tag)| *tag).collect());
            self.cells.push(cell);
            start = end;
        }
    }

    /// Every plant, in file order.
    pub fn iter_placed(&self) -> impl Iterator<Item = PlacedInstance> + '_ {
        self.cells.iter().flat_map(move |cell| {
            (0..cell.count).filter_map(move |i| placed_instance(cell, &self.instances, i))
        })
    }

    /// How many plants there are (a plant is one or two of `instances`).
    pub fn plants(&self) -> usize {
        self.cells.iter().map(|cell| cell.count as usize).sum()
    }

    /// How many plants there are of each type, in the types' order. A plant of a type the layer
    /// lacks is not counted.
    pub fn kind_counts(&self) -> Vec<u32> {
        let mut counts = vec![0u32; self.types.len()];
        let records = self.cells.iter().flat_map(|c| c.records(&self.instances));
        for plant in records {
            if let Some(count) = counts.get_mut(usize::from(plant.kind)) {
                *count += 1;
            }
        }
        counts
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::SCALE_STEPS;

    fn tree(kind: u16, x: f64, y: f64, z: f64) -> PlacedInstance {
        PlacedInstance {
            variant: 7,
            ..PlacedInstance::upright(kind, [x, y, z], 83.4, 0.98)
        }
    }

    fn types() -> Vec<StoredType> {
        vec![
            StoredType {
                mesh: "assets/a.mesh".into(),
                materials: String::new(),
                radius: 6.0,
                height: 12.0,
            },
            StoredType {
                mesh: "assets/b.mesh".into(),
                materials: "{\"slots\":[]}".into(),
                radius: 2.0,
                height: 3.0,
            },
        ]
    }

    pub(crate) fn forest() -> StoredFoliage {
        let mut placed = Vec::new();
        for i in 0..500 {
            let f = i as f64;
            placed.push(tree(
                (i % 2) as u16,
                (f * 7.31) % 700.0 - 350.0,
                (f * 0.37) % 40.0 - 5.0,
                (f * 3.77) % 900.0 - 450.0,
            ));
        }
        StoredFoliage::build(128.0, types(), placed)
    }

    #[test]
    fn positions_come_back_within_a_few_millimetres() {
        let forest = forest();
        let mut want: Vec<[i64; 3]> = (0..500)
            .map(|i| {
                let f = i as f64;
                [
                    ((f * 7.31) % 700.0 - 350.0) as i64,
                    0,
                    ((f * 3.77) % 900.0 - 450.0) as i64,
                ]
            })
            .collect();
        want.sort();
        for cell in &forest.cells {
            for i in 0..cell.count {
                let p = placed_instance(cell, &forest.instances, i).unwrap();
                let west = cell.coord[0] as f64 * 128.0;
                assert!(p.position[0] >= west - 1e-6 && p.position[0] <= west + 128.0 + 1e-6);
                let turned = tree(0, 0.0, 0.0, 0.0).matrix() * glam::Vec3::X;
                assert!((p.matrix() * glam::Vec3::X - turned).length() < 1.0 / SCALE_STEPS);
            }
        }
        let first = &forest.cells[0];
        let again = placed_instance(first, &forest.instances, 0).unwrap();
        let repacked = StoredFoliage::build(128.0, types(), [again]);
        let moved = repacked.iter_placed().next().unwrap();
        for axis in 0..3 {
            assert!((moved.position[axis] - again.position[axis]).abs() < 0.005);
        }
    }

    #[test]
    fn a_cell_carries_its_edge() {
        assert!(forest().cells.iter().all(|c| c.edge == 128.0));
    }

    #[test]
    fn cells_hold_their_instances_and_cover_all() {
        let forest = forest();
        let total: u32 = forest.cells.iter().map(|c| c.count).sum();
        assert_eq!(total as usize, forest.instances.len());
        assert_eq!(forest.instances.len(), 500);
        for pair in forest.cells.windows(2) {
            assert_eq!(pair[1].first, pair[0].first + pair[0].count);
        }
        for cell in &forest.cells {
            let kinds: Vec<u16> = (0..cell.count)
                .map(|i| forest.instances[(cell.first + i) as usize].kind)
                .collect();
            assert!(kinds.windows(2).all(|k| k[0] <= k[1]), "sorted by type");
            assert!(cell.top_y >= cell.max_y);
        }
    }
}
