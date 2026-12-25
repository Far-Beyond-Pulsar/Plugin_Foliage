//! Edits to a stored layer, held over the layer they were made on.
//!
//! A volume's file is never changed in place: [`PlantEdits`] keeps which plants of
//! the base were removed, moved and added, and [`PlantEdits::apply`] gives the
//! layer to save or upload. Only the cells an edit reaches are packed again; every
//! other cell's records are copied as they are.
//!
//! An edited layer keeps naming its plants: each has a number that no edit changes
//! ([`PlantNumbers`]), and [`PlantEdits::apply_mapped`] says where each stands in the
//! layer it gives ([`PlantMap`]).
//!
//! The base stays the same for as long as the edits do, a save included: a plant of
//! the base is named by its place in it, so an undo after a save still finds it. An
//! undo step holds which plants were removed ([`PlantEdits::restore`] brings them
//! back), so it costs their numbers and not the plants.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::stored_record::placed_instance;
use crate::{PlacedInstance, StoredCell, StoredError, StoredFoliage, StoredForm, StoredInstance};

/// Which plant: one of the base layer's, or one added since.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PlantId {
    /// The plant `index` of the base's cell `cell`.
    Base { cell: u32, index: u32 },
    /// A plant added by an edit, by the number it was given.
    Added(u64),
}

/// The most added or moved plants a session holds: their placements are kept to undo and redo,
/// so this bounds that memory (a removed plant of the base costs only its place).
pub const MAX_EDITED_PLANTS: usize = 1_000_000;

/// The number of every plant of an edited layer: a plant of the base has its place in the base,
/// counted cell by cell; an added one comes after them all. A number never changes while the base
/// does not.
#[derive(Clone, Debug, Default)]
pub struct PlantNumbers {
    /// Plants before each cell of the base.
    starts: Vec<u64>,
    total: u64,
}

impl PlantNumbers {
    pub fn of(base: &StoredFoliage) -> Self {
        let mut total = 0;
        let starts = base
            .cells
            .iter()
            .map(|cell| {
                let start = total;
                total += u64::from(cell.count);
                start
            })
            .collect();
        Self { starts, total }
    }

    /// The number of `id`.
    pub fn number(&self, id: PlantId) -> u64 {
        match id {
            PlantId::Base { cell, index } => {
                self.starts
                    .get(cell as usize)
                    .copied()
                    .unwrap_or(self.total)
                    + u64::from(index)
            }
            PlantId::Added(number) => self.total + number,
        }
    }

    /// The plant numbered `number` (the caller checks it exists).
    pub fn id(&self, number: u64) -> PlantId {
        if number >= self.total {
            return PlantId::Added(number - self.total);
        }
        let cell = self.starts.partition_point(|&start| start <= number) - 1;
        PlantId::Base {
            cell: cell as u32,
            index: (number - self.starts[cell]) as u32,
        }
    }
}

/// The plants of one cell of an edited layer, by number.
#[derive(Clone, Debug)]
enum CellPlants {
    /// A cell copied from the base: numbered on from its first.
    Run(u64),
    /// A cell packed again: the number of each record, in order.
    Listed(Vec<u64>),
}

/// Where the plants of an edited layer stand in it.
#[derive(Clone, Debug, Default)]
pub struct PlantMap {
    cells: Vec<CellPlants>,
    /// `(first number, count, cell)` of the copied cells, ascending.
    runs: Vec<(u64, u32, u32)>,
    /// Number to `(cell, place)` for the packed cells.
    listed: HashMap<u64, (u32, u32)>,
}

impl PlantMap {
    fn new(cells: Vec<CellPlants>, layer: &StoredFoliage) -> Self {
        let mut runs = Vec::new();
        let mut listed = HashMap::new();
        for (at, (plants, cell)) in cells.iter().zip(&layer.cells).enumerate() {
            match plants {
                CellPlants::Run(first) => runs.push((*first, cell.count, at as u32)),
                CellPlants::Listed(numbers) => {
                    for (place, &number) in numbers.iter().enumerate() {
                        listed.insert(number, (at as u32, place as u32));
                    }
                }
            }
        }
        Self {
            cells,
            runs,
            listed,
        }
    }

    /// The number of the plant `place` of the layer's cell `cell`.
    pub fn number_at(&self, cell: u32, place: u32) -> u64 {
        match &self.cells[cell as usize] {
            CellPlants::Run(first) => first + u64::from(place),
            CellPlants::Listed(numbers) => numbers[place as usize],
        }
    }

    /// The number of the cell's first plant, where its plants are numbered on from it.
    pub fn run_of(&self, cell: u32) -> Option<u64> {
        match self.cells[cell as usize] {
            CellPlants::Run(first) => Some(first),
            CellPlants::Listed(_) => None,
        }
    }

    /// The cell and place of the plant numbered `number`, if the layer has it.
    pub fn slot_of(&self, number: u64) -> Option<(u32, u32)> {
        if let Some(&slot) = self.listed.get(&number) {
            return Some(slot);
        }
        let at = self
            .runs
            .partition_point(|&(first, ..)| first <= number)
            .checked_sub(1)?;
        let (first, count, cell) = self.runs[at];
        let place = number - first;
        (place < u64::from(count)).then_some((cell, place as u32))
    }
}

/// What the edits of a session have done to a base layer.
#[derive(Clone, Debug, Default)]
pub struct PlantEdits {
    removed: BTreeSet<(u32, u32)>,
    added: BTreeMap<u64, PlacedInstance>,
    /// Plants of the base that now stand elsewhere than the base says.
    moved: BTreeMap<(u32, u32), PlacedInstance>,
    /// Added plants that were removed, kept to bring them back.
    gone: BTreeMap<u64, PlacedInstance>,
    next: u64,
}

/// The grid square a plant of `edge`-metre cells stands in, as [`StoredFoliage::build`] puts it.
fn coord_of(position: [f64; 3], edge: f32) -> [i32; 2] {
    [
        (position[0] / f64::from(edge)).floor() as i32,
        (position[2] / f64::from(edge)).floor() as i32,
    ]
}

impl PlantEdits {
    /// Whether the layer is the base as it was.
    pub fn is_empty(&self) -> bool {
        self.removed.is_empty() && self.added.is_empty() && self.moved.is_empty()
    }

    /// How many placements the session holds ([`MAX_EDITED_PLANTS`]).
    pub fn held(&self) -> usize {
        self.added.len() + self.moved.len() + self.gone.len()
    }

    /// Whether the plant `id` has a placement among [`Self::held`] already.
    pub fn holds(&self, id: PlantId) -> bool {
        match id {
            PlantId::Added(number) => self.added.contains_key(&number),
            PlantId::Base { cell, index } => self.moved.contains_key(&(cell, index)),
        }
    }

    /// Where the plant `id` stands, or nothing if the edits (or the base) have no such plant.
    pub fn plant(&self, base: &StoredFoliage, id: PlantId) -> Option<PlacedInstance> {
        match id {
            PlantId::Added(number) => self.added.get(&number).copied(),
            PlantId::Base { cell, index } => {
                if self.removed.contains(&(cell, index)) {
                    return None;
                }
                if let Some(moved) = self.moved.get(&(cell, index)) {
                    return Some(*moved);
                }
                placed_instance(base.cells.get(cell as usize)?, &base.instances, index)
            }
        }
    }

    /// Adds plants and says which they are. A plant of a type the base lacks refuses them all.
    pub fn add(
        &mut self,
        base: &StoredFoliage,
        add: impl IntoIterator<Item = PlacedInstance>,
    ) -> Result<Vec<PlantId>, StoredError> {
        let add: Vec<PlacedInstance> = add.into_iter().collect();
        if add.iter().any(|p| usize::from(p.kind) >= base.types.len()) {
            return Err(StoredError::Corrupt(
                "an instance names a type the file lacks",
            ));
        }
        Ok(add
            .into_iter()
            .map(|plant| {
                let number = self.next;
                self.next += 1;
                self.added.insert(number, plant);
                PlantId::Added(number)
            })
            .collect())
    }

    /// Removes one plant: `None` if there is no such plant, else its placement when it was an
    /// added one.
    fn remove_one(&mut self, base: &StoredFoliage, id: PlantId) -> Option<Option<PlacedInstance>> {
        match id {
            PlantId::Added(number) => {
                let plant = self.added.remove(&number)?;
                self.gone.insert(number, plant);
                Some(Some(plant))
            }
            PlantId::Base { cell, index } => {
                let exists = base
                    .cells
                    .get(cell as usize)
                    .is_some_and(|c| index < c.count);
                (exists && self.removed.insert((cell, index))).then_some(None)
            }
        }
    }

    /// Removes plants (those already gone are passed over) and says which there were.
    /// [`Self::restore`] of those brings them back.
    pub fn remove(
        &mut self,
        base: &StoredFoliage,
        remove: impl IntoIterator<Item = PlantId>,
    ) -> Vec<PlantId> {
        remove
            .into_iter()
            .filter(|&id| self.remove_one(base, id).is_some())
            .collect()
    }

    /// Brings removed plants back as they were, and says which there were.
    pub fn restore(&mut self, restore: impl IntoIterator<Item = PlantId>) -> Vec<PlantId> {
        restore
            .into_iter()
            .filter(|&id| match id {
                PlantId::Base { cell, index } => self.removed.remove(&(cell, index)),
                PlantId::Added(number) => match self.gone.remove(&number) {
                    Some(plant) => {
                        self.added.insert(number, plant);
                        true
                    }
                    None => false,
                },
            })
            .collect()
    }

    /// Puts the plant `id` at `placed`; `false` without such a plant. Its kind must be one the
    /// base has.
    pub fn place(&mut self, base: &StoredFoliage, id: PlantId, placed: PlacedInstance) -> bool {
        if usize::from(placed.kind) >= base.types.len() || self.plant(base, id).is_none() {
            return false;
        }
        match id {
            PlantId::Base { cell, index } => {
                self.moved.insert((cell, index), placed);
            }
            PlantId::Added(number) => {
                self.added.insert(number, placed);
            }
        }
        true
    }

    /// The base with the edits in it. The base's cells keep their order; a square an
    /// edit reaches is packed again in its place, and squares only added or moved
    /// plants stand in come after.
    pub fn apply(&self, base: &StoredFoliage) -> StoredFoliage {
        self.apply_mapped(base).0
    }

    /// [`Self::apply`], with where each plant stands in the result.
    pub fn apply_mapped(&self, base: &StoredFoliage) -> (StoredFoliage, PlantMap) {
        let numbers = PlantNumbers::of(base);
        let mut edited: BTreeMap<(i32, i32), Vec<(u64, PlacedInstance)>> = BTreeMap::new();
        let key = |coord: [i32; 2]| (coord[1], coord[0]);
        let square_of = |plant: &PlacedInstance| key(coord_of(plant.position, base.cell_edge));
        for (&number, plant) in &self.added {
            let number = numbers.number(PlantId::Added(number));
            edited
                .entry(square_of(plant))
                .or_default()
                .push((number, *plant));
        }
        for (&(cell, index), plant) in &self.moved {
            if !self.removed.contains(&(cell, index)) {
                let number = numbers.number(PlantId::Base { cell, index });
                edited
                    .entry(square_of(plant))
                    .or_default()
                    .push((number, *plant));
            }
        }
        for (cell, _) in self.removed.iter().chain(self.moved.keys()) {
            if let Some(cell) = base.cells.get(*cell as usize) {
                edited.entry(key(cell.coord)).or_default();
            }
        }
        // A square may be two cells (the free-form plants have one of their own).
        for (at, cell) in base.cells.iter().enumerate() {
            let Some(plants) = edited.get_mut(&key(cell.coord)) else {
                continue;
            };
            let at = at as u32;
            plants.extend(
                (0..cell.count)
                    .filter(|&index| {
                        !self.removed.contains(&(at, index))
                            && !self.moved.contains_key(&(at, index))
                    })
                    .filter_map(|index| {
                        let number = numbers.number(PlantId::Base { cell: at, index });
                        Some((number, placed_instance(cell, &base.instances, index)?))
                    }),
            );
        }
        let mut out = StoredFoliage {
            cell_edge: base.cell_edge,
            types: base.types.clone(),
            cells: Vec::with_capacity(base.cells.len()),
            instances: Vec::with_capacity(base.instances.len()),
        };
        let mut map = Vec::with_capacity(base.cells.len());
        let mut packed = BTreeSet::new();
        for (at, cell) in base.cells.iter().enumerate() {
            let square = key(cell.coord);
            match edited.get(&square) {
                Some(plants) => {
                    if packed.insert(square) {
                        out.append_tagged(plants.iter().copied(), |tags| {
                            map.push(CellPlants::Listed(tags))
                        });
                    }
                }
                None => {
                    out.copy_cell(cell, base);
                    map.push(CellPlants::Run(numbers.number(PlantId::Base {
                        cell: at as u32,
                        index: 0,
                    })));
                }
            }
        }
        for (square, plants) in &edited {
            if !packed.contains(square) {
                out.append_tagged(plants.iter().copied(), |tags| {
                    map.push(CellPlants::Listed(tags))
                });
            }
        }
        let map = PlantMap::new(map, &out);
        (out, map)
    }
}

impl StoredFoliage {
    /// Puts the records where the layer drawn before held them, so an edit leaves every other
    /// cell's records where they were and an upload that compares the arrays writes the edited
    /// cells only. A cell that no longer fits its place goes to the end, with room to grow.
    ///
    /// The result has gaps, so it is for drawing and not for [`StoredFoliage::encode`]. It is left
    /// packed when the gaps would outgrow a quarter of the records.
    pub fn keep_places(&mut self, cells_before: &[StoredCell], records_before: &[StoredInstance]) {
        // A cell is named by its square and whether it holds free plants; its place runs to the
        // next cell's.
        let name = |cell: &StoredCell| (cell.coord, cell.form() == StoredForm::Free);
        let mut before: Vec<&StoredCell> = cells_before.iter().collect();
        before.sort_by_key(|cell| cell.first_slot());
        let mut places = HashMap::with_capacity(before.len());
        for (at, cell) in before.iter().enumerate() {
            let start = cell.first_slot() as usize;
            let end = before
                .get(at + 1)
                .map_or(records_before.len(), |next| next.first_slot() as usize);
            places
                .entry(name(cell))
                .or_insert((start, end.saturating_sub(start)));
        }
        let mut records = records_before.to_vec();
        let mut starts = Vec::with_capacity(self.cells.len());
        let mut live = 0;
        for cell in &self.cells {
            let first = cell.first_slot() as usize;
            let len = cell.count as usize * cell.form().slots() as usize;
            let Some(held) = self.instances.get(first..first + len) else {
                return;
            };
            live += len;
            let start = match places.remove(&name(cell)) {
                Some((start, room)) if room >= len => start,
                _ => {
                    let start = records.len();
                    // An even number of slots, so two-slot plants fill it too.
                    let room = (len + len / 4 + 8).next_multiple_of(2);
                    records.resize(start + room, bytemuck::Zeroable::zeroed());
                    start
                }
            };
            records[start..start + len].copy_from_slice(held);
            starts.push(start as u32);
        }
        if records.len() > live + live / 4 + 4096 {
            return;
        }
        for (cell, start) in self.cells.iter_mut().zip(starts) {
            cell.first = StoredCell::pack_first(cell.form(), start);
        }
        self.instances = records;
    }

    /// Appends `cell` of `from` with its records as they are.
    fn copy_cell(&mut self, cell: &StoredCell, from: &StoredFoliage) {
        let start = cell.first_slot() as usize;
        let end = cell.end_slot().map_or(start, |end| end as usize);
        let records = from.instances.get(start..end).unwrap_or_default();
        let first = StoredCell::pack_first(cell.form(), self.instances.len() as u32);
        self.instances.extend_from_slice(records);
        self.cells.push(StoredCell { first, ..*cell });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StoredType;

    fn plant(i: usize) -> PlacedInstance {
        let f = i as f64;
        PlacedInstance::upright(
            (i % 2) as u16,
            [
                (f * 7.31) % 700.0 - 350.0,
                (f * 0.37) % 40.0,
                (f * 3.77) % 900.0 - 450.0,
            ],
            (i % 360) as f32,
            1.0,
        )
    }

    fn forest(count: usize) -> StoredFoliage {
        let types = vec![
            StoredType {
                mesh: "a.mesh".into(),
                materials: String::new(),
                radius: 6.0,
                height: 12.0,
            },
            StoredType {
                mesh: "b.mesh".into(),
                materials: String::new(),
                radius: 2.0,
                height: 3.0,
            },
        ];
        StoredFoliage::build(128.0, types, (0..count).map(plant))
    }

    fn ids(base: &StoredFoliage) -> impl Iterator<Item = PlantId> + '_ {
        base.cells.iter().enumerate().flat_map(|(cell, c)| {
            (0..c.count).map(move |index| PlantId::Base {
                cell: cell as u32,
                index,
            })
        })
    }

    #[test]
    fn no_edits_give_the_base() {
        let base = forest(2000);
        assert_eq!(PlantEdits::default().apply(&base), base);
    }

    #[test]
    fn a_stroke_of_5000_plants_undoes_and_redoes() {
        let base = forest(8000);
        let mut edits = PlantEdits::default();
        let stroke: Vec<PlantId> = ids(&base).take(5000).collect();
        assert_eq!(edits.remove(&base, stroke.iter().copied()).len(), 5000);
        let after = edits.apply(&base);
        assert_eq!(after.plants(), 3000);
        assert_eq!(StoredFoliage::decode(&after.encode()), Ok(after.clone()));
        assert_eq!(edits.restore(stroke.iter().copied()).len(), 5000);
        assert!(edits.is_empty());
        assert_eq!(edits.apply(&base), base);
        edits.remove(&base, stroke.iter().copied());
        assert_eq!(edits.apply(&base), after);
    }

    #[test]
    fn only_the_cells_an_edit_reaches_are_packed_again() {
        let base = forest(2000);
        let mut edits = PlantEdits::default();
        edits.remove(&base, [PlantId::Base { cell: 3, index: 0 }]);
        let after = edits.apply(&base);
        assert_eq!(after.plants(), base.plants() - 1);
        assert_eq!(after.cells.len(), base.cells.len());
        for (at, (was, is)) in base.cells.iter().zip(&after.cells).enumerate() {
            let records = |layer: &StoredFoliage, c: &StoredCell| {
                layer.instances[c.first_slot() as usize..c.end_slot().unwrap() as usize].to_vec()
            };
            if at != 3 {
                assert_eq!(records(&base, was), records(&after, is), "cell {at}");
            }
        }
    }

    #[test]
    fn an_added_plant_can_be_removed_and_brought_back() {
        let base = forest(10);
        let mut edits = PlantEdits::default();
        let far = PlacedInstance::upright(1, [5000.0, 0.0, 5000.0], 0.0, 1.0);
        let id = edits.add(&base, [far]).unwrap()[0];
        assert_eq!(edits.apply(&base).cells.len(), base.cells.len() + 1);
        assert_eq!(edits.remove(&base, [id]), [id]);
        assert_eq!(edits.plant(&base, id), None);
        assert_eq!(edits.apply(&base), base);
        assert_eq!(edits.restore([id]), [id]);
        assert_eq!(edits.plant(&base, id), Some(far));
    }

    #[test]
    fn an_edit_moves_no_other_cells_records() {
        let base = forest(2000);
        let records = |layer: &StoredFoliage, c: &StoredCell| {
            layer.instances[c.first_slot() as usize..c.end_slot().unwrap() as usize].to_vec()
        };
        let mut edits = PlantEdits::default();
        edits.remove(&base, [PlantId::Base { cell: 3, index: 0 }]);
        let mut drawn = edits.apply(&base);
        let packed = drawn.clone();
        drawn.keep_places(&base.cells, &base.instances);
        assert_eq!(drawn.instances.len(), base.instances.len());
        for (at, (was, is)) in base.cells.iter().zip(&drawn.cells).enumerate() {
            assert_eq!(was.first_slot(), is.first_slot(), "cell {at}");
            assert_eq!(
                records(&packed, &packed.cells[at]),
                records(&drawn, is),
                "cell {at}"
            );
        }

        // A cell that outgrows its place goes to the end; the others stay.
        let square = base.cells[3].coord;
        let more = (0..40).map(|i| {
            PlacedInstance::upright(
                0,
                [
                    (f64::from(square[0]) + 0.5) * 128.0 + f64::from(i) * 0.1,
                    0.0,
                    (f64::from(square[1]) + 0.5) * 128.0,
                ],
                0.0,
                1.0,
            )
        });
        edits.add(&base, more).unwrap();
        let mut grown = edits.apply(&base);
        grown.keep_places(&drawn.cells, &drawn.instances);
        for (at, (was, is)) in base.cells.iter().zip(&grown.cells).enumerate() {
            if was.coord != square {
                assert_eq!(was.first_slot(), is.first_slot(), "cell {at}");
                assert_eq!(records(&base, was), records(&grown, is), "cell {at}");
            }
        }
        assert_eq!(grown.plants(), base.plants() + 39);
    }

    #[test]
    fn a_plant_already_gone_is_not_removed_twice() {
        let base = forest(10);
        let mut edits = PlantEdits::default();
        let id = PlantId::Base { cell: 0, index: 0 };
        assert_eq!(edits.remove(&base, [id]), [id]);
        let nowhere = PlantId::Base {
            cell: 999,
            index: 0,
        };
        assert!(edits.remove(&base, [id, nowhere]).is_empty());
    }

    /// Every plant of the layer `edits` give, at the slot the map says, is the plant the edits
    /// say it is.
    fn map_agrees(base: &StoredFoliage, edits: &PlantEdits) {
        let numbers = PlantNumbers::of(base);
        let (layer, map) = edits.apply_mapped(base);
        for (at, cell) in layer.cells.iter().enumerate() {
            for place in 0..cell.count {
                let number = map.number_at(at as u32, place);
                assert_eq!(map.slot_of(number), Some((at as u32, place)));
                let want = edits.plant(base, numbers.id(number)).expect("a live plant");
                let is = placed_instance(cell, &layer.instances, place).unwrap();
                for axis in 0..3 {
                    assert!((want.position[axis] - is.position[axis]).abs() < 0.01);
                }
            }
        }
    }

    #[test]
    fn plants_keep_their_numbers_through_edits() {
        let base = forest(3000);
        let numbers = PlantNumbers::of(&base);
        let mut edits = PlantEdits::default();
        map_agrees(&base, &edits);
        let (gone, moved) = (numbers.id(7), numbers.id(1234));
        assert_eq!(edits.remove(&base, [gone, gone]), [gone]);
        let mut there = edits.plant(&base, moved).unwrap();
        there.position = [9000.0, 1.0, -9000.0];
        assert!(edits.place(&base, moved, there));
        map_agrees(&base, &edits);
        let (layer, map) = edits.apply_mapped(&base);
        assert_eq!(layer.plants(), base.plants() - 1);
        assert_eq!(map.slot_of(numbers.number(gone)), None);
        let (cell, _) = map.slot_of(numbers.number(moved)).unwrap();
        assert_eq!(layer.cells[cell as usize].coord, [70, -71]);
        assert_eq!(edits.restore([gone]), [gone]);
        map_agrees(&base, &edits);
        assert_eq!(edits.apply(&base).plants(), base.plants());
    }

    #[test]
    fn a_type_the_base_lacks_refuses_the_plants() {
        let base = forest(10);
        let mut edits = PlantEdits::default();
        let wrong = PlacedInstance::upright(9, [0.0; 3], 0.0, 1.0);
        assert!(edits.add(&base, [plant(1), wrong]).is_err());
        assert!(edits.is_empty());
    }
}
