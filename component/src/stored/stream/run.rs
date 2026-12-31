//! Which cells of a layer are in, decided each tick by a `StreamGrid` as the navmesh's tiles
//! are: the cells within the draw distance of a streaming source, around the bodies that move,
//! and where someone asked what stands on the ground. They are read off the frame, the nearest
//! first, and leave 1.15 times their range away. Distances are level.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex as StdMutex;
use std::sync::PoisonError;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use engine_backend::scene::level_streaming::StreamingBodiesRegistration;
use engine_backend::scene::level_streaming::sources::{StreamingSource, streaming_sources};
use helio_foliage_api::{StoredInstance, draw_ends};
use pulsar_scenedb::stream::{
    Box3, Channel, ChannelConfig, Chunk, ChunkId, FrameKey, Order, Outcome, Source, SourceKey,
    StreamGrid, Tag,
};
use pulsar_scenedb::{Entity, World};

use super::pool::SlotPool;
use super::*;

/// Metres past the draw distance that cells are read, for how far a viewer gets while they are.
const MARGIN: f64 = 64.0;
/// A cell leaves this many times its range away.
const KEEP: f64 = 1.15;
/// Metres around a body that have their solid plants.
const BODY_REACH: f64 = 32.0;
/// Bodies and questions are told apart by the square of so many metres they are in.
const SQUARE: f64 = 32.0;
/// The range of a layer that keeps all of its cells.
const WHOLE: f64 = 1.0e9;
/// Bytes of plants a volume's array holds at most, where it loads by distance.
const LIMIT: u64 = 128 << 20;
/// A record slot has 30 bits.
const MOST_SLOTS: u32 = (1 << 30) - 1;
const SLOT_BYTES: u64 = std::mem::size_of::<StoredInstance>() as u64;
const PLANTS: Channel = Channel(0);
const LEVEL: FrameKey = FrameKey(0);

/// Runs a read off the frame.
pub(super) type Runner = fn(Box<dyn FnOnce() + Send>);

fn in_background(job: Box<dyn FnOnce() + Send>) {
    editor_task_queue::pools::spawn_background(job);
}

/// The layers of a world that load by distance.
#[derive(Default)]
pub(super) struct Streams(pub(super) StdMutex<State>);

#[derive(Default)]
pub(super) struct State {
    pub(super) volumes: HashMap<Entity, Volume>,
    /// Another way to run the reads, and another limit: for tests.
    pub(super) runner: Option<Runner>,
    pub(super) limit: Option<u64>,
    step: u64,
}

/// A cell of the file.
struct Cell {
    index: usize,
    /// Its records while it is ready and not in the array.
    records: Vec<StoredInstance>,
}

type CellRead = (ChunkId, Result<Vec<StoredInstance>, String>);

pub(super) struct Volume {
    pub(super) file: Arc<StreamedFile>,
    grid: StreamGrid,
    cells: HashMap<ChunkId, Cell>,
    pub(super) pool: SlotPool,
    /// The component's cell table as it is to be.
    pub(super) table: Vec<StoredCell>,
    send: Sender<CellRead>,
    results: StdMutex<Receiver<CellRead>>,
    reading: usize,
    sources: HashSet<SourceKey>,
    /// Metres from a source that cells are wanted; [`WHOLE`] for all.
    pub(super) range: f64,
    /// The limit left a cell in range out, and that was said.
    pub(super) full: bool,
    /// The key of what the component was last given: another one means that it was bound anew.
    published: StoredLayerKey,
    /// Cells came or went since it was looked whether all in range fit.
    unchecked: bool,
}

/// The id of each cell: its square, and which of the square's cells it is.
fn ids(cells: &[StoredCell]) -> Vec<ChunkId> {
    let mut seen: HashMap<[i32; 2], u32> = HashMap::new();
    let id = |cell: &StoredCell| {
        let nth = seen.entry(cell.coord).or_default();
        let id = ChunkId {
            frame: LEVEL,
            channel: PLANTS,
            tag: Tag(*nth),
            size: 0,
            place: [cell.coord[0].into(), 0, cell.coord[1].into()],
        };
        *nth += 1;
        id
    };
    cells.iter().map(id).collect()
}

/// How far from a source the cells of `volume` are wanted: as far as its plants are drawn.
fn range_of(volume: &FoliageVolume) -> f64 {
    let end = |kind: &helio_foliage_api::StoredType| {
        draw_ends(volume.draw_ends_of(&kind.mesh)).map(|[_, end]| f64::from(end))
    };
    let mut ends = volume.types.iter().map(end);
    let furthest = ends.try_fold(0.0_f64, |most, end| Some(most.max(end?)));
    furthest.map_or(WHOLE, |end| end + MARGIN)
}

/// Metres over the ground from `at` to the square of `cell`.
pub(super) fn distance(cell: &StoredCell, at: [f64; 3]) -> f64 {
    let edge = f64::from(cell.edge);
    let away = |axis: usize, value: f64| {
        let low = f64::from(cell.coord[axis]) * edge;
        (low - value).max(value - low - edge).max(0.0)
    };
    away(0, at[0]).hypot(away(1, at[2]))
}

impl Volume {
    fn new(file: Arc<StreamedFile>, published: StoredLayerKey) -> Self {
        let (send, results) = channel();
        let mut grid = StreamGrid::new();
        let head = &file.head;
        let edge = f64::from(head.cell_edge);
        grid.set_channel(PLANTS, config(edge, WHOLE, u64::MAX));
        let mut cells = HashMap::new();
        let mut chunks = Vec::new();
        for (index, (id, cell)) in ids(&head.cells).into_iter().zip(&head.cells).enumerate() {
            if cell.count == 0 {
                continue;
            }
            let [x, z] = cell.coord.map(|c| f64::from(c) * edge);
            chunks.push(Chunk {
                id,
                bounds: Box3 {
                    min: [x, 0.0, z],
                    max: [x + edge, 0.0, z + edge],
                },
                solid: None,
                baseline: 0,
            });
            let records = Vec::new();
            cells.insert(id, Cell { index, records });
        }
        grid.add_chunks(&chunks);
        Self {
            table: head.cells.iter().map(|cell| cell.placed_at(0, 0)).collect(),
            file,
            grid,
            cells,
            pool: SlotPool::new(MOST_SLOTS),
            send,
            results: StdMutex::new(results),
            reading: 0,
            sources: HashSet::new(),
            range: WHOLE,
            full: false,
            published,
            unchecked: true,
        }
    }

    /// Whether everything within range of `at` is in, but for damaged cells.
    pub(super) fn has_all_near(&self, at: [f64; 3]) -> bool {
        self.cells.values().all(|cell| {
            let file = &self.file.head.cells[cell.index];
            self.table[cell.index].count > 0 || distance(file, at) > self.range
        })
    }

    fn set_sources(&mut self, wanted: &[(SourceKey, Wanted)]) {
        let mut keys = HashSet::new();
        for &(key, wanted) in wanted {
            keys.insert(key);
            let source = Source {
                frame: LEVEL,
                position: [wanted.at[0], 0.0, wanted.at[2]],
                velocity: [wanted.velocity[0], 0.0, wanted.velocity[2]],
                range_scale: wanted
                    .reach
                    .map_or(wanted.scale, |reach| (reach / self.range) as f32),
                priority: wanted.priority,
                channels: 1 << PLANTS.0,
            };
            self.grid.set_source(key, Some(source));
        }
        for gone in self.sources.difference(&keys) {
            self.grid.set_source(*gone, None);
        }
        self.sources = keys;
    }

    /// Takes what was read. A damaged cell is left out for good, and said once.
    fn take_reads(&mut self) {
        let results = self
            .results
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        while let Ok((id, records)) = results.try_recv() {
            self.reading -= 1;
            let order = Order::Prepare(id);
            let outcome = match (records, self.cells.get_mut(&id)) {
                (Ok(records), Some(cell)) => {
                    let bytes = records.len() as u64 * SLOT_BYTES;
                    cell.records = records;
                    Outcome::Done { bytes }
                }
                (Err(error), _) => {
                    tracing::error!("a cell of plants is left out: {error}");
                    if let Some(cell) = self.cells.remove(&id) {
                        self.file.damaged().insert(cell.index);
                    }
                    self.grid.remove_chunks(&[id]);
                    Outcome::Failed
                }
                (Ok(_), None) => Outcome::Failed,
            };
            self.grid.report(order, outcome, Duration::ZERO);
        }
    }

    /// Puts a cell's records in the array; false when the array has no room for them.
    fn place(&mut self, id: ChunkId) -> bool {
        let Some(cell) = self.cells.get(&id) else {
            return false;
        };
        let (index, len) = (cell.index, cell.records.len() as u32);
        let slot = self.pool.alloc(len).or_else(|| {
            self.pack();
            self.pool.alloc(len)
        });
        let Some(slot) = slot else {
            return false;
        };
        let Some(cell) = self.cells.get_mut(&id) else {
            return false;
        };
        self.pool.write(slot, &std::mem::take(&mut cell.records));
        let file = &self.file.head.cells[index];
        self.table[index] = file.placed_at(slot, file.count);
        true
    }

    /// Lays the cells that are in out from the start, where the free slots lie too far apart.
    fn pack(&mut self) {
        let held: Vec<(usize, Vec<StoredInstance>)> = (self.table.iter().enumerate())
            .filter(|(_, cell)| cell.count > 0)
            .map(|(index, cell)| {
                let len = cell.count * cell.form().slots();
                (index, self.pool.read(cell.first_slot(), len))
            })
            .collect();
        self.pool.clear();
        for (index, records) in held {
            // They fitted before, one after another at most.
            if let Some(slot) = self.pool.alloc(records.len() as u32) {
                self.pool.write(slot, &records);
                self.table[index] = self.table[index].placed_at(slot, self.table[index].count);
            } else {
                self.table[index] = self.table[index].placed_at(0, 0);
            }
        }
    }

    fn take_out(&mut self, id: ChunkId, step: u64) {
        let Some(cell) = self.cells.get_mut(&id) else {
            return;
        };
        let held = self.table[cell.index];
        if held.count > 0 {
            let len = held.count * held.form().slots();
            cell.records = self.pool.read(held.first_slot(), len);
            self.pool.release(held.first_slot(), len, step);
            self.table[cell.index] = held.placed_at(0, 0);
        }
    }

    /// Gives the component the cells that are in, where they changed or it lost them.
    fn publish(&mut self, world: &mut World, entity: Entity, changed: bool) {
        let bound_anew = world
            .get::<FoliageVolume>(entity)
            .is_some_and(|component| component.key != self.published);
        if !changed && !bound_anew {
            return;
        }
        if let Some(mut component) = world.get_mut::<FoliageVolume>(entity) {
            component.instances = Arc::from(self.pool.records());
            component.cells = Arc::from(self.table.as_slice());
            component.key = StoredLayerKey(revised_key(self.file.key()));
            self.published = component.key;
        }
    }

    /// Says once that the limit leaves a cell near a viewer out. With nothing under way, one
    /// that is not in was left out for room.
    fn check_full(&mut self, limit: u64, memory: u64, wanted: &[(SourceKey, Wanted)]) {
        if self.full || !self.unchecked || self.reading > 0 || memory == u64::MAX {
            return;
        }
        self.unchecked = false;
        let mut viewers = wanted.iter().filter(|(_, wanted)| wanted.reach.is_none());
        self.full = self.grid.memory(PLANTS) > memory / 2
            && !viewers.all(|(_, wanted)| self.has_all_near(wanted.at));
        if self.full {
            tracing::warn!(
                "'{}': the plants in range pass the {limit} bytes a layer may hold: the furthest \
                 are left out",
                self.file.path.display()
            );
        }
    }

    /// One tick of the grid's orders; true when a cell came or went.
    fn carry_out(&mut self, step: u64, run: Runner) -> bool {
        let now = Duration::from_millis(step);
        let (mut wanted, mut changed) = (Vec::new(), false);
        while let Some(order) = self.grid.next(now) {
            let outcome = match order {
                Order::Prepare(id) => {
                    wanted.push(id);
                    continue;
                }
                Order::Activate(id) => {
                    let bytes = self
                        .cells
                        .get(&id)
                        .map_or(0, |cell| cell.records.len() as u64 * SLOT_BYTES);
                    changed = true;
                    if self.place(id) {
                        Outcome::Done { bytes }
                    } else {
                        Outcome::Failed
                    }
                }
                Order::Deactivate(id) => {
                    self.take_out(id, step);
                    changed = true;
                    let bytes = self.cells.get(&id).map_or(0, |cell| cell.records.len());
                    Outcome::Done {
                        bytes: bytes as u64 * SLOT_BYTES,
                    }
                }
                Order::Release(id) => {
                    if let Some(cell) = self.cells.get_mut(&id) {
                        cell.records = Vec::new();
                    }
                    Outcome::Done { bytes: 0 }
                }
            };
            self.grid.report(order, outcome, Duration::ZERO);
        }
        self.read(wanted, run);
        changed
    }

    fn read(&mut self, wanted: Vec<ChunkId>, run: Runner) {
        let asked: Vec<(ChunkId, usize)> = wanted
            .iter()
            .filter_map(|&id| Some((id, self.cells.get(&id)?.index)))
            .collect();
        if asked.is_empty() {
            return;
        }
        self.reading += asked.len();
        let (file, send) = (Arc::clone(&self.file), self.send.clone());
        run(Box::new(move || {
            // In the order given: the nearest first.
            for (id, index) in asked {
                if send.send((id, read_cell(&file, index))).is_err() {
                    break;
                }
            }
        }));
    }
}

/// The verified records of cell `index`.
fn read_cell(file: &StreamedFile, index: usize) -> Result<Vec<StoredInstance>, String> {
    let fail = |error: &dyn std::fmt::Display| format!("'{}': {error}", file.path.display());
    let range = file.head.cell_range(index);
    let range = range.ok_or_else(|| fail(&"no such cell"))?;
    let mut from = engine_fs::virtual_fs::open_read(&file.path).map_err(|e| fail(&e))?;
    from.seek(SeekFrom::Start(range.start))
        .map_err(|e| fail(&e))?;
    let mut bytes = vec![0; (range.end - range.start) as usize];
    from.read_exact(&mut bytes).map_err(|e| fail(&e))?;
    file.head.decode_cell(index, &bytes).map_err(|e| fail(&e))
}

fn config(edge: f64, range: f64, memory: u64) -> ChannelConfig {
    ChannelConfig {
        cell_size: edge,
        range,
        leave_at: KEEP,
        min_stay: Duration::ZERO,
        memory,
    }
}

/// Somewhere cells are wanted.
#[derive(Clone, Copy)]
struct Wanted {
    at: [f64; 3],
    velocity: [f64; 3],
    /// Times the layer's range, for a viewer.
    scale: f32,
    /// Metres, for what does not look as far as plants are drawn.
    reach: Option<f64>,
    priority: i8,
}

/// The viewers, the bodies that move and the places asked about.
fn wanted(world: &World) -> Vec<(SourceKey, Wanted)> {
    let mut wanted: Vec<(SourceKey, Wanted)> = Vec::new();
    for (number, source) in streaming_sources(world).iter().enumerate() {
        let key = source
            .id
            .map_or(number as u64, |id| 1 << 61 | id.to_bits() as u64);
        wanted.push((SourceKey(key), viewer(source)));
    }
    let mut bodies = Vec::new();
    for registration in pulsar_plugins::registered::<StreamingBodiesRegistration>() {
        (registration.bodies)(world, &mut bodies);
    }
    let mut squares = HashMap::new();
    let mut near = |kind: u64, at: [f64; 3], velocity: [f64; 3], reach: f64, priority: i8| {
        let [x, z] = [at[0], at[2]].map(|v| (v / SQUARE).floor() as i64);
        // The reach is to the edges of the square from its middle.
        let reach = reach + SQUARE * std::f64::consts::FRAC_1_SQRT_2;
        let key = kind << 62 | (x as u64 & 0x3fff_ffff) << 30 | (z as u64 & 0x3fff_ffff);
        let place = Wanted {
            at: [(x as f64 + 0.5) * SQUARE, 0.0, (z as f64 + 0.5) * SQUARE],
            velocity,
            scale: 1.0,
            reach: Some(reach),
            priority,
        };
        let known = squares.entry(key).or_insert(place);
        known.reach = Some(known.reach.map_or(reach, |known| known.max(reach)));
    };
    for body in &bodies {
        near(2, body.position, body.velocity, BODY_REACH + body.radius, 0);
    }
    for region in crate::solid::waiting(world) {
        // Over the ground: a question has no heights.
        let [low, high] = [region.min, region.max].map(|end| [end.x, 0.0, end.z]);
        let middle: [f64; 3] = std::array::from_fn(|axis| (low[axis] + high[axis]) * 0.5);
        let half = (high[0] - low[0]).hypot(high[2] - low[2]) * 0.5;
        if middle[0].is_finite() && middle[2].is_finite() && half.is_finite() {
            near(3, middle, [0.0; 3], half, -1);
        }
    }
    wanted.extend(
        squares
            .into_iter()
            .map(|(key, place)| (SourceKey(key), place)),
    );
    wanted
}

fn viewer(source: &StreamingSource) -> Wanted {
    Wanted {
        at: source.position,
        velocity: source.velocity,
        // Never nearer than the plants are drawn.
        scale: source.range_scale.clamp(1.0, 4.0),
        reach: None,
        priority: source.priority,
    }
}

/// One tick: reads the cells that are wanted now and drops those that are not
/// (the game's tick phase).
pub fn step(world: &mut World) {
    let streamed: Vec<(Entity, Arc<StreamedFile>, f64)> = world
        .query::<&FoliageVolume>()
        .filter_map(|(entity, volume)| Some((entity, volume.stream.clone()?, range_of(volume))))
        .collect();
    let streams = world.extension::<Streams>();
    let mut state = streams.0.lock().unwrap_or_else(PoisonError::into_inner);
    state
        .volumes
        .retain(|entity, _| streamed.iter().any(|(there, ..)| there == entity));
    if streamed.is_empty() {
        return;
    }
    profiling::profile_scope!("Foliage::Stream");
    state.step += 1;
    let (step, run) = (state.step, state.runner.unwrap_or(in_background));
    let limit = state.limit.unwrap_or(LIMIT);
    let wanted = wanted(world);
    for (entity, file, range) in streamed {
        let key = world
            .get::<FoliageVolume>(entity)
            .map_or_else(Default::default, |component| component.key);
        let volume = state
            .volumes
            .entry(entity)
            .or_insert_with(|| Volume::new(Arc::clone(&file), key));
        // A volume of another file holds none of what was read for the one before.
        if !Arc::ptr_eq(&volume.file, &file) {
            *volume = Volume::new(file, key);
        }
        volume.range = range;
        // A layer that keeps all of its cells has no limit: nothing visible may be missing. The
        // grid gets less than the array holds, for the gaps between the cells.
        let (slots, memory) = if range == WHOLE {
            (MOST_SLOTS, u64::MAX)
        } else {
            let slots = (limit / SLOT_BYTES).min(u64::from(MOST_SLOTS));
            (slots as u32, limit / 4 * 3)
        };
        volume.pool.set_limit(slots);
        let edge = f64::from(volume.file.head.cell_edge);
        volume.grid.set_channel(PLANTS, config(edge, range, memory));
        volume.pool.reclaim(step);
        volume.take_reads();
        volume.set_sources(&wanted);
        let changed = volume.carry_out(step, run);
        volume.unchecked |= changed;
        volume.publish(world, entity, changed);
        volume.check_full(limit, memory, &wanted);
    }
}

/// Whether the plants around `source` are in (`AreaReadyRegistration`).
pub fn is_ready(world: &World, source: &StreamingSource) -> bool {
    let streams = world.extension::<Streams>();
    let state = streams.0.lock().unwrap_or_else(PoisonError::into_inner);
    let mut streamed = world
        .query::<&FoliageVolume>()
        .filter(|(_, volume)| volume.stream.is_some());
    streamed.all(|(entity, _)| {
        let volume = state.volumes.get(&entity);
        volume.is_some_and(|volume| volume.full || volume.has_all_near(source.position))
    })
}
