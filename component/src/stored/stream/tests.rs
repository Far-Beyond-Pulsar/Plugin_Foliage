use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

use engine_backend::scene::level_streaming::sources::{StreamingSource, collect};
use engine_backend::scene::level_streaming::{StreamingBodiesRegistration, StreamingBody};
use helio_foliage_api::{PlacedInstance, StoredFoliage, StoredType, placed_instance};
use pulsar_scenedb::{Entity, World};
use pulsar_solids::{ColumnArea, Footing, SolidColumns, SolidSource};

use super::pace::{PACE, Pace};
use super::pool::{COOLING, SlotPool};
use super::run::{RETRY, Runner, Streams, TRIES, distance};
use super::*;
use crate::stored_host::Wants;
use crate::stored_pick::StoredPickGrid;
use helio_mesh_api::{CanopyVolumes, RayPlantGroup, RayPlants};

/// Metres to the side of a cell, and the plants of each.
const EDGE: f64 = 64.0;
const PER_CELL: usize = 40;
const DRAWN: f32 = 200.0;

/// Bodies that the tests place (`StreamingBodiesRegistration`).
#[derive(Default)]
struct Bodies(std::sync::Mutex<Vec<StreamingBody>>);

pulsar_plugins::inventory::submit! {
    StreamingBodiesRegistration {
        origin: pulsar_plugins::engine_origin!(),
        name: "foliage.test_bodies",
        bodies: |world, out| out.extend_from_slice(&world.extension::<Bodies>().0.lock().unwrap()),
    }
}

thread_local! {
    /// Reads that wait, with the tick they were asked in.
    static READS: RefCell<Vec<Box<dyn FnOnce() + Send>>> = const { RefCell::new(Vec::new()) };
}

fn hold(job: Box<dyn FnOnce() + Send>) {
    READS.with(|reads| reads.borrow_mut().push(job));
}

fn types() -> Vec<StoredType> {
    let kind = |mesh: &str| StoredType {
        mesh: mesh.into(),
        materials: String::new(),
        radius: 2.0,
        height: 8.0,
    };
    vec![kind("a.mesh"), kind("b.mesh")]
}

/// A layer of `side` by `side` cells round the origin.
fn forest(side: i32) -> StoredFoliage {
    let half = f64::from(side / 2);
    let plants = (0..side * side).flat_map(move |at| {
        let cell = [at % side, at / side].map(|c| (f64::from(c) - half) * EDGE);
        (0..PER_CELL).map(move |i| {
            let at = [
                cell[0] + i as f64 * 1.5 + 0.5,
                1.0,
                cell[1] + (i % 7) as f64 * 8.0 + 0.5,
            ];
            PlacedInstance::upright((i % 2) as u16, at, i as f32, 1.0)
        })
    });
    StoredFoliage::build(EDGE as f32, types(), plants)
}

fn file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let folder = std::env::temp_dir().join(format!("foliage_stream_{}", std::process::id()));
    engine_fs::virtual_fs::create_dir_all(&folder).unwrap();
    let path = folder.join(format!("{name}.foliage"));
    engine_fs::virtual_fs::write_file(&path, bytes).unwrap();
    path
}

struct Game {
    world: World,
    volume: Entity,
    whole: StoredFoliage,
    viewer: [f64; 3],
}

impl Game {
    /// A game on `bytes`, drawing its plants to `ends` metres (both kinds), or `b` without.
    fn on(name: &str, whole: StoredFoliage, bytes: &[u8], ends: &[(&str, f32)]) -> Self {
        let path = file(name, bytes);
        let payload = load_by_distance(path.to_str().unwrap()).unwrap();
        let head = &payload.downcast_ref::<Payload>().expect("a head").0;
        let distances = ends
            .iter()
            .map(|(mesh, end)| crate::stored::PlantDrawDistance {
                mesh: (*mesh).into(),
                fade_start: 0.0,
                draw_distance: *end,
            });
        let mut layer = FoliageVolume {
            enabled: true,
            file: path.to_string_lossy().into_owned(),
            draw_distances: distances.collect(),
            ..Default::default()
        };
        layer.take_head(Arc::clone(head));
        let mut world = World::new();
        let volume = world.spawn();
        world.insert(volume, layer);
        Self {
            world,
            volume,
            whole,
            viewer: [0.0; 3],
        }
    }

    fn drawn(name: &str, side: i32) -> Self {
        let whole = forest(side);
        let bytes = whole.encode();
        Self::on(name, whole, &bytes, &[("", DRAWN)])
    }

    fn layer(&self) -> &FoliageVolume {
        self.world.get::<FoliageVolume>(self.volume).unwrap()
    }

    fn streams(&self) -> std::sync::Arc<Streams> {
        self.world.extension::<Streams>()
    }

    fn set(&self, runner: Runner, limit: Option<u64>) {
        let streams = self.streams();
        let mut state = streams.0.lock().unwrap();
        (state.runner, state.limit) = (Some(runner), limit);
    }

    fn tick(&mut self, velocity: [f64; 3]) {
        let source = StreamingSource {
            velocity,
            ..StreamingSource::at(self.viewer)
        };
        collect(&self.world, vec![source]);
        step(&mut self.world);
    }

    /// Ticks until nothing more comes, with reads that are done at once.
    fn settle(&mut self) {
        let limit = self.streams().0.lock().unwrap().limit;
        self.set(|job| job(), limit);
        let (mut quiet, mut key) = (0, self.layer().key);
        for _ in 0..1000 {
            self.tick([0.0; 3]);
            quiet = if self.layer().key == key {
                quiet + 1
            } else {
                0
            };
            key = self.layer().key;
            if quiet == 20 {
                return;
            }
        }
        panic!("cells keep coming and going");
    }

    /// The plants of cell `index` that are in the component.
    fn held(&self, index: usize) -> Vec<PlacedInstance> {
        let layer = self.layer();
        let cell = &layer.cells[index];
        (0..cell.count)
            .map(|k| placed_instance(cell, &layer.instances, k).unwrap())
            .collect()
    }

    /// The plants of cell `index` in the whole layer.
    fn expected(&self, index: usize) -> Vec<PlacedInstance> {
        let cell = &self.whole.cells[index];
        (0..cell.count)
            .map(|k| placed_instance(cell, &self.whole.instances, k).unwrap())
            .collect()
    }

    /// Every plant drawn from the viewer is in, as the whole layer has it.
    fn assert_all_drawn_are_in(&self) {
        for (index, cell) in self.whole.cells.iter().enumerate() {
            if distance(cell, self.viewer) <= f64::from(DRAWN) {
                assert_eq!(
                    self.held(index),
                    self.expected(index),
                    "cell {:?} seen from {:?}",
                    cell.coord,
                    self.viewer
                );
            }
        }
    }

    fn resident(&self) -> usize {
        self.layer().cells.iter().filter(|c| c.count > 0).count()
    }

    /// No two cells share a slot.
    fn assert_no_overlap(&self) {
        let layer = self.layer();
        let mut taken = HashSet::new();
        for cell in layer.cells.iter().filter(|cell| cell.count > 0) {
            for slot in cell.first_slot()..cell.end_slot().unwrap() {
                assert!((slot as usize) < layer.instances.len());
                assert!(taken.insert(slot), "slot {slot} is held twice");
            }
        }
    }
}

#[test]
fn every_plant_drawn_is_in_after_a_move_and_the_far_ones_are_not() {
    let mut game = Game::drawn("move", 24);
    assert_eq!(game.resident(), 0, "the head alone");
    game.settle();
    game.assert_all_drawn_are_in();
    assert!(game.resident() < game.whole.cells.len() / 2);
    let key = game.layer().key;
    game.viewer = [600.0, 0.0, -500.0];
    game.settle();
    game.assert_all_drawn_are_in();
    assert_ne!(game.layer().key, key, "other contents, another key");
    assert_eq!(game.held(0), Vec::new(), "the far corner is out");
    assert_eq!(
        game.layer().kind_counts.iter().sum::<u32>() as usize,
        game.whole.plants()
    );
}

/// A rebuilt component is given the head again: it gets the cells that are in at once.
#[test]
fn a_volume_bound_anew_gets_its_cells_back() {
    let mut game = Game::drawn("anew", 24);
    game.settle();
    let file = game.layer().stream.clone().unwrap();
    let mut volume = game.world.get_mut::<FoliageVolume>(game.volume).unwrap();
    volume.take_head(file);
    drop(volume);
    assert_eq!(game.resident(), 0);
    game.tick([0.0; 3]);
    game.assert_all_drawn_are_in();
}

/// What is held follows what is drawn, not the size of the world.
#[test]
fn a_layer_four_times_as_large_holds_no_more_bytes() {
    let held = |name: &str, side: i32| {
        let mut game = Game::drawn(name, side);
        game.settle();
        game.assert_all_drawn_are_in();
        (game.layer().instances.len(), game.resident())
    };
    assert_eq!(held("small", 24), held("large", 48));
}

#[test]
fn a_flight_at_50_metres_a_second_misses_no_cell_that_is_drawn() {
    let mut game = Game::drawn("flight", 40);
    game.viewer = [-700.0, 30.0, 0.0];
    game.settle();
    game.set(hold, None);
    // Ticks of a tenth of a second; what a tick asks for is read two ticks on.
    let mut late: Vec<Vec<Box<dyn FnOnce() + Send>>> = vec![Vec::new(), Vec::new()];
    for _ in 0..280 {
        game.viewer[0] += 5.0;
        late.remove(0).into_iter().for_each(|job| job());
        game.tick([50.0, 0.0, 0.0]);
        late.push(READS.with(RefCell::take));
        game.assert_all_drawn_are_in();
        game.assert_no_overlap();
    }
}

#[test]
fn slots_are_used_again_and_the_array_stays_as_it_is() {
    let mut game = Game::drawn("again", 40);
    game.settle();
    let mut longest = 0;
    for lap in 0..4 {
        for x in [800.0, -800.0, 0.0] {
            game.viewer = [x, 0.0, x / 2.0];
            game.settle();
            game.assert_all_drawn_are_in();
            game.assert_no_overlap();
        }
        if lap == 0 {
            longest = game.layer().instances.len();
        }
        assert_eq!(game.layer().instances.len(), longest);
    }
}

#[test]
fn a_publish_writes_into_the_array_published_before_last() {
    let mut pool = SlotPool::new(8192);
    let records = |kind| vec![PlacedInstance::upright(kind, [0.0; 3], 0.0, 1.0); 10];
    let records = |kind| {
        let plants = records(kind);
        StoredFoliage::build(EDGE as f32, types(), plants).instances
    };
    let place = |pool: &mut SlotPool, kind| {
        let records = records(kind);
        let slot = pool.alloc(records.len() as u32).unwrap();
        pool.write(slot, records.clone());
        (slot as usize..slot as usize + records.len(), records)
    };
    let first = place(&mut pool, 0);
    let one = pool.publish();
    let second = place(&mut pool, 1);
    let two = pool.publish();
    let old = one.as_ptr();
    drop(one);

    // Nothing reads the first any more: it is written again, and has everything.
    let third = place(&mut pool, 0);
    let three = pool.publish();
    assert_eq!(three.as_ptr(), old);
    for (run, records) in [&first, &second, &third] {
        assert_eq!(&three[run.clone()], &records[..]);
    }

    // Someone still reads the second: it stays as it was.
    let was = two.to_vec();
    let fourth = place(&mut pool, 1);
    let four = pool.publish();
    assert_ne!(four.as_ptr(), two.as_ptr());
    assert_eq!(&two[..], &was[..]);
    for (run, records) in [&first, &second, &third, &fourth] {
        assert_eq!(&four[run.clone()], &records[..]);
    }
    assert!(Arc::ptr_eq(&four, &pool.publish()), "nothing was written");
}

#[test]
fn slots_that_are_given_up_cool_before_they_are_used_again() {
    let mut pool = SlotPool::new(8192);
    let (a, b) = (pool.alloc(4096).unwrap(), pool.alloc(4096).unwrap());
    assert_eq!((a, b), (0, 4096));
    assert_eq!(pool.alloc(1), None, "the limit");
    pool.release(a, 4096, 10);
    pool.reclaim(10 + COOLING - 1);
    assert_eq!(pool.alloc(1), None, "a frame may still read them");
    pool.reclaim(10 + COOLING);
    assert_eq!(pool.alloc(4096), Some(a));
}

#[test]
fn a_type_without_a_draw_distance_keeps_every_cell_in() {
    let whole = forest(16);
    let bytes = whole.encode();
    let mut game = Game::on("one_kind", whole, &bytes, &[("a.mesh", DRAWN)]);
    // No limit either: nothing may be missing.
    game.set(|job| job(), Some(1024));
    game.settle();
    for index in 0..game.whole.cells.len() {
        assert_eq!(game.held(index), game.expected(index));
    }
}

#[test]
fn the_limit_leaves_out_the_furthest_cells() {
    let mut game = Game::drawn("limit", 24);
    let cell = PER_CELL as u64 * 16;
    game.set(|job| job(), Some(cell * 16));
    game.settle();
    let resident = game.resident();
    assert!(resident > 0 && resident <= 16, "{resident}");
    assert!(game.layer().instances.len() as u64 * 16 <= cell * 16);
    let middle = game
        .whole
        .cells
        .iter()
        .position(|c| c.coord == [0, 0])
        .unwrap();
    assert_eq!(game.held(middle), game.expected(middle));
    let volume = game.streams();
    assert!(
        !volume.0.lock().unwrap().volumes[&game.volume]
            .short
            .is_empty()
    );
    assert!(is_ready(&game.world, &StreamingSource::at(game.viewer)));
}

/// Having once passed the limit says nothing about another place, or about a larger limit.
#[test]
fn a_volume_that_passed_its_limit_still_waits_elsewhere() {
    let mut game = Game::drawn("full", 24);
    let cell = PER_CELL as u64 * 16;
    let short = |game: &Game| {
        let streams = game.streams();
        let state = streams.0.lock().unwrap();
        !state.volumes[&game.volume].short.is_empty()
    };
    game.set(|job| job(), Some(cell * 16));
    game.settle();
    assert!(short(&game));

    let there = StreamingSource::at([500.0, 0.0, 500.0]);
    assert!(!is_ready(&game.world, &there), "nothing is in there");
    game.viewer = there.position;
    game.settle();
    assert!(short(&game));
    assert!(is_ready(&game.world, &there));

    game.set(|job| job(), None);
    game.settle();
    assert!(!short(&game), "all fit");
    game.assert_all_drawn_are_in();
    assert!(!is_ready(
        &game.world,
        &StreamingSource::at([-500.0, 0.0, 0.0])
    ));
}

#[test]
fn a_teleport_waits_until_its_plants_are_in() {
    let mut game = Game::drawn("teleport", 24);
    let there = StreamingSource::at([500.0, 0.0, 500.0]);
    assert!(!is_ready(&game.world, &there), "not looked at yet");
    game.settle();
    assert!(!is_ready(&game.world, &there));
    game.viewer = there.position;
    game.settle();
    assert!(is_ready(&game.world, &there));
}

/// A plant keeps its number while cells are out, and an edit reads the whole layer, once.
#[test]
fn an_edit_brings_the_whole_layer_in_and_keeps_it() {
    let mut game = Game::drawn("edit", 24);
    game.settle();
    let numbering = StoredPickGrid::build(&game.whole.cells, &game.whole.types);
    let layer = game.layer();
    let near = layer.cells.iter().position(|c| c.count > 0).unwrap() as u32;
    let number = layer.number_at(layer.pick_grid(), near, 3);
    assert_eq!(number, u64::from(numbering.first_plant(near) + 3));

    let plants = crate::stored_instances::in_layer(0, &Default::default());
    assert!(plants.is_empty());
    let one = pulsar_scene_model::HandleSet::from_ranges(vec![(number, 1)]);
    let mut volume = game.world.get_mut::<FoliageVolume>(game.volume).unwrap();
    assert_eq!(volume.remove_plants(&one).len(), 1);
    drop(volume);
    assert!(game.layer().stream.is_none());
    let total = game.whole.plants() - 1;
    let count = |game: &Game| {
        game.layer()
            .cells
            .iter()
            .map(|c| c.count as usize)
            .sum::<usize>()
    };
    assert_eq!(count(&game), total);
    game.viewer = [700.0, 0.0, 700.0];
    game.settle();
    assert_eq!(count(&game), total, "it stays");
}

#[test]
fn a_damaged_cell_is_left_out_and_nobody_waits_for_it() {
    let whole = forest(8);
    let mut bytes = whole.encode();
    // The last record of the file is the last cell's.
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    let damaged = whole.cells.len() - 1;
    let mut game = Game::on("damaged", whole, &bytes, &[("", 2000.0)]);
    game.settle();
    assert_eq!(game.resident(), game.whole.cells.len() - 1);
    assert_eq!(game.held(damaged), Vec::new());
    assert!(is_ready(&game.world, &StreamingSource::at(game.viewer)));
    let layer = game.layer();
    let file = layer.stream.as_ref().unwrap();
    assert!(file.absent(&layer.cells).is_empty());
}

#[test]
fn an_old_file_is_read_whole() {
    const OLD: &[u8] = include_bytes!("../../../../tests/fixtures/v1_layer.foliage");
    let path = file("old", OLD);
    let payload = load_by_distance(path.to_str().unwrap()).unwrap();
    let whole = payload.downcast_ref::<LoadedFoliage>().expect("whole");
    assert_eq!(
        whole.cells[..],
        StoredFoliage::decode(OLD).unwrap().cells[..]
    );
    let short = file("old_short", &OLD[..12]);
    assert!(load_by_distance(short.to_str().unwrap()).is_err());
}

/// A body far from the viewer has the plants round it.
#[test]
fn a_body_far_away_has_its_plants() {
    let mut game = Game::drawn("body", 40);
    let at = [900.0, 1.0, 900.0];
    game.settle();
    let there = |c: &helio_foliage_api::StoredCell| distance(c, at) == 0.0;
    let index = game.whole.cells.iter().position(there).unwrap();
    assert_eq!(game.held(index), Vec::new());
    game.world
        .extension::<Bodies>()
        .0
        .lock()
        .unwrap()
        .push(StreamingBody {
            position: at,
            velocity: [0.0; 3],
            radius: 1.0,
        });
    game.settle();
    assert_eq!(game.held(index), game.expected(index));
    assert!(game.resident() < game.whole.cells.len() / 4);
}

/// Who asks what stands on the ground where nothing is in gets it read.
#[test]
fn a_question_about_the_ground_far_away_is_read_for() {
    let mut game = Game::drawn("question", 40);
    game.settle();
    crate::solid::sources(&game.world, &mut Vec::new());
    let solids = crate::solid::solids_of(&game.world, game.volume).expect("known");
    let area = ColumnArea {
        min: [900.0, 900.0],
        cell: 1.0,
        size: [8, 8],
    };
    let mut columns = SolidColumns::default();
    assert_eq!(solids.footing(&area, &mut columns), Footing::Loading);
    game.settle();
    let there = |c: &helio_foliage_api::StoredCell| distance(c, [900.0, 0.0, 900.0]) == 0.0;
    let index = game.whole.cells.iter().position(there).unwrap();
    assert_eq!(game.held(index), game.expected(index));
}

/// A plant keeps its number and its owner whether its cell is in or out. What decides a plant's
/// level of detail is the drawing's choice by its distance, made on the GPU from the cell and the
/// record: it writes to neither, and there is no CPU side of it to ask here.
#[test]
fn a_plant_keeps_its_number_and_owner_as_its_cell_comes_and_goes() {
    use pulsar_scene_model::attachments::{ComponentAttachments, ComponentOwner};
    let mut game = Game::drawn("identity", 40);
    let object = game.world.spawn();
    game.world
        .insert(object, ComponentAttachments(vec![game.volume]));
    game.world
        .insert(game.volume, ComponentOwner::new(object, true));
    let index = game
        .whole
        .cells
        .iter()
        .position(|c| c.coord == [6, 6])
        .unwrap();
    let place = 3;
    let plant = game.expected(index)[place as usize];
    let number = u64::from(
        StoredPickGrid::build(&game.whole.cells, &game.whole.types).first_plant(index as u32)
            + place,
    );
    let count = |game: &Game| {
        let fns = &crate::stored_instances::STORED_SUB_OBJECTS;
        (fns.numbering.unwrap())(&game.world, object)
    };
    let numbering = count(&game);
    let number_of = |game: &Game| {
        let layer = game.layer();
        layer.number_at(layer.pick_grid(), index as u32, place)
    };
    // The number a ray that comes down on the plant gives, and the volume and place it stands for.
    let picked = |game: &Game| {
        let fns = &crate::stored_instances::STORED_SUB_OBJECTS;
        let [x, y, z] = plant.position.map(|v| v as f32);
        let mut hits = Vec::new();
        let above = glam::Vec3::new(x, y + 100.0, z);
        (fns.pick_ray)(&game.world, object, above, glam::Vec3::NEG_Y, 8, &mut hits);
        let handles: Vec<u64> = hits.iter().map(|hit| hit.handle.0).collect();
        let set = pulsar_scene_model::HandleSet::from_ranges(vec![(number, 1)]);
        let mut owners = Vec::new();
        crate::stored_instances::selected_plants(&game.world, object, &set, 8, |entity, at| {
            owners.push((entity, at.cell, at.place));
        });
        (handles, owners)
    };
    let here = (vec![number], vec![(game.volume, index as u32, place)]);

    assert_eq!(number_of(&game), number, "before its cell comes");
    assert_eq!(picked(&game), (Vec::new(), Vec::new()));

    let there = [plant.position[0], 0.0, plant.position[2]];
    game.viewer = there;
    game.settle();
    let slot = game.layer().cells[index].first_slot();
    assert_eq!((number_of(&game), picked(&game)), (number, here.clone()));

    game.viewer = [-700.0, 0.0, -700.0];
    game.settle();
    assert_eq!(game.layer().cells[index].count, 0);
    assert_eq!((number_of(&game), count(&game)), (number, numbering));

    game.viewer = there;
    game.settle();
    assert_ne!(game.layer().cells[index].first_slot(), slot, "another slot");
    assert_eq!((number_of(&game), picked(&game)), (number, here.clone()));

    let mut volume = game.world.get_mut::<FoliageVolume>(game.volume).unwrap();
    assert!(volume.bring_all_in());
    drop(volume);
    assert_eq!((number_of(&game), picked(&game)), (number, here));
    assert_eq!(count(&game), numbering);
}

/// Moves the viewer to `x` and ticks once: the reads it asked for, not run.
fn asked(game: &mut Game, x: f64) -> Vec<Box<dyn FnOnce() + Send>> {
    game.viewer = [x, 0.0, 0.0];
    game.tick([0.0; 3]);
    READS.with(RefCell::take)
}

fn run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    jobs.into_iter().for_each(|job| job());
}

/// What comes beyond the draw distance waits for company, at most fifteen steps.
#[test]
fn changes_that_nobody_waits_for_are_gathered() {
    let mut game = Game::drawn("gathered", 40);
    game.settle();
    game.set(hold, None);
    let first = asked(&mut game, 20.0);
    let second = asked(&mut game, 40.0);
    assert!(!first.is_empty() && !second.is_empty());
    let key = game.layer().key;
    run(first);
    // The second reads stay under way.
    let mut waited = 0;
    while game.layer().key == key {
        game.tick([0.0; 3]);
        waited += 1;
        assert!(waited <= PACE + 1, "never published");
    }
    assert!(waited > PACE / 2, "published after {waited} steps");
    game.assert_all_drawn_are_in();
}

#[test]
fn publishes_that_nobody_waits_for_are_steps_apart() {
    let mut game = Game::drawn("apart", 40);
    game.viewer = [-400.0, 0.0, 0.0];
    game.settle();
    let (mut key, mut at) = (game.layer().key, Vec::new());
    for tick in 0..300u64 {
        game.viewer[0] += 2.0;
        game.tick([0.0; 3]);
        game.assert_all_drawn_are_in();
        if game.layer().key != key {
            key = game.layer().key;
            at.push(tick);
        }
    }
    assert!(at.len() > 3, "{at:?}");
    assert!(
        at.windows(2).all(|pair| pair[1] - pair[0] >= PACE),
        "{at:?}"
    );
}

/// Readiness is of what the component has, not of what waits to be given to it.
#[test]
fn an_area_is_ready_once_its_plants_are_published() {
    let mut game = Game::drawn("ready", 40);
    game.settle();
    for x in [20.0, 40.0] {
        game.viewer = [x, 0.0, 0.0];
        game.tick([0.0; 3]);
        game.tick([0.0; 3]);
    }
    let here = StreamingSource::at(game.viewer);
    assert!(!is_ready(&game.world, &here), "in, not published");
    for _ in 0..PACE {
        game.tick([0.0; 3]);
    }
    assert!(is_ready(&game.world, &here));
}

/// A body does not wait for the pace.
#[test]
fn a_cell_a_body_waits_for_is_published_at_once() {
    let mut game = Game::drawn("urgent", 40);
    game.settle();
    game.set(hold, None);
    // Something stays under way.
    let under_way = asked(&mut game, 20.0);
    assert!(!under_way.is_empty());
    let at = [900.0, 1.0, 900.0];
    game.world
        .extension::<Bodies>()
        .0
        .lock()
        .unwrap()
        .push(StreamingBody {
            position: at,
            velocity: [0.0; 3],
            radius: 1.0,
        });
    let body = asked(&mut game, 20.0);
    run(body);
    game.tick([0.0; 3]);
    let there = |c: &helio_foliage_api::StoredCell| distance(c, at) == 0.0;
    let index = game.whole.cells.iter().position(there).unwrap();
    assert_eq!(game.held(index), game.expected(index));
}

/// Nor does a viewer for what it would see drawn.
#[test]
fn a_cell_a_viewer_would_see_is_published_at_once() {
    let mut game = Game::drawn("seen", 40);
    game.settle();
    game.set(hold, None);
    let under_way = asked(&mut game, 20.0);
    assert!(!under_way.is_empty());
    let there = asked(&mut game, 800.0);
    run(there);
    game.tick([0.0; 3]);
    let under = |c: &helio_foliage_api::StoredCell| distance(c, game.viewer) == 0.0;
    let index = game.whole.cells.iter().position(under).unwrap();
    assert_eq!(game.held(index), game.expected(index));
}

/// Packing moves every cell, so it cannot wait.
#[test]
fn a_packed_array_is_published_at_once() {
    let mut game = Game::drawn("packed", 24);
    game.settle();
    for _ in 0..2 {
        game.viewer = [20.0, 0.0, 0.0];
        game.tick([0.0; 3]);
    }
    let key = game.layer().key;
    let streams = game.streams();
    let mut state = streams.0.lock().unwrap();
    state.volumes.get_mut(&game.volume).unwrap().pack();
    drop(state);
    game.tick([0.0; 3]);
    assert_ne!(game.layer().key, key);
    game.assert_all_drawn_are_in();
    game.assert_no_overlap();
}

#[test]
fn slots_cool_from_the_publish_that_stops_naming_them() {
    let mut pool = SlotPool::new(4096);
    let slots = pool.alloc(4096).unwrap();
    let mut pace = Pace::default();
    pace.changed(1);
    pace.give_up(slots, 4096);
    pool.reclaim(100);
    assert_eq!(pool.alloc(1), None, "still named");
    pace.published(100, &mut pool);
    pool.reclaim(100 + COOLING - 1);
    assert_eq!(pool.alloc(1), None);
    pool.reclaim(100 + COOLING);
    assert_eq!(pool.alloc(4096), Some(slots));
}

/// A file that cannot be read for a while loses no cell.
#[test]
fn a_cell_that_could_not_be_read_is_read_again() {
    let whole = forest(8);
    let bytes = whole.encode();
    let mut game = Game::on("transient", whole, &bytes, &[("", 2000.0)]);
    let file = std::path::PathBuf::from(&game.layer().file);
    let hidden = file.with_extension("away");
    engine_fs::virtual_fs::rename(&file, &hidden).unwrap();
    game.set(hold, None);
    let mut jobs = asked(&mut game, 0.0);
    assert!(!jobs.is_empty());
    let mut ticks = 1;
    // Until every cell has been tried once.
    while !jobs.is_empty() {
        run(jobs);
        jobs = asked(&mut game, 0.0);
        ticks += 1;
    }
    for _ in ticks..RETRY {
        assert!(asked(&mut game, 0.0).is_empty(), "not every tick");
    }
    assert_eq!(game.resident(), 0);
    assert!(!is_ready(&game.world, &StreamingSource::at(game.viewer)));
    let layer = game.layer();
    let streamed = layer.stream.as_ref().unwrap();
    assert!(
        !streamed.absent(&layer.cells).is_empty(),
        "none is given up"
    );
    engine_fs::virtual_fs::rename(&hidden, &file).unwrap();
    game.set(|job| job(), None);
    for _ in 0..RETRY {
        game.tick([0.0; 3]);
    }
    game.settle();
    assert_eq!(game.resident(), game.whole.cells.len());
}

/// A file that is too short for a cell has that cell no more.
#[test]
fn a_cell_the_file_is_too_short_for_is_damaged() {
    let whole = forest(8);
    let bytes = whole.encode();
    let short = bytes[..bytes.len() - 8].to_vec();
    let mut game = Game::on("short", whole, &bytes, &[("", 2000.0)]);
    engine_fs::virtual_fs::write_file(game.layer().file.as_ref(), &short).unwrap();
    game.settle();
    assert_eq!(game.resident(), game.whole.cells.len() - 1);
    assert!(is_ready(&game.world, &StreamingSource::at(game.viewer)));
}

#[test]
fn a_cell_that_stays_unreadable_is_given_up() {
    let whole = forest(4);
    let bytes = whole.encode();
    let mut game = Game::on("unreadable", whole, &bytes, &[("", 2000.0)]);
    let file = std::path::PathBuf::from(&game.layer().file);
    engine_fs::virtual_fs::rename(&file, &file.with_extension("away")).unwrap();
    game.set(|job| job(), None);
    let ready = |game: &Game| is_ready(&game.world, &StreamingSource::at(game.viewer));
    for _ in 0..u64::from(TRIES - 1) * RETRY {
        game.tick([0.0; 3]);
    }
    assert!(!ready(&game), "tried again, not given up");
    for _ in 0..2 * RETRY {
        game.tick([0.0; 3]);
    }
    assert!(ready(&game), "nobody waits for it any more");
    assert_eq!(game.resident(), 0);
}

/// A layer that keeps all of its cells loads at the pace: no viewer is nearer to being done
/// for one cell of it.
#[test]
fn a_layer_that_keeps_every_cell_is_published_at_the_pace_while_it_loads() {
    let whole = forest(16);
    let bytes = whole.encode();
    let mut game = Game::on("paced_whole", whole, &bytes, &[("a.mesh", DRAWN)]);
    game.set(hold, None);
    let first = asked(&mut game, 0.0);
    run(first);
    // More is under way.
    assert!(!asked(&mut game, 0.0).is_empty());
    assert_eq!(game.resident(), 0, "in, not published");
    for _ in 0..PACE {
        game.tick([0.0; 3]);
    }
    assert!(game.resident() > 0);
}

fn rays(game: &Game) -> Arc<dyn helio_mesh_api::RayPlantSource> {
    game.world.get::<RayPlants>(game.volume).unwrap().0.clone()
}

fn groups(game: &Game, radius: f32) -> Vec<RayPlantGroup> {
    let mut found = Vec::new();
    rays(game).groups_near(game.viewer, radius, &mut found);
    found
}

/// Cells that come and go leave the ray scene its source, so what it baked of the others stands;
/// an edit gives it another.
#[test]
fn the_ray_source_stays_while_cells_come_and_go() {
    let mut game = Game::drawn("rays", 40);
    let mut wants = Wants::default();
    game.settle();
    wants.offer_to(&mut game.world);
    let (first, seen) = (rays(&game), rays(&game).revision());
    let near = groups(&game, 1.0e6);
    let boxes = game
        .world
        .get::<CanopyVolumes>(game.volume)
        .unwrap()
        .0
        .revision();

    game.viewer = [100.0, 0.0, 0.0];
    game.settle();
    wants.offer_to(&mut game.world);
    assert!(Arc::ptr_eq(&first, &rays(&game)));
    assert_ne!(first.revision(), seen);
    assert_ne!(groups(&game, 1.0e6), near);
    let canopy = game.world.get::<CanopyVolumes>(game.volume).unwrap();
    assert_ne!(canopy.0.revision(), boxes, "the cover is made anew");

    // A cell that is in for a body alone is past the draw distance: it is not offered.
    let at = [900.0, 1.0, 900.0];
    game.world
        .extension::<Bodies>()
        .0
        .lock()
        .unwrap()
        .push(StreamingBody {
            position: at,
            velocity: [0.0; 3],
            radius: 1.0,
        });
    game.settle();
    wants.offer_to(&mut game.world);
    let index = game
        .whole
        .cells
        .iter()
        .position(|c| distance(c, at) == 0.0)
        .unwrap();
    assert!(game.layer().cells[index].count > 0);
    let offered = groups(&game, 1.0e6);
    assert!(!offered.is_empty() && offered.iter().all(|g| g.id as usize != index));

    let number =
        u64::from(StoredPickGrid::build(&game.whole.cells, &game.whole.types).first_plant(0));
    let one = pulsar_scene_model::HandleSet::from_ranges(vec![(number, 1)]);
    let mut volume = game.world.get_mut::<FoliageVolume>(game.volume).unwrap();
    assert_eq!(volume.remove_plants(&one).len(), 1);
    drop(volume);
    wants.offer_to(&mut game.world);
    assert!(!Arc::ptr_eq(&first, &rays(&game)), "an edit is baked again");
}
