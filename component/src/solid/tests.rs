use super::shape::tests::Mesh;
use super::*;
use glam::{DVec3, Quat, Vec3};
use helio_foliage_api::{PlacedInstance, StoredFoliage, StoredType};
use pulsar_solids::{Block, ColumnArea, Footing, Ray, Region, SolidColumns, SolidSource};

fn types() -> Arc<Vec<StoredType>> {
    let kind = |mesh: &str| StoredType {
        mesh: mesh.into(),
        materials: String::new(),
        radius: 2.0,
        height: 8.0,
    };
    Arc::new(vec![kind("tree.mesh"), kind("fern.mesh")])
}

fn shapes() -> Vec<Shape> {
    let known = |mesh: Mesh| mesh.shape().map(Arc::new);
    vec![known(Mesh::tree()), known(Mesh::default().leaves(20, 0.0))]
}

fn layer(shapes: &[Shape], plants: &[PlacedInstance]) -> Arc<Layer> {
    let built = StoredFoliage::build(128.0, types().to_vec(), plants.iter().copied());
    Arc::new(Layer::new(
        built.cells.into(),
        built.instances.into(),
        &types(),
        shapes.to_vec(),
    ))
}

fn show(solids: &VolumeSolids, layer: &Arc<Layer>) {
    solids.show(solids.ask(), layer);
}

fn shown(plants: &[PlacedInstance]) -> VolumeSolids {
    let solids = VolumeSolids::default();
    show(&solids, &layer(&shapes(), plants));
    solids
}

fn tree(x: f64, z: f64) -> PlacedInstance {
    PlacedInstance::upright(0, [x, 2.0, z], 30.0, 1.0)
}

fn near(solids: &VolumeSolids, at: DVec3) -> Vec<(pulsar_solids::BlockId, Region)> {
    let mut blocks = Vec::new();
    solids.blocks(&Region::around(at, DVec3::splat(1.0)), &mut blocks);
    blocks
}

fn line(from: DVec3, way: DVec3) -> Ray {
    Ray {
        from,
        way: way.normalize(),
        reach: 1000.0,
    }
}

#[test]
fn a_block_has_the_trunks_in_it_and_no_fern() {
    let fern = PlacedInstance::upright(1, [11.0, 2.0, 10.0], 0.0, 1.0);
    let solids = shown(&[tree(10.0, 10.0), fern, tree(60.0, 10.0)]);
    let blocks = near(&solids, DVec3::new(10.0, 3.0, 10.0));
    assert_eq!(blocks.len(), 1);
    let (id, bounds) = blocks[0];
    assert!(bounds.max.x < 10.4 && bounds.min.x > 9.6, "{bounds:?}");
    let Block::Surface(surface) = solids.block(id) else {
        panic!("a trunk");
    };
    for vertex in &surface.vertices {
        let at = surface.origin + vertex.as_dvec3();
        assert!(at.cmpge(bounds.min - 1e-3).all() && at.cmple(bounds.max + 1e-3).all());
    }
    assert!(near(&solids, DVec3::new(30.0, 3.0, 10.0)).is_empty());
}

/// Its base is in one cell and what it reaches in another.
#[test]
fn a_large_plant_is_found_from_the_next_cell() {
    let lying = PlacedInstance::new(
        0,
        [127.0, 2.0, 5.0],
        Quat::from_rotation_z(-1.5),
        Vec3::splat(3.0),
    );
    let solids = shown(&[lying, tree(300.0, 300.0)]);
    assert_eq!(near(&solids, DVec3::new(140.0, 3.0, 5.0)).len(), 1);
}

#[test]
fn a_line_ends_at_the_nearest_trunk() {
    let mut mirrored = tree(-200.0, 0.0);
    mirrored.axes[0] = mirrored.axes[0].map(|v| -v);
    let solids = shown(&[tree(400.0, 0.0), tree(700.0, 0.0), mirrored]);
    let met = |from, way| solids.raycast(&line(from, way));
    let east = met(DVec3::new(0.0, 4.0, 0.0), DVec3::X).expect("a trunk");
    assert!((east.distance - 399.7).abs() < 0.1, "{east:?}");
    assert!(east.normal.x < -0.8);
    let west = met(DVec3::new(0.0, 4.0, 0.0), DVec3::NEG_X).expect("a trunk");
    assert!((west.distance - 199.7).abs() < 0.1, "{west:?}");
    assert!(west.normal.x > 0.8, "{west:?}");
    // Past it, over it, and through where only leaves are.
    assert_eq!(met(DVec3::new(0.0, 4.0, 1.0), DVec3::X), None);
    assert_eq!(met(DVec3::new(0.0, 40.0, 0.0), DVec3::X), None);
    let down = met(DVec3::new(400.0, 90.0, 0.0), DVec3::NEG_Y).expect("its top");
    assert!(down.normal.y > 0.9, "{down:?}");
    let inside = met(DVec3::new(400.0, 4.0, 0.0), DVec3::X).expect("inside");
    assert_eq!((inside.distance, inside.normal), (0.0, DVec3::ZERO));
}

/// Every line that meets the triangles of the blocks meets the same place by
/// [`SolidSource::raycast`].
#[test]
fn lines_and_blocks_agree() {
    let mut plants = Vec::new();
    for i in 0..400 {
        let f = f64::from(i);
        let turn = Quat::from_euler(glam::EulerRot::XYZ, f as f32 * 0.3, f as f32, 0.2);
        let at = [(f * 7.31) % 300.0 - 150.0, 0.0, (f * 3.77) % 300.0 - 150.0];
        let scale = Vec3::new(1.0, 0.5 + (i % 5) as f32 * 0.4, 1.0);
        plants.push(PlacedInstance::new(0, at, turn, scale));
    }
    let solids = shown(&plants);
    let mut blocks = Vec::new();
    let all = Region::around(DVec3::ZERO, DVec3::splat(1000.0));
    solids.blocks(&all, &mut blocks);
    let surfaces: Vec<_> = blocks
        .iter()
        .filter_map(|(id, _)| match solids.block(*id) {
            Block::Surface(surface) => Some(surface),
            _ => None,
        })
        .collect();
    let mut hits = 0;
    for i in 0..200 {
        let angle = f64::from(i) * 0.7;
        let from = DVec3::new(
            angle.cos() * 170.0,
            1.0 + f64::from(i % 5),
            angle.sin() * 170.0,
        );
        let to = DVec3::new(
            f64::from(i % 37) * 6.0 - 110.0,
            1.0,
            f64::from(i % 23) * 9.0 - 100.0,
        );
        let ray = line(from, to - from);
        let mut nearest = f64::MAX;
        for surface in &surfaces {
            for triangle in &surface.triangles {
                let corners =
                    triangle.map(|i| surface.origin + surface.vertices[i as usize].as_dvec3());
                nearest = nearest.min(plain(&ray, corners).unwrap_or(f64::MAX));
            }
        }
        let met = solids.raycast(&ray).map_or(f64::MAX, |met| met.distance);
        assert!(
            (met - nearest).abs() < 0.01 || met == nearest,
            "{met} {nearest}"
        );
        hits += u32::from(met < 1e9);
    }
    assert!((30..200).contains(&hits), "{hits}");
}

/// Möller and Trumbore's, from the outside only.
fn plain(ray: &Ray, [a, b, c]: [DVec3; 3]) -> Option<f64> {
    let (u, v) = (b - a, c - a);
    let p = ray.way.cross(v);
    let det = u.dot(p);
    let s = ray.from - a;
    let q = s.cross(u);
    let (x, y, t) = (s.dot(p) / det, ray.way.dot(q) / det, v.dot(q) / det);
    (det > 0.0 && x >= 0.0 && y >= 0.0 && x + y <= 1.0 && t >= 0.0).then_some(t)
}

#[test]
fn who_walks_goes_round_a_trunk_thinner_than_a_column() {
    let solids = shown(&[tree(10.25, 10.25)]);
    let area = ColumnArea {
        min: [8.0, 8.0],
        cell: 1.0,
        size: [4, 4],
    };
    let mut columns = SolidColumns::default();
    assert_eq!(solids.footing(&area, &mut columns), Footing::Known);
    let mut solid = Vec::new();
    let mut at = 0;
    columns.solid(area.len(), |column| {
        for found in column {
            solid.push((at, found.bottom, found.top));
        }
        at += 1;
    });
    // It stands at the corner of none, 0.3 m thick: in the third of each row.
    let place: Vec<_> = solid.iter().map(|found| found.0).collect();
    assert!(place.contains(&(2 * 4 + 2)), "{solid:?}");
    assert!(
        place
            .iter()
            .all(|at| [1, 2].contains(&(at % 4)) && [1, 2].contains(&(at / 4)))
    );
    let (_, bottom, top) = solid[0];
    assert!(bottom < 2.1 && top > 7.0, "{solid:?}");
}

#[test]
fn it_answers_once_every_mesh_is_read_and_for_the_last_layer() {
    let solids = VolumeSolids::default();
    let area = ColumnArea {
        min: [8.0, 8.0],
        cell: 1.0,
        size: [4, 4],
    };
    let footing = || solids.footing(&area, &mut SolidColumns::default());
    assert!(solids.may_be_solid());
    assert_eq!(footing(), Footing::Loading);
    assert!(near(&solids, DVec3::new(10.0, 3.0, 10.0)).is_empty());
    let cursor = solids.block_changes(0, &mut Vec::new());

    // The one that was asked for first is ready last.
    let [first, last] = [solids.ask(), solids.ask()];
    solids.show(last, &layer(&shapes(), &[tree(10.0, 10.0)]));
    solids.show(first, &layer(&shapes(), &[tree(60.0, 10.0)]));
    let mut changed = Vec::new();
    solids.block_changes(cursor, &mut changed);
    assert_eq!(changed, [Region::EVERYWHERE], "ask again");
    assert_eq!(footing(), Footing::Known);
    assert_eq!(near(&solids, DVec3::new(10.0, 3.0, 10.0)).len(), 1);
    assert!(near(&solids, DVec3::new(60.0, 3.0, 10.0)).is_empty());

    show(&solids, &layer(&[None, None], &[tree(10.0, 10.0)]));
    assert!(!solids.may_be_solid(), "nobody has to ask it");
}

#[test]
fn a_changed_plant_is_told_of_where_it_is() {
    let shapes = shapes();
    let solids = VolumeSolids::default();
    let plants = [tree(10.0, 10.0), tree(60.0, 10.0), tree(300.0, 10.0)];
    show(&solids, &layer(&shapes, &plants));
    let cursor = solids.changes(0, &mut Vec::new());
    show(&solids, &layer(&shapes, &plants));
    let mut changed = Vec::new();
    assert_eq!(solids.changes(cursor, &mut changed), cursor, "the same");
    show(&solids, &layer(&shapes, &plants[1..]));
    solids.changes(cursor, &mut changed);
    assert_eq!(changed.len(), 1, "{changed:?}");
    let place = |x: f64| Region::around(DVec3::new(x, 3.0, 10.0), DVec3::ONE);
    assert!(changed[0].meets(&place(10.0)) && !changed[0].meets(&place(60.0)));
    assert!(near(&solids, DVec3::new(10.0, 3.0, 10.0)).is_empty());
}

#[test]
fn a_kind_is_solid_unless_the_volume_says_otherwise() {
    let decode = |more: serde_json::Value| {
        let mut data = serde_json::json!({ "file": "a.foliage" });
        let fields = more.as_object().cloned().unwrap_or_default();
        data.as_object_mut().expect("an object").extend(fields);
        serde_json::from_value::<FoliageVolume>(data).expect("a volume")
    };
    assert!(
        decode(serde_json::json!({})).is_solid("a.mesh"),
        "an older level"
    );
    assert!(!decode(serde_json::json!({ "solid": false })).is_solid("a.mesh"));
    let some = decode(serde_json::json!({ "solid_kinds": [
        { "solid": false },
        { "mesh": "rock.mesh", "solid": true },
    ] }));
    assert!(some.is_solid("rock.mesh") && !some.is_solid("a.mesh"));
}

/// What a forest costs, printed. `cargo test --release ... forest -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn a_forest_of_millions() {
    let side = 2000;
    let plants: Vec<_> = (0..side * side)
        .map(|i| {
            let (x, z) = (f64::from(i % side), f64::from(i / side));
            let off = f64::from(i * 7919 % 100) * 0.03;
            tree(x * 5.0 + off, z * 5.0 - off)
        })
        .collect();
    let built = layer(&shapes(), &plants);
    let solids = VolumeSolids::default();
    show(&solids, &built);
    let time = |name: &str, times: u32, mut work: Box<dyn FnMut(u32) + '_>| {
        let started = std::time::Instant::now();
        (0..times).for_each(&mut work);
        let each = started.elapsed().as_secs_f64() * 1e6 / f64::from(times);
        eprintln!("{name}: {each:.1} us");
    };
    eprintln!("{} trees", plants.len());
    time(
        "the first question",
        1,
        Box::new(|_| drop(near(&solids, DVec3::splat(5.0)))),
    );
    let place = |i: u32| DVec3::new(f64::from(i) * 9.0 + 50.0, 3.0, f64::from(i * 131 % 9000));
    time(
        "blocks near a body, new ground",
        500,
        Box::new(|i| drop(near(&solids, place(i)))),
    );
    time(
        "the same again",
        500,
        Box::new(|i| drop(near(&solids, place(i)))),
    );
    let blocks: Vec<_> = (0..500).flat_map(|i| near(&solids, place(i))).collect();
    time(
        "a block's triangles",
        blocks.len() as u32,
        Box::new(|i| drop(solids.block(blocks[i as usize].0))),
    );
    let mut hits = 0;
    let shot = |i: u32| {
        let way = DVec3::new(f64::from(i).cos(), 0.0, f64::from(i).sin());
        Ray {
            reach: 1000.0,
            ..line(place(i), way)
        }
    };
    time(
        "a line of 1 km that ends at a trunk",
        500,
        Box::new(|i| hits += u32::from(solids.raycast(&shot(i)).is_some())),
    );
    let over = |i: u32| Ray {
        from: place(i).with_y(11.0),
        ..shot(i)
    };
    time(
        "a line of 1 km over the trees",
        500,
        Box::new(|i| {
            solids.raycast(&over(i));
        }),
    );
    let area = ColumnArea {
        min: [500.0; 2],
        cell: 0.3,
        size: [64; 2],
    };
    time(
        "an NPC's tile",
        20,
        Box::new(|_| {
            solids.footing(&area, &mut SolidColumns::default());
        }),
    );
    let again = layer(&shapes(), &plants[1..]);
    let same = Arc::new(Layer::new(
        again.cells.clone(),
        again.instances.clone(),
        &types(),
        built.shapes.clone(),
    ));
    time("one tree fewer", 1, Box::new(|_| show(&solids, &same)));
    eprintln!("{hits} of 500 lines met a trunk");
}

/// A layer that loads by distance does not know what stands where its plants are not in, and says
/// so once they are. Plants that come and go with the distance are no change of the world.
#[test]
fn a_square_that_is_not_in_is_loading_and_its_arrival_is_told_once_waited_for() {
    let solids = VolumeSolids::default();
    let absent = |squares: &[[i32; 2]]| Some(squares.iter().copied().collect());
    let with = |plants: &[PlacedInstance], squares: &[[i32; 2]]| {
        let layer = Arc::into_inner(layer(&shapes(), plants)).expect("one holder");
        Arc::new(layer.lacking(absent(squares)))
    };
    let area = |x: f64| ColumnArea {
        min: [x, 0.0],
        cell: 1.0,
        size: [4, 4],
    };
    let mut columns = SolidColumns::default();
    show(&solids, &with(&[tree(10.0, 10.0)], &[[5, 0]]));
    assert_eq!(solids.footing(&area(700.0), &mut columns), Footing::Loading);
    assert_eq!(solids.footing(&area(8.0), &mut columns), Footing::Known);
    let mut changed = Vec::new();
    // The first read of a log is told of everything.
    let cursor = solids.changes(0, &mut changed);
    changed.clear();
    let cursor = solids.changes(cursor, &mut changed);
    assert!(
        changed.is_empty(),
        "arriving at a distance is no change: {changed:?}"
    );

    let both = [tree(10.0, 10.0), tree(702.0, 2.0)];
    show(&solids, &with(&both, &[]));
    let cursor = solids.changes(cursor, &mut changed);
    assert_eq!(changed.len(), 1, "who waited is told: {changed:?}");
    assert!(changed[0].min.x == 700.0);
    assert_eq!(solids.footing(&area(700.0), &mut columns), Footing::Known);

    changed.clear();
    show(&solids, &with(&[tree(10.0, 10.0)], &[[5, 0]]));
    solids.changes(cursor, &mut changed);
    assert!(changed.is_empty(), "nor is leaving: {changed:?}");
    let mut blocks = Vec::new();
    assert!(
        solids.block_changes(0, &mut blocks) > 0,
        "physics lists its blocks anew"
    );
}
