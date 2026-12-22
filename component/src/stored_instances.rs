//! A stored layer's plants as sub-objects: the viewport picks one plant, not only the layer.
//!
//! A plant has no hitbox object. The ray walks the layer's cells (`stored_pick`) and tests the
//! plants of the cells it crosses, each against a shape derived on the spot from its packed record
//! and its type's mesh. The handle is the plant's
//! index in the file (`InstanceHandle`), so a selection is a set of index ranges and the layer is
//! never turned into objects (`.agents/INSTANCE_PICKING_PLAN.md`, sections 3 and 5).
//!
//! The shape is the mesh's outline (`helio_mesh_api::MeshOutline`: how wide it is at each height),
//! posed as the plant is drawn. The meshes' host writes it into the wants the layer's entity already
//! holds (`stored_host`), so a pick reads it there and nothing is loaded for picking. Until a type's
//! mesh has loaded, its plants are tested as a capsule from the type table's envelope (radius and
//! height), which every layer file carries.

use crate::StoredFoliageComponent;
use crate::stored_pick::{StoredPickGrid, cell_enter};
use engine_backend::subsystems::render::helio_renderer::{InstanceInfo, PickHit, PickShape, SubObjectFns};
use glam::{EulerRot, Quat, Vec3};
use helio_foliage_api::{PlacedInstance, StoredType, placed_instance};
use helio_mesh_api::{ImpostorWants, MeshOutline};
use pulsar_scene_model::InstanceHandle;
use pulsar_scenedb::{Entity, World};
use std::ops::ControlFlow;
use std::sync::Arc;

/// What the layer's plugin root registers (`PickRegistration::sub_objects`).
pub static STORED_SUB_OBJECTS: SubObjectFns = SubObjectFns {
    noun: "plants",
    pick_ray: stored_pick_ray,
    resolve: stored_resolve,
    count: stored_count,
    // Moving, deleting or duplicating plants needs the overlay that draws an edited plant (P5).
    apply: None,
};

/// A plant as a ray meets it, in the layer's space.
enum PlantShape<'a> {
    /// Its mesh's outline under the plant's pose.
    Outline { outline: &'a MeshOutline, base: Vec3, rotation: Quat, scale: f32 },
    /// The type table's envelope: base to base plus its height, as wide as its type's radius
    /// allows for that height.
    Envelope(PickShape),
}

impl PlantShape<'_> {
    fn ray(&self, origin: Vec3, direction: Vec3) -> Option<f32> {
        match self {
            Self::Outline { outline, base, rotation, scale } => {
                // Into the mesh's space; the direction is scaled with it, so the parameter stands.
                let into = rotation.conjugate();
                outline.ray(into * (origin - *base) / *scale, into * direction / *scale)
            }
            Self::Envelope(shape) => shape.ray(origin, direction).flatten(),
        }
    }

    /// The box around it.
    fn bounds(&self) -> (Vec3, Vec3) {
        match self {
            Self::Outline { outline, base, rotation, scale } => {
                let (min, max) = outline.bounds();
                let corners = (0..8).map(|i| {
                    let pick = |bit: u32, low: f32, high: f32| if i & bit == 0 { low } else { high };
                    let corner = Vec3::new(pick(1, min.x, max.x), pick(2, min.y, max.y), pick(4, min.z, max.z));
                    *base + *rotation * (corner * *scale)
                });
                corners.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(low, high), p| (low.min(p), high.max(p)))
            }
            Self::Envelope(shape) => shape.bounds(),
        }
    }
}

/// The rotation a plant is drawn with (`stored_model` in `stored_instance.wgsl`: Rx * Ry * Rz).
fn rotation_of(placed: &PlacedInstance) -> Quat {
    let [x, z] = placed.tilt_degrees;
    Quat::from_euler(EulerRot::XYZ, x.to_radians(), placed.yaw_degrees.to_radians(), z.to_radians())
}

fn plant_shape<'a>(placed: &PlacedInstance, types: &[StoredType], outlines: &'a Outlines) -> Option<PlantShape<'a>> {
    let kind = types.get(placed.kind as usize)?;
    let base = Vec3::new(placed.position[0] as f32, placed.position[1] as f32, placed.position[2] as f32);
    if let Some(Some(outline)) = outlines.get(placed.kind as usize) {
        // A plant of no size is drawn as a point: nothing to hit.
        return (placed.scale > 0.0)
            .then(|| PlantShape::Outline { outline, base, rotation: rotation_of(placed), scale: placed.scale });
    }
    let height = kind.height * placed.scale;
    let radius = kind.radius.min(kind.height * 0.5) * placed.scale;
    // A capsule's caps add `radius` at both ends: its axis runs between them.
    let (low, high) = (radius.min(height * 0.5), (height - radius).max(height * 0.5));
    Some(PlantShape::Envelope(PickShape::Capsule { a: base + Vec3::Y * low, b: base + Vec3::Y * high, radius }))
}

/// Each type's mesh outline, in the type table's order; `None` until its mesh has loaded.
type Outlines = Vec<Option<Arc<MeshOutline>>>;

/// A layer and its types' outlines.
type Layer<'a> = (&'a StoredFoliageComponent, Outlines);

fn layers(world: &World, object: Entity) -> Vec<Layer<'_>> {
    pulsar_scene_model::attachments::enabled_components_of::<StoredFoliageComponent>(world, object)
        .into_iter()
        .map(|(entity, layer)| (layer, outlines_of(world, entity, layer)))
        .collect()
}

/// The outlines the meshes' host has written into the wants `stored_host` keeps on the layer's
/// entity, one a type. Wants of another file (the frame a layer is rebound) are not this layer's.
fn outlines_of(world: &World, entity: Entity, layer: &StoredFoliageComponent) -> Outlines {
    let wants = world.get::<ImpostorWants>(entity).map(|wants| wants.0.as_slice()).unwrap_or_default();
    layer
        .types
        .iter()
        .enumerate()
        .map(|(i, kind)| wants.get(i).filter(|want| want.mesh_asset() == kind.mesh)?.outline())
        .collect()
}

/// Handles carry the layer in their top bits so an object with several layers stays unambiguous.
const LAYER_SHIFT: u32 = 56;

fn handle_of(layer: usize, index: u32) -> InstanceHandle {
    InstanceHandle(((layer as u64) << LAYER_SHIFT) | u64::from(index))
}

fn split(handle: InstanceHandle) -> (usize, u32) {
    ((handle.0 >> LAYER_SHIFT) as usize, (handle.0 & ((1 << LAYER_SHIFT) - 1)) as u32)
}

/// The plants a local ray hits, nearest first, at most `limit`.
fn stored_pick_ray(world: &World, object: Entity, origin: Vec3, direction: Vec3, limit: usize, out: &mut Vec<PickHit>) {
    for (n, layer) in layers(world, object).iter().enumerate() {
        pick_layer(layer, n, origin, direction, out);
    }
    out.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    out.truncate(limit);
}

fn pick_layer((layer, outlines): &Layer<'_>, n: usize, origin: Vec3, direction: Vec3, out: &mut Vec<PickHit>) {
    if layer.cells.is_empty() {
        return;
    }
    let grid: &StoredPickGrid = layer.pick_grid();
    let mut nearest = f32::INFINITY;
    grid.walk(origin, direction, f32::MAX, |i, t_in, t_out| {
        // Cells come nearest first; a plant reaches into the next cell by less than one cell edge.
        if t_in > nearest + layer.cell_edge {
            return ControlFlow::Break(());
        }
        let cell = &layer.cells[i as usize];
        // A ray that passes above or below every plant of the cell tests none of them.
        if cell_enter(cell, origin, direction, t_in, t_out).is_none() {
            return ControlFlow::Continue(());
        }
        for k in 0..cell.count {
            let index = cell.first + k;
            let placed = placed_instance(cell, &layer.instances[index as usize], layer.cell_edge);
            let Some(shape) = plant_shape(&placed, &layer.types, outlines) else {
                continue;
            };
            if let Some(t) = shape.ray(origin, direction) {
                nearest = nearest.min(t);
                out.push(PickHit { handle: handle_of(n, index), distance: t });
            }
        }
        ControlFlow::Continue(())
    });
}

/// The plant behind a handle: its pose in the layer's space and a label.
fn stored_resolve(world: &World, object: Entity, handle: InstanceHandle) -> Option<InstanceInfo> {
    resolve_in(&layers(world, object), handle)
}

fn resolve_in(layers: &[Layer<'_>], handle: InstanceHandle) -> Option<InstanceInfo> {
    let (n, index) = split(handle);
    let (layer, outlines) = layers.get(n)?;
    // Cells are in file order, so the one holding `index` is the last that starts at or before it.
    let at = layer.cells.partition_point(|c| c.first <= index).checked_sub(1)?;
    let cell = layer.cells.get(at)?;
    if index >= cell.first + cell.count {
        return None;
    }
    let record = layer.instances.get(index as usize)?;
    let placed = placed_instance(cell, record, layer.cell_edge);
    let shape = plant_shape(&placed, &layer.types, outlines)?;
    let kind = layer.types.get(placed.kind as usize)?;
    let name = kind.mesh.rsplit(['/', '\\']).next().unwrap_or(&kind.mesh);
    Some(InstanceInfo {
        position: placed.position,
        rotation: [placed.tilt_degrees[0], placed.yaw_degrees, placed.tilt_degrees[1]],
        scale: [placed.scale; 3],
        bounds: shape.bounds(),
        label: format!("{name} #{index}"),
    })
}

/// How many plants the object's layers hold.
fn stored_count(world: &World, object: Entity) -> u64 {
    layers(world, object).iter().map(|(layer, _)| layer.instances.len() as u64).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stored_pick::tests::fixture;
    use helio_mesh_api::ImpostorWant;

    fn layer(cells_per_side: i32, per_cell: usize) -> StoredFoliageComponent {
        let file = fixture(cells_per_side, per_cell);
        StoredFoliageComponent {
            enabled: true,
            cells: Arc::from(file.cells.as_slice()),
            instances: Arc::from(file.instances.as_slice()),
            types: Arc::new(file.types.clone()),
            cell_edge: file.cell_edge,
            ..Default::default()
        }
    }

    /// The plant `index`'s base in the layer's space, from its record.
    fn base_of(layer: &StoredFoliageComponent, index: u32) -> Vec3 {
        let at = layer.cells.partition_point(|c| c.first <= index) - 1;
        let p = placed_instance(&layer.cells[at], &layer.instances[index as usize], layer.cell_edge);
        Vec3::new(p.position[0] as f32, p.position[1] as f32, p.position[2] as f32)
    }

    #[test]
    fn a_ray_at_a_plant_hits_that_plant_and_one_between_two_hits_none() {
        let layer = layer(4, 8);
        let target = base_of(&layer, 19) + Vec3::Y * 4.0;
        let eye = target + Vec3::new(-30.0, 2.0, 40.0);
        let mut hits = Vec::new();
        pick_layer(&(&layer, Vec::new()), 0, eye, (target - eye).normalize(), &mut hits);
        hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        assert_eq!(hits.first().map(|h| split(h.handle)), Some((0, 19)), "{hits:?}");
        // Between two neighbours, further than a plant's radius from both.
        let (a, b) = (base_of(&layer, 19), base_of(&layer, 20));
        let between = (a + b) * 0.5 + Vec3::Y * 4.0;
        let mut none = Vec::new();
        pick_layer(&(&layer, Vec::new()), 0, eye, (between - eye).normalize(), &mut none);
        assert!(none.is_empty(), "{none:?}");
    }

    #[test]
    fn a_handle_resolves_to_its_plant() {
        let layer = layer(4, 8);
        let at = layer.cells.partition_point(|c| c.first <= 19) - 1;
        let placed = placed_instance(&layer.cells[at], &layer.instances[19], layer.cell_edge);
        let info = resolve_in(&[(&layer, Vec::new())], handle_of(0, 19)).expect("plant");
        assert_eq!(info.position, placed.position);
        assert_eq!(info.label, "tree #19");
        assert!(resolve_in(&[(&layer, Vec::new())], handle_of(0, 99_999)).is_none());
        assert!(resolve_in(&[(&layer, Vec::new())], handle_of(3, 0)).is_none());
    }

    /// The mesh behind the fixture's `tree` type: 10 m high, a 0.2 m trunk to 5 m and a crown 1 m to
    /// each side above it (the type's own radius is 2 m), and longer along x than along z.
    fn tree_outline() -> Arc<MeshOutline> {
        let (mut positions, mut indices): (Vec<[f32; 3]>, Vec<u32>) = Default::default();
        for (x, z, low, high) in [(0.2, 0.2, 0.0, 5.0), (1.0, 0.5, 5.0, 10.0)] {
            let first = positions.len() as u32;
            for y in [low, high] {
                positions.extend([[-x, y, -z], [x, y, -z], [x, y, z], [-x, y, z]]);
            }
            for side in 0..4 {
                let next = (side + 1) % 4;
                indices.extend([side, next, next + 4, side, next + 4, side + 4].map(|i| first + i));
            }
        }
        Arc::new(MeshOutline::of_triangles(|i| positions.get(i as usize).copied(), &indices).unwrap())
    }

    /// Whether a ray along `direction` through the point `offset` from plant 19's base picks it.
    fn hits_nineteen(layer: &Layer<'_>, offset: Vec3, direction: Vec3) -> bool {
        let mut hits = Vec::new();
        // From close by, so no other plant stands on the ray.
        let eye = base_of(layer.0, 19) + offset - direction * 5.0;
        pick_layer(layer, 0, eye, direction, &mut hits);
        hits.iter().any(|h| split(h.handle) == (0, 19) && h.distance < 10.0)
    }

    #[test]
    fn a_plant_is_picked_by_its_mesh_and_not_by_the_air_in_its_envelope() {
        let foliage = layer(4, 8);
        let envelope = (&foliage, Vec::new());
        let meshed = (&foliage, vec![Some(tree_outline())]);
        for (offset, expected, what) in [
            (Vec3::new(0.0, 8.0, 0.0), true, "the crown"),
            (Vec3::new(0.9, 8.0, 0.0), true, "the crown's side"),
            (Vec3::new(1.5, 8.0, 0.0), false, "beside the crown"),
            (Vec3::new(0.0, 3.0, 0.0), true, "the trunk"),
            (Vec3::new(1.0, 3.0, 0.0), false, "beside the trunk, under the crown"),
        ] {
            assert_eq!(hits_nineteen(&meshed, offset, Vec3::Z), expected, "{what}");
            // What the type's radius alone says: all of these are the plant.
            assert!(hits_nineteen(&envelope, offset, Vec3::Z), "{what}, before the mesh has loaded");
        }
    }

    /// The pose is the one the drawer gives the plant (`stored_model`): yaw a quarter turn swaps the
    /// crown's long and short sides, a tilt about z leans the top to one side, and scale is uniform.
    #[test]
    fn a_plants_shape_turns_leans_and_grows_with_it() {
        let posed = |yaw_degrees: f32, tilt_degrees: [f32; 2], scale: f32| PlacedInstance {
            kind: 0,
            position: [0.0; 3],
            yaw_degrees,
            tilt_degrees,
            scale,
            variant: 0,
        };
        let types = layer(1, 1).types;
        let outlines = vec![Some(tree_outline())];
        let hit = |placed: PlacedInstance, x: f32, y: f32| {
            let shape = plant_shape(&placed, &types, &outlines).unwrap();
            shape.ray(Vec3::new(x, y, -50.0), Vec3::Z).is_some()
        };
        assert!(hit(posed(0.0, [0.0; 2], 1.0), 0.8, 8.0) && !hit(posed(90.0, [0.0; 2], 1.0), 0.8, 8.0));
        // Leaned 30 degrees about +z, the crown's middle (7.5 m up) stands 3.75 m towards -x.
        let leaned = posed(0.0, [0.0, 30.0], 1.0);
        assert!(hit(leaned, -3.75, 6.5) && !hit(leaned, 0.0, 8.0) && !hit(leaned, 3.75, 6.5));
        assert!(hit(posed(0.0, [0.0; 2], 3.0), 2.7, 24.0) && !hit(posed(0.0, [0.0; 2], 3.0), 3.3, 24.0));
        // The box a proxy gets holds the leaned plant, crown and foot.
        let (low, high) = plant_shape(&leaned, &types, &outlines).unwrap().bounds();
        assert!(low.x < -5.0 && high.x > 0.1 && low.y < 0.0 && high.y > 8.6, "{low} {high}");
    }

    /// The outlines come from the wants on the layer's own entity, a type each; a want for another
    /// mesh, one still loading and a missing one leave their type on its envelope.
    #[test]
    fn a_layer_reads_its_outlines_from_its_entitys_wants() {
        let mut world = World::new();
        let entity = world.spawn();
        let mut layer = layer(1, 1);
        let kind = |mesh: &str| StoredType { mesh: mesh.into(), ..layer.types[0].clone() };
        layer.types = Arc::new(vec![kind("a"), kind("b"), kind("c"), kind("d")]);
        assert_eq!(outlines_of(&world, entity, &layer), vec![None; 4], "no wants yet");
        let wants = ["a", "b", "other"].map(|mesh| ImpostorWant::new(mesh, ""));
        wants[0].publish_outline(Some(tree_outline()));
        wants[2].publish_outline(Some(tree_outline()));
        world.insert(entity, ImpostorWants(wants.to_vec()));
        assert_eq!(outlines_of(&world, entity, &layer), vec![Some(tree_outline()), None, None, None]);
    }

    /// What one click costs on a layer the size of the bench's trees layer (10,609 cells, 3.99 M plants,
    /// 376 a cell): a ray into the middle of the layer (hits a plant in one of its first cells) and a
    /// long ray that crosses the layer at plant height and tests every plant in every cell it crosses.
    #[test]
    fn per_plant_click_cost_on_a_four_million_plant_layer() {
        let layer = layer(103, 376);
        let _ = layer.pick_grid();
        let rays = 2_000;
        let layer = (&layer, vec![Some(tree_outline())]);
        let mut time = |name: &str, ray: &dyn Fn(f32) -> (Vec3, Vec3)| {
            let started = std::time::Instant::now();
            let mut hits = 0_u32;
            for k in 0..rays {
                let (o, d) = ray(k as f32 / rays as f32);
                let mut out = Vec::new();
                pick_layer(&layer, 0, std::hint::black_box(o), std::hint::black_box(d), &mut out);
                hits += u32::from(!out.is_empty());
            }
            let micros = started.elapsed().as_secs_f64() * 1e6 / f64::from(rays);
            eprintln!("per-plant pick, {name}: {micros:.1} us per ray ({hits} hits of {rays})");
            micros
        };
        let down = time("from above, hits in the first cell or two", &|f| (Vec3::new(f * 13_000.0, 60.0, 6_000.0), Vec3::new(0.01, -1.0, 0.0).normalize()));
        let across = time("across the layer at plant height, tests every plant on its line", &|f| (Vec3::new(-100.0, 5.0, f * 13_000.0 + 3.0), Vec3::X));
        assert!(down < 2_000.0 && across < 100_000.0, "{down} {across}");
    }
}