//! A stored layer's plants as sub-objects: the viewport picks one plant, not only the layer.
//!
//! A plant has no hitbox object. The ray walks the layer's cells (`stored_pick`) and tests the
//! plants of the cells it crosses, each against a shape derived on the spot from its packed record
//! and its type's size: a capsule from the plant's base up to its height. The handle is the plant's
//! index in the file (`InstanceHandle`), so a selection is a set of index ranges and the layer is
//! never turned into objects (`.agents/INSTANCE_PICKING_PLAN.md`, sections 3 and 5).
//!
//! The capsule is the type table's envelope (radius and height), the coarse shape every layer file
//! already carries; shapes from the meshes (P3) refine it.

use crate::StoredFoliageComponent;
use crate::stored_pick::{StoredPickGrid, cell_enter};
use engine_backend::subsystems::render::helio_renderer::{InstanceInfo, PickHit, PickShape, SubObjectFns};
use glam::Vec3;
use helio_foliage_api::{StoredCell, StoredInstance, StoredType, placed_instance};
use pulsar_scene_model::InstanceHandle;
use pulsar_scenedb::{Entity, World};
use std::ops::ControlFlow;

/// What the layer's plugin root registers (`PickRegistration::sub_objects`).
pub static STORED_SUB_OBJECTS: SubObjectFns = SubObjectFns {
    noun: "plants",
    pick_ray: stored_pick_ray,
    resolve: stored_resolve,
    count: stored_count,
    // Moving, deleting or duplicating plants needs the overlay that draws an edited plant (P5).
    apply: None,
};

/// The plant's pick capsule in the layer's space: base to base plus its height, as wide as its
/// type's radius allows for that height.
fn plant_shape(cell: &StoredCell, record: &StoredInstance, types: &[StoredType], edge: f32) -> Option<(PickShape, [f64; 3])> {
    let placed = placed_instance(cell, record, edge);
    let kind = types.get(placed.kind as usize)?;
    let base = Vec3::new(placed.position[0] as f32, placed.position[1] as f32, placed.position[2] as f32);
    let height = kind.height * placed.scale;
    let radius = kind.radius.min(kind.height * 0.5) * placed.scale;
    // A capsule's caps add `radius` at both ends: its axis runs between them.
    let (low, high) = (radius.min(height * 0.5), (height - radius).max(height * 0.5));
    Some((PickShape::Capsule { a: base + Vec3::Y * low, b: base + Vec3::Y * high, radius }, placed.position))
}

fn layers<'a>(world: &'a World, object: Entity) -> Vec<&'a StoredFoliageComponent> {
    pulsar_scene_model::attachments::enabled_components_of::<StoredFoliageComponent>(world, object)
        .into_iter()
        .map(|(_, layer)| layer)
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
    for (n, layer) in layers(world, object).into_iter().enumerate() {
        pick_layer(layer, n, origin, direction, out);
    }
    out.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    out.truncate(limit);
}

fn pick_layer(layer: &StoredFoliageComponent, n: usize, origin: Vec3, direction: Vec3, out: &mut Vec<PickHit>) {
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
            let Some((shape, _)) = plant_shape(cell, &layer.instances[index as usize], &layer.types, layer.cell_edge) else {
                continue;
            };
            if let Some(Some(t)) = shape.ray(origin, direction) {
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

fn resolve_in(layers: &[&StoredFoliageComponent], handle: InstanceHandle) -> Option<InstanceInfo> {
    let (n, index) = split(handle);
    let layer = layers.get(n)?;
    // Cells are in file order, so the one holding `index` is the last that starts at or before it.
    let at = layer.cells.partition_point(|c| c.first <= index).checked_sub(1)?;
    let cell = layer.cells.get(at)?;
    if index >= cell.first + cell.count {
        return None;
    }
    let record = layer.instances.get(index as usize)?;
    let (shape, position) = plant_shape(cell, record, &layer.types, layer.cell_edge)?;
    let placed = placed_instance(cell, record, layer.cell_edge);
    let kind = layer.types.get(placed.kind as usize)?;
    let name = kind.mesh.rsplit(['/', '\\']).next().unwrap_or(&kind.mesh);
    Some(InstanceInfo {
        position,
        rotation: [placed.tilt_degrees[0], placed.yaw_degrees, placed.tilt_degrees[1]],
        scale: [placed.scale; 3],
        bounds: shape.bounds(),
        label: format!("{name} #{index}"),
    })
}

/// How many plants the object's layers hold.
fn stored_count(world: &World, object: Entity) -> u64 {
    layers(world, object).iter().map(|layer| layer.instances.len() as u64).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stored_pick::tests::fixture;
    use std::sync::Arc;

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
        pick_layer(&layer, 0, eye, (target - eye).normalize(), &mut hits);
        hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        assert_eq!(hits.first().map(|h| split(h.handle)), Some((0, 19)), "{hits:?}");
        // Between two neighbours, further than a plant's radius from both.
        let (a, b) = (base_of(&layer, 19), base_of(&layer, 20));
        let between = (a + b) * 0.5 + Vec3::Y * 4.0;
        let mut none = Vec::new();
        pick_layer(&layer, 0, eye, (between - eye).normalize(), &mut none);
        assert!(none.is_empty(), "{none:?}");
    }

    #[test]
    fn a_handle_resolves_to_its_plant() {
        let layer = layer(4, 8);
        let at = layer.cells.partition_point(|c| c.first <= 19) - 1;
        let placed = placed_instance(&layer.cells[at], &layer.instances[19], layer.cell_edge);
        let info = resolve_in(&[&layer], handle_of(0, 19)).expect("plant");
        assert_eq!(info.position, placed.position);
        assert_eq!(info.label, "tree #19");
        assert!(resolve_in(&[&layer], handle_of(0, 99_999)).is_none());
        assert!(resolve_in(&[&layer], handle_of(3, 0)).is_none());
    }

    /// What one click costs on a layer the size of the bench's trees layer (10,609 cells, 3.99 M plants,
    /// 376 a cell): a ray into the middle of the layer (hits a plant in one of its first cells) and a
    /// long ray that crosses the layer at plant height and tests every plant in every cell it crosses.
    #[test]
    fn per_plant_click_cost_on_a_four_million_plant_layer() {
        let layer = layer(103, 376);
        let _ = layer.pick_grid();
        let rays = 2_000;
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