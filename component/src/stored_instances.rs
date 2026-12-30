//! A stored layer's plants as sub-objects: the viewport picks one plant, not only the layer.
//!
//! A plant has no hitbox object. The ray walks the layer's cells (`stored_pick`) and tests the
//! plants of the cells it crosses, each against a shape derived on the spot from its packed record
//! and its type's mesh. The handle is the plant's
//! number in the file, cell by cell (`InstanceHandle`), so a selection is a set of index ranges and the layer is
//! never turned into objects (`.agents/INSTANCE_PICKING_PLAN.md`, sections 3 and 5).
//!
//! The shape is the mesh's outline (`helio_mesh_api::MeshOutline`: how wide it is at each height),
//! posed as the plant is drawn. The meshes' host writes it into the wants the layer's entity already
//! holds (`stored_host`), so a pick reads it there and nothing is loaded for picking. Until a type's
//! mesh has loaded, its plants are tested as a capsule from the type table's envelope (radius and
//! height), which every layer file carries.

use crate::FoliageVolume;
use crate::stored_pick::{StoredPickGrid, cell_enter};
use engine_backend::scene::pick::{EditError, InstanceEdit};
use engine_backend::subsystems::render::helio_renderer::{
    InstanceInfo, PickHit, PickShape, SelectionVolume, SubObjectFns, VolumeHits, VolumeRelation,
};
use glam::{EulerRot, Mat3, Mat4, Vec3};
use helio_foliage_api::{PlacedInstance, StoredType, placed_instance};
use helio_mesh_api::{ImpostorWants, MeshOutline};
use pulsar_scene_model::hierarchy_transform::to_matrix;
use pulsar_scene_model::shown::is_shown;
use pulsar_scene_model::{HandleSet, InstanceHandle};
use pulsar_scenedb::{Entity, World};
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::Arc;

/// What the layer's plugin root registers (`PickRegistration::sub_objects`).
pub static STORED_SUB_OBJECTS: SubObjectFns = SubObjectFns {
    noun: "plants",
    pick_ray: stored_pick_ray,
    resolve: stored_resolve,
    count: stored_count,
    numbering: Some(stored_numbering),
    pick_volume: Some(stored_pick_volume),
    // Delete, restore and move go to the volume's edits (`stored::edit`).
    apply: Some(stored_apply),
};

/// A plant as a ray meets it, in the layer's space.
enum PlantShape<'a> {
    /// Its mesh's outline under the plant's pose.
    Outline {
        outline: &'a MeshOutline,
        base: Vec3,
        /// From the mesh to the layer's space, without `base`, and back.
        matrix: Mat3,
        home: Mat3,
    },
    /// The type table's envelope: base to its height up the plant, as wide as its type's radius
    /// allows for that height.
    Envelope(PickShape),
}

impl PlantShape<'_> {
    fn ray(&self, origin: Vec3, direction: Vec3) -> Option<f32> {
        match self {
            Self::Outline {
                outline,
                base,
                home,
                ..
            } => {
                // Into the mesh's space; the direction is scaled with it, so the parameter stands.
                outline.ray(*home * (origin - *base), *home * direction)
            }
            Self::Envelope(shape) => shape.ray(origin, direction).flatten(),
        }
    }

    /// The box around it.
    fn bounds(&self) -> (Vec3, Vec3) {
        match self {
            Self::Outline {
                outline,
                base,
                matrix,
                ..
            } => {
                let (min, max) = outline.bounds();
                let corners = (0..8).map(|i| {
                    let pick =
                        |bit: u32, low: f32, high: f32| if i & bit == 0 { low } else { high };
                    let corner = Vec3::new(
                        pick(1, min.x, max.x),
                        pick(2, min.y, max.y),
                        pick(4, min.z, max.z),
                    );
                    *base + *matrix * corner
                });
                corners.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(low, high), p| {
                    (low.min(p), high.max(p))
                })
            }
            Self::Envelope(shape) => shape.bounds(),
        }
    }
}

fn plant_shape<'a>(
    placed: &PlacedInstance,
    types: &[StoredType],
    outlines: &'a Outlines,
) -> Option<PlantShape<'a>> {
    let kind = types.get(placed.kind as usize)?;
    let base = Vec3::new(
        placed.position[0] as f32,
        placed.position[1] as f32,
        placed.position[2] as f32,
    );
    let matrix = placed.matrix();
    if let Some(Some(outline)) = outlines.get(placed.kind as usize) {
        // A plant of no size is drawn as a point: nothing to hit.
        return (matrix.determinant() != 0.0).then(|| PlantShape::Outline {
            outline,
            base,
            matrix,
            home: matrix.inverse(),
        });
    }
    let height = kind.height;
    let radius = kind.radius.min(kind.height * 0.5);
    // A capsule's caps add `radius` at both ends: its axis runs between them.
    let (low, high) = (
        radius.min(height * 0.5),
        (height - radius).max(height * 0.5),
    );
    Some(PlantShape::Envelope(PickShape::Capsule {
        a: base + matrix * (Vec3::Y * low),
        b: base + matrix * (Vec3::Y * high),
        radius: radius * placed.stretch(),
    }))
}

/// Each type's mesh outline, in the type table's order; `None` until its mesh has loaded.
type Outlines = Vec<Option<Arc<MeshOutline>>>;

/// A layer and its types' outlines.
type Layer<'a> = (&'a FoliageVolume, Outlines);

fn layers(world: &World, object: Entity) -> Vec<Layer<'_>> {
    pulsar_scene_model::attachments::enabled_components_of::<FoliageVolume>(world, object)
        .into_iter()
        .map(|(entity, layer)| (layer, outlines_of(world, entity, layer)))
        .collect()
}

/// The outlines the meshes' host has written into the wants `stored_host` keeps on the layer's
/// entity, one a type. Wants of another file (the frame a layer is rebound) are not this layer's.
fn outlines_of(world: &World, entity: Entity, layer: &FoliageVolume) -> Outlines {
    let wants = world
        .get::<ImpostorWants>(entity)
        .map(|wants| wants.0.as_slice())
        .unwrap_or_default();
    layer
        .types
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            wants
                .get(i)
                .filter(|want| want.mesh_asset() == kind.mesh)?
                .outline()
        })
        .collect()
}

/// Handles carry the layer in their top bits so an object with several layers stays unambiguous.
const LAYER_SHIFT: u32 = 56;

fn handle_of(layer: usize, number: u64) -> InstanceHandle {
    InstanceHandle(((layer as u64) << LAYER_SHIFT) | number)
}

fn split(handle: InstanceHandle) -> (usize, u64) {
    (
        (handle.0 >> LAYER_SHIFT) as usize,
        handle.0 & ((1 << LAYER_SHIFT) - 1),
    )
}

/// The handles of the plants numbered `numbers` of the object's layer `layer`.
pub(crate) fn in_layer(layer: usize, numbers: &HandleSet) -> HandleSet {
    HandleSet::from_ranges(
        numbers
            .ranges()
            .iter()
            .map(|&(start, len)| (handle_of(layer, start).0, len))
            .collect(),
    )
}

/// The plant numbers `set` names, by layer.
fn by_layer(set: &HandleSet) -> BTreeMap<usize, HandleSet> {
    let mut layers: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
    for &(start, len) in set.ranges() {
        let (layer, number) = split(InstanceHandle(start));
        layers.entry(layer).or_default().push((number, len));
    }
    layers
        .into_iter()
        .map(|(layer, ranges)| (layer, HandleSet::from_ranges(ranges)))
        .collect()
}

/// Deletes, restores or moves plants and returns the edit that takes it back.
pub(crate) fn stored_apply(
    world: &mut World,
    object: Entity,
    edit: &InstanceEdit,
) -> Result<InstanceEdit, EditError> {
    let (set, moved) = match edit {
        InstanceEdit::Delete { set } | InstanceEdit::Restore { set } => (set, None),
        InstanceEdit::Transform { set, from, to } => {
            // What moves the plants as the selection's proxy moved.
            (set, Some(to_matrix(to) * to_matrix(from).inverse()))
        }
    };
    let layers: Vec<Entity> =
        pulsar_scene_model::attachments::enabled_components_of::<FoliageVolume>(world, object)
            .into_iter()
            .map(|(entity, _)| entity)
            .collect();
    let mut done = Vec::new();
    for (layer, numbers) in by_layer(set) {
        let Some(&entity) = layers.get(layer) else {
            return Err(EditError::Unsupported);
        };
        let Some(mut volume) = world.get_mut::<FoliageVolume>(entity) else {
            return Err(EditError::Unsupported);
        };
        let changed = match (edit, moved) {
            (InstanceEdit::Delete { .. }, _) => volume.remove_plants(&numbers),
            (InstanceEdit::Restore { .. }, _) => volume
                .restore_plants(&numbers)
                .ok_or(EditError::Unsupported)?,
            (_, Some(delta)) => volume
                .move_plants(&numbers, delta)
                .ok_or(EditError::Unsupported)?,
            _ => return Err(EditError::Unsupported),
        };
        done.extend_from_slice(in_layer(layer, &changed).ranges());
    }
    let set = HandleSet::from_ranges(done);
    Ok(match edit {
        InstanceEdit::Delete { .. } => InstanceEdit::Restore { set },
        InstanceEdit::Restore { .. } => InstanceEdit::Delete { set },
        InstanceEdit::Transform { from, to, .. } => InstanceEdit::Transform {
            set,
            from: *to,
            to: *from,
        },
    })
}

/// How far along the ray the nearest plant of the layer is (by the type table's envelope).
pub(crate) fn nearest_plant(layer: &FoliageVolume, origin: Vec3, direction: Vec3) -> Option<f32> {
    let mut hits = Vec::new();
    pick_layer(&(layer, Vec::new()), 0, origin, direction, &mut hits);
    hits.iter().map(|hit| hit.distance).min_by(f32::total_cmp)
}

/// How far along the ray the nearest plant of the object's layers is, by the shapes a click on a
/// plant uses.
pub(crate) fn nearest_shown_plant(
    world: &World,
    object: Entity,
    origin: Vec3,
    direction: Vec3,
) -> Option<f32> {
    let mut hits = Vec::new();
    stored_pick_ray(world, object, origin, direction, 1, &mut hits);
    hits.first().map(|hit| hit.distance)
}

/// The plants a local ray hits, nearest first, at most `limit`.
fn stored_pick_ray(
    world: &World,
    object: Entity,
    origin: Vec3,
    direction: Vec3,
    limit: usize,
    out: &mut Vec<PickHit>,
) {
    if !is_shown(world, object) {
        return;
    }
    for (n, layer) in layers(world, object).iter().enumerate() {
        pick_layer(layer, n, origin, direction, out);
    }
    out.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    out.truncate(limit);
}

fn pick_layer(
    (layer, outlines): &Layer<'_>,
    n: usize,
    origin: Vec3,
    direction: Vec3,
    out: &mut Vec<PickHit>,
) {
    if layer.cells.is_empty() {
        return;
    }
    let grid: &StoredPickGrid = layer.pick_grid();
    let mut nearest = f32::INFINITY;
    let mut test = |i: u32, nearest: &mut f32| {
        let cell = &layer.cells[i as usize];
        for k in 0..cell.count {
            let Some(placed) = placed_instance(cell, &layer.instances, k) else {
                break;
            };
            let Some(shape) = plant_shape(&placed, &layer.types, outlines) else {
                continue;
            };
            if let Some(t) = shape.ray(origin, direction) {
                *nearest = nearest.min(t);
                out.push(PickHit {
                    handle: handle_of(n, layer.number_at(grid, i, k)),
                    distance: t,
                });
            }
        }
    };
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
        test(i, &mut nearest);
        ControlFlow::Continue(())
    });
    for (i, enter) in grid.leaning_cells(origin, direction) {
        if enter <= nearest + layer.cell_edge {
            test(i, &mut nearest);
        }
    }
}

/// The plants whose middle (halfway up from the base) is inside the volume.
fn stored_pick_volume(
    world: &World,
    object: Entity,
    volume: &SelectionVolume,
    limit: usize,
) -> VolumeHits {
    let layers =
        pulsar_scene_model::attachments::enabled_components_of::<FoliageVolume>(world, object);
    let shown = is_shown(world, object);
    select_in(
        layers.iter().map(|(_, layer)| *layer).filter(|_| shown),
        volume,
        limit,
    )
}

/// The point a box select takes a plant by.
fn middle_of(placed: &PlacedInstance, types: &[StoredType]) -> Vec3 {
    let height = types
        .get(placed.kind as usize)
        .map_or(0.0, |kind| kind.height);
    let base = Vec3::new(
        placed.position[0] as f32,
        placed.position[1] as f32,
        placed.position[2] as f32,
    );
    base + placed.matrix() * (Vec3::Y * (0.5 * height))
}

/// A cell wholly inside the volume is taken as one range without reading its plants; only the
/// cells across its edges are tested plant by plant. At most `limit` plants.
fn select_in<'a>(
    layers: impl Iterator<Item = &'a FoliageVolume>,
    volume: &SelectionVolume,
    limit: usize,
) -> VolumeHits {
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let (mut taken, mut truncated) = (0usize, false);
    for (n, layer) in layers.enumerate() {
        if truncated || layer.cells.is_empty() {
            continue;
        }
        let grid = layer.pick_grid();
        grid.query_volume(volume, &mut |i| {
            let cell = &layer.cells[i as usize];
            let first = layer.run_of(grid, i);
            // Every plant's middle is in this box.
            let (low, high) = grid.cell_box(i, cell);
            match volume.relation(low, high) {
                VolumeRelation::Outside => {}
                VolumeRelation::Inside => {
                    let count = (cell.count as usize).min(limit - taken);
                    match first {
                        Some(first) => ranges.push((handle_of(n, first).0, count as u64)),
                        None => ranges.extend(
                            (0..count as u32)
                                .map(|k| (handle_of(n, layer.number_at(grid, i, k)).0, 1)),
                        ),
                    }
                    taken += count;
                    truncated |= count < cell.count as usize;
                }
                VolumeRelation::Partial => {
                    for k in 0..cell.count {
                        let Some(placed) = placed_instance(cell, &layer.instances, k) else {
                            break;
                        };
                        if !volume.contains(middle_of(&placed, &layer.types)) {
                            continue;
                        }
                        if taken == limit {
                            truncated = true;
                            break;
                        }
                        let handle = handle_of(n, layer.number_at(grid, i, k)).0;
                        match ranges.last_mut() {
                            Some((start, len)) if *start + *len == handle => *len += 1,
                            _ => ranges.push((handle, 1)),
                        }
                        taken += 1;
                    }
                }
            }
            if truncated {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
    }
    VolumeHits {
        set: HandleSet::from_ranges(ranges),
        truncated,
    }
}

/// Gives `each` the first `limit` plants of the object that `set` names, with the entity of the layer
/// each stands in, as the selection mask's drawer reads them. Returns how many it gave.
pub(crate) fn selected_plants(
    world: &World,
    object: Entity,
    set: &HandleSet,
    limit: usize,
    mut each: impl FnMut(Entity, helio_foliage_api::StoredSelected),
) -> usize {
    let layers =
        pulsar_scene_model::attachments::enabled_components_of::<FoliageVolume>(world, object);
    let mut given = 0;
    for handle in set.iter() {
        if given == limit {
            break;
        }
        let (n, number) = split(handle);
        let Some(&(entity, layer)) = layers.get(n) else {
            continue;
        };
        let Some((cell, place)) = layer.slot_of(layer.pick_grid(), number) else {
            continue;
        };
        let Some(placed) = layer
            .cells
            .get(cell as usize)
            .and_then(|at| placed_instance(at, &layer.instances, place))
        else {
            continue;
        };
        each(
            entity,
            helio_foliage_api::StoredSelected {
                layer: entity.index(),
                cell,
                place,
                kind: u32::from(placed.kind),
            },
        );
        given += 1;
    }
    given
}

/// The plant behind a handle: its pose in the layer's space and a label.
fn stored_resolve(world: &World, object: Entity, handle: InstanceHandle) -> Option<InstanceInfo> {
    resolve_in(&layers(world, object), handle)
}

fn resolve_in(layers: &[Layer<'_>], handle: InstanceHandle) -> Option<InstanceInfo> {
    let (n, index) = split(handle);
    let (layer, outlines) = layers.get(n)?;
    let (cell, place) = layer.slot_of(layer.pick_grid(), index)?;
    let placed = placed_instance(layer.cells.get(cell as usize)?, &layer.instances, place)?;
    let shape = plant_shape(&placed, &layer.types, outlines)?;
    let kind = layer.types.get(placed.kind as usize)?;
    let name = kind.mesh.rsplit(['/', '\\']).next().unwrap_or(&kind.mesh);
    // As a `Transform`'s angles (YXZ) and scale, a mirrored plant's x negative.
    let (scale, turn, _) = Mat4::from_mat3(placed.matrix()).to_scale_rotation_translation();
    let (yaw, pitch, roll) = turn.to_euler(EulerRot::YXZ);
    Some(InstanceInfo {
        position: placed.position,
        rotation: [pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees()],
        scale: scale.to_array(),
        bounds: shape.bounds(),
        label: format!("{name} #{index}"),
    })
}

/// What the plants' numbers are counted over: each layer's file. A file that changed on disk
/// numbers other plants; an edit or a rebuild that keeps the edits does not.
fn stored_numbering(world: &World, object: Entity) -> u64 {
    numbering_over(
        pulsar_scene_model::attachments::enabled_components_of::<FoliageVolume>(world, object)
            .into_iter()
            .map(|(_, layer)| layer),
    )
}

fn numbering_over<'a>(layers: impl Iterator<Item = &'a FoliageVolume>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut token = std::collections::hash_map::DefaultHasher::new();
    for layer in layers {
        layer.base_key().hash(&mut token);
    }
    token.finish()
}

/// How many plants the object's layers hold.
fn stored_count(world: &World, object: Entity) -> u64 {
    layers(world, object)
        .iter()
        .map(|(layer, _)| {
            layer
                .cells
                .iter()
                .map(|cell| u64::from(cell.count))
                .sum::<u64>()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stored_pick::tests::fixture;
    use glam::Quat;
    use helio_foliage_api::StoredFoliage;
    use helio_mesh_api::ImpostorWant;

    fn layer(cells_per_side: i32, per_cell: usize) -> FoliageVolume {
        let file = fixture(cells_per_side, per_cell);
        FoliageVolume {
            enabled: true,
            cells: Arc::from(file.cells.as_slice()),
            instances: Arc::from(file.instances.as_slice()),
            types: Arc::new(file.types.clone()),
            cell_edge: file.cell_edge,
            ..Default::default()
        }
    }

    fn plant(layer: &FoliageVolume, index: u32) -> PlacedInstance {
        let (cell, place) = layer.pick_grid().cell_of(index).unwrap();
        placed_instance(&layer.cells[cell as usize], &layer.instances, place).unwrap()
    }

    /// The plant `index`'s base in the layer's space, from its record.
    fn base_of(layer: &FoliageVolume, index: u32) -> Vec3 {
        let p = plant(layer, index);
        Vec3::new(
            p.position[0] as f32,
            p.position[1] as f32,
            p.position[2] as f32,
        )
    }

    #[test]
    fn a_ray_at_a_plant_hits_that_plant_and_one_between_two_hits_none() {
        let layer = layer(4, 8);
        let target = base_of(&layer, 19) + Vec3::Y * 4.0;
        let eye = target + Vec3::new(-30.0, 2.0, 40.0);
        let mut hits = Vec::new();
        pick_layer(
            &(&layer, Vec::new()),
            0,
            eye,
            (target - eye).normalize(),
            &mut hits,
        );
        hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        assert_eq!(
            hits.first().map(|h| split(h.handle)),
            Some((0, 19)),
            "{hits:?}"
        );
        // Between two neighbours, further than a plant's radius from both.
        let (a, b) = (base_of(&layer, 19), base_of(&layer, 20));
        let between = (a + b) * 0.5 + Vec3::Y * 4.0;
        let mut none = Vec::new();
        pick_layer(
            &(&layer, Vec::new()),
            0,
            eye,
            (between - eye).normalize(),
            &mut none,
        );
        assert!(none.is_empty(), "{none:?}");
    }

    #[test]
    fn plant_numbering_changes_with_the_file_and_not_with_edits() {
        let mut volume = FoliageVolume {
            key: crate::StoredLayerKey(42),
            ..layer(2, 4)
        };
        let token = |volume: &FoliageVolume| numbering_over(std::iter::once(volume));
        let loaded = token(&volume);
        volume.remove_plants(&HandleSet::from_ranges(vec![(1, 2)]));
        assert_eq!(token(&volume), loaded);
        // Another content of the file takes over.
        assert!(!volume.keeps_edits(8));
        volume.key = crate::StoredLayerKey(8);
        assert_ne!(token(&volume), loaded);
    }

    #[test]
    fn a_handle_resolves_to_its_plant() {
        let layer = layer(4, 8);
        let placed = plant(&layer, 19);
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
        Arc::new(
            MeshOutline::of_triangles(|i| positions.get(i as usize).copied(), &indices).unwrap(),
        )
    }

    /// Whether a ray along `direction` through the point `offset` from plant 19's base picks it.
    fn hits_nineteen(layer: &Layer<'_>, offset: Vec3, direction: Vec3) -> bool {
        let mut hits = Vec::new();
        // From close by, so no other plant stands on the ray.
        let eye = base_of(layer.0, 19) + offset - direction * 5.0;
        pick_layer(layer, 0, eye, direction, &mut hits);
        hits.iter()
            .any(|h| split(h.handle) == (0, 19) && h.distance < 10.0)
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
            (
                Vec3::new(1.0, 3.0, 0.0),
                false,
                "beside the trunk, under the crown",
            ),
        ] {
            assert_eq!(hits_nineteen(&meshed, offset, Vec3::Z), expected, "{what}");
            // What the type's radius alone says: all of these are the plant.
            assert!(
                hits_nineteen(&envelope, offset, Vec3::Z),
                "{what}, before the mesh has loaded"
            );
        }
    }

    /// The pose is the one the drawer gives the plant (`stored_model`): yaw a quarter turn swaps the
    /// crown's long and short sides, a tilt about z leans the top to one side, and scale is uniform.
    #[test]
    fn a_plants_shape_turns_leans_and_grows_with_it() {
        let posed = |yaw: f32, tilt: [f32; 2], scale: f32| {
            let turn = [yaw, tilt[0], tilt[1]].map(f32::to_radians);
            let turn = Quat::from_euler(EulerRot::YXZ, turn[0], turn[1], turn[2]);
            PlacedInstance::new(0, [0.0; 3], turn, Vec3::splat(scale))
        };
        let types = layer(1, 1).types;
        let outlines = vec![Some(tree_outline())];
        let hit = |placed: PlacedInstance, x: f32, y: f32| {
            let shape = plant_shape(&placed, &types, &outlines).unwrap();
            shape.ray(Vec3::new(x, y, -50.0), Vec3::Z).is_some()
        };
        assert!(
            hit(posed(0.0, [0.0; 2], 1.0), 0.8, 8.0) && !hit(posed(90.0, [0.0; 2], 1.0), 0.8, 8.0)
        );
        // Leaned 30 degrees about +z, the crown's middle (7.5 m up) stands 3.75 m towards -x.
        let leaned = posed(0.0, [0.0, 30.0], 1.0);
        assert!(hit(leaned, -3.75, 6.5) && !hit(leaned, 0.0, 8.0) && !hit(leaned, 3.75, 6.5));
        assert!(
            hit(posed(0.0, [0.0; 2], 3.0), 2.7, 24.0) && !hit(posed(0.0, [0.0; 2], 3.0), 3.3, 24.0)
        );
        // The box a proxy gets holds the leaned plant, crown and foot.
        let (low, high) = plant_shape(&leaned, &types, &outlines).unwrap().bounds();
        assert!(
            low.x < -5.0 && high.x > 0.1 && low.y < 0.0 && high.y > 8.6,
            "{low} {high}"
        );
    }

    /// Plants that hang over the edge of their square of ground, beside upright ones: a ray that never
    /// crosses that square picks the one it meets, a box select takes it by its middle, and its
    /// handle gives its pose back.
    #[test]
    fn hanging_plants_are_picked_where_they_hang() {
        let mut placed: Vec<_> = (0..5)
            .map(|i| PlacedInstance::upright(0, [20.0 * f64::from(i) + 5.0, 0.0, 60.0], 0.0, 1.0))
            .collect();
        // Rooted a metre inside the square at x 0, lying out over its edge, twice as long and mirrored.
        let out = Quat::from_rotation_z(100f32.to_radians());
        placed.push(PlacedInstance::new(
            0,
            [1.0, 30.0, 60.0],
            out,
            Vec3::new(-1.0, 2.0, 1.0),
        ));
        let types = layer(1, 1).types.as_ref().clone();
        let file = StoredFoliage::build(128.0, types, placed);
        let layer = FoliageVolume {
            cells: Arc::from(file.cells.as_slice()),
            instances: Arc::from(file.instances.as_slice()),
            types: Arc::new(file.types.clone()),
            cell_edge: file.cell_edge,
            ..Default::default()
        };
        // 15 m along the plant: past the square's edge, below its root.
        let far = Vec3::new(1.0, 30.0, 60.0) + out * Vec3::Y * 15.0;
        assert!(far.x < -10.0 && far.y < 30.0);
        for outlines in [Vec::new(), vec![Some(tree_outline())]] {
            let mut hits = Vec::new();
            pick_layer(
                &(&layer, outlines),
                0,
                far - Vec3::Z * 40.0,
                Vec3::Z,
                &mut hits,
            );
            assert_eq!(
                hits.iter().map(|h| split(h.handle)).collect::<Vec<_>>(),
                [(0, 5)]
            );
        }
        let info = resolve_in(&[(&layer, Vec::new())], handle_of(0, 5)).unwrap();
        assert!((info.scale[1] - 2.0).abs() < 1e-3 && info.scale[0] * info.scale[2] < 0.0);
        let west = SelectionVolume::new(vec![glam::Vec4::new(-1.0, 0.0, 0.0, 0.0)], Vec3::ZERO);
        let taken = select_in(std::iter::once(&layer), &west, 10).set;
        assert_eq!(taken.iter().map(|h| h.0).collect::<Vec<_>>(), [5]);
    }

    /// The outlines come from the wants on the layer's own entity, a type each; a want for another
    /// mesh, one still loading and a missing one leave their type on its envelope.
    #[test]
    fn a_layer_reads_its_outlines_from_its_entitys_wants() {
        let mut world = World::new();
        let entity = world.spawn();
        let mut layer = layer(1, 1);
        let kind = |mesh: &str| StoredType {
            mesh: mesh.into(),
            ..layer.types[0].clone()
        };
        layer.types = Arc::new(vec![kind("a"), kind("b"), kind("c"), kind("d")]);
        assert_eq!(
            outlines_of(&world, entity, &layer),
            vec![None; 4],
            "no wants yet"
        );
        let wants = ["a", "b", "other"].map(|mesh| ImpostorWant::new(mesh, ""));
        wants[0].publish_outline(Some(tree_outline()));
        wants[2].publish_outline(Some(tree_outline()));
        world.insert(entity, ImpostorWants(wants.to_vec()));
        assert_eq!(
            outlines_of(&world, entity, &layer),
            vec![Some(tree_outline()), None, None, None]
        );
    }

    /// A box select over the cells takes what testing every plant one by one takes.
    #[test]
    fn a_volume_takes_the_plants_a_pass_over_all_of_them_takes() {
        let layer = layer(6, 40);
        let (low, high) = layer.pick_grid().bounds().expect("plants");
        let size = high - low;
        // Sides as fractions of the layer's box, and one slanted plane.
        let boxed = |from: Vec3, to: Vec3, slant: Option<glam::Vec4>| {
            let (a, b) = (low + size * from, low + size * to);
            let mut planes = vec![
                glam::Vec4::new(1.0, 0.0, 0.0, -a.x),
                glam::Vec4::new(-1.0, 0.0, 0.0, b.x),
                glam::Vec4::new(0.0, 0.0, 1.0, -a.z),
                glam::Vec4::new(0.0, 0.0, -1.0, b.z),
            ];
            planes.extend(slant);
            SelectionVolume::new(planes, low)
        };
        let middle = (low + high) * 0.5;
        let slant = glam::Vec4::new(-1.0, 0.0, -1.0, middle.x + middle.z);
        let volumes = [
            boxed(Vec3::splat(-0.1), Vec3::splat(1.1), None),
            boxed(Vec3::splat(0.2), Vec3::splat(0.65), None),
            boxed(Vec3::splat(0.1), Vec3::splat(0.9), Some(slant)),
            boxed(Vec3::splat(2.0), Vec3::splat(3.0), None),
        ];
        for volume in &volumes {
            let expected: Vec<u64> = (0..layer.instances.len() as u32)
                .filter(|&index| volume.contains(middle_of(&plant(&layer, index), &layer.types)))
                .map(|index| handle_of(0, u64::from(index)).0)
                .collect();
            let hits = select_in(std::iter::once(&layer), volume, usize::MAX);
            assert_eq!(hits.set.iter().map(|h| h.0).collect::<Vec<_>>(), expected);
            assert!(!hits.truncated);
        }
        let all = select_in(std::iter::once(&layer), &volumes[0], usize::MAX)
            .set
            .len();
        assert_eq!(all, layer.instances.len() as u64);
    }

    /// The limit holds through whole cells and single plants, and is only reported when it cut.
    #[test]
    fn a_volume_stops_at_its_limit_and_says_so() {
        let layer = layer(4, 40);
        let everywhere = SelectionVolume::new(Vec::new(), Vec3::ZERO);
        let all = layer.instances.len();
        for (limit, expected, truncated) in [
            (0, 0, true),
            (95, 95, true),
            (all, all, false),
            (all + 1, all, false),
        ] {
            let hits = select_in(std::iter::once(&layer), &everywhere, limit);
            assert_eq!(
                (hits.set.len(), hits.truncated),
                (expected as u64, truncated),
                "limit {limit}"
            );
        }
        // Across cells that are only partly inside.
        let (low, high) = layer.pick_grid().bounds().expect("plants");
        let half = SelectionVolume::new(
            vec![glam::Vec4::new(
                -1.0,
                0.0,
                0.0,
                low.x + (high.x - low.x) * 0.1,
            )],
            low,
        );
        let hits = select_in(std::iter::once(&layer), &half, 7);
        assert_eq!((hits.set.len(), hits.truncated), (7, true));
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
                pick_layer(
                    &layer,
                    0,
                    std::hint::black_box(o),
                    std::hint::black_box(d),
                    &mut out,
                );
                hits += u32::from(!out.is_empty());
            }
            let micros = started.elapsed().as_secs_f64() * 1e6 / f64::from(rays);
            eprintln!("per-plant pick, {name}: {micros:.1} us per ray ({hits} hits of {rays})");
            micros
        };
        let down = time("from above, hits in the first cell or two", &|f| {
            (
                Vec3::new(f * 13_000.0, 60.0, 6_000.0),
                Vec3::new(0.01, -1.0, 0.0).normalize(),
            )
        });
        let across = time(
            "across the layer at plant height, tests every plant on its line",
            &|f| (Vec3::new(-100.0, 5.0, f * 13_000.0 + 3.0), Vec3::X),
        );
        assert!(down < 2_000.0 && across < 100_000.0, "{down} {across}");
    }
}
