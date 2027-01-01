//! The Foliage mode's brush on the render thread: paint, scatter, replace type and erase, along the
//! pointer ray, with plants put on the ground under the brush. A drag is one stroke, which
//! [`take_paint_stroke`] gives as one undo step.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f32::consts::{PI, TAU};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use engine_backend::scene::SceneWorldExt;
use engine_backend::scene::pick::{InstanceEdit, Surfaces, sync_instance_proxy};
use engine_backend::subsystems::render::ToolRay;
use engine_backend::subsystems::render::helio_renderer::SceneInteraction;
use glam::{DMat3, DMat4, DVec3, Quat, Vec2, Vec3};
use helio_foliage_api::{MAX_CELLS_PER_LAYER, MAX_EDITED_PLANTS, PlacedInstance, placed_instance};
use pulsar_scene_model::HandleSet;
use pulsar_scene_model::attachments::{enabled_components_of, is_enabled, owner_of};
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scene_model::shown::is_shown;
use pulsar_scenedb::{Entity, World};

use super::*;

mod along;
pub use along::*;

/// The most plants one brush sample proposes per type, so a dense type on a wide brush cannot
/// stall a frame.
const MAX_SAMPLE_PLANTS: f32 = 20_000.0;

/// How far above the brush the ground is looked for.
const PROBE_HEIGHT: f64 = 100.0;

/// One type a brush puts down, from a mesh's brush rule.
#[derive(Clone, Debug, PartialEq)]
pub struct BrushPlant {
    /// The mesh asset of the volume's type to put down.
    pub mesh: String,
    pub per_square_metre: f32,
    /// Uniform scale, at least and at most.
    pub scale: (f32, f32),
    pub random_yaw: bool,
    /// Leans the plant with the ground under it.
    pub align_to_normal: bool,
    /// Metres above the ground (negative sinks it).
    pub ground_offset: f32,
}

/// What the brush does where the pointer is.
#[derive(Clone, Debug)]
pub enum BrushAction {
    /// Only shows the brush.
    Hover,
    /// Fills the disk up to each type's density, never stacking a type on itself.
    Paint(Vec<BrushPlant>),
    /// Drops each type's density of plants at random into the disk, once a click.
    Scatter(Vec<BrushPlant>),
    /// Turns the plants under the brush into this mesh's type.
    Replace(String),
    /// Removes this share of the plants under the brush.
    Erase(f32),
}

/// How far to the side the ground is probed for its slope, metres.
const SLOPE_STEP: f64 = 0.25;

/// A rise per metre steeper than this is an edge (a wall, a ledge), not the ground's lean.
const MAX_SLOPE: f64 = 4.0;

/// Whether the viewport pointer is on a gizmo handle, where a press drags the gizmo.
pub fn gizmo_under_pointer() -> bool {
    SceneInteraction::handle_under_pointer()
}

/// The ground's upward normal from its `height` here and `sample`, the height at a horizontal
/// offset `(x, z)`. A side with no ground, or an edge, is read from the other side.
fn ground_normal(height: f64, mut sample: impl FnMut(f64, f64) -> Option<f64>) -> DVec3 {
    let mut slope = |x: f64, z: f64| {
        [1.0, -1.0]
            .into_iter()
            .find_map(|side| {
                let step = side * SLOPE_STEP;
                let rise = (sample(x * step, z * step)? - height) / step;
                (rise.abs() <= MAX_SLOPE).then_some(rise)
            })
            .unwrap_or(0.0)
    };
    DVec3::new(-slope(1.0, 0.0), 1.0, -slope(0.0, 1.0)).normalize()
}

/// The turn of a plant in its volume: `yaw` about its own vertical, then leaned onto
/// `normal` (world) when it has one.
fn turn_of(into_world: DMat4, normal: Option<DVec3>, yaw: f32) -> Quat {
    let turn = Quat::from_rotation_y(yaw);
    let Some(normal) = normal else {
        return turn;
    };
    // Normals go by the transpose of the matrix that takes points the other way.
    let local = (DMat3::from_mat4(into_world).transpose() * normal).as_vec3();
    match local.try_normalize() {
        Some(up) => Quat::from_rotation_arc(Vec3::Y, up) * turn,
        None => turn,
    }
}

/// Where the brush stands in the world, and its radius, for the ring the viewport draws.
static RING: Mutex<Option<(DVec3, f32)>> = Mutex::new(None);

/// The brush ring to draw, if the pointer is on a ground.
pub fn brush_ring() -> Option<(DVec3, f32)> {
    RING.lock().ok().and_then(|ring| *ring)
}

/// Takes the ring away (the mode was left).
pub fn clear_brush_ring() {
    if let Ok(mut ring) = RING.lock() {
        *ring = None;
    }
}

/// What the stroke in progress has added and retyped, by volume instance.
#[derive(Default)]
struct Pending {
    added: Vec<(Entity, HandleSet)>,
    /// `(volume, old kind, new kind, plants)`.
    replaced: Vec<(Entity, u16, u16, HandleSet)>,
    /// Lattice points the stroke has already filled: `(volume, kind, i, j)`. The arrays show
    /// added plants only once published.
    filled: HashSet<(Entity, u16, i64, i64)>,
}

static PENDING: Mutex<Option<Pending>> = Mutex::new(None);
static PAINTED: AtomicBool = AtomicBool::new(false);
static SEED: AtomicU64 = AtomicU64::new(1);

fn with_pending<R>(f: impl FnOnce(&mut Pending) -> R) -> Option<R> {
    let mut pending = PENDING.lock().ok()?;
    Some(f(pending.get_or_insert_with(Pending::default)))
}

/// One sample of the brush along the pointer ray.
pub fn brush_ray(action: BrushAction, radius: f32) -> ToolRay {
    ToolRay(Arc::new(move |world, origin, direction, start| {
        sample(world, origin, direction, start, &action, radius);
    }))
}

fn sample(
    world: &mut World,
    origin: DVec3,
    direction: DVec3,
    start: bool,
    action: &BrushAction,
    radius: f32,
) {
    let direction = direction.normalize_or_zero();
    if direction == DVec3::ZERO {
        return;
    }
    if start {
        with_pending(|pending| pending.filled.clear());
    }
    let surfaces = Surfaces::collect(world, &|entity| {
        !enabled_components_of::<FoliageVolume>(world, entity).is_empty()
    });
    let on_ground = surfaces
        .cast(world, origin, direction)
        .map(|distance| origin + direction * distance);
    if let Ok(mut ring) = RING.lock() {
        *ring = on_ground.map(|point| (point, radius));
    }
    match action {
        BrushAction::Hover => {}
        BrushAction::Erase(fraction) => erase_along(world, origin, direction, radius, *fraction),
        BrushAction::Scatter(_) if !start => {}
        BrushAction::Paint(plants) | BrushAction::Scatter(plants) => {
            let scatter = matches!(action, BrushAction::Scatter(_));
            let meshes: Vec<&str> = plants.iter().map(|plant| plant.mesh.as_str()).collect();
            let Some((entity, into_world)) = target(world, &meshes) else {
                return;
            };
            let Some(centre) = centre_in(world, entity, into_world, origin, direction, on_ground)
            else {
                return;
            };
            let proposed = propose(world, entity, centre, radius, plants, scatter);
            let above = PROBE_HEIGHT.max(f64::from(radius));
            let placed = settle(world, surfaces, into_world, above, proposed);
            let Some(mut volume) = world.get_mut::<FoliageVolume>(entity) else {
                return;
            };
            let added = volume.add_plants(placed);
            if !added.is_empty() {
                with_pending(|pending| pending.added.push((entity, added)));
                PAINTED.store(true, Ordering::Relaxed);
            }
        }
        BrushAction::Replace(mesh) => {
            let Some((entity, into_world)) = target(world, &[mesh.as_str()]) else {
                return;
            };
            let Some(centre) = centre_in(world, entity, into_world, origin, direction, on_ground)
            else {
                return;
            };
            let Some((kind, plants)) = world.get::<FoliageVolume>(entity).and_then(|volume| {
                Some((
                    kind_of(volume, mesh)?,
                    under_brush(volume, centre, radius, 1.0),
                ))
            }) else {
                return;
            };
            let Some(mut volume) = world.get_mut::<FoliageVolume>(entity) else {
                return;
            };
            let changed = volume.set_kind(&plants, kind);
            if !changed.is_empty() {
                with_pending(|pending| {
                    pending.replaced.extend(
                        changed
                            .into_iter()
                            .map(|(old, set)| (entity, old, kind, set)),
                    );
                });
                PAINTED.store(true, Ordering::Relaxed);
            }
        }
    }
}

/// The volume's type that draws `mesh`.
pub(super) fn kind_of(volume: &FoliageVolume, mesh: &str) -> Option<u16> {
    let same = |a: &str, b: &str| a.replace('\\', "/") == b.replace('\\', "/");
    let at = volume
        .types
        .iter()
        .position(|kind| same(&kind.mesh, mesh))?;
    u16::try_from(at).ok()
}

/// The shown, loaded volume that has a type for one of `meshes`: the selected object's if it has
/// one, else the first. With it, the matrix from its object to the world.
fn target(world: &World, meshes: &[&str]) -> Option<(Entity, DMat4)> {
    let selected = world.selected_entity();
    let mut found = None;
    for (entity, volume) in world.query::<&FoliageVolume>() {
        // A file with types and no plants yet is painted on; one not bound is not.
        if volume.key == StoredLayerKey::default() || !is_enabled(world, entity) {
            continue;
        }
        let Some(owner) = owner_of(world, entity).filter(|owner| is_shown(world, *owner)) else {
            continue;
        };
        if !meshes.iter().any(|mesh| kind_of(volume, mesh).is_some()) {
            continue;
        }
        let Some(into_world) = world_matrix_of(world, owner) else {
            continue;
        };
        let first = found.is_none();
        if first || Some(owner) == selected {
            found = Some((entity, into_world));
        }
        if Some(owner) == selected {
            break;
        }
    }
    if found.is_none() {
        tracing::debug!("Foliage brush: no volume has a type for the chosen meshes");
    }
    found
}

/// The brush's middle in the volume's space: the ground the ray meets, else the volume's plants
/// or floor.
fn centre_in(
    world: &World,
    entity: Entity,
    into_world: DMat4,
    origin: DVec3,
    direction: DVec3,
    on_ground: Option<DVec3>,
) -> Option<Vec3> {
    let into = into_world.inverse();
    if let Some(point) = on_ground {
        return Some(into.transform_point3(point).as_vec3());
    }
    let volume = world.get::<FoliageVolume>(entity)?;
    brush_point(
        volume,
        into.transform_point3(origin).as_vec3(),
        into.transform_vector3(direction).as_vec3().normalize(),
    )
}

/// A plant a brush sample wants, before it is put on the ground.
struct Proposed<'a> {
    /// In the volume's space; the ground is looked for from above this.
    at: Vec3,
    kind: u16,
    plant: &'a BrushPlant,
    /// Turn about its own vertical, radians.
    yaw: f32,
    /// Random bits for its size and variant.
    bits: u64,
}

/// A plant's turn from its rule and random bits.
fn random_yaw(plant: &BrushPlant, bits: u64) -> f32 {
    if plant.random_yaw {
        TAU * unit(bits.rotate_left(24))
    } else {
        0.0
    }
}

fn propose<'a>(
    world: &World,
    entity: Entity,
    centre: Vec3,
    radius: f32,
    plants: &'a [BrushPlant],
    scatter: bool,
) -> Vec<Proposed<'a>> {
    let Some(volume) = world.get::<FoliageVolume>(entity) else {
        return Vec::new();
    };
    let middle = Vec2::new(centre.x, centre.z);
    let area = PI * radius * radius;
    let mut out = Vec::new();
    for plant in plants {
        let Some(kind) = kind_of(volume, &plant.mesh) else {
            continue;
        };
        let per_square_metre = plant.per_square_metre.min(MAX_SAMPLE_PLANTS / area);
        if per_square_metre <= 0.0 {
            continue;
        }
        if scatter {
            let seed = SEED.fetch_add(1, Ordering::Relaxed);
            for i in 0..(per_square_metre * area).round() as u32 {
                let bits = mix(seed, u64::from(i), u64::from(kind));
                let distance = radius * unit(bits).sqrt();
                let angle = TAU * unit(bits.rotate_left(24));
                let at = middle + distance * Vec2::from_angle(angle);
                if !volume.holds(at.x, at.y) {
                    continue;
                }
                let bits = mix(bits, 1, 2);
                out.push(Proposed {
                    at: Vec3::new(at.x, centre.y, at.y),
                    kind,
                    plant,
                    yaw: random_yaw(plant, bits),
                    bits,
                });
            }
            continue;
        }
        // A jittered lattice fixed to the volume, so a stroke held over a place adds nothing.
        let spacing = per_square_metre.sqrt().recip();
        let near = Crowd::new(plants_near(volume, kind, middle, radius + spacing), spacing);
        let low = ((middle - radius) / spacing).floor();
        let high = ((middle + radius) / spacing).floor();
        for i in low.x as i64..=high.x as i64 {
            for j in low.y as i64..=high.y as i64 {
                let bits = mix(i as u64, j as u64, u64::from(kind));
                let at = Vec2::new(
                    (i as f32 + unit(bits)) * spacing,
                    (j as f32 + unit(bits.rotate_left(24))) * spacing,
                );
                if at.distance(middle) > radius
                    || !volume.holds(at.x, at.y)
                    || near.crowds(at)
                    || !with_pending(|pending| pending.filled.insert((entity, kind, i, j)))
                        .unwrap_or(false)
                {
                    continue;
                }
                let bits = mix(bits, 1, 2);
                out.push(Proposed {
                    at: Vec3::new(at.x, centre.y, at.y),
                    kind,
                    plant,
                    yaw: random_yaw(plant, bits),
                    bits,
                });
            }
        }
    }
    out
}

/// Standing plants in square cells one lattice `spacing` wide, so a lattice point is checked
/// only against the plants around it.
struct Crowd {
    spacing: f32,
    cells: HashMap<(i64, i64), Vec<Vec2>>,
}

impl Crowd {
    fn new(plants: Vec<Vec2>, spacing: f32) -> Self {
        let mut crowd = Self {
            spacing,
            cells: HashMap::new(),
        };
        for plant in plants {
            let cell = crowd.cell(plant);
            crowd.cells.entry(cell).or_default().push(plant);
        }
        crowd
    }

    fn cell(&self, at: Vec2) -> (i64, i64) {
        let cell = (at / self.spacing).floor();
        (cell.x as i64, cell.y as i64)
    }

    /// Whether a plant stands closer to `at` than half the spacing. Such a plant is in `at`'s
    /// cell or one beside it.
    fn crowds(&self, at: Vec2) -> bool {
        let (x, y) = self.cell(at);
        (x.saturating_sub(1)..=x.saturating_add(1)).any(|i| {
            (y.saturating_sub(1)..=y.saturating_add(1)).any(|j| {
                self.cells.get(&(i, j)).is_some_and(|plants| {
                    plants.iter().any(|p| p.distance(at) < self.spacing * 0.5)
                })
            })
        })
    }
}

/// The plants of `kind` within `radius` of `middle` over the ground.
fn plants_near(volume: &FoliageVolume, kind: u16, middle: Vec2, radius: f32) -> Vec<Vec2> {
    let mut out = Vec::new();
    for cell in volume.cells.iter() {
        let low = Vec2::new(cell.coord[0] as f32, cell.coord[1] as f32) * cell.edge;
        if middle.clamp(low, low + cell.edge).distance(middle) > radius {
            continue;
        }
        for place in 0..cell.count {
            let Some(placed) = placed_instance(cell, &volume.instances, place) else {
                break;
            };
            let at = Vec2::new(placed.position[0] as f32, placed.position[2] as f32);
            if placed.kind == kind && at.distance(middle) <= radius {
                out.push(at);
            }
        }
    }
    out
}

/// Puts the proposed plants on the ground under them; those with no ground are left out.
fn settle(
    world: &mut World,
    mut surfaces: Surfaces,
    into_world: DMat4,
    above: f64,
    proposed: Vec<Proposed<'_>>,
) -> Vec<PlacedInstance> {
    let into = into_world.inverse();
    proposed
        .into_iter()
        .filter_map(|wanted| {
            let mut from = into_world.transform_point3(wanted.at.as_dvec3());
            from.y += above;
            let height = surfaces.height_below(world, from)?;
            let ground = into.transform_point3(DVec3::new(from.x, height, from.z));
            let plant = wanted.plant;
            let (low, high) = plant.scale;
            let scale = low + (high - low) * unit(wanted.bits);
            let normal = plant.align_to_normal.then(|| {
                ground_normal(height, |x, z| {
                    surfaces.height_below(world, from + DVec3::new(x, 0.0, z))
                })
            });
            Some(PlacedInstance {
                variant: (wanted.bits >> 48) as u16,
                ..PlacedInstance::new(
                    wanted.kind,
                    [
                        ground.x,
                        ground.y + f64::from(plant.ground_offset),
                        ground.z,
                    ],
                    turn_of(into_world, normal, wanted.yaw),
                    Vec3::splat(scale),
                )
            })
        })
        .collect()
}

/// SplitMix64 over three words.
fn mix(a: u64, b: u64, c: u64) -> u64 {
    let mut x = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(b.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(c.wrapping_mul(0x94D0_49BB_1331_11EB));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// A number in `0..1` from the low bits.
fn unit(bits: u64) -> f32 {
    (bits & 0x00FF_FFFF) as f32 / 16_777_216.0
}

impl FoliageVolume {
    /// Adds `plants` as part of the stroke in progress and says which they are (by number);
    /// none when the session would hold more than [`MAX_EDITED_PLANTS`].
    pub(super) fn add_plants(&mut self, plants: Vec<PlacedInstance>) -> HandleSet {
        if plants.is_empty() {
            return HandleSet::new();
        }
        let Some(edit) = self.edit_mut() else {
            return HandleSet::new();
        };
        if edit.edits.held().saturating_add(plants.len()) > MAX_EDITED_PLANTS {
            tracing::warn!(
                "Painting {} plants would pass the {MAX_EDITED_PLANTS} edited plants a session \
                 holds: save and open the level again to go on",
                plants.len()
            );
            return HandleSet::new();
        }
        // A new plant makes one more cell at most.
        let most = edit.base.cells.len() + edit.edits.held() + plants.len();
        if edit.passes_cell_cap(most, |edits| {
            // A type the base lacks adds nothing here and is refused below.
            let _ = edits.add(&edit.base, plants.iter().copied());
        }) {
            tracing::warn!(
                "FoliageVolume: painting here would pass the {MAX_CELLS_PER_LAYER} cells a \
                 layer may have"
            );
            return HandleSet::new();
        }
        let Ok(ids) = edit.edits.add(&edit.base, plants.iter().copied()) else {
            return HandleSet::new();
        };
        for &plant in &plants {
            edit.note_plant(plant, true);
        }
        edit.unsaved = true;
        edit.revision += 1;
        edit.pending = true;
        let numbers = set_of(ids.into_iter().map(|id| edit.numbers.number(id)));
        if edit.published.elapsed() >= STROKE_PUBLISH {
            self.publish();
        }
        numbers
    }

    /// Makes `plants` of type `kind`, and says which there were of each type they had.
    pub(crate) fn set_kind(&mut self, plants: &HandleSet, kind: u16) -> BTreeMap<u16, HandleSet> {
        let Some(edit) = self.edit_mut() else {
            return BTreeMap::new();
        };
        let mut changed: BTreeMap<u16, Vec<u64>> = BTreeMap::new();
        for plant in plants.iter() {
            let id = edit.numbers.id(plant.0);
            let Some(mut placed) = edit.edits.plant(&edit.base, id) else {
                continue;
            };
            let full = edit.edits.held() >= MAX_EDITED_PLANTS && !edit.edits.holds(id);
            if placed.kind == kind || full {
                continue;
            }
            let from = placed;
            let old = std::mem::replace(&mut placed.kind, kind);
            if edit.edits.place(&edit.base, id, placed) {
                edit.note_plant(from, false);
                edit.note_plant(placed, true);
                changed.entry(old).or_default().push(plant.0);
            }
        }
        if !changed.is_empty() {
            edit.unsaved = true;
            edit.revision += 1;
            edit.pending = true;
            if edit.published.elapsed() >= STROKE_PUBLISH {
                self.publish();
            }
        }
        changed
            .into_iter()
            .map(|(old, numbers)| (old, set_of(numbers.into_iter())))
            .collect()
    }
}

/// What a paint, scatter or replace stroke did, by object, ready to be one undo step.
#[derive(Clone, Debug, Default)]
pub struct PaintStroke {
    added: Vec<(String, HandleSet)>,
    /// `(object, layer, old kind, new kind, plant numbers)`.
    replaced: Vec<(String, usize, u16, u16, HandleSet)>,
    files: StrokeFiles,
}

impl PaintStroke {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.replaced.is_empty()
    }

    /// Does the stroke again (`redo`), or takes it back.
    pub fn apply(&self, world: &mut World, redo: bool) -> bool {
        if !self.files.hold(world) {
            return false;
        }
        for (object, set) in &self.added {
            let Some(entity) = world.entity_for(object) else {
                return false;
            };
            let edit = if redo {
                InstanceEdit::Restore { set: set.clone() }
            } else {
                InstanceEdit::Delete { set: set.clone() }
            };
            if crate::stored_instances::stored_apply(world, entity, &edit).is_err() {
                return false;
            }
        }
        for (object, layer, old, new, set) in &self.replaced {
            let Some(owner) = world.entity_for(object) else {
                return false;
            };
            let Some(instance) = enabled_components_of::<FoliageVolume>(world, owner)
                .get(*layer)
                .map(|(instance, _)| *instance)
            else {
                return false;
            };
            let Some(mut volume) = world.get_mut::<FoliageVolume>(instance) else {
                return false;
            };
            volume.set_kind(set, if redo { *new } else { *old });
            volume.flush_edits();
        }
        sync_instance_proxy(world);
        true
    }
}

/// Whether a paint, scatter or replace stroke has changes no undo step holds yet.
pub fn has_paint_strokes() -> bool {
    PAINTED.load(Ordering::Relaxed)
}

/// Takes what the stroke did, and puts it on the screen.
pub fn take_paint_stroke(world: &mut World) -> PaintStroke {
    PAINTED.store(false, Ordering::Relaxed);
    let Some((added, replaced)) = with_pending(|pending| {
        pending.filled.clear();
        (
            std::mem::take(&mut pending.added),
            std::mem::take(&mut pending.replaced),
        )
    }) else {
        return PaintStroke::default();
    };
    // The object and the volume's place among its object's, which the handles carry.
    let place = |world: &World, instance: Entity| {
        let owner = owner_of(world, instance)?;
        let layer = enabled_components_of::<FoliageVolume>(world, owner)
            .iter()
            .position(|(entity, _)| *entity == instance)?;
        Some((world.stable_id_of(owner)?.to_string(), layer))
    };
    let mut stroke = PaintStroke::default();
    let mut volumes = HashSet::new();
    for (instance, numbers) in added {
        let Some((object, layer)) = place(world, instance) else {
            continue;
        };
        volumes.insert(instance);
        if let Some(volume) = world.get::<FoliageVolume>(instance) {
            stroke.files.note(&object, layer, volume);
        }
        let set = crate::stored_instances::in_layer(layer, &numbers);
        match stroke.added.iter_mut().find(|(id, _)| *id == object) {
            Some((_, whole)) => {
                for &(start, len) in set.ranges() {
                    whole.insert_range(start, len);
                }
            }
            None => stroke.added.push((object, set)),
        }
    }
    for (instance, old, new, numbers) in replaced {
        let Some((object, layer)) = place(world, instance) else {
            continue;
        };
        volumes.insert(instance);
        if let Some(volume) = world.get::<FoliageVolume>(instance) {
            stroke.files.note(&object, layer, volume);
        }
        match stroke
            .replaced
            .iter_mut()
            .find(|(id, l, o, n, _)| *id == object && *l == layer && *o == old && *n == new)
        {
            Some((.., whole)) => {
                for &(start, len) in numbers.ranges() {
                    whole.insert_range(start, len);
                }
            }
            None => stroke.replaced.push((object, layer, old, new, numbers)),
        }
    }
    for instance in volumes {
        if let Some(mut volume) = world.get_mut::<FoliageVolume>(instance) {
            volume.flush_edits();
        }
    }
    stroke
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_foliage_api::{StoredFoliage, StoredType};

    fn volume(plants: u32) -> FoliageVolume {
        let kind = |mesh: &str| StoredType {
            mesh: mesh.into(),
            materials: String::new(),
            radius: 2.0,
            height: 5.0,
        };
        let file = StoredFoliage::build(
            128.0,
            vec![kind("a.mesh"), kind("trees/b.mesh")],
            (0..plants)
                .map(|i| PlacedInstance::upright(0, [f64::from(i) * 4.0, 0.0, 1.0], 0.0, 1.0)),
        );
        FoliageVolume {
            enabled: true,
            file: "a.foliage".into(),
            key: StoredLayerKey(42),
            cells: Arc::from(file.cells.as_slice()),
            instances: Arc::from(file.instances.as_slice()),
            types: Arc::new(file.types.clone()),
            cell_edge: file.cell_edge,
            ..Default::default()
        }
    }

    fn counts(volume: &mut FoliageVolume) -> Vec<u32> {
        volume.flush_edits();
        volume.kind_counts.to_vec()
    }

    #[test]
    fn a_type_is_found_by_its_mesh_with_either_slash() {
        let volume = volume(1);
        assert_eq!(kind_of(&volume, "trees\\b.mesh"), Some(1));
        assert_eq!(kind_of(&volume, "c.mesh"), None);
    }

    #[test]
    fn painting_stops_at_the_cells_a_layer_may_have() {
        let at = |x: f64| PlacedInstance::upright(0, [x, 0.0, 0.5], 0.0, 1.0);
        let file = StoredFoliage::build(
            1.0,
            vec![StoredType {
                mesh: "a.mesh".into(),
                materials: String::new(),
                radius: 2.0,
                height: 5.0,
            }],
            (0..MAX_CELLS_PER_LAYER).map(|i| at(f64::from(i) + 0.5)),
        );
        let mut volume = FoliageVolume {
            enabled: true,
            file: "a.foliage".into(),
            key: StoredLayerKey(42),
            cells: Arc::from(file.cells.as_slice()),
            instances: Arc::from(file.instances.as_slice()),
            types: Arc::new(file.types.clone()),
            cell_edge: file.cell_edge,
            ..Default::default()
        };
        assert!(volume.add_plants(vec![at(-5.0)]).is_empty(), "a new cell");
        assert_eq!(volume.add_plants(vec![at(0.25)]).len(), 1, "a held cell");

        // Moving: a plant alone in its cell trades it for another; one that shares a cell
        // would make one more.
        let one = |number: u64| HandleSet::from_ranges(vec![(number, 1)]);
        let to = |x: f64| DMat4::from_translation(DVec3::new(x, 0.0, 0.0));
        let second = volume.add_plants(vec![at(1.5)]);
        volume.flush_edits();
        let key = volume.key;
        assert_eq!(volume.move_plants(&second, to(-10.0)), None, "a new cell");
        assert_eq!(volume.key, key, "nothing moved");
        assert_eq!(volume.move_plants(&one(3), to(-10.0)), Some(one(3)));

        // Restoring: refused while plants painted since hold the room, and nothing is lost.
        assert_eq!(volume.remove_plants(&one(5)), one(5));
        let painted = volume.add_plants(vec![at(-20.0)]);
        assert_eq!(painted.len(), 1);
        volume.flush_edits();
        let key = volume.key;
        assert_eq!(volume.restore_plants(&one(5)), None, "no room for its cell");
        assert_eq!(volume.key, key, "nothing restored");
        assert_eq!(volume.remove_plants(&painted), painted);
        assert_eq!(volume.restore_plants(&one(5)), Some(one(5)));
    }

    #[test]
    fn added_plants_are_numbered_after_the_files_and_can_be_removed() {
        let mut volume = volume(10);
        let added = volume.add_plants(vec![PlacedInstance::upright(1, [3.0, 0.0, 3.0], 0.0, 1.0)]);
        assert_eq!(added.len(), 1);
        assert_eq!(counts(&mut volume), [10, 1]);
        assert_eq!(volume.remove_plants(&added), added);
        assert_eq!(counts(&mut volume), [10, 0]);
    }

    #[test]
    fn replacing_types_says_what_they_were_and_can_be_taken_back() {
        let mut volume = volume(10);
        let set = HandleSet::from_ranges(vec![(2, 3)]);
        let changed = volume.set_kind(&set, 1);
        assert_eq!(changed.get(&0), Some(&set));
        assert_eq!(counts(&mut volume), [7, 3]);
        assert!(volume.set_kind(&set, 1).is_empty());
        volume.set_kind(&set, 0);
        assert_eq!(counts(&mut volume), [10, 0]);
    }

    #[test]
    fn the_ground_normal_follows_a_slope_and_ignores_an_edge() {
        // A plane rising one metre per metre of x.
        let normal = ground_normal(0.0, |x, _| Some(x));
        let expected = DVec3::new(-1.0, 1.0, 0.0).normalize();
        assert!(normal.distance(expected) < 1e-9, "{normal}");
        // A ledge on one side and flat ground on the other: flat.
        let normal = ground_normal(0.0, |x, _| Some(if x > 0.0 { 50.0 } else { 0.0 }));
        assert!(normal.distance(DVec3::Y) < 1e-9, "{normal}");
        // No ground around: upright.
        assert_eq!(ground_normal(0.0, |_, _| None), DVec3::Y);
    }

    #[test]
    fn an_aligned_plant_stands_along_the_normal() {
        let normal = DVec3::new(1.0, 1.0, 0.0).normalize();
        let turned = turn_of(DMat4::from_rotation_y(1.0), Some(normal), 0.7);
        let up = turned * Vec3::Y;
        let back = DMat4::from_rotation_y(1.0).transform_vector3(up.as_dvec3());
        assert!(back.distance(normal) < 1e-5, "{back}");
        let upright = turn_of(DMat4::IDENTITY, None, 0.7) * Vec3::Y;
        assert!(upright.distance(Vec3::Y) < 1e-6);
    }

    #[test]
    fn the_crowd_grid_agrees_with_checking_every_plant() {
        // Coordinates in `-half..half`, on both sides of the origin.
        let point = |seed: u64, half: f32| {
            let bits = mix(seed, 11, 5);
            (Vec2::new(unit(bits), unit(bits.rotate_left(24))) - 0.5) * 2.0 * half
        };
        for spacing in [0.1_f32, 0.7, 1.0, 4.0] {
            let half = 20.0 * spacing;
            let mut plants: Vec<Vec2> = (0..600).map(|i| point(i, half)).collect();
            // Plants on cell corners, and queries at and around the crowding distance.
            plants.extend((-5..5).map(|i| Vec2::splat(i as f32 * spacing)));
            let mut queries: Vec<Vec2> = (0..2000).map(|i| point(10_000 + i, half)).collect();
            for plant in &plants {
                for offset in [0.499, 0.5, 0.501] {
                    queries.push(*plant + Vec2::X * offset * spacing);
                    queries.push(*plant - Vec2::Y * offset * spacing);
                }
            }
            let crowd = Crowd::new(plants.clone(), spacing);
            let mut crowded = 0;
            for at in &queries {
                let brute = plants.iter().any(|p| p.distance(*at) < spacing * 0.5);
                assert_eq!(crowd.crowds(*at), brute, "spacing {spacing}, at {at}");
                crowded += usize::from(brute);
            }
            assert!(crowded > 0 && crowded < queries.len());
        }
    }

    #[test]
    fn random_numbers_stay_in_range() {
        for i in 0..1000 {
            let value = unit(mix(i, 7, 3));
            assert!((0.0..1.0).contains(&value), "{value}");
        }
    }
}
