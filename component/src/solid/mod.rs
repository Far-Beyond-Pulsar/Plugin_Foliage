//! What of a volume's stored plants is solid: trees, rocks and whatever else
//! has a thick part in its mesh.
//!
//! ```text
//! file bound -> off the frame, each kind's mesh is read once  (`shape`)
//!            -> the volume is a `pulsar_solids` source       (`source`)
//! physics    -> asks for the blocks round what moves, and lines
//! NPCs       -> ask for what stands on the ground
//! ```
//!
//! No plant is an object or has a collider of its own, and the foliage plugin
//! knows no physics: it says what is solid, as a voxel terrain does.

mod shape;
mod source;

pub use shape::{PlantShape, Tube};
pub use source::VolumeSolids;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use engine_backend::scene::asset_geometry::{asset_geometry, asset_geometry_version};
use pulsar_scenedb::{Entity, World};
use pulsar_solids::PlacedSource;

use crate::FoliageVolume;
use crate::stored::StoredLayerKey;
use source::{Layer, Shape};

/// A volume of the scene and what its solid plants were made from.
struct Known {
    key: StoredLayerKey,
    /// Which of its kinds may be solid.
    allowed: Vec<bool>,
    solids: Arc<VolumeSolids>,
}

/// The solid plants of a scene's volumes.
#[derive(Default)]
struct SceneSolids(Mutex<HashMap<Entity, Known>>);

/// Adds the scene's volumes that have something solid
/// (`pulsar_solids::SolidsRegistration`). Asked every frame: a volume that is as
/// it was costs a comparison.
pub fn sources(world: &World, out: &mut Vec<PlacedSource>) {
    let volumes = world.query::<&FoliageVolume>().filter(|(entity, volume)| {
        volume.solid
            && volume.key != StoredLayerKey::default()
            && !volume.cells.is_empty()
            && world
                .get::<pulsar_scene_model::attachments::ComponentOwner>(*entity)
                .is_none_or(|owner| owner.is_enabled())
    });
    let mut volumes: Vec<_> = volumes.collect();
    let scene = world.extension::<SceneSolids>();
    let mut scene = scene.0.lock().unwrap_or_else(PoisonError::into_inner);
    scene.retain(|entity, _| volumes.iter().any(|(there, _)| there == entity));
    // The simulation takes them in this order, on every machine.
    volumes.sort_unstable_by_key(|(entity, _)| entity.index());
    for (entity, volume) in volumes {
        let is_allowed = |kind: &helio_foliage_api::StoredType| volume.is_solid(&kind.mesh);
        let is_as_it_was = scene.get(&entity).is_some_and(|known| {
            known.key == volume.key
                && known.allowed.len() == volume.types.len()
                && (known.allowed.iter().copied()).eq(volume.types.iter().map(is_allowed))
        });
        if !is_as_it_was {
            let allowed: Vec<bool> = volume.types.iter().map(is_allowed).collect();
            let solids = scene
                .get(&entity)
                .map_or_else(Arc::default, |known| known.solids.clone());
            read(volume, &allowed, &solids);
            let key = volume.key;
            scene.insert(
                entity,
                Known {
                    key,
                    allowed,
                    solids,
                },
            );
        }
        let solids = &scene[&entity].solids;
        if solids.may_be_solid() {
            out.push(PlacedSource {
                id: u64::from(entity.index()) << 32 | u64::from(entity.generation()),
                // Whoever hits a plant is told that the volume's object is there.
                of: world
                    .get::<pulsar_scene_model::attachments::ComponentOwner>(entity)
                    .map(|owner| pulsar_solids::Owner {
                        object: owner.entity(),
                        component: entity,
                    }),
                source: solids.clone(),
            });
        }
    }
}

/// Where someone asked what stands on the ground and its plants are not in
/// (`stored::stream`).
#[cfg(feature = "gpu")]
pub(crate) fn waiting(world: &World) -> Vec<pulsar_solids::Region> {
    let scene = world.extension::<SceneSolids>();
    let scene = scene.0.lock().unwrap_or_else(PoisonError::into_inner);
    let mut waiting = Vec::new();
    for known in scene.values() {
        known.solids.waiting(&mut waiting);
    }
    waiting
}

/// The solids of the volume `entity`, once [`sources`] has met it.
#[cfg(all(test, feature = "gpu"))]
pub(crate) fn solids_of(world: &World, entity: Entity) -> Option<Arc<VolumeSolids>> {
    let scene = world.extension::<SceneSolids>();
    let scene = scene.0.lock().unwrap_or_else(PoisonError::into_inner);
    scene.get(&entity).map(|known| known.solids.clone())
}

/// Has `solids` answer for the volume as it is now, once its meshes and its
/// plants were read in the background; until then it answers as before.
fn read(volume: &FoliageVolume, allowed: &[bool], solids: &Arc<VolumeSolids>) {
    let (cells, instances) = (volume.cells.clone(), volume.instances.clone());
    let types = volume.types.clone();
    let (allowed, solids) = (allowed.to_vec(), solids.clone());
    #[cfg(feature = "gpu")]
    let absent = volume.stream.as_ref().map(|file| file.absent(&cells));
    #[cfg(not(feature = "gpu"))]
    let absent = None;
    let asked = solids.ask();
    let job = helio_tasks::JobSpec::new("Read which plants are solid").owner("foliage");
    helio_tasks::submit(job, move |_| {
        let shapes = types.iter().zip(allowed).map(|(kind, is_allowed)| {
            // A mesh that cannot be worked out must not hold what waits for it.
            let read = std::panic::AssertUnwindSafe(|| shape_of(&kind.mesh));
            let shape = is_allowed.then(|| std::panic::catch_unwind(read));
            shape?.unwrap_or_else(|_| {
                let mesh = &kind.mesh;
                tracing::error!("what of the plant `{mesh}` is solid could not be worked out");
                None
            })
        });
        let shapes = shapes.collect();
        let layer = Layer::new(cells, instances, &types, shapes).lacking(absent);
        solids.show(asked, &Arc::new(layer));
    });
}

/// By path: which content of the file it is of, and what of it is solid.
type Shapes = HashMap<String, (u128, Shape)>;

/// The solid part of the mesh at `path`, kept for all volumes that have it.
fn shape_of(path: &str) -> Shape {
    static SHAPES: OnceLock<Mutex<Shapes>> = OnceLock::new();
    let shapes = || {
        let shapes = SHAPES.get_or_init(Mutex::default);
        shapes.lock().unwrap_or_else(PoisonError::into_inner)
    };
    // A mesh that was imported again is another one.
    let version = asset_geometry_version(path);
    if let Some((of, shape)) = shapes().get(path)
        && Some(*of) == version
    {
        return shape.clone();
    }
    let Some(geometry) = asset_geometry(path) else {
        tracing::warn!("the plant mesh `{path}` cannot be read: its plants are not solid");
        return None;
    };
    let shape = PlantShape::of(&geometry.vertices, &geometry.triangles).map(Arc::new);
    if let Some(version) = version {
        shapes().insert(path.to_owned(), (version, shape.clone()));
    }
    shape
}

#[cfg(test)]
mod tests;
