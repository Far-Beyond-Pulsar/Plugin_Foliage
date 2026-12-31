//! The Problems panel's finding for a foliage volume that is not where its plants are drawn.
//!
//! Painted and stored plants are drawn in world space: the draw passes apply no transform of the
//! volume (`stored_cull.wgsl`), while the brush and clicks on plants take the plants to be in the
//! volume's own space. So a volume that is moved, turned or scaled, itself or by a folder or frame
//! above it, leaves its plants behind, and the tools miss them.

use std::sync::atomic::{AtomicU32, Ordering};

use glam::DMat4;
use pulsar_findings::{Category, Finding, Location, Severity};
use pulsar_scene_model::attachments::ComponentOwner;
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scene_model::shown::is_shown;
use pulsar_scene_model::{Name, StableId};
use pulsar_scenedb::World;

use crate::stored::{FoliageVolume, StoredLayerKey};

/// How far from the identity a volume's world matrix may be and still count as unmoved: the
/// rounding of a turn made and taken back.
const UNMOVED: f64 = 1e-4;

/// An object whose foliage volume is moved: what the finding is made of.
#[derive(Clone, PartialEq, Eq)]
struct Moved {
    id: String,
    name: String,
}

/// One host's findings about moved volumes.
pub(crate) struct MovedVolumes {
    source: String,
    published: Vec<Moved>,
}

impl Default for MovedVolumes {
    fn default() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            source: format!(
                "Moved foliage volumes#{}",
                NEXT.fetch_add(1, Ordering::Relaxed)
            ),
            published: Vec::new(),
        }
    }
}

impl Drop for MovedVolumes {
    fn drop(&mut self) {
        pulsar_findings::publish(&self.source, Vec::new());
    }
}

impl MovedVolumes {
    /// Looks at every volume (a level holds few) and publishes when the moved ones change.
    pub(crate) fn update(&mut self, world: &World) {
        let moved = Self::moved(world);
        if moved != self.published {
            pulsar_findings::publish(&self.source, moved.iter().map(finding).collect());
            self.published = moved;
        }
    }

    fn moved(world: &World) -> Vec<Moved> {
        let mut found: Vec<Moved> = Vec::new();
        for (entity, layer) in world.query::<&FoliageVolume>() {
            // A volume with no bound file has no stored plants to leave behind.
            if !layer.enabled || layer.key == StoredLayerKey::default() {
                continue;
            }
            let owner = world.get::<ComponentOwner>(entity);
            let object = owner.map_or(entity, ComponentOwner::entity);
            if owner.is_some_and(|owner| !owner.is_enabled()) || !is_shown(world, object) {
                continue;
            }
            let Some(matrix) = world_matrix_of(world, object) else {
                continue;
            };
            if matrix.abs_diff_eq(DMat4::IDENTITY, UNMOVED) {
                continue;
            }
            let Some(id) = world.get::<StableId>(object).map(|id| id.0.clone()) else {
                continue;
            };
            if found.iter().any(|moved| moved.id == id) {
                continue;
            }
            let name = world
                .get::<Name>(object)
                .map_or_else(|| id.clone(), |name| name.0.clone());
            found.push(Moved { id, name });
        }
        found
    }
}

fn finding(moved: &Moved) -> Finding {
    let name = &moved.name;
    Finding::new(
        format!("moved-foliage:{}", moved.id),
        Category::Project,
        Severity::Warning,
        format!("Painted plants do not move with foliage volume {name}"),
    )
    .detail(
        "The volume, or a folder or frame above it, is moved, turned or scaled. Painted and stored plants are \
         drawn at fixed places in the world, so they stay where they were, the brush paints away from the \
         pointer, and clicks miss plants. Set Position and Rotation to 0 and Scale to 1 on the volume's object \
         and on everything above it. Plants painted while it was moved stay where they are drawn: erase them \
         and paint again."
            .to_owned(),
    )
    .subject(name.clone())
    .location(Location::Object {
        id: moved.id.clone(),
    })
}

#[cfg(test)]
mod tests {
    use pulsar_scene_model::frames::set_rigid_frame;
    use pulsar_scene_model::hierarchy_transform::set_world_transform;
    use pulsar_scene_model::world_ext::SceneWorldExt;
    use pulsar_scene_model::{Parent, SpawnObject, TransformValue};
    use pulsar_scenedb::Entity;

    use super::*;

    /// A folder holding an object with a volume that has a bound file.
    fn level() -> (World, Entity, Entity) {
        let mut world = World::new();
        let folder = world.spawn_object(SpawnObject::new("folder")).unwrap();
        let meadow = world.spawn_object(SpawnObject::new("meadow")).unwrap();
        world.insert(meadow, Parent(folder));
        world.insert(
            meadow,
            FoliageVolume {
                enabled: true,
                key: StoredLayerKey(1),
                ..Default::default()
            },
        );
        (world, folder, meadow)
    }

    fn at(position: [f64; 3]) -> TransformValue {
        TransformValue {
            position,
            ..TransformValue::default()
        }
    }

    fn keys(world: &World) -> Vec<String> {
        MovedVolumes::moved(world)
            .iter()
            .map(|moved| finding(moved).key)
            .collect()
    }

    #[test]
    fn a_volume_at_the_origin_is_not_reported() {
        let (world, ..) = level();
        assert!(keys(&world).is_empty());
    }

    #[test]
    fn moving_turning_or_scaling_the_volume_is_reported() {
        for pose in [
            at([4.0, 0.0, 0.0]),
            TransformValue {
                rotation: [0.0, 90.0, 0.0],
                ..TransformValue::default()
            },
            TransformValue {
                scale: [2.0, 2.0, 2.0],
                ..TransformValue::default()
            },
        ] {
            let (world, _, meadow) = level();
            set_world_transform(&world, meadow, pose);
            assert_eq!(keys(&world).len(), 1, "{pose:?}");
        }
    }

    #[test]
    fn a_moved_folder_or_frame_above_the_volume_is_reported() {
        for rigid in [false, true] {
            let (mut world, folder, _) = level();
            set_world_transform(&world, folder, at([0.0, 3.0, 0.0]));
            if rigid {
                set_rigid_frame(&mut world, folder, true).expect("a free frame slot");
            }
            assert_eq!(keys(&world).len(), 1, "rigid frame: {rigid}");
        }
    }

    #[test]
    fn a_volume_with_no_stored_plants_is_not_reported() {
        let (mut world, _, meadow) = level();
        set_world_transform(&world, meadow, at([4.0, 0.0, 0.0]));
        world.get_mut::<FoliageVolume>(meadow).unwrap().key = StoredLayerKey::default();
        assert!(keys(&world).is_empty());
    }

    #[test]
    fn the_finding_clears_when_the_volume_is_put_back() {
        let (world, _, meadow) = level();
        let mut volumes = MovedVolumes::default();
        set_world_transform(&world, meadow, at([4.0, 0.0, 0.0]));
        volumes.update(&world);
        assert_eq!(volumes.published.len(), 1);
        set_world_transform(&world, meadow, TransformValue::default());
        volumes.update(&world);
        assert!(volumes.published.is_empty());
    }
}
