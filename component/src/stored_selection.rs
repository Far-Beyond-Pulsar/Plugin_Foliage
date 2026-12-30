//! The selected plants as the editor's selection mask draws them
//! (`helio_foliage_api::STORED_SELECTED`): which plants, and one indirect draw of its whole mesh for
//! each type of each layer. Gathered again only when the scene changes or a mesh it waits on loads.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use engine_backend::scene::InstanceSelection;
use engine_backend::scene::pick::live_instance_selection;
use helio_foliage_api::StoredSelected;
use helio_mesh_api::{OwnedGeometryWant, OwnedGeometryWants};
use pulsar_scene_model::shown::is_shown;
use pulsar_scenedb::{Entity, World};

/// The most plants outlined at once: what a box select of a whole forest is cut to.
pub const MAX_OUTLINED_PLANTS: usize = 4096;

/// What the mask draws this frame.
#[derive(Default)]
pub struct Outlined {
    pub plants: Vec<StoredSelected>,
    /// `DrawIndexedIndirect` words: index count, instances, first index, base vertex, first instance.
    pub draws: Vec<[u32; 5]>,
    /// Moves when the lists change.
    pub generation: u64,
}

/// The gathered lists, shared with the publisher.
pub type SharedOutlined = Arc<Mutex<Outlined>>;

/// The host part's side: gathers the selection into [`SharedOutlined`].
#[derive(Default)]
pub struct SelectionGather {
    pub shared: SharedOutlined,
    /// The world revision last gathered at.
    seen: Option<u64>,
    /// The geometry wants read, and what each had resolved then.
    waited: Vec<(OwnedGeometryWant, u64)>,
}

impl SelectionGather {
    pub fn update(&mut self, world: &World) {
        let revision = world.revision();
        // A world with no change tracker reads revision 0: always gather.
        if revision != 0
            && self.seen == Some(revision)
            && self.waited.iter().all(|(want, at)| want.revision() == *at)
        {
            return;
        }
        self.seen = Some(revision);
        self.waited.clear();

        // By layer row and type: the plants of each, and the mesh they are drawn with.
        let mut groups: BTreeMap<(u32, u32), (Entity, Vec<StoredSelected>)> = BTreeMap::new();
        let mut left = MAX_OUTLINED_PLANTS;
        let objects: Vec<Entity> = world
            .query::<&InstanceSelection>()
            .map(|(object, _)| object)
            .collect();
        for object in objects {
            if left == 0 || !is_shown(world, object) {
                continue;
            }
            let Some(selection) = live_instance_selection(world, object) else {
                continue;
            };
            left -= crate::stored_instances::selected_plants(
                world,
                object,
                &selection.set,
                left,
                |layer, plant| {
                    groups
                        .entry((plant.layer, plant.kind))
                        .or_insert_with(|| (layer, Vec::new()))
                        .1
                        .push(plant);
                },
            );
        }

        let mut plants = Vec::new();
        let mut draws = Vec::new();
        for ((_, kind), (layer, group)) in groups {
            let Some(want) = world
                .get::<OwnedGeometryWants>(layer)
                .and_then(|wants| wants.0.get(kind as usize))
            else {
                continue;
            };
            self.waited.push((want.clone(), want.revision()));
            let Some(info) = want.info() else {
                continue;
            };
            draws.push([
                info.mesh.index_count,
                group.len() as u32,
                info.mesh.first_index,
                info.mesh.base_vertex as u32,
                plants.len() as u32,
            ]);
            plants.extend(group);
        }

        let mut out = self.shared.lock().unwrap_or_else(|p| p.into_inner());
        if out.plants != plants || out.draws != draws {
            out.plants = plants;
            out.draws = draws;
            out.generation += 1;
        }
    }
}
