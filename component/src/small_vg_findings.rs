//! The Problems panel's finding for a stored foliage layer that draws many small plants with
//! virtual geometry (Pulsar-Native#2232). The limits and their reasoning are in
//! [`helio_mesh_api::vg_cost`]; mesh objects of a level have their own check in the meshes' plugin.
//!
//! A plant counts while its type is small, the layer has Virtual Geometry on and the meshes' host
//! has the type's Clade resident (so it is drawn as virtual geometry, whatever the settings that
//! led there). A layer's plants are counted by type once a file, the first time it is needed; a
//! frame only compares which types are drawn that way.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use helio_mesh_api::OwnedGeometryWants;
use helio_mesh_api::vg_cost::{MANY_SMALL_INSTANCES, SMALL_MESH_COST, SMALL_MESH_RADIUS_M};
use pulsar_findings::{Category, Finding, Location, Severity};
use pulsar_scene_model::Name;
use pulsar_scene_model::attachments::ComponentOwner;
use pulsar_scene_model::shown::is_shown;
use pulsar_scenedb::{Entity, World};

use crate::stored::{StoredFoliageComponent, StoredLayerKey};

/// How many types the finding names.
const NAMED_TYPES: usize = 3;

/// A layer over the limit: what the finding is made of.
#[derive(Clone, PartialEq, Eq)]
struct Costly {
    file: String,
    /// The name of the object the layer is on.
    object: Option<String>,
    /// Small plants drawn as virtual geometry, by mesh, the most numerous first.
    meshes: Vec<(String, usize)>,
}

/// One host's findings about its stored layers.
pub(crate) struct SmallVgLayers {
    source: String,
    /// Each layer's plants by type, for the file it holds.
    counts: HashMap<Entity, (StoredLayerKey, Vec<usize>)>,
    published: Vec<Costly>,
    /// The world revision and resident plant Clades the findings were last made from.
    seen: Option<(u64, usize)>,
}

impl Default for SmallVgLayers {
    fn default() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        Self {
            source: format!(
                "Small virtual geometry foliage#{}",
                NEXT.fetch_add(1, Ordering::Relaxed)
            ),
            counts: HashMap::new(),
            published: Vec::new(),
            seen: None,
        }
    }
}

impl Drop for SmallVgLayers {
    fn drop(&mut self) {
        pulsar_findings::publish(&self.source, Vec::new());
    }
}

impl SmallVgLayers {
    pub(crate) fn update(&mut self, world: &World) {
        // A Clade becoming resident writes no world revision, so the resident ones are counted too.
        let resident = world
            .query::<&OwnedGeometryWants>()
            .map(|(_, wants)| wants.0.iter().filter(|want| want.plant_ready()).count())
            .sum();
        let now = (world.revision(), resident);
        // A world with no change tracker reads revision 0: always compare.
        if self.seen == Some(now) && now.0 != 0 {
            return;
        }
        self.seen = Some(now);
        let costly = self.costly(world);
        if costly != self.published {
            pulsar_findings::publish(&self.source, costly.iter().map(finding).collect());
            self.published = costly;
        }
    }

    fn costly(&mut self, world: &World) -> Vec<Costly> {
        let mut found = Vec::new();
        for (entity, layer) in world.query::<&StoredFoliageComponent>() {
            if !layer.virtual_geometry || !layer.enabled {
                continue;
            }
            let owner = world.get::<ComponentOwner>(entity);
            let object = owner.map_or(entity, ComponentOwner::entity);
            if owner.is_some_and(|owner| !owner.is_enabled()) || !is_shown(world, entity) {
                continue;
            }
            let Some(wants) = world.get::<OwnedGeometryWants>(entity) else {
                continue;
            };
            // The wants are one a type, in the types' order.
            let drawn: Vec<usize> = layer
                .types
                .iter()
                .zip(&wants.0)
                .enumerate()
                .filter(|(_, (kind, want))| {
                    kind.radius <= SMALL_MESH_RADIUS_M
                        && want.wants_composed()
                        && want.plant_ready()
                })
                .map(|(index, _)| index)
                .collect();
            if drawn.is_empty() {
                continue;
            }
            if self
                .counts
                .get(&entity)
                .is_none_or(|(key, _)| *key != layer.key)
            {
                let mut counts = vec![0; layer.types.len()];
                for plant in layer.instances.iter() {
                    if let Some(count) = counts.get_mut(usize::from(plant.kind)) {
                        *count += 1;
                    }
                }
                self.counts.insert(entity, (layer.key, counts));
            }
            let counts = &self.counts[&entity].1;
            let mut meshes: Vec<(String, usize)> = drawn
                .into_iter()
                .filter(|&index| counts[index] > 0)
                .map(|index| (layer.types[index].mesh.clone(), counts[index]))
                .collect();
            if meshes.iter().map(|(_, count)| count).sum::<usize>() < MANY_SMALL_INSTANCES {
                continue;
            }
            meshes.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
            found.push(Costly {
                file: layer.file.clone(),
                object: world.get::<Name>(object).map(|name| name.0.clone()),
                meshes,
            });
        }
        found
    }
}

fn file_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map_or_else(|| path.to_owned(), |n| n.to_string_lossy().into_owned())
}

fn finding(layer: &Costly) -> Finding {
    let total: usize = layer.meshes.iter().map(|(_, count)| count).sum();
    let name = layer
        .object
        .clone()
        .unwrap_or_else(|| file_name(&layer.file));
    let named = layer
        .meshes
        .iter()
        .take(NAMED_TYPES)
        .map(|(mesh, count)| format!("{} ({count})", file_name(mesh)))
        .collect::<Vec<_>>()
        .join(", ");
    Finding::new(
        format!("small-vg:{}", layer.file),
        Category::Performance,
        Severity::Warning,
        format!("Foliage layer {name} draws small plants as virtual geometry"),
    )
    .detail(format!(
        "{SMALL_MESH_COST} The layer has {total} small plants drawn this way near the camera: {named}. Turn \
         Virtual Geometry off on the layer, so they draw as impostors at every distance (this changes how they \
         look from close up). If the layer also holds large plants that need it, move the small ones to a layer \
         of their own."
    ))
    .subject(name)
    .metric(format!("{total} plants"))
    .location(Location::Asset(PathBuf::from(&layer.file)))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use helio_foliage_api::{StoredInstance, StoredType};
    use helio_mesh_api::OwnedGeometryWant;

    /// A layer of `count` plants of one type of radius `radius`, its Clade resident.
    fn layer(world: &mut World, radius: f32, count: usize, virtual_geometry: bool) -> Entity {
        let entity = world.spawn();
        let plant = StoredInstance {
            x: 0,
            z: 0,
            y: 0,
            yaw: 0,
            tilt: [0; 2],
            scale: 1,
            kind: 0,
            variant: 0,
        };
        world.insert(
            entity,
            StoredFoliageComponent {
                file: "assets/meadow.foliage".into(),
                enabled: true,
                virtual_geometry,
                key: StoredLayerKey(1),
                types: Arc::new(vec![StoredType {
                    mesh: "assets/grass.mesh".into(),
                    materials: String::new(),
                    radius,
                    height: radius,
                }]),
                instances: Arc::from(vec![plant; count]),
                ..Default::default()
            },
        );
        let want = OwnedGeometryWant::composed("assets/grass.mesh", "");
        want.set_plant_ready(true);
        world.insert(entity, OwnedGeometryWants(vec![want]));
        entity
    }

    fn found(world: &World) -> Vec<Finding> {
        SmallVgLayers::default()
            .costly(world)
            .iter()
            .map(finding)
            .collect()
    }

    #[test]
    fn a_layer_of_many_small_virtual_geometry_plants_is_reported() {
        let mut world = World::new();
        let entity = layer(&mut world, 0.4, MANY_SMALL_INSTANCES, true);
        world.insert(entity, Name("Meadow".into()));
        let found = found(&world);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].key, "small-vg:assets/meadow.foliage");
        assert_eq!(found[0].subject.as_deref(), Some("Meadow"));
    }

    #[test]
    fn few_plants_large_plants_and_impostor_layers_are_left_alone() {
        for (radius, count, virtual_geometry) in [
            (0.4, MANY_SMALL_INSTANCES - 1, true),
            (SMALL_MESH_RADIUS_M * 2.0, MANY_SMALL_INSTANCES, true),
            (0.4, MANY_SMALL_INSTANCES, false),
        ] {
            let mut world = World::new();
            layer(&mut world, radius, count, virtual_geometry);
            assert!(
                found(&world).is_empty(),
                "{radius} m, {count}, {virtual_geometry}"
            );
        }
    }

    #[test]
    fn the_finding_clears_when_the_layer_is_switched_off_virtual_geometry() {
        let mut world = World::new();
        let entity = layer(&mut world, 0.4, MANY_SMALL_INSTANCES, true);
        let mut layers = SmallVgLayers::default();
        layers.update(&world);
        assert_eq!(layers.published.len(), 1);
        world
            .get_mut::<StoredFoliageComponent>(entity)
            .unwrap()
            .virtual_geometry = false;
        layers.update(&world);
        assert!(layers.published.is_empty());
    }
}
