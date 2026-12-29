//! A stored layer's plants for the ray-traced scene (`helio_mesh_api::RayPlants`): a group a cell, each plant
//! placed as the drawers place it, its kind's look the atlas the layer already wants for its impostors. The
//! layer's own records are what is read, when the ray scene asks for a cell; nothing is kept beside them but
//! how many plants each cell offers.
//!
//! Ground cover is not offered: grass, moss and flowers are part of the ground's own surface to a ray, as they
//! are to the canopy ([`crate::canopy::canopy_share`]), and there are more of them than of everything else.
//!
//! A kind with a draw distance (`FoliageVolume::draw_distances`) leaves the traced scene where it leaves the
//! picture: the kinds that end alike are groups of their own, offered while more than half of their plants
//! are drawn at the cell's distance.

use std::sync::{Arc, OnceLock};

use helio_foliage_api::{StoredCell, StoredInstance, StoredType, placed_instance, share_drawn};
use helio_mesh_api::{ImpostorWant, RayPlant, RayPlantGroup, RayPlantSource};

use crate::canopy::KindsEnding;

/// A layer's plants, as the ray scene asks for them.
pub struct StoredRayPlants {
    cells: Arc<[StoredCell]>,
    plants: Arc<[StoredInstance]>,
    types: Vec<StoredType>,
    kinds: Vec<ImpostorWant>,
    /// Where each type's plants end (`helio_foliage_api::pack_draw_ends`), and the distinct ends of them.
    ends: Vec<u32>,
    parts: Vec<u32>,
    /// Plants a cell offers, a part after another; counted when first asked for.
    counts: OnceLock<Vec<u32>>,
    /// The widest type's radius over its height, at least a half (`StoredCell::margin`).
    spread: f32,
}

impl StoredRayPlants {
    /// The plants of a layer whose types are `types`, wanted as `kinds` (one a type) and drawn up to `ends`
    /// (a type past the slice's end: at any distance).
    pub fn new(
        cells: Arc<[StoredCell]>,
        plants: Arc<[StoredInstance]>,
        types: &[StoredType],
        ends: &[u32],
        kinds: Vec<ImpostorWant>,
    ) -> Self {
        let mut ends = ends.to_vec();
        ends.resize(types.len(), 0);
        let mut parts = ends.clone();
        parts.sort_unstable();
        parts.dedup();
        let wide = types.iter().filter(|kind| kind.height > 0.0);
        let spread = wide
            .map(|kind| kind.radius / kind.height)
            .fold(0.5, f32::max);
        Self {
            cells,
            plants,
            types: types.to_vec(),
            kinds,
            ends,
            parts,
            counts: OnceLock::new(),
            spread,
        }
    }

    /// Whether `plant` is one of part `part`'s, and more than ground cover.
    fn offers(&self, part: usize, plant: &StoredInstance) -> bool {
        let kinds = KindsEnding {
            types: &self.types,
            ends: &self.ends,
            at: self.parts[part],
        };
        kinds.share(plant).is_some_and(|share| share > 0.0)
    }

    fn counts(&self) -> &[u32] {
        self.counts.get_or_init(|| {
            (0..self.parts.len())
                .flat_map(|part| self.cells.iter().map(move |cell| (part, cell)))
                .map(|(part, cell)| {
                    let offered = cell.records(&self.plants);
                    offered.filter(|plant| self.offers(part, plant)).count() as u32
                })
                .collect()
        })
    }

    /// The group of cell `id % cells` for part `id / cells`: its plants count from its lowest base at the
    /// middle of its footprint.
    fn group(&self, id: u32, count: u32) -> RayPlantGroup {
        let cell = &self.cells[id as usize % self.cells.len()];
        let edge = f64::from(cell.edge);
        let [east, north] = cell.coord.map(|c| (f64::from(c) + 0.5) * edge);
        let margin = cell.margin(self.spread);
        let half = cell.edge * 0.5 + margin;
        let height = (cell.top_y.max(cell.max_y) - cell.min_y) * 0.5;
        RayPlantGroup {
            id,
            origin: [east, f64::from(cell.min_y), north],
            center: [east, f64::from(cell.min_y + height), north],
            half_extents: [half, height + margin, half],
            count,
        }
    }
}

impl RayPlantSource for StoredRayPlants {
    fn kinds(&self) -> &[ImpostorWant] {
        &self.kinds
    }

    fn groups_near(&self, eye: [f64; 3], radius: f32, out: &mut Vec<RayPlantGroup>) {
        let reach = f64::from(radius) * f64::from(radius);
        let offered = self
            .counts()
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0);
        out.extend(
            offered
                .map(|(id, count)| {
                    (
                        self.parts[id / self.cells.len()],
                        self.group(id as u32, *count),
                    )
                })
                .filter(|(ends, group)| {
                    let away = group.distance_squared(eye);
                    away <= reach && share_drawn(*ends, away.sqrt() as f32) > 0.5
                })
                .map(|(_, group)| group),
        );
    }

    fn plants_of(&self, id: u32, out: &mut Vec<RayPlant>) {
        let id = id as usize;
        if id >= self.cells.len() * self.parts.len() {
            return;
        }
        let cell = &self.cells[id % self.cells.len()];
        let origin = self.group(id as u32, 0).origin;
        let part = id / self.cells.len();
        out.extend(
            cell.records(&self.plants)
                .enumerate()
                .filter(|(_, record)| self.offers(part, record))
                .filter_map(|(nth, _)| {
                    let placed = placed_instance(cell, &self.plants, nth as u32)?;
                    Some(RayPlant {
                        position: std::array::from_fn(|axis| {
                            (placed.position[axis] - origin[axis]) as f32
                        }),
                        axes: placed.axes,
                        kind: u32::from(placed.kind),
                    })
                }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{DVec3, Mat3, Quat, Vec3};
    use helio_foliage_api::{PlacedInstance, StoredFoliage, pack_draw_ends};

    /// A layer of trees (kind 0), bushes (1) and grass (2), its bushes ending at `ends`.
    fn layer(plants: Vec<PlacedInstance>, ends: u32) -> StoredRayPlants {
        let kind = |radius, height| StoredType {
            radius,
            height,
            ..Default::default()
        };
        let types = vec![kind(5.0, 20.0), kind(2.0, 3.0), kind(0.3, 0.4)];
        let file = StoredFoliage::build(128.0, types.clone(), plants);
        let kinds =
            ["tree.mesh", "bush.mesh", "grass.mesh"].map(|mesh| ImpostorWant::new(mesh, ""));
        StoredRayPlants::new(
            file.cells.into(),
            file.instances.into(),
            &types,
            &[0, ends, ends],
            kinds.into(),
        )
    }

    fn near(layer: &StoredRayPlants, eye: [f64; 3], radius: f32) -> Vec<RayPlantGroup> {
        let mut found = Vec::new();
        layer.groups_near(eye, radius, &mut found);
        found
    }

    fn plants_of(layer: &StoredRayPlants, group: &RayPlantGroup) -> Vec<RayPlant> {
        let mut plants = Vec::new();
        layer.plants_of(group.id, &mut plants);
        plants
    }

    #[test]
    fn the_cells_in_range_are_groups_without_their_ground_cover() {
        let at = |x: f64, kind| PlacedInstance::upright(kind, [x, 100.0, 64.0], 0.0, 1.0);
        let layer = layer(
            vec![
                at(10.0, 0),
                at(20.0, 2),
                at(30.0, 1),
                at(1300.0, 0),
                at(700.0, 2),
            ],
            0,
        );
        let eye = [64.0, 110.0, 64.0];
        assert_eq!(
            near(&layer, eye, 1.0)
                .iter()
                .map(|g| g.count)
                .collect::<Vec<_>>(),
            [2],
            "the eye is in the first"
        );
        let all = near(&layer, eye, 5000.0);
        assert_eq!(all.len(), 2, "a cell of grass alone is none");
        let far = all.iter().find(|g| g.count == 1).unwrap();
        let away = far.distance_squared(eye).sqrt() as f32;
        assert!(away < 1280.0 - 64.0, "its crowns reach over its edge");
        assert_eq!(
            (
                near(&layer, eye, away - 0.5).len(),
                near(&layer, eye, away + 0.5).len()
            ),
            (1, 2)
        );
        let kinds: Vec<_> = plants_of(&layer, &near(&layer, eye, 1.0)[0])
            .iter()
            .map(|p| p.kind)
            .collect();
        assert_eq!(kinds, [0, 1]);
        let mut none = Vec::new();
        layer.plants_of(99, &mut none);
        assert!(none.is_empty(), "no such cell");
    }

    /// Upright, leaning and hanging plants (three forms of record) stand where and as they were placed.
    #[test]
    fn a_plant_stands_where_and_as_its_record_says() {
        let placed = [
            PlacedInstance::upright(0, [3.0, 100.0, 5.0], 90.0, 1.5),
            PlacedInstance::new(
                1,
                [40.0, 104.0, 9.0],
                Quat::from_rotation_x(0.3),
                Vec3::splat(2.0),
            ),
            PlacedInstance::new(
                0,
                [90.0, 130.0, 77.0],
                Quat::from_rotation_x(3.0),
                Vec3::new(1.0, 2.0, 0.5),
            ),
        ];
        let layer = layer(placed.to_vec(), 0);
        let mut found = Vec::new();
        for group in near(&layer, [64.0, 110.0, 64.0], 500.0) {
            for plant in plants_of(&layer, &group) {
                found.push((
                    DVec3::from_array(group.origin) + Vec3::from_array(plant.position).as_dvec3(),
                    plant,
                ));
            }
        }
        assert_eq!(found.len(), 3);
        for plant in &placed {
            let nearest = |(at, _): &&(DVec3, RayPlant)| {
                at.distance(DVec3::from_array(plant.position)) < 0.02
            };
            let (_, ray) = found.iter().find(nearest).expect("it is offered");
            assert_eq!(ray.kind, u32::from(plant.kind));
            let turned = Mat3::from_cols_array_2d(&ray.axes);
            assert!(
                turned.abs_diff_eq(plant.matrix(), 0.02),
                "{turned} is not {}",
                plant.matrix()
            );
        }
    }

    /// A kind with a draw distance is a group of its own, there as far as half of its plants are drawn.
    #[test]
    fn a_kind_leaves_where_it_leaves_the_picture() {
        let at = |x: f64, kind| PlacedInstance::upright(kind, [x, 0.0, 64.0], 0.0, 1.0);
        let layer = layer(
            vec![at(10.0, 0), at(30.0, 1), at(50.0, 1)],
            pack_draw_ends(100.0, 300.0),
        );
        let kinds_at = |up: f64| {
            let groups = near(&layer, [64.0, up, 64.0], 5000.0);
            groups
                .iter()
                .map(|g| {
                    plants_of(&layer, g)
                        .iter()
                        .map(|p| p.kind)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(kinds_at(10.0), [vec![0], vec![1, 1]]);
        assert_eq!(kinds_at(400.0), [vec![0]]);
    }
}
