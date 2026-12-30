//! Plants placed along a path (the editor passes a spline's points): the brush's ground, rules
//! and undo step, with the places given instead of drawn.

use super::*;

/// Where along a path a plant is wanted, in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathPoint {
    pub at: DVec3,
    /// The way the path goes there; zero when it has none.
    pub direction: DVec3,
}

/// Sideways from the path, over the ground.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PathOffset {
    /// Metres to the right of the direction of travel (negative: left).
    pub side: f32,
    /// Each plant stands up to this far either side of that.
    pub jitter: f32,
}

/// Puts one plant at each of `points`, taken at random from `plants`, on the ground under it.
/// A mesh whose rule turns plants at random is turned at random; any other faces along the path.
/// The plants join the stroke in progress, which [`take_paint_stroke`] gives as one undo step.
/// Says how many were placed: none where there is no ground, or no volume has a type for
/// the meshes.
pub fn plant_along(
    world: &mut World,
    points: &[PathPoint],
    plants: &[BrushPlant],
    offset: PathOffset,
) -> usize {
    let meshes: Vec<&str> = plants.iter().map(|plant| plant.mesh.as_str()).collect();
    let Some((entity, into_world)) = target(world, &meshes) else {
        return 0;
    };
    let Some(volume) = world.get::<FoliageVolume>(entity) else {
        return 0;
    };
    let usable: Vec<(u16, &BrushPlant)> = plants
        .iter()
        .filter_map(|plant| Some((kind_of(volume, &plant.mesh)?, plant)))
        .collect();
    let proposed = propose_along(
        points,
        &usable,
        offset,
        into_world,
        SEED.fetch_add(1, Ordering::Relaxed),
    );
    let surfaces = Surfaces::collect(world, &|entity| {
        !enabled_components_of::<FoliageVolume>(world, entity).is_empty()
    });
    let mut placed = settle(world, surfaces, into_world, PROBE_HEIGHT, proposed);
    let Some(mut volume) = world.get_mut::<FoliageVolume>(entity) else {
        return 0;
    };
    placed.retain(|plant| volume.holds(plant.position[0] as f32, plant.position[2] as f32));
    let added = volume.add_plants(placed);
    let count = added.len() as usize;
    if count > 0 {
        with_pending(|pending| pending.added.push((entity, added)));
        PAINTED.store(true, Ordering::Relaxed);
    }
    count
}

fn propose_along<'a>(
    points: &[PathPoint],
    usable: &[(u16, &'a BrushPlant)],
    offset: PathOffset,
    into_world: DMat4,
    seed: u64,
) -> Vec<Proposed<'a>> {
    if usable.is_empty() {
        return Vec::new();
    }
    let into = into_world.inverse();
    points
        .iter()
        .take(MAX_SAMPLE_PLANTS as usize)
        .enumerate()
        .map(|(i, point)| {
            let bits = mix(seed, i as u64, 0);
            let (kind, plant) = usable[(bits >> 24) as usize % usable.len()];
            let right = point
                .direction
                .cross(DVec3::Y)
                .try_normalize()
                .unwrap_or(DVec3::X);
            let lateral = offset.side + offset.jitter * (2.0 * unit(bits) - 1.0);
            let at = into.transform_point3(point.at + right * f64::from(lateral));
            let bits = mix(bits, 1, 2);
            let yaw = if plant.random_yaw {
                random_yaw(plant, bits)
            } else {
                heading(into.transform_vector3(point.direction))
            };
            Proposed {
                at: at.as_vec3(),
                kind,
                plant,
                yaw,
                bits,
            }
        })
        .collect()
}

/// The turn about the vertical that faces -Z along `direction`; none for straight up or down.
fn heading(direction: DVec3) -> f32 {
    if direction.x == 0.0 && direction.z == 0.0 {
        0.0
    } else {
        (-direction.x).atan2(-direction.z) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plant(mesh: &str, random_yaw: bool) -> BrushPlant {
        BrushPlant {
            mesh: mesh.into(),
            per_square_metre: 1.0,
            scale: (1.0, 1.0),
            random_yaw,
            align_to_normal: false,
            ground_offset: 0.0,
        }
    }

    #[test]
    fn plants_stand_to_the_side_of_the_path_and_face_along_it() {
        let post = plant("post.mesh", false);
        let points = [PathPoint {
            at: DVec3::new(10.0, 2.0, 0.0),
            direction: DVec3::X,
        }];
        let offset = PathOffset {
            side: 3.0,
            jitter: 0.0,
        };
        let out = propose_along(&points, &[(0, &post)], offset, DMat4::IDENTITY, 1);
        // Right of +X is +Z.
        assert!(
            out[0].at.abs_diff_eq(Vec3::new(10.0, 2.0, 3.0), 1e-5),
            "{}",
            out[0].at
        );
        assert!((out[0].yaw + PI / 2.0).abs() < 1e-5, "{}", out[0].yaw);
    }

    #[test]
    fn jitter_stays_within_its_bound_and_no_meshes_place_nothing() {
        let rock = plant("rock.mesh", true);
        let points = vec![
            PathPoint {
                at: DVec3::ZERO,
                direction: DVec3::NEG_Z,
            };
            64
        ];
        let offset = PathOffset {
            side: 1.0,
            jitter: 0.5,
        };
        let out = propose_along(&points, &[(0, &rock)], offset, DMat4::IDENTITY, 7);
        assert_eq!(out.len(), 64);
        assert!(out.iter().all(|p| (0.5..=1.5).contains(&p.at.x)));
        assert!(propose_along(&points, &[], offset, DMat4::IDENTITY, 7).is_empty());
    }
}
