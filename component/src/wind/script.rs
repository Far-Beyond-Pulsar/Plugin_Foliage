//! The level's wind as scripts see it, beside its properties: setting it, a
//! gust on top of it, and what blows at a place.

use glam::{DVec3, Vec3};
use pulsar_scenedb::{Entity, World, component_methods};

use crate::WindComponent;

/// A gust a script asked for, on the wind's instance. Never saved.
#[derive(Clone, Copy, Debug)]
pub struct Squall {
    /// What it adds at its strongest, m/s.
    speed: f32,
    seconds: f32,
    passed: f32,
}

impl Squall {
    /// What it adds now, m/s: it rises and falls away.
    pub(crate) fn adds(&self) -> f32 {
        let share = (self.passed / self.seconds).clamp(0.0, 1.0);
        self.speed * (std::f32::consts::PI * share).sin().max(0.0)
    }

    /// `seconds` later. Whether it is over.
    fn go_on(&mut self, seconds: f32) -> bool {
        self.passed += seconds.max(0.0);
        self.passed >= self.seconds
    }
}

/// `seconds` later for the gust on `instance`.
pub(crate) fn go_on(world: &mut World, instance: Entity, seconds: f32) {
    let Some(mut squall) = world.get::<Squall>(instance).map(|squall| *squall) else {
        return;
    };
    if squall.go_on(seconds) {
        world.remove::<Squall>(instance);
    } else {
        world.insert(instance, squall);
    }
}

#[component_methods]
impl WindComponent {
    /// Sets the wind to blow toward `direction` at `speed` metres a second. It
    /// no longer follows the weather.
    #[world_method(category = "Wind")]
    fn set_wind(
        world: &mut World,
        entity: Entity,
        direction: Vec3,
        speed: f32,
    ) -> Result<(), String> {
        let mut wind = world
            .get_mut::<WindComponent>(entity)
            .ok_or("WindComponent is missing")?;
        wind.follows_weather = false;
        wind.weathers = None;
        wind.direction = direction.to_array();
        wind.speed = speed.max(0.0);
        Ok(())
    }

    /// One gust over the whole level: the wind rises by up to `speed` metres a
    /// second and falls back over `seconds`. It takes the place of one under
    /// way.
    #[world_method(category = "Wind")]
    fn gust(world: &mut World, entity: Entity, speed: f32, seconds: f32) -> Result<(), String> {
        world
            .get::<WindComponent>(entity)
            .ok_or("WindComponent is missing")?;
        if !(seconds > 0.0) {
            return Err("a gust needs a time to blow for".into());
        }
        world.insert(
            entity,
            Squall {
                speed: speed.max(0.0),
                seconds,
                passed: 0.0,
            },
        );
        Ok(())
    }

    /// The wind at `point` with its gusts, m/s: nothing in a level without a
    /// wind.
    #[world_method(pure, category = "Wind")]
    fn wind_at(world: &World, _entity: Entity, point: Vec3) -> Result<Vec3, String> {
        let place: DVec3 = point.as_dvec3();
        Ok(pulsar_air::wind_at(world, place))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gust_rises_falls_and_ends() {
        let mut squall = Squall {
            speed: 10.0,
            seconds: 2.0,
            passed: 0.0,
        };
        assert_eq!(squall.adds(), 0.0);
        assert!(!squall.go_on(1.0));
        assert!((squall.adds() - 10.0).abs() < 1e-5);
        assert!(squall.go_on(1.0));
        assert!(squall.adds() < 1e-5);
    }
}
