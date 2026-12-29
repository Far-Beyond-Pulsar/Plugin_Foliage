//! Where the gusts of the level's wind are.
//!
//! The game reckons how far they have gone, so what it blows about moves with
//! the gust in the grass ([`pulsar_air::air`]). It tells the renderer when the
//! wind changes and from time to time ([`TOLD_EVERY`]); in between the frame's
//! clock carries them on.

use glam::DVec3;
use pulsar_air::Wind;
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SystemContext;

/// Seconds between two words on where the gusts are.
const TOLD_EVERY: f64 = 10.0;

/// The level's wind as it blows, on its component's instance. Never saved.
#[derive(Clone, Debug, Default)]
pub struct WindBlows {
    /// How far the gusts have gone, m.
    carried: DVec3,
    /// The last word: which it was and of what wind.
    epoch: u32,
    told: Option<Wind>,
    since_word: f64,
}

/// What the renderer is told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Word {
    pub wind: Wind,
    pub carried: DVec3,
    pub epoch: u32,
}

impl WindBlows {
    /// `seconds` later. The word on it, when there is one.
    fn go_on(&mut self, wind: Wind, seconds: f64) -> Option<Word> {
        // They went as fast as the wind there was.
        let went = self.told.unwrap_or(wind).travel();
        self.carried += went.as_dvec3() * seconds;
        self.since_word += seconds;
        if self.told == Some(wind) && self.since_word < TOLD_EVERY {
            return None;
        }
        self.told = Some(wind);
        self.since_word = 0.0;
        self.epoch = self.epoch % 1_000_000 + 1;
        Some(Word {
            wind,
            carried: self.carried,
            epoch: self.epoch,
        })
    }
}

/// How far the gusts of the level's wind have gone (`pulsar_air`), m.
pub fn carried(world: &World) -> DVec3 {
    crate::blowing_instance(world)
        .and_then(|instance| world.get::<WindBlows>(instance))
        .map_or(DVec3::ZERO, |blows| blows.carried)
}

/// Carries the gusts on, in the editor too: there grass shows the wind that is
/// being set.
pub fn step(ctx: &mut SystemContext<'_>) {
    let world = &mut *ctx.world;
    let blowing = crate::blowing_instance(world);
    let stilled: Vec<Entity> = world
        .query::<&WindBlows>()
        .map(|(instance, _)| instance)
        .filter(|instance| Some(*instance) != blowing)
        .collect();
    for instance in stilled {
        world.remove::<WindBlows>(instance);
        tell(world, instance, None);
    }
    let (Some(instance), Some(wind)) = (blowing, crate::blowing(world)) else {
        return;
    };
    if world.get::<WindBlows>(instance).is_none() {
        world.insert(instance, WindBlows::default());
    }
    let word = world
        .get_mut::<WindBlows>(instance)
        .and_then(|mut blows| blows.go_on(wind, f64::from(ctx.delta_seconds)));
    if word.is_some() {
        tell(world, instance, word);
    }
}

#[cfg(feature = "gpu")]
fn tell(world: &mut World, instance: Entity, word: Option<Word>) {
    world.insert(instance, crate::LevelWindSource::of(word));
}

/// A server draws nothing.
#[cfg(not(feature = "gpu"))]
fn tell(_: &mut World, _: Entity, _: Option<Word>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn wind(speed: f32) -> Wind {
        Wind {
            velocity: Vec3::X * speed,
            gust_amplitude: 0.6,
            gust_frequency: 0.25,
            gust_size: 20.0,
        }
    }

    #[test]
    fn the_renderer_is_told_at_once_and_then_now_and_then() {
        let mut blows = WindBlows::default();
        let first = blows.go_on(wind(2.0), 0.0).expect("the first word");
        assert_eq!((first.epoch, first.carried), (1, DVec3::ZERO));
        for _ in 0..39 {
            assert_eq!(blows.go_on(wind(2.0), 0.25), None);
        }
        let next = blows.go_on(wind(2.0), 0.25).expect("ten seconds later");
        // A quarter of 20 m a second.
        assert_eq!((next.epoch, next.carried), (2, DVec3::X * 50.0));
    }

    #[test]
    fn a_wind_that_changes_takes_its_gusts_on_from_where_they_are() {
        let mut blows = WindBlows::default();
        blows.go_on(wind(2.0), 0.0);
        blows.go_on(wind(2.0), 4.0);
        let mut other = wind(2.0);
        other.gust_frequency = 1.0;
        let word = blows.go_on(other, 1.0).expect("it changed");
        assert_eq!(word.carried, DVec3::X * 25.0);
        assert_eq!(blows.go_on(other, 1.0), None);
        assert_eq!(blows.carried, DVec3::X * 45.0);
    }
}
