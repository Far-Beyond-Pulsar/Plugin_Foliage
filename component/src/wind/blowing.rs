//! Where the gusts of the level's wind are.
//!
//! The game reckons how far they have gone, so what it blows about moves with
//! the gust in the grass ([`pulsar_air::air`]). It tells the renderer when the
//! wind changes and from time to time ([`TOLD_EVERY`]); in between the frame's
//! clock carries them on. In a level that is edited the renderer is told of each
//! edit, and of the weather's wind as of one.

use std::time::Instant;

use engine_backend::scene::level_streaming::sources::streaming_sources;
use glam::DVec3;
use pulsar_air::Wind;
use pulsar_component_lifecycle::{ActorCx, ActorTable, WorldActor};
use pulsar_scenedb::{Entity, World};
use pulsar_world_registry::SystemContext;

use crate::WindComponent;

/// Seconds between two words on where the gusts are.
const TOLD_EVERY: f64 = 10.0;
/// Seconds between two looks at the weather. In that time its wind changes by
/// less than a gust, also where days pass in minutes.
const ASKED_EVERY: f64 = 1.0;
/// A wind that changed by less (m/s) is the same.
const SHOWS: f32 = 0.05;

/// The level's wind as it blows, on its component's instance. Never saved.
#[derive(Clone, Debug, Default)]
pub struct WindBlows {
    /// How far the gusts have gone, m.
    carried: DVec3,
    /// How far the wind has taken the air, m: what drifts is so far on.
    blown: DVec3,
    /// The last word: which it was and of what wind.
    epoch: u32,
    told: Option<Wind>,
    since_word: f64,
    /// Since the weather was asked for its wind. None before it was.
    since_asked: Option<f64>,
    /// When it was last edited, outside a game.
    edited: Option<Instant>,
}

/// What the renderer is told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Word {
    pub wind: Wind,
    pub carried: DVec3,
    pub blown: DVec3,
    pub epoch: u32,
}

impl WindBlows {
    /// `seconds` later. The word on it, when there is one.
    fn go_on(&mut self, wind: Wind, seconds: f64) -> Option<Word> {
        // They went as fast as the wind there was.
        let was = self.told.unwrap_or(wind);
        self.carried += was.travel().as_dvec3() * seconds;
        self.blown += was.velocity.as_dvec3() * seconds;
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
            blown: self.blown,
            epoch: self.epoch,
        })
    }
}

/// Gives the wind `instance` that of the weather where the game is seen from, if
/// it follows it, when it is time.
fn follow(world: &mut World, instance: Entity, seconds: f64) {
    let Some((follows, was)) = world
        .get::<WindComponent>(instance)
        .map(|wind| (wind.follows_weather, wind.weathers))
    else {
        return;
    };
    if let Some(mut blows) = world.get_mut::<WindBlows>(instance) {
        let since = blows.since_asked.map(|since| since + seconds);
        let is_time = since.is_none_or(|since| since >= ASKED_EVERY);
        blows.since_asked = Some(since.filter(|_| !is_time).unwrap_or(0.0));
        if !is_time && follows == was.is_some() {
            return;
        }
    }
    let weather = follows.then(|| {
        let seen_from = *streaming_sources(world).first()?;
        pulsar_air::weather::at(world, DVec3::from_array(seen_from.position))
    });
    let now = weather
        .flatten()
        .map(|weather| weather.wind)
        .filter(|wind| wind.is_finite());
    let is_same = match (was, now) {
        (Some(was), Some(now)) => was.distance(now) < SHOWS,
        (was, now) => was == now,
    };
    if !is_same && let Some(mut wind) = world.get_mut::<WindComponent>(instance) {
        wind.weathers = now;
    }
}

/// How far the gusts of the level's wind have gone (`pulsar_air`), m.
pub fn carried(world: &World) -> DVec3 {
    crate::blowing_instance(world)
        .and_then(|instance| world.get::<WindBlows>(instance))
        .map_or(DVec3::ZERO, |blows| blows.carried)
}

/// What the wind does beside [`step`]: it is said to the renderer as it is
/// edited. Whether its object is on, the row's join asks.
impl WorldActor for WindComponent {
    fn construct(world: &mut World, cx: &mut ActorCx<'_>, instance: Entity) {
        if cx.kind().is_playing() {
            return;
        }
        let wind = world
            .get::<WindComponent>(instance)
            .filter(|wind| wind.enabled)
            .map(|wind| wind.now());
        let Some(wind) = wind else {
            world.remove::<WindBlows>(instance);
            tell(world, instance, None);
            return;
        };
        if world.get::<WindBlows>(instance).is_none() {
            world.insert(instance, WindBlows::default());
        }
        let word = world.get_mut::<WindBlows>(instance).and_then(|mut blows| {
            // The frame's clock carried the gusts on since the last edit.
            let last = blows.edited.replace(Instant::now());
            blows.go_on(wind, last.map_or(0.0, |last| last.elapsed().as_secs_f64()))
        });
        if word.is_some() {
            tell(world, instance, word);
        }
    }
}

/// The wind's lifecycle: only `construct`, so it costs a frame nothing.
pub fn actor() -> ActorTable {
    ActorTable {
        begin_play: None,
        tick: None,
        end_play_world: None,
        ..ActorTable::of_world::<WindComponent>()
    }
}

/// Carries the gusts on in a game. In a level that is edited it takes the
/// weather's wind, and the rest is `construct`'s.
pub fn step(ctx: &mut SystemContext<'_>) {
    let plays = ctx.runtime.kind().is_playing();
    let world = &mut *ctx.world;
    let blowing = crate::blowing_instance(world);
    if !plays {
        if let Some(instance) = blowing {
            // It is stepped only when something changed: always time to look.
            follow(world, instance, f64::INFINITY);
        }
        return;
    }
    let stilled: Vec<Entity> = world
        .query::<&WindBlows>()
        .map(|(instance, _)| instance)
        .filter(|instance| Some(*instance) != blowing)
        .collect();
    for instance in stilled {
        world.remove::<WindBlows>(instance);
        tell(world, instance, None);
    }
    let Some(instance) = blowing else {
        return;
    };
    if world.get::<WindBlows>(instance).is_none() {
        world.insert(instance, WindBlows::default());
    }
    follow(world, instance, f64::from(ctx.delta_seconds));
    super::script::go_on(world, instance, ctx.delta_seconds);
    let Some(wind) = crate::blowing(world) else {
        return;
    };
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
    fn a_wind_that_changes_takes_gusts_and_air_on_from_where_they_are() {
        let mut blows = WindBlows::default();
        blows.go_on(wind(2.0), 0.0);
        blows.go_on(wind(2.0), 4.0);
        let mut other = wind(2.0);
        other.gust_frequency = 1.0;
        other.velocity = Vec3::Z * 3.0;
        let word = blows.go_on(other, 1.0).expect("it changed");
        assert_eq!(word.carried, DVec3::X * 25.0);
        assert_eq!(word.blown, DVec3::X * 10.0);
        assert_eq!(blows.go_on(other, 1.0), None);
        assert_eq!(blows.carried, DVec3::new(25.0, 0.0, 20.0));
        assert_eq!(blows.blown, DVec3::new(10.0, 0.0, 3.0));
    }
}
