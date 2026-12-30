//! What feet, wheels and bodies do to grass: it lies over where they are, and gets up again
//! behind them.
//!
//! They are heard of from `pulsar_treads`, so whatever walks or drives does it, and none of them
//! is named here. Each walker has one row for the renderer
//! ([`PressesGrassRow`]), and each wheel its own. Between two steps, or while it
//! stands still and says nothing, a row stays under its body: on a planet that turns, and up in
//! the air, where it presses nothing.

use std::collections::BTreeMap;

use glam::{DVec3, Vec3};
use helio_foliage_api::FoliageInteractorRow;
use pulsar_scene_model::hierarchy_transform::world_transform_of;
use pulsar_scenedb::{Entity, World};
use pulsar_treads::{Kind, Tread};
use pulsar_world_registry::systems::SystemContext;

use crate::PressesGrassRow;

/// Grass further than its foot that a leg pushes aside, and that a tire or a body does (m): a
/// tuft lies over that has its root beside them.
const LEG: f32 = 0.35;
const SIDE: f32 = 0.25;
/// What presses with this many newtons lays grass flat.
const FLAT: f32 = 300.0;
/// Seconds in which grass behind it springs back to what the trail keeps, and at most how many
/// metres of its track that are: it is drawn as if it had been straight.
const WAKE: f32 = 1.0;
const LONGEST: f32 = 4.0;
/// Seconds in which grass behind who stopped gets up.
const RISES: f32 = 1.0;
/// Seconds between two steps, at most, of somebody who is still walking.
const STEPS: f32 = 0.9;
/// The most that press at once. Those that trod last do.
const MOST: usize = 256;

/// Which part of whom (its bits): all feet of one are one.
type Part = (u64, Option<u16>);

struct Presses {
    who: Entity,
    row: Entity,
    /// From the body's own place, in the world's directions.
    off: DVec3,
    radius: f32,
    strength: f32,
    /// How it goes over the ground, m/s, and how it went at its last tread.
    goes: Vec3,
    went: Vec3,
    /// Seconds since that.
    since: f32,
    /// What the renderer has.
    told: Option<FoliageInteractorRow>,
}

/// Who presses grass down, on an entity of its own.
#[derive(Default)]
struct Pressing {
    seen: u64,
    all: BTreeMap<Part, Presses>,
}

impl Presses {
    fn tread(&mut self, tread: &Tread, off: DVec3, seconds: f32) {
        let [long, wide] = tread.size;
        (self.radius, self.went, self.off) = match tread.kind {
            // Left and right in turn: it goes between them.
            Kind::Foot => (
                0.5 * long + LEG,
                tread.forward * tread.speed,
                self.off.lerp(off, 0.5),
            ),
            Kind::Wheel | Kind::Body => (
                0.5 * if tread.kind == Kind::Wheel {
                    wide
                } else {
                    long.max(wide)
                } + SIDE,
                tread.went / seconds.max(1.0e-3),
                off,
            ),
        };
        self.strength = (tread.load / FLAT).clamp(0.0, 1.0);
        self.since = 0.0;
    }

    fn row(&mut self, body: DVec3, walks: bool, seconds: f32) -> FoliageInteractorRow {
        let goes = if self.since < if walks { STEPS } else { 0.1 } {
            self.went
        } else {
            Vec3::ZERO
        };
        self.since += seconds;
        // Its track gets shorter from behind.
        let part = 1.0 - (-seconds / if goes == Vec3::ZERO { RISES } else { 0.15 }).exp();
        self.goes += (goes - self.goes) * part;
        if goes == Vec3::ZERO && self.goes.length() < 0.01 {
            self.goes = Vec3::ZERO;
        }
        let wake = WAKE.min(LONGEST / self.goes.length().max(1.0e-3));
        FoliageInteractorRow::new(body + self.off, self.radius, self.strength, self.goes, wake)
    }
}

fn home(world: &World) -> Option<Entity> {
    world.query::<&Pressing>().next().map(|(home, _)| home)
}

/// Goes on with who presses grass down, once a frame.
pub fn step(ctx: &mut SystemContext<'_>) {
    go_on(ctx.world, ctx.delta_seconds.max(0.0));
}

fn go_on(world: &mut World, seconds: f32) {
    let Some(home) = home(world) else {
        // Who trod before anybody had grass to lay is not there any more.
        if world.query::<&crate::FoliageVolume>().next().is_some() {
            pulsar_treads::listen(world);
            let seen = pulsar_treads::of(world).map_or(0, |treads| treads.end());
            let home = world.spawn();
            let all = BTreeMap::new();
            world.insert(home, Pressing { seen, all });
        }
        return;
    };
    let Some(mut pressing) = world.remove::<Pressing>(home) else {
        return;
    };
    let mut trod = Vec::new();
    if let Some(treads) = pulsar_treads::of(world) {
        treads.read(&mut pressing.seen, |tread| trod.push(*tread));
    }
    let place =
        |world: &World, who| world_transform_of(world, who).map(|t| DVec3::from(t.position));
    for tread in &trod {
        let Some(body) = place(world, tread.who) else {
            continue;
        };
        let off = tread.at - body;
        let part = (tread.kind != Kind::Foot).then_some(tread.part);
        let presses = pressing
            .all
            .entry((tread.who.bits(), part))
            .or_insert_with(|| Presses {
                who: tread.who,
                row: world.spawn(),
                off,
                radius: 0.0,
                strength: 0.0,
                goes: Vec3::ZERO,
                went: Vec3::ZERO,
                since: 0.0,
                told: None,
            });
        presses.tread(tread, off, seconds);
    }
    let mut gone: Vec<Part> = Vec::new();
    for (part, presses) in &mut pressing.all {
        match place(world, presses.who) {
            Some(body) => {
                let row = presses.row(body, part.1.is_none(), seconds);
                // Who stands still costs nothing.
                if presses.told != Some(row) {
                    world.insert(presses.row, PressesGrassRow::from(row));
                    presses.told = Some(row);
                }
            }
            None => gone.push(*part),
        }
    }
    if pressing.all.len() - gone.len() > MOST {
        let mut old: Vec<_> = (pressing.all.iter())
            .map(|(part, p)| (p.since, *part))
            .collect();
        old.sort_by(|a, b| b.0.total_cmp(&a.0));
        gone.extend(
            old.iter()
                .take(pressing.all.len() - MOST)
                .map(|(_, part)| *part),
        );
    }
    for part in gone {
        if let Some(presses) = pressing.all.remove(&part) {
            world.despawn(presses.row);
        }
    }
    world.insert(home, pressing);
}

#[cfg(test)]
mod tests {
    use super::*;
    use pulsar_scene_model::hierarchy_transform::set_world_transform;
    use pulsar_scene_model::world_ext::SceneWorldExt;
    use pulsar_scene_model::{SpawnObject, TransformValue};

    /// A meadow, somebody 0.9 m over its ground, and the frames that go by.
    struct Meadow {
        world: World,
        who: Entity,
        at: DVec3,
    }

    impl Meadow {
        fn new() -> Self {
            let mut world = World::new();
            let ground = world.spawn_object(SpawnObject::new("meadow")).unwrap();
            world.insert(ground, crate::FoliageVolume::default());
            let who = world.spawn_object(SpawnObject::new("who")).unwrap();
            let mut meadow = Self {
                world,
                who,
                at: DVec3::ZERO,
            };
            meadow.frame();
            meadow
        }

        fn frame(&mut self) {
            let pose = TransformValue {
                position: (self.at + DVec3::Y * 0.9).into(),
                ..TransformValue::default()
            };
            set_world_transform(&self.world, self.who, pose);
            go_on(&mut self.world, 1.0 / 60.0);
        }

        fn tread(&mut self, kind: Kind, part: u16, went: Vec3, speed: f32) {
            pulsar_treads::press(
                &mut self.world,
                [Tread {
                    who: self.who,
                    part,
                    kind,
                    at: self.at,
                    went,
                    up: Vec3::Y,
                    forward: Vec3::X,
                    size: [0.28, 0.1],
                    load: 785.0,
                    slides: Vec3::ZERO,
                    speed,
                    lands: false,
                }],
            );
        }

        /// Where each presses, how far its track goes back, and how fast it goes.
        fn rows(&self) -> Vec<(DVec3, f32, f32)> {
            let rows = self.world.query::<&PressesGrassRow>();
            let rows = rows.map(|(_, row)| {
                let row: FoliageInteractorRow = bytemuck::cast(*row);
                let half = |v: [f32; 4]| Vec3::new(v[0], v[1], v[2]);
                let at = half(row.position_hi_radius).as_dvec3()
                    + half(row.position_lo_strength).as_dvec3();
                let speed = half(row.velocity_wake).length();
                (at, speed * row.velocity_wake[3], speed)
            });
            rows.collect()
        }
    }

    #[test]
    fn grass_lies_under_who_walks_and_gets_up_behind_who_stops() {
        let mut meadow = Meadow::new();
        assert!(meadow.rows().is_empty(), "nobody trod");
        // A step every 0.7 m, at 1.4 m/s.
        for frame in 0..120 {
            meadow.at.x += 1.4 / 60.0;
            if frame % 30 == 0 {
                meadow.tread(Kind::Foot, (frame / 30 % 2) as u16, Vec3::ZERO, 1.4);
            }
            meadow.frame();
        }
        let [(at, track, speed)] = meadow.rows()[..] else {
            panic!("one walker is one: {:?}", meadow.rows());
        };
        assert!((at - meadow.at).length() < 0.05, "{at}, not {}", meadow.at);
        assert!((speed - 1.4).abs() < 0.05, "{speed} m/s");
        assert!((track - 1.4).abs() < 0.1, "{track} m");
        // In the air it is not on the grass.
        meadow.at.y += 1.0;
        meadow.frame();
        assert!(meadow.rows()[0].0.y > 0.9);
        meadow.at.y -= 1.0;
        for _ in 0..600 {
            meadow.frame();
        }
        let (at, track, _) = meadow.rows()[0];
        assert!((at - meadow.at).length() < 0.05, "it still stands there");
        assert_eq!(track, 0.0);
        meadow.world.despawn(meadow.who);
        go_on(&mut meadow.world, 1.0 / 60.0);
        assert!(meadow.rows().is_empty());
    }

    #[test]
    fn each_wheel_has_its_own_track() {
        let mut meadow = Meadow::new();
        for _ in 0..60 {
            meadow.at.x += 0.25;
            for wheel in 0..4 {
                meadow.tread(Kind::Wheel, wheel, Vec3::X * 0.25, 15.0);
            }
            meadow.frame();
        }
        let rows = meadow.rows();
        assert_eq!(rows.len(), 4);
        for (_, track, speed) in rows {
            assert!((speed - 15.0).abs() < 0.5, "{speed} m/s");
            assert!((track - LONGEST).abs() < 0.01, "{track} m");
        }
    }
}
