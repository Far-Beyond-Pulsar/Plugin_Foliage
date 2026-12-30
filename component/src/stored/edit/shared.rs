//! A volume's plant edits in a shared session. What crosses between participants is not a plant's
//! number (each counts its own) but what stands where: "a plant of this mesh here" and "no plant of
//! this mesh there". A change says what is to be true afterwards, so applying it twice is applying
//! it once: two people painting one place end with one plant each place, an undo is the opposite
//! change, and someone who joins is told everything changed since the level was loaded ([`state`]),
//! whichever copy of the file they were given.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use helio_foliage_api::{PlacedInstance, StoredFoliage, StoredType};
use pulsar_scene_model::attachments::{enabled_components_of, owner_of};
use pulsar_scenedb::{Entity, World};

use super::paint::kind_of;
use super::*;

/// The most plants one change carries, so it fits one op of the session.
const CHUNK: usize = 8_000;

/// How far apart two records of one plant may stand, in metres: more than a record's rounding,
/// far less than two plants of one mesh.
const NEAR: f64 = 0.01;
const NEAR_Y: f64 = 0.05;

/// Level sessions open in this process.
static SESSIONS: AtomicUsize = AtomicUsize::new(0);

/// A level session started or ended.
pub fn set_shared_session(started: bool) {
    if started {
        SESSIONS.fetch_add(1, Ordering::Relaxed);
    } else {
        let _ = SESSIONS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    }
}

/// Whether plant edits made here are sent to the others of a session.
pub(super) fn in_shared_session() -> bool {
    SESSIONS.load(Ordering::Relaxed) > 0
}

/// One change made to a volume, as it happened.
#[derive(Clone, Debug)]
pub(super) enum Change {
    Plant {
        mesh: StoredType,
        plant: PlacedInstance,
        present: bool,
    },
    Type {
        kind: StoredType,
        present: bool,
    },
}

/// Plants of some meshes by where they stand, each with a `T`.
#[derive(Clone, Debug)]
struct Places<T> {
    meshes: Vec<StoredType>,
    held: HashMap<(usize, i64, i64), Vec<(PlacedInstance, T)>>,
}

impl<T> Default for Places<T> {
    fn default() -> Self {
        Places {
            meshes: Vec::new(),
            held: HashMap::new(),
        }
    }
}

fn same_mesh(a: &str, b: &str) -> bool {
    a.replace('\\', "/") == b.replace('\\', "/")
}

fn near(a: &PlacedInstance, b: &PlacedInstance) -> bool {
    (a.position[0] - b.position[0]).abs() <= NEAR
        && (a.position[1] - b.position[1]).abs() <= NEAR_Y
        && (a.position[2] - b.position[2]).abs() <= NEAR
}

impl<T> Places<T> {
    fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    fn mesh(&mut self, mesh: &StoredType) -> usize {
        match self
            .meshes
            .iter()
            .position(|held| same_mesh(&held.mesh, &mesh.mesh))
        {
            Some(at) => at,
            None => {
                self.meshes.push(mesh.clone());
                self.meshes.len() - 1
            }
        }
    }

    /// Every held plant of `mesh` where `plant` stands, the key of each's list and place in it.
    fn matches(&self, mesh: usize, plant: &PlacedInstance) -> Vec<((usize, i64, i64), usize)> {
        let x = plant.position[0].floor() as i64;
        let z = plant.position[2].floor() as i64;
        let mut out = Vec::new();
        // A plant within `NEAR` of a square's side may be held in the one beside it.
        for i in x - 1..=x + 1 {
            for j in z - 1..=z + 1 {
                if let Some(list) = self.held.get(&(mesh, i, j)) {
                    out.extend(
                        list.iter()
                            .enumerate()
                            .filter(|(_, (held, _))| near(held, plant))
                            .map(|(at, _)| ((mesh, i, j), at)),
                    );
                }
            }
        }
        out
    }

    fn insert(&mut self, mesh: usize, plant: PlacedInstance, value: T) {
        let key = (
            mesh,
            plant.position[0].floor() as i64,
            plant.position[2].floor() as i64,
        );
        self.held.entry(key).or_default().push((plant, value));
    }

    fn get_mut(&mut self, mesh: usize, plant: &PlacedInstance) -> Option<&mut (PlacedInstance, T)> {
        let (key, at) = self.matches(mesh, plant).into_iter().next()?;
        self.held.get_mut(&key)?.get_mut(at)
    }

    fn iter(&self) -> impl Iterator<Item = (usize, &PlacedInstance, &T)> {
        self.held.iter().flat_map(|(&(mesh, ..), list)| {
            list.iter().map(move |(plant, value)| (mesh, plant, value))
        })
    }
}

/// What a change says is to be true.
#[derive(Clone, Debug, Default)]
struct Wanted {
    add_types: Vec<StoredType>,
    drop_types: Vec<StoredType>,
    present: Vec<(StoredType, PlacedInstance)>,
    absent: Vec<(StoredType, PlacedInstance)>,
}

impl Wanted {
    fn is_empty(&self) -> bool {
        self.add_types.is_empty()
            && self.drop_types.is_empty()
            && self.present.is_empty()
            && self.absent.is_empty()
    }

    fn opposite(self) -> Self {
        Wanted {
            add_types: self.drop_types,
            drop_types: self.add_types,
            present: self.absent,
            absent: self.present,
        }
    }

    /// As changes of at most [`CHUNK`] plants: `(change, opposite)`. Types come with the first.
    fn chunks(self, file: &str, edge: f32) -> Vec<(Vec<u8>, Vec<u8>)> {
        let mut out = Vec::new();
        let mut rest = self;
        while !rest.is_empty() {
            let take_present = rest.present.len().min(CHUNK);
            let take_absent = rest.absent.len().min(CHUNK - take_present);
            let part = Wanted {
                add_types: std::mem::take(&mut rest.add_types),
                drop_types: std::mem::take(&mut rest.drop_types),
                present: rest.present.split_off(rest.present.len() - take_present),
                absent: rest.absent.split_off(rest.absent.len() - take_absent),
            };
            out.push((part.encode(file, edge), part.opposite().encode(file, edge)));
        }
        out
    }

    /// The file's name, then two foliage layers as a file holds them (the plants and types to
    /// have, the plants not to), then the meshes to drop from the table.
    fn encode(&self, file: &str, edge: f32) -> Vec<u8> {
        fn put(out: &mut Vec<u8>, bytes: &[u8]) {
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        let layer = |types: &[StoredType], plants: &[(StoredType, PlacedInstance)]| {
            let mut table: Places<()> = Places::default();
            for kind in types {
                table.mesh(kind);
            }
            let placed: Vec<PlacedInstance> = plants
                .iter()
                .map(|(mesh, plant)| PlacedInstance {
                    kind: table.mesh(mesh) as u16,
                    ..*plant
                })
                .collect();
            let edge = if edge > 0.0 {
                edge
            } else {
                helio_foliage_api::DEFAULT_CELL_EDGE
            };
            StoredFoliage::build(edge, table.meshes, placed).encode()
        };
        let mut out = Vec::new();
        put(&mut out, file.as_bytes());
        put(&mut out, &layer(&self.add_types, &self.present));
        put(&mut out, &layer(&[], &self.absent));
        let drop: Vec<u8> = self
            .drop_types
            .iter()
            .flat_map(|kind| kind.mesh.bytes().chain([0]))
            .collect();
        put(&mut out, &drop);
        out
    }

    fn decode(bytes: &[u8]) -> Result<(String, Wanted), String> {
        fn take<'a>(bytes: &mut &'a [u8]) -> Result<&'a [u8], String> {
            let (length, rest) = bytes
                .split_first_chunk::<4>()
                .ok_or("a plant change cut short")?;
            let (part, rest) = rest
                .split_at_checked(u32::from_le_bytes(*length) as usize)
                .ok_or("a plant change cut short")?;
            *bytes = rest;
            Ok(part)
        }
        let mut bytes = bytes;
        let file = String::from_utf8(take(&mut bytes)?.to_vec()).map_err(|e| e.to_string())?;
        let mut layer =
            || -> Result<(Vec<StoredType>, Vec<(StoredType, PlacedInstance)>), String> {
                let layer = StoredFoliage::decode(take(&mut bytes)?).map_err(|e| e.to_string())?;
                let mut plants = Vec::new();
                for cell in &layer.cells {
                    for place in 0..cell.count {
                        let plant =
                            helio_foliage_api::placed_instance(cell, &layer.instances, place)
                                .ok_or("a plant change cut short")?;
                        let mesh = layer
                            .types
                            .get(usize::from(plant.kind))
                            .ok_or("a plant of no type")?;
                        plants.push((mesh.clone(), plant));
                    }
                }
                Ok((layer.types, plants))
            };
        let (add_types, present) = layer()?;
        let (_, absent) = layer()?;
        let drop_types = take(&mut bytes)?
            .split(|&b| b == 0)
            .filter(|mesh| !mesh.is_empty())
            .map(|mesh| StoredType {
                mesh: String::from_utf8_lossy(mesh).into_owned(),
                materials: String::new(),
                radius: 0.0,
                height: 0.0,
            })
            .collect();
        Ok((
            file,
            Wanted {
                add_types,
                drop_types,
                present,
                absent,
            },
        ))
    }
}

/// Everything changed about a volume's plants since its file was loaded, the latest word on each
/// place and type.
#[derive(Clone, Debug, Default)]
pub(crate) struct Marks {
    plants: Places<bool>,
    types: Vec<(StoredType, bool)>,
}

impl Marks {
    fn is_empty(&self) -> bool {
        self.plants.is_empty() && self.types.is_empty()
    }

    fn plant(&mut self, mesh: &StoredType, plant: PlacedInstance, present: bool) {
        let mesh = self.plants.mesh(mesh);
        match self.plants.get_mut(mesh, &plant) {
            Some(held) => *held = (plant, present),
            None => self.plants.insert(mesh, plant, present),
        }
    }

    fn kind(&mut self, kind: &StoredType, present: bool) {
        match self
            .types
            .iter_mut()
            .find(|(held, _)| same_mesh(&held.mesh, &kind.mesh))
        {
            Some(held) => *held = (kind.clone(), present),
            None => self.types.push((kind.clone(), present)),
        }
    }

    fn note(&mut self, wanted: &Wanted) {
        for kind in &wanted.add_types {
            self.kind(kind, true);
        }
        for (mesh, plant) in &wanted.absent {
            self.plant(mesh, *plant, false);
        }
        for (mesh, plant) in &wanted.present {
            self.plant(mesh, *plant, true);
        }
        for kind in &wanted.drop_types {
            self.kind(kind, false);
        }
    }

    fn wanted(&self) -> Wanted {
        let mut wanted = Wanted::default();
        for (kind, present) in &self.types {
            if *present {
                wanted.add_types.push(kind.clone());
            } else {
                wanted.drop_types.push(kind.clone());
            }
        }
        for (mesh, plant, &present) in self.plants.iter() {
            let list = if present {
                &mut wanted.present
            } else {
                &mut wanted.absent
            };
            list.push((self.plants.meshes[mesh].clone(), *plant));
        }
        wanted
    }
}

/// What a volume knows for a shared session.
#[derive(Clone, Debug, Default)]
pub struct SharedPlants {
    /// The file the marks are of: a volume that names another starts over.
    file: String,
    marks: Arc<Marks>,
    /// `marks` has changes the arrays have not had: the file was not loaded when they came.
    replay: bool,
}

/// What `changes` came to: each place's state before the first and after the last, without those
/// that end as they began.
fn net(changes: &[Change]) -> Wanted {
    let mut places: Places<(bool, bool)> = Places::default();
    let mut types: Vec<(StoredType, bool, bool)> = Vec::new();
    for change in changes {
        match change {
            Change::Plant {
                mesh,
                plant,
                present,
            } => {
                let mesh = places.mesh(mesh);
                match places.get_mut(mesh, plant) {
                    Some(held) => {
                        held.0 = *plant;
                        held.1.1 = *present;
                    }
                    None => places.insert(mesh, *plant, (!*present, *present)),
                }
            }
            Change::Type { kind, present } => {
                match types.iter_mut().find(|(held, ..)| held.mesh == kind.mesh) {
                    Some(held) => held.2 = *present,
                    None => types.push((kind.clone(), !*present, *present)),
                }
            }
        }
    }
    let mut wanted = Wanted::default();
    for (kind, before, after) in types {
        match (before, after) {
            (false, true) => wanted.add_types.push(kind),
            (true, false) => wanted.drop_types.push(kind),
            _ => {}
        }
    }
    for (mesh, plant, &(before, after)) in places.iter() {
        let list = match (before, after) {
            (false, true) => &mut wanted.present,
            (true, false) => &mut wanted.absent,
            _ => continue,
        };
        list.push((places.meshes[mesh].clone(), *plant));
    }
    wanted
}

impl FoliageVolume {
    /// The marks of the file named now.
    fn marks_mut(&mut self) -> &mut Marks {
        if self.shared.file != self.file {
            self.shared = SharedPlants {
                file: self.file.clone(),
                ..SharedPlants::default()
            };
        }
        Arc::make_mut(&mut self.shared.marks)
    }

    /// The marks of the file named now, when there are any.
    fn marks(&self) -> Option<&Marks> {
        (self.shared.file == self.file && !self.shared.marks.is_empty())
            .then(|| self.shared.marks.as_ref())
    }

    /// Takes the changes made here since the last call into the marks, and gives them.
    fn take_changes(&mut self) -> Wanted {
        if self
            .edit
            .as_ref()
            .is_none_or(|edit| edit.journal.is_empty())
        {
            return Wanted::default();
        }
        let Some(edit) = self.edit.as_mut().map(Arc::make_mut) else {
            return Wanted::default();
        };
        let wanted = net(&std::mem::take(&mut edit.journal));
        self.marks_mut().note(&wanted);
        wanted
    }

    /// Records how the plants of `now` differ from the file `disk` they are held over, for
    /// someone who joins with that file (a recovery copy was taken back).
    pub(super) fn note_difference(&mut self, disk: &StoredFoliage, now: &StoredFoliage) {
        fn plants(layer: &StoredFoliage) -> impl Iterator<Item = (&StoredType, PlacedInstance)> {
            layer.cells.iter().flat_map(move |cell| {
                (0..cell.count).filter_map(move |place| {
                    let plant = helio_foliage_api::placed_instance(cell, &layer.instances, place)?;
                    Some((layer.types.get(usize::from(plant.kind))?, plant))
                })
            })
        }
        let mut places: Places<bool> = Places::default();
        for (mesh, plant) in plants(disk) {
            let mesh = places.mesh(mesh);
            places.insert(mesh, plant, false);
        }
        let marks = self.marks_mut();
        for kind in &now.types {
            if !disk.types.iter().any(|held| held.mesh == kind.mesh) {
                marks.kind(kind, true);
            }
        }
        for (mesh, plant) in plants(now) {
            let at = places.mesh(mesh);
            match places.get_mut(at, &plant) {
                Some(held) => held.1 = true,
                None => marks.plant(mesh, plant, true),
            }
        }
        for (mesh, plant, &kept) in places.iter() {
            if !kept {
                marks.plant(&places.meshes[mesh], *plant, false);
            }
        }
    }

    /// Makes the arrays hold what `wanted` says, and gives what was changed to get there.
    fn make(&mut self, wanted: &Wanted) -> Wanted {
        let mut done = Wanted::default();
        for kind in &wanted.add_types {
            if kind_of(self, &kind.mesh).is_none() && self.add_type(kind.clone()).is_ok() {
                done.add_types.push(kind.clone());
            }
        }
        self.flush_edits();
        if !wanted.present.is_empty() || !wanted.absent.is_empty() {
            self.make_plants(wanted, &mut done);
        }
        self.flush_edits();
        for kind in &wanted.drop_types {
            let held = self.types.iter().find(|held| held.mesh == kind.mesh);
            if let Some(held) = held.cloned()
                && self.remove_added_type(&kind.mesh)
            {
                done.drop_types.push(held);
            }
        }
        done
    }

    fn make_plants(&mut self, wanted: &Wanted, done: &mut Wanted) {
        if self.edit_mut().is_none() {
            return;
        }
        let edge = self.cell_edge;
        // The squares of the cells the named places are in, or on the side of.
        let squares: HashSet<[i32; 2]> = wanted
            .present
            .iter()
            .chain(&wanted.absent)
            .flat_map(|(_, plant)| {
                let square = move |x: f64, z: f64| {
                    [
                        (x / f64::from(edge)).floor() as i32,
                        (z / f64::from(edge)).floor() as i32,
                    ]
                };
                let [x, _, z] = plant.position;
                [
                    square(x - NEAR, z - NEAR),
                    square(x + NEAR, z - NEAR),
                    square(x - NEAR, z + NEAR),
                    square(x + NEAR, z + NEAR),
                ]
            })
            .collect();
        // What stands there, each with its number.
        let mut standing: Places<u64> = Places::default();
        {
            let Some(edit) = self.edit.as_ref() else {
                return;
            };
            for (at, cell) in self.cells.iter().enumerate() {
                if !squares.contains(&cell.coord) {
                    continue;
                }
                for place in 0..cell.count {
                    let Some(plant) =
                        helio_foliage_api::placed_instance(cell, &self.instances, place)
                    else {
                        break;
                    };
                    let Some(kind) = self.types.get(usize::from(plant.kind)) else {
                        continue;
                    };
                    let mesh = standing.mesh(kind);
                    standing.insert(mesh, plant, edit.map.number_at(at as u32, place));
                }
            }
        }
        let mut gone: HashSet<u64> = HashSet::new();
        let mut removed = Vec::new();
        for (kind, plant) in &wanted.absent {
            let mesh = standing.mesh(kind);
            for (key, at) in standing.matches(mesh, plant) {
                let (held, number) = &standing.held[&key][at];
                if gone.insert(*number) {
                    removed.push((kind.clone(), *held));
                }
            }
        }
        if !gone.is_empty()
            && !self
                .remove_numbers(&set_of(gone.iter().copied()))
                .is_empty()
        {
            done.absent = removed;
        }
        let mut new = Vec::new();
        let mut added = Vec::new();
        for (kind, plant) in &wanted.present {
            let mesh = standing.mesh(kind);
            let stands = standing
                .matches(mesh, plant)
                .into_iter()
                .any(|(key, at)| !gone.contains(&standing.held[&key][at].1));
            if stands {
                continue;
            }
            let Some(here) = kind_of(self, &kind.mesh) else {
                continue;
            };
            // Numbers no plant has, so the same place named twice adds one.
            standing.insert(mesh, *plant, u64::MAX);
            new.push(PlacedInstance {
                kind: here,
                ..*plant
            });
            added.push((kind.clone(), *plant));
        }
        if !new.is_empty() && !self.add_plants(new).is_empty() {
            done.present = added;
        }
    }

    /// Applies another participant's change (or takes one back): see the module.
    fn apply_wanted(&mut self, wanted: &Wanted) -> Wanted {
        self.marks_mut().note(wanted);
        if !self.enabled || (self.edit.is_none() && self.key == StoredLayerKey::default()) {
            // Not loaded: the marks are applied when it is, and taking this back is its opposite.
            self.shared.replay = true;
            return wanted.clone();
        }
        let before = self.edit.as_ref().map_or(0, |edit| edit.journal.len());
        let done = self.make(wanted);
        if let Some(edit) = self.edit.as_mut().map(Arc::make_mut) {
            // What this did is not to be sent on, and a place it names is no longer news from
            // here: the others have their word on it already.
            edit.journal.truncate(before);
            if !edit.journal.is_empty() {
                let mut named: Places<()> = Places::default();
                for (kind, plant) in wanted.present.iter().chain(&wanted.absent) {
                    let mesh = named.mesh(kind);
                    named.insert(mesh, *plant, ());
                }
                edit.journal.retain(|change| match change {
                    Change::Plant { mesh, plant, .. } => {
                        let mesh = named.mesh(mesh);
                        named.matches(mesh, plant).is_empty()
                    }
                    Change::Type { .. } => true,
                });
            }
        }
        done
    }

    /// Puts changes that came before the file was loaded on it.
    pub(crate) fn replay_shared(&mut self) {
        if !self.shared.replay || !self.enabled || self.key == StoredLayerKey::default() {
            return;
        }
        self.shared.replay = false;
        let Some(wanted) = self.marks().map(Marks::wanted) else {
            return;
        };
        let before = self.edit.as_ref().map_or(0, |edit| edit.journal.len());
        self.make(&wanted);
        if let Some(edit) = self.edit.as_mut().map(Arc::make_mut) {
            edit.journal.truncate(before);
        }
    }
}

/// The volume of `object` that names `file`, a disabled one too.
fn volume_of(world: &World, object: &str, file: &str) -> Option<Entity> {
    let owner = world.entity_for(object)?;
    pulsar_scene_model::attachments::instances(world, owner)
        .into_iter()
        .find(|instance| {
            world
                .get::<FoliageVolume>(*instance)
                .is_some_and(|volume| volume.file == file)
        })
}

/// The changes made here since this was last asked, as `(object, change, opposite)`.
pub fn take_shared_changes(world: &mut World) -> Vec<(String, Vec<u8>, Vec<u8>)> {
    let changed: Vec<Entity> = world
        .query::<&FoliageVolume>()
        .filter(|(_, volume)| {
            volume
                .edit
                .as_ref()
                .is_some_and(|edit| !edit.journal.is_empty())
        })
        .map(|(entity, _)| entity)
        .collect();
    let mut out = Vec::new();
    for entity in changed {
        let Some(object) = owner_of(world, entity)
            .and_then(|owner| world.stable_id_of(owner).map(|id| id.to_string()))
        else {
            continue;
        };
        let Some(mut volume) = world.get_mut::<FoliageVolume>(entity) else {
            continue;
        };
        let wanted = volume.take_changes();
        let (file, edge) = (volume.file.clone(), volume.cell_edge);
        out.extend(
            wanted
                .chunks(&file, edge)
                .into_iter()
                .map(|(change, opposite)| (object.clone(), change, opposite)),
        );
    }
    out
}

/// Applies a change to the volume of `object` it names, and gives its opposite (empty when
/// nothing changed).
pub fn apply_shared_change(
    world: &mut World,
    object: &str,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    let (file, wanted) = Wanted::decode(data)?;
    let entity = volume_of(world, object, &file)
        .ok_or_else(|| format!("'{object}' has no foliage volume of '{file}'"))?;
    let (done, edge) = {
        let mut volume = world
            .get_mut::<FoliageVolume>(entity)
            .ok_or("the foliage volume is gone")?;
        (volume.apply_wanted(&wanted), volume.cell_edge)
    };
    engine_backend::scene::pick::sync_instance_proxy(world);
    Ok(if done.is_empty() {
        Vec::new()
    } else {
        done.opposite().encode(&file, edge)
    })
}

/// Every change made to every volume since its file was loaded, as `(object, change)`.
pub fn shared_state(world: &World) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for (entity, volume) in world.query::<&FoliageVolume>() {
        let Some(marks) = volume.marks() else {
            continue;
        };
        let Some(object) = owner_of(world, entity)
            .and_then(|owner| world.stable_id_of(owner).map(|id| id.to_string()))
        else {
            continue;
        };
        out.extend(
            marks
                .wanted()
                .chunks(&volume.file, volume.cell_edge)
                .into_iter()
                .map(|(change, _)| (object.clone(), change)),
        );
    }
    out
}

/// Whether the plants selected inside `object` are a foliage volume's.
pub fn has_shared_sub_objects(world: &World, object: Entity) -> bool {
    !enabled_components_of::<FoliageVolume>(world, object).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(mesh: &str) -> StoredType {
        StoredType {
            mesh: mesh.into(),
            materials: String::new(),
            radius: 1.0,
            height: 2.0,
        }
    }

    fn at(x: f64) -> PlacedInstance {
        PlacedInstance::upright(0, [x, 0.0, 1.0], 0.0, 1.0)
    }

    fn volume(plants: &[f64]) -> FoliageVolume {
        let file = StoredFoliage::build(128.0, vec![kind("a.mesh")], plants.iter().map(|&x| at(x)));
        FoliageVolume {
            enabled: true,
            file: "a.foliage".into(),
            key: StoredLayerKey(42),
            cells: Arc::from(file.cells.as_slice()),
            instances: Arc::from(file.instances.as_slice()),
            types: Arc::new(file.types.clone()),
            cell_edge: file.cell_edge,
            ..Default::default()
        }
    }

    fn places(volume: &mut FoliageVolume) -> Vec<i64> {
        volume.flush_edits();
        let mut out: Vec<i64> = volume
            .cells
            .iter()
            .flat_map(|cell| {
                (0..cell.count).filter_map(|place| {
                    helio_foliage_api::placed_instance(cell, &volume.instances, place)
                })
            })
            .map(|plant| plant.position[0].round() as i64)
            .collect();
        out.sort();
        out
    }

    fn add(x: f64) -> Wanted {
        Wanted {
            present: vec![(kind("a.mesh"), at(x))],
            ..Wanted::default()
        }
    }

    #[test]
    fn one_place_painted_twice_holds_one_plant_and_the_opposite_takes_it_back() {
        let mut volume = volume(&[1.0]);
        let done = volume.apply_wanted(&add(5.0));
        assert_eq!(done.present.len(), 1);
        assert!(volume.apply_wanted(&add(5.0)).is_empty());
        assert_eq!(places(&mut volume), [1, 5]);
        volume.apply_wanted(&done.opposite());
        assert_eq!(places(&mut volume), [1]);
    }

    #[test]
    fn a_change_goes_there_and_back_as_bytes() {
        let wanted = Wanted {
            add_types: vec![kind("b.mesh")],
            drop_types: vec![kind("c.mesh")],
            present: vec![(kind("b.mesh"), at(3.0))],
            absent: vec![(kind("a.mesh"), at(1.0))],
        };
        let (file, back) = Wanted::decode(&wanted.encode("a.foliage", 128.0)).unwrap();
        assert_eq!(file, "a.foliage");
        assert_eq!(back.drop_types[0].mesh, "c.mesh");
        assert_eq!((back.present.len(), back.absent.len()), (1, 1));
        assert_eq!(back.present[0].0.mesh, "b.mesh");
        let mut volume = volume(&[1.0]);
        volume.apply_wanted(&back);
        assert_eq!(places(&mut volume), [3]);
        assert_eq!(volume.types.len(), 2);
    }

    #[test]
    fn a_joiner_with_the_old_file_or_the_saved_one_ends_the_same() {
        let mut host = volume(&[1.0, 2.0]);
        host.apply_wanted(&add(5.0));
        host.apply_wanted(&Wanted {
            absent: vec![(kind("a.mesh"), at(2.0))],
            ..Wanted::default()
        });
        let told = host.marks().unwrap().wanted();
        let mut old = volume(&[1.0, 2.0]);
        old.apply_wanted(&told);
        let mut saved = volume(&[1.0, 5.0]);
        saved.apply_wanted(&told);
        assert_eq!(places(&mut old), [1, 5]);
        assert_eq!(places(&mut saved), [1, 5]);
    }
}
