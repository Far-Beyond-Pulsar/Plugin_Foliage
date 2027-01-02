//! The foliage plugin's per-renderer part for stored layers: it asks the meshes' host for the
//! impostor atlas of each type of plant, and publishes which atlas each type has.
//!
//! ```text
//! file decoded (worker) -> FoliageVolume bound -> types known
//! prepare_frame         one ImpostorWant a type, put on the layer's own entity
//!                       (`helio_mesh_api::ImpostorWants`); no mesh object per plant or type
//! meshes' host          loads the mesh, keys the atlas, loads or bakes it, holds it resident
//!                       and writes the key into the want            (`impostor_owned`)
//! TypeAtlasPublisher    each type's key at its pool offset -> `foliage_stored_type_atlas`,
//!                       written only when an offset or a key changes
//! StoredExpandPass      key -> slot in `impostor_ready`; a type whose atlas is not resident
//!                       (no key yet, still loading, evicted) draws nothing as an impostor
//! ```
//!
//! A plant of a type with no resident atlas is not lost: the cull still lists it and the
//! expansion counts it (`W_NO_ATLAS`); it draws the frame its atlas becomes resident.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use engine_backend::scene::SharedScene;
use engine_backend::subsystems::render::helio_renderer::RenderHostPart;
use helio_core::{BufferHandle, SceneDerivation, SceneDerivationContext, SceneDerivationOutput};
use helio_foliage_api::{
    LAYER_KEEP_CLASSIC, LAYER_VIRTUAL_GEOMETRY, MAX_LAYERS, STORED_LAYER_ROWS, STORED_LIMITED_ROWS,
    STORED_SELECTED, STORED_SELECTED_DRAWS, STORED_TYPE_ATLAS, StoredTypeAtlas, StoredTypeGpu,
};
use helio_mesh_api::{
    CanopyVolumes, ImpostorWant, ImpostorWants, OwnedGeometryWant, OwnedGeometryWants, RayPlants,
};
use pulsar_scenedb::gpu::GpuMirrorHandle;
use pulsar_scenedb::{Entity, World};

use crate::canopy::StoredCanopy;
use crate::ray_plants::StoredRayPlants;
use crate::stored::{FoliageVolume, StoredLayerKey, StreamedFile};
use crate::stored_selection::{SelectionGather, SharedOutlined};
use pulsar_scene_model::shown::is_shown;

/// What the type table's pool holds of one layer, and the wants of its types.
#[derive(Clone)]
struct Layer {
    /// The layer's row in the component's pools (its entity's index).
    row: u32,
    /// Its object is shown (`pulsar_scene_model::shown`): it is listed for the passes that draw.
    shown: bool,
    /// One of its types has a draw distance.
    limited: bool,
    wants: Vec<ImpostorWant>,
}

/// Whether a shown layer has a plant with a draw distance.
fn any_limited(layers: &[Layer]) -> bool {
    layers.iter().any(|layer| layer.shown && layer.limited)
}

/// Whether the volume's plants cast shadows: one choice for all its types.
fn casts_shadows(types: &[StoredTypeGpu]) -> bool {
    types
        .iter()
        .all(|row| row.options & helio_foliage_api::STORED_TYPE_NO_SHADOW == 0)
}

/// Where each type's plants stop being drawn.
fn ends_of(types: &[StoredTypeGpu]) -> Vec<u32> {
    types.iter().map(|row| row.draw_ends).collect()
}

/// The rows the passes visit: the shown layers'. A hidden layer keeps its wants (its atlases and
/// geometry stay resident), so showing it again loads nothing.
fn shown_rows(layers: &[Layer]) -> Vec<u32> {
    layers
        .iter()
        .filter(|layer| layer.shown)
        .map(|layer| layer.row)
        .collect()
}

/// The layers' wants, shared by the part that makes them and the publisher that reads them.
type Layers = Arc<Mutex<Vec<Layer>>>;

/// A layer's types as the table is written: where they start in the pool and their atlas keys
/// (`None`: none yet).
pub struct LayerTypes {
    pub offset: u32,
    pub keys: Vec<Option<u128>>,
}

/// The rows of `foliage_stored_type_atlas`: one [`StoredTypeAtlas`] for each row of the types
/// pool up to the last type of any layer, a type's at `offset + its index`, all zero where no
/// layer has a type or a type has no key. Layers that share a range (equal files share one,
/// the pool is content-interned) write the same keys.
pub fn atlas_rows(layers: &[LayerTypes]) -> Vec<StoredTypeAtlas> {
    let rows = layers
        .iter()
        .map(|layer| layer.offset as usize + layer.keys.len())
        .max()
        .unwrap_or(0)
        .max(1);
    let mut table = vec![StoredTypeAtlas::default(); rows];
    for layer in layers {
        for (index, key) in layer.keys.iter().enumerate() {
            table[layer.offset as usize + index] = StoredTypeAtlas::of(*key);
        }
    }
    table
}

/// The words of `foliage_stored_layer_rows` for layers at `rows` (their entity indices): the
/// count, then the rows, at most [`MAX_LAYERS`] of them (the cull visits no more). Padded with
/// zeros to a power of two words, two at least, so the buffer's size says how many layers it
/// has room for.
pub fn layer_row_words(rows: &[u32]) -> Vec<u32> {
    let rows = &rows[..rows.len().min(MAX_LAYERS as usize)];
    let mut words = vec![rows.len() as u32];
    words.extend_from_slice(rows);
    words.resize(words.len().next_power_of_two().max(2), 0);
    words
}

/// Publishes the selected plants and their draws, while any is selected.
struct SelectedPublisher {
    selected: SharedOutlined,
    plants: wgpu::Buffer,
    draws: wgpu::Buffer,
    epoch: u64,
    written: u64,
}

fn allocate_selected(device: &wgpu::Device, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Selected Foliage Plants"),
        size: bytes.next_power_of_two().max(64),
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl SelectedPublisher {
    fn new(device: &wgpu::Device, selected: SharedOutlined) -> Self {
        Self {
            selected,
            plants: allocate_selected(device, 64, wgpu::BufferUsages::STORAGE),
            draws: allocate_selected(device, 64, wgpu::BufferUsages::INDIRECT),
            epoch: 1,
            written: 0,
        }
    }
}

impl SceneDerivation for SelectedPublisher {
    fn name(&self) -> &'static str {
        "StoredFoliageSelected"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        let selected = self.selected.lock().unwrap_or_else(|p| p.into_inner());
        let mut buffers = Vec::new();
        if !selected.draws.is_empty() {
            if self.written != selected.generation {
                let plants: &[u8] = bytemuck::cast_slice(&selected.plants);
                if plants.len() as u64 > self.plants.size() {
                    self.plants = allocate_selected(
                        ctx.device,
                        plants.len() as u64,
                        wgpu::BufferUsages::STORAGE,
                    );
                    self.epoch += 1;
                }
                ctx.queue.write_buffer(&self.plants, 0, plants);
                // Zeros past the last draw: a row of zeros draws nothing.
                let mut draws = selected.draws.clone();
                let bytes = (draws.len() * 20) as u64;
                if bytes > self.draws.size() {
                    self.draws = allocate_selected(ctx.device, bytes, wgpu::BufferUsages::INDIRECT);
                    self.epoch += 1;
                }
                draws.resize((self.draws.size() / 20) as usize, [0; 5]);
                ctx.queue
                    .write_buffer(&self.draws, 0, bytemuck::cast_slice(&draws));
                self.written = selected.generation;
            }
            let handle = |buffer: &wgpu::Buffer, row_bytes| BufferHandle {
                buffer: buffer.clone(),
                epoch: self.epoch,
                row_bytes,
                content_generation: self.written,
            };
            buffers.push((STORED_SELECTED.key(), handle(&self.plants, 16)));
            buffers.push((STORED_SELECTED_DRAWS.key(), handle(&self.draws, 20)));
        }
        SceneDerivationOutput {
            buffers,
            flushed: Vec::new(),
            recorded: false,
        }
    }
}

/// Publishes the types' atlas keys. A scene derivation: it writes the buffer when something
/// it is made of changed, and publishes it every frame.
struct TypeAtlasPublisher {
    layers: Layers,
    mirror: GpuMirrorHandle,
    buffer: wgpu::Buffer,
    rows: u32,
    epoch: u64,
    generation: u64,
    /// What the buffer was last written from.
    written: Option<Vec<WrittenTypes>>,
    layer_rows: LayerRows,
}

/// What one layer's rows of the type table were written from: its row, range, and each want with the
/// revision of its key. The want itself, since a layer whose types are replaced holds new ones whose
/// revisions can equal the old ones'.
struct WrittenTypes {
    row: u32,
    range: (u32, u32),
    wants: Vec<(ImpostorWant, u64)>,
}

impl WrittenTypes {
    fn of(layer: &Layer, range: (u32, u32)) -> Self {
        Self {
            row: layer.row,
            range,
            wants: layer
                .wants
                .iter()
                .map(|want| (want.clone(), want.revision()))
                .collect(),
        }
    }

    fn holds(&self, layer: &Layer, range: (u32, u32)) -> bool {
        self.row == layer.row
            && self.range == range
            && self.wants.len() == layer.wants.len()
            && self
                .wants
                .iter()
                .zip(&layer.wants)
                .all(|((want, revision), now)| want.is(now) && *revision == now.revision())
    }
}

/// The layers' rows as the cull lists them (`foliage_stored_layer_rows`).
struct LayerRows {
    buffer: wgpu::Buffer,
    words: u32,
    epoch: u64,
    generation: u64,
    written: Option<Vec<u32>>,
}

fn allocate_words(device: &wgpu::Device, words: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Stored Foliage Layer Rows"),
        size: u64::from(words.max(2)) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn allocate(device: &wgpu::Device, rows: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Stored Foliage Type Atlas"),
        size: u64::from(rows.max(1)) * std::mem::size_of::<StoredTypeAtlas>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl SceneDerivation for TypeAtlasPublisher {
    fn name(&self) -> &'static str {
        "StoredFoliageTypeAtlas"
    }

    fn derive(
        &mut self,
        ctx: &SceneDerivationContext<'_>,
        _encoder: &mut wgpu::CommandEncoder,
    ) -> SceneDerivationOutput {
        let layers = self
            .layers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        // Where each layer's types are in the pool: read from SceneDB's CPU copy of the
        // handle table, a few layers a frame.
        let store = self.mirror.store();
        let ranges: Vec<(u32, u32)> = layers
            .iter()
            .map(|layer| {
                FoliageVolume::type_params_gpu_handle(store, layer.row)
                    .map_or((0, 0), |handle| (handle.offset, handle.count))
            })
            .collect();
        let current = self.written.as_ref().is_some_and(|written| {
            written.len() == layers.len()
                && written
                    .iter()
                    .zip(&layers)
                    .zip(&ranges)
                    .all(|((written, layer), &range)| written.holds(layer, range))
        });
        if !current {
            // Taken before the keys are read: a key published in between shows as a new revision.
            let written = layers
                .iter()
                .zip(&ranges)
                .map(|(layer, &range)| WrittenTypes::of(layer, range))
                .collect();
            let types: Vec<LayerTypes> = layers
                .iter()
                .zip(&ranges)
                .map(|(layer, &(offset, count))| LayerTypes {
                    offset,
                    keys: layer
                        .wants
                        .iter()
                        .take(count as usize)
                        .map(ImpostorWant::key)
                        .collect(),
                })
                .collect();
            let rows = atlas_rows(&types);
            if rows.len() as u32 > self.rows {
                self.rows = (rows.len() as u32).next_power_of_two();
                self.buffer = allocate(ctx.device, self.rows);
                self.epoch += 1;
            }
            ctx.queue
                .write_buffer(&self.buffer, 0, bytemuck::cast_slice(&rows));
            self.generation += 1;
            self.written = Some(written);
        }
        // The shown layers' rows, for the cull and the casters: written when that set changes.
        let layer_rows = shown_rows(&layers);
        let listed = !layer_rows.is_empty();
        if self.layer_rows.written.as_ref() != Some(&layer_rows) {
            let words = layer_row_words(&layer_rows);
            if words.len() as u32 > self.layer_rows.words {
                self.layer_rows.words = words.len() as u32;
                self.layer_rows.buffer = allocate_words(ctx.device, self.layer_rows.words);
                self.layer_rows.epoch += 1;
            }
            ctx.queue
                .write_buffer(&self.layer_rows.buffer, 0, bytemuck::cast_slice(&words));
            self.layer_rows.generation += 1;
            self.layer_rows.written = Some(layer_rows);
        }
        let mut buffers = vec![(
            STORED_TYPE_ATLAS.key(),
            BufferHandle {
                buffer: self.buffer.clone(),
                epoch: self.epoch,
                row_bytes: std::mem::size_of::<StoredTypeAtlas>() as u64,
                content_generation: self.generation,
            },
        )];
        // With no layer to draw (none, or all hidden) the list is not published at all: every
        // stored pass is then idle or out of the graph, so nothing is dispatched or drawn.
        if listed {
            let rows = BufferHandle {
                buffer: self.layer_rows.buffer.clone(),
                epoch: self.layer_rows.epoch,
                row_bytes: 4,
                content_generation: self.layer_rows.generation,
            };
            // Said only while it is so: the cached shadows then follow the eye.
            if any_limited(&layers) {
                buffers.push((STORED_LIMITED_ROWS.key(), rows.clone()));
            }
            buffers.push((STORED_LAYER_ROWS.key(), rows));
        }
        SceneDerivationOutput {
            buffers,
            flushed: Vec::new(),
            recorded: false,
        }
    }
}

/// Whether the project asks for stored plants near the camera as real geometry.
fn near_geometry_on() -> bool {
    crate::project_foliage_settings().near_geometry
}

/// Puts the layer's meshes on its entity as real-geometry wants, or takes them off (`None`). `composed`: the
/// layer draws its near plants with virtual geometry, so each mesh is wanted as a composed plant (a Clade:
/// `OwnedGeometryWant::composed`); the meshes' host makes a plant of no other mesh.
///
/// Every renderer of the scene has a host part of its own, and they share the layer's entity: wants
/// already there for these meshes stay, so what one part waits on is what the meshes' hosts fill.
fn set_near(
    world: &mut World,
    entity: Entity,
    types: Option<&Arc<Vec<helio_foliage_api::StoredType>>>,
    composed: bool,
) {
    if let Some(types) = types {
        let there = world
            .get::<OwnedGeometryWants>(entity)
            .is_some_and(|wants| {
                wants.0.len() == types.len()
                    && wants.0.iter().zip(types.iter()).all(|(want, kind)| {
                        want.mesh_asset() == kind.mesh
                            && want.materials() == kind.materials
                            && want.wants_composed() == composed
                    })
            });
        if there {
            return;
        }
    }
    match types {
        Some(types) => world.insert(
            entity,
            OwnedGeometryWants(types.iter().map(|t| geometry_want(t, composed)).collect()),
        ),
        None => {
            world.remove::<OwnedGeometryWants>(entity);
        }
    }
}

/// The want of one type's mesh: as a composed plant where the layer draws Clades, else as its sections only.
fn geometry_want(kind: &helio_foliage_api::StoredType, composed: bool) -> OwnedGeometryWant {
    if composed {
        OwnedGeometryWant::composed(kind.mesh.clone(), kind.materials.clone())
    } else {
        OwnedGeometryWant::new(kind.mesh.clone(), kind.materials.clone())
    }
}

/// The atlas wants on the layer's entity for `types` that another renderer's host part put there
/// (none of them among `mine`, this part's own): sharing them keeps the keys the meshes' host wrote.
fn shared_atlas_wants(
    world: &World,
    entity: Entity,
    types: &[helio_foliage_api::StoredType],
    mine: &[ImpostorWant],
) -> Option<Vec<ImpostorWant>> {
    let wants = &world.get::<ImpostorWants>(entity)?.0;
    let usable = wants.len() == types.len()
        && wants.iter().zip(types).all(|(want, kind)| {
            want.mesh_asset() == kind.mesh
                && want.materials() == kind.materials
                && !mine.iter().any(|own| own.is(want))
        });
    usable.then(|| wants.clone())
}

/// What is held for one layer.
struct Held {
    key: StoredLayerKey,
    types: Arc<Vec<helio_foliage_api::StoredType>>,
    wants: Vec<ImpostorWant>,
    /// Where each type's plants stop being drawn, as the offers were made for.
    ends: Vec<u32>,
    /// What the layer offers the ray scene, kept while the layer is hidden so it is made once.
    offered: Offered,
    shown: bool,
    /// The offers are made only for plants that cast shadows.
    casts: bool,
}

/// What a layer offers the ray scene: its plants and its canopy (nothing is read until it asks).
struct Offered {
    offers: (RayPlants, CanopyVolumes),
    rays: Arc<StoredRayPlants>,
    canopy: Arc<StoredCanopy>,
    /// The file of a layer that loads by distance.
    file: Option<Arc<StreamedFile>>,
}

impl Offered {
    fn new(
        (cells, plants, key): Arrays,
        types: &[helio_foliage_api::StoredType],
        ends: &[u32],
        wants: &[ImpostorWant],
        file: Option<Arc<StreamedFile>>,
    ) -> Self {
        let rays = Arc::new(StoredRayPlants::new(
            cells.clone(),
            plants.clone(),
            types,
            ends,
            wants.to_vec(),
        ));
        let canopy = Arc::new(StoredCanopy::new(cells, plants, types, ends).keyed(key.0));
        Self {
            offers: offers(&rays, &canopy),
            rays,
            canopy,
            file,
        }
    }

    /// Other cells of the same file are in, with the types, wants and draw ends as they were: the
    /// ray source stays, so what is baked of the cells that stay stands.
    fn follow(
        &mut self,
        (cells, plants, key): Arrays,
        types: &[helio_foliage_api::StoredType],
        ends: &[u32],
    ) {
        self.rays.replace(cells.clone(), plants.clone());
        let canopy = StoredCanopy::new(cells, plants, types, ends)
            .keyed(key.0)
            .following(&self.canopy);
        self.canopy = Arc::new(canopy);
        self.offers = offers(&self.rays, &self.canopy);
    }

    /// Whether `file` is the one this was made of, loaded by distance.
    fn streams(&self, file: Option<&Arc<StreamedFile>>) -> bool {
        matches!((&self.file, file), (Some(a), Some(b)) if Arc::ptr_eq(a, b))
    }
}

/// A layer's cells, the records in them and the key of the two.
type Arrays = (
    Arc<[helio_foliage_api::StoredCell]>,
    Arc<[helio_foliage_api::StoredInstance]>,
    StoredLayerKey,
);

/// The file the layer on `entity` loads by distance, if it does.
fn stream_of(world: &World, entity: Entity) -> Option<Arc<StreamedFile>> {
    world.get::<FoliageVolume>(entity)?.stream.clone()
}

fn offers(rays: &Arc<StoredRayPlants>, canopy: &Arc<StoredCanopy>) -> (RayPlants, CanopyVolumes) {
    (RayPlants(rays.clone()), CanopyVolumes(canopy.clone()))
}

/// Offers the layer's plants and canopy to the ray scene while it is shown, and takes them back while hidden.
fn offer(
    world: &mut World,
    entity: Entity,
    (plants, canopy): &(RayPlants, CanopyVolumes),
    shown: bool,
) {
    if shown {
        world.insert(entity, plants.clone());
        world.insert(entity, canopy.clone());
    } else {
        take_back(world, entity);
    }
}

fn take_back(world: &mut World, entity: Entity) {
    world.remove::<RayPlants>(entity);
    world.remove::<CanopyVolumes>(entity);
}

/// The stored layers of a scene and the wants made for them.
#[derive(Default)]
pub(crate) struct Wants {
    /// Each layer's entity and what is held for it.
    held: HashMap<Entity, Held>,
    /// Whether each layer's wants were made as composed plants (its `virtual_geometry`).
    composed: HashMap<Entity, bool>,
    /// Whether the layers' meshes were asked for as real geometry (`foliage.near_geometry`).
    near: bool,
    /// The layers switched to Clades while they drew classically, which go on doing so
    /// (`LAYER_KEEP_CLASSIC`) until every plant they asked for is resident: their wants.
    switching: HashMap<Entity, Vec<OwnedGeometryWant>>,
    /// The layers that left while they drew classically and whose entity lives on, by the file they
    /// drew. An edit that writes the whole component leaves the layer without its file until it is
    /// bound again: it comes back as the layer it was, not as a new one.
    left_classic: HashMap<Entity, StoredLayerKey>,
}

/// Writes the layer's flag word: virtual geometry, and whether it still draws as before.
fn set_keep_classic(world: &mut World, entity: Entity, keep: bool) {
    if let Some(mut layer) = world.get_mut::<FoliageVolume>(entity) {
        let flags = match (layer.virtual_geometry, keep) {
            (false, _) => 0,
            (true, false) => LAYER_VIRTUAL_GEOMETRY,
            (true, true) => LAYER_VIRTUAL_GEOMETRY | LAYER_KEEP_CLASSIC,
        };
        layer.layer_flags = vec![flags];
    }
}

impl Wants {
    /// The bound layers of `world` that draw: entity, file and types. A layer whose
    /// component instance is disabled on its object (the editor's component toggle,
    /// `attachments::set_enabled`) is left out, so it leaves the cull's layer list and its
    /// wants are let go, as with its own `enabled` off.
    fn bound(
        world: &World,
    ) -> Vec<(
        Entity,
        StoredLayerKey,
        Arc<Vec<helio_foliage_api::StoredType>>,
        Arc<[helio_foliage_api::StoredCell]>,
        Arc<[helio_foliage_api::StoredInstance]>,
        bool,
        Arc<[StoredTypeGpu]>,
    )> {
        world
            .query::<&FoliageVolume>()
            .filter(|(entity, layer)| {
                layer.key != StoredLayerKey::default()
                    && !layer.types.is_empty()
                    && world
                        .get::<pulsar_scene_model::attachments::ComponentOwner>(*entity)
                        .is_none_or(|owner| owner.is_enabled())
            })
            .map(|(entity, layer)| {
                (
                    entity,
                    layer.key,
                    Arc::clone(&layer.types),
                    Arc::clone(&layer.cells),
                    Arc::clone(&layer.instances),
                    layer.virtual_geometry,
                    Arc::clone(&layer.type_params),
                )
            })
            .collect()
    }

    /// Whether the layers differ from what the wants were made for. Reads the few stored
    /// components only; cheap enough for every frame.
    fn differs(&self, world: &World) -> bool {
        let bound = Self::bound(world);
        (!bound.is_empty() && near_geometry_on() != self.near)
            || bound.len() != self.held.len()
            || bound.iter().any(|(entity, key, _, _, _, composed, rows)| {
                self.held.get(entity).is_none_or(|held| {
                    held.key != *key
                        || held.shown != is_shown(world, *entity)
                        || held.casts != casts_shadows(rows)
                        || !held
                            .ends
                            .iter()
                            .copied()
                            .eq(rows.iter().map(|row| row.draw_ends))
                }) || self.composed.get(entity) != Some(composed)
            })
    }

    /// The switching layers whose Clades are all resident now.
    fn landed(&self) -> Vec<Entity> {
        self.switching
            .iter()
            .filter(|(_, wants)| wants.iter().all(OwnedGeometryWant::plant_ready))
            .map(|(entity, _)| *entity)
            .collect()
    }

    /// Lets the `landed` layers draw their Clades.
    fn land(&mut self, world: &mut World, landed: &[Entity]) {
        for &entity in landed {
            self.switching.remove(&entity);
            set_keep_classic(world, entity, false);
        }
    }

    /// Keeps a layer drawing classically until the plants it asks for now are resident.
    fn start_switch(&mut self, world: &mut World, entity: Entity) {
        if let Some(wants) = world
            .get::<OwnedGeometryWants>(entity)
            .map(|wants| wants.0.clone())
        {
            self.switching.insert(entity, wants);
            set_keep_classic(world, entity, true);
        }
    }

    /// Ends the switch of a layer that no longer needs it (gone, flipped back, another file).
    fn end_switch(&mut self, world: &mut World, entity: Entity) {
        if self.switching.remove(&entity).is_some() {
            set_keep_classic(world, entity, false);
        }
    }

    /// Makes the wants of new and changed layers, puts them on the layers' entities, and lets
    /// go of the ones of layers that are gone. The layers' wants, for the publisher.
    #[cfg(test)]
    pub(crate) fn offer_to(&mut self, world: &mut World) {
        self.apply(world);
    }

    fn apply(&mut self, world: &mut World) -> Vec<Layer> {
        let bound = Self::bound(world);
        let near = near_geometry_on();
        let near_changed = near != self.near;
        self.near = near;
        let gone: Vec<Entity> = self
            .held
            .keys()
            .filter(|entity| !bound.iter().any(|(e, ..)| e == *entity))
            .copied()
            .collect();
        self.left_classic
            .retain(|entity, _| world.is_alive(*entity));
        for entity in gone {
            let held = self.held.remove(&entity);
            let composed = self.composed.remove(&entity).unwrap_or(false);
            let classic =
                !near_changed && near && (!composed || self.switching.contains_key(&entity));
            if let Some(held) = held.filter(|_| classic && world.is_alive(entity)) {
                self.left_classic.insert(entity, held.key);
            }
            self.end_switch(world, entity);
            // The component goes with a removed entity; a live one still holds wants.
            if world.is_alive(entity) {
                world.remove::<ImpostorWants>(entity);
                world.remove::<OwnedGeometryWants>(entity);
                take_back(world, entity);
            }
        }
        for (entity, key, types, cells, plants, composed, rows) in bound {
            let before = self.composed.insert(entity, composed);
            let composed_changed = before != Some(composed);
            let shown = is_shown(world, entity);
            if self.held.get(&entity).is_some_and(|held| held.key == key) {
                if near_changed || composed_changed {
                    set_near(world, entity, near.then_some(&types), composed);
                    // Switched from the classic drawer to Clades: it keeps drawing until they are resident.
                    if near && !near_changed && composed && before == Some(false) {
                        self.start_switch(world, entity);
                    } else {
                        self.end_switch(world, entity);
                    }
                }
                let Some(held) = self.held.get_mut(&entity) else {
                    continue;
                };
                let ends = ends_of(&rows);
                let ends_changed = held.ends != ends;
                if ends_changed {
                    let file = stream_of(world, entity);
                    held.offered =
                        Offered::new((cells, plants, key), &types, &ends, &held.wants, file);
                    held.ends = ends;
                }
                let casts = casts_shadows(&rows);
                if held.shown != shown || ends_changed || held.casts != casts {
                    held.shown = shown;
                    held.casts = casts;
                    offer(world, entity, &held.offered.offers, shown && casts);
                }
                continue;
            }
            // The same types with other plants in (an edit, or cells that came or went): the
            // wants stand, and what is offered is made of the plants there are now.
            if let Some(held) = self
                .held
                .get_mut(&entity)
                .filter(|held| Arc::ptr_eq(&held.types, &types))
            {
                let casts = casts_shadows(&rows);
                held.key = key;
                let (ends, file) = (ends_of(&rows), stream_of(world, entity));
                if held.ends == ends && held.offered.streams(file.as_ref()) {
                    held.offered.follow((cells, plants, key), &types, &ends);
                } else {
                    // An edit: records of a cell may differ, so all of it is baked again.
                    held.offered =
                        Offered::new((cells, plants, key), &types, &ends, &held.wants, file);
                    held.ends = ends;
                }
                held.shown = shown;
                held.casts = casts;
                offer(world, entity, &held.offered.offers, shown && casts);
                if near_changed || composed_changed {
                    set_near(world, entity, near.then_some(&types), composed);
                }
                continue;
            }
            // Another file: nothing of it was drawn before. The one it left with: it was.
            self.end_switch(world, entity);
            let resumed = self.left_classic.remove(&entity) == Some(key);
            let mine = self.held.get(&entity).map_or(&[][..], |held| &held.wants);
            let wants = shared_atlas_wants(world, entity, &types, mine).unwrap_or_else(|| {
                let wants: Vec<ImpostorWant> = types
                    .iter()
                    .map(|t| ImpostorWant::new(t.mesh.clone(), t.materials.clone()))
                    .collect();
                world.insert(entity, ImpostorWants(wants.clone()));
                wants
            });
            // The same meshes as real geometry for the near field, held resident by the meshes' host.
            set_near(world, entity, near.then_some(&types), composed);
            if resumed && near && !near_changed && composed {
                self.start_switch(world, entity);
            }
            let ends = ends_of(&rows);
            let file = stream_of(world, entity);
            let offered = Offered::new((cells, plants, key), &types, &ends, &wants, file);
            let casts = casts_shadows(&rows);
            offer(world, entity, &offered.offers, shown && casts);
            self.held.insert(
                entity,
                Held {
                    key,
                    types: Arc::clone(&types),
                    wants,
                    ends,
                    offered,
                    shown,
                    casts,
                },
            );
        }
        let mut layers: Vec<Layer> = self
            .held
            .iter()
            .map(|(entity, held)| Layer {
                row: entity.index(),
                shown: held.shown,
                limited: held.ends.iter().any(|&ends| ends != 0),
                wants: held.wants.clone(),
            })
            .collect();
        layers.sort_by_key(|layer| layer.row);
        layers
    }
}

/// The foliage plugin's part of one renderer.
#[derive(Default)]
pub struct FoliageHostPart {
    wants: Wants,
    layers: Layers,
    /// The world revision and `near_geometry` the wants were last compared at: while both
    /// stand they cannot differ (`rendering.skip_unchanged_work`).
    seen: Option<(u64, bool)>,
    findings: crate::settings_findings::SettingsFindings,
    /// What the Problems panel says about layers of many small virtual-geometry plants.
    small_vg: crate::small_vg_findings::SmallVgLayers,
    /// The selected plants, for the editor's selection mask.
    selection: SelectionGather,
}

impl FoliageHostPart {
    pub fn new() -> Self {
        Self::default()
    }
}

impl RenderHostPart for FoliageHostPart {
    fn derivations(
        &mut self,
        device: &Arc<wgpu::Device>,
        mirror: &GpuMirrorHandle,
    ) -> Vec<Box<dyn SceneDerivation>> {
        let selected = SelectedPublisher::new(device, Arc::clone(&self.selection.shared));
        vec![
            Box::new(selected),
            Box::new(TypeAtlasPublisher {
                layers: Arc::clone(&self.layers),
                mirror: mirror.clone(),
                buffer: allocate(device, 1),
                rows: 1,
                epoch: 1,
                generation: 1,
                written: None,
                layer_rows: LayerRows {
                    buffer: allocate_words(device, 2),
                    words: 2,
                    epoch: 1,
                    generation: 1,
                    written: None,
                },
            }),
        ]
    }

    fn prepare_frame(&mut self, scene: &SharedScene) {
        use engine_backend::subsystems::render::helio_renderer::project_settings;
        self.findings.update(
            &crate::project_foliage_settings(),
            self.wants.composed.values().any(|on| *on),
        );
        let landed = self.wants.landed();
        if !landed.is_empty() {
            self.wants.land(&mut scene.write().world, &landed);
        }
        {
            let store = scene.read();
            // Before the early return: it has its own, which also sees a Clade become resident.
            self.small_vg.update(&store.world);
            self.selection.update(&store.world);
            // A world with no change tracker reads revision 0: always compare.
            let now = (store.world.revision(), near_geometry_on());
            let unchanged =
                self.seen == Some(now) && now.0 != 0 && project_settings::skip_unchanged_work();
            self.seen = Some(now);
            if unchanged || !self.wants.differs(&store.world) {
                return;
            }
        }
        let layers = self.wants.apply(&mut scene.write().world);
        *self.layers.lock().unwrap_or_else(|p| p.into_inner()) = layers;
    }

    /// Draws the Foliage mode's brush ring (editor-only lines; an empty set takes it away).
    fn publish_frame(
        &mut self,
        _scene: &SharedScene,
        renderer: &mut helio::Renderer,
        _camera: Option<&helio::Camera>,
    ) {
        let lines = match crate::stored::brush_ring() {
            Some((centre, radius)) => helio::DebugBatch::collect_lines(|batch| {
                batch.circle(
                    centre + glam::DVec3::Y * 0.1,
                    radius,
                    [0.35, 0.85, 0.35, 1.0],
                    64,
                );
            }),
            None => Vec::new(),
        };
        renderer.debug_set_editor_lines("foliage.brush", lines);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_foliage_api::StoredType;
    use helio_mesh_api::ImpostorReadyRow;

    fn layer(key: u128, meshes: &[&str]) -> FoliageVolume {
        FoliageVolume {
            key: StoredLayerKey(key),
            types: Arc::new(
                meshes
                    .iter()
                    .map(|mesh| StoredType {
                        mesh: (*mesh).into(),
                        materials: String::new(),
                        radius: 1.0,
                        height: 2.0,
                    })
                    .collect(),
            ),
            ..Default::default()
        }
    }

    /// Cells that come and go are other plants of the same types: the wants and their atlases
    /// stand, and the ray scene gets the plants there are now.
    #[test]
    fn other_plants_of_the_same_types_keep_their_wants() {
        let mut world = World::new();
        let entity = world.spawn();
        world.insert(entity, layer(11, &["assets/tree.mesh"]));
        let mut wants = Wants::default();
        wants.apply(&mut world);
        let held = world.get::<ImpostorWants>(entity).expect("wants").0[0].clone();
        let offered = world.get::<RayPlants>(entity).expect("offered").0.clone();

        let mut volume = world.get_mut::<FoliageVolume>(entity).expect("layer");
        volume.key = StoredLayerKey(12);
        drop(volume);
        assert!(wants.differs(&world));
        wants.apply(&mut world);
        let now = &world.get::<ImpostorWants>(entity).expect("wants").0[0];
        assert!(now.is(&held), "the same want");
        let ray = &world.get::<RayPlants>(entity).expect("offered").0;
        assert!(!Arc::ptr_eq(ray, &offered), "made of the plants there are");
        assert!(!wants.differs(&world));
    }

    #[test]
    fn the_layer_rows_are_listed_with_their_count_whatever_the_row_numbers_are() {
        assert_eq!(
            layer_row_words(&[]),
            [0, 0],
            "no layer: count 0, room for one"
        );
        assert_eq!(
            layer_row_words(&[2050]),
            [1, 2050],
            "a row past MAX_LAYERS is kept"
        );
        assert_eq!(
            layer_row_words(&[7, 9]),
            [2, 7, 9, 0],
            "padded to a power of two words"
        );
        let many: Vec<u32> = (0..100).collect();
        let words = layer_row_words(&many);
        assert_eq!(words[0], MAX_LAYERS, "no more layers than the cull visits");
        assert_eq!(words.len(), 128);
    }

    #[test]
    fn a_row_is_the_key_low_word_first_as_the_ready_table_lists_it() {
        let key = 0x0000_0004_0000_0003_0000_0002_0000_0001u128;
        assert_eq!(
            StoredTypeAtlas::of(Some(key)).key,
            ImpostorReadyRow::new(key, 0).key
        );
        assert_eq!(StoredTypeAtlas::of(Some(key)).key, [1, 2, 3, 4]);
        assert_eq!(StoredTypeAtlas::of(None).key, [0; 4], "no key: none");
        assert_eq!(std::mem::size_of::<StoredTypeAtlas>(), 16);
    }

    #[test]
    fn the_table_holds_each_layers_keys_at_its_offset_and_zero_elsewhere() {
        let rows = atlas_rows(&[
            LayerTypes {
                offset: 2,
                keys: vec![Some(5), None, Some(7)],
            },
            LayerTypes {
                offset: 0,
                keys: vec![Some(9)],
            },
        ]);
        let keys: Vec<[u32; 4]> = rows.iter().map(|row| row.key).collect();
        assert_eq!(keys.len(), 5, "up to the last type of any layer");
        assert_eq!(keys[0], StoredTypeAtlas::of(Some(9)).key);
        assert_eq!(keys[1], [0; 4], "a pool row no layer owns");
        assert_eq!(keys[2], StoredTypeAtlas::of(Some(5)).key);
        assert_eq!(keys[3], [0; 4], "a type whose atlas is not known");
        assert_eq!(keys[4], StoredTypeAtlas::of(Some(7)).key);
    }

    #[test]
    fn layers_that_share_a_range_write_one_table_and_an_empty_one_has_a_row() {
        let rows = atlas_rows(&[
            LayerTypes {
                offset: 4,
                keys: vec![Some(1), Some(2)],
            },
            LayerTypes {
                offset: 4,
                keys: vec![Some(1), Some(2)],
            },
        ]);
        assert_eq!(rows.len(), 6);
        assert_eq!(rows[5], StoredTypeAtlas::of(Some(2)));
        assert_eq!(atlas_rows(&[]).len(), 1, "a buffer is never empty");
    }

    #[test]
    fn a_bound_layer_gets_a_want_a_type_on_its_own_entity_and_a_gone_one_lets_go() {
        let mut world = World::new();
        let (a, b) = (world.spawn(), world.spawn());
        let mut wants = Wants::default();
        assert!(!wants.differs(&world), "no layer: nothing to do");
        // A layer whose file has not decoded yet has no types: nothing wanted.
        world.insert(a, FoliageVolume::default());
        assert!(!wants.differs(&world));

        world.insert(a, layer(11, &["assets/tree.mesh", "assets/rock.mesh"]));
        world.insert(b, layer(11, &["assets/tree.mesh", "assets/rock.mesh"]));
        assert!(wants.differs(&world));
        let layers = wants.apply(&mut world);
        assert_eq!(layers.len(), 2);
        assert!(
            world.get::<CanopyVolumes>(a).is_some() && world.get::<RayPlants>(a).is_some(),
            "offered to the ray scene"
        );
        let on_a = &world
            .get::<ImpostorWants>(a)
            .expect("wants on the layer's entity")
            .0;
        assert_eq!(on_a.len(), 2, "one a type, not one a plant");
        assert_eq!(on_a[0].mesh_asset(), "assets/tree.mesh");
        assert_eq!(on_a[1].mesh_asset(), "assets/rock.mesh");
        assert!(!wants.differs(&world), "nothing changed since");

        // The keys the host writes are what the publisher reads.
        on_a[0].publish(Some(42));
        assert_eq!(layers[0].wants[0].key(), Some(42));

        // A rewritten file is a new key: new wants, the old ones let go with the component.
        let before = world.get::<ImpostorWants>(a).unwrap().0[0].clone();
        world.insert(a, layer(12, &["assets/tree.mesh"]));
        assert!(wants.differs(&world));
        wants.apply(&mut world);
        let after = &world.get::<ImpostorWants>(a).unwrap().0;
        assert_eq!(after.len(), 1);
        assert!(!after[0].is(&before));

        // A layer gone (its component removed): its wants go.
        world.remove::<FoliageVolume>(b);
        assert!(wants.differs(&world));
        wants.apply(&mut world);
        assert!(world.get::<ImpostorWants>(b).is_none());
        assert!(
            world.get::<CanopyVolumes>(b).is_none() && world.get::<RayPlants>(b).is_none(),
            "taken back with the layer"
        );
        assert!(world.get::<ImpostorWants>(a).is_some());
    }

    /// Unloading a level or a frame despawns the whole object, not only its component: the host
    /// lets go of that layer and leaves the others.
    #[test]
    fn an_unloaded_layer_is_let_go_and_the_others_stay() {
        let mut world = World::new();
        let (a, b) = (world.spawn(), world.spawn());
        world.insert(a, layer(11, &["assets/tree.mesh"]));
        world.insert(b, layer(11, &["assets/tree.mesh"]));
        let mut wants = Wants::default();
        wants.apply(&mut world);

        world.despawn(b);
        assert!(wants.differs(&world));
        assert_eq!(wants.apply(&mut world).len(), 1);
        assert_eq!(wants.held.keys().collect::<Vec<_>>(), [&a]);
        assert!(world.get::<ImpostorWants>(a).is_some() && world.get::<RayPlants>(a).is_some());
        assert!(
            !wants.differs(&world),
            "nothing of the unloaded layer is left"
        );
    }

    /// A layer that draws its near plants with virtual geometry wants its meshes as composed plants (Clades),
    /// so the meshes' host derives and cooks a plant only for those; flipping the layer's switch remakes its
    /// wants though its file (its key) is the same.
    #[test]
    fn a_layer_that_draws_with_virtual_geometry_wants_its_meshes_as_composed_plants() {
        let mut world = World::new();
        let a = world.spawn();
        let classic = layer(31, &["assets/tree.mesh", "assets/rock.mesh"]);
        let types = Arc::clone(&classic.types);
        world.insert(a, classic);
        set_near(&mut world, a, Some(&types), false);
        let plain: Vec<OwnedGeometryWant> =
            world.get::<OwnedGeometryWants>(a).expect("wants").0.clone();
        assert!(plain.len() == 2 && plain.iter().all(|want| !want.wants_composed()));
        set_near(&mut world, a, Some(&types), true);
        let composed: Vec<OwnedGeometryWant> =
            world.get::<OwnedGeometryWants>(a).expect("wants").0.clone();
        assert!(composed.iter().all(OwnedGeometryWant::wants_composed));
        assert_eq!(
            composed[0].key(),
            plain[0].key(),
            "the same mesh: one holder either way"
        );
        set_near(&mut world, a, None, true);
        assert!(world.get::<OwnedGeometryWants>(a).is_none());

        let mut wants = Wants::default();
        wants.apply(&mut world);
        assert!(!wants.differs(&world));
        let mut on = layer(31, &["assets/tree.mesh", "assets/rock.mesh"]);
        on.virtual_geometry = true;
        world.insert(a, on);
        assert!(wants.differs(&world), "the same file, drawn another way");
        wants.apply(&mut world);
        assert!(!wants.differs(&world));
        // With `foliage.near_geometry` on (the default) the layer holds wants, and they are composed ones.
        if let Some(near) = world.get::<OwnedGeometryWants>(a) {
            assert!(near.0.iter().all(OwnedGeometryWant::wants_composed));
        }
    }

    /// Hiding the object, or a parent of it, takes the layer off the passes' list and its canopy off
    /// the ray scene, but keeps its wants, so showing it again loads nothing.
    #[test]
    fn a_hidden_layer_is_not_listed_and_keeps_what_it_loaded() {
        use pulsar_scene_model::attachments::ComponentOwner;
        use pulsar_scene_model::{Parent, Visibility};
        let mut world = World::new();
        let (parent, object, layer_entity) = (world.spawn(), world.spawn(), world.spawn());
        world.insert(object, Parent(parent));
        world.insert(layer_entity, layer(41, &["assets/tree.mesh"]));
        world.insert(layer_entity, ComponentOwner::new(object, true));
        let mut wants = Wants::default();
        assert_eq!(shown_rows(&wants.apply(&mut world)), [layer_entity.index()]);
        let first = world.get::<ImpostorWants>(layer_entity).unwrap().0[0].clone();
        assert!(world.get::<CanopyVolumes>(layer_entity).is_some());

        for hidden in [object, parent] {
            world.insert(
                hidden,
                Visibility {
                    visible: false,
                    locked: false,
                },
            );
            assert!(wants.differs(&world), "hiding is a change");
            let layers = wants.apply(&mut world);
            assert_eq!(layers.len(), 1, "still held");
            assert!(shown_rows(&layers).is_empty(), "nothing is visited");
            assert!(
                world.get::<CanopyVolumes>(layer_entity).is_none()
                    && world.get::<RayPlants>(layer_entity).is_none(),
                "nothing is traced"
            );
            assert!(
                world.get::<ImpostorWants>(layer_entity).unwrap().0[0].is(&first),
                "the atlas stays wanted"
            );
            assert!(!wants.differs(&world));

            world.insert(hidden, Visibility::default());
            assert!(wants.differs(&world), "showing is a change");
            assert_eq!(shown_rows(&wants.apply(&mut world)), [layer_entity.index()]);
            assert!(
                world.get::<CanopyVolumes>(layer_entity).is_some()
                    && world.get::<RayPlants>(layer_entity).is_some()
            );
            assert!(
                world.get::<ImpostorWants>(layer_entity).unwrap().0[0].is(&first),
                "not asked for again"
            );
        }
    }

    /// Another draw distance changes what the ray scene is offered and whether the cached shadows follow the
    /// eye, and nothing that was loaded; a hidden layer's does not count.
    #[test]
    fn a_draw_distance_makes_a_new_canopy_and_keeps_what_was_loaded() {
        use pulsar_scene_model::Visibility;
        let mut world = World::new();
        let a = world.spawn();
        let with = |ends: u32| {
            let mut volume = layer(43, &["assets/tree.mesh"]);
            volume.type_params = Arc::from([StoredTypeGpu {
                draw_ends: ends,
                ..Default::default()
            }]);
            volume
        };
        world.insert(a, with(0));
        let mut wants = Wants::default();
        assert!(!any_limited(&wants.apply(&mut world)));
        let first = world.get::<ImpostorWants>(a).unwrap().0[0].clone();
        let canopy = Arc::clone(&world.get::<CanopyVolumes>(a).unwrap().0);

        world.insert(a, with(helio_foliage_api::pack_draw_ends(128.0, 256.0)));
        assert!(wants.differs(&world));
        assert!(any_limited(&wants.apply(&mut world)));
        assert!(!wants.differs(&world));
        let limited = Arc::clone(&world.get::<CanopyVolumes>(a).unwrap().0);
        assert_ne!(limited.revision(), canopy.revision());
        assert!(world.get::<ImpostorWants>(a).unwrap().0[0].is(&first));

        world.insert(
            a,
            Visibility {
                visible: false,
                locked: false,
            },
        );
        assert!(!any_limited(&wants.apply(&mut world)));
    }

    /// A layer hidden when its file arrives is loaded but not listed.
    #[test]
    fn a_layer_hidden_from_the_start_is_wanted_but_not_listed() {
        use pulsar_scene_model::Visibility;
        let mut world = World::new();
        let a = world.spawn();
        world.insert(
            a,
            Visibility {
                visible: false,
                locked: false,
            },
        );
        world.insert(a, layer(42, &["assets/tree.mesh"]));
        let mut wants = Wants::default();
        let layers = wants.apply(&mut world);
        assert_eq!(layers.len(), 1);
        assert!(shown_rows(&layers).is_empty());
        assert!(world.get::<ImpostorWants>(a).is_some());
        assert!(world.get::<CanopyVolumes>(a).is_none());
    }

    /// A layer switched to Clades while it draws classically keeps doing so until every plant it
    /// asked for is resident; a layer that was never drawn classically does not.
    #[test]
    fn a_layer_switched_to_clades_draws_classically_until_they_are_resident() {
        let mut world = World::new();
        let (a, b) = (world.spawn(), world.spawn());
        let mut on = layer(41, &["assets/tree.mesh", "assets/rock.mesh"]);
        on.virtual_geometry = true;
        on.layer_flags = vec![LAYER_VIRTUAL_GEOMETRY];
        world.insert(a, layer(41, &["assets/tree.mesh", "assets/rock.mesh"]));
        world.insert(b, on.clone());
        let mut wants = Wants::default();
        wants.apply(&mut world);
        // `foliage.near_geometry` off: nothing is drawn classically, so there is nothing to keep.
        if !wants.near {
            return;
        }
        let flags = |world: &World, e| world.get::<FoliageVolume>(e).unwrap().layer_flags.clone();
        assert_eq!(
            flags(&world, b),
            vec![LAYER_VIRTUAL_GEOMETRY],
            "drawn as Clades from the start"
        );

        world.insert(a, on);
        wants.apply(&mut world);
        assert_eq!(
            flags(&world, a),
            vec![LAYER_VIRTUAL_GEOMETRY | LAYER_KEEP_CLASSIC]
        );
        let asked = world.get::<OwnedGeometryWants>(a).expect("wants").0.clone();
        asked[0].set_plant_ready(true);
        assert!(wants.landed().is_empty(), "one type of two is not enough");
        asked[1].set_plant_ready(true);
        let landed = wants.landed();
        assert_eq!(landed, vec![a]);
        wants.land(&mut world, &landed);
        assert_eq!(flags(&world, a), vec![LAYER_VIRTUAL_GEOMETRY]);
        assert!(wants.landed().is_empty());
    }

    /// Two viewports of one scene: a part that opens while the other waits for a switch's Clades
    /// keeps the wants on the layer's entity, so the first one still sees them land.
    #[test]
    fn a_second_renderer_keeps_the_wants_on_the_layer() {
        let mut world = World::new();
        let a = world.spawn();
        let meshes = ["assets/tree.mesh"];
        world.insert(a, layer(41, &meshes));
        let mut first = Wants::default();
        first.apply(&mut world);
        if !first.near {
            return;
        }
        let mut on = layer(41, &meshes);
        on.virtual_geometry = true;
        on.layer_flags = vec![LAYER_VIRTUAL_GEOMETRY];
        world.insert(a, on);
        first.apply(&mut world);
        let geometry = world.get::<OwnedGeometryWants>(a).expect("wants").0[0].clone();
        let atlas = world.get::<ImpostorWants>(a).expect("wants").0[0].clone();

        let mut second = Wants::default();
        let layers = second.apply(&mut world);
        assert!(world.get::<OwnedGeometryWants>(a).expect("wants").0[0].is(&geometry));
        assert!(world.get::<ImpostorWants>(a).expect("wants").0[0].is(&atlas));
        assert!(
            layers[0].wants[0].is(&atlas),
            "both read the same atlas keys"
        );
        geometry.set_plant_ready(true);
        assert_eq!(first.landed(), vec![a]);
    }

    /// An edit that writes the whole component (the assistant's tool, an undo) leaves the layer
    /// without its file until it is bound again. It keeps drawing classically all the same, also when
    /// that happens twice in a switch; another file in its place does not. Failed before: the layer
    /// came back as a new one, and its near plants drew as impostors until every Clade was cooked.
    #[test]
    fn a_layer_switched_by_a_whole_write_draws_classically_until_its_clades_are_resident() {
        let mut world = World::new();
        let a = world.spawn();
        let meshes = ["assets/tree.mesh", "assets/rock.mesh"];
        let clades = |key: u128| {
            let mut on = layer(key, &meshes);
            on.virtual_geometry = true;
            on.layer_flags = vec![LAYER_VIRTUAL_GEOMETRY];
            on
        };
        let unbound = FoliageVolume {
            virtual_geometry: true,
            ..Default::default()
        };
        let flags = |world: &World| world.get::<FoliageVolume>(a).unwrap().layer_flags.clone();
        world.insert(a, layer(41, &meshes));
        let mut wants = Wants::default();
        wants.apply(&mut world);
        if !wants.near {
            return;
        }
        for _ in 0..2 {
            world.insert(a, unbound.clone());
            assert!(wants.differs(&world));
            wants.apply(&mut world);
            world.insert(a, clades(41));
            assert!(wants.differs(&world));
            wants.apply(&mut world);
            assert_eq!(
                flags(&world),
                vec![LAYER_VIRTUAL_GEOMETRY | LAYER_KEEP_CLASSIC]
            );
        }
        for want in &world.get::<OwnedGeometryWants>(a).expect("wants").0 {
            want.set_plant_ready(true);
        }
        let landed = wants.landed();
        assert_eq!(landed, vec![a]);
        wants.land(&mut world, &landed);
        assert_eq!(flags(&world), vec![LAYER_VIRTUAL_GEOMETRY]);

        world.insert(a, layer(41, &meshes));
        wants.apply(&mut world);
        world.insert(a, unbound);
        wants.apply(&mut world);
        world.insert(a, clades(42));
        wants.apply(&mut world);
        assert_eq!(
            flags(&world),
            vec![LAYER_VIRTUAL_GEOMETRY],
            "another file was never drawn"
        );
    }

    /// The editor's component toggle (`attachments::set_enabled`) takes a layer out of the
    /// cull's list, and turning it back on brings it back.
    #[test]
    fn a_disabled_component_instance_draws_nothing() {
        use pulsar_scene_model::attachments::ComponentOwner;
        let mut world = World::new();
        let (object, layer_entity) = (world.spawn(), world.spawn());
        world.insert(layer_entity, layer(21, &["assets/tree.mesh"]));
        world.insert(layer_entity, ComponentOwner::new(object, true));
        let mut wants = Wants::default();
        assert_eq!(wants.apply(&mut world).len(), 1);

        world.insert(layer_entity, ComponentOwner::new(object, false));
        assert!(wants.differs(&world), "disabling is a change");
        assert!(
            wants.apply(&mut world).is_empty(),
            "a disabled layer is not visited"
        );
        assert!(
            world.get::<ImpostorWants>(layer_entity).is_none(),
            "and lets go of its wants"
        );

        world.insert(layer_entity, ComponentOwner::new(object, true));
        assert!(wants.differs(&world));
        assert_eq!(wants.apply(&mut world).len(), 1);
    }
}
