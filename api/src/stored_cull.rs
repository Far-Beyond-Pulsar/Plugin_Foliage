//! What the stored foliage cull publishes, for the passes that turn visible plants into draws.
//!
//! The cull tests cells, then the plants of the cells that survive, against the camera's
//! frustum and the depth pyramid, and lists the survivors once. Each drawer that follows (the
//! virtual-geometry run for plants near the camera, the impostor draw for far ones) reads the
//! list and writes the rows its own draw needs, so the cull knows nothing of how a plant is
//! drawn and no drawer re-tests visibility.

#[cfg(feature = "gpu")]
use crate::{StoredCell, StoredInstance};
use bytemuck::{Pod, Zeroable};

/// The visible plants: [`VISIBLE_CAPACITY`] [`StoredVisible`] entries.
#[cfg(feature = "gpu")]
pub const STORED_VISIBLE: helio_core::graph::ports::Contract<helio_core::graph::ports::Buffer> =
    helio_core::graph::ports::Contract::buffer(
        "foliage_stored_visible",
        helio_core::graph::ports::Layout {
            id: "helio.foliage.stored_visible",
            stride: std::mem::size_of::<StoredVisible>() as u64,
        },
    );
/// The list's counters ([`StoredCounters`]); the first word is also the drawers' indirect
/// dispatch count (`x`), followed by `y = 1`, `z = 1` ([`StoredCounters::dispatch`]).
#[cfg(feature = "gpu")]
pub const STORED_COUNTERS: helio_core::graph::ports::Contract<helio_core::graph::ports::Buffer> =
    helio_core::graph::ports::Contract::buffer(
        "foliage_stored_counters",
        helio_core::graph::ports::Layout {
            id: "helio.foliage.stored_counters",
            stride: std::mem::size_of::<StoredCounters>() as u64,
        },
    );

/// The near plants of the visible list, listed again on their own: a registry buffer of `u32`
/// words the cull writes beside [`STORED_VISIBLE`], so a stage that draws near plants only (the
/// virtual-geometry compose, the classic near stage) runs one lane a near plant and never scans
/// the whole list. [`STORED_NEAR_LIST_HEADER_WORDS`] header words, then up to
/// [`STORED_NEAR_LIST_CAPACITY`] entries, each the index in the visible list of a plant listed
/// with [`CLASS_NEAR`] set (the entry's class, depth bin and type are read there). The entries
/// are in no order; a frame the cull does not run keeps the list as it keeps the visible one.
///
/// Header words: [`STORED_NEAR_LIST_COUNT_WORD`] the entries written (never over the capacity),
/// [`STORED_NEAR_LIST_OVERFLOW_WORD`] the near plants that did not fit (they stay in the visible
/// list and are drawn by no reader of this one), the rest zero. The far plants need no list of
/// their own: they are the visible list's entries with [`CLASS_FAR`], counted in
/// [`StoredCounters::far`], and the points are its tail ([`StoredCounters::points`]).
///
/// While no cull writes the list its key is absent: a reader then scans the visible list by
/// class, as before.
#[cfg(feature = "gpu")]
pub const STORED_NEAR_LIST: helio_core::graph::ports::Contract<helio_core::graph::ports::Buffer> =
    helio_core::graph::ports::Contract::buffer(
        "foliage_stored_near_list",
        helio_core::graph::ports::Layout {
            id: "helio.u32",
            stride: 4,
        },
    );
/// Words before the first entry of [`STORED_NEAR_LIST`].
pub const STORED_NEAR_LIST_HEADER_WORDS: u32 = 4;
/// The header word holding the entries written.
pub const STORED_NEAR_LIST_COUNT_WORD: u32 = 0;
/// The header word counting near plants that found no room.
pub const STORED_NEAR_LIST_OVERFLOW_WORD: u32 = 1;
/// Entries [`STORED_NEAR_LIST`] holds (4 MiB with the header). A near plant is one drawn with its
/// geometry, so wider on screen than the size a far tier takes over at; a view holds far fewer of
/// those than it holds pixels, and a frame with more counts the rest as overflow.
pub const STORED_NEAR_LIST_CAPACITY: u32 = 1 << 20;
/// Bytes of [`STORED_NEAR_LIST`]: the header and every entry.
pub const STORED_NEAR_LIST_BYTES: u64 =
    (STORED_NEAR_LIST_HEADER_WORDS as u64 + STORED_NEAR_LIST_CAPACITY as u64) * 4;

const _: () = assert!(
    STORED_NEAR_LIST_COUNT_WORD < STORED_NEAR_LIST_HEADER_WORDS
        && STORED_NEAR_LIST_OVERFLOW_WORD < STORED_NEAR_LIST_HEADER_WORDS
);
const _: () = assert!(STORED_NEAR_LIST_CAPACITY <= VISIBLE_CAPACITY);

/// The component's per-type table ([`StoredTypeGpu`]): its pool, and `::handles` for the
/// layer's range in it. The instances and cells pools are the component's own.
#[cfg(feature = "gpu")]
pub const STORED_TYPES: helio_core::BufferContract<StoredTypeGpu> =
    helio_core::BufferContract::new("foliage_stored_types");
/// The component's packed plants ([`StoredInstance`]).
#[cfg(feature = "gpu")]
pub const STORED_INSTANCES: helio_core::BufferContract<StoredInstance> =
    helio_core::BufferContract::new("foliage_stored_instances");
/// The component's cells ([`StoredCell`]).
#[cfg(feature = "gpu")]
pub const STORED_CELLS: helio_core::BufferContract<StoredCell> =
    helio_core::BufferContract::new("foliage_stored_cells");
#[cfg(feature = "gpu")]
pub const STORED_TYPES_BUFFER: &str = STORED_TYPES.name();
#[cfg(feature = "gpu")]
pub const STORED_INSTANCES_BUFFER: &str = STORED_INSTANCES.name();
#[cfg(feature = "gpu")]
pub const STORED_CELLS_BUFFER: &str = STORED_CELLS.name();

/// Each pool's per-row `{offset, count}` table (`VarLenHandle`s): a layer's range in the pool.
#[cfg(feature = "gpu")]
pub const STORED_INSTANCES_HANDLES: helio_core::BufferContract<[u32; 2]> =
    helio_core::BufferContract::new("foliage_stored_instances::handles");
#[cfg(feature = "gpu")]
pub const STORED_CELLS_HANDLES: helio_core::BufferContract<[u32; 2]> =
    helio_core::BufferContract::new("foliage_stored_cells::handles");
#[cfg(feature = "gpu")]
pub const STORED_TYPES_HANDLES: helio_core::BufferContract<[u32; 2]> =
    helio_core::BufferContract::new("foliage_stored_types::handles");

/// Entries the visible list holds. A frame with more drops the rest and counts them in
/// [`StoredCounters::overflow`]; 16 bytes each, so 64 MiB.
pub const VISIBLE_CAPACITY: u32 = 1 << 22;
/// Layers (component rows) the cull covers a frame.
pub const MAX_LAYERS: u32 = 64;
/// Cells a layer may have: a thread each in the first pass (one workgroup of 64 a 64 cells, most of them
/// ending at once on a smaller layer). A file with more does not load (`foliage_component::stored::load`):
/// 23 km of 128 m cells is 32 400. It was 8 192 (11.5 km) and a 15 km file loaded and lost every cell past
/// that silently: the reference layout forest had no trees in its last third.
pub const MAX_CELLS_PER_LAYER: u32 = 32768;

/// One type of plant, as the cull needs it: the size to test, and where the drawers find its
/// geometry. 24 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct StoredTypeGpu {
    /// Radius of a sphere around the plant at scale 1, from its base, metres.
    pub radius: f32,
    /// Height of the plant at scale 1, metres.
    pub height: f32,
    /// Where its plants stop being drawn ([`pack_draw_ends`]); 0: at no distance.
    pub draw_ends: u32,
    /// `helio_mesh_api::INSTANCE_FLAG_*` bits every row drawn for a plant of the type carries
    /// (`INSTANCE_FLAG_NO_DECALS` of a volume that takes none).
    pub flags: u32,
    /// How much its plants lean in the level's wind, times `foliage.stored_sway` (1: as authored, 0: still).
    pub sway: f32,
    /// `STORED_TYPE_*` bits: what the volume chose for the plants, never carried by a drawn row.
    pub options: u32,
}

/// [`StoredTypeGpu::options`]: its plants cast no shadow.
pub const STORED_TYPE_NO_SHADOW: u32 = 1;

const _: () = assert!(std::mem::size_of::<StoredTypeGpu>() == 24);
// SAFETY: six plain words, no padding (the size assert above), every bit pattern valid.
unsafe impl pulsar_scenedb::Pod for StoredTypeGpu {}

/// The farthest draw distance a type can have, metres.
pub const MAX_DRAW_DISTANCE: f32 = 65535.0;

/// Where a type's plants leave the picture, as [`StoredTypeGpu::draw_ends`] holds it: the distance the first of
/// them leaves at in the low half, the one all have left at in the high half, in whole metres. 0 for a
/// `draw_distance` of 0 (or no number): no limit. A `fade_start` past the end, or no number: they all leave at
/// the end.
pub fn pack_draw_ends(fade_start: f32, draw_distance: f32) -> u32 {
    if draw_distance.is_nan() || draw_distance <= 0.0 {
        return 0;
    }
    let end = draw_distance.clamp(1.0, MAX_DRAW_DISTANCE).round();
    let start = if fade_start >= 0.0 {
        fade_start.min(end).round()
    } else {
        end
    };
    start as u32 | (end as u32) << 16
}

/// What [`pack_draw_ends`] packed: where the first plant leaves and where all have, `None` without a limit.
pub fn draw_ends(packed: u32) -> Option<[f32; 2]> {
    (packed != 0).then_some([(packed & 0xffff) as f32, (packed >> 16) as f32])
}

/// A plant's rank in 0..65536: a hash of its first slot in the instances pool. Twin of `stored_rank` in
/// `stored_visible.wgsl`.
pub fn plant_rank(instance: u32) -> u32 {
    let h = instance
        .wrapping_mul(747_796_405)
        .wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) & 0xffff
}

/// The distance a plant (its first slot in the instances pool) is drawn to, `None` without a limit: its own
/// place between the two of [`draw_ends`], so a kind thins out over its fade, plant by plant. Every reader (the
/// cull, the sun's shadow faces, the sun tracer) has the same one. Twin of `stored_draw_end`.
pub fn plant_draw_end(packed: u32, instance: u32) -> Option<f32> {
    let rank = plant_rank(instance.wrapping_mul(31337).wrapping_add(5)) as f32;
    draw_ends(packed).map(|[start, end]| start + (end - start) * ((rank + 0.5) / 65536.0))
}

/// The share of a kind's plants still drawn `away` metres from the eye: 1 up to the fade, 0 from its end.
pub fn share_drawn(packed: u32, away: f32) -> f32 {
    match draw_ends(packed) {
        None => 1.0,
        Some([_, end]) if away >= end => 0.0,
        Some([start, end]) => ((end - away) / (end - start).max(1e-3)).min(1.0),
    }
}

/// A plant that survived the cull. 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct StoredVisible {
    /// The plant's first slot in the instances pool.
    pub instance: u32,
    /// Its cell's index in the cells pool.
    pub cell: u32,
    /// The layer (the component's row), for its type table and, later, its transform.
    pub layer: u32,
    /// `kind | class << 16 | depth_bin << 20 | octave << 26`: the type in the layer's table, the
    /// [`CLASS_NEAR`] and [`CLASS_FAR`] bits, the plant's depth bin ([`depth_bin_of_distance`]) and the
    /// octave of its width on screen ([`size_octave`]).
    pub kind_class: u32,
}

const _: () = assert!(std::mem::size_of::<StoredVisible>() == 16);

/// Where the depth bin and the size octave sit in [`StoredVisible::kind_class`].
pub const DEPTH_BIN_SHIFT: u32 = 20;
pub const SIZE_SHIFT: u32 = 26;
/// Depth bins: fine, fixed distance steps. The expansion groups them into the impostor drawer's
/// draw bands each frame so that every band holds as many plants (`stored_expand.wgsl`, `cs_policy`):
/// the distance a band ends at follows what the camera sees, from a walk among trees to a view
/// over the whole forest, which fixed edges cannot.
pub const DEPTH_BINS: u32 = 64;
/// The nearest depth bin ends at this many metres; each bin after it is [`DEPTH_BIN_LOG2`] octaves
/// deeper (1.15 times), so the last bin starts past 40 km.
pub const DEPTH_BIN_FIRST_METRES: f32 = 8.0;
pub const DEPTH_BIN_LOG2: f32 = 0.2;

/// The depth bin of a plant `away` metres from the eye: 0 inside [`DEPTH_BIN_FIRST_METRES`], then one
/// more every [`DEPTH_BIN_LOG2`] octaves, at most [`DEPTH_BINS`] - 1. Twin of `stored_depth_bin_of` in
/// `stored_visible.wgsl`.
pub fn depth_bin_of_distance(away: f32) -> u32 {
    ((away.max(1e-3) / DEPTH_BIN_FIRST_METRES).log2() / DEPTH_BIN_LOG2 + 1.0)
        .floor()
        .clamp(0.0, (DEPTH_BINS - 1) as f32) as u32
}

/// The octave of a plant's width in pixels: `floor(log2(pixels))`, 0 below 2 pixels, at most 15.
/// Twin of `stored_size_octave` in `stored_visible.wgsl`.
pub fn size_octave(pixels: f32) -> u32 {
    pixels.max(1.0).log2().floor().clamp(0.0, 15.0) as u32
}

/// A bit of [`StoredVisible::class`]: the plant draws with its geometry (close enough, or within
/// the impostor switch's dissolve band, where both bits are set).
pub const CLASS_NEAR: u32 = 1;
/// A bit of [`StoredVisible::class`]: the plant draws as an impostor (far enough, or within the band).
pub const CLASS_FAR: u32 = 2;

impl StoredVisible {
    pub fn kind(&self) -> u32 {
        self.kind_class & 0xffff
    }
    /// The [`CLASS_NEAR`] and [`CLASS_FAR`] bits.
    pub fn class(&self) -> u32 {
        (self.kind_class >> 16) & (CLASS_NEAR | CLASS_FAR)
    }
    /// The depth bin ([`depth_bin_of_distance`]).
    pub fn depth_bin(&self) -> u32 {
        (self.kind_class >> DEPTH_BIN_SHIFT) & (DEPTH_BINS - 1)
    }
    /// The octave of the plant's width on screen ([`size_octave`]).
    pub fn octave(&self) -> u32 {
        (self.kind_class >> SIZE_SHIFT) & 0xf
    }
}

/// The counters the cull writes. 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct StoredCounters {
    /// Plants listed (also the indirect dispatch's `x` workgroups when a drawer runs one lane a
    /// plant, rounded up by the drawer's own args pass).
    pub visible: u32,
    /// Plants that passed but did not fit in [`VISIBLE_CAPACITY`].
    pub overflow: u32,
    /// Cells that passed the cell test.
    pub cells: u32,
    /// Cells tested.
    pub cells_tested: u32,
    /// Plants tested.
    pub tested: u32,
    /// Plants listed with [`CLASS_NEAR`] set.
    pub near: u32,
    /// Plants listed with [`CLASS_FAR`] set.
    pub far: u32,
    /// Far points listed from the end of the visible list (`CLASS_FAR`, under the handover size).
    pub points: u32,
}

const _: () = assert!(std::mem::size_of::<StoredCounters>() == 32);

/// The key of the impostor atlas of each type of a layer, indexed like the type table
/// ([`STORED_TYPES`]: the layer's range of the pool, plus the type): 16 bytes.
///
/// Not part of the component's write-once type table: which atlas a type has is known only
/// once its mesh is loaded, and what an atlas slot is differs per renderer. The slot is
/// found on the GPU from this key in `impostor_ready` (`helio_mesh_api::IMPOSTOR_READY`),
/// so a type whose atlas is not resident draws nothing as an impostor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StoredTypeAtlas {
    /// The atlas's content key, low word first; all zero: none.
    pub key: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredTypeAtlas>() == 16);

impl StoredTypeAtlas {
    /// The row of an atlas of `key` (low word first, as `helio_mesh_api::ImpostorReadyRow`
    /// lists it); all zero for a type with none.
    pub fn of(key: Option<u128>) -> Self {
        let key = key.unwrap_or(0);
        Self {
            key: [
                key as u32,
                (key >> 32) as u32,
                (key >> 64) as u32,
                (key >> 96) as u32,
            ],
        }
    }
}

/// The per-type atlas keys ([`StoredTypeAtlas`]): a buffer the type's owner publishes,
/// row for row with the type table's pool.
#[cfg(feature = "gpu")]
pub const STORED_TYPE_ATLAS: helio_core::BufferContract<StoredTypeAtlas> =
    helio_core::BufferContract::new("foliage_stored_type_atlas");

/// The stored layers the cull visits, as a list: word 0 the count, then the rows (entity indices,
/// the index into every pool's `::handles` table) of the layers. A layer's row is its entity's
/// index, so it can be any number a level has entities; the list lets the cull find a layer
/// without a bound on that number (only on how many layers there are, [`MAX_LAYERS`]).
/// Published by the layers' owner next to the type atlas keys.
#[cfg(feature = "gpu")]
pub const STORED_LAYER_ROWS: helio_core::BufferContract<u32> =
    helio_core::BufferContract::new("foliage_stored_layer_rows");

/// [`STORED_LAYER_ROWS`] under a second name, published only while a type of a listed layer has a draw distance
/// ([`StoredTypeGpu::draw_ends`]). Its presence is what it says: cached shadows then depend on where the eye is,
/// and without it they do not.
#[cfg(feature = "gpu")]
pub const STORED_LIMITED_ROWS: helio_core::BufferContract<u32> =
    helio_core::BufferContract::new("foliage_stored_limited_rows");

/// The drawn-as-impostor draws of the stored plants (`DrawIndirectArgs`, one a atlas slot),
/// published by the expansion for whoever draws them.
#[cfg(feature = "gpu")]
pub const STORED_IMPOSTOR_ARGS: helio_core::graph::ports::Contract<
    helio_core::graph::ports::Buffer,
> = helio_core::graph::ports::Contract::buffer(
    "foliage_stored_impostor_args",
    helio_core::graph::ports::Layout {
        id: "helio.draw_indirect",
        stride: 16,
    },
);

/// The far points' compute raster: the nearest depth of each pixel, and its plant.
#[cfg(feature = "gpu")]
pub const STORED_POINTS_DEPTH: helio_core::graph::ports::Contract<
    helio_core::graph::ports::Buffer,
> = helio_core::graph::ports::Contract::buffer(
    "foliage_stored_points_depth",
    helio_core::graph::ports::Layout {
        id: "helio.u32",
        stride: 4,
    },
);
#[cfg(feature = "gpu")]
pub const STORED_POINTS_PIXELS: helio_core::graph::ports::Contract<
    helio_core::graph::ports::Buffer,
> = helio_core::graph::ports::Contract::buffer(
    "foliage_stored_points_pixels",
    helio_core::graph::ports::Layout {
        id: "helio.u32",
        stride: 4,
    },
);

/// The far field's debug views of stored plants (slice 5b), ids after the near field's `158..=161`
/// (`debug_views`; `140..=157` are the meshes'). Reserved only: nothing paints or advertises them
/// yet. Near/far class is `debug_views::NEAR_FAR_CLASS`.
pub mod far_debug_views {
    /// Plants coloured by type (the type row's index in its layer).
    pub const TYPE: u32 = 162;
    /// Plants coloured by the cell they are stored in.
    pub const CELL: u32 = 163;
    /// Far plants coloured by the atlas slot they draw from (a plant whose type has no atlas yet: black).
    pub const ATLAS_SLOT: u32 = 164;
    /// Far plants listed and plants without an atlas (the `W_LISTED` / `W_NO_ATLAS` counters).
    pub const FAR_COUNTS: u32 = 165;
}

/// A selected plant, as the editor's selection mask draws it: the layer's row, the cell among the
/// layer's cells, the plant among the cell's, and its type among the layer's types.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StoredSelected {
    pub layer: u32,
    pub cell: u32,
    pub place: u32,
    pub kind: u32,
}

/// The selected plants ([`StoredSelected`]), those of one draw together. Published by the layers'
/// owner only while a plant is selected.
#[cfg(feature = "gpu")]
pub const STORED_SELECTED: helio_core::BufferContract<StoredSelected> =
    helio_core::BufferContract::new("foliage_stored_selected");
/// One `DrawIndexedIndirect` a type of a layer with selected plants, its instances the
/// [`STORED_SELECTED`] rows from its first instance; unused rows at the end are zero.
#[cfg(feature = "gpu")]
pub const STORED_SELECTED_DRAWS: helio_core::BufferContract<[u32; 5]> =
    helio_core::BufferContract::new("foliage_stored_selected_draws");

/// Marker opting a shader into [`STORED_VISIBLE_SNIPPET`].
pub const STORED_VISIBLE_MARKER: &str = "//!use helio_foliage_stored_visible";
/// [`StoredTypeGpu`], [`StoredVisible`], [`StoredTypeAtlas`], the class bits and the
/// counters' words, as WGSL.
#[cfg(feature = "gpu")]
pub const STORED_VISIBLE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(STORED_VISIBLE_MARKER, "shaders/stored_visible.wgsl");

/// The component's per-layer flags (one `u32` a layer, found through the pool's `::handles`,
/// [`LAYER_VIRTUAL_GEOMETRY`]).
/// A column of its own, so the cull reads a layer's choice with one load, and the render graph
/// sees (`SceneContent::holds_rows`) whether any layer draws near plants with virtual geometry:
/// every flag zero is a column of dead rows, and the virtual-geometry run is not scheduled.
#[cfg(feature = "gpu")]
pub const STORED_LAYER_FLAGS: helio_core::BufferContract<u32> =
    helio_core::BufferContract::new("foliage_stored_layer_flags");
#[cfg(feature = "gpu")]
pub const STORED_LAYER_FLAG_HANDLES: helio_core::BufferContract<[u32; 2]> =
    helio_core::BufferContract::new("foliage_stored_layer_flags::handles");
/// A bit of the layer's flags: draw its near plants with virtual geometry. Off: the layer's plants
/// draw as impostors at every distance, no geometry is asked of the meshes' host for its types,
/// and nothing of it enters the virtual-geometry run.
pub const LAYER_VIRTUAL_GEOMETRY: u32 = 1;
/// A bit of the layer's flags, beside [`LAYER_VIRTUAL_GEOMETRY`]: the layer was switched to virtual
/// geometry while it drew its near plants with the classic drawer, and goes on doing so until the
/// Clades of its types are resident. The foliage host sets and clears it.
pub const LAYER_KEEP_CLASSIC: u32 = 2;

/// The key of the geometry of each type of a layer (`helio_mesh_api::owned_geometry_key` of its
/// mesh and materials), indexed like the type table. 16 bytes; content-interned with the file,
/// as the type table is: the key depends on the file alone. The slot, sections and materials of
/// that key are the meshes' rows (`helio_mesh_api::OWNED_GEOMETRY`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StoredTypeGeometry {
    /// The key, low word first; zero: none.
    pub key: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredTypeGeometry>() == 16);
// SAFETY: four plain words, no padding (the size assert above), every bit pattern valid.
unsafe impl pulsar_scenedb::Pod for StoredTypeGeometry {}

impl StoredTypeGeometry {
    /// The row of the geometry key `key`.
    pub fn new(key: u128) -> Self {
        Self {
            key: [
                key as u32,
                (key >> 32) as u32,
                (key >> 64) as u32,
                (key >> 96) as u32,
            ],
        }
    }
}

/// The per-type geometry keys ([`StoredTypeGeometry`]): the component's column, row for row with
/// the type table's pool (`::handles` for a layer's range).
#[cfg(feature = "gpu")]
pub const STORED_TYPE_GEOMETRY: helio_core::BufferContract<StoredTypeGeometry> =
    helio_core::BufferContract::new("foliage_stored_type_geometry");
#[cfg(feature = "gpu")]
pub const STORED_TYPE_GEOMETRY_BUFFER: &str = STORED_TYPE_GEOMETRY.name();

/// Marker opting a shader into [`STORED_LAYERS_SNIPPET`].
pub const STORED_LAYERS_MARKER: &str = "//!use helio_foliage_stored_layers";
/// `stored_layer_draws_vg`: whether a layer draws its near plants with virtual geometry. The reader
/// declares `layer_flags` and `layer_flag_handles` and includes the stored-visible snippet.
#[cfg(feature = "gpu")]
pub const STORED_LAYERS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(STORED_LAYERS_MARKER, "shaders/stored_layers.wgsl");

/// Marker opting a shader into [`STORED_ATLAS_SNIPPET`].
pub const STORED_ATLAS_MARKER: &str = "//!use helio_foliage_stored_atlas";
/// `stored_atlas_slot`: the resident atlas of a plant's type. The reader declares `type_handles`,
/// `type_atlas` and `ready` and includes the stored-visible and `mesh_impostor_ready` snippets.
#[cfg(feature = "gpu")]
pub const STORED_ATLAS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(STORED_ATLAS_MARKER, "shaders/stored_atlas.wgsl");

/// Marker opting a shader into [`STORED_SWAY_SNIPPET`].
pub const STORED_SWAY_MARKER: &str = "//!use helio_foliage_stored_sway";
/// How a stored plant leans in the level's wind (`stored_lean`, `stored_lean_model`,
/// `stored_lean_normal`). Needs [`crate::SWAY_SNIPPET`].
#[cfg(feature = "gpu")]
pub const STORED_SWAY_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(STORED_SWAY_MARKER, "shaders/stored_sway.wgsl");

/// The most a stored plant leans (metres a metre of height): `STORED_SWAY_MAX_LEAN` of the sway
/// snippet, what the stored cull pads its bounds by while a wind blows.
pub const STORED_SWAY_MAX_LEAN: f32 = 0.08;

/// Marker opting a shader into [`STORED_GEOMETRY_SNIPPET`].
pub const STORED_GEOMETRY_MARKER: &str = "//!use helio_foliage_stored_geometry";
/// `stored_ready_geometry` and `stored_classic_geometry`: the meshes' geometry row of a plant's
/// type when its asset is resident.
/// The reader declares `type_handles`, `type_geometry` and `owned_geometry` and
/// includes the stored-visible, `mesh_owned_geometry` and `mesh_impostor_ready` snippets.
#[cfg(feature = "gpu")]
pub const STORED_GEOMETRY_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!(STORED_GEOMETRY_MARKER, "shaders/stored_geometry.wgsl");

/// Debug view ids reserved for the near field (category "Stored Foliage"; `158..=165` is ours,
/// `140..=157` are the meshes'). Reserved only: nothing paints or advertises them yet, so no menu
/// lists them. The class and the dissolve band of a near plant are already painted by the meshes'
/// "Representation" (`140`) and "Switch band" (`141`) views, which the VG shade honours.
pub mod debug_views {
    /// Near or far, per plant, as the cull classed it.
    pub const NEAR_FAR_CLASS: u32 = 158;
    /// Which layers opted in to virtual geometry (`virtual_geometry`).
    pub const VG_OPT_IN_LAYERS: u32 = 159;
    /// Near plants listed this frame against the run's capacity.
    pub const NEAR_PLANT_COUNT: u32 = 160;
    /// Rows written per plant (one per material section).
    pub const SECTION_ROWS: u32 = 161;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The near list's words in the snippet are the Rust ones (the snippet is validated with its
    /// readers by the features' shader tests; here its constants are read as text).
    #[test]
    fn the_snippet_names_the_near_list_words_as_the_rust_does() {
        let source = include_str!("shaders/stored_visible.wgsl");
        let constant = |name: &str| -> u32 {
            let declared = format!("const {name}: u32 = ");
            let at = source
                .find(&declared)
                .unwrap_or_else(|| panic!("no {name}"))
                + declared.len();
            let digits: String = source[at..]
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            assert!(
                source[at + digits.len()..].starts_with("u;"),
                "{name} is a u32 literal"
            );
            digits
                .parse()
                .unwrap_or_else(|_| panic!("{name} has no value"))
        };
        assert_eq!(
            constant("STORED_NEAR_LIST_HEADER_WORDS"),
            STORED_NEAR_LIST_HEADER_WORDS
        );
        assert_eq!(
            constant("STORED_NEAR_LIST_COUNT_WORD"),
            STORED_NEAR_LIST_COUNT_WORD
        );
        assert_eq!(
            constant("STORED_NEAR_LIST_OVERFLOW_WORD"),
            STORED_NEAR_LIST_OVERFLOW_WORD
        );
        assert_eq!(
            constant("STORED_NEAR_LIST_CAPACITY"),
            STORED_NEAR_LIST_CAPACITY
        );
        assert_eq!(STORED_NEAR_LIST_BYTES, 4 * 1024 * 1024 + 16);
    }

    #[test]
    fn draw_ends_are_whole_metres_and_nothing_is_no_limit() {
        for none in [(0.0, 0.0), (50.0, 0.0), (0.0, -1.0), (0.0, f32::NAN)] {
            assert_eq!(pack_draw_ends(none.0, none.1), 0, "{none:?}");
        }
        let packed = |start, end| draw_ends(pack_draw_ends(start, end)).expect("a limit");
        assert_eq!(packed(128.0, 256.0), [128.0, 256.0]);
        assert_eq!(
            packed(300.0, 256.0),
            [256.0, 256.0],
            "a fade past the end is none"
        );
        assert_eq!(packed(f32::NAN, 256.0), [256.0, 256.0]);
        assert_eq!(packed(0.0, 0.2), [0.0, 1.0], "a limit never rounds to none");
        assert_eq!(packed(0.0, f32::INFINITY), [0.0, MAX_DRAW_DISTANCE]);
    }

    /// Each plant leaves at its own distance inside the fade, evenly over it: the share still drawn is the one
    /// the canopy volumes are scaled by.
    #[test]
    fn plants_leave_one_by_one_over_the_fade() {
        assert_eq!(plant_draw_end(0, 7), None);
        assert_eq!(share_drawn(0, 1e9), 1.0);
        let packed = pack_draw_ends(128.0, 256.0);
        let own: Vec<f32> = (0..20_000)
            .map(|i| plant_draw_end(packed, i).unwrap())
            .collect();
        assert!(own.iter().all(|end| (128.0..=256.0).contains(end)));
        for away in [100.0, 128.0, 160.0, 192.0, 240.0, 256.0, 400.0] {
            let drawn = own.iter().filter(|&&end| away < end).count() as f32 / own.len() as f32;
            assert!(
                (drawn - share_drawn(packed, away)).abs() < 0.02,
                "{away} m: {drawn}"
            );
        }
        let hard = pack_draw_ends(256.0, 256.0);
        assert_eq!(plant_draw_end(hard, 3), Some(256.0));
        assert_eq!(
            (share_drawn(hard, 255.9), share_drawn(hard, 256.0)),
            (1.0, 0.0)
        );
    }
}
