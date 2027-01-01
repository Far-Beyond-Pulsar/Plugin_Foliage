//! The `RenderPass` implementation: buffers, pipelines and the dispatches.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::{
    plan_bands, FoliageQuality, FoliageRange, GpuBladeInstance, GpuFoliageBands, GpuFoliageLayer,
    GpuFoliageTile, GpuFoliageType, GpuGroundArgs, GpuGroundHit, GpuGroundQuery, GpuTileFrame,
    GroundLink, PlaneGround, TileState, FOLIAGE_BAND_TILES, FOLIAGE_MAX_INTERACTORS,
    FOLIAGE_TILE_SIZE_METERS,
};
use glam::DVec3;
use helio_core::graph::ports::{Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::{depth, wind as frame_wind};
use wgpu::util::DeviceExt;

use crate::lazy_buffer::{foliage_present, LazyBuffer};
use crate::residency::TileRing;
use crate::uniforms::{FoliageCullUniforms, PlaceUniforms};
use crate::{
    COUNTER_PLACED_BLADES, COUNTER_PLACEMENT_OVERFLOW, COUNTER_VISIBLE_OVERFLOW,
    DEFAULT_WPO_EXTENT_METERS, FOLIAGE_COUNTER_COUNT, FOLIAGE_LOD_FADE_BAND_METERS,
    FOLIAGE_LOD_VERTEX_COUNTS, FOLIAGE_VISIBLE_PER_LOD_CAPACITY,
};

const TILE_BYTES: u64 = std::mem::size_of::<GpuFoliageTile>() as u64;
const BLADE_BYTES: u64 = std::mem::size_of::<GpuBladeInstance>() as u64;
const TYPE_BYTES: u64 = std::mem::size_of::<GpuFoliageType>() as u64;
const LAYER_BYTES: u64 = std::mem::size_of::<GpuFoliageLayer>() as u64;
const FRAME_BYTES: u64 = std::mem::size_of::<GpuTileFrame>() as u64;

/// How far over the eye's height along a tile's up a ground query starts, and how far
/// under it it ends: ground within this band of the eye's height is found, which a reach
/// of a few hundred metres never leaves outside cliffs that tall.
/// The snippets `foliage_place.wgsl` is compiled with (the pass and the
/// shader validation test share this list, so they cannot drift).
pub const PLACE_SNIPPETS: [helio_core::shader::ShaderSnippet; 3] = [
    crate::COMMON_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    crate::GROUND_SNIPPET,
];
/// The snippets `foliage_interactors.wgsl` is compiled with.
pub const INTERACTOR_SNIPPETS: [helio_core::shader::ShaderSnippet; 2] = [
    helio_scene_join::SCENE_JOIN_COMMON_SNIPPET,
    helio_foliage_api::PRESS_SNIPPET,
];
/// The snippets `foliage_cull.wgsl` is compiled with.
pub const CULL_SNIPPETS: [helio_core::shader::ShaderSnippet; 7] = [
    crate::COMMON_SNIPPET,
    helio_frame_api::sampling::HASH_SNIPPET,
    crate::VISIBILITY_SNIPPET,
    crate::GROUND_SNIPPET,
    helio_portal_api::PORTAL_CHAIN_SNIPPET,
    frame_wind::SNIPPET,
    helio_foliage_api::SWAY_SNIPPET,
];
/// The snippets `foliage_wind_resolve.wgsl` is compiled with.
const WIND_RESOLVE_SNIPPETS: [helio_core::shader::ShaderSnippet; 3] = [
    frame_wind::SNIPPET,
    frame_wind::RESOLVE_SNIPPET,
    helio_foliage_api::WIND_SNIPPET,
];
const SEARCH_ABOVE_METRES: f32 = 256.0;
const SEARCH_BELOW_METRES: f32 = 512.0;

/// Densest ground assumed when the pass is not sized for one, in tufts a square metre.
const DEFAULT_TUFTS_PER_M2: f32 = 8.0;

/// Queries one frame may ask the ground (a few far tiles, or many near ones).
const QUERY_CAPACITY: u32 = 1 << 16;

/// Tiles one frame may queue, placed and queried each.
const MAX_QUEUED_TILES: u32 = 64;

/// What placement reads, and what it publishes for the draws and the ground.
#[derive(Clone, Copy)]
pub struct PlacePorts {
    types: Port<Buffer>,
    layers: Port<Buffer>,
    interactors: Port<Buffer>,
    wind: Port<Buffer>,
    level_wind: Port<Buffer>,
    sources: Port<Buffer>,
    hiz: Opt<Texture>,
    portal_chains: Opt<Buffer>,
    portal_stages: Opt<Buffer>,
    live_chains: Opt<Value<Vec<helio_portal_api::LiveChain>>>,
    /// Orders the draws after placement: the buffers themselves are shared at construction.
    draws: Port<Value<()>>,
    queries: Port<Buffer>,
    hits: Port<Buffer>,
    ground_args: Port<Buffer>,
}

impl Ports for PlacePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            types: io.scene(helio_foliage_api::FOLIAGE_TYPES),
            layers: io.scene(helio_foliage_api::FOLIAGE_LAYERS),
            interactors: io.scene(helio_foliage_api::FOLIAGE_INTERACTORS),
            wind: io.scene(helio_foliage_api::FOLIAGE_WIND),
            level_wind: io.optional(frame_wind::FRAME.name, frame_wind::FRAME),
            sources: io.scene(helio_foliage_api::FOLIAGE_SOURCES),
            // The pyramid of the last frame's depth, built before placement runs.
            hiz: io.maybe("hiz", depth::HIZ),
            portal_chains: io.maybe("portal_chains", helio_portal_api::PORTAL_CHAINS),
            portal_stages: io.maybe("portal_stages", helio_portal_api::PORTAL_STAGES),
            live_chains: io.maybe("portal_live_chains", helio_portal_api::PORTAL_LIVE_CHAINS),
            draws: io.publish("foliage_draws", helio_foliage_api::FOLIAGE_DRAWS),
            queries: io.publish("ground_queries", helio_foliage_api::GROUND_QUERIES),
            hits: io.publish("ground_hits", helio_foliage_api::GROUND_HITS),
            ground_args: io.publish("ground_args", helio_foliage_api::GROUND_ARGS),
        }
    }
}

/// Tiles one band's ring hands out a frame.
const BAND_TILES_PER_FRAME: u32 = 8;

/// Tallest foliage the bounds allow for, metres: the tallest authored plant grown by the
/// far bands' growth.
const MAX_FOLIAGE_HEIGHT: f32 = 1.5;

/// A tile whose ground was asked last frame: placed this frame from the answers if its
/// slot still holds it.
#[derive(Clone, Copy, Debug)]
struct Asked {
    /// Its eye set.
    set: usize,
    band: usize,
    slot: u32,
    coord: [i32; 2],
    /// Its first query.
    first: u32,
}

/// One place foliage keeps resident around: the bands' rings around an eye, on the
/// ground's chart there. Set 0 follows the camera; the others follow what portal chains
/// show (`helio_portal_api::PORTAL_LIVE_CHAINS`), each holding its own slots and slabs
/// (one set of the band table after another in the tile table and the arena).
struct EyeSet {
    rings: Vec<TileRing>,
    /// The chart its resident tiles lie on.
    chart: Option<u64>,
    /// The world eye its rings follow; `None` until it first follows one.
    eye: Option<DVec3>,
    /// The route it follows (a set after the first), while that route is live.
    key: Option<u64>,
}

/// Hard ceiling on the foliage type table.
///
/// `GpuBladeInstance` stores the type id in 8 bits, so 256 is not a budget choice — it is
/// the representable maximum.
pub const MAX_FOLIAGE_TYPES: u32 = 256;

/// Hard ceiling on the foliage layer table (a budget: the layer id is not packed into any
/// record). The placement shader loops over the table once per candidate.
pub const MAX_FOLIAGE_LAYERS: u32 = 64;

/// Compute workgroup size shared by `cs_place`, `cs_tile_cull` and `cs_cluster_cull`.
const WORKGROUP_SIZE: u32 = 64;
/// Candidates a placement or query workgroup takes of a tile: a tile is placed by as many
/// workgroups as it has parts, all at once.
const PLACE_PART: u32 = 1024;
/// Parts in a frame at most: every queued tile at the largest candidate grid.
const MAX_PARTS: u32 = 2 * MAX_QUEUED_TILES * crate::MAX_CANDIDATES_PER_TILE.div_ceil(PLACE_PART);
/// How far from the eye (m) something is that anybody sees it press grass down.
const PRESSED_SEEN: f32 = 60.0;
/// How far from it (m) trails are laid: whoever walks up finds them, and whoever looks
/// down from a height sees them.
const TRAILS_LAID: f32 = 250.0;
/// Bytes of a `FoliageInteractorRow` row, and of a gathered one.
const SOURCE_INTERACTOR_BYTES: u64 =
    std::mem::size_of::<crate::components::FoliageInteractorRow>() as u64;
/// Bytes of a gathered interactor (`Interactor` in foliage_interactors.wgsl).
pub const INTERACTOR_BYTES: u64 = 48;
/// Bytes before the gathered interactors: their count, and the cell of the trail the
/// frame's origin is in.
pub const INTERACTORS_HEADER_BYTES: u64 = 48;
/// The cells of the trail (`FOLIAGE_TRAIL_CELLS` in foliage_press.wgsl), about 1.5 km of
/// somebody's steps, how large one is (m, `FOLIAGE_TRAIL_CELL`) and its bytes.
pub const TRAIL_CELLS: u64 = 131_072;
pub const TRAIL_CELL: f64 = 0.2;
pub const TRAIL_CELL_BYTES: u64 = 12;

/// Foliage residency in bands, GPU placement on a ground, tile/cluster culling and
/// per-LOD compaction.
///
/// See the crate docs for the design and for the interface contract with
/// `FoliageGBufferPass`. The `pub` buffer fields below are that contract: the graph
/// builder clones the `Arc`s into the consumer's constructor.
pub struct FoliagePlacePass {
    decls: Vec<PortDecl>,
    io: PlacePorts,
    // ── Shared with FoliageGBufferPass ──────────────────────────────────────────
    /// `GpuBladeInstance[]`: each band's slabs, one fixed slab per ring slot.
    ///
    /// Fixed slabs rather than a bump allocator, and that is a correctness choice as much
    /// as a simplicity one: with a bump allocator a tile's `blade_offset` would depend on
    /// the order tiles happened to be placed in, and the arena would fragment under ring
    /// churn.
    ///
    /// Made, like the other [`LazyBuffer`]s here, the first frame the level has foliage.
    pub blade_arena: LazyBuffer,

    /// `GpuFoliageTile[]` — every band's ring slots. Written by the CPU for coordinates
    /// and residency state, by `cs_place` for `blade_count` and the vertical bounds.
    pub tile_table: Arc<wgpu::Buffer>,

    /// `u32` record references in four contiguous regions, one per LOD, addressed with
    /// [`crate::lod_region_offset`].
    pub visible_blades: LazyBuffer,

    /// Exactly four `wgpu::util::DrawIndirectArgs` at byte offsets 0/16/32/48, in LOD
    /// order; `first_instance` is 0 for all four.
    pub foliage_indirect: Arc<wgpu::Buffer>,

    /// `GpuTileFrame[]`, one per slot: where its records stand (origin, axes, up) in
    /// render space. Written by the CPU when a slot takes a tile and when the world origin
    /// moves; read by placement, the cull and the draw.
    pub tile_frames: Arc<wgpu::Buffer>,

    /// The band table ([`GpuFoliageBands`]), a uniform: written once, read by placement,
    /// the cull and the draw.
    pub bands_buffer: Arc<wgpu::Buffer>,

    /// This frame's interactors (`FoliageInteractorRow` rows with a radius) in
    /// render space, for the draw: a header, then at most [`FOLIAGE_MAX_INTERACTORS`]
    /// rows of [`INTERACTOR_BYTES`], then the trail, which stays from frame to frame
    /// (`Interactors` in foliage_interactors.wgsl).
    pub interactors: Arc<wgpu::Buffer>,

    /// The wind this frame's foliage sways in (a `FrameWind`), resolved once per frame
    /// from the sparse `FOLIAGE_WIND` column (`foliage_wind_resolve.wgsl`) so
    /// standalone hosts (non-zero entity index) and the editor (`RowJoin` slot 0)
    /// share one wind path.
    pub wind: Arc<wgpu::Buffer>,

    /// What portals show (`helio_portal_api`): per live chain (a row per row of
    /// `PORTAL_CHAINS`) the camera in its content and the eye set it draws
    /// ([`crate::GpuChainView`]); the records the chains show, packed as
    /// [`Self::visible_blades`]' and a region of [`crate::FOLIAGE_OCCURRENCES_PER_LOD`]
    /// per LOD, with each one's chain alongside; and their four draws.
    pub chain_views: Arc<wgpu::Buffer>,
    pub occurrence_blades: LazyBuffer,
    pub occurrence_chains: LazyBuffer,
    pub occurrence_indirect: Arc<wgpu::Buffer>,
    /// The occurrences' per-LOD counts and overflow, each chain's tile visibility
    /// (`chain * slots_per_set + slot`), and each eye set's eye (frame space) for
    /// placement's ground queries.
    occurrence_counters: wgpu::Buffer,
    occurrence_tiles: wgpu::Buffer,
    set_eyes: wgpu::Buffer,
    occurrence_bgl: wgpu::BindGroupLayout,
    /// Rebuilt when the portals' chain or stage buffer is replaced (they grow).
    occurrence_bind_group: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)>,
    occurrence_tile_pipeline: helio_core::shader::DeferredCompute,
    occurrence_cluster_pipeline: helio_core::shader::DeferredCompute,
    occurrence_finalize_pipeline: helio_core::shader::DeferredCompute,
    chain_views_scratch: Vec<crate::GpuChainView>,
    /// Live chains this frame (0: no occurrence cull).
    chain_count: u32,
    /// The gather's constants (the frame's origin, the source's rows), its pipeline and
    /// its bind group (rebuilt when SceneDB reallocates the column).
    gather_uniforms: wgpu::Buffer,
    gather_rows: u32,
    gather_pipeline: helio_core::shader::DeferredCompute,
    gather_bind_group: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    placeholder_interactor: wgpu::Buffer,
    wind_pipeline: helio_core::shader::DeferredCompute,
    /// The frame, for the gusts of a plant type's own wind.
    wind_frame: wgpu::Buffer,
    /// The bind group, and the source rows and the level's wind it was made of.
    wind_bind_group: Option<([wgpu::Buffer; 2], wgpu::BindGroup)>,
    /// Whether `wind` holds a row resolved from the column (so it is cleared once the column goes).
    wind_resolved: bool,
    /// The stored plants' view of the resolved wind, where they lean in it.
    stored_wind: Option<crate::stored_wind::WindReadback>,

    /// Per-LOD visible counts plus the overflow telemetry. See the `COUNTER_*` constants.
    counters: Arc<wgpu::Buffer>,

    /// The ground exchange (`contract::ground`): queries, hits and the queries' header,
    /// published as [`GROUND_QUERIES`], [`GROUND_HITS`] and [`GROUND_ARGS`].
    queries: Arc<wgpu::Buffer>,
    hits: Arc<wgpu::Buffer>,
    ground_args: Arc<wgpu::Buffer>,
    /// The ground: its tiling, and who answers its queries.
    ground: Arc<GroundLink>,
    /// The grounds terrains offered ([`Self::set_grounds`]), in offer order: the
    /// first present one (`GroundGeometry::present`) is grown on; the built-in one
    /// while none is.
    offered: crate::OfferedGrounds,
    built_in: Arc<GroundLink>,
    /// The renderer's world origin the frames were written for.
    world_origin: Option<DVec3>,
    /// Batches of queries published so far (the last one is `batch`).
    batch: u64,
    /// Tiles asked in the last batch, in query order.
    asked: Vec<Asked>,
    /// Frames in a row that placed no tile while some were outstanding.
    stalled: u32,

    // ── Internal ────────────────────────────────────────────────────────────────
    placeholder_type: wgpu::Buffer,
    placeholder_layer: wgpu::Buffer,
    place_queue: wgpu::Buffer,
    tile_visibility: wgpu::Buffer,
    place_uniforms: wgpu::Buffer,
    cull_uniforms: wgpu::Buffer,

    place_reset_pipeline: helio_core::shader::DeferredCompute,
    place_bounds_pipeline: helio_core::shader::DeferredCompute,
    place_pipeline: helio_core::shader::DeferredCompute,
    place_finish_pipeline: helio_core::shader::DeferredCompute,
    query_pipeline: helio_core::shader::DeferredCompute,
    /// The frame's parts (`parts` in foliage_place.wgsl), and the placed tiles' height
    /// ranges and record counts while they are placed.
    place_parts: wgpu::Buffer,
    place_scratch: wgpu::Buffer,
    parts_scratch: Vec<[u32; 4]>,
    place_part_count: u32,
    query_part_count: u32,
    ground_plane_pipeline: helio_core::shader::DeferredCompute,
    tile_cull_pipeline: helio_core::shader::DeferredCompute,
    cluster_cull_pipeline: helio_core::shader::DeferredCompute,
    finalize_pipeline: helio_core::shader::DeferredCompute,

    cull_bgl: wgpu::BindGroupLayout,
    /// The frame stats' counters (`FrameStats::buffer`) the finalize adds to.
    stats_buf: wgpu::Buffer,
    place_bind_group: Option<wgpu::BindGroup>,
    place_bind_group_key: Option<(wgpu::Buffer, wgpu::Buffer, wgpu::TextureView)>,
    cull_bind_group: Option<wgpu::BindGroup>,
    cull_bind_group_key: Option<(wgpu::Buffer, wgpu::TextureView, wgpu::Buffer)>,

    placeholder_hiz: wgpu::TextureView,
    placeholder_terrain: wgpu::TextureView,
    terrain_sampler: wgpu::Sampler,

    /// The band table, and the eye sets that each hold one set of its rings.
    bands: GpuFoliageBands,
    sets: Vec<EyeSet>,
    /// Slots and arena records one eye set holds.
    slots_per_set: u32,
    records_per_set: u32,
    range: FoliageRange,
    quality: FoliageQuality,
    /// Times the quality's density and near LOD distances (the host's,
    /// [`crate::FoliageSettings`]); the draw takes the same LOD scale.
    pub density_scale: f32,
    pub lod_distance_scale: f32,
    total_slots: u32,
    cluster_size: u32,
    clusters_per_tile: u32,

    // Per-frame state handed from `prepare` to `execute`.
    active: bool,
    /// Tiles placed from last frame's answers, then tiles queried, this frame.
    place_tile_count: u32,
    queued_tile_count: u32,
    query_count: u32,
    cluster_dispatch_width: u32,
    cluster_dispatch_height: u32,
    tile_dispatch_groups: u32,

    warned_type_overflow: bool,
    /// Whether any type row has a density; see [`crate::foliage_type_liveness`].
    type_liveness: helio_core::SceneBufferLiveness,
    /// The layers' contents, for [`Self::prepare`]'s residency key.
    layer_contents: helio_core::SceneBufferLiveness,
    /// The same question of the authored source column, which only foliage writes: what says
    /// the large buffers are needed ([`foliage_present`]).
    source_liveness: helio_core::SceneBufferLiveness,
    commands_recorded: u64,

    /// Non-blocking readback of [`Self::counters`], for diagnosing an empty field: every
    /// way this pass can fail quietly — no tiles queued, no candidates accepted,
    /// everything culled, the visible region overflowing — looks identical from the
    /// outside, namely bare ground. These counters distinguish them.
    counters_readback: wgpu::Buffer,
    readback_state: ReadbackState,
    debug_counters: [u32; FOLIAGE_COUNTER_COUNT],

    header_scratch: Vec<GpuFoliageTile>,
    frame_scratch: Vec<GpuTileFrame>,
    queue_scratch: Vec<[u32; 2]>,
}

/// The cell of the trail `origin` is in, and where in it, as the shaders read them. Cells
/// further than an i32 counts are counted round: nobody sees two that far apart.
pub fn trail_origin(origin: DVec3) -> [u32; 8] {
    let cells = origin / TRAIL_CELL;
    let cell = cells.floor();
    let within = (cells - cell).as_vec3();
    let [x, y, z] = cell.to_array().map(|c| c as i64 as u32);
    let [u, v, w] = within.to_array().map(f32::to_bits);
    [x, y, z, 0, u, v, w, 0]
}

impl FoliagePlacePass {
    /// Create the pass for `quality`'s range and the default density.
    pub fn new(
        device: &wgpu::Device,
        quality: FoliageQuality,
        stats: &helio_core::FrameStats,
    ) -> Self {
        Self::new_with(
            device,
            quality,
            stats,
            FoliageRange {
                range: quality.range(),
                ..FoliageRange::default()
            },
        )
    }

    /// Create the pass for the bands reaching `range` ([`plan_bands`]).
    ///
    /// Nothing here grows: the band table fixes the slots, the slabs and so the arena. The
    /// large buffers are made once, the first frame the level has foliage
    /// ([`LazyBuffer`]), and nothing binds them before that, so there is no reallocation
    /// path and no bind-group versioning for our own buffers.
    pub fn new_with(
        device: &wgpu::Device,
        quality: FoliageQuality,
        stats: &helio_core::FrameStats,
        range: FoliageRange,
    ) -> Self {
        Self::new_with_portal_eyes(device, quality, stats, range, 0)
    }

    /// [`Self::new_with`], keeping foliage resident around `portal_eyes` places portals
    /// show besides the camera ([`crate::FoliageSettings::portal_eyes`]): each an eye
    /// set of its own slots and slabs, the arena's memory again.
    pub fn new_with_portal_eyes(
        device: &wgpu::Device,
        quality: FoliageQuality,
        stats: &helio_core::FrameStats,
        range: FoliageRange,
        portal_eyes: u32,
    ) -> Self {
        let cluster_size = quality.cluster_granularity().max(1);
        let range = FoliageRange {
            range: if range.range.is_finite() && range.range > 0.0 {
                range.range
            } else {
                quality.range()
            },
            tufts_per_m2: if range.tufts_per_m2.is_finite() && range.tufts_per_m2 > 0.0 {
                range.tufts_per_m2
            } else {
                DEFAULT_TUFTS_PER_M2
            },
            cluster_edge: isqrt(cluster_size).max(1),
            ..range
        };
        let bands = plan_bands(&range);
        let eye_sets = 1 + portal_eyes.min(4);
        let slots_per_set = bands.slots().max(1);
        let records_per_set = bands.records().max(1) as u32;
        let total_slots = slots_per_set * eye_sets;
        let records = u64::from(records_per_set) * u64::from(eye_sets);
        let max_slab = bands.bands().iter().map(|b| b.slab).max().unwrap_or(1);
        let clusters_per_tile = max_slab.div_ceil(cluster_size).max(1);
        log::info!(
            "foliage: {} bands to {:.0} m, {} eye sets of {} slots, arena {:.1} MiB ({})",
            bands.count,
            bands.range,
            eye_sets,
            slots_per_set,
            (records * BLADE_BYTES) as f64 / (1024.0 * 1024.0),
            bands
                .bands()
                .iter()
                .map(|b| format!(
                    "{:.0}-{:.0} m: {} m tiles, {}² tufts, share {:.2}",
                    b.inner, b.outer, b.tile_size, b.candidate_grid, b.share
                ))
                .collect::<Vec<_>>()
                .join("; "),
        );

        let storage = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage: wgpu::BufferUsages::STORAGE | usage,
                mapped_at_creation: false,
            }))
        };
        let copy = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let lazy = |label: &'static str, size: u64, usage: wgpu::BufferUsages| {
            LazyBuffer::new(label, size.max(4), wgpu::BufferUsages::STORAGE | usage)
        };
        let blade_arena = lazy("Foliage Blade Arena", records * BLADE_BYTES, copy);
        let tile_table = storage("Foliage Tile Table", total_slots as u64 * TILE_BYTES, copy);
        let tile_frames = storage(
            "Foliage Tile Frames",
            total_slots as u64 * FRAME_BYTES,
            copy,
        );
        let visible_blades = lazy(
            "Foliage Visible Blades",
            FOLIAGE_LOD_VERTEX_COUNTS.len() as u64 * FOLIAGE_VISIBLE_PER_LOD_CAPACITY as u64 * 4,
            wgpu::BufferUsages::COPY_DST,
        );
        let foliage_indirect = storage(
            "Foliage Indirect Draws",
            FOLIAGE_LOD_VERTEX_COUNTS.len() as u64
                * std::mem::size_of::<wgpu::util::DrawIndirectArgs>() as u64,
            wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        );
        let bands_buffer = Arc::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Foliage Bands"),
                contents: bytemuck::bytes_of(&bands),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
        );
        let queries = storage(
            "Foliage Ground Queries",
            QUERY_CAPACITY as u64 * std::mem::size_of::<GpuGroundQuery>() as u64,
            wgpu::BufferUsages::empty(),
        );
        let hits = storage(
            "Foliage Ground Hits",
            QUERY_CAPACITY as u64 * std::mem::size_of::<GpuGroundHit>() as u64,
            wgpu::BufferUsages::empty(),
        );
        let ground_args = storage(
            "Foliage Ground Args",
            std::mem::size_of::<GpuGroundArgs>() as u64,
            wgpu::BufferUsages::INDIRECT,
        );
        let counters = storage("Foliage Counters", FOLIAGE_COUNTER_COUNT as u64 * 4, copy);
        let interactors = storage(
            "Foliage Interactors",
            INTERACTORS_HEADER_BYTES
                + u64::from(FOLIAGE_MAX_INTERACTORS) * INTERACTOR_BYTES
                + TRAIL_CELLS * TRAIL_CELL_BYTES,
            wgpu::BufferUsages::COPY_DST,
        );
        let wind = storage(
            "Foliage Resolved Wind",
            frame_wind::FRAME_BYTES,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let wind_frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Foliage Wind Frame"),
            size: size_of::<frame_wind::WindFrame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let max_chains = u64::from(helio_portal_api::MAX_CHAINS);
        let chain_views = storage(
            "Foliage Chain Views",
            max_chains * std::mem::size_of::<crate::GpuChainView>() as u64,
            wgpu::BufferUsages::COPY_DST,
        );
        let occurrence_region_bytes = FOLIAGE_LOD_VERTEX_COUNTS.len() as u64
            * u64::from(crate::FOLIAGE_OCCURRENCES_PER_LOD)
            * 4;
        let occurrence_blades = lazy(
            "Foliage Occurrence Blades",
            occurrence_region_bytes,
            wgpu::BufferUsages::empty(),
        );
        let occurrence_chains = lazy(
            "Foliage Occurrence Chains",
            occurrence_region_bytes,
            wgpu::BufferUsages::empty(),
        );
        let occurrence_indirect = storage(
            "Foliage Occurrence Draws",
            FOLIAGE_LOD_VERTEX_COUNTS.len() as u64
                * std::mem::size_of::<wgpu::util::DrawIndirectArgs>() as u64,
            wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        );

        let plain = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let placeholder_type = plain(
            "Foliage Type Placeholder",
            TYPE_BYTES,
            wgpu::BufferUsages::STORAGE,
        );
        let placeholder_layer = plain(
            "Foliage Layer Placeholder",
            LAYER_BYTES,
            wgpu::BufferUsages::STORAGE,
        );
        let placeholder_interactor = plain(
            "Foliage Interactor Placeholder",
            SOURCE_INTERACTOR_BYTES,
            wgpu::BufferUsages::STORAGE,
        );
        let gather_uniforms = plain(
            "Foliage Gather Uniforms",
            64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        // Last frame's answered tiles, then this frame's queried ones: (slot, first query).
        let place_queue = plain(
            "Foliage Place Queue",
            2 * MAX_QUEUED_TILES as u64 * 8,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let place_parts = plain(
            "Foliage Place Parts",
            u64::from(MAX_PARTS) * 16,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let place_scratch = plain(
            "Foliage Place Scratch",
            2 * MAX_QUEUED_TILES as u64 * 16,
            wgpu::BufferUsages::STORAGE,
        );
        let tile_visibility = plain(
            "Foliage Tile Visibility",
            u64::from(slots_per_set) * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let occurrence_counters = plain(
            "Foliage Occurrence Counters",
            (FOLIAGE_LOD_VERTEX_COUNTS.len() as u64 + 1) * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let occurrence_tiles = plain(
            "Foliage Occurrence Tile Visibility",
            max_chains * u64::from(slots_per_set) * 4,
            wgpu::BufferUsages::STORAGE,
        );
        let set_eyes = plain(
            "Foliage Eye Set Eyes",
            u64::from(eye_sets) * 16,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let place_uniforms = plain(
            "Foliage Place Uniforms",
            std::mem::size_of::<PlaceUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let cull_uniforms = plain(
            "Foliage Cull Uniforms",
            std::mem::size_of::<FoliageCullUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        // ── Placeholders ───────────────────────────────────────────────────────
        //
        // Both exist so a missing upstream resource degrades into a well-defined bind
        // rather than an unwrap. The Hi-Z placeholder is only ever reached before the
        // pyramid is routed, and `hiz_valid` is 0 whenever it is bound.
        let texture = |label: &str, format: wgpu::TextureFormat| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let placeholder_hiz = texture("Foliage Placeholder HiZ", wgpu::TextureFormat::R32Float);
        let placeholder_terrain = texture(
            "Foliage Placeholder Terrain",
            wgpu::TextureFormat::Rg16Float,
        );
        // Clamp-to-edge, not repeat: the capture is a camera-relative ring, and a
        // repeating address mode would sample terrain from the opposite side of it.
        let terrain_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Foliage Terrain Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // ── Pipelines ──────────────────────────────────────────────────────────
        let place_shader = helio_core::shader::module_with(
            device,
            "Foliage Place Shader",
            helio_core::include_wgsl!("../shaders/foliage_place.wgsl"),
            &PLACE_SNIPPETS,
        );
        let cull_shader = helio_core::shader::module_with(
            device,
            "Foliage Cull Shader",
            helio_core::include_wgsl!("../shaders/foliage_cull.wgsl"),
            &CULL_SNIPPETS,
        );
        let gather_shader = helio_core::shader::module_with(
            device,
            "Foliage Interactors Shader",
            helio_core::include_wgsl!("../shaders/foliage_interactors.wgsl"),
            &INTERACTOR_SNIPPETS,
        );
        let wind_shader = helio_core::shader::module_with(
            device,
            "Foliage Wind Resolve Shader",
            helio_core::include_wgsl!("../shaders/foliage_wind_resolve.wgsl"),
            &WIND_RESOLVE_SNIPPETS,
        );

        let texture_entry =
            |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            };
        let sampler_entry =
            |binding: u32, kind: wgpu::SamplerBindingType| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(kind),
                count: None,
            };
        let place_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Foliage Place BGL"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, false),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: true }),
                sampler_entry(7, wgpu::SamplerBindingType::Filtering),
                storage_entry(8, true),
                storage_entry(9, true),
                storage_entry(10, false),
                storage_entry(11, false),
                storage_entry(12, false),
                uniform_entry(13),
                storage_entry(14, true),
                storage_entry(15, false),
                // Each eye set's eye (frame space): where its tiles' ground queries
                // start.
                storage_entry(16, true),
            ],
        });
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Foliage Cull BGL"),
            entries: &[
                // Camera is a read-only storage array (mono uses index 0; a future
                // single-pass stereo cull can union `cameras[0]` and `cameras[1]`).
                storage_entry(0, true),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
                texture_entry(9, wgpu::TextureSampleType::Float { filterable: false }),
                storage_entry(10, true),
                storage_entry(11, true),
                uniform_entry(12),
                // The frame's named stats (`FrameStats::buffer`): the
                // finalize lane adds each LOD's draw to them.
                storage_entry(13, false),
            ],
        });
        let layout = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            })
        };
        let gather_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Foliage Interactors BGL"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
        });
        let gather_layout = layout("Foliage Interactors PL", &gather_bgl);
        let wind_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Foliage Wind Resolve BGL"),
            entries: &wind_resolve_entries(),
        });
        let wind_layout = layout("Foliage Wind Resolve PL", &wind_bgl);
        let place_layout = layout("Foliage Place PL", &place_bgl);
        let cull_layout = layout("Foliage Cull PL", &cull_bgl);
        // The occurrence cull: the frame's cull bindings, then the chains'
        // (`helio_portal_api`) and the occurrences it writes.
        let occurrence_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Foliage Occurrence Cull BGL"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
            ],
        });
        let occurrence_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Foliage Occurrence Cull PL"),
            bind_group_layouts: &[Some(&cull_bgl), Some(&occurrence_bgl)],
            immediate_size: 0,
        });
        let pipeline = |label: &str,
                        layout: &wgpu::PipelineLayout,
                        module: &wgpu::ShaderModule,
                        entry: &str| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                },
            )
        };
        let place_reset_pipeline = pipeline(
            "Foliage Place Reset Pipeline",
            &place_layout,
            &place_shader,
            "cs_place_reset",
        );
        let place_bounds_pipeline = pipeline(
            "Foliage Place Bounds Pipeline",
            &place_layout,
            &place_shader,
            "cs_place_bounds",
        );
        let place_pipeline = pipeline(
            "Foliage Place Pipeline",
            &place_layout,
            &place_shader,
            "cs_place",
        );
        let place_finish_pipeline = pipeline(
            "Foliage Place Finish Pipeline",
            &place_layout,
            &place_shader,
            "cs_place_finish",
        );
        let query_pipeline = pipeline(
            "Foliage Ground Query Pipeline",
            &place_layout,
            &place_shader,
            "cs_query",
        );
        let ground_plane_pipeline = pipeline(
            "Foliage Plane Ground Pipeline",
            &place_layout,
            &place_shader,
            "cs_ground_plane",
        );
        // The cull module's stats slots. The finalize lane writes each LOD's
        // draw and adds it to the frame's shared draw, vertex and instance
        // totals, and the blades to its own; every pipeline of the module
        // gives its overrides their values.
        let cull_constants = {
            use helio_core::stats::{DRAW_CALLS, INSTANCES, VERTICES};
            stats.slot_constants(&[
                ("STAT_DRAW_CALLS", DRAW_CALLS),
                ("STAT_VERTICES", VERTICES),
                ("STAT_INSTANCES", INSTANCES),
                ("STAT_BLADES", helio_foliage_api::stats::BLADES_DRAWN),
            ])
        };
        let cull_pipeline_with = |label: &str, layout: &wgpu::PipelineLayout, entry: &str| {
            helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module: &cull_shader,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &cull_constants,
                        ..Default::default()
                    },
                    cache: None,
                },
            )
        };
        let cull_pipeline =
            |label: &str, entry: &str| cull_pipeline_with(label, &cull_layout, entry);
        let occurrence_pipeline =
            |label: &str, entry: &str| cull_pipeline_with(label, &occurrence_layout, entry);
        let occurrence_tile_pipeline = occurrence_pipeline(
            "Foliage Occurrence Tile Cull Pipeline",
            "cs_tile_cull_chains",
        );
        let occurrence_cluster_pipeline = occurrence_pipeline(
            "Foliage Occurrence Cluster Cull Pipeline",
            "cs_cluster_cull_chains",
        );
        let occurrence_finalize_pipeline =
            occurrence_pipeline("Foliage Occurrence Finalize Pipeline", "cs_finalize_chains");
        let tile_cull_pipeline = cull_pipeline("Foliage Tile Cull Pipeline", "cs_tile_cull");
        let cluster_cull_pipeline =
            cull_pipeline("Foliage Cluster Cull Pipeline", "cs_cluster_cull");
        let finalize_pipeline = cull_pipeline("Foliage Finalize Pipeline", "cs_finalize");
        let gather_pipeline = pipeline(
            "Foliage Interactors Pipeline",
            &gather_layout,
            &gather_shader,
            "cs_gather",
        );
        let wind_pipeline = pipeline(
            "Foliage Wind Resolve Pipeline",
            &wind_layout,
            &wind_shader,
            "cs_resolve_wind",
        );

        let sets = (0..eye_sets)
            .map(|_| EyeSet {
                rings: bands
                    .bands()
                    .iter()
                    .map(|b| {
                        TileRing::new(
                            b.slot_count,
                            FOLIAGE_BAND_TILES,
                            b.tile_size,
                            BAND_TILES_PER_FRAME,
                        )
                    })
                    .collect(),
                chart: None,
                eye: None,
                key: None,
            })
            .collect();

        let built_in = Arc::new(GroundLink::built_in(Box::new(PlaneGround)));
        let (decls, io) = PlacePorts::declared(Vec::new());
        Self {
            decls,
            io,
            blade_arena,
            tile_table,
            visible_blades,
            foliage_indirect,
            tile_frames,
            bands_buffer,
            interactors,
            wind,
            chain_views,
            occurrence_blades,
            occurrence_chains,
            occurrence_indirect,
            occurrence_counters,
            occurrence_tiles,
            set_eyes,
            occurrence_bgl,
            occurrence_bind_group: None,
            occurrence_tile_pipeline,
            occurrence_cluster_pipeline,
            occurrence_finalize_pipeline,
            chain_views_scratch: Vec::new(),
            chain_count: 0,
            gather_uniforms,
            gather_rows: 0,
            gather_pipeline,
            gather_bind_group: None,
            placeholder_interactor,
            wind_pipeline,
            wind_frame,
            wind_bind_group: None,
            wind_resolved: false,
            stored_wind: None,
            counters,
            queries,
            hits,
            ground_args,
            ground: built_in.clone(),
            offered: crate::OfferedGrounds::default(),
            built_in,
            world_origin: None,
            batch: 0,
            asked: Vec::new(),
            stalled: 0,
            placeholder_type,
            placeholder_layer,
            place_queue,
            tile_visibility,
            place_uniforms,
            cull_uniforms,
            place_reset_pipeline,
            place_bounds_pipeline,
            place_pipeline,
            place_finish_pipeline,
            query_pipeline,
            place_parts,
            place_scratch,
            parts_scratch: Vec::new(),
            place_part_count: 0,
            query_part_count: 0,
            ground_plane_pipeline,
            tile_cull_pipeline,
            cluster_cull_pipeline,
            finalize_pipeline,
            cull_bgl,
            stats_buf: stats.buffer().clone(),
            place_bind_group: None,
            place_bind_group_key: None,
            cull_bind_group: None,
            cull_bind_group_key: None,
            placeholder_hiz,
            placeholder_terrain,
            terrain_sampler,
            bands,
            sets,
            slots_per_set,
            records_per_set,
            range,
            quality,
            density_scale: 1.0,
            lod_distance_scale: 1.0,
            total_slots,
            cluster_size,
            clusters_per_tile,
            active: false,
            place_tile_count: 0,
            queued_tile_count: 0,
            query_count: 0,
            cluster_dispatch_width: 1,
            cluster_dispatch_height: 1,
            tile_dispatch_groups: slots_per_set.div_ceil(WORKGROUP_SIZE).max(1),
            warned_type_overflow: false,
            type_liveness: crate::foliage_type_liveness().keyed(),
            layer_contents: helio_core::SceneBufferLiveness::default().keyed(),
            source_liveness: crate::foliage_source_liveness(),
            commands_recorded: 0,
            counters_readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Foliage Counters Readback"),
                size: FOLIAGE_COUNTER_COUNT as u64 * 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            readback_state: ReadbackState::Idle,
            debug_counters: [0; FOLIAGE_COUNTER_COUNT],
            header_scratch: Vec::new(),
            frame_scratch: Vec::new(),
            queue_scratch: Vec::new(),
        }
    }

    /// The grounds offered (`contract::ground`), in order: from the next frame the
    /// first present one is grown on (its chart tiles the bands, its answers place the
    /// tufts), the built-in one while none is. A voxel terrain and a terrain mesh in one
    /// level: the first offered that holds content wins.
    pub fn set_grounds(&mut self, grounds: crate::OfferedGrounds) {
        self.offered = grounds;
        self.follow_present_ground();
    }

    /// The grounds it may grow on ([`Self::set_grounds`]).
    pub fn offered_grounds(&self) -> &crate::OfferedGrounds {
        &self.offered
    }

    /// Grow on `ground` (the active one) from now on: every resident tile is
    /// placed again.
    fn grow_on(&mut self, ground: Arc<GroundLink>) {
        self.ground = ground;
        for set in &mut self.sets {
            set.chart = None;
        }
        self.asked.clear();
    }

    /// The first offered ground that is present, else the built-in one.
    fn follow_present_ground(&mut self) {
        let want = self
            .offered
            .first(|offered| offered.geometry().present())
            .unwrap_or_else(|| self.built_in.clone());
        if !Arc::ptr_eq(&want, &self.ground) {
            self.grow_on(want);
        }
    }

    /// The ground this pass grows on.
    pub fn ground(&self) -> &Arc<GroundLink> {
        &self.ground
    }

    /// Quality preset this pass was built for.
    #[inline]
    pub fn quality(&self) -> FoliageQuality {
        self.quality
    }

    /// What the bands were planned from.
    #[inline]
    pub fn range(&self) -> &FoliageRange {
        &self.range
    }

    /// The band table ([`Self::bands_buffer`]'s contents).
    #[inline]
    pub fn bands(&self) -> &GpuFoliageBands {
        &self.bands
    }

    /// Slots over every band and eye set, i.e. entries in [`FoliagePlacePass::tile_table`].
    #[inline]
    pub fn slot_count(&self) -> u32 {
        self.total_slots
    }

    /// Records per cull cluster, from [`FoliageQuality::cluster_granularity`].
    #[inline]
    pub fn cluster_size(&self) -> u32 {
        self.cluster_size
    }

    /// Per-LOD visible counts and overflow telemetry. See the `COUNTER_*` constants.
    #[inline]
    pub fn counters(&self) -> &Arc<wgpu::Buffer> {
        &self.counters
    }

    /// Offers the resolved wind to the stored plants' passes, which lean in it.
    pub fn set_stored_wind(&mut self, wind: crate::StoredWind) {
        self.stored_wind = Some(crate::stored_wind::WindReadback::new(wind, &self.wind));
    }

    /// Resolves the active wind row from wherever SceneDB stored it.
    fn resolve_wind(&mut self, ctx: &mut PassContext) {
        let Some(wind_handle) = ctx.rows(self.io.wind) else {
            if self.wind_resolved {
                ctx.graphics_cmds().clear_buffer(&self.wind, 0, None);
                self.wind_resolved = false;
            }
            if let Some(stored) = self.stored_wind.as_mut() {
                stored.none();
            }
            return;
        };
        let bound = [wind_handle.buffer.clone(), ctx.buffer(self.io.level_wind)];
        if self
            .wind_bind_group
            .as_ref()
            .is_none_or(|(key, _)| *key != bound)
        {
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Foliage Wind Resolve BG"),
                layout: &self.wind_pipeline.get_bind_group_layout(0),
                entries: &[
                    entry(0, bound[0].as_entire_binding()),
                    entry(1, self.wind.as_entire_binding()),
                    entry(2, bound[1].as_entire_binding()),
                    entry(3, self.wind_frame.as_entire_binding()),
                ],
            });
            self.wind_bind_group = Some((bound, group));
        }
        let mut encoder = ctx.graphics_cmds();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Foliage Wind Resolve"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.wind_pipeline);
            pass.set_bind_group(0, &self.wind_bind_group.as_ref().unwrap().1, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.wind_resolved = true;
        if let Some(stored) = self.stored_wind.as_mut() {
            stored.copy(ctx.device, &mut encoder, &self.wind);
        }
    }

    /// Whether the large buffers exist: the level has had foliage.
    #[inline]
    pub fn buffers_allocated(&self) -> bool {
        self.blade_arena.get().is_some()
    }

    fn allocate_buffers(&self, device: &wgpu::Device) {
        for buffer in [
            &self.blade_arena,
            &self.visible_blades,
            &self.occurrence_blades,
            &self.occurrence_chains,
        ] {
            buffer.allocate(device);
        }
    }

    /// Frames on which `execute` actually recorded GPU commands (the zero-overhead
    /// guarantee's instrument: with no foliage registered this must never advance).
    #[inline]
    pub fn commands_recorded(&self) -> u64 {
        self.commands_recorded
    }

    /// Latest non-blocking readback of the counters buffer. May trail by a frame or two.
    ///
    /// Slots 0..4 are the per-LOD visible instance counts, then
    /// [`COUNTER_VISIBLE_OVERFLOW`], [`COUNTER_PLACEMENT_OVERFLOW`] and
    /// [`COUNTER_PLACED_BLADES`].
    pub fn debug_counters(&self) -> [u32; FOLIAGE_COUNTER_COUNT] {
        self.debug_counters
    }

    /// Whether tiles wait for their answers or for a frame's budget.
    fn outstanding(&self) -> bool {
        !self.asked.is_empty()
            || self
                .sets
                .iter()
                .any(|set| set.rings.iter().any(TileRing::waiting))
    }

    /// Tiles whose ground was queried this frame (placed the next).
    pub fn queued_tile_count(&self) -> u32 {
        self.queued_tile_count
    }

    /// Tiles placed this frame from last frame's answers.
    pub fn placed_tile_count(&self) -> u32 {
        self.place_tile_count
    }

    /// The camera's bands' rings, for tests and debug overlays (slots local to each band).
    #[inline]
    pub fn rings(&self) -> &[TileRing] {
        &self.sets[0].rings
    }

    /// The places foliage keeps resident around: the camera's, then those portals show.
    #[inline]
    pub fn eye_set_count(&self) -> usize {
        self.sets.len()
    }

    /// Advance the non-blocking readback. Called once per frame from `prepare`.
    fn pump_readback(&mut self) {
        match std::mem::replace(&mut self.readback_state, ReadbackState::Idle) {
            ReadbackState::Idle => {}
            ReadbackState::CopySubmitted => {
                let flag = Arc::new(std::sync::Mutex::new(None));
                let sink = Arc::clone(&flag);
                self.counters_readback
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        *sink.lock().unwrap() = Some(result);
                    });
                self.readback_state = ReadbackState::Mapping(flag);
            }
            ReadbackState::Mapping(flag) => {
                let done = flag.lock().unwrap().take();
                match done {
                    Some(Ok(())) => {
                        if let Ok(view) = self.counters_readback.slice(..).get_mapped_range() {
                            if let Ok(values) = bytemuck::try_cast_slice::<u8, u32>(&view) {
                                if values.len() >= FOLIAGE_COUNTER_COUNT {
                                    self.debug_counters
                                        .copy_from_slice(&values[..FOLIAGE_COUNTER_COUNT]);
                                }
                            }
                        }
                        self.counters_readback.unmap();
                    }
                    Some(Err(_)) => {}
                    // Still in flight; poll again next frame.
                    None => self.readback_state = ReadbackState::Mapping(flag),
                }
            }
        }
    }

    /// Point the eye sets at this frame's eyes: the first at the camera (`eye`), the others
    /// at the places the live chains show, and give each chain the set it draws
    /// ([`crate::GpuChainView`], in [`Self::chain_views_scratch`]).
    ///
    /// Chains come shallowest first. A chain whose content eye is within the near band's
    /// reach of the camera draws the camera's set; else the set already following its
    /// route, one whose eye is that close to it, or a free one, which then follows the
    /// route while it lives. With every set taken a chain draws the nearest set's tiles
    /// (what lies around its eye may not be resident): the setting's budget, not a fault.
    fn assign_eyes(&mut self, eye: DVec3, origin: DVec3, chains: &[helio_portal_api::LiveChain]) {
        self.sets[0].eye = Some(eye);
        let reach = f64::from(self.bands.bands[0].outer.max(1.0));
        // A route gone frees its set (its tiles stay resident until another route takes it).
        for set in &mut self.sets[1..] {
            if set.key.is_some_and(|key| {
                !chains
                    .iter()
                    .any(|chain| chain.key == key && chain.destination_space == 0)
            }) {
                set.key = None;
            }
        }
        let count = chains.len().min(helio_portal_api::MAX_CHAINS as usize);
        self.chain_views_scratch.clear();
        for chain in &chains[..count] {
            // Generated terrain foliage belongs to the ordinary world.
            if chain.destination_space != 0 {
                self.chain_views_scratch.push(crate::GpuChainView {
                    eye: chain.content_eye.to_array(),
                    eye_set: crate::NO_EYE_SET,
                });
                continue;
            }
            let at = origin + chain.content_eye.as_dvec3();
            let near = |set: &EyeSet| set.eye.is_some_and(|e| e.distance(at) <= reach);
            let set = if near(&self.sets[0]) {
                Some(0)
            } else if let Some(set) =
                (1..self.sets.len()).find(|&set| self.sets[set].key == Some(chain.key))
            {
                self.sets[set].eye = Some(at);
                Some(set)
            } else if let Some(set) = (1..self.sets.len()).find(|&set| near(&self.sets[set])) {
                Some(set)
            } else if let Some(set) = (1..self.sets.len()).find(|&set| self.sets[set].key.is_none())
            {
                self.sets[set].key = Some(chain.key);
                self.sets[set].eye = Some(at);
                Some(set)
            } else {
                (0..self.sets.len())
                    .filter(|&set| self.sets[set].eye.is_some())
                    .min_by(|&a, &b| {
                        let d =
                            |set: usize| self.sets[set].eye.map_or(f64::MAX, |e| e.distance(at));
                        d(a).total_cmp(&d(b))
                    })
            };
            self.chain_views_scratch.push(crate::GpuChainView {
                eye: chain.content_eye.to_array(),
                eye_set: set.map_or(crate::NO_EYE_SET, |set| set as u32),
            });
        }
        self.chain_count = self.chain_views_scratch.len() as u32;
    }

    /// The frame of band `band`'s tile `coord` (band tiles) on `chart`.
    fn band_frame(&self, chart: u64, band: usize, coord: [i32; 2]) -> Option<crate::TileFrame> {
        let span = self.bands.bands[band].tile_span;
        let base = [coord[0] * span as i32, coord[1] * span as i32];
        self.ground.geometry().tile_frame(chart, base, span)
    }

    /// Upload the frames and headers of the slots the rings touched this frame (every
    /// frame when `all_frames`: the origin or the chart moved). Contiguous slots are
    /// coalesced into one write.
    fn upload_tile_headers(
        &mut self,
        ctx: &PrepareContext,
        set: usize,
        chart: u64,
        world_origin: DVec3,
        all_frames: bool,
    ) {
        let set_slots = set as u32 * self.slots_per_set;
        let set_records = set as u32 * self.records_per_set;
        for band in 0..self.sets[set].rings.len() {
            let b = self.bands.bands[band];
            let slot_base = set_slots + b.slot_base;
            let mut dirty: Vec<u32> = if all_frames {
                (0..b.slot_count).collect()
            } else {
                self.sets[set].rings[band].dirty_slots().to_vec()
            };
            let headers: std::collections::HashSet<u32> = self.sets[set].rings[band]
                .dirty_slots()
                .iter()
                .copied()
                .collect();
            dirty.sort_unstable();
            dirty.dedup();
            let mut index = 0usize;
            while index < dirty.len() {
                let start = dirty[index];
                let mut end = index;
                while end + 1 < dirty.len() && dirty[end + 1] == dirty[end] + 1 {
                    end += 1;
                }
                let last = dirty[end];
                self.frame_scratch.clear();
                for local in start..=last {
                    let frame = self.sets[set].rings[band]
                        .slot_coord(local)
                        .and_then(|coord| self.band_frame(chart, band, coord));
                    self.frame_scratch
                        .push(frame.map_or(GpuTileFrame::default(), |f| f.gpu(world_origin)));
                }
                ctx.write_buffer(
                    &self.tile_frames,
                    u64::from(slot_base + start) * FRAME_BYTES,
                    bytemuck::cast_slice(&self.frame_scratch),
                );
                // The headers of the slots the ring changed (a frame rewritten for a moved
                // origin keeps its tile's header and records).
                self.header_scratch.clear();
                let flush = |scratch: &mut Vec<GpuFoliageTile>, next: u32| {
                    if !scratch.is_empty() {
                        let first = slot_base + next - scratch.len() as u32;
                        ctx.write_buffer(
                            &self.tile_table,
                            u64::from(first) * TILE_BYTES,
                            bytemuck::cast_slice(scratch),
                        );
                        scratch.clear();
                    }
                };
                let mut scratch = std::mem::take(&mut self.header_scratch);
                for local in start..=last {
                    if !headers.contains(&local) {
                        flush(&mut scratch, local);
                        continue;
                    }
                    scratch.push(match self.sets[set].rings[band].slot_coord(local) {
                        Some(coord) => GpuFoliageTile {
                            tile_coord: coord,
                            blade_offset: set_records + b.arena_base + local * b.slab,
                            blade_count: 0,
                            bounds_center: 0.0,
                            bounds_half: 0.0,
                            // The GPU flips this to `Resident` at the end of `cs_place`.
                            // Publishing `Resident` from here would let the cull read a
                            // slab placement has not written yet.
                            state: TileState::Placing.as_u32(),
                            _pad: 0,
                        },
                        None => GpuFoliageTile::EMPTY,
                    });
                }
                flush(&mut scratch, last + 1);
                self.header_scratch = scratch;
                index = end + 1;
            }
        }
    }

    /// The cull's constants and dispatch sizes, and the counters' readback.
    fn prepare_cull(&mut self, ctx: &PrepareContext, type_count: u32) -> HelioResult<()> {
        // 2D dispatch grid, the way `vg_cull.wgsl` does it: a large table on a device
        // with a small single-dimension limit must still fit.
        let max_dispatch = ctx
            .device
            .limits()
            .max_compute_workgroups_per_dimension
            .max(1);
        // The camera's eye set (the first): the frame's own cull. The others are
        // what portal chains show, culled per chain (`cs_*_chains`).
        let cluster_groups = (self.slots_per_set as u64 * self.clusters_per_tile as u64)
            .div_ceil(WORKGROUP_SIZE as u64)
            .max(1) as u32;
        self.cluster_dispatch_width = cluster_groups.min(max_dispatch).max(1);
        self.cluster_dispatch_height = cluster_groups.div_ceil(self.cluster_dispatch_width);
        self.tile_dispatch_groups = self.slots_per_set.div_ceil(WORKGROUP_SIZE).max(1);

        let max_dim = ctx.width.max(ctx.height).max(1);
        let hiz_mip_count = (u32::BITS - max_dim.leading_zeros()).max(1);
        // Frame 0 has no pyramid: its texels are not depth anything drew, and testing
        // against them can cull everything. Same guard as `vg_cull.wgsl`.
        let hiz_valid = (ctx.frame_num > 0 && ctx.try_view(self.io.hiz).is_some()) as u32;

        ctx.write_buffer(
            &self.cull_uniforms,
            0,
            bytemuck::bytes_of(&FoliageCullUniforms {
                tile_count: self.slots_per_set,
                screen_width: ctx.width,
                screen_height: ctx.height,
                hiz_mip_count,
                hiz_valid,
                cluster_size: self.cluster_size,
                clusters_per_tile: self.clusters_per_tile,
                per_lod_capacity: FOLIAGE_VISIBLE_PER_LOD_CAPACITY,
                tile_size: FOLIAGE_TILE_SIZE_METERS,
                lod_quality_scale: self.quality.lod_distance_scale() * self.lod_distance_scale,
                type_count,
                cluster_dispatch_width: self.cluster_dispatch_width,
                max_foliage_height: MAX_FOLIAGE_HEIGHT,
                wpo_extent: DEFAULT_WPO_EXTENT_METERS,
                lod_fade_band: FOLIAGE_LOD_FADE_BAND_METERS,
                chain_count: self.chain_count,
            }),
        );

        self.pump_readback();
        if ctx.frame_num.is_multiple_of(120) {
            let c = self.debug_counters;
            log::debug!(
                "[foliage] ground {} chart {:?} resident {:?} batch {} answered {:?} queued_tiles={} \
                 placed={} visible L0={} L1={} L2={} L3={} visible_overflow={} placement_overflow={}",
                if self.ground.is_external() {
                    "elsewhere"
                } else {
                    "built in"
                },
                self.sets[0].chart,
                self.sets[0]
                    .rings
                    .iter()
                    .map(TileRing::resident_count)
                    .collect::<Vec<_>>(),
                self.batch,
                self.ground.answered(),
                self.queued_tile_count,
                c[COUNTER_PLACED_BLADES],
                c[0],
                c[1],
                c[2],
                c[3],
                c[COUNTER_VISIBLE_OVERFLOW],
                c[COUNTER_PLACEMENT_OVERFLOW],
            );
        }

        self.active = true;
        Ok(())
    }
}

/// Whether some row of [`FOLIAGE_TYPES`](helio_foliage_api::FOLIAGE_TYPES) is live. Placement's
/// boxes and draws are members by the same answer, so none is left asking for draws nothing placed.
pub fn scene_has_types(scene: &mut helio_core::SceneContent<'_>) -> bool {
    scene.holds_rows(helio_foliage_api::FOLIAGE_TYPES.name())
}

impl RenderPass for FoliagePlacePass {
    fn name(&self) -> &'static str {
        "FoliagePlace"
    }

    /// A member while the scene has foliage types ([`scene_has_types`]), or lists stored layers
    /// ([`crate::lists_layers`]): those plants lean in the wind this pass resolves, types or not.
    /// Types that appear in a scene that had none join the pass a frame or two later.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        let types = scene_has_types(scene);
        types || scene.scene_buffers().is_some_and(crate::lists_layers)
    }

    /// Nothing is placed while it is out, so no tile keeps a still view drawing.
    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.active = false;
    }

    /// Tiles are placed a budget a frame, each a frame after its ground was
    /// asked: a still view must draw until they are all in.
    fn needs_frame(&self) -> bool {
        self.active && placement_wants_frames(self.outstanding(), self.stalled)
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    /// The ground exchange, for a ground answered by another pass (`contract::ground`).
    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.io.draws, ());
        ports.publish_buffer(self.io.queries, &self.queries);
        ports.publish_buffer(self.io.hits, &self.hits);
        ports.publish_buffer(self.io.ground_args, &self.ground_args);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if let Some(stored) = self.stored_wind.as_mut() {
            stored.follow();
        }
        let frame = frame_wind::WindFrame::new(ctx.world_origin, ctx.time, ctx.time_delta);
        helio_core::upload::write_buffer(
            ctx.queue,
            &self.wind_frame,
            0,
            bytemuck::bytes_of(&frame),
        );
        // SceneDB is the only foliage authoring input. Zero type rows: no work.
        self.active = false;
        let Some(type_handle) = ctx.rows(self.io.types) else {
            return Ok(());
        };
        self.type_liveness
            .update(ctx.device, ctx.queue, Some(&type_handle));
        let source = ctx.rows(self.io.sources);
        self.source_liveness
            .update(ctx.device, ctx.queue, source.as_ref());
        if !self.type_liveness.maybe_live(&type_handle) {
            return Ok(());
        }
        if !self.buffers_allocated() {
            let source = source.as_ref().map(|handle| {
                (
                    handle.content_generation,
                    self.source_liveness.answer(handle),
                )
            });
            if !foliage_present(source, self.type_liveness.answer(&type_handle)) {
                return Ok(());
            }
            self.allocate_buffers(ctx.device);
        }
        let mut type_count = (type_handle.buffer.size() / TYPE_BYTES) as u32;
        if type_count > MAX_FOLIAGE_TYPES {
            if !self.warned_type_overflow {
                log::warn!(
                    "{type_count} foliage types published but GpuBladeInstance stores the type id in 8 bits; \
                     clamping to {MAX_FOLIAGE_TYPES}"
                );
                self.warned_type_overflow = true;
            }
            type_count = MAX_FOLIAGE_TYPES;
        }
        let mut layer_count = ctx
            .rows(self.io.layers)
            .map(|h| (h.buffer.size() / LAYER_BYTES) as u32)
            .unwrap_or(0);
        if layer_count > MAX_FOLIAGE_LAYERS {
            log::warn!(
                "{layer_count} foliage layers published but the layer table holds {MAX_FOLIAGE_LAYERS}; clamping"
            );
            layer_count = MAX_FOLIAGE_LAYERS;
        }

        // The ground's chart around the eye. Tiles of one chart only are resident: a new
        // chart (another cube face under the eye, another ground) places every tile again.
        let world_origin = ctx.world_origin;
        // The interactors are gathered against this frame's origin.
        {
            let (hi, lo) = helio_scene_join::origin_pair(world_origin);
            self.gather_rows = ctx
                .rows(self.io.interactors)
                .map_or(0, |h| (h.buffer.size() / SOURCE_INTERACTOR_BYTES) as u32);
            let mut words = [0u32; 16];
            words[..4].copy_from_slice(&hi.map(f32::to_bits));
            words[4..8].copy_from_slice(&lo.map(f32::to_bits));
            words[8] = self.gather_rows;
            // The draw's clock (`FoliageGlobals::clock`).
            let before = ctx.time - ctx.time_delta;
            words[9..12].copy_from_slice(&[ctx.time, before, TRAILS_LAID].map(f32::to_bits));
            let [x, y, z, _] = ctx.camera_data.position_near;
            words[12..].copy_from_slice(&[x, y, z, PRESSED_SEEN].map(f32::to_bits));
            ctx.write_buffer(&self.gather_uniforms, 0, bytemuck::cast_slice(&words));
            if self.gather_rows > 0 {
                let words = trail_origin(world_origin);
                ctx.write_buffer(&self.interactors, 16, bytemuck::cast_slice(&words));
            }
        }
        let position_near = ctx.camera_data.position_near;
        let camera = glam::Vec3::new(position_near[0], position_near[1], position_near[2]);
        let eye = world_origin + camera.as_dvec3();
        self.follow_present_ground();
        let origin_moved = self.world_origin != Some(world_origin);
        self.world_origin = Some(world_origin);

        // Where each eye set's rings follow: the camera's, and the places the portals'
        // live chains show; each chain draws the set it was given.
        let live_chains = ctx.try_value(self.io.live_chains);
        let live_chains = live_chains.as_deref().map_or(&[][..], |chains| &chains[..]);
        self.assign_eyes(eye, world_origin, live_chains);
        if !self.chain_views_scratch.is_empty() {
            ctx.write_buffer(
                &self.chain_views,
                0,
                bytemuck::cast_slice(&self.chain_views_scratch),
            );
        }
        let set_eyes: Vec<[f32; 4]> = self
            .sets
            .iter()
            .map(|set| {
                let at = (set.eye.unwrap_or(eye) - world_origin).as_vec3();
                [at.x, at.y, at.z, 0.0]
            })
            .collect();
        ctx.write_buffer(&self.set_eyes, 0, bytemuck::cast_slice(&set_eyes));

        // Residency is keyed on (tile_coord, generation): a tile is re-placed whenever the
        // type or layer table's contents, or its set's chart, change. The records' seed
        // knows nothing of it: a tile placed again, after an edit or after the foliage was
        // turned off and on, has its tufts where they were. By the tables' contents, not by
        // how often they were written: the layers are placed again whenever any object
        // moves, which in a game is every frame, and tiles asked for again every frame are
        // never placed.
        let layers = ctx.rows(self.io.layers);
        let layers = layers.as_ref();
        self.layer_contents.update(ctx.device, ctx.queue, layers);
        let types = self.type_liveness.revision(&type_handle);
        let tables = types
            ^ layers.map_or(u64::MAX, |h| {
                self.layer_contents.revision(h).rotate_left(29)
            });

        // Last frame's tiles are placed from their answers where they came: the ground
        // answered the batch (the built-in plane always does), the origin the queries were
        // written in still holds, and the slot still holds the tile. The others are asked
        // again.
        let answered = !self.ground.is_external() || self.ground.answered() == Some(self.batch);
        let changes: Vec<_> = self.ground.take_changes().into_iter().collect();
        let mut asked = std::mem::take(&mut self.asked);
        self.queue_scratch.clear();
        let mut charts: Vec<Option<u64>> = vec![None; self.sets.len()];
        for (set, set_chart) in charts.iter_mut().enumerate() {
            // The ground's chart around the set's eye. Tiles of one chart only are
            // resident in a set: a new chart (another cube face under the eye, another
            // ground) places every tile again. Without one (the ground not loaded there
            // yet) the set draws what it holds.
            let chart = self.sets[set]
                .eye
                .and_then(|at| self.ground.geometry().chart(at));
            let Some(chart) = chart else {
                asked.retain(|a| a.set != set);
                continue;
            };
            *set_chart = Some(chart.id);
            let chart_changed = self.sets[set].chart != Some(chart.id);
            self.sets[set].chart = Some(chart.id);
            if chart_changed {
                asked.retain(|a| a.set != set);
            }
            let generation =
                (tables ^ chart.id.wrapping_mul(0xc2b2_ae3d_27d4_eb4f).rotate_left(13)) as u32;
            let ring_eye = [chart.eye[0] as f32, chart.eye[1] as f32];
            let mut invalidated = false;
            for ring in &mut self.sets[set].rings {
                let update = ring.update(ring_eye, generation);
                invalidated |= update.invalidated;
                if update.evicted > 0 {
                    log::debug!(
                        "foliage ring evicted {} resident tiles to make room",
                        update.evicted
                    );
                }
            }
            let set_slots = set as u32 * self.slots_per_set;
            for a in asked.iter().filter(|a| a.set == set) {
                let base = set_slots + self.bands.bands[a.band].slot_base;
                let held = self.sets[set].rings[a.band].slot_coord(a.slot - base) == Some(a.coord);
                if held && answered && !origin_moved && !invalidated {
                    self.queue_scratch.push([a.slot, a.first]);
                } else if held {
                    self.sets[set].rings[a.band].refresh(a.coord);
                }
            }

            // The ground's changes since last frame: the resident tiles under them are
            // placed again (their records draw meanwhile).
            for &[lo, hi] in &changes {
                let mut range: Option<([f64; 2], [f64; 2])> = None;
                for corner in 0..8 {
                    let p = DVec3::new(
                        if corner & 1 == 0 { lo.x } else { hi.x },
                        if corner & 2 == 0 { lo.y } else { hi.y },
                        if corner & 4 == 0 { lo.z } else { hi.z },
                    );
                    let Some(at) = self.ground.geometry().locate(chart.id, p) else {
                        continue;
                    };
                    range = Some(match range {
                        None => (at, at),
                        Some((a, b)) => (
                            [a[0].min(at[0]), a[1].min(at[1])],
                            [b[0].max(at[0]), b[1].max(at[1])],
                        ),
                    });
                }
                if let Some((a, b)) = range {
                    for (band, ring) in self.sets[set].rings.iter_mut().enumerate() {
                        let size = f64::from(self.bands.bands[band].tile_size);
                        let tile = |v: f64| (v / size).floor() as i32;
                        for coord in
                            ring.resident_within([tile(a[0]), tile(a[1])], [tile(b[0]), tile(b[1])])
                        {
                            ring.refresh(coord);
                        }
                    }
                }
            }

            self.upload_tile_headers(
                ctx,
                set,
                chart.id,
                world_origin,
                origin_moved || chart_changed,
            );
        }
        self.place_tile_count = self.queue_scratch.len() as u32;

        // This frame's questions: each set's bands' entering tiles (budgeted by their
        // rings), then those placed again, the camera's set and nearest band first, while
        // the queries fit.
        self.query_count = 0;
        let mut queued = Vec::new();
        for (set, chart) in charts.iter().enumerate() {
            if chart.is_none() {
                continue;
            }
            let set_slots = set as u32 * self.slots_per_set;
            for band in 0..self.sets[set].rings.len() {
                let b = self.bands.bands[band];
                let cells = b.candidate_grid * b.candidate_grid;
                let locals: Vec<u32> = self.sets[set].rings[band]
                    .place_queue()
                    .iter()
                    .chain(self.sets[set].rings[band].refresh_queue())
                    .copied()
                    .collect();
                for local in locals {
                    let Some(coord) = self.sets[set].rings[band].slot_coord(local) else {
                        continue;
                    };
                    let fits = self.query_count + cells <= QUERY_CAPACITY
                        && (self.place_tile_count + queued.len() as u32) < 2 * MAX_QUEUED_TILES
                        && (queued.len() as u32) < MAX_QUEUED_TILES;
                    if fits {
                        queued.push(Asked {
                            set,
                            band,
                            slot: set_slots + b.slot_base + local,
                            coord,
                            first: self.query_count,
                        });
                        self.query_count += cells;
                    } else {
                        self.sets[set].rings[band].refresh(coord);
                    }
                }
            }
        }
        self.asked = queued;
        self.queued_tile_count = self.asked.len() as u32;
        self.stalled = if self.place_tile_count > 0 || !self.outstanding() {
            0
        } else {
            self.stalled.saturating_add(1)
        };
        if self.queued_tile_count > 0 {
            self.batch += 1;
            if self.ground.is_external() {
                // What the answering pass needs besides the queries: each probe block's
                // frame and where its queries start (as `cs_query` takes it, in f64).
                let mut tiles = Vec::new();
                for a in &self.asked {
                    let b = self.bands.bands[a.band];
                    let Some(chart) = charts[a.set] else {
                        continue;
                    };
                    let Some(frame) = self.band_frame(chart, a.band, a.coord) else {
                        continue;
                    };
                    let up = frame.up.normalize_or(DVec3::Y);
                    let set_eye = self.sets[a.set].eye.unwrap_or(eye);
                    let start_height =
                        (set_eye - frame.origin).dot(up) + f64::from(SEARCH_ABOVE_METRES);
                    let blocks = b.probe_blocks.max(1);
                    let per_block = (b.candidate_grid / blocks).pow(2);
                    for block in 0..blocks * blocks {
                        let (bx, by) = (f64::from(block % blocks), f64::from(block / blocks));
                        let n = f64::from(blocks);
                        tiles.push(crate::AskedTile {
                            frame: frame.part([bx / n, by / n], [(bx + 1.0) / n, (by + 1.0) / n]),
                            start_height,
                            first: a.first + block * per_block,
                            count: per_block,
                        });
                    }
                }
                self.ground.ask(self.batch, tiles);
            }
        }
        self.queue_scratch
            .extend(self.asked.iter().map(|a| [a.slot, a.first]));
        if !self.queue_scratch.is_empty() {
            ctx.write_buffer(
                &self.place_queue,
                0,
                bytemuck::cast_slice(&self.queue_scratch),
            );
        }
        // Each tile's candidates in parts of a workgroup each: a frame's few tiles are
        // placed and queried across the GPU, not a workgroup a tile.
        self.parts_scratch.clear();
        let mut part_counts = [0u32; 2];
        for (entry, &[slot, _]) in self.queue_scratch.iter().enumerate() {
            let Some(band) = self.bands.band_of_slot(slot) else {
                continue;
            };
            let cells = self.bands.bands[band].candidate_grid.pow(2);
            let queried = usize::from(entry as u32 >= self.place_tile_count);
            let mut start = 0;
            while start < cells && self.parts_scratch.len() < MAX_PARTS as usize {
                let end = (start + PLACE_PART).min(cells);
                self.parts_scratch.push([entry as u32, start, end, 0]);
                part_counts[queried] += 1;
                start = end;
            }
        }
        [self.place_part_count, self.query_part_count] = part_counts;
        if !self.parts_scratch.is_empty() {
            ctx.write_buffer(
                &self.place_parts,
                0,
                bytemuck::cast_slice(&self.parts_scratch),
            );
        }

        ctx.write_buffer(
            &self.place_uniforms,
            0,
            bytemuck::bytes_of(&PlaceUniforms {
                cluster_edge: isqrt(self.cluster_size).max(1),
                place_tile_count: self.place_tile_count,
                query_tile_count: self.queued_tile_count,
                query_count: self.query_count,
                density_multiplier: self.quality.density_multiplier() * self.density_scale,
                type_count,
                max_foliage_height: MAX_FOLIAGE_HEIGHT,
                terrain_valid: 0,
                terrain_origin_x: 0.0,
                terrain_origin_z: 0.0,
                terrain_extent: 1.0,
                layer_count,
                search_above: SEARCH_ABOVE_METRES,
                search_below: SEARCH_BELOW_METRES,
                place_part_count: self.place_part_count,
                query_part_count: self.query_part_count,
            }),
        );
        self.prepare_cull(ctx, type_count)
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        // The stored plants lean in the level's wind too, with or without grass of its own.
        self.resolve_wind(ctx);
        if !self.active {
            return Ok(());
        }

        let hiz_view = ctx
            .try_view(self.io.hiz)
            .unwrap_or_else(|| self.placeholder_hiz.clone());
        let type_buffer = ctx
            .rows(self.io.types)
            .map(|h| h.buffer)
            .unwrap_or_else(|| self.placeholder_type.clone());
        let layer_buffer = ctx
            .rows(self.io.layers)
            .map(|h| h.buffer)
            .unwrap_or_else(|| self.placeholder_layer.clone());
        let place_key = (
            type_buffer.clone(),
            layer_buffer.clone(),
            self.placeholder_terrain.clone(),
        );
        if self.place_bind_group_key.as_ref() != Some(&place_key) {
            self.place_bind_group =
                Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Foliage Place BG"),
                    layout: &self.place_pipeline.get_bind_group_layout(0),
                    entries: &[
                        entry(0, self.place_uniforms.as_entire_binding()),
                        entry(1, type_buffer.as_entire_binding()),
                        entry(2, self.tile_table.as_entire_binding()),
                        entry(3, self.blade_arena.as_entire_binding()),
                        entry(4, self.place_queue.as_entire_binding()),
                        entry(5, self.counters.as_entire_binding()),
                        entry(
                            6,
                            wgpu::BindingResource::TextureView(&self.placeholder_terrain),
                        ),
                        entry(7, wgpu::BindingResource::Sampler(&self.terrain_sampler)),
                        entry(8, layer_buffer.as_entire_binding()),
                        entry(9, self.tile_frames.as_entire_binding()),
                        entry(10, self.queries.as_entire_binding()),
                        entry(11, self.hits.as_entire_binding()),
                        entry(12, self.ground_args.as_entire_binding()),
                        entry(13, self.bands_buffer.as_entire_binding()),
                        entry(14, self.place_parts.as_entire_binding()),
                        entry(15, self.place_scratch.as_entire_binding()),
                        entry(16, self.set_eyes.as_entire_binding()),
                    ],
                }));
            self.place_bind_group_key = Some(place_key);
        }
        let key = (ctx.camera.clone(), hiz_view.clone(), type_buffer.clone());
        if self.cull_bind_group_key.as_ref() != Some(&key) {
            self.cull_bind_group = Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Foliage Cull BG"),
                layout: &self.cull_bgl,
                entries: &[
                    entry(0, ctx.camera.as_entire_binding()),
                    entry(1, self.cull_uniforms.as_entire_binding()),
                    entry(2, self.tile_table.as_entire_binding()),
                    entry(3, self.blade_arena.as_entire_binding()),
                    entry(4, type_buffer.as_entire_binding()),
                    entry(5, self.visible_blades.as_entire_binding()),
                    entry(6, self.counters.as_entire_binding()),
                    entry(7, self.foliage_indirect.as_entire_binding()),
                    entry(8, self.tile_visibility.as_entire_binding()),
                    entry(9, wgpu::BindingResource::TextureView(&hiz_view)),
                    entry(10, self.wind.as_entire_binding()),
                    entry(11, self.tile_frames.as_entire_binding()),
                    entry(12, self.bands_buffer.as_entire_binding()),
                    entry(13, self.stats_buf.as_entire_binding()),
                ],
            }));
            self.cull_bind_group_key = Some(key);
        }
        let Some(cull_bg) = self.cull_bind_group.as_ref() else {
            return Ok(());
        };

        // The portals' chain rows this frame, and the occurrence cull's bind group over
        // them (while a chain draws).
        let chains = ctx.try_buffer(self.io.portal_chains);
        let stages = ctx.try_buffer(self.io.portal_stages);
        let occurrence_bg = match (self.chain_count > 0, chains, stages) {
            (true, Some(chains), Some(stages)) => {
                let (chains, stages) = (&chains, &stages);
                let stale = self
                    .occurrence_bind_group
                    .as_ref()
                    .is_none_or(|(c, s, _)| c != chains || s != stages);
                if stale {
                    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("Foliage Occurrence Cull BG"),
                        layout: &self.occurrence_bgl,
                        entries: &[
                            entry(0, chains.as_entire_binding()),
                            entry(1, stages.as_entire_binding()),
                            entry(2, self.chain_views.as_entire_binding()),
                            entry(3, self.occurrence_blades.as_entire_binding()),
                            entry(4, self.occurrence_chains.as_entire_binding()),
                            entry(5, self.occurrence_counters.as_entire_binding()),
                            entry(6, self.occurrence_indirect.as_entire_binding()),
                            entry(7, self.occurrence_tiles.as_entire_binding()),
                        ],
                    });
                    self.occurrence_bind_group = Some((chains.clone(), stages.clone(), group));
                }
                self.occurrence_bind_group
                    .as_ref()
                    .map(|(_, _, group)| group.clone())
            }
            _ => None,
        };

        // `ctx.graphics_cmds()`, not `ctx.compute_cmds()`: the two streams are submitted
        // as [compute, graphics], so anything recorded on the compute stream runs before
        // *all* graphics work and would Hi-Z-test against the previous frame's pyramid.
        let mut encoder = ctx.graphics_cmds();

        // Visible counts are per-frame; the overflow counters are too, so a single bad
        // frame does not look like a permanent budget failure.
        encoder.clear_buffer(&self.counters, 0, None);

        // This frame's interactors, gathered from wherever their rows are.
        encoder.clear_buffer(&self.interactors, 0, Some(4));
        if self.gather_rows > 0 {
            let source = ctx
                .rows(self.io.interactors)
                .map(|h| h.buffer)
                .unwrap_or_else(|| self.placeholder_interactor.clone());
            if self
                .gather_bind_group
                .as_ref()
                .is_none_or(|(key, _)| key != &source)
            {
                let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Foliage Interactors BG"),
                    layout: &self.gather_pipeline.get_bind_group_layout(0),
                    entries: &[
                        entry(0, self.gather_uniforms.as_entire_binding()),
                        entry(1, source.as_entire_binding()),
                        entry(2, self.interactors.as_entire_binding()),
                    ],
                });
                self.gather_bind_group = Some((source.clone(), group));
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Foliage Interactors"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.gather_pipeline);
            pass.set_bind_group(0, &self.gather_bind_group.as_ref().unwrap().1, &[]);
            pass.dispatch_workgroups(self.gather_rows.div_ceil(WORKGROUP_SIZE), 1, 1);
        }

        if self.place_tile_count > 0 || self.queued_tile_count > 0 {
            let Some(place_bg) = self.place_bind_group.as_ref() else {
                return Ok(());
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Foliage Place"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, place_bg, &[]);
            // Last frame's tiles from their answers (before this frame's queries take
            // their place in the exchange buffers): their ranges, then their tufts, a
            // workgroup a part, then their headers.
            if self.place_tile_count > 0 && self.place_part_count > 0 {
                let tiles = self.place_tile_count.div_ceil(WORKGROUP_SIZE);
                pass.set_pipeline(&self.place_reset_pipeline);
                pass.dispatch_workgroups(tiles, 1, 1);
                pass.set_pipeline(&self.place_bounds_pipeline);
                pass.dispatch_workgroups(self.place_part_count, 1, 1);
                pass.set_pipeline(&self.place_pipeline);
                pass.dispatch_workgroups(self.place_part_count, 1, 1);
                pass.set_pipeline(&self.place_finish_pipeline);
                pass.dispatch_workgroups(tiles, 1, 1);
            }
            // This frame's questions, a workgroup a part; the built-in ground answers them
            // at once, another ground in its own pass later in the frame.
            if self.queued_tile_count > 0 && self.query_part_count > 0 {
                pass.set_pipeline(&self.query_pipeline);
                pass.dispatch_workgroups(self.query_part_count, 1, 1);
                // Directly: the queries are counted here, and the bind group holds the
                // indirect header writable (one usage per dispatch).
                if !self.ground.is_external() {
                    pass.set_pipeline(&self.ground_plane_pipeline);
                    pass.dispatch_workgroups(
                        self.query_count.div_ceil(WORKGROUP_SIZE).max(1),
                        1,
                        1,
                    );
                }
            }
        }

        for (label, pipeline, groups) in [
            (
                "Foliage Tile Cull",
                &self.tile_cull_pipeline,
                [self.tile_dispatch_groups, 1],
            ),
            (
                "Foliage Cluster Cull",
                &self.cluster_cull_pipeline,
                [self.cluster_dispatch_width, self.cluster_dispatch_height],
            ),
            ("Foliage Finalize", &self.finalize_pipeline, [1, 1]),
        ] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, cull_bg, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
        }

        // What the portal chains show: each chain's tiles and clusters of the eye set it
        // draws, culled from its content's eye through its map, into the occurrences.
        encoder.clear_buffer(&self.occurrence_counters, 0, None);
        if let Some(occurrence_bg) = occurrence_bg.as_ref() {
            for (label, pipeline, groups) in [
                (
                    "Foliage Occurrence Tile Cull",
                    &self.occurrence_tile_pipeline,
                    [self.tile_dispatch_groups, self.chain_count, 1],
                ),
                (
                    "Foliage Occurrence Cluster Cull",
                    &self.occurrence_cluster_pipeline,
                    [
                        self.cluster_dispatch_width,
                        self.cluster_dispatch_height,
                        self.chain_count,
                    ],
                ),
                (
                    "Foliage Occurrence Finalize",
                    &self.occurrence_finalize_pipeline,
                    [1, 1, 1],
                ),
            ] {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, cull_bg, &[]);
                pass.set_bind_group(1, occurrence_bg, &[]);
                pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
            }
        } else {
            // No chain draws: the occurrences' draws are empty.
            encoder.clear_buffer(&self.occurrence_indirect, 0, None);
        }

        if matches!(self.readback_state, ReadbackState::Idle) {
            encoder.copy_buffer_to_buffer(
                &self.counters,
                0,
                &self.counters_readback,
                0,
                FOLIAGE_COUNTER_COUNT as u64 * 4,
            );
            self.readback_state = ReadbackState::CopySubmitted;
        }

        self.commands_recorded += 1;
        Ok(())
    }
}

fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// The bindings of `foliage_wind_resolve.wgsl`.
fn wind_resolve_entries() -> [wgpu::BindGroupLayoutEntry; 4] {
    [
        storage_entry(0, true),
        storage_entry(1, false),
        storage_entry(2, true),
        wgpu::BindGroupLayoutEntry {
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            ..storage_entry(3, true)
        },
    ]
}

/// State of the non-blocking counter readback. Never blocks the GPU; values may trail the
/// rendered frame by a frame or two, which is fine for telemetry.
enum ReadbackState {
    Idle,
    CopySubmitted,
    Mapping(Arc<std::sync::Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>),
}

/// Integer square root (exact; `(x as f32).sqrt()` loses precision above 2^24).
fn isqrt(value: u32) -> u32 {
    if value == 0 {
        return 0;
    }
    let value = u64::from(value);
    let mut guess = u64::from((value as f64).sqrt() as u32);
    while guess > 0 && guess * guess > value {
        guess -= 1;
    }
    while (guess + 1) * (guess + 1) <= value {
        guess += 1;
    }
    guess as u32
}

/// A host's (or a test's) handle to the graph's [`FoliagePlacePass`]
/// (`graph.offered(FOLIAGE_PLACE)`), shared with the [`FoliagePlaceNode`] that runs it.
#[derive(Clone)]
pub struct SharedFoliagePlace(Arc<Mutex<FoliagePlacePass>>);

impl SharedFoliagePlace {
    /// The pass; not to be held over a render.
    pub fn lock(&self) -> MutexGuard<'_, FoliagePlacePass> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The graph's handle to its [`FoliagePlacePass`].
pub const FOLIAGE_PLACE: Contract<Value<SharedFoliagePlace>> =
    Contract::<Value<SharedFoliagePlace>>::value("foliage_place", "helio.foliage.place");

/// The frames without a placed tile after which outstanding ones are given up
/// on: a ground that never answers, or has no chart where a set looks, must
/// not keep the view drawing. An answer takes one frame.
const PLACE_STALL_FRAMES: u32 = 16;

fn placement_wants_frames(outstanding: bool, stalled: u32) -> bool {
    outstanding && stalled < PLACE_STALL_FRAMES
}

/// [`FoliagePlacePass`] as a graph runs it, offering [`FOLIAGE_PLACE`].
pub struct FoliagePlaceNode {
    decls: Vec<PortDecl>,
    offered: Port<Value<SharedFoliagePlace>>,
    pass: SharedFoliagePlace,
}

impl FoliagePlaceNode {
    pub fn new(pass: FoliagePlacePass) -> Self {
        let mut io = Io::default();
        PlacePorts::declare(&mut io);
        let offered = io.offer("foliage_place", FOLIAGE_PLACE);
        Self {
            decls: io.into_ports(),
            offered,
            pass: SharedFoliagePlace(Arc::new(Mutex::new(pass))),
        }
    }
}

/// The pins of a node running [`FoliagePlaceNode`].
pub struct FoliagePlaceNodePorts;

impl Ports for FoliagePlaceNodePorts {
    fn declare(io: &mut Io) -> Self {
        PlacePorts::declare(io);
        io.offer("foliage_place", FOLIAGE_PLACE);
        Self
    }
}

impl RenderPass for FoliagePlaceNode {
    fn name(&self) -> &'static str {
        self.pass.lock().name()
    }
    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }
    fn offer(&self, io: &mut PassIo<'_>) {
        io.publish(self.offered, self.pass.clone());
    }
    fn publish(&self, io: &mut PassIo<'_>) {
        self.pass.lock().publish(io);
    }
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.pass.lock().is_member(scene)
    }
    fn on_leave(&mut self, device: &wgpu::Device) {
        self.pass.lock().on_leave(device);
    }
    fn needs_frame(&self) -> bool {
        self.pass.lock().needs_frame()
    }
    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.pass.lock().prepare(ctx)
    }
    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.pass.lock().execute(ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_asks_for_frames_while_it_progresses_and_gives_up_when_it_cannot() {
        assert!(placement_wants_frames(true, 0));
        assert!(!placement_wants_frames(false, 0));
        assert!(!placement_wants_frames(true, PLACE_STALL_FRAMES));
    }

    #[test]
    fn isqrt_is_exact_at_and_around_perfect_squares() {
        assert_eq!(isqrt(0), 0);
        assert_eq!(isqrt(1), 1);
        for root in 1u32..1024 {
            let square = root * root;
            assert_eq!(isqrt(square), root);
            assert_eq!(isqrt(square - 1), root - 1);
            assert_eq!(isqrt(square + 1), root);
        }
        assert_eq!(isqrt(u32::MAX), 65535);
        assert_eq!(isqrt(1 << 30), 1 << 15);
    }

    #[test]
    fn every_preset_plans_bands_that_fit_the_query_budget_and_index_space() {
        for quality in [
            FoliageQuality::Low,
            FoliageQuality::Medium,
            FoliageQuality::High,
            FoliageQuality::Ultra,
        ] {
            let bands = plan_bands(&FoliageRange {
                range: quality.range(),
                cluster_edge: isqrt(quality.cluster_granularity()),
                ..FoliageRange::default()
            });
            for b in bands.bands() {
                // A tile's queries fit one frame's budget, and its records the 16-bit
                // tile-local index of a visible reference.
                assert!(
                    b.candidate_grid * b.candidate_grid <= QUERY_CAPACITY,
                    "{quality:?}: {}² candidates",
                    b.candidate_grid
                );
                assert!(b.slab <= crate::MAX_BLADES_PER_TILE);
            }
            // The arena stays bounded however far the bands reach.
            assert!(
                bands.records() * BLADE_BYTES < 96 * 1024 * 1024,
                "{quality:?}: {} records",
                bands.records()
            );
        }
    }

    #[test]
    fn gpu_record_sizes_match_the_wgsl_mirrors() {
        assert_eq!(TILE_BYTES, 32);
        assert_eq!(FRAME_BYTES, 64);
        assert_eq!(BLADE_BYTES, 16);
        assert_eq!(TYPE_BYTES, 128);
        assert_eq!(LAYER_BYTES, 32);
        assert_eq!(std::mem::size_of::<GpuFoliageBands>(), 480);
        assert_eq!(MAX_FOLIAGE_TYPES, 256, "the 8-bit type id caps this");
    }

    #[test]
    fn wind_resolve_layout_matches_wgsl() {
        let source = helio_core::shader::resolve_with(
            include_str!("../shaders/foliage_wind_resolve.wgsl"),
            &WIND_RESOLVE_SNIPPETS,
        );
        let entries = wind_resolve_entries();
        helio_core::shader::verify_entry_layout(&source, "cs_resolve_wind", &[(0, &entries)])
            .unwrap_or_else(|e| panic!("foliage_wind_resolve: {e}"));
    }
}
