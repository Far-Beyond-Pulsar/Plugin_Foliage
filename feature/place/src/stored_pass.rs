//! The stored foliage cull: which plants of the level's stored layers are on screen.
//!
//! The first half ([`StoredCullPass`]) runs before the G-buffer phase, on the main encoder: one lane
//! sizes the cell stage by the layers' real cell counts, the cell stage tests a layer's cells and lists
//! the survivors, the plant stage tests the plants of each surviving cell and lists those, near or far
//! by the impostor switch rule. Cost follows the cells in view and the plants of those cells, never the
//! file's plant count, and the CPU visits no cell and no plant. The lists and counters are published
//! under [`STORED_VISIBLE`], [`STORED_COUNTERS`] and [`STORED_NEAR_LIST`] (the near plants on their own,
//! so a pass that draws near plants runs one lane a near plant) for the passes that draw them.
//! While nothing the list is made from changes (the camera, the pools, the settings) the list is
//! kept and nothing is dispatched (`foliage.stored_reuse_lists`, [`StoredListRevision`]).
//! Two more stages keep the Clade budget, within the frame: the plants a layer draws as Clades never cost
//! more clusters, each at its coarsest, than the virtual-geometry run's bins hold; the nearest are kept and
//! the rest listed far, as their impostors ([`crate::clade_clusters`]). A layer that asked for virtual
//! geometry draws a near plant as its Clade or lists it far; it never draws the plant's mesh.
//!
//! Occlusion is two passes (`foliage.stored_cull_occlusion`). The first half tests cells and far plants
//! against the frame's depth pyramid, which holds the last frame's depth, and sets aside what it hides.
//! The second half ([`StoredCullPass::late_pass`], a drawer of the G-buffer phase after the meshes and
//! the near plants) tests what was set aside against a pyramid of this frame's depth
//! ([`StoredCullPass::LATE_HIZ`]) and lists what that does not hide, in the same list, ahead of the
//! passes that draw far plants. A plant is left out only when both depths hide it, so a plant the
//! camera's motion or a moved occluder reveals is drawn in the frame it shows. The first half sets
//! nothing aside without a second half to list it. `shaders/stored_cull.wgsl` has the rest.

use helio_core::graph::ports::{Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture};
use helio_core::{BufferHandle, PassIo, PortReads};
use helio_foliage_api::{STORED_CELLS, STORED_INSTANCES, STORED_TYPES, STORED_TYPE_GEOMETRY};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_foliage_api::{
    StoredCounters, StoredVisible, MAX_LAYERS, STORED_CELLS_BUFFER, STORED_CELLS_HANDLES,
    STORED_COUNTERS, STORED_INSTANCES_BUFFER, STORED_INSTANCES_HANDLES, STORED_LAYER_FLAGS,
    STORED_LAYER_FLAG_HANDLES, STORED_LAYER_ROWS, STORED_NEAR_LIST, STORED_NEAR_LIST_BYTES,
    STORED_NEAR_LIST_HEADER_WORDS, STORED_TYPES_BUFFER, STORED_TYPES_HANDLES, STORED_TYPE_ATLAS,
    STORED_TYPE_GEOMETRY_BUFFER, STORED_VISIBLE, VISIBLE_CAPACITY,
};
use helio_mesh_api::{ImpostorSwitch, VgRunOffers, IMPOSTOR_MAX_SLOTS, IMPOSTOR_READY};
use wgpu::util::DeviceExt;

use crate::clade_budget::{
    clade_clusters, held_eye, CladeRowBudget, CLADE_ASKED, CLADE_CANDIDATES, CLADE_CUT,
    CLADE_FORM_SNIPPET, CLADE_KEPT, CLADE_WORDS,
};
use crate::stored_hold::ListHold;
use crate::stored_live::{StoredLive, StoredLiveValues};

/// Surviving cells a frame holds (two layers at `MAX_CELLS_PER_LAYER`); a 15 km forest has about 13 500 cells.
pub const CELL_CAPACITY: u32 = 65536;

/// The snippets `stored_cull.wgsl` is compiled with.
pub const STORED_CULL_SNIPPETS: [helio_core::shader::ShaderSnippet; 13] = [
    helio_foliage_api::STORED_LAYERS_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_foliage_api::VISIBILITY_SNIPPET,
    helio_mesh_api::REPRESENTATION_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
    helio_mesh_api::OWNED_GEOMETRY_SNIPPET,
    helio_foliage_api::STORED_GEOMETRY_SNIPPET,
    helio_mesh_api::OWNED_COMPOSED_SNIPPET,
    helio_mesh_api::CLADE_FORM_SNIPPET,
    CLADE_FORM_SNIPPET,
    helio_foliage_api::STORED_ATLAS_SNIPPET,
];

/// The half width of the band over which plants change hands between the points and the impostors, as a
/// fraction of the handover size (the reference's +-25%).
pub const POINT_BAND: f32 = 0.25;

/// Mirrors `StoredCullUniforms` (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct StoredCullUniforms {
    pub layer_count: u32,
    pub screen_width: u32,
    pub screen_height: u32,
    pub hiz_mip_count: u32,
    /// 1: the pyramid bound with these uniforms holds depth the stages may cull by (the first half:
    /// the last frame's, in this frame's origin; the second half: this frame's).
    pub hiz_valid: u32,
    pub visible_capacity: u32,
    pub cell_capacity: u32,
    /// The most a plant leans in the wind (metres a metre of height, `StoredSway::lean_bound`; 0:
    /// nothing leans): the frustum tests pad their bounds by it.
    pub sway_lean: f32,
    pub view_height: f32,
    pub switch_pixels: f32,
    pub dissolve_band: f32,
    pub draw_distance: f32,
    /// The frame's world origin, xyz (`ctx.world_origin`); w: 1 while the virtual-geometry run's
    /// pipelines are still compiling (every plant it would draw is listed far, never drawn as its mesh).
    pub origin: [f32; 4],
    /// x: handover pixels of the far points (0: none), y: the band's half width, z: thinning by size
    /// pixels (0: off), w: the Clade budget in clusters ([`clade_clusters`]; 0: no Clade is drawn).
    pub points: [f32; 4],
    /// xyz: the point the Clades' distances are measured from ([`held_eye`]), frame space, w: the error in
    /// pixels under which a Clade may draw as its proxy ([`crate::PROXY_MAX_ERROR_PIXELS`]).
    pub clade_eye: [f32; 4],
    /// The atlas slots the impostors draw from, while plants whose type has no resident atlas are drawn as
    /// geometry at any size (`foliage.fill_missing_stand_ins`); 0: they are listed far and draw nothing.
    pub stand_in_slots: u32,
    pub _pad: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<StoredCullUniforms>() == 112);

/// Moves each time the cull writes its list: what reads the list and keeps its own result
/// ([`crate::StoredExpandPass`]) redoes it then. Clones share it.
#[derive(Clone, Default)]
pub struct StoredListRevision(Arc<AtomicU64>);

impl StoredListRevision {
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    pub(crate) fn advance(&self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

/// Dispatches of the same inputs before the list is kept: a Clade cut that moves out lets its plants in
/// from the next list on, so the second is the first that is right.
const SETTLE: u32 = 2;

/// Whether the owner lists any stored layer to draw. It publishes no list while there is none, or
/// every one of them is hidden.
pub fn lists_layers(buffers: &helio_core::SceneBufferProjection) -> bool {
    buffers
        .get(helio_core::BufferKey::of(STORED_LAYER_ROWS.name()))
        .is_some()
}

/// Whether the last frame's membership round found a stored layer to list. Set by [`StoredCullPass`];
/// the depth pyramids and second passes that only serve stored plants are gated on it, so a level with
/// no stored foliage builds no pyramid.
#[derive(Clone, Debug, Default)]
pub struct StoredListing(Arc<std::sync::atomic::AtomicBool>);

impl StoredListing {
    fn set(&self, listing: bool) {
        self.0.store(listing, std::sync::atomic::Ordering::Relaxed);
    }

    /// A member gate open while a stored layer exists, and while `outer` (the gate already in force) is.
    pub fn gate(&self, outer: Option<helio_core::MemberGate>) -> helio_core::MemberGate {
        let listing = self.clone();
        Arc::new(move || {
            listing.0.load(std::sync::atomic::Ordering::Relaxed)
                && outer.as_ref().is_none_or(|open| open())
        })
    }
}

/// Whether the content of the named pools changed: a signature of their allocations and contents.
pub(crate) fn pools_signature(
    pool: impl Fn(&'static str) -> Option<BufferHandle>,
    names: &[&'static str],
) -> u64 {
    names.iter().fold(0u64, |sum, name| {
        let part = pool(name).map_or(u64::MAX, |handle| {
            handle.epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ handle.content_generation.rotate_left(29)
        });
        (sum ^ part)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9)
            .rotate_left(31)
    })
}

/// The scene columns a stored pass reads, each with the name of its pool.
#[derive(Clone, Default)]
pub(crate) struct PoolPorts(Vec<(&'static str, Port<Buffer>)>);

impl PoolPorts {
    pub(crate) fn add<R>(&mut self, io: &mut Io, contract: helio_core::BufferContract<R>) {
        self.0.push((contract.name(), io.scene(contract)));
    }

    /// The rows of the pool `name` this frame; `None` while it has none, or for a pool the pass does not declare.
    pub(crate) fn handle(&self, ctx: &impl PortReads, name: &str) -> Option<BufferHandle> {
        self.0
            .iter()
            .find(|(pool, _)| *pool == name)
            .and_then(|(_, port)| ctx.rows(*port))
    }

    pub(crate) fn buffer(&self, ctx: &impl PortReads, name: &str) -> Option<wgpu::Buffer> {
        self.handle(ctx, name).map(|handle| handle.buffer)
    }

    pub(crate) fn all(&self, ctx: &impl PortReads, names: &[&str]) -> bool {
        names.iter().all(|name| self.handle(ctx, name).is_some())
    }

    /// The owner lists a stored layer to draw ([`lists_layers`]).
    pub(crate) fn lists_layers(&self, ctx: &impl PortReads) -> bool {
        self.handle(ctx, STORED_LAYER_ROWS.name()).is_some()
    }

    /// A signature of every pool declared.
    pub(crate) fn signature(&self, ctx: &impl PortReads) -> u64 {
        let names: Vec<&'static str> = self.0.iter().map(|(name, _)| *name).collect();
        pools_signature(|name| self.handle(ctx, name), &names)
    }
}

/// What the cull reads and writes. Its two halves share the lists.
#[derive(Clone, Default)]
pub struct CullPorts {
    pools: PoolPorts,
    hiz: Option<Opt<Texture>>,
    lists: Option<ListPorts>,
}

#[derive(Clone, Copy)]
struct ListPorts {
    visible: Port<Buffer>,
    counters: Port<Buffer>,
    near_list: Port<Buffer>,
}

impl Ports for CullPorts {
    fn declare(io: &mut Io) -> Self {
        let mut pools = PoolPorts::default();
        pools.add(io, STORED_INSTANCES);
        pools.add(io, STORED_INSTANCES_HANDLES);
        pools.add(io, STORED_CELLS);
        pools.add(io, STORED_CELLS_HANDLES);
        pools.add(io, STORED_TYPES);
        pools.add(io, STORED_TYPES_HANDLES);
        pools.add(io, STORED_LAYER_FLAGS);
        pools.add(io, STORED_LAYER_FLAG_HANDLES);
        pools.add(io, STORED_TYPE_GEOMETRY);
        pools.add(io, STORED_LAYER_ROWS);
        pools.add(io, helio_mesh_api::OWNED_GEOMETRY);
        pools.add(io, helio_mesh_api::OWNED_COMPOSED);
        pools.add(io, STORED_TYPE_ATLAS);
        pools.add(io, IMPOSTOR_READY);
        pools.add(io, helio_mesh_api::IMPOSTOR_THUMBS);
        Self {
            pools,
            // The last frame's depth, which only the first of two halves culls by.
            hiz: Some(io.maybe("hiz", helio_frame_api::depth::HIZ)),
            lists: Some(ListPorts {
                visible: io.publish("stored_visible", STORED_VISIBLE),
                counters: io.publish("stored_counters", STORED_COUNTERS),
                near_list: io.publish("stored_near_list", STORED_NEAR_LIST),
            }),
        }
    }
}

/// What the cull's second half reads.
#[expect(
    dead_code,
    reason = "declared so the graph orders the pass after its writer"
)]
#[derive(Clone, Copy)]
pub struct CullLatePorts {
    visible: Port<Buffer>,
    counters: Port<Buffer>,
    hiz: Opt<Texture>,
}

impl Ports for CullLatePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            visible: io.read("stored_visible", STORED_VISIBLE),
            counters: io.read("stored_counters", STORED_COUNTERS),
            hiz: io.maybe("late_hiz", StoredCullPass::LATE_HIZ),
        }
    }
}

/// Everything a list depends on besides the buffers bound: with the same, the same list.
#[derive(Clone, PartialEq)]
struct ListKey {
    /// The host's camera generation (jitter is not a change).
    camera_generation: u64,
    /// The camera itself, without the elements the jitter moves (the projection's translation).
    camera: [f32; 34],
    pools: u64,
    /// The uniforms without `hiz_valid`: a list that is kept is never cut by depth.
    uniforms: [u8; std::mem::size_of::<StoredCullUniforms>()],
}

/// The view, the projection without the elements the jitter moves (column 2's x and y, and column 3's
/// for an orthographic projection) and the eye.
fn steady_camera(camera: &helio_core::GpuCameraUniforms) -> [f32; 34] {
    let mut steady = [0.0; 34];
    steady[..16].copy_from_slice(&camera.view);
    steady[16..24].copy_from_slice(&camera.proj[..8]);
    steady[24..26].copy_from_slice(&camera.proj[10..12]);
    steady[26..28].copy_from_slice(&camera.proj[14..16]);
    steady[28..32].copy_from_slice(&camera.position_near);
    steady
}

/// The bytes of the uniforms that decide the list.
fn key_bytes(uniforms: StoredCullUniforms) -> [u8; std::mem::size_of::<StoredCullUniforms>()] {
    let mut bytes = [0; std::mem::size_of::<StoredCullUniforms>()];
    bytes.copy_from_slice(bytemuck::bytes_of(&StoredCullUniforms {
        hiz_valid: 0,
        ..uniforms
    }));
    bytes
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

/// The stages' compute pipelines: the first half's, then the second half's.
pub struct StoredCullStages {
    pub cell_args: wgpu::ComputePipeline,
    pub cells: wgpu::ComputePipeline,
    pub instances: wgpu::ComputePipeline,
    pub clade: wgpu::ComputePipeline,
    pub settle: wgpu::ComputePipeline,
    pub late_args: wgpu::ComputePipeline,
    pub late_cells: wgpu::ComputePipeline,
    pub late_instances: wgpu::ComputePipeline,
    pub late_plants: wgpu::ComputePipeline,
}

/// The bind group layout of `stored_cull.wgsl`.
pub fn cull_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage Cull BGL"),
        entries: &[
            storage_entry(0, true),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, true),
            storage_entry(7, true),
            // The depth pyramid: loaded, never sampled.
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            storage_entry(10, false),
            storage_entry(11, false),
            storage_entry(12, false),
            storage_entry(13, false),
            storage_entry(14, true),
            storage_entry(15, true),
            storage_entry(16, true),
            storage_entry(17, true),
            storage_entry(18, true),
            storage_entry(19, true),
            storage_entry(20, false),
            storage_entry(21, false),
            storage_entry(22, false),
            storage_entry(23, false),
            storage_entry(24, false),
            storage_entry(25, true),
            storage_entry(26, true),
        ],
    })
}

/// The stages' pipelines over `bgl`.
pub fn cull_pipelines(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> StoredCullStages {
    let shader = helio_core::shader::module_with(
        device,
        "Stored Foliage Cull Shader",
        helio_core::include_wgsl!("../shaders/stored_cull.wgsl"),
        &STORED_CULL_SNIPPETS,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Stored Foliage Cull Layout"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let pipeline = |label: &str, entry_point: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    StoredCullStages {
        cell_args: pipeline("Stored Foliage Cell Dispatch", "cs_cell_args"),
        cells: pipeline("Stored Foliage Cells", "cs_cells"),
        instances: pipeline("Stored Foliage Instances", "cs_instances"),
        clade: pipeline("Stored Foliage Clade Budget", "cs_clade"),
        settle: pipeline("Stored Foliage Clades", "cs_settle"),
        late_args: pipeline("Stored Foliage Late Dispatch", "cs_late_args"),
        late_cells: pipeline("Stored Foliage Late Cells", "cs_late_cells"),
        late_instances: pipeline("Stored Foliage Late Instances", "cs_late_instances"),
        late_plants: pipeline("Stored Foliage Late Plants", "cs_late_plants"),
    }
}

/// The lists of what the first half sets aside: `cells` cells (8 bytes each) and `plants` plants
/// ([`StoredVisible`] each), at least one entry each.
fn late_lists(device: &wgpu::Device, cells: u32, plants: u32) -> (wgpu::Buffer, wgpu::Buffer) {
    let buffer = |label: &str, size: u64| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    (
        buffer("Stored Foliage Late Cells", u64::from(cells.max(1)) * 8),
        buffer(
            "Stored Foliage Late Plants",
            u64::from(plants.max(1)) * std::mem::size_of::<StoredVisible>() as u64,
        ),
    )
}

/// What the cull's stages write: the lists it publishes and its own work.
#[derive(Clone)]
pub struct StoredCullBuffers {
    /// Surviving cells: (layer, cell) each, [`CELL_CAPACITY`] of them.
    pub cell_list: wgpu::Buffer,
    /// The plant stage's dispatch (x, 1, 1), then the cells asked for.
    pub cell_args: wgpu::Buffer,
    /// `cell_args`' dispatch words, copied between the stages: a buffer a stage writes as storage
    /// cannot also be its indirect arguments in the same dispatch.
    pub cell_dispatch: wgpu::Buffer,
    /// [`StoredCounters`].
    pub counters: wgpu::Buffer,
    /// The visible list ([`STORED_VISIBLE`]).
    pub visible: wgpu::Buffer,
    /// Entries `visible` holds.
    pub visible_capacity: u32,
    /// The Clade budget's words ([`CLADE_WORDS`]), then its candidates ([`CLADE_CANDIDATES`]). Its cut
    /// ([`CLADE_CUT`]) is kept across frames.
    pub clade: wgpu::Buffer,
    /// The near list ([`STORED_NEAR_LIST`]).
    pub near_list: wgpu::Buffer,
    /// The stages' words ([`StoredCullStages::WORK_WORDS`], `W_*`).
    pub work: wgpu::Buffer,
    /// `work`, copied for the stages it dispatches.
    pub stage_dispatch: wgpu::Buffer,
    /// Cells and plants the first half's depth test set aside for the second.
    pub late_cells: wgpu::Buffer,
    pub late_plants: wgpu::Buffer,
}

impl StoredCullBuffers {
    fn new(device: &wgpu::Device, visible_entries: u32, late_cells: u32, late_plants: u32) -> Self {
        Self::sized(
            device,
            visible_entries,
            late_cells,
            late_plants,
            u64::from(CLADE_WORDS + CLADE_CANDIDATES) * 4,
            STORED_NEAR_LIST_BYTES,
        )
    }

    fn sized(
        device: &wgpu::Device,
        visible_entries: u32,
        late_cells: u32,
        late_plants: u32,
        clade_bytes: u64,
        near_list_bytes: u64,
    ) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let indirect = wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST;
        let visible_entries = visible_entries.clamp(1, VISIBLE_CAPACITY);
        let work_bytes = u64::from(StoredCullStages::WORK_WORDS) * 4;
        let late = late_lists(device, late_cells, late_plants);
        Self {
            cell_list: buffer(
                "Stored Foliage Cell List",
                u64::from(CELL_CAPACITY) * 8,
                storage,
            ),
            cell_args: buffer("Stored Foliage Cell Args", 16, storage),
            cell_dispatch: buffer("Stored Foliage Cell Dispatch", 16, indirect),
            counters: buffer(
                "Stored Foliage Counters",
                std::mem::size_of::<StoredCounters>() as u64,
                storage,
            ),
            visible: buffer(
                "Stored Foliage Visible",
                u64::from(visible_entries) * std::mem::size_of::<StoredVisible>() as u64,
                storage,
            ),
            visible_capacity: visible_entries,
            clade: buffer("Stored Foliage Clade Budget", clade_bytes, storage),
            near_list: buffer("Stored Foliage Near List", near_list_bytes, storage),
            work: buffer("Stored Foliage Cull Work", work_bytes, storage),
            stage_dispatch: buffer("Stored Foliage Stage Dispatch", work_bytes, indirect),
            late_cells: late.0,
            late_plants: late.1,
        }
    }

    /// One entry a list: what a pass holds while there is no stored layer. No stage runs over it.
    fn empty(device: &wgpu::Device) -> Self {
        let empty = Self::sized(device, 1, 1, 1, 16, 16);
        Self {
            visible_capacity: 0,
            ..empty
        }
    }

    /// Gives the lists' memory back once the frames that use them are done.
    fn release(&self) {
        for buffer in [
            &self.visible,
            &self.clade,
            &self.near_list,
            &self.late_cells,
            &self.late_plants,
        ] {
            helio_core::gpu_cache::release_replaced_buffer(buffer);
        }
    }

    /// The stages' bind group over `uniforms`, the depth pyramid `hiz` and the pools they read, in the
    /// order [`StoredCullStages::POOLS`] names.
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        hiz: &wgpu::TextureView,
        pools: &[&wgpu::Buffer; StoredCullStages::POOLS.len()],
    ) -> wgpu::BindGroup {
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Stored Foliage Cull BG"),
            layout,
            entries: &[
                entry(0, pools[0]),
                entry(1, uniforms),
                entry(2, pools[1]),
                entry(3, pools[2]),
                entry(4, pools[3]),
                entry(5, pools[4]),
                entry(6, pools[5]),
                entry(7, pools[6]),
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(hiz),
                },
                entry(10, &self.cell_list),
                entry(11, &self.cell_args),
                entry(12, &self.counters),
                entry(13, &self.visible),
                entry(14, pools[7]),
                entry(15, pools[8]),
                entry(16, pools[9]),
                entry(17, pools[10]),
                entry(18, pools[11]),
                entry(19, pools[12]),
                entry(20, &self.clade),
                entry(21, &self.near_list),
                entry(22, &self.work),
                entry(23, &self.late_cells),
                entry(24, &self.late_plants),
                entry(25, pools[13]),
                entry(26, pools[14]),
            ],
        })
    }
}

/// One compute pass of a stage: `Ok(n)` workgroups, or the dispatch at an offset of a buffer.
fn stage(
    encoder: &mut helio_core::CommandRecorder<'_>,
    group: &wgpu::BindGroup,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    groups: Result<u32, (&wgpu::Buffer, u64)>,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    match groups {
        Ok(x) => pass.dispatch_workgroups(x, 1, 1),
        Err((buffer, offset)) => pass.dispatch_workgroups_indirect(buffer, offset),
    }
}

impl StoredCullStages {
    /// Words of the stages' work buffer (`work` of the shader).
    pub const WORK_WORDS: u32 = 24;
    /// Word of the cell stage's dispatch (x, y, z).
    pub const W_CELLS_DISPATCH: u32 = 0;
    /// Word counting the cells the last frame's depth hid.
    pub const W_HIDDEN_CELLS: u32 = 3;
    /// Word of the dispatch of the second half's cell stage.
    pub const W_LATE_CELLS_DISPATCH: u32 = 4;
    /// Word holding the cells set aside for the second half.
    pub const W_LATE_CELLS: u32 = 7;
    /// Word of the dispatch of the second half's plant stage.
    pub const W_LATE_PLANTS_DISPATCH: u32 = 8;
    /// Word holding the plants set aside for the second half.
    pub const W_LATE_PLANTS: u32 = 11;
    /// Word counting the plants the last frame's depth hid.
    pub const W_HIDDEN_PLANTS: u32 = 12;
    /// Words counting the cells and plants set aside that this frame's depth did not hide.
    pub const W_RECOVERED_CELLS: u32 = 13;
    pub const W_RECOVERED_PLANTS: u32 = 14;
    /// Word counting the near plants listed.
    pub const W_NEAR_ASKED: u32 = 15;
    /// Word of the dispatch of the stage that settles the Clades listed near.
    pub const W_SETTLE_DISPATCH: u32 = 16;
    /// Word counting the plants in view that nothing draws (no resident atlas, no Clade in the budget), and
    /// word counting those drawn as geometry past the switch size for want of an atlas.
    pub const W_MISSING: u32 = 19;
    pub const W_FILLED: u32 = 20;
    /// Word counting the plants in view past the distance their kind is drawn to.
    pub const W_ENDED: u32 = 21;

    /// Cells the second half holds: every cell a frame can list.
    pub const LATE_CELL_CAPACITY: u32 = CELL_CAPACITY;
    /// Plants the second half holds (16 bytes each, 16 MiB). A plant past it is listed by the first
    /// half, untested, so the capacity bounds what depth can save and never what is drawn.
    pub const LATE_PLANT_CAPACITY: u32 = 1 << 20;

    /// The pools the stages read, in the order [`StoredCullBuffers::bind_group`] takes them (the
    /// cameras first, which are not a pool).
    pub const POOLS: [&'static str; 15] = [
        "cameras",
        STORED_INSTANCES_BUFFER,
        STORED_INSTANCES_HANDLES.name(),
        STORED_CELLS_BUFFER,
        STORED_CELLS_HANDLES.name(),
        STORED_TYPES_BUFFER,
        STORED_TYPES_HANDLES.name(),
        STORED_LAYER_FLAGS.name(),
        STORED_LAYER_FLAG_HANDLES.name(),
        STORED_TYPE_GEOMETRY_BUFFER,
        helio_mesh_api::OWNED_GEOMETRY.name(),
        STORED_LAYER_ROWS.name(),
        helio_mesh_api::OWNED_COMPOSED.name(),
        STORED_TYPE_ATLAS.name(),
        IMPOSTOR_READY.name(),
    ];

    /// The buffers of a cull over a visible list of `visible_entries` entries (at most
    /// [`VISIBLE_CAPACITY`]) whose second half holds `late_cells` cells and `late_plants` plants
    /// (one entry each without a second half).
    pub fn buffers(
        device: &wgpu::Device,
        visible_entries: u32,
        late_cells: u32,
        late_plants: u32,
    ) -> StoredCullBuffers {
        StoredCullBuffers::new(device, visible_entries, late_cells, late_plants)
    }

    /// A depth pyramid that hides nothing (one texel of the farthest depth), for a group whose uniforms
    /// have `hiz_valid` 0 or whose frame has no pyramid.
    pub fn open_depth(device: &wgpu::Device) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Stored Foliage Open Depth"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Records the first half over a bound group: the counters, the work words and the near list's
    /// header cleared, the cell stage sized by the layers' cells, then the cells and their plants.
    /// `clade`: the Clade budget's stages too. They list the Clades for the near drawers, so without them
    /// no plant of a layer that draws Clades reaches one.
    pub fn record(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        group: &wgpu::BindGroup,
        buffers: &StoredCullBuffers,
        clade: bool,
    ) {
        let work_bytes = u64::from(Self::WORK_WORDS) * 4;
        encoder.clear_buffer(&buffers.counters, 0, None);
        encoder.clear_buffer(&buffers.work, 0, None);
        encoder.clear_buffer(
            &buffers.near_list,
            0,
            Some(u64::from(STORED_NEAR_LIST_HEADER_WORDS) * 4),
        );
        // This frame's counts; the cut, after them, is the last frame's.
        encoder.clear_buffer(&buffers.clade, 0, Some(u64::from(CLADE_CUT) * 4));
        stage(
            encoder,
            group,
            "Stored Foliage Cell Dispatch",
            &self.cell_args,
            Ok(1),
        );
        encoder.copy_buffer_to_buffer(&buffers.work, 0, &buffers.stage_dispatch, 0, work_bytes);
        stage(
            encoder,
            group,
            "Stored Foliage Cells",
            &self.cells,
            Err((
                &buffers.stage_dispatch,
                u64::from(Self::W_CELLS_DISPATCH) * 4,
            )),
        );
        encoder.copy_buffer_to_buffer(&buffers.cell_args, 0, &buffers.cell_dispatch, 0, 16);
        stage(
            encoder,
            group,
            "Stored Foliage Instances",
            &self.instances,
            Err((&buffers.cell_dispatch, 0)),
        );
        if clade {
            stage(
                encoder,
                group,
                "Stored Foliage Clade Budget",
                &self.clade,
                Ok(1),
            );
            encoder.copy_buffer_to_buffer(&buffers.work, 0, &buffers.stage_dispatch, 0, work_bytes);
            stage(
                encoder,
                group,
                "Stored Foliage Clades",
                &self.settle,
                Err((
                    &buffers.stage_dispatch,
                    u64::from(Self::W_SETTLE_DISPATCH) * 4,
                )),
            );
        }
    }

    /// Records the second half over a group that binds this frame's depth pyramid (and uniforms with
    /// `hiz_valid` 1), after [`Self::record`] in the same frame: what the first half set aside is
    /// listed unless this depth hides it too.
    pub fn record_late(
        &self,
        encoder: &mut helio_core::CommandRecorder<'_>,
        group: &wgpu::BindGroup,
        buffers: &StoredCullBuffers,
    ) {
        let work_bytes = u64::from(Self::WORK_WORDS) * 4;
        stage(
            encoder,
            group,
            "Stored Foliage Late Dispatch",
            &self.late_args,
            Ok(1),
        );
        encoder.copy_buffer_to_buffer(&buffers.work, 0, &buffers.stage_dispatch, 0, work_bytes);
        stage(
            encoder,
            group,
            "Stored Foliage Late Cells",
            &self.late_cells,
            Err((
                &buffers.stage_dispatch,
                u64::from(Self::W_LATE_CELLS_DISPATCH) * 4,
            )),
        );
        encoder.copy_buffer_to_buffer(&buffers.cell_args, 0, &buffers.cell_dispatch, 0, 16);
        stage(
            encoder,
            group,
            "Stored Foliage Late Instances",
            &self.late_instances,
            Err((&buffers.cell_dispatch, 0)),
        );
        stage(
            encoder,
            group,
            "Stored Foliage Late Plants",
            &self.late_plants,
            Err((
                &buffers.stage_dispatch,
                u64::from(Self::W_LATE_PLANTS_DISPATCH) * 4,
            )),
        );
    }
}

/// The pipelines and their layout, shared by the two halves.
struct CullParts {
    stages: StoredCullStages,
    bgl: wgpu::BindGroupLayout,
}

/// What the first half leaves for the second on a frame it set plants aside: the lists it wrote, the
/// pools it bound and the uniforms it culled with.
struct LatePending {
    buffers: StoredCullBuffers,
    pools: Vec<wgpu::Buffer>,
    uniforms: StoredCullUniforms,
}

/// The two halves' link.
#[derive(Default)]
struct LateLink(Mutex<Option<LatePending>>);

impl LateLink {
    fn set(&self, pending: Option<LatePending>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = pending;
    }

    fn take(&self) -> Option<LatePending> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

/// The stored foliage cull pass (the first half; [`Self::late_pass`] is the second).
pub struct StoredCullPass {
    decls: Vec<PortDecl>,
    listing: StoredListing,
    io: CullPorts,
    parts: Arc<CullParts>,
    uniforms: wgpu::Buffer,
    /// The lists, one entry each until the level has a stored layer ([`Self::follow_layers`]).
    buffers: StoredCullBuffers,
    hold: ListHold,
    held: bool,
    /// Entries the visible list holds once made.
    list_capacity: u32,
    placeholder_pool: wgpu::Buffer,
    /// Bound while the frame has no depth pyramid to cull by.
    open_depth: wgpu::TextureView,
    /// The bind group, with the pools and the pyramid it binds.
    bind_group: Option<(Vec<wgpu::Buffer>, wgpu::TextureView, wgpu::BindGroup)>,
    /// Keep the list while nothing it is made from changes (`foliage.stored_reuse_lists`).
    pub reuse: bool,
    revision: StoredListRevision,
    /// This frame's inputs, and the last dispatched ones with how many times in a row.
    frame_key: Option<ListKey>,
    listed_key: Option<ListKey>,
    settled: u32,
    /// The second half, once one was taken: without it nothing is culled by depth.
    late: Option<Arc<LateLink>>,
    /// This frame's uniforms, and whether its first half culls by depth.
    frame_uniforms: StoredCullUniforms,
    /// The origin of the last frame culled: the frame's pyramid holds depth drawn in it.
    depth_origin: Option<[u32; 3]>,
    /// When plants are listed near or far.
    pub switch: ImpostorSwitch,
    /// Metres past which no plant is listed; 0: no limit.
    pub draw_distance: f32,
    /// The settings read every frame: thinning by size, the far points' size, the Clade budget's limit.
    live: StoredLive,
    /// Those the last frame was made with: while they differ from what they are now, a frame is asked for
    /// (a viewport at rest draws none by itself).
    drawn: StoredLiveValues,
    /// The stored plants' virtual-geometry run: until its pipelines landed
    /// (`VgRunGate::pipelines_ready`), every plant it would draw is listed far
    /// (its impostor), as one past the Clade budget is.
    pub vg_gate: Option<helio_mesh_api::VgRunGate>,
    /// Where the run says what a bin of it holds (`VgRunOffers::cluster_capacity`): the Clade budget is a
    /// share of it. `None`: no run, so no plant is drawn as a Clade.
    vg_run: Option<VgRunOffers>,
    /// The point the Clades' distances are measured from, in world space ([`held_eye`]).
    clade_eye: Option<glam::DVec3>,
    /// The most clusters the expansion's rows allow, and what this pass kept, which it follows them by.
    rows: CladeRowBudget,
    /// Whether the rows' limit, not the bins', sets the budget this frame.
    rows_capped: bool,
    /// The clusters the Clades asked for and those kept, as last read back.
    clade_asked: (u32, u32),
    /// The plants without a resident atlas, read back with them.
    stand_ins: StandIns,
    /// The plants past their kind's draw distance, read back with them.
    ended: u32,
    stats: Option<(helio_core::FrameStats, [helio_core::stats::StatSlot; 3])>,
    clade_readback: Option<(helio_core::gpu_cache::PooledBuffer, Arc<AtomicBool>, bool)>,
    clade_readbacks: helio_core::gpu_cache::ReadbackPool,
    pub layer_count: u32,
    active: bool,
    /// The wind the plants lean in, for the bounds.
    sway: crate::StoredSway,
}

impl StoredCullPass {
    /// The graph texture the second half's pyramid of this frame's depth is built into
    /// (`HiZBuildPass::mid_frame`, placed just before [`Self::late_pass`]).
    pub const LATE_HIZ: Contract<Texture> = crate::depth_pyramid("foliage_stored_cull_hiz");

    /// Holds a visible list of `entries` entries, at most [`VISIBLE_CAPACITY`]
    /// (`foliage.stored_list_capacity_k`). The passes that read the list bound it by its length too.
    pub fn with_list_capacity(mut self, entries: u32) -> Self {
        self.list_capacity = entries.clamp(1, VISIBLE_CAPACITY);
        self
    }

    /// Holds the lists while the level has a stored layer to draw (`layers`), and one entry of each
    /// otherwise.
    fn follow_layers(&mut self, device: &wgpu::Device, layers: bool) {
        let held = self.hold.follow(layers);
        if held == self.held {
            return;
        }
        self.held = held;
        let buffers = if held {
            // The lists of what is set aside exist only with a second half.
            let (cells, plants) = if self.late.is_some() {
                (
                    StoredCullStages::LATE_CELL_CAPACITY,
                    StoredCullStages::LATE_PLANT_CAPACITY,
                )
            } else {
                (1, 1)
            };
            StoredCullBuffers::new(device, self.list_capacity, cells, plants)
        } else {
            StoredCullBuffers::empty(device)
        };
        std::mem::replace(&mut self.buffers, buffers).release();
        self.bind_group = None;
        self.listed_key = None;
    }

    /// The plants lean in `sway`'s wind: the frustum tests pad their bounds while it blows.
    pub fn with_sway(mut self, sway: crate::StoredSway) -> Self {
        self.sway = sway;
        self
    }

    /// Reads the live settings from `live`: thinning far plants by size (`foliage.thin_size`,
    /// a stable rank; `stored_expand` widens the survivors), the size under which a far plant is a point
    /// (`foliage.far_point_size`, `StoredPointsPass`) and the Clade budget's limit
    /// (`foliage.clade_max_clusters`).
    pub fn with_live(mut self, live: StoredLive) -> Self {
        self.live = live;
        self
    }

    /// Keeps the list while the camera, the pools and the settings hold (`foliage.stored_reuse_lists`).
    pub fn with_reuse(mut self, on: bool) -> Self {
        self.reuse = on;
        self
    }

    /// Tells `revision`'s readers each time the list is written.
    pub fn with_list_revision(mut self, revision: StoredListRevision) -> Self {
        self.revision = revision;
        self
    }

    /// The virtual-geometry run that draws this cull's near plants: its plants are
    /// listed far while its pipelines are still compiling, and past what `offers` says a bin of it
    /// holds (the offers the gate is offered through; the run answers there once it is built).
    pub fn with_vg_run(mut self, gate: helio_mesh_api::VgRunGate, offers: VgRunOffers) -> Self {
        self.vg_gate = Some(gate);
        self.vg_run = Some(offers);
        self
    }

    /// Reports the plants drawn as Clades for want of an atlas, those nothing draws and those past their kind's
    /// draw distance.
    pub fn with_stats(mut self, stats: &helio_core::FrameStats) -> Self {
        use helio_foliage_api::stats::{STORED_FILLED, STORED_MISSING, STORED_PAST_DISTANCE};
        self.stats = Some((
            stats.clone(),
            [STORED_FILLED, STORED_MISSING, STORED_PAST_DISTANCE].map(|name| stats.slot(name)),
        ));
        self
    }

    /// The budget shared with the expansion ([`crate::StoredVgPass::with_row_budget`]).
    pub fn with_row_budget(mut self, rows: CladeRowBudget) -> Self {
        self.rows = rows;
        self
    }

    /// Takes the clusters asked for and kept once last frame's copy of them is mapped.
    fn follow_clades(&mut self) {
        let Some((buffer, ready, mapping)) = self.clade_readback.as_mut() else {
            return;
        };
        if !*mapping {
            buffer.map_read(Arc::clone(ready));
            *mapping = true;
            return;
        }
        if !ready.load(Ordering::Acquire) {
            return;
        }
        let words = {
            let view = buffer.slice(..20).get_mapped_range();
            view.map(|bytes| {
                let word = |i: usize| {
                    u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
                };
                [word(0), word(4), word(8), word(12), word(16)]
            })
            .unwrap_or_default()
        };
        buffer.unmap();
        self.clade_readback = None;
        let [asked, kept, missing, filled, ended] = words;
        self.clade_asked = (asked, kept);
        self.stand_ins = StandIns { missing, filled };
        self.ended = ended;
        self.rows.set_kept(kept);
    }

    /// The second half, and with it the depth cull (`foliage.stored_cull_occlusion`): from here on the
    /// first half sets aside the cells and far plants the last frame's depth hides, and the pass
    /// returned lists those this frame's depth does not hide. It belongs in the G-buffer phase after
    /// the drawers whose depth it should cull by, right after a `HiZBuildPass::mid_frame` into
    /// [`Self::LATE_HIZ`], and before every pass that reads the far plants of the list (the near
    /// plants' passes may run before it: no near plant is set aside). Taken once, before the first frame.
    /// Reports whether a stored layer exists into `listing` each frame.
    pub fn with_listing(mut self, listing: StoredListing) -> Self {
        self.listing = listing;
        self
    }

    pub fn late_pass(&mut self, device: &wgpu::Device) -> StoredCullLatePass {
        debug_assert!(
            !self.held,
            "the second half is taken before the lists are made"
        );
        let link = Arc::new(LateLink::default());
        self.late = Some(Arc::clone(&link));
        let (decls, io) = CullLatePorts::declared(Vec::new());
        StoredCullLatePass {
            decls,
            io,
            parts: Arc::clone(&self.parts),
            uniforms: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Stored Foliage Late Cull Uniforms"),
                contents: bytemuck::bytes_of(&StoredCullUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            open_depth: self.open_depth.clone(),
            bind_group: None,
            link,
        }
    }

    pub fn new(device: &wgpu::Device, switch: ImpostorSwitch, draw_distance: f32) -> Self {
        let bgl = cull_layout(device);
        let stages = cull_pipelines(device, &bgl);
        let (decls, io) = CullPorts::declared(Vec::new());
        Self {
            decls,
            listing: StoredListing::default(),
            io,
            parts: Arc::new(CullParts { stages, bgl }),
            uniforms: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Stored Foliage Cull Uniforms"),
                contents: bytemuck::bytes_of(&StoredCullUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            buffers: StoredCullBuffers::empty(device),
            hold: ListHold::default(),
            held: false,
            list_capacity: VISIBLE_CAPACITY,
            placeholder_pool: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Stored Foliage Placeholder Pool"),
                size: 64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            open_depth: StoredCullStages::open_depth(device),
            bind_group: None,
            reuse: false,
            revision: StoredListRevision::default(),
            frame_key: None,
            listed_key: None,
            settled: 0,
            late: None,
            frame_uniforms: StoredCullUniforms::zeroed(),
            depth_origin: None,
            switch,
            draw_distance,
            drawn: StoredLive::default().get(),
            live: StoredLive::default(),
            vg_gate: None,
            vg_run: None,
            clade_eye: None,
            rows: CladeRowBudget::default(),
            rows_capped: false,
            clade_asked: (0, 0),
            stand_ins: StandIns::default(),
            ended: 0,
            stats: None,
            clade_readback: None,
            clade_readbacks: helio_core::gpu_cache::ReadbackPool::new(
                "Stored Foliage Clade Readback",
            ),
            layer_count: 0,
            sway: crate::StoredSway::off(device),
            active: false,
        }
    }
}

impl RenderPass for StoredCullPass {
    fn name(&self) -> &'static str {
        "StoredFoliageCull"
    }

    /// Always a member; its answer also says whether a stored layer exists, for the passes built to
    /// follow it ([`StoredListing`]). Membership is asked in build order, so this is set before theirs.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.listing
            .set(scene.scene_buffers().is_some_and(lists_layers));
        true
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        let Some(lists) = self.io.lists else {
            return;
        };
        ports.publish_buffer(lists.visible, &self.buffers.visible);
        ports.publish_buffer(lists.counters, &self.buffers.counters);
        ports.publish_buffer(lists.near_list, &self.buffers.near_list);
    }

    fn diagnostics(&self) -> Option<String> {
        let warnings = [
            stand_in_warning(self.stand_ins, self.drawn.clade_max_clusters),
            clade_warning(self.clade_asked, self.rows_capped),
        ];
        let warnings: Vec<String> = warnings.into_iter().flatten().collect();
        (!warnings.is_empty()).then(|| warnings.join("\n"))
    }

    /// A live setting changed since the last frame was made: a host that draws on demand draws another.
    fn needs_frame(&self) -> bool {
        self.live.get() != self.drawn
    }

    /// After a change the list is right from the second frame on.
    fn settling_frames(&self) -> u32 {
        SETTLE
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.follow_clades();
        if let Some((stats, [filled, missing, ended])) = self.stats.as_ref() {
            stats.add(*filled, u64::from(self.stand_ins.filled));
            stats.add(*missing, u64::from(self.stand_ins.missing));
            stats.add(*ended, u64::from(self.ended));
        }
        let live = self.live.get();
        self.drawn = live;
        // Nothing waits for the second half until this frame's first half has run.
        if let Some(link) = self.late.as_ref() {
            link.set(None);
        }
        self.follow_layers(ctx.device, self.io.pools.lists_layers(ctx));
        // The layers to visit are listed by their owner (`foliage_stored_layer_rows`: the count, then
        // the rows, a layer's row being its entity's index into the pools' handle tables, which the
        // number of entities in the level bounds, not the number of layers). The workgroup rows
        // dispatched are what the list has room for; the shader reads its count. No list, or no
        // instances pool yet: nothing to cull.
        let rows = self
            .io
            .pools
            .handle(ctx, STORED_LAYER_ROWS.name())
            .map_or(0, |handle| {
                (handle.buffer.size() / 4).saturating_sub(1) as u32
            });
        self.layer_count = rows.min(MAX_LAYERS);
        self.active = self.layer_count > 0
            && self.io.pools.all(
                ctx,
                &[
                    STORED_INSTANCES_BUFFER,
                    STORED_CELLS_BUFFER,
                    STORED_TYPES_BUFFER,
                ],
            );
        if !self.active {
            self.listed_key = None;
            self.depth_origin = None;
            return Ok(());
        }
        let eye = ctx.camera_data.position_near;
        let clade_eye = held_eye(
            self.clade_eye,
            ctx.world_origin + glam::DVec3::new(eye[0].into(), eye[1].into(), eye[2].into()),
        );
        self.clade_eye = Some(clade_eye);
        let capacity = self
            .vg_run
            .as_ref()
            .map_or(0, VgRunOffers::cluster_capacity);
        let share = clade_clusters(live.clade_max_clusters, capacity);
        let budget = share.min(self.rows.cap());
        self.rows_capped = budget < share;
        let max_dim = ctx.width.max(ctx.height).max(1);
        let mut uniforms = StoredCullUniforms {
            layer_count: self.layer_count,
            screen_width: ctx.width,
            screen_height: ctx.height,
            hiz_mip_count: (u32::BITS - max_dim.leading_zeros()).max(1),
            hiz_valid: 0,
            visible_capacity: self.buffers.visible_capacity,
            cell_capacity: CELL_CAPACITY,
            sway_lean: self.sway.lean_bound(),
            view_height: ctx.height as f32,
            switch_pixels: self.switch.size.at(ctx.render_scale()),
            dissolve_band: self.switch.dissolve_band,
            draw_distance: self.draw_distance,
            origin: {
                // w: 1 while the virtual-geometry run cannot draw yet.
                let mut origin = origin_of(ctx.world_origin);
                let compiling = self
                    .vg_gate
                    .as_ref()
                    .is_some_and(|gate| !gate.pipelines_ready());
                origin[3] = if compiling { 1.0 } else { 0.0 };
                origin
            },
            points: [
                // Points need the thumbs of each atlas: without them nothing would draw them.
                if self
                    .io
                    .pools
                    .handle(ctx, helio_mesh_api::IMPOSTOR_THUMBS.name())
                    .is_some()
                {
                    live.point_size.at(ctx.render_scale())
                } else {
                    0.0
                },
                POINT_BAND,
                live.thin_size.at(ctx.render_scale()),
                budget as f32,
            ],
            clade_eye: {
                let at = (clade_eye - ctx.world_origin).as_vec3();
                [at.x, at.y, at.z, crate::stored_vg::PROXY_MAX_ERROR_PIXELS]
            },
            stand_in_slots: if live.fill_missing_stand_ins {
                IMPOSTOR_MAX_SLOTS
            } else {
                0
            },
            _pad: [0; 3],
        };
        self.frame_key = self.reuse.then(|| ListKey {
            camera_generation: ctx.camera_generation,
            camera: steady_camera(ctx.camera_data),
            pools: self.io.pools.signature(ctx),
            uniforms: key_bytes(uniforms),
        });
        // The first half culls by the frame's pyramid where there is a second half to list what it
        // sets aside, the pyramid holds a frame's depth (not on the first frame, nor after a resize),
        // and that depth was drawn in this frame's origin (the plants are tested where they stand now,
        // through the last frame's view). Not on a list that will be kept: a kept list is read on
        // frames that test nothing, so it holds every plant in the view.
        let origin = [uniforms.origin[0], uniforms.origin[1], uniforms.origin[2]].map(f32::to_bits);
        let keeping = self.frame_key.is_some() && self.frame_key == self.listed_key;
        let depth_holds = ctx.frame_num > 0
            && !ctx.resize
            && self.depth_origin == Some(origin)
            && self.io.hiz.is_some_and(|hiz| ctx.try_view(hiz).is_some());
        self.depth_origin = Some(origin);
        if self.late.is_some() && depth_holds && !keeping {
            uniforms.hiz_valid = 1;
        }
        self.frame_uniforms = uniforms;
        ctx.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.active {
            return Ok(());
        }
        let pool = |name: &'static str| {
            self.io
                .pools
                .buffer(ctx, name)
                .unwrap_or_else(|| self.placeholder_pool.clone())
        };
        // In the order of `StoredCullStages::POOLS`.
        let mut buffers = vec![ctx.camera.clone()];
        buffers.extend(StoredCullStages::POOLS[1..].iter().map(|name| pool(name)));
        let hiz = if self.frame_uniforms.hiz_valid != 0 {
            self.io
                .hiz
                .and_then(|hiz| ctx.try_view(hiz))
                .unwrap_or_else(|| self.open_depth.clone())
        } else {
            self.open_depth.clone()
        };
        // The pools can be replaced when they grow, and the pyramid with the graph: rebuilt only then.
        let stale = self.bind_group.as_ref().is_none_or(|(held, depth, _)| {
            *depth != hiz
                || held.len() != buffers.len()
                || held.iter().zip(&buffers).any(|(a, b)| a != b)
        });
        if stale {
            // A pool replaced: the list is made again. A pyramid swapped alone leaves it as it is.
            let pools_moved = self.bind_group.as_ref().is_none_or(|(held, _, _)| {
                held.len() != buffers.len() || held.iter().zip(&buffers).any(|(a, b)| a != b)
            });
            let pools: Vec<&wgpu::Buffer> = buffers.iter().collect();
            let pools: &[&wgpu::Buffer; StoredCullStages::POOLS.len()] =
                pools.as_slice().try_into().expect("one buffer a pool");
            let group =
                self.buffers
                    .bind_group(ctx.device, &self.parts.bgl, &self.uniforms, &hiz, pools);
            self.bind_group = Some((buffers, hiz, group));
            if pools_moved {
                self.listed_key = None;
            }
        }
        // The list of the same inputs is still in the buffers: keep it.
        if self.frame_key.is_some() && self.frame_key == self.listed_key {
            if self.settled >= SETTLE {
                return Ok(());
            }
        } else {
            self.settled = 0;
        }
        self.settled += 1;
        self.listed_key = self.frame_key.clone();
        self.revision.advance();
        let (pools, _, group) = self.bind_group.as_ref().expect("built above");

        // The graphics encoder: what reads the list is recorded there too.
        let mut encoder = ctx.graphics_cmds();
        // The gate is open while some layer draws with virtual geometry: without one there is no Clade.
        let clades = self
            .vg_gate
            .as_ref()
            .is_some_and(helio_mesh_api::VgRunGate::is_open);
        self.parts
            .stages
            .record(&mut encoder, group, &self.buffers, clades);
        // Without a Clade the budget's words are the zeros they were cleared to.
        if self.clade_readback.is_none() {
            const _: () = assert!(CLADE_KEPT == CLADE_ASKED + 1);
            const _: () = assert!(StoredCullStages::W_FILLED == StoredCullStages::W_MISSING + 1);
            const _: () = assert!(StoredCullStages::W_ENDED == StoredCullStages::W_MISSING + 2);
            let buffer = self.clade_readbacks.get(ctx.device, 20);
            encoder.copy_buffer_to_buffer(
                &self.buffers.clade,
                u64::from(CLADE_ASKED) * 4,
                &buffer,
                0,
                8,
            );
            encoder.copy_buffer_to_buffer(
                &self.buffers.work,
                u64::from(StoredCullStages::W_MISSING) * 4,
                &buffer,
                8,
                12,
            );
            self.clade_readback = Some((buffer, Arc::new(AtomicBool::new(false)), false));
        }
        // What was set aside waits for the second half, with what this half culled with.
        if self.frame_uniforms.hiz_valid != 0 {
            if let Some(link) = self.late.as_ref() {
                link.set(Some(LatePending {
                    buffers: self.buffers.clone(),
                    pools: pools.clone(),
                    uniforms: self.frame_uniforms,
                }));
            }
        }
        Ok(())
    }
}

/// The plants past the switch size whose type has no resident atlas, as last read back.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct StandIns {
    /// Nothing draws them.
    missing: u32,
    /// Drawn as geometry instead.
    filled: u32,
}

/// The warning for a frame in which plants in view are drawn by nothing. `most` is Most Leaf-by-Leaf
/// Detail as set (0: what the renderer has room for).
fn stand_in_warning(plants: StandIns, most: u32) -> Option<String> {
    (plants.missing > 0).then(|| {
        let most = if most == 0 { "0, as many as the renderer has room for".to_string() } else { most.to_string() };
        format!(
            "WARNING: Plants in view are missing. {} plants are small enough for their stand-in, but it is not in video \
             memory, and {} more are drawn in full meanwhile. They appear once their stand-ins are made or loaded. If \
             they stay away, raise Stand-In Memory (Project Settings, Mesh Impostors, Memory), or for plants drawn in \
             full meanwhile Most Full Plants, and in Virtual Geometry layers Most Leaf-by-Leaf Detail (Project Settings, \
             Foliage, Near Trees; now {most}).",
            plants.missing, plants.filled
        )
    })
}

/// The warning for a frame whose Clades asked for `asked.0` clusters and kept `asked.1`: the plants past
/// the budget are not drawn as they were asked to be.
fn clade_warning(asked: (u32, u32), rows_capped: bool) -> Option<String> {
    (asked.0 > asked.1).then(|| {
        let limit = if rows_capped { "the graphics device's buffer limit" } else { "the renderer's cluster budget" };
        format!(
            "WARNING: Plants past the Clade budget are drawn as impostors. The nearest plants are drawn as Clades up to \
             {limit}; the rest are drawn as their impostor, or not at all where they have none. Make impostors take over \
             at a larger size, or draw fewer plants up close."
        )
    })
}

/// The second half of the stored cull ([`StoredCullPass::late_pass`]): on a frame whose first half set
/// cells and plants aside, lists those this frame's depth does not hide. Cost follows what was set
/// aside; nothing is recorded on a frame the first half kept its list or culled by the view alone.
pub struct StoredCullLatePass {
    decls: Vec<PortDecl>,
    io: CullLatePorts,
    parts: Arc<CullParts>,
    /// The first half's uniforms with this half's depth valid.
    uniforms: wgpu::Buffer,
    open_depth: wgpu::TextureView,
    /// The bind group, with the pools (the visible list last) and the pyramid it binds.
    bind_group: Option<(Vec<wgpu::Buffer>, wgpu::TextureView, wgpu::BindGroup)>,
    link: Arc<LateLink>,
}

impl RenderPass for StoredCullLatePass {
    fn name(&self) -> &'static str {
        "StoredFoliageCullLate"
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.bind_group = None;
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(LatePending {
            buffers,
            mut pools,
            uniforms,
        }) = self.link.take()
        else {
            // It would keep lists the first half has let go of.
            self.bind_group = None;
            return Ok(());
        };
        // The first half's lists are made and let go of together.
        pools.push(buffers.visible.clone());
        // Without this frame's pyramid nothing is proven hidden: everything set aside is listed.
        let hiz = ctx
            .try_view(self.io.hiz)
            .unwrap_or_else(|| self.open_depth.clone());
        let stale = self.bind_group.as_ref().is_none_or(|(held, depth, _)| {
            *depth != hiz
                || held.len() != pools.len()
                || held.iter().zip(&pools).any(|(a, b)| a != b)
        });
        if stale {
            let bound: Vec<&wgpu::Buffer> = pools[..StoredCullStages::POOLS.len()].iter().collect();
            let bound: &[&wgpu::Buffer; StoredCullStages::POOLS.len()] =
                bound.as_slice().try_into().expect("one buffer a pool");
            let group =
                buffers.bind_group(ctx.device, &self.parts.bgl, &self.uniforms, &hiz, bound);
            self.bind_group = Some((pools, hiz, group));
        }
        // Written here, not in `prepare`: the first half's uniforms are this frame's only once it ran.
        // Queue writes land before the frame's commands are submitted.
        ctx.queue.write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&StoredCullUniforms {
                hiz_valid: 1,
                ..uniforms
            }),
        );
        let (_, _, group) = self.bind_group.as_ref().expect("built above");
        let mut encoder = ctx.graphics_cmds();
        self.parts.stages.record_late(&mut encoder, group, &buffers);
        Ok(())
    }
}

/// A frame's world origin as the stored shaders take it. The origin is a multiple of
/// `WORLD_ORIGIN_CELL` (1024 m), so it is exact in f32 well past planet radii.
pub fn origin_of(origin: glam::DVec3) -> [f32; 4] {
    let o = origin.as_vec3();
    [o.x, o.y, o.z, 0.0]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `const NAME: u32 = <n>u;` of the cull's shader.
    fn shader_constant(name: &str) -> u32 {
        // The cull's own file and the snippet prepended to it.
        let source = [
            include_str!("../shaders/stored_cull.wgsl"),
            helio_foliage_api::STORED_VISIBLE_SNIPPET.source,
        ]
        .concat();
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
    }

    /// The loops of the cull whose trip count the data decides are bounded by the constants the Rust
    /// side sizes its buffers and dispatches by (`.agents/SHADER_LOOP_AUDIT.md`).
    #[test]
    fn the_shader_s_loop_bounds_are_the_rust_s() {
        assert_eq!(shader_constant("STORED_MAX_LAYERS"), MAX_LAYERS);
        assert_eq!(
            shader_constant("STORED_MAX_CELLS_PER_LAYER"),
            helio_foliage_api::MAX_CELLS_PER_LAYER
        );
        assert_eq!(shader_constant("WG_SIZE"), 64);
        // A layer's types are searched for the widest only up to a bound, past which the cell is not
        // bounded by a box at all.
        assert!(shader_constant("STORED_SPREAD_TYPES") <= 1024);
    }

    /// A level without a stored layer holds one entry of each list; the first layer's frame has them all,
    /// the second half's too.
    #[test]
    fn the_lists_are_held_only_with_a_stored_layer() {
        let (device, _queue) = crate::test_device::noop();
        let entry = std::mem::size_of::<StoredVisible>() as u64;
        let mut pass =
            StoredCullPass::new(&device, ImpostorSwitch::default(), 0.0).with_list_capacity(4096);
        let _late = pass.late_pass(&device);
        let sizes = |pass: &StoredCullPass| {
            let b = &pass.buffers;
            [&b.visible, &b.late_plants, &b.near_list, &b.clade].map(|buffer| buffer.size())
        };
        pass.follow_layers(&device, false);
        let empty = sizes(&pass);
        assert!(empty.iter().sum::<u64>() < 256, "{empty:?}");
        pass.follow_layers(&device, true);
        let full = [
            4096 * entry,
            u64::from(StoredCullStages::LATE_PLANT_CAPACITY) * entry,
            STORED_NEAR_LIST_BYTES,
            u64::from(CLADE_WORDS + CLADE_CANDIDATES) * 4,
        ];
        assert_eq!(sizes(&pass), full);
        assert_eq!(pass.buffers.visible_capacity, 4096);
        for _ in 0..crate::stored_hold::RELEASE_AFTER_FRAMES {
            assert_eq!(sizes(&pass), full);
            pass.follow_layers(&device, false);
        }
        assert_eq!(sizes(&pass), empty);
    }

    #[test]
    fn the_shader_s_work_words_are_the_rust_s() {
        for (name, word) in [
            ("W_CELLS_DISPATCH", StoredCullStages::W_CELLS_DISPATCH),
            ("W_HIDDEN_CELLS", StoredCullStages::W_HIDDEN_CELLS),
            (
                "W_LATE_CELLS_DISPATCH",
                StoredCullStages::W_LATE_CELLS_DISPATCH,
            ),
            ("W_LATE_CELLS", StoredCullStages::W_LATE_CELLS),
            (
                "W_LATE_PLANTS_DISPATCH",
                StoredCullStages::W_LATE_PLANTS_DISPATCH,
            ),
            ("W_LATE_PLANTS", StoredCullStages::W_LATE_PLANTS),
            ("W_HIDDEN_PLANTS", StoredCullStages::W_HIDDEN_PLANTS),
            ("W_RECOVERED_CELLS", StoredCullStages::W_RECOVERED_CELLS),
            ("W_RECOVERED_PLANTS", StoredCullStages::W_RECOVERED_PLANTS),
            ("W_NEAR_ASKED", StoredCullStages::W_NEAR_ASKED),
            ("W_SETTLE_DISPATCH", StoredCullStages::W_SETTLE_DISPATCH),
            ("W_MISSING", StoredCullStages::W_MISSING),
            ("W_FILLED", StoredCullStages::W_FILLED),
            ("W_ENDED", StoredCullStages::W_ENDED),
        ] {
            assert_eq!(shader_constant(name), word, "{name}");
            assert!(word < StoredCullStages::WORK_WORDS, "{name}");
        }
        assert!(
            include_str!("../shaders/stored_cull.wgsl").contains("work: array<atomic<u32>, 24>")
        );
        assert_eq!(StoredCullStages::WORK_WORDS, 24);
        // Each dispatch is three words that no counter shares.
        for dispatch in [
            StoredCullStages::W_CELLS_DISPATCH,
            StoredCullStages::W_LATE_CELLS_DISPATCH,
            StoredCullStages::W_LATE_PLANTS_DISPATCH,
            StoredCullStages::W_SETTLE_DISPATCH,
        ] {
            assert!(dispatch + 3 <= StoredCullStages::WORK_WORDS);
            for counter in [
                StoredCullStages::W_HIDDEN_CELLS,
                StoredCullStages::W_LATE_CELLS,
                StoredCullStages::W_LATE_PLANTS,
                StoredCullStages::W_HIDDEN_PLANTS,
                StoredCullStages::W_RECOVERED_CELLS,
                StoredCullStages::W_RECOVERED_PLANTS,
                StoredCullStages::W_NEAR_ASKED,
                StoredCullStages::W_MISSING,
                StoredCullStages::W_FILLED,
                StoredCullStages::W_ENDED,
            ] {
                assert!(!(dispatch..dispatch + 3).contains(&counter));
            }
        }
    }

    #[test]
    fn plants_past_the_clade_budget_are_reported_and_a_budget_that_holds_is_silent() {
        assert_eq!(clade_warning((0, 0), false), None);
        assert_eq!(clade_warning((500, 500), false), None);
        let bins = clade_warning((900, 500), false).expect("over the budget");
        assert!(bins.starts_with("WARNING: ") && bins.contains("cluster budget"));
        assert!(clade_warning((900, 500), true)
            .unwrap()
            .contains("buffer limit"));
    }

    #[test]
    fn plants_nothing_draws_are_reported_and_filled_ones_are_not() {
        assert_eq!(
            stand_in_warning(
                StandIns {
                    missing: 0,
                    filled: 40
                },
                0
            ),
            None
        );
        let warning = stand_in_warning(
            StandIns {
                missing: 12,
                filled: 40,
            },
            5000,
        )
        .expect("plants are missing");
        assert!(warning.starts_with("WARNING: Plants in view are missing. 12 plants"));
        assert!(warning.contains("Near Trees; now 5000)"));
    }

    /// The budget buffer is laid out as the shader reads it, and what is cleared each frame ends at the cut.
    #[test]
    fn the_shader_s_clade_words_are_the_rust_s() {
        use crate::clade_budget as budget;
        for (name, word) in [
            ("CLADE_BINS", budget::CLADE_BINS),
            ("CLADE_LISTED", budget::CLADE_LISTED),
            ("CLADE_ASKED", budget::CLADE_ASKED),
            ("CLADE_KEPT", budget::CLADE_KEPT),
            ("CLADE_CUT", budget::CLADE_CUT),
            ("CLADE_CANDIDATES", CLADE_WORDS),
            (
                "CLADE_CANDIDATE_BIN_SHIFT",
                budget::CLADE_CANDIDATE_BIN_SHIFT,
            ),
        ] {
            assert_eq!(shader_constant(name), word, "{name}");
        }
        assert!([
            budget::CLADE_LISTED,
            budget::CLADE_ASKED,
            budget::CLADE_KEPT
        ]
        .iter()
        .all(|word| *word < CLADE_CUT));
    }

    /// The mark of a far point in the late list is a bit no listed entry uses: above the class bits,
    /// below the depth bin.
    #[test]
    fn the_late_point_mark_is_a_free_bit_of_an_entry() {
        let source = include_str!("../shaders/stored_cull.wgsl");
        assert!(source.contains("const STORED_LATE_POINT: u32 = 0x80000u;"));
        let mark = 0x80000u32;
        let classes = (helio_foliage_api::CLASS_NEAR | helio_foliage_api::CLASS_FAR) << 16;
        assert_eq!(mark & classes, 0);
        assert_eq!(mark & 0xffff, 0);
        assert!(mark < 1 << helio_foliage_api::DEPTH_BIN_SHIFT);
    }

    /// A list that will be kept is the same list whether or not this frame culled by depth.
    #[test]
    fn the_list_key_ignores_the_depth_flag() {
        let uniforms = StoredCullUniforms {
            layer_count: 3,
            hiz_valid: 1,
            ..StoredCullUniforms::zeroed()
        };
        assert_eq!(
            key_bytes(uniforms),
            key_bytes(StoredCullUniforms {
                hiz_valid: 0,
                ..uniforms
            })
        );
        assert_ne!(
            key_bytes(uniforms),
            key_bytes(StoredCullUniforms {
                layer_count: 4,
                ..uniforms
            })
        );
    }
}
