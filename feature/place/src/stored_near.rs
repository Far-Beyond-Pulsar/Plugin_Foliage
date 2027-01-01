//! Stored foliage near the camera as real geometry: the pass that turns the cull's near list into the
//! instances the meshes' classic G-buffer drawer draws ([`helio_mesh_api::ClassicSources`]).
//!
//! A stored plant has no entity, so the object batch never holds it. This pass reads the plants
//! [`crate::StoredCullPass`] listed with the near class, through its near list (a plant is listed near only where the meshes
//! hold its type's sections, `OWNED_GEOMETRY`, and its layer did not ask for virtual geometry), and
//! writes what the drawer reads of an instance source: one [`helio_mesh_api::GpuInstanceData`] row a
//! plant and section, the `visible` list, and one indirect draw a row of the meshes' section table.
//! The stages are a counting sort of the near plants into those draws (`shaders/stored_near.wgsl`),
//! the structure of the reference's near drawer (`near.rs` of the web forest: count, lay out, fill).
//!
//! The material segments the drawer picks pipelines from are built on the CPU from the section table
//! the meshes' host published ([`helio_mesh_api::OwnedGeometryLink`]); one segment a section row, the
//! draw's index being the row. Hand-over to the impostor is the shared dissolve: the rows carry the
//! impostor's bounding sphere and `INSTANCE_FLAG_IMPOSTOR_READY` where the type's atlas is resident.
//!
//! Cost follows the plants the cull listed near, never the file nor the visible list: three dispatches
//! over the cull's near list ([`STORED_NEAR_LIST`], one lane a near plant) and one lane over the table.
//! Nothing is drawn, and the drawer is not in the graph, while no layer has a type with sections.

use crate::stored_pass::PoolPorts;
use helio_core::graph::ports::{Buffer, Io, Opt, PortDecl, Ports, Value};
use helio_core::render_environment::{RenderEnvironment, ENVIRONMENT};
use helio_core::PortReads;
use helio_foliage_api::{
    STORED_CELLS, STORED_INSTANCES, STORED_LAYER_ROWS, STORED_TYPES, STORED_TYPE_GEOMETRY,
};
use std::sync::{Arc, Mutex};

use crate::stored_hold::ListHold;
use crate::stored_pass::StoredListRevision;
use bytemuck::{Pod, Zeroable};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_foliage_api::{
    STORED_CELLS_BUFFER, STORED_COUNTERS, STORED_INSTANCES_BUFFER, STORED_LAYER_FLAGS,
    STORED_LAYER_FLAG_HANDLES, STORED_NEAR_LIST, STORED_TYPES_BUFFER, STORED_TYPES_HANDLES,
    STORED_TYPE_ATLAS, STORED_TYPE_GEOMETRY_BUFFER, STORED_VISIBLE,
};
use helio_mesh_api::{
    ClassicInstanceSource, ClassicSourceBuffers, DrawSegment, GpuInstanceData, OwnedGeometryLink,
    OwnedSection, ShadingBucket, IMPOSTOR_MAX_SLOTS, IMPOSTOR_READY, OWNED_GEOMETRY,
    OWNED_GEOMETRY_SECTIONS, RASTER_FLAG_HASHED_ALPHA,
};

/// The snippets `stored_near.wgsl` is compiled with.
pub const STORED_NEAR_SNIPPETS: [helio_core::shader::ShaderSnippet; 12] = [
    helio_foliage_api::STORED_LAYERS_SNIPPET,
    helio_frame_api::wind::SNIPPET,
    helio_foliage_api::SWAY_SNIPPET,
    helio_foliage_api::STORED_SWAY_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_foliage_api::STORED_GEOMETRY_SNIPPET,
    helio_mesh_api::OWNED_GEOMETRY_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
    helio_mesh_api::OBJECT_ROW_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_NEAR_SOURCE: &str = include_str!("../shaders/stored_near.wgsl");

/// The ground stage's shader (`shaders/stored_near_ground.wgsl`, `foliage.near_ground_conform`).
pub const STORED_NEAR_GROUND_SOURCE: &str = include_str!("../shaders/stored_near_ground.wgsl");

/// The snippets `stored_near_ground.wgsl` is compiled with.
pub const STORED_NEAR_GROUND_SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    helio_frame_api::rays::stream::SNIPPET,
    helio_mesh_api::RAY_ROWS_SNIPPET,
    helio_mesh_api::RAY_GROUND_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
];

/// Rows of the meshes' section table the pass draws at most (`MAX_DRAWS`: its tables are this long).
pub const MAX_DRAWS: u32 = 4096;
/// Rows a plant is budgeted: `near_max_plants` times this is the row capacity (a tree has a few
/// sections, each a row).
pub const ROWS_PER_PLANT: u32 = 4;
/// Words of the work buffer: the next dispatch, then the counters (`W_*` of the shader).
pub const NEAR_WORK_WORDS: u32 = 8;
/// Word counting the rows asked for, dropped or not.
pub const NEAR_W_ROWS_ASKED: u32 = 4;
/// Word counting the rows dropped for want of room.
pub const NEAR_W_OVERFLOW: u32 = 5;
/// Word counting the plants that wrote a row.
pub const NEAR_W_PLANTS: u32 = 6;
/// Word counting the triangles the rows written draw (published as `STORED_NEAR_TRIANGLES`).
pub const NEAR_W_TRIANGLES: u32 = 7;

const TABLE_WORDS_PER_DRAW: u64 = 7;
const DRAW_BYTES: u64 = helio_mesh_api::DRAW_INDEXED_INDIRECT_STRIDE;

/// Mirrors `NearUniforms` (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct StoredNearUniforms {
    pub visible_capacity: u32,
    pub row_capacity: u32,
    pub draw_count: u32,
    pub slot_count: u32,
    /// The frame's world origin, xyz ([`crate::origin_of`]); w unused.
    pub origin: [f32; 4],
    /// The view's left, right, bottom, top and near planes in frame space.
    pub planes: [[f32; 4]; 5],
    /// The wind clock of the plants' lean (`StoredSway::clock`); zeros: nothing leans.
    pub sway: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredNearUniforms>() == 128);

/// The planes of the view that count for a section's sphere: left, right, bottom, top and near.
pub fn view_planes(view_proj: [f32; 16]) -> [[f32; 4]; 5] {
    let planes = helio_core::depth::frustum_planes(view_proj);
    [planes[0], planes[1], planes[2], planes[3], planes[4]]
}

/// Planes every sphere is in front of: nothing is culled by the view.
pub const OPEN_PLANES: [[f32; 4]; 5] = [[0.0, 0.0, 0.0, 1.0e9]; 5];

/// The rows the pass holds for `near_max_plants` plants.
pub const fn rows_for(near_max_plants: u32) -> u32 {
    near_max_plants.saturating_mul(ROWS_PER_PLANT)
}

/// The segments the drawer picks pipelines from, one a drawable section row (an opaque section; the
/// others draw nothing here). `hashed`: leaf cut-outs are tested against a hashed threshold
/// ([`RASTER_FLAG_HASHED_ALPHA`], read by the G-buffer's pipelines).
pub fn segments_of(sections: &[OwnedSection], hashed: bool) -> Vec<DrawSegment> {
    // Bit 2 of the raster flags is the material's alpha test (`helio_mats::FLAG_ALPHA_TEST`).
    const ALPHA_TEST_RASTER: u32 = 1 << 2;
    sections
        .iter()
        .take(MAX_DRAWS as usize)
        .filter(|section| section.bucket == ShadingBucket::Opaque)
        .map(|section| {
            let mut raster = section.material_class >> 16;
            if hashed && raster & ALPHA_TEST_RASTER != 0 {
                raster |= RASTER_FLAG_HASHED_ALPHA;
            }
            DrawSegment {
                material_class: (section.material_class & 0xffff) | (raster << 16),
                graph_hash: section.graph_hash,
                bucket: section.bucket,
                first: section.row,
                capacity: 1,
            }
        })
        .collect()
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

/// The bind group layout of `stored_near.wgsl`.
pub fn near_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }];
    entries.extend((1..=13).map(|binding| storage_entry(binding, true)));
    entries.extend((14..=18).map(|binding| storage_entry(binding, false)));
    entries.extend((19..=20).map(|binding| storage_entry(binding, true)));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage Near BGL"),
        entries: &entries,
    })
}

/// The four stages' pipelines.
pub struct StoredNearStages {
    pub args: wgpu::ComputePipeline,
    pub count: wgpu::ComputePipeline,
    pub layout: wgpu::ComputePipeline,
    pub list: wgpu::ComputePipeline,
}

/// The stages' pipelines over `bgl`.
pub fn near_pipelines(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> StoredNearStages {
    let module = helio_core::shader::module_with(
        device,
        "Stored Foliage Near Shader",
        STORED_NEAR_SOURCE,
        &STORED_NEAR_SNIPPETS,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Stored Foliage Near Layout"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let pipeline = |entry_point: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    StoredNearStages {
        args: pipeline("cs_args"),
        count: pipeline("cs_count"),
        layout: pipeline("cs_layout"),
        list: pipeline("cs_list"),
    }
}

/// What the stages write and the drawer reads.
pub struct StoredNearBuffers {
    pub uniforms: wgpu::Buffer,
    pub work: wgpu::Buffer,
    pub dispatch: wgpu::Buffer,
    /// Seven words a draw: asked, first row, room, written; and the stand-in fill's asked, room, written.
    pub table: wgpu::Buffer,
    /// The indirect draws.
    pub draws: wgpu::Buffer,
    pub instances: wgpu::Buffer,
    pub visible: wgpu::Buffer,
    pub row_capacity: u32,
}

impl StoredNearBuffers {
    pub fn new(device: &wgpu::Device, row_capacity: u32) -> Self {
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
        let rows = u64::from(row_capacity.max(1));
        Self {
            uniforms: buffer(
                "Stored Foliage Near Uniforms",
                std::mem::size_of::<StoredNearUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            work: buffer(
                "Stored Foliage Near Work",
                u64::from(NEAR_WORK_WORDS) * 4,
                storage,
            ),
            dispatch: buffer(
                "Stored Foliage Near Dispatch",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            table: buffer(
                "Stored Foliage Near Table",
                u64::from(MAX_DRAWS) * TABLE_WORDS_PER_DRAW * 4,
                storage,
            ),
            draws: buffer(
                "Stored Foliage Near Draws",
                u64::from(MAX_DRAWS) * DRAW_BYTES,
                storage | wgpu::BufferUsages::INDIRECT,
            ),
            instances: buffer(
                "Stored Foliage Near Instances",
                rows * std::mem::size_of::<GpuInstanceData>() as u64,
                storage,
            ),
            visible: buffer("Stored Foliage Near Visible", rows * 4, storage),
            row_capacity: row_capacity.max(1),
        }
    }

    /// The uniforms of a frame over a list of `visible_capacity` entries and `draw_count` section
    /// rows, the world origin `origin`.
    pub fn uniforms_in(
        &self,
        visible_capacity: u32,
        draw_count: u32,
        origin: [f32; 4],
        planes: [[f32; 4]; 5],
    ) -> StoredNearUniforms {
        StoredNearUniforms {
            visible_capacity,
            row_capacity: self.row_capacity,
            draw_count: draw_count.min(MAX_DRAWS),
            slot_count: IMPOSTOR_MAX_SLOTS,
            origin,
            planes,
            sway: [0.0; 4],
        }
    }
}

/// The buffers the stages read, in binding order after the uniforms.
pub struct StoredNearInputs<'a> {
    pub visible: &'a wgpu::Buffer,
    pub counters: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub cells: &'a wgpu::Buffer,
    pub types: &'a wgpu::Buffer,
    pub type_handles: &'a wgpu::Buffer,
    pub type_geometry: &'a wgpu::Buffer,
    pub owned_geometry: &'a wgpu::Buffer,
    pub sections: &'a wgpu::Buffer,
    pub layer_flags: &'a wgpu::Buffer,
    pub layer_flag_handles: &'a wgpu::Buffer,
    pub type_atlas: &'a wgpu::Buffer,
    pub ready: &'a wgpu::Buffer,
    /// The cull's near list ([`STORED_NEAR_LIST`]).
    pub near_list: &'a wgpu::Buffer,
    /// The resolved wind the plants lean in (48 bytes; zeros: still air).
    pub wind: &'a wgpu::Buffer,
}

impl StoredNearBuffers {
    /// The bind group of the stages over the cull's list and the rows they read.
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        inputs: &StoredNearInputs<'_>,
    ) -> wgpu::BindGroup {
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Stored Foliage Near BG"),
            layout,
            entries: &[
                entry(0, &self.uniforms),
                entry(1, inputs.visible),
                entry(2, inputs.counters),
                entry(3, inputs.instances),
                entry(4, inputs.cells),
                entry(5, inputs.types),
                entry(6, inputs.type_handles),
                entry(7, inputs.type_geometry),
                entry(8, inputs.owned_geometry),
                entry(9, inputs.sections),
                entry(10, inputs.layer_flags),
                entry(11, inputs.layer_flag_handles),
                entry(12, inputs.type_atlas),
                entry(13, inputs.ready),
                entry(14, &self.work),
                entry(15, &self.table),
                entry(16, &self.draws),
                entry(17, &self.instances),
                entry(18, &self.visible),
                entry(19, inputs.near_list),
                entry(20, inputs.wind),
            ],
        })
    }
}

/// One compute pass of a stage: `Some(n)` workgroups, or the dispatch the first stage wrote.
fn stage(
    encoder: &mut helio_core::CommandRecorder<'_>,
    buffers: &StoredNearBuffers,
    group: &wgpu::BindGroup,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    groups: Option<u32>,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, group, &[]);
    pass.set_pipeline(pipeline);
    match groups {
        Some(x) => pass.dispatch_workgroups(x, 1, 1),
        None => pass.dispatch_workgroups_indirect(&buffers.dispatch, 0),
    }
}

/// Records the stages over a bound group: the work words and the table cleared first, the next
/// stages' dispatch copied from `work` after the first.
pub fn record_near(
    encoder: &mut helio_core::CommandRecorder<'_>,
    stages: &StoredNearStages,
    group: &wgpu::BindGroup,
    buffers: &StoredNearBuffers,
) {
    encoder.clear_buffer(&buffers.work, 0, None);
    encoder.clear_buffer(&buffers.table, 0, None);
    stage(
        encoder,
        buffers,
        group,
        "Stored Foliage Near Args",
        &stages.args,
        Some(1),
    );
    encoder.copy_buffer_to_buffer(&buffers.work, 0, &buffers.dispatch, 0, 16);
    stage(
        encoder,
        buffers,
        group,
        "Stored Foliage Near Count",
        &stages.count,
        None,
    );
    stage(
        encoder,
        buffers,
        group,
        "Stored Foliage Near Layout",
        &stages.layout,
        Some(1),
    );
    stage(
        encoder,
        buffers,
        group,
        "Stored Foliage Near List",
        &stages.list,
        None,
    );
}

/// The buffers and segments a frame offers.
struct Offer {
    buffers: StoredNearBuffersShared,
    segments: Arc<[DrawSegment]>,
}

#[derive(Clone)]
struct StoredNearBuffersShared {
    instances: wgpu::Buffer,
    visible: wgpu::Buffer,
    draws: wgpu::Buffer,
}

/// What the classic drawer is offered ([`helio_mesh_api::ClassicSources::offer`]).
#[derive(Default)]
pub struct StoredNearSource(Mutex<Option<Offer>>);

impl StoredNearSource {
    fn set(&self, offer: Option<Offer>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = offer;
    }
}

impl ClassicInstanceSource for StoredNearSource {
    fn live(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .is_some_and(|offer| !offer.segments.is_empty())
    }

    fn buffers(&self) -> Option<ClassicSourceBuffers> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|offer| ClassicSourceBuffers {
                instances: offer.buffers.instances.clone(),
                visible: offer.buffers.visible.clone(),
                indirect: offer.buffers.draws.clone(),
                segments: Arc::clone(&offer.segments),
            })
    }
}

/// The ground stage (`stored_near_ground.wgsl`): after the rows are written, the ground under each near plant into
/// its row, where the device runs ray queries and the frame has a traced scene.
struct NearGround {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    uniforms: wgpu::Buffer,
    /// The group, with the TLAS and the traced rows it was built over.
    group: Option<GroundGroup>,
}

/// The ground stage's bind group and the traced scene it was built over.
struct GroundGroup {
    tlas: std::sync::Arc<wgpu::Tlas>,
    rows: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl NearGround {
    fn new(device: &wgpu::Device) -> Option<Self> {
        if !helio_mesh_api::ray_queries_supported(device) {
            return None;
        }
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage_entry(1, true),
            storage_entry(2, false),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::AccelerationStructure {
                    vertex_return: false,
                },
                count: None,
            },
            storage_entry(4, true),
        ];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Stored Foliage Near Ground BGL"),
            entries: &entries,
        });
        let module = helio_core::shader::module_with(
            device,
            "Stored Foliage Near Ground Shader",
            STORED_NEAR_GROUND_SOURCE,
            &STORED_NEAR_GROUND_SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Stored Foliage Near Ground Layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_ground"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("cs_ground"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Stored Foliage Near Ground Uniforms"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Self {
            layout,
            pipeline,
            uniforms,
            group: None,
        })
    }
}

/// The stored foliage near geometry pass.
pub struct StoredNearPass {
    decls: Vec<PortDecl>,
    io: NearPorts,
    stages: StoredNearStages,
    bgl: wgpu::BindGroupLayout,
    /// The rows, one until the level has a stored layer ([`Self::follow_layers`]).
    buffers: StoredNearBuffers,
    hold: ListHold,
    held: bool,
    /// The rows for the plants a view may list near.
    rows: u32,
    bind_group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
    source: Arc<StoredNearSource>,
    link: OwnedGeometryLink,
    hashed: bool,
    /// The sections the segments were built from, and the segments.
    built: Option<(Arc<[OwnedSection]>, Arc<[DrawSegment]>)>,
    draw_count: u32,
    active: bool,
    /// The ground stage, where it runs (`foliage.near_ground_conform` and ray queries).
    ground: Option<NearGround>,
    /// The cull's list revision: with it, the rows are kept while what they were made from holds
    /// (`foliage.stored_reuse_lists`).
    list: Option<StoredListRevision>,
    /// The origin of this frame, and the scene's content signature.
    frame: ([u32; 4], u64, u64),
    /// What the rows were last made from.
    written: Option<NearKey>,
    /// The wind the rows' plants lean in, and this frame's clock of it.
    sway: crate::StoredSway,
    clock: [f32; 4],
    triangles: Option<(helio_core::FrameStats, helio_core::stats::StatSlot)>,
}

/// What the near rows are made from, besides the buffers bound.
#[derive(Clone, PartialEq)]
struct NearKey {
    revision: u64,
    origin: [u32; 4],
    pools: u64,
    draws: u32,
    /// The wind clock: the rows are rewritten each frame while the plants lean.
    sway: [u32; 4],
    /// With the ground stage: the scene and the traced structure it reads.
    ground: Option<(u64, std::sync::Arc<wgpu::Tlas>, wgpu::Buffer)>,
}

/// What the near stage reads.
#[derive(Clone)]
pub struct NearPorts {
    pools: PoolPorts,
    visible: Opt<Buffer>,
    counters: Opt<Buffer>,
    near_list: Opt<Buffer>,
    /// The traced scene the ground stage queries.
    environment: Opt<Value<RenderEnvironment>>,
    ray_rows: Opt<Buffer>,
}

impl Ports for NearPorts {
    fn declare(io: &mut Io) -> Self {
        let mut pools = PoolPorts::default();
        pools.add(io, STORED_INSTANCES);
        pools.add(io, STORED_CELLS);
        pools.add(io, STORED_TYPES);
        pools.add(io, STORED_TYPES_HANDLES);
        pools.add(io, STORED_LAYER_FLAGS);
        pools.add(io, STORED_LAYER_FLAG_HANDLES);
        pools.add(io, STORED_TYPE_GEOMETRY);
        pools.add(io, OWNED_GEOMETRY);
        pools.add(io, OWNED_GEOMETRY_SECTIONS);
        pools.add(io, STORED_TYPE_ATLAS);
        pools.add(io, IMPOSTOR_READY);
        // Whether the owner lists a layer to draw.
        pools.add(io, STORED_LAYER_ROWS);
        Self {
            pools,
            visible: io.maybe("stored_visible", STORED_VISIBLE),
            counters: io.maybe("stored_counters", STORED_COUNTERS),
            near_list: io.maybe("stored_near_list", STORED_NEAR_LIST),
            environment: io.host_maybe("render_environment", ENVIRONMENT),
            ray_rows: io.host_maybe("ray_instances", helio_mesh_api::RAY_INSTANCES),
        }
    }
}

impl StoredNearPass {
    /// The pass for `near_max_plants` plants, reading the sections `link` holds; `hashed` tests leaf
    /// cut-outs against a hashed threshold; `conform`: near plants follow the traced scene's ground.
    pub fn new(
        device: &wgpu::Device,
        link: OwnedGeometryLink,
        near_max_plants: u32,
        hashed: bool,
        conform: bool,
    ) -> Self {
        let bgl = near_layout(device);
        let (decls, io) = NearPorts::declared(Vec::new());
        Self {
            decls,
            io,
            stages: near_pipelines(device, &bgl),
            buffers: StoredNearBuffers::new(device, 1),
            hold: ListHold::default(),
            held: false,
            rows: rows_for(near_max_plants),
            bgl,
            bind_group: None,
            source: Arc::default(),
            link,
            hashed,
            built: None,
            draw_count: 0,
            active: false,
            ground: if conform {
                NearGround::new(device)
            } else {
                None
            },
            list: None,
            frame: ([0; 4], 0, 0),
            written: None,
            sway: crate::StoredSway::off(device),
            clock: [0.0; 4],
            triangles: None,
        }
    }

    /// Publishes the triangles of the near plants each frame under `STORED_NEAR_TRIANGLES`.
    pub fn with_stats(mut self, stats: &helio_core::FrameStats) -> Self {
        self.triangles = Some((
            stats.clone(),
            stats.slot(helio_foliage_api::stats::STORED_NEAR_TRIANGLES),
        ));
        self
    }

    /// Holds rows while the level has a stored layer to draw (`layers`), and one otherwise.
    fn follow_layers(&mut self, device: &wgpu::Device, layers: bool) {
        let held = self.hold.follow(layers);
        if held == self.held {
            return;
        }
        self.held = held;
        let buffers = StoredNearBuffers::new(device, if held { self.rows } else { 1 });
        let old = std::mem::replace(&mut self.buffers, buffers);
        for buffer in [&old.instances, &old.visible] {
            helio_core::gpu_cache::release_replaced_buffer(buffer);
        }
        self.bind_group = None;
        self.written = None;
        if let Some(ground) = self.ground.as_mut() {
            ground.group = None;
        }
    }

    /// The plants lean in `sway`'s wind, their rows rewritten each frame while it blows.
    pub fn with_sway(mut self, sway: crate::StoredSway) -> Self {
        self.sway = sway;
        self
    }

    /// Keeps the rows while the cull's list (`revision`) and the pools hold.
    pub fn with_list_revision(mut self, revision: StoredListRevision) -> Self {
        self.list = Some(revision);
        self
    }

    /// What the classic drawer is offered.
    pub fn source(&self) -> Arc<StoredNearSource> {
        Arc::clone(&self.source)
    }
}

impl RenderPass for StoredNearPass {
    fn name(&self) -> &'static str {
        "StoredFoliageNear"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // Nothing is offered until this frame's lists are written.
        self.source.set(None);
        self.follow_layers(ctx.device, self.io.pools.lists_layers(ctx));
        let sections = self.link.sections();
        if self
            .built
            .as_ref()
            .is_none_or(|(held, _)| !Arc::ptr_eq(held, &sections))
        {
            let segments: Arc<[DrawSegment]> = segments_of(&sections, self.hashed).into();
            self.built = Some((Arc::clone(&sections), segments));
        }
        self.draw_count = sections.len() as u32;
        self.active = self.draw_count != 0
            && self.io.pools.lists_layers(ctx)
            && [
                STORED_INSTANCES_BUFFER,
                STORED_CELLS_BUFFER,
                STORED_TYPES_BUFFER,
                STORED_TYPES_HANDLES.name(),
                STORED_LAYER_FLAGS.name(),
                STORED_LAYER_FLAG_HANDLES.name(),
                STORED_TYPE_GEOMETRY_BUFFER,
                OWNED_GEOMETRY.name(),
                OWNED_GEOMETRY_SECTIONS.name(),
                STORED_TYPE_ATLAS.name(),
                IMPOSTOR_READY.name(),
            ]
            .iter()
            .all(|name| self.io.pools.handle(ctx, name).is_some());
        self.frame = (
            crate::stored_pass::origin_of(ctx.world_origin).map(f32::to_bits),
            self.io.pools.signature(ctx),
            ctx.scene_signature,
        );
        if !self.active {
            self.written = None;
        }
        self.clock = self.sway.clock(ctx.time, ctx.time_delta);
        if self.active {
            if let Some(ground) = self.ground.as_ref() {
                let words: [u32; 4] = [self.draw_count.min(MAX_DRAWS), 0, 0, 0];
                ctx.write_buffer(&ground.uniforms, 0, bytemuck::cast_slice(&words));
            }
            ctx.write_buffer(
                &self.buffers.uniforms,
                0,
                bytemuck::bytes_of(&StoredNearUniforms {
                    sway: self.clock,
                    ..self.buffers.uniforms_in(
                        helio_foliage_api::VISIBLE_CAPACITY,
                        self.draw_count,
                        crate::stored_pass::origin_of(ctx.world_origin),
                        view_planes(ctx.camera_data.view_proj),
                    )
                }),
            );
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.active {
            return Ok(());
        }
        let (Some(visible), Some(counters), Some(near_list)) = (
            ctx.try_buffer(self.io.visible),
            ctx.try_buffer(self.io.counters),
            ctx.try_buffer(self.io.near_list),
        ) else {
            return Ok(());
        };
        let pool = |name: &'static str| self.io.pools.buffer(ctx, name);
        let pools = [
            STORED_INSTANCES_BUFFER,
            STORED_CELLS_BUFFER,
            STORED_TYPES_BUFFER,
            STORED_TYPES_HANDLES.name(),
            STORED_TYPE_GEOMETRY_BUFFER,
            OWNED_GEOMETRY.name(),
            OWNED_GEOMETRY_SECTIONS.name(),
            STORED_LAYER_FLAGS.name(),
            STORED_LAYER_FLAG_HANDLES.name(),
            STORED_TYPE_ATLAS.name(),
            IMPOSTOR_READY.name(),
        ]
        .map(pool);
        let [Some(instances), Some(cells), Some(types), Some(type_handles), Some(type_geometry), Some(owned_geometry), Some(sections), Some(layer_flags), Some(layer_flag_handles), Some(type_atlas), Some(ready)] =
            pools
        else {
            return Ok(());
        };
        let held = vec![
            visible,
            counters,
            instances,
            cells,
            types,
            type_handles,
            type_geometry,
            owned_geometry,
            sections,
            layer_flags,
            layer_flag_handles,
            type_atlas,
            ready,
            near_list,
            self.sway.buffer(),
        ];
        // The pools can be replaced when they grow: rebuilt only then.
        let stale = self.bind_group.as_ref().is_none_or(|(buffers, _)| {
            buffers.len() != held.len() || buffers.iter().zip(&held).any(|(a, b)| a != b)
        });
        if stale {
            self.written = None;
            let group = self.buffers.bind_group(
                ctx.device,
                &self.bgl,
                &StoredNearInputs {
                    visible: &held[0],
                    counters: &held[1],
                    instances: &held[2],
                    cells: &held[3],
                    types: &held[4],
                    type_handles: &held[5],
                    type_geometry: &held[6],
                    owned_geometry: &held[7],
                    sections: &held[8],
                    layer_flags: &held[9],
                    layer_flag_handles: &held[10],
                    type_atlas: &held[11],
                    ready: &held[12],
                    near_list: &held[13],
                    wind: &held[14],
                },
            );
            self.bind_group = Some((held, group));
        }
        // The traced scene the ground stage queries, where the frame has one.
        let traced = self.ground.as_ref().and_then(|_| {
            let tlas = ctx
                .try_value(self.io.environment)
                .and_then(|environment| environment.tlas.clone())?;
            let rows = ctx.try_buffer(self.io.ray_rows)?;
            Some((tlas, rows))
        });
        let (origin, pools, scene) = self.frame;
        let key = self.list.as_ref().map(|list| NearKey {
            revision: list.get(),
            origin,
            pools,
            draws: self.draw_count,
            sway: self.clock.map(f32::to_bits),
            ground: traced.clone().map(|(tlas, rows)| (scene, tlas, rows)),
        });
        // The rows of the same inputs are still in the buffers: keep them, lifted as they were.
        let kept = key.is_some() && key == self.written;
        self.written = key;
        let (_, group) = self.bind_group.as_ref().expect("built above");
        let mut encoder = ctx.graphics_cmds();
        if !kept {
            record_near(&mut encoder, &self.stages, group, &self.buffers);
        }
        // The ground under the rows just written, where the frame has a traced scene.
        if let Some(ground) = self.ground.as_mut() {
            if let Some((tlas, rows)) = traced.filter(|_| !kept) {
                let stale = ground
                    .group
                    .as_ref()
                    .is_none_or(|held| held.tlas != tlas || held.rows != rows);
                if stale {
                    let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("Stored Foliage Near Ground BG"),
                        layout: &ground.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: ground.uniforms.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: self.buffers.table.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: self.buffers.instances.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::AccelerationStructure(&tlas),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: rows.as_entire_binding(),
                            },
                        ],
                    });
                    ground.group = Some(GroundGroup { tlas, rows, group });
                }
                if let Some(GroundGroup { group, .. }) = ground.group.as_ref() {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Stored Foliage Near Ground"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, group, &[]);
                    pass.set_pipeline(&ground.pipeline);
                    pass.dispatch_workgroups(self.draw_count.min(MAX_DRAWS), 1, 1);
                }
            }
        }
        // The frame's counters are cleared each frame, the work words only when the rows are
        // rewritten: copied every frame, kept rows count too.
        if let Some((stats, slot)) = self.triangles.as_ref() {
            encoder.copy_buffer_to_buffer(
                &self.buffers.work,
                u64::from(NEAR_W_TRIANGLES) * 4,
                stats.buffer(),
                u64::from(slot.index()) * 4,
                4,
            );
        }
        if let Some((_, segments)) = self.built.as_ref() {
            self.source.set(Some(Offer {
                buffers: StoredNearBuffersShared {
                    instances: self.buffers.instances.clone(),
                    visible: self.buffers.visible.clone(),
                    draws: self.buffers.draws.clone(),
                },
                segments: Arc::clone(segments),
            }));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(row: u32, class: u32, bucket: ShadingBucket) -> OwnedSection {
        OwnedSection {
            row,
            material_class: class,
            graph_hash: u64::from(row),
            bucket,
        }
    }

    #[test]
    fn the_rows_are_held_only_with_a_stored_layer() {
        let (device, _queue) = crate::test_device::noop();
        let mut pass =
            StoredNearPass::new(&device, OwnedGeometryLink::default(), 1024, false, false);
        assert_eq!(pass.buffers.row_capacity, 1);
        pass.follow_layers(&device, true);
        assert_eq!(pass.buffers.row_capacity, rows_for(1024));
        for _ in 0..crate::stored_hold::RELEASE_AFTER_FRAMES {
            pass.follow_layers(&device, false);
        }
        assert_eq!(pass.buffers.row_capacity, 1);
    }

    #[test]
    fn a_segment_is_a_drawable_section_row_with_one_draw() {
        let sections = [
            section(0, 3, ShadingBucket::Opaque),
            section(1, 3, ShadingBucket::Transparent),
            section(2, 4, ShadingBucket::Opaque),
        ];
        let segments = segments_of(&sections, false);
        assert_eq!(
            segments
                .iter()
                .map(|s| (s.first, s.capacity))
                .collect::<Vec<_>>(),
            vec![(0, 1), (2, 1)]
        );
        assert_eq!(segments[1].material_class, 4);
    }

    #[test]
    fn hashed_alpha_marks_only_alpha_tested_materials() {
        let alpha_tested = 3 | ((1 << 2) << 16);
        let sections = [
            section(0, alpha_tested, ShadingBucket::Opaque),
            section(1, 3, ShadingBucket::Opaque),
        ];
        let hashed = segments_of(&sections, true);
        assert_ne!(hashed[0].material_class >> 16 & RASTER_FLAG_HASHED_ALPHA, 0);
        assert_eq!(
            hashed[1].material_class, 3,
            "an opaque material keeps its class"
        );
        let fixed = segments_of(&sections, false);
        assert_eq!(fixed[0].material_class, alpha_tested);
    }

    #[test]
    fn rows_follow_the_plant_budget() {
        assert_eq!(rows_for(8192), 32768);
        assert_eq!(rows_for(u32::MAX), u32::MAX);
    }
}
