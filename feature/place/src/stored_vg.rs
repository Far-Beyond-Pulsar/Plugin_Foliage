//! Stored foliage drawn near the camera with virtual geometry: the pass that turns the cull's near
//! list into instances of the frame's virtual-geometry run ([`helio_mesh_api::VgPublished`]).
//!
//! A stored plant has no entity, so the scene's virtual-geometry instances never hold it. This pass
//! reads the plants [`crate::StoredCullPass`] listed with the near class, looks up each type's
//! geometry in the meshes' rows (`helio_mesh_api::OWNED_GEOMETRY`: the asset's slot, its sections'
//! object row templates), and writes [`helio_mesh_api::GpuVgInstance`] rows and an object row a
//! section, placed where the plant stands. The run culls, rasterises and shades them with the
//! scene's meshes, in one cut. `shaders/stored_vg.wgsl` has the stages.
//!
//! A plant of a composed type (`helio_mesh_api::OWNED_COMPOSED`, a Clade) is drawn plant first:
//!
//! * as **one instance of its proxy** while it is small on screen: narrower than the size its cook
//!   chose and with the proxy's error under [`PROXY_MAX_ERROR_PIXELS`] of a pixel. A type with no
//!   proxy, or whose proxy is not resident or has no known error, is never drawn this way;
//! * else as **its placements**, each tested before a row is reserved for it: against the view and
//!   against [`PLACEMENT_FLOOR_PIXELS`], and, only with `foliage.clade_placement_depth_cull`, against
//!   the last frame's depth pyramid (`helio_frame_api::depth::HIZ`). That depth test has no second
//!   chance, so it is off by default: the run's own cull tests every instance against depth in two
//!   passes (the last frame's, then this frame's), and nothing that shows is a frame late. A
//!   placement whose bounds are not known is always written.
//!
//! The rows are packed and counted: the count is published under the run's
//! `VgPublished::count` key, and every row past it is zero, kept so by a trim of the rows
//! between this frame's count and the last one's (never a clear of the buffer).
//!
//! Virtual geometry is opt-in per layer (`FoliageVolume::virtual_geometry`): the cull lists a
//! plant near only for a layer that asked and a type whose asset is resident. This pass is a graph
//! member, and its gate open, only while some layer's flag is set (`holds_rows` of the flags'
//! column: every word zero is dead rows), so with no layer asking nothing of it is scheduled
//! and the run draws the scene's rows alone.
//!
//! Cost follows the near plants (the cull's near list, `helio_foliage_api::STORED_NEAR_LIST`, when
//! it is published; else one lane a listed plant), then the placements of the plants drawn as
//! placements, then the rows that pass. The instance, object and job buffers grow from the totals
//! the GPU counted (read back a frame or two later); a frame that asks for more than they hold
//! draws what fits and counts the rest ([`VG_W_OVERFLOW`]). A composed plant there is no job for
//! draws as its proxy. The buffers never grow past what the device can bind ([`row_limits`]); where
//! the object rows would, the cull's Clade budget is lowered ([`crate::CladeRowBudget`]), so the
//! nearest plants keep their Clade and the rest are listed far, and the pass reports it.
//!
//! The stages also expand a shadow face's composed plants against the face's own side planes, with
//! no camera ([`StoredVgBuffers::face_uniforms`], [`record_face_camera`]), so casters outside the
//! main view are kept. No shadow drawer draws those rows yet: the plants cast their impostors.

use crate::stored_pass::PoolPorts;
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture};
use helio_core::{PassIo, PortReads};
use helio_foliage_api::{
    STORED_CELLS, STORED_INSTANCES, STORED_LAYER_ROWS, STORED_TYPES, STORED_TYPE_GEOMETRY,
};
use helio_mesh_api::{vg_published_instances, VgPublishedInstances};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_foliage_api::{
    StoredCell, StoredCounters, StoredVisible, STORED_CELLS_BUFFER, STORED_COUNTERS,
    STORED_INSTANCES_BUFFER, STORED_LAYER_FLAGS, STORED_LAYER_FLAG_HANDLES, STORED_NEAR_LIST,
    STORED_NEAR_LIST_HEADER_WORDS, STORED_TYPES_BUFFER, STORED_TYPES_HANDLES,
    STORED_TYPE_GEOMETRY_BUFFER, STORED_VISIBLE,
};
use helio_mesh_api::{
    GpuVgInstance, OwnedComposedRow, OwnedPlacement, StaticObjectRow, VgRun, VgRunGate,
    OWNED_COMPOSED, OWNED_COMPOSED_PARTS, OWNED_GEOMETRY, OWNED_GEOMETRY_SECTIONS,
    OWNED_PLACEMENTS,
};

/// The snippets `stored_vg.wgsl` is compiled with.
pub const STORED_VG_SNIPPETS: [helio_core::shader::ShaderSnippet; 17] = [
    helio_foliage_api::STORED_LAYERS_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_foliage_api::STORED_GEOMETRY_SNIPPET,
    helio_foliage_api::VISIBILITY_SNIPPET,
    helio_mesh_api::OWNED_GEOMETRY_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
    helio_mesh_api::OBJECT_ROW_SNIPPET,
    helio_mesh_api::VG_FORMAT_SNIPPET,
    helio_mesh_api::OWNED_COMPOSED_SNIPPET,
    helio_mesh_api::CROWN_SKY_SNIPPET,
    helio_mesh_api::CLADE_FORM_SNIPPET,
    crate::clade_budget::CLADE_FORM_SNIPPET,
    helio_frame_api::wind::SNIPPET,
    helio_foliage_api::SWAY_SNIPPET,
    helio_foliage_api::STORED_SWAY_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_VG_SOURCE: &str = include_str!("../shaders/stored_vg.wgsl");

const WORKGROUP: u32 = 64;
/// Word of the work buffer counting the instances asked for, dropped or not (`VG_W_INSTANCES`).
pub const VG_W_INSTANCES: u32 = 4;
/// Word counting the object rows asked for (`VG_W_OBJECTS`).
pub const VG_W_OBJECTS: u32 = 5;
/// Word counting the plants and placements dropped for want of rows (`W_OVERFLOW` of the shader).
pub const VG_W_OVERFLOW: u32 = 6;
/// Word counting the plants written as one instance (`W_LISTED` of the shader).
pub const VG_W_LISTED: u32 = 7;
/// Word counting the composed plants queued for the compose stage (`W_JOBS`); the stage's dispatch
/// follows in three words.
pub const VG_W_JOBS: u32 = 8;
const VG_W_COMPOSE_DISPATCH: u32 = 9;
const VG_W_TRIM_DISPATCH: u32 = 12;
const VG_W_CULLED: u32 = 15;
const VG_W_PROXIES: u32 = 16;
const VG_W_CUT: u32 = 17;
/// Words of the work buffer.
pub const WORK_WORDS: u32 = 20;
/// Words read back to grow the buffers, from [`VG_W_INSTANCES`]: instances, object rows, overflow,
/// plants written, jobs, up to the placements cut.
const READBACK_WORDS: u32 = VG_W_CUT - VG_W_INSTANCES + 1;
const JOB_BYTES: u64 = 8;
/// The fewest instances, object rows and composed plants (jobs) the buffers hold.
pub const MIN_INSTANCES: u32 = 1024;
pub const MIN_OBJECTS: u32 = 4096;
pub const MIN_JOBS: u32 = 1024;
/// Placements of one plant the compose stage walks at most (`MAX_PLACEMENTS` of the shader, the
/// bound of its loop: 1024 rounds of 64); a plant with more draws these and the rest are counted
/// ([`StoredVgBuffers::W_CUT`]). A beech has 743.
pub const MAX_PLACEMENTS_PER_PLANT: u32 = 65536;
/// The projected error, in pixels, under which a plant may draw as its proxy: under a pixel, so the
/// change between a plant's placements and its proxy moves nothing by a pixel.
pub const PROXY_MAX_ERROR_PIXELS: f32 = 1.0;
/// The width on screen, in pixels, under which a placement is not written: a whole prototype (a
/// branch with its leaves) narrower than a pixel. 0 would write every placement.
pub const PLACEMENT_FLOOR_PIXELS: f32 = 1.0;
/// How far, in pixels, a placement's parts may reach past its sphere, allowed for in the frustum
/// and depth tests: the part rules enlarge a surviving part to about their target size
/// (`helio_vg_format` `vg_composed_growth_px`: 2 pixels for a leaf and 6 for a needle under the
/// default tuning), about its own centre, so by less than that past the sphere.
pub const PLACEMENT_GROWTH_PIXELS: f32 = 8.0;
/// Words of the run's count buffer (`helio_vg_format::INSTANCE_COUNT_WORDS`; word 0 the rows
/// written, the rest this pass's: where the next trim starts and where this frame's ended).
const RUN_COUNT_WORDS: u64 = 4;

const OBJECT_ROW_BYTES: u64 = std::mem::size_of::<StaticObjectRow>() as u64;
const INSTANCE_BYTES: u64 = std::mem::size_of::<GpuVgInstance>() as u64;

/// [`StoredVgUniforms::near_list`] of a shadow face's expansion (`LIST_FACE` of the shader).
pub const LIST_FACE: u32 = 2;

/// The cameras buffer of a shadow face's expansion: the stages read `cameras[0].view_proj` alone
/// of it, which [`record_face_camera`] fills.
pub fn face_camera_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Stored Foliage VG Face Camera"),
        size: 2 * std::mem::size_of::<helio_core::GpuCameraUniforms>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Copies the matrix of row `face` of `shadow_matrices` (`helio_light_api::GpuShadowMatrix`, which
/// needs `COPY_SRC`) into `camera` ([`face_camera_buffer`]), ahead of [`record_vg`]. The matrix is
/// written on the GPU, so it cannot be read here.
pub fn record_face_camera(
    encoder: &mut helio_core::CommandRecorder<'_>,
    shadow_matrices: &wgpu::Buffer,
    face: u32,
    camera: &wgpu::Buffer,
) {
    encoder.copy_buffer_to_buffer(
        shadow_matrices,
        u64::from(face) * std::mem::size_of::<helio_light_api::GpuShadowMatrix>() as u64,
        camera,
        std::mem::offset_of!(helio_core::GpuCameraUniforms, view_proj) as u64,
        // The row starts with its matrix.
        std::mem::size_of::<[f32; 16]>() as u64,
    );
}

/// Mirrors `VgExpandUniforms` (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct StoredVgUniforms {
    pub visible_capacity: u32,
    pub instance_capacity: u32,
    pub object_capacity: u32,
    /// 1: the cull's near list is bound and a lane reads one of its entries; 0: the visible list;
    /// [`LIST_FACE`]: the visible list, which is a shadow face's.
    pub near_list: u32,
    /// 1: the bound depth pyramid is the last frame's; 0: no placement is tested against depth.
    pub hiz_valid: u32,
    pub screen_height: u32,
    pub hiz_mip_count: u32,
    pub job_capacity: u32,
    /// The frame's world origin, xyz (`ctx.world_origin`, [`crate::origin_of`]); w unused.
    pub origin: [f32; 4],
    /// The view's height in pixels (0: no size is known, so no proxy draws and no placement is
    /// dropped for its size), [`PROXY_MAX_ERROR_PIXELS`], [`PLACEMENT_FLOOR_PIXELS`],
    /// [`PLACEMENT_GROWTH_PIXELS`].
    pub limits: [f32; 4],
    /// The wind clock of the plants' lean (`StoredSway::clock`); zeros: nothing leans.
    pub sway: [f32; 4],
    /// `w` over 0: the rows are shadow casters, around the eye in `xyz` (frame space).
    pub eye: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredVgUniforms>() == 96);

/// The columns the frame's virtual-geometry run reads this pass's rows from.
const PUBLISHED: VgPublishedInstances = match vg_published_instances(&VgRun::DIRECT) {
    Some(columns) => columns,
    None => panic!("the frame's run draws published instances"),
};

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

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// The bind group layout of `stored_vg.wgsl`.
pub fn vg_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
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
    entries.extend((1..=11).map(|binding| storage_entry(binding, true)));
    entries.extend((12..=14).map(|binding| storage_entry(binding, false)));
    entries.extend((15..=16).map(|binding| storage_entry(binding, true)));
    entries.push(storage_entry(17, false));
    // The cameras.
    entries.push(storage_entry(18, true));
    // The last frame's depth pyramid: texels are loaded, never sampled.
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 19,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    });
    // The near list, then the run's count.
    entries.push(storage_entry(20, true));
    entries.push(storage_entry(21, false));
    // The level's wind.
    entries.push(storage_entry(23, true));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage VG BGL"),
        entries: &entries,
    })
}

/// The stages' pipelines.
pub struct StoredVgStages {
    pub args: wgpu::ComputePipeline,
    pub list: wgpu::ComputePipeline,
    pub compose_args: wgpu::ComputePipeline,
    pub compose: wgpu::ComputePipeline,
    pub finish: wgpu::ComputePipeline,
    pub trim: wgpu::ComputePipeline,
}

/// The stages' pipelines over `bgl`.
pub fn vg_pipelines(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> StoredVgStages {
    let module = helio_core::shader::module_with(
        device,
        "Stored Foliage VG Shader",
        STORED_VG_SOURCE,
        &STORED_VG_SNIPPETS,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Stored Foliage VG Layout"),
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
    StoredVgStages {
        args: pipeline("cs_args"),
        list: pipeline("cs_list"),
        compose_args: pipeline("cs_compose_args"),
        compose: pipeline("cs_compose"),
        finish: pipeline("cs_finish"),
        trim: pipeline("cs_trim"),
    }
}

/// What the stages write and the run reads.
pub struct StoredVgBuffers {
    pub uniforms: wgpu::Buffer,
    /// Words the stages share ([`WORK_WORDS`]); the first three are the dispatch.
    pub work: wgpu::Buffer,
    /// The dispatch's copy of `work`'s first words.
    pub dispatch: wgpu::Buffer,
    /// `GpuVgInstance` rows: the first [`Self::count`] written this frame, the rest zero (disabled).
    pub instances: wgpu::Buffer,
    /// `StaticObjectRow` rows, one a section of an instance.
    pub objects: wgpu::Buffer,
    /// The composed plants listed this frame (`job_capacity` rows).
    pub jobs: wgpu::Buffer,
    /// The compose and trim stages' dispatches, copied from `work`.
    pub compose_dispatch: wgpu::Buffer,
    pub trim_dispatch: wgpu::Buffer,
    /// The run's count (`VgPublished::count`): word 0 the rows of `instances` written this frame.
    /// Kept across frames (its second word is where the next frame's trim starts).
    pub count: wgpu::Buffer,
    /// Bound as the composed plants and placements while the meshes publish none.
    pub composed_stand_in: (wgpu::Buffer, wgpu::Buffer),
    /// Bound as the near list while the cull publishes none: a header of zeros and one entry.
    pub near_stand_in: wgpu::Buffer,
    /// Bound as the depth pyramid while the frame has none (`hiz_valid` is then 0).
    pub hiz_stand_in: wgpu::TextureView,
    /// Bound as the wind while none is offered: still air.
    pub wind_stand_in: wgpu::Buffer,
    pub instance_capacity: u32,
    pub object_capacity: u32,
    pub job_capacity: u32,
}

impl StoredVgBuffers {
    /// Word of `work` counting the placements not written: outside the view, hidden by the last
    /// frame's depth, or under the size floor (`W_CULLED` of the shader).
    pub const W_CULLED: u32 = VG_W_CULLED;
    /// Word counting the plants drawn as their proxy (`W_PROXIES`).
    pub const W_PROXIES: u32 = VG_W_PROXIES;
    /// Word counting the placements past [`MAX_PLACEMENTS_PER_PLANT`] of their plant (`W_CUT`).
    pub const W_CUT: u32 = VG_W_CUT;
    /// Word counting the composed plants queued, room or not (`W_JOBS`).
    pub const W_JOBS: u32 = VG_W_JOBS;

    pub fn new(device: &wgpu::Device, instance_capacity: u32, object_capacity: u32) -> Self {
        Self::with_jobs(device, instance_capacity, object_capacity, MIN_JOBS)
    }

    /// [`Self::new`] holding `job_capacity` composed plants a frame.
    pub fn with_jobs(
        device: &wgpu::Device,
        instance_capacity: u32,
        object_capacity: u32,
        job_capacity: u32,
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
        let hiz_stand_in = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Stored Foliage VG HiZ Stand-in"),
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
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            uniforms: buffer(
                "Stored Foliage VG Uniforms",
                std::mem::size_of::<StoredVgUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            work: buffer("Stored Foliage VG Work", u64::from(WORK_WORDS) * 4, storage),
            dispatch: buffer("Stored Foliage VG Dispatch", 16, indirect),
            instances: buffer(
                "Stored Foliage VG Instances",
                u64::from(instance_capacity) * INSTANCE_BYTES,
                storage,
            ),
            objects: buffer(
                "Stored Foliage VG Objects",
                u64::from(object_capacity) * OBJECT_ROW_BYTES,
                storage,
            ),
            jobs: buffer(
                "Stored Foliage VG Compose Jobs",
                u64::from(job_capacity.max(1)) * JOB_BYTES,
                storage,
            ),
            compose_dispatch: buffer("Stored Foliage VG Compose Dispatch", 16, indirect),
            trim_dispatch: buffer("Stored Foliage VG Trim Dispatch", 16, indirect),
            count: buffer(
                "Stored Foliage VG Instance Count",
                RUN_COUNT_WORDS * 4,
                storage,
            ),
            composed_stand_in: (
                buffer(
                    "Stored Foliage VG Composed Stand-in",
                    std::mem::size_of::<OwnedComposedRow>() as u64,
                    storage,
                ),
                buffer(
                    "Stored Foliage VG Placements Stand-in",
                    std::mem::size_of::<OwnedPlacement>() as u64,
                    storage,
                ),
            ),
            near_stand_in: buffer(
                "Stored Foliage VG Near List Stand-in",
                (u64::from(STORED_NEAR_LIST_HEADER_WORDS) + 1) * 4,
                storage,
            ),
            hiz_stand_in,
            wind_stand_in: buffer(
                "Stored Foliage VG Still Wind",
                crate::RESOLVED_WIND_BYTES,
                storage,
            ),
            instance_capacity,
            object_capacity,
            job_capacity,
        }
    }

    /// The uniforms of a frame whose cull list holds `visible_capacity` entries at most, the world
    /// origin zero.
    pub fn uniforms_of(&self, visible_capacity: u32) -> StoredVgUniforms {
        self.uniforms_in(visible_capacity, [0.0; 4])
    }

    /// The uniforms of a shadow face's expansion: the face's list ([`crate::StoredShadowSource`]'s
    /// stages write it) of `visible_capacity` entries, `cameras` bound to a
    /// [`face_camera_buffer`]. Every composed plant listed is expanded and each of its placements
    /// kept exactly where its sphere reaches inside the face's side planes, whatever the main view
    /// sees; an ordinary type writes nothing. Plants stand still, as their cached shadows do.
    pub fn face_uniforms(&self, visible_capacity: u32, origin: [f32; 4]) -> StoredVgUniforms {
        StoredVgUniforms {
            near_list: LIST_FACE,
            ..self.uniforms_in(visible_capacity, origin)
        }
    }

    /// [`Self::uniforms_of`] for a frame whose world origin is `origin` ([`crate::origin_of`]). The
    /// view's height is 0 (no size known), there is no depth pyramid and no near list: a caller
    /// that has them sets `limits[0]` and `screen_height`, `hiz_valid` and `hiz_mip_count`,
    /// `near_list`.
    pub fn uniforms_in(&self, visible_capacity: u32, origin: [f32; 4]) -> StoredVgUniforms {
        StoredVgUniforms {
            visible_capacity,
            instance_capacity: self.instance_capacity,
            object_capacity: self.object_capacity,
            near_list: 0,
            hiz_valid: 0,
            screen_height: 0,
            hiz_mip_count: 1,
            job_capacity: self.job_capacity,
            origin,
            limits: [
                0.0,
                PROXY_MAX_ERROR_PIXELS,
                PLACEMENT_FLOOR_PIXELS,
                PLACEMENT_GROWTH_PIXELS,
            ],
            sway: [0.0; 4],
            eye: [0.0; 4],
        }
    }

    /// The bind group of the stages over the cull's list and the rows they read.
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        inputs: &StoredVgInputs<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Stored Foliage VG BG"),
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
                entry(12, &self.work),
                entry(13, &self.instances),
                entry(14, &self.objects),
                entry(
                    15,
                    inputs.owned_composed.unwrap_or(&self.composed_stand_in.0),
                ),
                entry(16, inputs.placements.unwrap_or(&self.composed_stand_in.1)),
                entry(17, &self.jobs),
                entry(18, inputs.cameras),
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: wgpu::BindingResource::TextureView(
                        inputs.hiz.unwrap_or(&self.hiz_stand_in),
                    ),
                },
                entry(20, inputs.near_list.unwrap_or(&self.near_stand_in)),
                entry(21, &self.count),
                entry(23, inputs.wind.unwrap_or(&self.wind_stand_in)),
            ],
        })
    }
}

/// The buffers the stages read.
pub struct StoredVgInputs<'a> {
    /// The cull's list (`foliage_stored_visible`) and counters.
    pub visible: &'a wgpu::Buffer,
    pub counters: &'a wgpu::Buffer,
    /// The pools of the stored component: plants, cells, types, the types' handle rows, their
    /// geometry keys and the layers' flags.
    pub instances: &'a wgpu::Buffer,
    pub cells: &'a wgpu::Buffer,
    pub types: &'a wgpu::Buffer,
    pub type_handles: &'a wgpu::Buffer,
    pub type_geometry: &'a wgpu::Buffer,
    pub layer_flags: &'a wgpu::Buffer,
    pub layer_flag_handles: &'a wgpu::Buffer,
    /// The meshes' resolved geometry and its sections' object row templates.
    pub owned_geometry: &'a wgpu::Buffer,
    pub sections: &'a wgpu::Buffer,
    /// The meshes' composed plants and placements (`OWNED_COMPOSED`, `OWNED_PLACEMENTS`), when published.
    pub owned_composed: Option<&'a wgpu::Buffer>,
    pub placements: Option<&'a wgpu::Buffer>,
    /// The frame's cameras (`array<Camera, 2>`, the prelude's).
    pub cameras: &'a wgpu::Buffer,
    /// The last frame's depth pyramid (`helio_frame_api::depth::HIZ`), when the frame has one; the
    /// uniforms' `hiz_valid` says whether it is tested.
    pub hiz: Option<&'a wgpu::TextureView>,
    /// The cull's near list (`helio_foliage_api::STORED_NEAR_LIST`), when published; the uniforms'
    /// `near_list` says whether it is read.
    pub near_list: Option<&'a wgpu::Buffer>,
    /// The resolved wind the plants lean in (`StoredSway::buffer`). `None`: still air.
    pub wind: Option<&'a wgpu::Buffer>,
}

/// Records the stages over a bound group, the next stage's dispatch copied from `work` between
/// them. Only the work words are cleared: the rows under the count are all written, and the trim
/// stage zeroes the rows the last frame wrote past it.
pub fn record_vg(
    encoder: &mut helio_core::CommandRecorder<'_>,
    stages: &StoredVgStages,
    group: &wgpu::BindGroup,
    buffers: &StoredVgBuffers,
) {
    encoder.clear_buffer(&buffers.work, 0, None);
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Stored Foliage VG Args"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&stages.args);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&buffers.work, 0, &buffers.dispatch, 0, 16);
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Stored Foliage VG"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&stages.list);
        pass.dispatch_workgroups_indirect(&buffers.dispatch, 0);
        // The composed plants the list queued: one workgroup each.
        pass.set_pipeline(&stages.compose_args);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(
        &buffers.work,
        u64::from(VG_W_COMPOSE_DISPATCH) * 4,
        &buffers.compose_dispatch,
        0,
        12,
    );
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Stored Foliage VG Compose"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&stages.compose);
        pass.dispatch_workgroups_indirect(&buffers.compose_dispatch, 0);
        // The rows written: the count, and the rows of the last frame to zero.
        pass.set_pipeline(&stages.finish);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(
        &buffers.work,
        u64::from(VG_W_TRIM_DISPATCH) * 4,
        &buffers.trim_dispatch,
        0,
        12,
    );
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("Stored Foliage VG Trim"),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, group, &[]);
    pass.set_pipeline(&stages.trim);
    pass.dispatch_workgroups_indirect(&buffers.trim_dispatch, 0);
}

/// The capacities that hold `asked` instances and `rows` object rows: powers of two, never under
/// the minimums or what is held.
pub fn grown_capacities(held: (u32, u32), asked: u32, rows: u32) -> (u32, u32) {
    (
        grown(held.0, asked, MIN_INSTANCES),
        grown(held.1, rows, MIN_OBJECTS),
    )
}

/// The capacity that holds `asked` rows: a power of two, never under `min` or what is held.
fn grown(held: u32, asked: u32, min: u32) -> u32 {
    if asked > held {
        asked
            .checked_next_power_of_two()
            .unwrap_or(u32::MAX)
            .max(min)
    } else {
        held.max(min)
    }
}

/// The most rows of each buffer a device binds: instances, object rows and jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowLimits {
    pub instances: u32,
    pub objects: u32,
    pub jobs: u32,
}

/// The [`RowLimits`] of a device with these buffer and storage binding limits, in bytes.
pub fn row_limits(max_binding: u64, max_buffer: u64) -> RowLimits {
    let most = |bytes: u64| u32::try_from(max_binding.min(max_buffer) / bytes).unwrap_or(u32::MAX);
    RowLimits {
        instances: most(INSTANCE_BYTES),
        objects: most(OBJECT_ROW_BYTES),
        jobs: most(JOB_BYTES),
    }
}

/// The depth pyramid's mips for a view `width` by `height` (as the stored cull counts them).
fn hiz_mips(width: u32, height: u32) -> u32 {
    (u32::BITS - width.max(height).max(1).leading_zeros()).max(1)
}

type Readback = (helio_core::gpu_cache::PooledBuffer, Arc<AtomicBool>, bool);

/// What a bind group was built over: rebuilt when any of it is replaced.
struct Bound {
    buffers: Vec<wgpu::Buffer>,
    composed: bool,
    near_list: bool,
    hiz: Option<wgpu::TextureView>,
    wind: wgpu::Buffer,
    group: wgpu::BindGroup,
}

/// Read-backs in a row that must find dropped rows before it is a finding: growth takes one or two.
const DROPS_PERSIST: u32 = 30;

/// What was dropped for want of rows, followed over the read-backs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Drops {
    /// Plants and placements the last read-back counted.
    last: u32,
    /// Read-backs in a row, up to the last, that counted any.
    streak: u32,
    /// Read-backs that ever counted any.
    frames: u64,
}

impl Drops {
    fn follow(&mut self, dropped: u32) {
        self.last = dropped;
        self.streak = if dropped > 0 {
            self.streak.saturating_add(1)
        } else {
            0
        };
        self.frames += u64::from(dropped > 0);
    }

    /// The finding, while rows keep being dropped past what growth explains.
    fn warning(&self) -> Option<String> {
        (self.streak >= DROPS_PERSIST).then(|| {
            "WARNING: Some nearby plants are not drawn: there are more of their parts than the graphics card has room \
             for. Lower the foliage density, or Near Tree Detail."
                .to_string()
        })
    }
}

/// The stored foliage virtual-geometry expansion pass.
pub struct StoredVgPass {
    decls: Vec<PortDecl>,
    io: VgPorts,
    stages: StoredVgStages,
    bgl: wgpu::BindGroupLayout,
    buffers: StoredVgBuffers,
    bind_group: Option<Bound>,
    readback: Option<Readback>,
    readbacks: helio_core::gpu_cache::ReadbackPool,
    gate: VgRunGate,
    /// Whether some layer asked for virtual geometry this frame.
    wanted: bool,
    /// The meshes' composed part table this frame, published as the run's.
    composed_parts: Option<wgpu::Buffer>,
    parts_stand_in: wgpu::Buffer,
    /// `foliage.stored.vg_instances`: the frame stats, its slot, and the last total read.
    stats: Option<(helio_core::FrameStats, helio_core::stats::StatSlot)>,
    last_instances: u32,
    /// The world origin of the last frame recorded: the depth pyramid is the last frame's, drawn
    /// relative to that origin, so a frame whose origin stepped tests no placement against it.
    last_origin: Option<glam::DVec3>,
    /// Whether placements are tested against the last frame's depth before their rows are written, read
    /// every frame (`foliage.clade_placement_depth_cull`). Off: the run's own two-pass depth test decides.
    live: crate::StoredLive,
    /// What the device binds at most; the buffers never grow past it.
    limits: RowLimits,
    /// The cull's Clade budget, lowered while the rows asked for pass `limits`.
    rows: crate::CladeRowBudget,
    /// The wind the plants lean in (off until [`Self::with_sway`]).
    sway: crate::StoredSway,
    /// This frame's clock of the lean (`StoredSway::clock`); zeros: nothing leans.
    clock: [f32; 4],
    /// Placements past [`MAX_PLACEMENTS_PER_PLANT`] of their plant, as last read back.
    cut: u32,
    drops: Drops,
    /// The dropped-rows stats: the count and the frames.
    drop_slots: Option<[helio_core::stats::StatSlot; 2]>,
    /// The cluster casters this pass feeds ([`Self::with_clade_shadows`]).
    clade: Option<CladeShadows>,
}

#[derive(Clone)]
struct CladeShadows {
    casters: Arc<crate::StoredCladeCasters>,
    /// Says whether the project asked for them (`clade.shadow_source`).
    link: helio_mesh_api::OwnedGeometryLink,
    switch: helio_mesh_api::ImpostorSwitch,
}

/// What the composed expansion reads and writes.
#[derive(Clone)]
pub struct VgPorts {
    pools: PoolPorts,
    visible: Opt<Buffer>,
    counters: Opt<Buffer>,
    /// The last frame's depth pyramid and the cull's near list, where the frame has them: a
    /// stand-in otherwise (no depth test; one lane a listed plant).
    hiz: Opt<Texture>,
    near_list: Opt<Buffer>,
    instances: Port<Buffer>,
    objects: Port<Buffer>,
    count: Port<Buffer>,
    composed_parts: Port<Buffer>,
}

impl Ports for VgPorts {
    fn declare(io: &mut Io) -> Self {
        let mut pools = PoolPorts::default();
        pools.add(io, STORED_INSTANCES);
        pools.add(io, helio_foliage_api::STORED_INSTANCES_HANDLES);
        pools.add(io, STORED_CELLS);
        pools.add(io, helio_foliage_api::STORED_CELLS_HANDLES);
        pools.add(io, STORED_TYPES);
        pools.add(io, STORED_TYPES_HANDLES);
        pools.add(io, STORED_LAYER_FLAGS);
        pools.add(io, STORED_LAYER_FLAG_HANDLES);
        pools.add(io, STORED_TYPE_GEOMETRY);
        pools.add(io, OWNED_GEOMETRY);
        pools.add(io, OWNED_GEOMETRY_SECTIONS);
        pools.add(io, OWNED_COMPOSED);
        pools.add(io, OWNED_PLACEMENTS);
        pools.add(io, OWNED_COMPOSED_PARTS);
        // Whether the owner lists a layer to draw.
        pools.add(io, STORED_LAYER_ROWS);
        Self {
            pools,
            visible: io.maybe("stored_visible", STORED_VISIBLE),
            counters: io.maybe("stored_counters", STORED_COUNTERS),
            hiz: io.maybe("hiz", helio_frame_api::depth::HIZ),
            near_list: io.maybe("stored_near_list", STORED_NEAR_LIST),
            instances: io.publish("vg_instances", PUBLISHED.instances),
            objects: io.publish("vg_objects", PUBLISHED.objects),
            count: io.publish("vg_instance_count", PUBLISHED.count),
            composed_parts: io.publish("vg_composed_parts", PUBLISHED.composed_parts),
        }
    }
}

impl StoredVgPass {
    /// The pass; it opens `gate` (some layer draws with virtual geometry) while it is a member.
    pub fn new(device: &wgpu::Device, gate: VgRunGate) -> Self {
        let bgl = vg_layout(device);
        gate.set(false);
        let (decls, io) = VgPorts::declared(Vec::new());
        Self {
            decls,
            io,
            stages: vg_pipelines(device, &bgl),
            buffers: StoredVgBuffers::new(device, MIN_INSTANCES, MIN_OBJECTS),
            bgl,
            bind_group: None,
            readback: None,
            readbacks: helio_core::gpu_cache::ReadbackPool::new("Stored Foliage VG Readback"),
            gate,
            wanted: false,
            composed_parts: None,
            parts_stand_in: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Stored Foliage VG Composed Parts Stand-in"),
                // A header and one part row, zero (`helio_vg_format::composed::stand_in`).
                size: 96,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            stats: None,
            last_instances: 0,
            last_origin: None,
            live: crate::StoredLive::default(),
            limits: {
                let limits = device.limits();
                row_limits(
                    limits.max_storage_buffer_binding_size,
                    limits.max_buffer_size,
                )
            },
            rows: crate::CladeRowBudget::default(),
            sway: crate::StoredSway::off(device),
            clock: [0.0; 4],
            cut: 0,
            drops: Drops::default(),
            drop_slots: None,
            clade: None,
        }
    }

    /// Feeds `casters` with what this pass expands from, while `link` says the project asked for
    /// Clade geometry shadows; `switch` sets how near a plant casts them.
    pub fn with_clade_shadows(
        mut self,
        casters: Arc<crate::StoredCladeCasters>,
        link: helio_mesh_api::OwnedGeometryLink,
        switch: helio_mesh_api::ImpostorSwitch,
    ) -> Self {
        self.clade = Some(CladeShadows {
            casters,
            link,
            switch,
        });
        self
    }

    /// What the casters are listed from this frame: `None` with the setting off, or while anything
    /// of it is not there.
    fn clade_inputs(&self, ctx: &PassContext) -> Option<crate::CladeCasterInputs> {
        let clade = self
            .clade
            .as_ref()
            .filter(|clade| clade.link.clade_geometry_shadows())?;
        if !self.wanted || !self.io.pools.lists_layers(ctx) {
            return None;
        }
        let pool = |name: &'static str| self.io.pools.buffer(ctx, name);
        let pools = crate::CladeCasterPools {
            instances: pool(STORED_INSTANCES_BUFFER)?,
            instance_handles: pool(helio_foliage_api::STORED_INSTANCES_HANDLES.name())?,
            cells: pool(STORED_CELLS_BUFFER)?,
            cell_handles: pool(helio_foliage_api::STORED_CELLS_HANDLES.name())?,
            types: pool(STORED_TYPES_BUFFER)?,
            type_handles: pool(STORED_TYPES_HANDLES.name())?,
            type_geometry: pool(STORED_TYPE_GEOMETRY_BUFFER)?,
            layer_rows: pool(STORED_LAYER_ROWS.name())?,
            layer_flags: pool(STORED_LAYER_FLAGS.name())?,
            layer_flag_handles: pool(STORED_LAYER_FLAG_HANDLES.name())?,
            owned_geometry: pool(OWNED_GEOMETRY.name())?,
            sections: pool(OWNED_GEOMETRY_SECTIONS.name())?,
            owned_composed: pool(OWNED_COMPOSED.name())?,
            placements: pool(OWNED_PLACEMENTS.name())?,
            composed_parts: pool(OWNED_COMPOSED_PARTS.name())?,
            cameras: ctx.camera.clone(),
        };
        let [x, y, z, _] = ctx.camera_data.position_near;
        let eye = ctx.world_origin + glam::DVec3::new(x.into(), y.into(), z.into());
        Some(crate::CladeCasterInputs {
            pools,
            content_signature: self.io.pools.signature(ctx),
            view_height: ctx.height as f32,
            switch_pixels: clade.switch.size.at(ctx.render_scale()),
            proj_scale: ctx.camera_data.proj[5],
            origin: crate::stored_pass::origin_of(ctx.world_origin),
            eye: clade.casters.held_eye(eye),
        })
    }

    /// The plants lean in `sway`'s wind, with the same lean as their impostors'.
    pub fn with_sway(mut self, sway: crate::StoredSway) -> Self {
        self.sway = sway;
        self
    }

    /// The budget shared with the cull ([`crate::StoredCullPass::with_row_budget`]).
    pub fn with_row_budget(mut self, rows: crate::CladeRowBudget) -> Self {
        self.rows = rows;
        self
    }

    /// Reads from `live` whether a composed plant's placements are tested against the last frame's depth
    /// pyramid before their rows are written (`foliage.clade_placement_depth_cull`). That test has no second chance: a
    /// placement the last frame's depth hid and this frame shows would be drawn a frame late. Off (the
    /// default), every placement in view is written and the run decides by depth in two
    /// passes (the last frame's depth, then this frame's), so nothing that shows is missing.
    pub fn with_live(mut self, live: crate::StoredLive) -> Self {
        self.live = live;
        self
    }

    /// Whether this frame's placements are tested against the pyramid: the setting, a pyramid, and a
    /// frame that follows one recorded at the same world origin (the pyramid is the last frame's).
    fn tests_depth(
        on: bool,
        has_pyramid: bool,
        frame: u64,
        last_origin: Option<glam::DVec3>,
        origin: glam::DVec3,
    ) -> bool {
        on && has_pyramid && frame > 0 && last_origin == Some(origin)
    }

    /// Reports the instances written (`helio_foliage_api::stats::STORED_VG_INSTANCES`) as a frame stat.
    pub fn with_stats(mut self, stats: &helio_core::FrameStats) -> Self {
        self.stats = Some((
            stats.clone(),
            stats.slot(helio_foliage_api::stats::STORED_VG_INSTANCES),
        ));
        self.drop_slots = Some([
            stats.slot(helio_foliage_api::stats::STORED_VG_DROPPED),
            stats.slot(helio_foliage_api::stats::STORED_VG_DROPPED_FRAMES),
        ]);
        self
    }

    /// Grows the buffers to the totals the GPU asked for, once last frame's copy is read.
    fn follow_totals(&mut self, device: &wgpu::Device) {
        let Some((buffer, ready, mapping)) = self.readback.as_mut() else {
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
        let totals = {
            let view = buffer
                .slice(..u64::from(READBACK_WORDS) * 4)
                .get_mapped_range();
            view.map(|bytes| {
                let word = |i: u32| {
                    let i = i as usize * 4;
                    u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
                };
                [
                    word(0),
                    word(VG_W_OBJECTS - VG_W_INSTANCES),
                    word(VG_W_JOBS - VG_W_INSTANCES),
                    word(VG_W_CUT - VG_W_INSTANCES),
                    word(VG_W_OVERFLOW - VG_W_INSTANCES),
                ]
            })
            .unwrap_or([0; 5])
        };
        buffer.unmap();
        self.readback = None;
        let [asked, rows, jobs, cut, dropped] = totals;
        self.cut = cut;
        self.drops.follow(dropped);
        self.rows.follow_rows(rows, self.limits.objects);
        self.last_instances = asked.min(self.buffers.instance_capacity);
        let held = (
            self.buffers.instance_capacity,
            self.buffers.object_capacity,
            self.buffers.job_capacity,
        );
        let (instances, objects) = grown_capacities((held.0, held.1), asked, rows);
        let job_capacity = grown(held.2, jobs, MIN_JOBS).min(self.limits.jobs);
        let (instances, objects) = (
            instances.min(self.limits.instances),
            objects.min(self.limits.objects),
        );
        if (instances, objects, job_capacity) != held {
            // The new buffers are zero: no row, a count of zero, nothing to trim.
            helio_core::cpu_scope!("StoredFoliageVg: grow buffers");
            self.buffers = StoredVgBuffers::with_jobs(device, instances, objects, job_capacity);
            self.bind_group = None;
        }
    }
}

impl RenderPass for StoredVgPass {
    fn name(&self) -> &'static str {
        "StoredFoliageVg"
    }

    /// A member only while some layer asked for virtual geometry: the layers' flags column holds a
    /// non-zero word. The cull reads the gate.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        // Every layer hidden: the run leaves the graph until one shows again.
        self.wanted = scene.holds_rows(STORED_LAYER_FLAGS.name())
            && scene
                .scene_buffers()
                .is_some_and(crate::stored_pass::lists_layers);
        self.gate.set(self.wanted);
        self.wanted
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.gate.set(false);
        // The next frame recorded is not the one after the last: its pyramid is not tested.
        self.last_origin = None;
        if let Some(clade) = &self.clade {
            clade.casters.set_inputs(None);
        }
    }

    fn diagnostics(&self) -> Option<String> {
        if !self.wanted {
            return None;
        }
        (self.cut > 0)
            .then(|| {
                "WARNING: A plant has more parts than one plant may place. Its remaining parts are not drawn: make it from \
                 fewer, larger parts."
                    .to_string()
            })
            .or_else(|| self.drops.warning())
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.io.instances, &self.buffers.instances);
        ports.publish_buffer(self.io.objects, &self.buffers.objects);
        ports.publish_buffer(self.io.count, &self.buffers.count);
        // The part table is the meshes' (`OWNED_COMPOSED_PARTS`), else a stand-in no instance reads.
        let parts = self.composed_parts.as_ref().unwrap_or(&self.parts_stand_in);
        ports.publish_buffer(self.io.composed_parts, parts);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.follow_totals(ctx.device);
        self.clock = self.sway.clock(ctx.time, ctx.time_delta);
        if let Some((stats, slot)) = &self.stats {
            stats.add(*slot, u64::from(self.last_instances));
            if let Some([count, frames]) = self.drop_slots {
                stats.add(count, u64::from(self.drops.last));
                stats.add(frames, self.drops.frames);
            }
        }
        self.composed_parts = self.io.pools.buffer(ctx, OWNED_COMPOSED_PARTS.name());
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if let Some(clade) = &self.clade {
            clade.casters.set_inputs(self.clade_inputs(ctx));
        }
        let pool = |name: &'static str| self.io.pools.buffer(ctx, name);
        let (visible, counters) = match (
            ctx.try_buffer(self.io.visible),
            ctx.try_buffer(self.io.counters),
        ) {
            (Some(visible), Some(counters)) => (Some(visible), Some(counters)),
            _ => (None, None),
        };
        let inputs = (
            visible,
            counters,
            pool(STORED_INSTANCES_BUFFER),
            pool(STORED_CELLS_BUFFER),
            pool(STORED_TYPES_BUFFER),
            pool(STORED_TYPES_HANDLES.name()),
            pool(STORED_TYPE_GEOMETRY_BUFFER),
            pool(STORED_LAYER_FLAGS.name()),
            pool(STORED_LAYER_FLAG_HANDLES.name()),
            pool(OWNED_GEOMETRY.name()),
            pool(OWNED_GEOMETRY_SECTIONS.name()),
        );
        // No layer to draw: the cull's list is not current, so nothing is expanded from it.
        let visible_listed = self.io.pools.lists_layers(ctx);
        let (
            Some(visible),
            Some(counters),
            Some(instances),
            Some(cells),
            Some(types),
            Some(type_handles),
            Some(type_geometry),
            Some(layer_flags),
            Some(layer_flag_handles),
            Some(owned_geometry),
            Some(sections),
        ) = (if visible_listed {
            inputs
        } else {
            Default::default()
        })
        else {
            // Nothing to expand from: the run still reads this frame's rows, so they are emptied,
            // and the count with them (no row, nothing for the next frame to trim).
            let mut encoder = ctx.graphics_cmds();
            encoder.clear_buffer(&self.buffers.instances, 0, None);
            encoder.clear_buffer(&self.buffers.count, 0, None);
            self.last_origin = None;
            return Ok(());
        };
        let mut held = vec![
            visible,
            counters,
            instances,
            cells,
            types,
            type_handles,
            type_geometry,
            layer_flags,
            layer_flag_handles,
            owned_geometry,
            sections,
            ctx.camera.clone(),
        ];
        // The composed plants and placements, when the meshes publish them (stand-ins otherwise).
        let composed = pool(OWNED_COMPOSED.name()).zip(pool(OWNED_PLACEMENTS.name()));
        if let Some((rows, placements)) = &composed {
            held.push(rows.clone());
            held.push(placements.clone());
        }
        // The cull's near list, when it writes one.
        let near_list = ctx.try_buffer(self.io.near_list);
        if let Some(list) = &near_list {
            held.push(list.clone());
        }
        // The pyramid is the last frame's depth, relative to the last frame's origin: tested only
        // when this frame follows one this pass recorded at the same origin.
        let hiz = ctx.try_view(self.io.hiz);
        let hiz_valid = Self::tests_depth(
            self.live.get().clade_placement_depth_cull,
            hiz.is_some(),
            ctx.frame_num,
            self.last_origin,
            ctx.world_origin,
        );
        self.last_origin = Some(ctx.world_origin);
        let wind = self.sway.buffer();

        // The pools can be replaced when they grow: rebuilt only then.
        let stale = self.bind_group.as_ref().is_none_or(|bound| {
            bound.composed != composed.is_some()
                || bound.near_list != near_list.is_some()
                || bound.hiz != hiz
                || bound.wind != wind
                || bound.buffers.len() != held.len()
                || bound.buffers.iter().zip(&held).any(|(a, b)| a != b)
        });
        if stale {
            let after = 12 + if composed.is_some() { 2 } else { 0 };
            let group = self.buffers.bind_group(
                ctx.device,
                &self.bgl,
                &StoredVgInputs {
                    visible: &held[0],
                    counters: &held[1],
                    instances: &held[2],
                    cells: &held[3],
                    types: &held[4],
                    type_handles: &held[5],
                    type_geometry: &held[6],
                    layer_flags: &held[7],
                    layer_flag_handles: &held[8],
                    owned_geometry: &held[9],
                    sections: &held[10],
                    cameras: &held[11],
                    owned_composed: composed.as_ref().map(|_| &held[12]),
                    placements: composed.as_ref().map(|_| &held[13]),
                    hiz: hiz.as_ref(),
                    near_list: near_list.as_ref().map(|_| &held[after]),
                    wind: Some(&wind),
                },
            );
            self.bind_group = Some(Bound {
                buffers: held,
                composed: composed.is_some(),
                near_list: near_list.is_some(),
                hiz: hiz.clone(),
                wind: wind.clone(),
                group,
            });
        }
        // Written here, not in `prepare`: what the frame offers (the pyramid, the near list) is
        // known only now. Queue writes land before the frame's commands are submitted.
        let mut uniforms = self.buffers.uniforms_in(
            helio_foliage_api::VISIBLE_CAPACITY,
            crate::stored_pass::origin_of(ctx.world_origin),
        );
        uniforms.near_list = u32::from(near_list.is_some());
        uniforms.hiz_valid = u32::from(hiz_valid);
        uniforms.screen_height = ctx.height;
        uniforms.hiz_mip_count = hiz_mips(ctx.width, ctx.height);
        uniforms.limits[0] = ctx.height as f32;
        uniforms.sway = self.clock;
        ctx.queue
            .write_buffer(&self.buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let group = &self.bind_group.as_ref().expect("built above").group;
        let mut encoder = ctx.graphics_cmds();
        record_vg(&mut encoder, &self.stages, group, &self.buffers);
        // The totals, read back to grow the buffers.
        if self.readback.is_none() {
            let bytes = u64::from(READBACK_WORDS) * 4;
            let buffer = self.readbacks.get(ctx.device, bytes);
            encoder.copy_buffer_to_buffer(
                &self.buffers.work,
                u64::from(VG_W_INSTANCES) * 4,
                &buffer,
                0,
                bytes,
            );
            self.readback = Some((buffer, Arc::new(AtomicBool::new(false)), false));
        }
        Ok(())
    }
}

#[allow(dead_code, reason = "layout assertions of the rows the stages read")]
const _: () = {
    assert!(std::mem::size_of::<StoredVisible>() == 16);
    assert!(std::mem::size_of::<StoredCell>() == 32);
    assert!(std::mem::size_of::<StoredCounters>() == 32);
    assert!(WORKGROUP == 64);
    assert!(MAX_PLACEMENTS_PER_PLANT % WORKGROUP == 0);
    assert!(
        VG_W_COMPOSE_DISPATCH + 3 <= VG_W_TRIM_DISPATCH && VG_W_TRIM_DISPATCH + 3 <= VG_W_CULLED
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A `const NAME: u32 = <n>u;` of the shader.
    fn shader_word(name: &str) -> u32 {
        let declaration = format!("const {name}: u32 = ");
        let at = STORED_VG_SOURCE
            .find(&declaration)
            .unwrap_or_else(|| panic!("no const {name}"))
            + declaration.len();
        let digits: String = STORED_VG_SOURCE[at..]
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        digits
            .parse()
            .unwrap_or_else(|_| panic!("const {name} is not a number"))
    }

    #[test]
    fn capacities_grow_to_a_power_of_two_and_never_shrink() {
        assert_eq!(
            grown_capacities((MIN_INSTANCES, MIN_OBJECTS), 0, 0),
            (MIN_INSTANCES, MIN_OBJECTS)
        );
        assert_eq!(
            grown_capacities((MIN_INSTANCES, MIN_OBJECTS), 1025, 5000),
            (2048, 8192)
        );
        assert_eq!(grown_capacities((4096, 16384), 10, 10), (4096, 16384));
        assert_eq!(grown(MIN_JOBS, 5000, MIN_JOBS), 8192);
        assert_eq!(
            grown(MIN_JOBS, u32::MAX, MIN_JOBS),
            u32::MAX,
            "a count past the last power of two does not wrap"
        );
    }

    /// The buffers stop at the device's binding limit, however much is asked for.
    #[test]
    fn the_rows_stop_at_what_the_device_binds() {
        let limits = row_limits(128 << 20, 256 << 20);
        assert_eq!(limits.objects, ((128u64 << 20) / OBJECT_ROW_BYTES) as u32);
        assert!(u64::from(limits.objects) * OBJECT_ROW_BYTES <= 128 << 20);
        let (_, objects) = grown_capacities((MIN_INSTANCES, MIN_OBJECTS), 0, limits.objects + 1);
        assert!(
            objects > limits.objects,
            "the power of two alone passes the limit"
        );
        assert_eq!(row_limits(u64::MAX, u64::MAX).objects, u32::MAX);
        const { assert!(VG_W_INSTANCES + READBACK_WORDS <= WORK_WORDS) };
    }

    #[test]
    fn the_work_words_are_distinct_and_in_the_buffer() {
        let words = [
            VG_W_INSTANCES,
            VG_W_OBJECTS,
            VG_W_OVERFLOW,
            VG_W_LISTED,
            VG_W_JOBS,
            VG_W_CULLED,
            VG_W_PROXIES,
            VG_W_CUT,
        ];
        assert!(words.iter().all(|word| *word >= 4 && *word < WORK_WORDS));
        assert_eq!(
            words.len(),
            words
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
        );
        // No counter lies in a dispatch's three words.
        for dispatch in [VG_W_COMPOSE_DISPATCH, VG_W_TRIM_DISPATCH] {
            assert!(dispatch + 3 <= WORK_WORDS);
            assert!(words
                .iter()
                .all(|word| !(dispatch..dispatch + 3).contains(word)));
        }
    }

    /// The shader's words and its loop bound are the ones the pass names (`SHADER_LOOP_AUDIT.md`:
    /// a bound the shader and the CPU side share, under a test).
    #[test]
    fn the_shader_s_words_and_loop_bound_are_the_pass_s() {
        for (name, word) in [
            ("W_INSTANCES", VG_W_INSTANCES),
            ("W_OBJECTS", VG_W_OBJECTS),
            ("W_OVERFLOW", VG_W_OVERFLOW),
            ("W_LISTED", VG_W_LISTED),
            ("W_JOBS", VG_W_JOBS),
            ("W_COMPOSE_DISPATCH", VG_W_COMPOSE_DISPATCH),
            ("W_TRIM_DISPATCH", VG_W_TRIM_DISPATCH),
            ("W_CULLED", VG_W_CULLED),
            ("W_PROXIES", VG_W_PROXIES),
            ("W_CUT", VG_W_CUT),
            ("LANES", WORKGROUP),
            ("MAX_PLACEMENTS", MAX_PLACEMENTS_PER_PLANT),
        ] {
            assert_eq!(shader_word(name), word, "{name}");
        }
        // The run's count words this pass adds are inside the buffer, past the run's own.
        assert!(
            u64::from(shader_word("RUN_NEXT_TRIM")) < RUN_COUNT_WORDS
                && u64::from(shader_word("RUN_TRIM_END")) < RUN_COUNT_WORDS
        );
        assert!(
            shader_word("RUN_NEXT_TRIM") != 0
                && shader_word("RUN_TRIM_END") != 0
                && shader_word("RUN_NEXT_TRIM") != shader_word("RUN_TRIM_END")
        );
    }

    /// Placements are tested against the last frame's depth only where the setting asks, the frame has a
    /// pyramid, and it follows a frame recorded at the same origin. Off (the default) nothing is tested
    /// here, so no placement can arrive a frame late: the run's two-pass depth test decides.
    #[test]
    fn placements_are_tested_against_the_last_depth_only_where_the_setting_asks() {
        let here = glam::DVec3::new(1024.0, 0.0, 0.0);
        assert!(StoredVgPass::tests_depth(true, true, 7, Some(here), here));
        assert!(
            !StoredVgPass::tests_depth(false, true, 7, Some(here), here),
            "off by default: never tested"
        );
        assert!(
            !StoredVgPass::tests_depth(true, false, 7, Some(here), here),
            "no pyramid"
        );
        assert!(
            !StoredVgPass::tests_depth(true, true, 0, Some(here), here),
            "the first frame has no last depth"
        );
        assert!(
            !StoredVgPass::tests_depth(true, true, 7, Some(glam::DVec3::ZERO), here),
            "the origin stepped"
        );
        assert!(
            !StoredVgPass::tests_depth(true, true, 7, None, here),
            "the last frame was not recorded"
        );
        assert!(!crate::FoliageSettings::default().clade_placement_depth_cull);
    }

    /// The far field's bound: a proxy draws only where its error is under a pixel, and a placement
    /// is dropped for its size only under a pixel.
    #[test]
    fn the_size_limits_are_under_a_pixel() {
        assert!(PROXY_MAX_ERROR_PIXELS > 0.0 && PROXY_MAX_ERROR_PIXELS <= 1.0);
        assert!((0.0..=1.0).contains(&PLACEMENT_FLOOR_PIXELS));
        assert!(PLACEMENT_GROWTH_PIXELS >= 0.0);
    }

    #[test]
    fn the_pyramid_s_mips_follow_the_larger_side() {
        assert_eq!(hiz_mips(0, 0), 1);
        assert_eq!(hiz_mips(256, 128), 9);
        assert_eq!(hiz_mips(2560, 1440), 12);
    }

    /// A drop while the buffers grow is counted but no finding; drops that persist are one, and it
    /// goes when they stop.
    #[test]
    fn dropped_rows_are_counted_and_reported_only_when_they_persist() {
        let mut drops = Drops::default();
        drops.follow(7);
        assert_eq!((drops.last, drops.frames), (7, 1));
        assert!(drops.warning().is_none());
        drops.follow(0);
        assert_eq!((drops.last, drops.streak, drops.frames), (0, 0, 1));
        for _ in 0..DROPS_PERSIST {
            drops.follow(1);
        }
        assert!(drops.warning().is_some_and(|w| w.starts_with("WARNING:")));
        assert_eq!(drops.frames, 1 + u64::from(DROPS_PERSIST));
        drops.follow(0);
        assert!(drops.warning().is_none());
    }
}
