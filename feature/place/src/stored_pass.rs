//! The stored foliage cull: which plants of the level's stored layers are on screen.
//!
//! Two dispatches on the main encoder (so the depth pyramid is this frame's): the first tests a
//! layer's cells and lists the survivors, the second tests the plants of each surviving cell and
//! lists those, near or far by the impostor switch rule. Cost follows the cells in view and the
//! plants of those cells, never the file's plant count. The lists and counters are published
//! under [`STORED_VISIBLE`] and [`STORED_COUNTERS`] for the passes that draw them.
//! While nothing the list is made from changes (the camera, the pools, the settings) the list is
//! kept and nothing is dispatched (`foliage.stored_reuse_lists`, [`StoredListRevision`]).
//! A third, one lane, keeps the Clade budget: the next frame draws the farthest Clade plants past
//! it with the classic drawer ([`CLADE_WORDS`]). `shaders/stored_cull.wgsl` has the rest.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_foliage_api::{
    StoredCounters, StoredVisible, MAX_CELLS_PER_LAYER, MAX_LAYERS, STORED_CELLS_BUFFER, STORED_COUNTERS,
    STORED_INSTANCES_BUFFER, STORED_INSTANCES_HANDLES, STORED_CELLS_HANDLES, STORED_LAYER_FLAGS, STORED_LAYER_FLAG_HANDLES, STORED_LAYER_ROWS, STORED_TYPES_BUFFER,
    STORED_TYPES_HANDLES, STORED_TYPE_GEOMETRY_BUFFER, STORED_VISIBLE, VISIBLE_CAPACITY,
};
use helio_mesh_api::ImpostorSwitch;
use wgpu::util::DeviceExt;

const WORKGROUP: u32 = 64;
/// Surviving cells a frame holds (two layers at `MAX_CELLS_PER_LAYER`); a 15 km forest has about 13 500 cells.
pub const CELL_CAPACITY: u32 = 65536;

/// The snippets `stored_cull.wgsl` is compiled with.
pub const STORED_CULL_SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_foliage_api::VISIBILITY_SNIPPET,
    helio_mesh_api::REPRESENTATION_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
    helio_mesh_api::OWNED_GEOMETRY_SNIPPET,
    helio_foliage_api::STORED_GEOMETRY_SNIPPET,
    helio_mesh_api::OWNED_COMPOSED_SNIPPET,
];

/// The half width of the band over which plants change hands between the points and the impostors, as a
/// fraction of the handover size (the reference's +-25%).
pub const POINT_BAND: f32 = 0.25;

/// Mirrors `StoredCullUniforms` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct StoredCullUniforms {
    pub layer_count: u32,
    pub screen_width: u32,
    pub screen_height: u32,
    pub hiz_mip_count: u32,
    pub hiz_valid: u32,
    pub visible_capacity: u32,
    pub cell_capacity: u32,
    /// 1: test against the last frame's depth pyramid (`foliage.stored_occlusion`).
    pub occlusion: u32,
    pub view_height: f32,
    pub switch_pixels: f32,
    pub dissolve_band: f32,
    pub draw_distance: f32,
    /// The frame's world origin, xyz (`ctx.world_origin`); w: 1 while the virtual-geometry run's
    /// pipelines are still compiling (every plant it would draw goes to the classic drawer).
    pub origin: [f32; 4],
    /// x: handover pixels of the far points (0: none), y: the band's half width, z: thinning by size
    /// pixels (0: off), w: the Clade budget in placements (0: no limit).
    pub points: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredCullUniforms>() == 80);

/// Words of the Clade budget buffer (`clade` of `stored_cull.wgsl`): placements by depth bin
/// (`STORED_DEPTH_BINS`), then the last bin kept, the placements asked for and kept.
pub const CLADE_WORDS: u32 = 68;
/// Word of the budget buffer holding the last depth bin drawn as placements.
pub const CLADE_LAST_BIN: u32 = 64;
/// Words holding the placements asked for and kept, the last frame.
pub const CLADE_ASKED: u32 = 65;
pub const CLADE_KEPT: u32 = 66;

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

/// Dispatches of the same inputs before the list is kept: the Clade budget a list is cut by is the
/// one before's counts, so the second is the first that is right.
const SETTLE: u32 = 2;

/// Whether the content of the named pools changed: a signature of their allocations and contents.
pub(crate) fn pools_signature(buffers: &helio_core::SceneBufferProjection, names: &[&'static str]) -> u64 {
    names.iter().fold(0u64, |sum, name| {
        let part = buffers.get(key(name)).map_or(u64::MAX, |handle| {
            handle.epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ handle.content_generation.rotate_left(29)
        });
        (sum ^ part).wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(31)
    })
}

/// Everything a list depends on besides the buffers bound: with the same, the same list.
#[derive(Clone, PartialEq)]
struct ListKey {
    /// The host's camera generation (jitter is not a change).
    camera_generation: u64,
    /// The camera itself, without the elements the jitter moves (the projection's translation).
    camera: [f32; 34],
    pools: u64,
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

/// The bytes of the uniforms that decide the list (the pyramid's validity does not, with occlusion off).
fn key_bytes(uniforms: StoredCullUniforms) -> [u8; std::mem::size_of::<StoredCullUniforms>()] {
    let mut bytes = [0; std::mem::size_of::<StoredCullUniforms>()];
    bytes.copy_from_slice(bytemuck::bytes_of(&StoredCullUniforms { hiz_valid: 0, ..uniforms }));
    bytes
}

/// The stored foliage cull pass.
pub struct StoredCullPass {
    cell_pipeline: wgpu::ComputePipeline,
    instance_pipeline: wgpu::ComputePipeline,
    clade_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    cell_list: wgpu::Buffer,
    cell_args: wgpu::Buffer,
    /// `cell_args`' dispatch words, copied between the stages: a buffer the second stage writes as
    /// storage cannot also be its indirect arguments in the same dispatch.
    cell_dispatch: wgpu::Buffer,
    counters: wgpu::Buffer,
    visible: wgpu::Buffer,
    /// The Clade budget's words ([`CLADE_WORDS`]), kept across frames.
    clade: wgpu::Buffer,
    placeholder_pool: wgpu::Buffer,
    placeholder_hiz: wgpu::TextureView,
    placeholder_hiz_sampler: wgpu::Sampler,
    /// The bind group, with the buffers and the pyramid view it binds.
    bind_group: Option<(Vec<wgpu::Buffer>, wgpu::TextureView, wgpu::BindGroup)>,
    /// Keep the list while nothing it is made from changes (`foliage.stored_reuse_lists`).
    pub reuse: bool,
    revision: StoredListRevision,
    /// This frame's inputs, and the last dispatched ones with how many times in a row.
    frame_key: Option<ListKey>,
    listed_key: Option<ListKey>,
    settled: u32,
    /// When plants are listed near or far.
    pub switch: ImpostorSwitch,
    /// Metres past which no plant is listed; 0: no limit.
    pub draw_distance: f32,
    /// Test cells and plants against the last frame's depth pyramid (`foliage.stored_occlusion`).
    pub occlusion: bool,
    /// Thin far plants narrower than this many pixels in the cull, 0: off (`foliage.stored_thin_pixels`).
    pub thin_pixels: f32,
    /// The handover size in pixels under which a far plant is drawn as a point, 0: none
    /// (`foliage.far_point_pixels`).
    pub point_pixels: f32,
    /// Placements of Clade plants drawn a frame, nearest plants first; the farthest past it draw
    /// with the classic drawer (`foliage.clade_max_placements`, 0: no limit).
    pub clade_budget: u32,
    /// The stored plants' virtual-geometry run: until its pipelines landed
    /// (`VgRunGate::pipelines_ready`), every plant it would draw goes to the
    /// classic drawer instead, as one past the Clade budget does.
    pub vg_gate: Option<helio_mesh_api::VgRunGate>,
    pub layer_count: u32,
    active: bool,
}

fn key(name: &'static str) -> helio_core::BufferKey {
    helio_core::BufferKey::of(name)
}

fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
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

/// The two stages' compute pipelines.
pub struct StoredCullStages {
    pub cells: wgpu::ComputePipeline,
    pub instances: wgpu::ComputePipeline,
    pub clade: wgpu::ComputePipeline,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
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
        cells: pipeline("Stored Foliage Cells", "cs_cells"),
        instances: pipeline("Stored Foliage Instances", "cs_instances"),
        clade: pipeline("Stored Foliage Clade Budget", "cs_clade"),
    }
}

impl StoredCullPass {
    /// With the occlusion test on or off.
    pub fn with_occlusion(mut self, on: bool) -> Self {
        self.occlusion = on;
        self
    }

    /// Plants under `pixels` of width are drawn as far points (`StoredPointsPass`); 0: none.
    pub fn with_point_pixels(mut self, pixels: f32) -> Self {
        self.point_pixels = pixels.max(0.0);
        self
    }

    /// Clade plants draw at most `placements` placements a frame, nearest first; 0: no limit.
    pub fn with_clade_budget(mut self, placements: u32) -> Self {
        self.clade_budget = placements;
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

    /// The virtual-geometry run that draws this cull's near plants: plants go
    /// to the classic drawer while its pipelines are still compiling.
    pub fn with_vg_gate(mut self, gate: helio_mesh_api::VgRunGate) -> Self {
        self.vg_gate = Some(gate);
        self
    }

    /// Thin far plants narrower than `pixels` in the cull, by a stable rank (`stored_expand` widens the survivors).
    pub fn with_thin_pixels(mut self, pixels: f32) -> Self {
        self.thin_pixels = pixels.max(0.0);
        self
    }

    pub fn new(device: &wgpu::Device, switch: ImpostorSwitch, draw_distance: f32) -> Self {
        let bgl = cull_layout(device);
        let stages = cull_pipelines(device, &bgl);
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let placeholder_hiz = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Stored Foliage Placeholder HiZ"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                // The layout samples it filtered; R32Float is not filterable (wgpu rejects the bind group).
                format: wgpu::TextureFormat::R16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            cell_pipeline: stages.cells,
            instance_pipeline: stages.instances,
            clade_pipeline: stages.clade,
            bgl,
            uniforms: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Stored Foliage Cull Uniforms"),
                contents: bytemuck::bytes_of(&StoredCullUniforms::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            cell_list: buffer("Stored Foliage Cell List", CELL_CAPACITY as u64 * 8, storage),
            cell_args: buffer("Stored Foliage Cell Args", 16, storage | wgpu::BufferUsages::COPY_SRC),
            cell_dispatch: buffer(
                "Stored Foliage Cell Dispatch",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            counters: buffer(
                "Stored Foliage Counters",
                std::mem::size_of::<StoredCounters>() as u64,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            visible: buffer(
                "Stored Foliage Visible",
                VISIBLE_CAPACITY as u64 * std::mem::size_of::<StoredVisible>() as u64,
                storage,
            ),
            clade: buffer("Stored Foliage Clade Budget", u64::from(CLADE_WORDS) * 4, storage | wgpu::BufferUsages::COPY_SRC),
            placeholder_pool: buffer("Stored Foliage Placeholder Pool", 64, storage),
            placeholder_hiz,
            placeholder_hiz_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Stored Foliage Placeholder HiZ Sampler"),
                ..Default::default()
            }),
            bind_group: None,
            reuse: false,
            revision: StoredListRevision::default(),
            frame_key: None,
            listed_key: None,
            settled: 0,
            switch,
            draw_distance,
            occlusion: false,
            thin_pixels: 0.0,
            point_pixels: 0.0,
            clade_budget: 0,
            vg_gate: None,
            layer_count: 0,
            active: false,
        }
    }
}

impl RenderPass for StoredCullPass {
    fn name(&self) -> &'static str {
        "StoredFoliageCull"
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            STORED_INSTANCES_BUFFER,
            STORED_INSTANCES_HANDLES,
            STORED_CELLS_BUFFER,
            STORED_CELLS_HANDLES,
            STORED_TYPES_BUFFER,
            STORED_TYPES_HANDLES,
            STORED_LAYER_FLAGS,
            STORED_LAYER_FLAG_HANDLES,
            STORED_TYPE_GEOMETRY_BUFFER,
            STORED_LAYER_ROWS.name(),
            helio_mesh_api::OWNED_GEOMETRY.name(),
            helio_mesh_api::OWNED_COMPOSED.name(),
        ];
        LIST
    }

    fn reads(&self) -> &'static [&'static str] {
        &[helio_frame_api::depth::HIZ]
    }

    fn writes(&self) -> &'static [&'static str] {
        &[STORED_VISIBLE, STORED_COUNTERS]
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        frame.write_buffer_binding(STORED_VISIBLE, &self.visible, "StoredFoliageCull");
        frame.write_buffer_binding(STORED_COUNTERS, &self.counters, "StoredFoliageCull");
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // The layers to visit are listed by their owner (`foliage_stored_layer_rows`: the count, then
        // the rows, a layer's row being its entity's index into the pools' handle tables, which the
        // number of entities in the level bounds, not the number of layers). The workgroup rows
        // dispatched are what the list has room for; the shader reads its count. No list, or no
        // instances pool yet: nothing to cull.
        let rows = ctx
            .scene_buffers
            .get(key(STORED_LAYER_ROWS.name()))
            .map_or(0, |handle| (handle.buffer.size() / 4).saturating_sub(1) as u32);
        self.layer_count = rows.min(MAX_LAYERS);
        self.active = self.layer_count > 0
            && ctx.scene_buffers.get(key(STORED_INSTANCES_BUFFER)).is_some()
            && ctx.scene_buffers.get(key(STORED_CELLS_BUFFER)).is_some()
            && ctx.scene_buffers.get(key(STORED_TYPES_BUFFER)).is_some();
        if !self.active {
            self.listed_key = None;
            return Ok(());
        }
        let max_dim = ctx.width.max(ctx.height).max(1);
        let hiz_valid =
            (ctx.frame_num > 0 && ctx.registry.contains(helio_frame_api::depth::HIZ)) as u32;
        let uniforms = StoredCullUniforms {
            layer_count: self.layer_count,
            screen_width: ctx.width,
            screen_height: ctx.height,
            hiz_mip_count: (u32::BITS - max_dim.leading_zeros()).max(1),
            hiz_valid,
            visible_capacity: VISIBLE_CAPACITY,
            cell_capacity: CELL_CAPACITY,
            occlusion: u32::from(self.occlusion),
            view_height: ctx.height as f32,
            switch_pixels: self.switch.pixels,
            dissolve_band: self.switch.dissolve_band,
            draw_distance: self.draw_distance,
            origin: {
                // w: 1 while the virtual-geometry run cannot draw yet.
                let mut origin = origin_of(ctx.world_origin);
                let compiling = self.vg_gate.as_ref().is_some_and(|gate| !gate.pipelines_ready());
                origin[3] = if compiling { 1.0 } else { 0.0 };
                origin
            },
            points: [
                // Points need the meshes' mean look of each atlas: without it nothing would draw them.
                if ctx.scene_buffers.get(key(helio_mesh_api::IMPOSTOR_MEAN.name())).is_some() {
                    self.point_pixels
                } else {
                    0.0
                },
                POINT_BAND,
                self.thin_pixels,
                self.clade_budget as f32,
            ],
        };
        ctx.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        // The pyramid changes every frame: with the occlusion test on, the list is made every frame.
        self.frame_key = (self.reuse && !self.occlusion).then(|| ListKey {
            camera_generation: ctx.camera_generation,
            camera: steady_camera(ctx.camera_data),
            pools: pools_signature(ctx.scene_buffers, self.scene_buffers()),
            uniforms: key_bytes(uniforms),
        });
        // The second stage's dispatch: x is raised by the first stage, y and z stay 1.
        ctx.write_buffer(&self.cell_args, 0, bytemuck::cast_slice(&[0u32, 1, 1, 0]));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.active {
            return Ok(());
        }
        let pool = |name: &'static str| {
            ctx.scene_buffers
                .get(key(name))
                .map(|handle| handle.buffer.clone())
                .unwrap_or_else(|| self.placeholder_pool.clone())
        };
        let buffers = vec![
            ctx.camera.clone(),
            pool(STORED_INSTANCES_BUFFER),
            pool(STORED_INSTANCES_HANDLES),
            pool(STORED_CELLS_BUFFER),
            pool(STORED_CELLS_HANDLES),
            pool(STORED_TYPES_BUFFER),
            pool(STORED_TYPES_HANDLES),
            pool(STORED_LAYER_FLAGS),
            pool(STORED_LAYER_FLAG_HANDLES),
            pool(STORED_TYPE_GEOMETRY_BUFFER),
            pool(helio_mesh_api::OWNED_GEOMETRY.name()),
            pool(STORED_LAYER_ROWS.name()),
            pool(helio_mesh_api::OWNED_COMPOSED.name()),
        ];
        let hiz_view = ctx
            .resource_pool
            .get_view_2d(helio_frame_api::depth::HIZ)
            .unwrap_or(&self.placeholder_hiz);
        let hiz_sampler = ctx
            .registry
            .get(helio_core::ResourceKey::new(helio_frame_api::depth::HIZ_SAMPLER))
            .unwrap_or(&self.placeholder_hiz_sampler);
        // The pools can be replaced when they grow, and the Hi-Z view when the target resizes:
        // rebuilt only then (the pyramid's views are stable between).
        let stale = self.bind_group.as_ref().is_none_or(|(held, view, _)| {
            view != hiz_view || held.len() != buffers.len() || held.iter().zip(&buffers).any(|(a, b)| a != b)
        });
        if stale {
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Stored Foliage Cull BG"),
                layout: &self.bgl,
                entries: &[
                    entry(0, buffers[0].as_entire_binding()),
                    entry(1, self.uniforms.as_entire_binding()),
                    entry(2, buffers[1].as_entire_binding()),
                    entry(3, buffers[2].as_entire_binding()),
                    entry(4, buffers[3].as_entire_binding()),
                    entry(5, buffers[4].as_entire_binding()),
                    entry(6, buffers[5].as_entire_binding()),
                    entry(7, buffers[6].as_entire_binding()),
                    entry(8, wgpu::BindingResource::TextureView(hiz_view)),
                    entry(9, wgpu::BindingResource::Sampler(hiz_sampler)),
                    entry(10, self.cell_list.as_entire_binding()),
                    entry(11, self.cell_args.as_entire_binding()),
                    entry(12, self.counters.as_entire_binding()),
                    entry(13, self.visible.as_entire_binding()),
                    entry(14, buffers[7].as_entire_binding()),
                    entry(15, buffers[8].as_entire_binding()),
                    entry(16, buffers[9].as_entire_binding()),
                    entry(17, buffers[10].as_entire_binding()),
                    entry(18, buffers[11].as_entire_binding()),
                    entry(19, buffers[12].as_entire_binding()),
                    entry(20, self.clade.as_entire_binding()),
                ],
            });
            self.bind_group = Some((buffers, hiz_view.clone(), group));
            self.listed_key = None;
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
        let (_, _, group) = self.bind_group.as_ref().expect("built above");

        // The graphics encoder, not the compute stream: that one is submitted first, and the
        // pyramid it would test against is the previous frame's.
        let mut encoder = ctx.graphics_cmds();
        encoder.clear_buffer(&self.counters, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Stored Foliage Cells"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cell_pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(MAX_CELLS_PER_LAYER.div_ceil(WORKGROUP), self.layer_count, 1);
        }
        encoder.copy_buffer_to_buffer(&self.cell_args, 0, &self.cell_dispatch, 0, 16);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Stored Foliage Instances"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.instance_pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups_indirect(&self.cell_dispatch, 0);
        }
        if self.clade_budget > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Stored Foliage Clade Budget"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clade_pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        Ok(())
    }
}

/// A frame's world origin as the stored shaders take it. The origin is a multiple of
/// `WORLD_ORIGIN_CELL` (1024 m), so it is exact in f32 well past planet radii.
pub fn origin_of(origin: glam::DVec3) -> [f32; 4] {
    let o = origin.as_vec3();
    [o.x, o.y, o.z, 0.0]
}
