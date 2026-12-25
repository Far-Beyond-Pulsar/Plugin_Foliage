//! Far points: the stored plants the cull listed as too small to march (the end of the visible list,
//! `StoredCounters::points` of them), rasterised by compute without a row, a box or an atlas read, into
//! per-pixel buffers the gbuffer feature's resolve draws into the G-buffer (`shaders/stored_points.wgsl`
//! has the algorithm and where it comes from). They are drawn from their atlas's thumbs
//! (`helio_mesh_api::IMPOSTOR_THUMBS`, 16 x 16 texels a view); a plant whose atlas has none published draws nothing
//! here.

use crate::stored_pass::PoolPorts;
use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_core::{PassIo, PortReads};
use helio_foliage_api::{STORED_CELLS, STORED_INSTANCES, STORED_TYPES};
use helio_foliage_api::{
    STORED_CELLS_BUFFER, STORED_COUNTERS, STORED_INSTANCES_BUFFER, STORED_POINTS_DEPTH,
    STORED_POINTS_PIXELS, STORED_TYPES_BUFFER, STORED_TYPES_HANDLES, STORED_TYPE_ATLAS,
    STORED_VISIBLE, VISIBLE_CAPACITY,
};
use helio_mesh_api::{IMPOSTOR_MEAN, IMPOSTOR_READY, IMPOSTOR_THUMBS};

use crate::stored_pass::origin_of;

/// The snippets `stored_points.wgsl` is compiled with.
pub const STORED_POINTS_SNIPPETS: [helio_core::shader::ShaderSnippet; 7] = [
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
    helio_mesh_api::IMPOSTOR_MEAN_SNIPPET,
    helio_mesh_api::IMPOSTOR_VIEW_MAPPING_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_POINTS_SOURCE: &str = include_str!("../shaders/stored_points.wgsl");

const WORKGROUP: u32 = 64;
const DISPATCH_X: u32 = 65535;

/// Mirrors `PointUniforms` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct StoredPointsUniforms {
    pub screen: [u32; 2],
    pub capacity: u32,
    pub frame: u32,
    /// The frame's world origin, xyz (`origin_of`).
    pub origin: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredPointsUniforms>() == 32);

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

/// The bind group layout of `stored_points.wgsl`.
pub fn points_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let mut entries = vec![storage_entry(0, true)];
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    entries.extend((2..=10).map(|binding| storage_entry(binding, true)));
    entries.extend((11..=14).map(|binding| storage_entry(binding, false)));
    entries.push(storage_entry(15, true));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage Points BGL"),
        entries: &entries,
    })
}

/// The stages' pipelines.
pub struct StoredPointsStages {
    pub args: wgpu::ComputePipeline,
    pub depth: wgpu::ComputePipeline,
    pub ids: wgpu::ComputePipeline,
    pub pack: wgpu::ComputePipeline,
}

pub fn points_pipelines(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> StoredPointsStages {
    let module = helio_core::shader::module_with(
        device,
        "Stored Foliage Points Shader",
        STORED_POINTS_SOURCE,
        &STORED_POINTS_SNIPPETS,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Stored Foliage Points Layout"),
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
    StoredPointsStages {
        args: pipeline("cs_args"),
        depth: pipeline("cs_depth"),
        ids: pipeline("cs_ids"),
        pack: pipeline("cs_pack"),
    }
}

/// What the stages share: the frame's uniforms, the dispatch and the per-pixel buffers (sized to the target).
pub struct StoredPointsBuffers {
    pub uniforms: wgpu::Buffer,
    pub dispatch: wgpu::Buffer,
    pub dispatch_args: wgpu::Buffer,
    pub depth: wgpu::Buffer,
    pub ids: wgpu::Buffer,
    pub pixels: wgpu::Buffer,
    pub pixel_count: u32,
}

impl StoredPointsBuffers {
    pub fn new(device: &wgpu::Device, pixel_count: u32) -> Self {
        let pixel_count = pixel_count.max(1);
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            uniforms: buffer(
                "Stored Points Uniforms",
                std::mem::size_of::<StoredPointsUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            dispatch: buffer("Stored Points Dispatch", 16, storage),
            dispatch_args: buffer(
                "Stored Points Dispatch Args",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            depth: buffer("Stored Points Depth", u64::from(pixel_count) * 4, storage),
            ids: buffer("Stored Points Ids", u64::from(pixel_count) * 4, storage),
            pixels: buffer("Stored Points Pixels", u64::from(pixel_count) * 16, storage),
            pixel_count,
        }
    }
}

/// What the stages read: the cull's list and counters, the pools, the camera and the atlas tables.
pub struct StoredPointsInputs<'a> {
    pub camera: &'a wgpu::Buffer,
    pub visible: &'a wgpu::Buffer,
    pub counters: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub cells: &'a wgpu::Buffer,
    pub types: &'a wgpu::Buffer,
    pub type_handles: &'a wgpu::Buffer,
    pub type_atlas: &'a wgpu::Buffer,
    pub ready: &'a wgpu::Buffer,
    pub means: &'a wgpu::Buffer,
    pub thumbs: &'a wgpu::Buffer,
}

impl StoredPointsBuffers {
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        i: &StoredPointsInputs<'_>,
    ) -> wgpu::BindGroup {
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Stored Foliage Points BG"),
            layout,
            entries: &[
                entry(0, i.camera),
                entry(1, &self.uniforms),
                entry(2, i.visible),
                entry(3, i.counters),
                entry(4, i.instances),
                entry(5, i.cells),
                entry(6, i.types),
                entry(7, i.type_handles),
                entry(8, i.type_atlas),
                entry(9, i.ready),
                entry(10, i.means),
                entry(11, &self.depth),
                entry(12, &self.ids),
                entry(13, &self.pixels),
                entry(14, &self.dispatch),
                entry(15, i.thumbs),
            ],
        })
    }
}

/// Records the stages: clear, size the dispatch, depth, owner, pack.
pub fn record_points(
    encoder: &mut helio_core::CommandRecorder<'_>,
    stages: &StoredPointsStages,
    group: &wgpu::BindGroup,
    buffers: &StoredPointsBuffers,
) {
    encoder.clear_buffer(&buffers.depth, 0, None);
    encoder.clear_buffer(&buffers.ids, 0, None);
    encoder.clear_buffer(&buffers.dispatch, 0, None);
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Stored Foliage Points Args"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&stages.args);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&buffers.dispatch, 0, &buffers.dispatch_args, 0, 16);
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("Stored Foliage Points"),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, group, &[]);
    pass.set_pipeline(&stages.depth);
    pass.dispatch_workgroups_indirect(&buffers.dispatch_args, 0);
    pass.set_pipeline(&stages.ids);
    pass.dispatch_workgroups_indirect(&buffers.dispatch_args, 0);
    let groups = buffers.pixel_count.div_ceil(WORKGROUP);
    pass.set_pipeline(&stages.pack);
    pass.dispatch_workgroups(
        groups.min(DISPATCH_X),
        groups.div_ceil(DISPATCH_X).max(1),
        1,
    );
}

/// The pass: after the cull, before the G-buffer draws.
pub struct StoredPointsPass {
    decls: Vec<PortDecl>,
    io: PointsPorts,
    bgl: wgpu::BindGroupLayout,
    stages: StoredPointsStages,
    buffers: StoredPointsBuffers,
    bind_group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
    active: bool,
    /// Whether far plants are drawn as points is read here each frame (`foliage.far_point_size`).
    live: crate::StoredLive,
    /// The target size the buffers were made for.
    size: (u32, u32),
    uniforms: StoredPointsUniforms,
}

/// What the far points' raster reads and writes.
#[derive(Clone)]
pub struct PointsPorts {
    pools: PoolPorts,
    visible: Opt<Buffer>,
    counters: Opt<Buffer>,
    depth: Port<Buffer>,
    pixels: Port<Buffer>,
}

impl Ports for PointsPorts {
    fn declare(io: &mut Io) -> Self {
        let mut pools = PoolPorts::default();
        pools.add(io, STORED_INSTANCES);
        pools.add(io, STORED_CELLS);
        pools.add(io, STORED_TYPES);
        pools.add(io, STORED_TYPES_HANDLES);
        pools.add(io, STORED_TYPE_ATLAS);
        pools.add(io, IMPOSTOR_READY);
        pools.add(io, IMPOSTOR_MEAN);
        pools.add(io, IMPOSTOR_THUMBS);
        Self {
            pools,
            visible: io.maybe("stored_visible", STORED_VISIBLE),
            counters: io.maybe("stored_counters", STORED_COUNTERS),
            depth: io.publish("points_depth", STORED_POINTS_DEPTH),
            pixels: io.publish("points_pixels", STORED_POINTS_PIXELS),
        }
    }
}

impl StoredPointsPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let bgl = points_layout(device);
        let stages = points_pipelines(device, &bgl);
        let (decls, io) = PointsPorts::declared(Vec::new());
        Self {
            decls,
            io,
            bgl,
            stages,
            buffers: StoredPointsBuffers::new(device, 1),
            bind_group: None,
            active: false,
            live: crate::StoredLive::default(),
            size: (0, 0),
            uniforms: StoredPointsUniforms::zeroed(),
        }
    }

    /// Reads the live settings from `live`: with no far points (`foliage.far_point_size` 0) the pass
    /// leaves the frame and holds no per-pixel buffer.
    pub fn with_live(mut self, live: crate::StoredLive) -> Self {
        self.live = live;
        self
    }
}

impl RenderPass for StoredPointsPass {
    fn name(&self) -> &'static str {
        "StoredFoliagePoints"
    }

    /// A member while far plants are drawn as points.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        // With no layer drawn (all hidden) there is no list to rasterize, and nothing to clear for.
        self.live.get().point_size.0 > 0.0
            && scene
                .scene_buffers()
                .is_some_and(crate::stored_pass::lists_layers)
    }

    fn on_leave(&mut self, device: &wgpu::Device) {
        self.buffers = StoredPointsBuffers::new(device, 1);
        self.bind_group = None;
        self.size = (0, 0);
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.io.depth, &self.buffers.depth);
        ports.publish_buffer(self.io.pixels, &self.buffers.pixels);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.active = [
            STORED_INSTANCES_BUFFER,
            STORED_CELLS_BUFFER,
            STORED_TYPES_BUFFER,
            STORED_TYPES_HANDLES.name(),
            STORED_TYPE_ATLAS.name(),
            IMPOSTOR_READY.name(),
            IMPOSTOR_MEAN.name(),
            IMPOSTOR_THUMBS.name(),
        ]
        .iter()
        .all(|name| self.io.pools.handle(ctx, name).is_some());
        if !self.active {
            return Ok(());
        }
        // The per-pixel buffers follow the target.
        if self.size != (ctx.width, ctx.height) {
            self.size = (ctx.width, ctx.height);
            self.buffers =
                StoredPointsBuffers::new(ctx.device, ctx.width.saturating_mul(ctx.height));
            self.bind_group = None;
        }
        self.uniforms = StoredPointsUniforms {
            screen: [ctx.width, ctx.height],
            capacity: VISIBLE_CAPACITY,
            frame: ctx.frame_num as u32,
            origin: origin_of(ctx.world_origin),
        };
        ctx.write_buffer(
            &self.buffers.uniforms,
            0,
            bytemuck::bytes_of(&self.uniforms),
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.active {
            return Ok(());
        }
        let (Some(visible), Some(counters)) = (
            ctx.try_buffer(self.io.visible),
            ctx.try_buffer(self.io.counters),
        ) else {
            return Ok(());
        };
        let pool = |name: &'static str| self.io.pools.buffer(ctx, name);
        let (
            Some(instances),
            Some(cells),
            Some(types),
            Some(type_handles),
            Some(type_atlas),
            Some(ready),
            Some(means),
            Some(thumbs),
        ) = (
            pool(STORED_INSTANCES_BUFFER),
            pool(STORED_CELLS_BUFFER),
            pool(STORED_TYPES_BUFFER),
            pool(STORED_TYPES_HANDLES.name()),
            pool(STORED_TYPE_ATLAS.name()),
            pool(IMPOSTOR_READY.name()),
            pool(IMPOSTOR_MEAN.name()),
            pool(IMPOSTOR_THUMBS.name()),
        )
        else {
            return Ok(());
        };
        let held = vec![
            ctx.camera.clone(),
            visible.clone(),
            counters.clone(),
            instances,
            cells,
            types,
            type_handles,
            type_atlas,
            ready,
            means,
            thumbs,
        ];
        let stale = self
            .bind_group
            .as_ref()
            .is_none_or(|(buffers, _)| buffers.iter().zip(&held).any(|(a, b)| a != b));
        if stale {
            let group = self.buffers.bind_group(
                ctx.device,
                &self.bgl,
                &StoredPointsInputs {
                    camera: &held[0],
                    visible: &held[1],
                    counters: &held[2],
                    instances: &held[3],
                    cells: &held[4],
                    types: &held[5],
                    type_handles: &held[6],
                    type_atlas: &held[7],
                    ready: &held[8],
                    means: &held[9],
                    thumbs: &held[10],
                },
            );
            self.bind_group = Some((held, group));
        }
        let (_, group) = self.bind_group.as_ref().expect("built above");
        let mut encoder = ctx.graphics_cmds();
        record_points(&mut encoder, &self.stages, group, &self.buffers);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MAX_SPAN` bounds the raster's loops; it must not cut a plant. The widest point is the largest handover
    /// `foliage.far_point_size` allows, past the band the plants change hands over. Its frame reaches past
    /// that width by a box's corner at most (sqrt 2 across or up), and a rectangle that starts between two
    /// pixels touches one more. The handover is the width in the middle of the view: at its side a plant is wider
    /// by the square of its distance over its depth, 4 where the view is 120 degrees across.
    #[test]
    fn the_span_holds_the_widest_point() {
        let line = STORED_POINTS_SOURCE
            .lines()
            .find(|l| l.starts_with("const MAX_SPAN: i32 = "))
            .expect("the shader's bound");
        let span: f32 = line
            .trim_start_matches("const MAX_SPAN: i32 = ")
            .trim_end_matches(';')
            .parse()
            .expect("a number");
        let handover = crate::FOLIAGE
            .setting("far_point_size")
            .expect("the setting");
        // At most as many render pixels as display pixels: frames are never larger than the display.
        let helio_settings::Kind::Number { max, .. } = handover.kind else {
            panic!("a number of pixels");
        };
        let widest =
            max as f32 * (1.0 + crate::stored_pass::POINT_BAND) * std::f32::consts::SQRT_2 * 4.0
                + 1.0;
        assert!(
            span >= widest,
            "a point {widest} pixels wide is cut to {span}"
        );
    }
}
