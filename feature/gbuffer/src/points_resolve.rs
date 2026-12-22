//! The resolve of the stored foliage's far points: one full-screen draw into the G-buffer
//! (`shaders/points_resolve.wgsl`), after the compute stages of `StoredPointsPass` that found each pixel's
//! point. The G-buffer targets and the depth state are the impostor drawer's (copied, not shared).

use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_pass_foliage_place::{STORED_POINTS_DEPTH, STORED_POINTS_PIXELS};

/// The snippets `points_resolve.wgsl` is compiled with.
pub const POINTS_RESOLVE_SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    helio_frame_api::gbuffer::OUTPUT_SNIPPET,
    helio_frame_api::gbuffer::MOTION_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_mesh_api::IMPOSTOR_MEAN_SNIPPET,
];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResolveUniforms {
    screen: [u32; 2],
    _pad: [u32; 2],
}

pub struct StoredPointsResolvePass {
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::deferred::DeferredRender,
    uniforms: wgpu::Buffer,
    /// Whether far plants are drawn as points is read here each frame (`foliage.far_point_size`).
    live: helio_pass_foliage_place::StoredLive,
}

fn entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

impl StoredPointsResolvePass {
    pub fn new(device: &wgpu::Device, view: helio_core::view::ViewDescription) -> Self {
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Stored Points Resolve"),
            entries: &[
                entry(0, read),
                entry(1, wgpu::BufferBindingType::Uniform),
                entry(2, read),
                entry(3, read),
            ],
        });
        let module = helio_core::shader::module_with(
            device,
            "Stored Points Resolve",
            include_str!("../shaders/points_resolve.wgsl"),
            &POINTS_RESOLVE_SNIPPETS,
        );
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Stored Points Resolve"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let targets = helio_frame_api::gbuffer::color_targets();
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Stored Points Resolve"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_full"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState { front_face: view.front_face(), cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_points"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            },
        );
        Self {
            layout,
            pipeline,
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Stored Points Resolve Uniforms"),
                size: std::mem::size_of::<ResolveUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            live: helio_pass_foliage_place::StoredLive::default(),
        }
    }

    /// Reads the live settings from `live`: with no far points the pass leaves the frame, as
    /// `StoredPointsPass` does.
    pub fn with_live(mut self, live: helio_pass_foliage_place::StoredLive) -> Self {
        self.live = live;
        self
    }
}

impl RenderPass for StoredPointsResolvePass {
    fn name(&self) -> &'static str {
        "StoredFoliagePointsResolve"
    }

    /// A member while far plants are drawn as points.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        // As `StoredPointsPass`: with no layer drawn the pixel buffers are not written, so not read.
        self.live.get().point_pixels > 0.0
            && scene.scene_buffers().is_some_and(helio_pass_foliage_place::lists_layers)
    }

    fn declare_resources(&self, builder: &mut helio_core::graph::ResourceBuilder) {
        // The G-buffer opener's targets, loaded, and the compute stages' per-pixel buffers.
        builder.read(helio_frame_api::gbuffer::GROUP);
        builder.read(STORED_POINTS_DEPTH);
        builder.read(STORED_POINTS_PIXELS);
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        _depth: &'a wgpu::TextureView,
        _resources: &'a helio_core::ResourceRegistry<'a>,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        None
    }

    fn render_pass_descriptor_with_storage<'a>(
        &'a self,
        _target: &'a wgpu::TextureView,
        depth: &'a wgpu::TextureView,
        resources: &'a helio_core::ResourceRegistry<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let gbuffer = resources.read::<helio_core::ViewGroup<'_, 4>>(
            helio_core::ResourceKey::new(helio_frame_api::gbuffer::GROUP),
            "StoredPointsResolve",
        )?;
        let read = |name| resources.read(helio_core::ResourceKey::new(name), "StoredPointsResolve");
        let views = [
            gbuffer.views[0],
            gbuffer.views[1],
            gbuffer.views[2],
            gbuffer.views[3],
            read(helio_frame_api::gbuffer::SURFACE)?,
            read(helio_frame_api::gbuffer::SSS)?,
            read(helio_frame_api::gbuffer::EXTRA)?,
            read(helio_frame_api::gbuffer::VELOCITY)?,
        ];
        let attachments = views.map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })
        });
        Some(wgpu::RenderPassDescriptor {
            label: Some("StoredPointsResolve"),
            color_attachments: storage.retain_boxed_slice(Box::new(attachments)),
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        ctx.write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&ResolveUniforms { screen: [ctx.width, ctx.height], _pad: [0; 2] }),
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let (Some(depth), Some(pixels)) = (
            ctx.registry.buffer_binding(STORED_POINTS_DEPTH),
            ctx.registry.buffer_binding(STORED_POINTS_PIXELS),
        ) else {
            return Ok(());
        };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Stored Points Resolve BG"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ctx.camera.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: depth.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: pixels.as_entire_binding() },
            ],
        });
        let Some(mut pass) = ctx.render_cmds() else {
            return Ok(());
        };
        pass.set_pipeline(&*self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}
