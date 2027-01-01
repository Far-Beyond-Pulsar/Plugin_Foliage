//! Foliage lit as it is drawn ([`FoliageForwardPass`]): the G-buffer pass's
//! records, shapes and surfaces, in a forward frame.

use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports, Texture, Value};
use helio_core::shader::ShaderSnippet;
use helio_core::{
    Demands, DescriptorContext, PassContext, PortReads, PrepareContext, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::forward::{color_targets, ForwardTargets, OUTPUT_SNIPPET};
use helio_frame_api::gbuffer;
use helio_light_api::{ForwardLightPorts, ForwardLighting, FragmentRoom, FORWARD_LIGHT_GROUP};
use helio_mats::{MaterialBindingConfig, MaterialTable, SceneTextureGroup};

use crate::draw::{raster, BladeDraw, DRAW_SNIPPET};
use crate::FOLIAGE_BOXES;

/// The group of the scene's textures, which what other kinds paint on the
/// foliage reads.
const TEXTURE_GROUP: u32 = 2;

/// The ports of [`FoliageForwardPass`].
#[derive(Clone, Copy)]
pub(crate) struct ForwardDrawPorts {
    types: Port<Buffer>,
    wind: Port<Buffer>,
    targets: ForwardTargets,
    depth: Port<Texture>,
    light: ForwardLightPorts,
    textures: Opt<Value<MaterialTable>>,
}

impl Ports for ForwardDrawPorts {
    fn declare(io: &mut Io) -> Self {
        io.read("foliage_draws", helio_foliage_api::FOLIAGE_DRAWS);
        io.read("foliage_boxes", FOLIAGE_BOXES);
        Self {
            types: io.scene(helio_foliage_api::FOLIAGE_TYPES),
            wind: io.scene(helio_foliage_api::FOLIAGE_WIND),
            targets: ForwardTargets::declare(io),
            depth: io.draw("depth", gbuffer::DEPTH),
            light: ForwardLighting::declare(io),
            textures: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
        }
    }
}

/// The forward foliage program with the texture table `binding` describes, before
/// its snippets ([`forward_snippets`]).
pub fn forward_program(binding: MaterialBindingConfig) -> String {
    let source = [
        ForwardLighting::MARKERS,
        include_str!("../shaders/foliage_forward.wgsl"),
    ]
    .concat();
    SceneTextureGroup::program_with(binding, &source, TEXTURE_GROUP)
}

/// The snippets of [`forward_program`], lit by `light`
/// ([`ForwardLighting::program_snippets`]).
pub fn forward_snippets(light: Vec<ShaderSnippet>) -> Vec<ShaderSnippet> {
    let mut snippets = vec![
        DRAW_SNIPPET,
        helio_frame_api::wind::SNIPPET,
        helio_foliage_api::SWAY_SNIPPET,
        helio_foliage_api::PRESS_SNIPPET,
        helio_foliage_api::PRESSED_SNIPPET,
        helio_pass_foliage_place::COMMON_SNIPPET,
        helio_frame_api::sampling::HASH_SNIPPET,
        gbuffer::SURFACE_SNIPPET,
        OUTPUT_SNIPPET,
    ];
    snippets.extend(light);
    snippets
}

/// Draws the frame's foliage lit, into the scene colour, the motion and the depth.
///
/// There is no depth prepass: the depth test keeps the nearest blade, and a blade
/// drawn before one in front of it was lit for nothing. A chip that shades by tiles
/// removes hidden opaque fragments itself.
pub struct FoliageForwardPass {
    pipeline: helio_core::shader::DeferredRender,
    box_pipeline: helio_core::shader::DeferredRender,
    blades: BladeDraw,
    light: ForwardLighting,
    textures: SceneTextureGroup,
    decls: Vec<PortDecl>,
    io: ForwardDrawPorts,
}

impl FoliageForwardPass {
    /// What the fragment stage binds beside its light: the cameras and the scene's
    /// textures.
    pub fn fragment_room(device: &wgpu::Device) -> FragmentRoom {
        FragmentRoom {
            storage_buffers: 1 + SceneTextureGroup::STORAGE_BUFFERS,
            sampled_textures: SceneTextureGroup::sampled_textures(
                MaterialBindingConfig::for_device(device),
            ),
        }
    }

    /// A draw of `blades`, lit by `light` (made for [`Self::fragment_room`]).
    pub(crate) fn new(
        device: &wgpu::Device,
        blades: BladeDraw,
        light: ForwardLighting,
        surface_format: wgpu::TextureFormat,
        view: helio_core::ViewDescription,
    ) -> Self {
        let textures = SceneTextureGroup::new(device, wgpu::ShaderStages::FRAGMENT);
        let shader = helio_core::shader::module_with(
            device,
            "Foliage Forward",
            &forward_program(MaterialBindingConfig::for_device(device)),
            &forward_snippets(light.program_snippets()),
        );
        let [group_0, group_1] = blades.layouts();
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Foliage Forward PL"),
            bind_group_layouts: &[
                Some(group_0),
                Some(group_1),
                Some(textures.layout()),
                Some(light.layout()),
            ],
            immediate_size: 0,
        });
        let targets = color_targets(surface_format);
        let pipeline = |label: &str, vertex: &str| {
            let entries = [vertex, "fs_main"];
            raster(device, label, &layout, &shader, entries, &targets, view)
        };
        let (decls, io) = ForwardDrawPorts::declared(Vec::new());
        Self {
            pipeline: pipeline("Foliage Forward Pipeline", "vs_main"),
            box_pipeline: pipeline("Foliage Forward Box Pipeline", "vs_box"),
            blades,
            light,
            textures,
            decls,
            io,
        }
    }
}

impl RenderPass for FoliageForwardPass {
    fn name(&self) -> &'static str {
        "FoliageForward"
    }

    /// Without a foliage type there is no blade to draw, and no pass for it.
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        scene.holds_rows(helio_foliage_api::FOLIAGE_TYPES.name())
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new(self.io.targets.ports().map(|target| {
                Some(wgpu::RenderPassColorAttachment {
                    view: ctx.ports.view(target),
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: ctx.load_op(target, wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })));
        Some(wgpu::RenderPassDescriptor {
            label: Some("FoliageForward"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.ports.view(self.io.depth),
                depth_ops: Some(wgpu::Operations {
                    load: ctx.load_op(self.io.depth, helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn declare_frame_demands(&mut self, _ctx: &PrepareContext, demands: &mut Demands<'_>) {
        self.light.demand(&self.io.light, demands);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.light.prepare(ctx, &self.io.light);
        self.blades.prepare(ctx, self.io.types, self.io.wind);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.blades.bind(ctx, self.io.types) {
            return Ok(());
        }
        let table = ctx.try_value(self.io.textures);
        let textures = self
            .textures
            .bind(ctx.device, ctx.queue, table.as_deref())
            .clone();
        let light = self.light.bind_group(ctx, &self.io.light).clone();
        let Some(mut pass) = ctx.render_cmds() else {
            return Ok(());
        };
        pass.set_bind_group(TEXTURE_GROUP, &textures, &[]);
        pass.set_bind_group(FORWARD_LIGHT_GROUP, &light, &[]);
        self.blades
            .record(&mut pass, &self.pipeline, &self.box_pipeline);
        Ok(())
    }
}
