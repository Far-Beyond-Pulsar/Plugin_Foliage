//! The selected stored plants in the editor's selection mask
//! (`helio_frame_api::Phase::SelectionMask`), for the selection outline.
//!
//! The layers' owner publishes which plants are selected and one indirect draw a type
//! (`helio_foliage_api::STORED_SELECTED`, `STORED_SELECTED_DRAWS`) only while a plant is
//! selected; the pass places each plant in its vertex stage as the drawers do
//! (`shaders/stored_selection.wgsl`). Its cost is the selected plants' triangles, and nothing with
//! none selected or outside the editor.

use crate::stored_pass::{origin_of, PoolPorts};
use crate::StoredSway;
use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{Io, Port, PortDecl, Ports, Texture};
use helio_core::graph::DescriptorContext;
use helio_core::PortReads;
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_foliage_api::{
    STORED_CELLS, STORED_CELLS_HANDLES, STORED_INSTANCES, STORED_INSTANCES_HANDLES,
    STORED_SELECTED, STORED_SELECTED_DRAWS, STORED_TYPES, STORED_TYPES_HANDLES,
};
use helio_frame_api::selection::{MASK_DEPTH, MASK_OWNER};
use helio_mesh_api::{DrawSlots, DRAW_SLOT_LAYOUT};

/// Bytes of one indirect draw (`DrawIndexedIndirectArgs`).
const DRAW_BYTES: u64 = 20;

/// The snippets `stored_selection.wgsl` is compiled with, besides the prelude.
pub const STORED_SELECTION_SNIPPETS: [helio_core::shader::ShaderSnippet; 6] = [
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_frame_api::wind::SNIPPET,
    helio_foliage_api::SWAY_SNIPPET,
    helio_foliage_api::STORED_SWAY_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_SELECTION_SOURCE: &str = include_str!("../shaders/stored_selection.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SelectionUniforms {
    origin: [f32; 4],
    sway: [f32; 4],
}

/// The selection mask drawer's ports.
#[derive(Clone)]
pub struct StoredSelectionPorts {
    pools: PoolPorts,
    vertices: Port<helio_core::graph::ports::Buffer>,
    indices: Port<helio_core::graph::ports::Buffer>,
    depth: Port<Texture>,
    owner: Port<Texture>,
}

impl Ports for StoredSelectionPorts {
    fn declare(io: &mut Io) -> Self {
        let mut pools = PoolPorts::default();
        pools.add(io, STORED_SELECTED);
        pools.add(io, STORED_SELECTED_DRAWS);
        pools.add(io, STORED_INSTANCES);
        pools.add(io, STORED_INSTANCES_HANDLES);
        pools.add(io, STORED_CELLS);
        pools.add(io, STORED_CELLS_HANDLES);
        pools.add(io, STORED_TYPES);
        pools.add(io, STORED_TYPES_HANDLES);
        Self {
            pools,
            vertices: io.scene(helio_mesh_api::MESH_VERTICES),
            indices: io.scene(helio_mesh_api::MESH_INDICES),
            depth: io.draw("selection_depth", MASK_DEPTH),
            owner: io.draw("selection_owner", MASK_OWNER),
        }
    }
}

/// Draws the selected plants' depth into the mask: a drawer of `Phase::SelectionMask`.
pub struct StoredSelectionPass {
    decls: Vec<PortDecl>,
    ports: StoredSelectionPorts,
    editor: bool,
    /// The wind the plants lean in, as their drawers take it.
    sway: StoredSway,
    uniforms: wgpu::Buffer,
    pipeline: helio_core::shader::DeferredRender,
    draw_slots: DrawSlots,
    bind: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
}

impl StoredSelectionPass {
    pub fn new(device: &wgpu::Device, sway: StoredSway) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Stored Foliage Selection Mask",
            STORED_SELECTION_SOURCE,
            &STORED_SELECTION_SNIPPETS,
        );
        let pipeline = helio_core::shader::create_render_pipeline_deferred(
            device,
            wgpu::RenderPipelineDescriptor {
                label: Some("Stored Foliage Selection Mask"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(wgpu::VertexBufferLayout {
                            array_stride: helio_mesh_api::PackedVertex::STRIDE,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &[helio_mesh_api::PackedVertex::POSITION],
                        }),
                        Some(DRAW_SLOT_LAYOUT),
                    ],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Uint,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    // The silhouette, whatever the winding.
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        );
        let (decls, ports) = StoredSelectionPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            editor: false,
            sway,
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Stored Foliage Selection Uniforms"),
                size: std::mem::size_of::<SelectionUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            pipeline,
            draw_slots: DrawSlots::default(),
            bind: None,
        }
    }
}

impl RenderPass for StoredSelectionPass {
    fn name(&self) -> &'static str {
        "StoredFoliageSelectionMask"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn set_editor_mode(&mut self, enabled: bool) {
        self.editor = enabled;
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        if self.editor {
            let uniforms = SelectionUniforms {
                origin: origin_of(ctx.world_origin),
                sway: self.sway.clock(ctx.time, ctx.time_delta),
            };
            ctx.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        }
        Ok(())
    }

    fn render_pass_descriptor<'a>(
        &'a self,
        ctx: &DescriptorContext<'a>,
        storage: &'a mut helio_core::RenderFrameStorage,
    ) -> Option<wgpu::RenderPassDescriptor<'a>> {
        if !self.editor {
            return None;
        }
        let color_attachments: &'a [Option<wgpu::RenderPassColorAttachment<'a>>] = storage
            .retain_boxed_slice(Box::new([Some(wgpu::RenderPassColorAttachment {
                view: ctx.ports.view(self.ports.owner),
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: ctx.load_op(self.ports.owner, wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })]));
        Some(wgpu::RenderPassDescriptor {
            label: Some("Stored Foliage Selection Mask"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.ports.view(self.ports.depth),
                depth_ops: Some(wgpu::Operations {
                    load: ctx.load_op(self.ports.depth, helio_core::depth::CLEAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.editor {
            return Ok(());
        }
        // Published only while a plant is selected.
        let pool = |name: &str| self.ports.pools.buffer(ctx, name);
        let names = [
            STORED_SELECTED.name(),
            STORED_INSTANCES.name(),
            STORED_INSTANCES_HANDLES.name(),
            STORED_CELLS.name(),
            STORED_CELLS_HANDLES.name(),
            STORED_TYPES.name(),
            STORED_TYPES_HANDLES.name(),
        ];
        let Some(mut bound) = names.into_iter().map(pool).collect::<Option<Vec<_>>>() else {
            return Ok(());
        };
        let Some(draws) = pool(STORED_SELECTED_DRAWS.name()) else {
            return Ok(());
        };
        let (Some(vertices), Some(indices)) =
            (ctx.rows(self.ports.vertices), ctx.rows(self.ports.indices))
        else {
            return Ok(());
        };
        // In binding order: the camera and the uniforms ahead of the pools, the wind after.
        bound.insert(0, ctx.camera.clone());
        bound.insert(1, self.uniforms.clone());
        bound.push(self.sway.buffer());
        if self
            .bind
            .as_ref()
            .is_none_or(|(cached, _)| *cached != bound)
        {
            let layout = self.pipeline.get_bind_group_layout(0);
            let entries: Vec<wgpu::BindGroupEntry<'_>> = bound
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Stored Foliage Selection Mask"),
                layout: &layout,
                entries: &entries,
            });
            self.bind = Some((bound, group));
        }
        // A row of the selected plants is 16 bytes.
        let rows = self
            .ports
            .pools
            .buffer(ctx, STORED_SELECTED.name())
            .map_or(1, |buffer| (buffer.size() / 16) as u32);
        let slots = self.draw_slots.buffer(&ctx.device, rows).clone();
        let count = draws.size() / DRAW_BYTES;
        let Some(mut pass) = ctx.render_cmds() else {
            return Ok(());
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind.as_ref().expect("bound above").1, &[]);
        pass.set_vertex_buffer(0, vertices.buffer.slice(..));
        pass.set_vertex_buffer(1, slots.slice(..));
        pass.set_index_buffer(indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
        for draw in 0..count {
            pass.draw_indexed_indirect(&draws, draw * DRAW_BYTES);
        }
        Ok(())
    }
}
