//! What every foliage draw shares ([`BladeDraw`]): `FoliagePlacePass`'s records
//! and the boxes expanded from them, bound and drawn the same way whether the
//! fragment fills the G-buffer or is lit at once.

use std::num::NonZeroU64;
use std::sync::Arc;

use helio_core::graph::ports::{Buffer, Port};
use helio_core::{PassContext, PortReads, PrepareContext};
use helio_pass_foliage_place::{FoliageQuality, GpuFoliageType, LazyBuffer};

use crate::{
    debug_lod_enabled, decide_frame, entry, layout_0, visible_region_offset, FoliageFrameDecision,
    FoliageGlobals, FoliageLodUniform, FoliageTables, BOX_BYTES, BOX_DRAW_OFFSET, BOX_STATE_BYTES,
    DRAW_INDIRECT_STRIDE, FLAG_DEBUG_LOD, LOD_COUNT, LOD_SEGMENTS, LOD_UNIFORM_STRIDE,
    LOD_VERTEX_COUNTS, MAX_FOLIAGE_BOXES, MAX_FOLIAGE_TYPES,
};

/// `//!use foliage_draw`: the vertex stage of every foliage draw and the surface of each
/// fragment.
pub(crate) const DRAW_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use foliage_draw", "../shaders/foliage_draw.wgsl");

/// `FoliagePlacePass`'s buffers as a draw and its box expansion read them.
#[derive(Clone)]
pub(crate) struct Producer {
    pub(crate) blade_arena: LazyBuffer,
    pub(crate) tile_table: Arc<wgpu::Buffer>,
    /// `GpuTileFrame[]`, each slot's frame (origin, axes, up) in render space.
    pub(crate) tile_frames: Arc<wgpu::Buffer>,
    /// The cull's visible list, or the occurrence list of what portals show.
    pub(crate) visible_blades: LazyBuffer,
    pub(crate) foliage_indirect: Arc<wgpu::Buffer>,
    pub(crate) bands: Arc<wgpu::Buffer>,
    pub(crate) interactors: Arc<wgpu::Buffer>,
    pub(crate) wind: Arc<wgpu::Buffer>,
}

/// What a level's foliage settings say of the draw.
#[derive(Clone, Copy, Debug)]
pub struct FoliageLook {
    /// Quality preset. Drives the ring radius and the LOD ladder scale, and must match
    /// what `FoliagePlacePass` was configured with — the two independently apply the
    /// same scale, and a mismatch shears the switch.
    pub quality: FoliageQuality,
    /// Times the quality's near LOD distances, as placement scales them.
    pub lod_distance_scale: f32,
    /// Width of the band (metres) the near tufts switch from L0 to L1 across, a tuft at a
    /// time ([`crate::lod_draws`]): wide enough that tufts change one by one, narrow enough
    /// that the doubled cull output inside it stays small.
    pub lod_fade_band: f32,
    /// Global multiplier on how far interactors (`FoliageInteractorRow` rows) press
    /// foliage over.
    pub interaction_strength: f32,
    /// The light a blade lets through from behind, a multiple of its colour (`FoliageSettings::blade_transmission`).
    pub blade_transmission: f32,
}

impl Default for FoliageLook {
    fn default() -> Self {
        Self {
            quality: FoliageQuality::default(),
            lod_distance_scale: 1.0,
            lod_fade_band: 4.0,
            interaction_strength: 1.0,
            blade_transmission: 1.0,
        }
    }
}

/// The records, buffers and bind groups (0 and 1) of one foliage draw.
pub(crate) struct BladeDraw {
    pub(crate) producer: Producer,
    pub(crate) globals_buf: Arc<wgpu::Buffer>,
    /// `FoliageBox[]` and the boxes' count and draw arguments (`BoxState`), shared
    /// with [`crate::FoliageBoxesPass`].
    pub(crate) boxes: LazyBuffer,
    pub(crate) box_state: Arc<wgpu::Buffer>,
    /// Valid only when the SceneDB columns have not been registered yet. Authored
    /// foliage never enters this placeholder; the bind group resolves the mirror's
    /// `foliage_types` buffer directly each frame.
    placeholder_type: wgpu::Buffer,
    lod_buf: wgpu::Buffer,
    lod_uniforms_written: bool,
    layout_0: wgpu::BindGroupLayout,
    layout_1: wgpu::BindGroupLayout,
    /// The camera and type table it is made of, and the group.
    group_0: Option<((wgpu::Buffer, wgpu::Buffer), wgpu::BindGroup)>,
    group_1: wgpu::BindGroup,
    /// Elements per `visible_blades` region. See [`visible_region_offset`].
    pub(crate) region_stride: u32,
    pub(crate) decision: FoliageFrameDecision,
    uploaded_generation: Option<u64>,
    /// Whether any type row has a density; see
    /// [`helio_pass_foliage_place::foliage_type_liveness`].
    type_liveness: helio_core::SceneBufferLiveness,
    pub(crate) look: FoliageLook,
}

impl BladeDraw {
    /// A draw of `producer`'s records, with boxes of its own.
    pub(crate) fn new(device: &wgpu::Device, producer: Producer) -> Self {
        // Made with the producer's buffers, the first frame the level has foliage.
        let boxes = LazyBuffer::new(
            "FoliageGBuffer/Boxes",
            MAX_FOLIAGE_BOXES * BOX_BYTES,
            wgpu::BufferUsages::STORAGE,
        );
        let box_state = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FoliageGBuffer/BoxState"),
            size: BOX_STATE_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let globals_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FoliageGBuffer/Globals"),
            size: std::mem::size_of::<FoliageGlobals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        Self::over(device, producer, globals_buf, boxes, box_state)
    }

    /// The same records and boxes for another pass: whichever of the two is in the frame
    /// draws what the one expansion made.
    pub(crate) fn again(&self, device: &wgpu::Device) -> Self {
        let mut draw = Self::over(
            device,
            self.producer.clone(),
            Arc::clone(&self.globals_buf),
            self.boxes.clone(),
            Arc::clone(&self.box_state),
        );
        draw.look = self.look;
        draw
    }

    fn over(
        device: &wgpu::Device,
        producer: Producer,
        globals_buf: Arc<wgpu::Buffer>,
        boxes: LazyBuffer,
        box_state: Arc<wgpu::Buffer>,
    ) -> Self {
        // Derived from the buffer the producer sized, so there is no third place for
        // the two sides to disagree. `max(1)` keeps a degenerate (test-sized) buffer
        // from producing a zero stride that silently aliases all four regions onto
        // region 0.
        let region_stride =
            ((producer.visible_blades.full_size() / (LOD_COUNT as u64 * 4)) as u32).max(1);
        let placeholder_type = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FoliageGBuffer/TypesPlaceholder"),
            size: std::mem::size_of::<GpuFoliageType>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lod_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("FoliageGBuffer/LodConstants"),
            size: (LOD_COUNT as u32 * LOD_UNIFORM_STRIDE) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("FoliageGBuffer BGL 1"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    // One buffer, four slots, one dynamic offset per draw.
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<FoliageLodUniform>() as u64
                    ),
                },
                count: None,
            }],
        });
        let group_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("FoliageGBuffer BG 1"),
            layout: &layout_1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &lod_buf,
                    offset: 0,
                    // One slot's worth, so `offset + size` stays inside the buffer at
                    // every dynamic offset including the last.
                    size: NonZeroU64::new(LOD_UNIFORM_STRIDE as u64),
                }),
            }],
        });
        Self {
            producer,
            globals_buf,
            boxes,
            box_state,
            placeholder_type,
            lod_buf,
            lod_uniforms_written: false,
            layout_0: layout_0(device, "FoliageGBuffer BGL 0", true),
            layout_1,
            group_0: None,
            group_1,
            region_stride,
            decision: decide_frame(None, None),
            uploaded_generation: None,
            type_liveness: helio_pass_foliage_place::foliage_type_liveness(),
            look: FoliageLook::default(),
        }
    }

    /// The layouts of groups 0 and 1.
    pub(crate) fn layouts(&self) -> [&wgpu::BindGroupLayout; 2] {
        [&self.layout_0, &self.layout_1]
    }

    /// Decides what the frame draws and writes its constants. Call from the pass's
    /// `prepare`.
    pub(crate) fn prepare(
        &mut self,
        ctx: &PrepareContext,
        types: Port<Buffer>,
        wind: Port<Buffer>,
    ) {
        let type_handle = ctx.rows(types);
        self.type_liveness
            .update(ctx.device, ctx.queue, type_handle.as_ref());
        let type_handle = type_handle.filter(|handle| self.type_liveness.maybe_live(handle));
        let tables = type_handle.as_ref().map(|handle| FoliageTables {
            type_count: (handle.buffer.size() / std::mem::size_of::<GpuFoliageType>() as u64)
                .min(MAX_FOLIAGE_TYPES as u64) as u32,
            generation: handle.epoch,
        });
        self.decision = decide_frame(tables, self.uploaded_generation);
        if !self.decision.enabled {
            // The zero-overhead path: not one buffer write. See `decide_frame`.
            return;
        }
        if ctx.rows(wind).is_none() {
            return;
        }
        self.uploaded_generation = tables.map(|t| t.generation);

        // ── Per-LOD constants (once) ──────────────────────────────────────────
        if !self.lod_uniforms_written {
            for (lod, uniform) in lod_uniforms(self.region_stride).iter().enumerate() {
                ctx.write_buffer(
                    &self.lod_buf,
                    lod as u64 * LOD_UNIFORM_STRIDE as u64,
                    bytemuck::bytes_of(uniform),
                );
            }
            self.lod_uniforms_written = true;
        }

        // ── Globals ───────────────────────────────────────────────────────────
        let look = &self.look;
        let globals = FoliageGlobals {
            screen_size: [ctx.width as f32, ctx.height as f32],
            frame: ctx.frame_num as u32,
            flags: if debug_lod_enabled() {
                FLAG_DEBUG_LOD
            } else {
                0
            },
            clock: [
                ctx.time,
                ctx.time - ctx.time_delta,
                look.blade_transmission.max(0.0),
                0.0,
            ],
            // Sanitised here so the shader does not have to repeat
            // `select_blade_lod`'s defensive branch on every vertex.
            lod_quality_scale: {
                let scale = look.quality.lod_distance_scale() * look.lod_distance_scale;
                if scale.is_finite() && scale > 0.0 {
                    scale
                } else {
                    1.0
                }
            },
            lod_fade_band: look.lod_fade_band.max(0.0),
            region_stride: self.region_stride,
            interaction_strength: look.interaction_strength.max(0.0),
        };
        ctx.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
    }

    /// Makes the frame's bind group. `false`: the frame draws no foliage, and records
    /// nothing (not four empty draws). Placement makes the records' buffers the first
    /// frame the level has foliage; until then there is nothing to draw either.
    pub(crate) fn bind(&mut self, ctx: &PassContext, types: Port<Buffer>) -> bool {
        if !self.decision.enabled {
            return false;
        }
        let (Some(blade_arena), Some(visible_blades)) = (
            self.producer.blade_arena.get(),
            self.producer.visible_blades.get(),
        ) else {
            return false;
        };
        // Rebuilt when the camera buffer or a SceneDB column reallocates. The producer's
        // buffers are made once and never replaced, so they are not part of the key.
        let types = ctx
            .rows(types)
            .map_or_else(|| self.placeholder_type.clone(), |handle| handle.buffer);
        let key = (ctx.camera.clone(), types);
        if self.group_0.as_ref().is_none_or(|(last, _)| *last != key) {
            log::debug!("Foliage: rebuilding bind group 0");
            let producer = &self.producer;
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("FoliageGBuffer BG 0"),
                layout: &self.layout_0,
                entries: &[
                    entry(0, &key.0),
                    entry(1, &self.globals_buf),
                    entry(2, &producer.wind),
                    entry(3, &key.1),
                    entry(4, blade_arena),
                    entry(5, &producer.tile_table),
                    entry(6, visible_blades),
                    entry(7, &producer.interactors),
                    entry(9, &producer.tile_frames),
                    entry(10, &producer.bands),
                    entry(11, self.boxes.allocate(ctx.device)),
                ],
            });
            self.group_0 = Some((key, group));
        }
        true
    }

    /// The four draws, one per LOD, and the boxes [`crate::FoliageBoxesPass`] expanded
    /// this frame. Call after [`Self::bind`].
    pub(crate) fn record(
        &self,
        pass: &mut helio_core::RenderCmds<'_>,
        blades: &wgpu::RenderPipeline,
        boxes: &wgpu::RenderPipeline,
    ) {
        let (_, group_0) = self.group_0.as_ref().expect("bound");
        pass.set_pipeline(blades);
        pass.set_bind_group(0, group_0, &[]);
        for lod in 0..self.decision.draw_count {
            pass.set_bind_group(1, &self.group_1, &[lod * LOD_UNIFORM_STRIDE]);
            pass.draw_indirect(
                &self.producer.foliage_indirect,
                lod as u64 * DRAW_INDIRECT_STRIDE,
            );
        }
        pass.set_pipeline(boxes);
        pass.set_bind_group(1, &self.group_1, &[0]);
        pass.draw_indirect(&self.box_state, BOX_DRAW_OFFSET);
    }
}

/// The per-LOD constants, in the order they are written into the LOD buffer.
///
/// Public so the LOD ladder's vertex counts can be asserted against
/// [`LOD_VERTEX_COUNTS`] without a GPU.
pub fn lod_uniforms(region_stride: u32) -> [FoliageLodUniform; LOD_COUNT] {
    std::array::from_fn(|lod| FoliageLodUniform {
        lod: lod as u32,
        segments: LOD_SEGMENTS[lod],
        vertex_count: LOD_VERTEX_COUNTS[lod],
        region_base: visible_region_offset(lod as u32, region_stride),
        width_scale: 1.0,
        height_scale: 1.0,
        is_card: (lod == 2) as u32,
        _pad: 0,
    })
}

/// A pipeline of a foliage draw: `vertex` and `fragment` of `module` into `targets`,
/// for `view`.
pub(crate) fn raster(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    [vertex, fragment]: [&str; 2],
    targets: &[Option<wgpu::ColorTargetState>],
    view: helio_core::ViewDescription,
) -> helio_core::shader::DeferredRender {
    helio_core::shader::create_render_pipeline_deferred(
        device,
        wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(vertex),
                compilation_options: Default::default(),
                // No vertex buffer. Every attribute is derived from `vertex_index` and
                // the packed instance record — see `geometry`.
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fragment),
                // The view's clip (`helio_frame_api::view`): compiled in
                // only where the view has one.
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[(
                        helio_frame_api::view::CLIP_CONSTANT,
                        if view.clipped { 1.0 } else { 0.0 },
                    )],
                    ..Default::default()
                },
                targets,
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                // The view's winding: `front_facing` (which side of a
                // blade lights) follows a mirrored view.
                front_face: view.front_face(),
                // No effect on a non-indexed draw, but on Vulkan a `Some` value sets
                // `primitiveRestartEnable`, and `None` is the correct state here.
                strip_index_format: None,
                // Blades are two-sided: a grass blade is a surface with no back. The
                // fragment shader flips the normal by `@builtin(front_facing)`.
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                // Grass is opaque geometry and must occlude what is behind it.
                depth_write_enabled: Some(true),
                depth_compare: Some(helio_core::depth::NEARER_EQUAL),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            // Single-sampled, like every other Helio raster pass.
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        },
    )
}
