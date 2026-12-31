//! Occlusion for the stored plants' impostors against this frame's depth (`foliage.stored_occlusion`):
//! the drawer draws the nearest depth bands, a pyramid is built from the depth
//! ([`STORED_LATE_HIZ`]), and this pass leaves out of the later bands every row that pyramid proves
//! hidden (`shaders/stored_late.wgsl`). The survivors are offered to the drawer's late node.
//!
//! Cost follows the rows of the later bands. The rows themselves are the expansion's and are not
//! rewritten, so kept rows (`foliage.stored_reuse_lists`) are tested again each frame against that
//! frame's depth.

use helio_core::graph::ports::{Buffer, Contract, Io, Layout, Opt, Port, PortDecl, Ports, Texture};
use helio_core::{PassIo, PortReads};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_foliage_api::{STORED_IMPOSTOR_ARGS, STORED_LAYER_ROWS};
use helio_mesh_api::{ImpostorInstanceSource, ImpostorSourceBuffers, IMPOSTOR_MAX_SLOTS};

use crate::stored_expand::StoredImpostorSource;
use crate::stored_hold::ListHold;

/// The graph texture the mid-frame pyramid is built into (`HiZBuildPass::mid_frame`).
pub const STORED_LATE_HIZ: Contract<Texture> = crate::depth_pyramid("foliage_stored_hiz");

/// The snippets `stored_late.wgsl` is compiled with.
pub const STORED_LATE_SNIPPETS: [helio_core::shader::ShaderSnippet; 2] = [
    helio_foliage_api::VISIBILITY_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_LATE_SOURCE: &str = include_str!("../shaders/stored_late.wgsl");

/// Workgroups a late draw is shared out over (`GROUPS` of the shader).
const LATE_GROUPS: u32 = 4;

/// Mirrors `LateUniforms` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct StoredLateUniforms {
    pub hiz_valid: u32,
    pub screen_height: u32,
    pub hiz_mip_count: u32,
    pub early_bands: u32,
    pub bands: u32,
    pub slot_count: u32,
    pub _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<StoredLateUniforms>() == 32);

/// The bands drawn before the pyramid is built, of `bands`: `percent` of them, at least one and
/// leaving at least one to test. 0 with fewer than two bands (nothing to split).
pub fn early_bands_of(bands: u32, percent: u32) -> u32 {
    if bands < 2 {
        return 0;
    }
    ((bands * percent + 50) / 100).clamp(1, bands - 1)
}

/// The bind group layout of `stored_late.wgsl`.
pub fn late_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let read = wgpu::BufferBindingType::Storage { read_only: true };
    let write = wgpu::BufferBindingType::Storage { read_only: false };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage Late BGL"),
        entries: &[
            buffer(0, read),
            buffer(1, wgpu::BufferBindingType::Uniform),
            buffer(2, read),
            buffer(3, read),
            buffer(4, read),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            buffer(6, write),
            buffer(7, write),
        ],
    })
}

/// The test's pipeline over `bgl`.
pub fn late_pipeline(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> wgpu::ComputePipeline {
    let module = helio_core::shader::module_with(
        device,
        "Stored Foliage Late Shader",
        STORED_LATE_SOURCE,
        &STORED_LATE_SNIPPETS,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Stored Foliage Late Layout"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cs_late"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("cs_late"),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// What the drawer's late node is offered.
#[derive(Default)]
pub struct StoredLateSource(Mutex<Option<ImpostorSourceBuffers>>);

impl StoredLateSource {
    fn set(&self, buffers: Option<ImpostorSourceBuffers>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = buffers;
    }
}

impl ImpostorInstanceSource for StoredLateSource {
    fn buffers(&self) -> Option<ImpostorSourceBuffers> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// The survivors' list and draws.
struct Out {
    args: wgpu::Buffer,
    visible: wgpu::Buffer,
}

/// The stored impostors' late occlusion pass.
pub struct StoredLatePass {
    decls: Vec<PortDecl>,
    io: LatePorts,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    out: Option<Out>,
    hold: ListHold,
    /// The expansion's offer: the rows and the whole draw list.
    rows: Arc<StoredImpostorSource>,
    source: Arc<StoredLateSource>,
}

/// The later bands' draws this pass leaves of the expansion's.
pub const STORED_LATE_ARGS: Contract<Buffer> = Contract::buffer(
    "foliage_stored_late_args",
    Layout {
        id: "helio.draw_indirect",
        stride: 16,
    },
);

/// What the pass reads and writes.
#[derive(Clone, Copy)]
pub struct LatePorts {
    /// Orders the pass after the expansion.
    #[expect(
        dead_code,
        reason = "declared so the graph orders the pass after its writer"
    )]
    args: Port<Buffer>,
    /// The owner's list of layers: none, nothing to draw.
    layers: Port<Buffer>,
    hiz: Opt<Texture>,
    late_args: Port<Buffer>,
}

impl Ports for LatePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            args: io.read("stored_impostor_args", STORED_IMPOSTOR_ARGS),
            layers: io.scene(STORED_LAYER_ROWS),
            hiz: io.maybe("late_hiz", STORED_LATE_HIZ),
            late_args: io.publish("stored_late_args", STORED_LATE_ARGS),
        }
    }
}

impl StoredLatePass {
    /// Tests the later bands of what `rows` (the expansion's source, split by
    /// `StoredImpostorSource::split_at`) holds.
    pub fn new(device: &wgpu::Device, rows: Arc<StoredImpostorSource>) -> Self {
        let bgl = late_layout(device);
        let (decls, io) = LatePorts::declared(Vec::new());
        Self {
            decls,
            io,
            pipeline: late_pipeline(device, &bgl),
            uniforms: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Stored Foliage Late Uniforms"),
                size: std::mem::size_of::<StoredLateUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bgl,
            out: None,
            hold: ListHold::default(),
            rows,
            source: Arc::default(),
        }
    }

    /// What the drawer's late node is offered.
    pub fn source(&self) -> Arc<StoredLateSource> {
        Arc::clone(&self.source)
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

impl RenderPass for StoredLatePass {
    fn name(&self) -> &'static str {
        "StoredFoliageLate"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        // Nothing to offer the drawer while the pass is out of the graph.
        self.source.set(None);
        self.out = None;
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(out) = self.out.as_ref() {
            ports.publish_buffer(self.io.late_args, &out.args);
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // Nothing is offered until this frame's lists are written.
        self.source.set(None);
        if !self.hold.follow(ctx.rows(self.io.layers).is_some()) {
            self.out = None;
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some(all) = self.rows.whole() else {
            return Ok(());
        };
        let early = self.rows.early_bands(all.bands);
        let Some(hiz) = ctx.try_view(self.io.hiz) else {
            return Ok(());
        };
        if early == 0 {
            return Ok(());
        }
        let stale = self.out.as_ref().is_none_or(|out| {
            out.args.size() != all.args.size() || out.visible.size() != all.visible.size()
        });
        if stale {
            let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            self.out = Some(Out {
                args: buffer(
                    "Stored Foliage Late Draws",
                    all.args.size(),
                    storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
                ),
                visible: buffer("Stored Foliage Late Visible", all.visible.size(), storage),
            });
        }
        let out = self.out.as_ref().expect("made above");
        let camera = ctx.camera;
        // Written here, not in `prepare`: the bands are known only once the expansion has run. Queue
        // writes land before the frame's commands are submitted.
        ctx.queue.write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&StoredLateUniforms {
                hiz_valid: 1,
                screen_height: ctx.height,
                hiz_mip_count: 12,
                early_bands: early,
                bands: all.bands,
                slot_count: IMPOSTOR_MAX_SLOTS,
                _pad: [0; 2],
            }),
        );
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Stored Foliage Late BG"),
            layout: &self.bgl,
            entries: &[
                entry(0, camera),
                entry(1, &self.uniforms),
                entry(2, &all.instances),
                entry(3, &all.visible),
                entry(4, &all.args),
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&hiz),
                },
                entry(6, &out.args),
                entry(7, &out.visible),
            ],
        });
        let mut encoder = ctx.graphics_cmds();
        encoder.clear_buffer(&out.args, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Stored Foliage Late Occlusion"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(IMPOSTOR_MAX_SLOTS, all.bands - early, LATE_GROUPS);
        }
        // The early bands' draws are empty here: the drawer's first node drew them.
        self.source.set(Some(ImpostorSourceBuffers {
            instances: all.instances.clone(),
            visible: out.visible.clone(),
            args: out.args.clone(),
            ..all
        }));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_early_bands_leave_something_to_test() {
        assert_eq!(early_bands_of(1, 50), 0);
        assert_eq!(early_bands_of(8, 50), 4);
        assert_eq!(early_bands_of(8, 0), 1);
        assert_eq!(early_bands_of(8, 100), 7);
        assert_eq!(early_bands_of(2, 90), 1);
    }
}
