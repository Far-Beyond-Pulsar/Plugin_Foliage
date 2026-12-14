//! Stored foliage drawn near the camera with virtual geometry: the pass that turns the cull's near
//! list into the instances the meshes' virtual-geometry run draws ([`helio_mesh_api::VgRun::FOLIAGE`]).
//!
//! A stored plant has no entity, so the scene's virtual-geometry instances never hold it. This pass
//! reads the plants [`crate::StoredCullPass`] listed with the near class, looks up each type's
//! geometry in the meshes' rows (`helio_mesh_api::OWNED_GEOMETRY`: the asset's slot, its sections'
//! object row templates), and writes per plant a [`helio_mesh_api::GpuVgInstance`] and an object row
//! a section, placed where the plant stands. The run culls, rasterises and shades them like any
//! instances, against the depth the drawers before it left. `shaders/stored_vg.wgsl` has the stages.
//!
//! Virtual geometry is opt-in per layer (`StoredFoliageComponent::virtual_geometry`): the cull lists a
//! plant near only for a layer that asked and a type whose asset is resident. This pass is a graph
//! member, and the run's gate open, only while some layer's flag is set (`holds_rows` of the flags'
//! column: every word zero is dead rows), so with no layer asking nothing of it is scheduled.
//!
//! Cost follows the plants the cull listed near, never the file. The instance and object buffers
//! grow from the totals the GPU counted (read back a frame or two later); a frame that asks for
//! more than they hold draws the plants that fit and counts the rest ([`VG_W_OVERFLOW`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ResourceBuilder;
use helio_core::{PassContext, PrepareContext, RenderPass, ResourceKey, Result as HelioResult};
use helio_foliage_api::{
    StoredCell, StoredCounters, StoredVisible, STORED_CELLS_BUFFER, STORED_COUNTERS, STORED_INSTANCES_BUFFER,
    STORED_LAYER_FLAGS, STORED_LAYER_FLAG_HANDLES, STORED_TYPES_BUFFER, STORED_TYPES_HANDLES, STORED_TYPE_GEOMETRY_BUFFER, STORED_VISIBLE,
};
use helio_mesh_api::{
    GpuVgInstance, OwnedComposedRow, OwnedPlacement, StaticObjectRow, VgRun, VgRunGate, OWNED_COMPOSED, OWNED_COMPOSED_PARTS,
    OWNED_GEOMETRY, OWNED_GEOMETRY_SECTIONS, OWNED_PLACEMENTS,
};

/// The snippets `stored_vg.wgsl` is compiled with.
pub const STORED_VG_SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_foliage_api::STORED_GEOMETRY_SNIPPET,
    helio_mesh_api::OWNED_GEOMETRY_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
    helio_mesh_api::OBJECT_ROW_SNIPPET,
    helio_mesh_api::VG_FORMAT_SNIPPET,
    helio_mesh_api::OWNED_COMPOSED_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_VG_SOURCE: &str = include_str!("../shaders/stored_vg.wgsl");

const WORKGROUP: u32 = 64;
/// Word of the work buffer counting the instances asked for, dropped or not (`VG_W_INSTANCES`).
pub const VG_W_INSTANCES: u32 = 4;
/// Word counting the object rows asked for (`VG_W_OBJECTS`).
pub const VG_W_OBJECTS: u32 = 5;
/// Word counting the plants dropped for want of rows (`W_OVERFLOW` of the shader).
pub const VG_W_OVERFLOW: u32 = 6;
/// Word counting the plants written (`W_LISTED` of the shader).
pub const VG_W_LISTED: u32 = 7;
/// Word counting the composed plants queued for the compose stage (`W_JOBS`); the stage's dispatch
/// follows in three words.
pub const VG_W_JOBS: u32 = 8;
const VG_W_COMPOSE_DISPATCH: u32 = 9;
/// Words of the work buffer.
pub const WORK_WORDS: u32 = 12;
/// Composed plants (Clade, `helio_mesh_api::OWNED_COMPOSED`) one frame writes at most; more are
/// counted as overflow. Each is a near plant of several hundred placements, so the instance and
/// object capacities bind long before this.
pub const MAX_COMPOSED_PLANTS: u32 = 4096;
const JOB_BYTES: u64 = 16;
/// The fewest instances and object rows the buffers hold.
pub const MIN_INSTANCES: u32 = 1024;
pub const MIN_OBJECTS: u32 = 4096;

const OBJECT_ROW_BYTES: u64 = std::mem::size_of::<StaticObjectRow>() as u64;
const INSTANCE_BYTES: u64 = std::mem::size_of::<GpuVgInstance>() as u64;

/// Mirrors `VgExpandUniforms` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct StoredVgUniforms {
    pub visible_capacity: u32,
    pub instance_capacity: u32,
    pub object_capacity: u32,
    pub _pad: u32,
    /// The frame's world origin, xyz (`ctx.world_origin`, [`crate::origin_of`]); w unused.
    pub origin: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredVgUniforms>() == 32);

/// The run's registry keys: where the instances and the object rows are published.
const fn run_keys() -> (&'static str, &'static str) {
    match VgRun::FOLIAGE.registry_keys() {
        Some((instances, objects, _)) => (instances, objects),
        None => panic!("the foliage run reads published instances"),
    }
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

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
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
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage VG BGL"),
        entries: &entries,
    })
}

/// The two stages' pipelines.
pub struct StoredVgStages {
    pub args: wgpu::ComputePipeline,
    pub list: wgpu::ComputePipeline,
    pub compose_args: wgpu::ComputePipeline,
    pub compose: wgpu::ComputePipeline,
}

/// The stages' pipelines over `bgl`.
pub fn vg_pipelines(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> StoredVgStages {
    let module =
        helio_core::shader::module_with(device, "Stored Foliage VG Shader", STORED_VG_SOURCE, &STORED_VG_SNIPPETS);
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
    }
}

/// What the stages write and the run reads.
pub struct StoredVgBuffers {
    pub uniforms: wgpu::Buffer,
    /// Words the stages share ([`WORK_WORDS`]); the first three are the dispatch.
    pub work: wgpu::Buffer,
    /// The dispatch's copy of `work`'s first words.
    pub dispatch: wgpu::Buffer,
    /// `GpuVgInstance` rows; a row of zeros is disabled.
    pub instances: wgpu::Buffer,
    /// `StaticObjectRow` rows, one a section of an instance.
    pub objects: wgpu::Buffer,
    /// The composed plants listed this frame ([`MAX_COMPOSED_PLANTS`] rows).
    pub jobs: wgpu::Buffer,
    /// The compose stage's dispatch, copied from `work`.
    pub compose_dispatch: wgpu::Buffer,
    /// Bound as the composed plants and placements while the meshes publish none.
    pub composed_stand_in: (wgpu::Buffer, wgpu::Buffer),
    pub instance_capacity: u32,
    pub object_capacity: u32,
}

impl StoredVgBuffers {
    pub fn new(device: &wgpu::Device, instance_capacity: u32, object_capacity: u32) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        Self {
            uniforms: buffer(
                "Stored Foliage VG Uniforms",
                std::mem::size_of::<StoredVgUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            work: buffer("Stored Foliage VG Work", u64::from(WORK_WORDS) * 4, storage),
            dispatch: buffer(
                "Stored Foliage VG Dispatch",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            instances: buffer("Stored Foliage VG Instances", u64::from(instance_capacity) * INSTANCE_BYTES, storage),
            objects: buffer("Stored Foliage VG Objects", u64::from(object_capacity) * OBJECT_ROW_BYTES, storage),
            jobs: buffer("Stored Foliage VG Compose Jobs", u64::from(MAX_COMPOSED_PLANTS) * JOB_BYTES, storage),
            compose_dispatch: buffer(
                "Stored Foliage VG Compose Dispatch",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            composed_stand_in: (
                buffer("Stored Foliage VG Composed Stand-in", std::mem::size_of::<OwnedComposedRow>() as u64, storage),
                buffer("Stored Foliage VG Placements Stand-in", std::mem::size_of::<OwnedPlacement>() as u64, storage),
            ),
            instance_capacity,
            object_capacity,
        }
    }

    /// The uniforms of a frame whose cull list holds `visible_capacity` entries at most, the world
    /// origin zero.
    pub fn uniforms_of(&self, visible_capacity: u32) -> StoredVgUniforms {
        self.uniforms_in(visible_capacity, [0.0; 4])
    }

    /// [`Self::uniforms_of`] for a frame whose world origin is `origin` ([`crate::origin_of`]).
    pub fn uniforms_in(&self, visible_capacity: u32, origin: [f32; 4]) -> StoredVgUniforms {
        StoredVgUniforms {
            origin,
            visible_capacity,
            instance_capacity: self.instance_capacity,
            object_capacity: self.object_capacity,
            _pad: 0,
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
                entry(15, inputs.owned_composed.unwrap_or(&self.composed_stand_in.0)),
                entry(16, inputs.placements.unwrap_or(&self.composed_stand_in.1)),
                entry(17, &self.jobs),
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
}

/// Records the stages over a bound group: the instances and the work words cleared first (a row of
/// zeros is a disabled instance, so a frame that lists fewer leaves none of the last frame's), the
/// next stage's dispatch copied from `work` between the stages.
pub fn record_vg(
    encoder: &mut helio_core::CommandRecorder<'_>,
    stages: &StoredVgStages,
    group: &wgpu::BindGroup,
    buffers: &StoredVgBuffers,
) {
    encoder.clear_buffer(&buffers.work, 0, None);
    encoder.clear_buffer(&buffers.instances, 0, None);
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
    encoder.copy_buffer_to_buffer(&buffers.work, u64::from(VG_W_COMPOSE_DISPATCH) * 4, &buffers.compose_dispatch, 0, 12);
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("Stored Foliage VG Compose"),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, group, &[]);
    pass.set_pipeline(&stages.compose);
    pass.dispatch_workgroups_indirect(&buffers.compose_dispatch, 0);
}

/// The capacities that hold `asked` instances and `rows` object rows: powers of two, never under
/// the minimums or what is held.
pub fn grown_capacities(held: (u32, u32), asked: u32, rows: u32) -> (u32, u32) {
    let fit = |held: u32, asked: u32, min: u32| {
        if asked > held {
            asked.next_power_of_two().max(min)
        } else {
            held.max(min)
        }
    };
    (fit(held.0, asked, MIN_INSTANCES), fit(held.1, rows, MIN_OBJECTS))
}

fn key(name: &'static str) -> helio_core::BufferKey {
    helio_core::BufferKey::of(name)
}

type Readback = (helio_core::gpu_cache::PooledBuffer, Arc<AtomicBool>, bool);

/// The stored foliage virtual-geometry expansion pass.
pub struct StoredVgPass {
    stages: StoredVgStages,
    bgl: wgpu::BindGroupLayout,
    buffers: StoredVgBuffers,
    bind_group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
    readback: Option<Readback>,
    readbacks: helio_core::gpu_cache::ReadbackPool,
    gate: VgRunGate,
    /// Whether some layer asked for virtual geometry this frame.
    live: bool,
    /// The meshes' composed part table this frame, published as the run's.
    composed_parts: Option<wgpu::Buffer>,
    parts_stand_in: wgpu::Buffer,
    /// `foliage.stored.vg_instances`: the frame stats, its slot, and the last total read.
    stats: Option<(helio_core::FrameStats, helio_core::stats::StatSlot)>,
    last_instances: u32,
}

impl StoredVgPass {
    /// The pass; it opens `gate` (the run's passes) while it is a member.
    pub fn new(device: &wgpu::Device, gate: VgRunGate) -> Self {
        let bgl = vg_layout(device);
        gate.set(false);
        Self {
            stages: vg_pipelines(device, &bgl),
            buffers: StoredVgBuffers::new(device, MIN_INSTANCES, MIN_OBJECTS),
            bgl,
            bind_group: None,
            readback: None,
            readbacks: helio_core::gpu_cache::ReadbackPool::new("Stored Foliage VG Readback"),
            gate,
            live: false,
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
        }
    }

    /// Reports the instances written (`helio_foliage_api::stats::STORED_VG_INSTANCES`) as a frame stat.
    pub fn with_stats(mut self, stats: &helio_core::FrameStats) -> Self {
        self.stats = Some((stats.clone(), stats.slot(helio_foliage_api::stats::STORED_VG_INSTANCES)));
        self
    }

    /// Grows the buffers to the totals the GPU asked for, once last frame's copy is read.
    fn follow_totals(&mut self, device: &wgpu::Device) {
        let Some((buffer, ready, mapping)) = self.readback.as_mut() else { return };
        if !*mapping {
            buffer.map_read(Arc::clone(ready));
            *mapping = true;
            return;
        }
        if !ready.load(Ordering::Acquire) {
            return;
        }
        let totals = {
            let view = buffer.slice(..8).get_mapped_range();
            view.map(|bytes| {
                let word = |i: usize| u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
                [word(0), word(1)]
            })
            .unwrap_or([0, 0])
        };
        buffer.unmap();
        self.readback = None;
        self.last_instances = totals[0];
        let held = (self.buffers.instance_capacity, self.buffers.object_capacity);
        let (instances, objects) = grown_capacities(held, totals[0], totals[1]);
        if (instances, objects) != held {
            self.buffers = StoredVgBuffers::new(device, instances, objects);
            self.bind_group = None;
        }
    }
}

impl RenderPass for StoredVgPass {
    fn name(&self) -> &'static str {
        "StoredFoliageVg"
    }

    /// A member only while some layer asked for virtual geometry: the layers' flags column holds a
    /// non-zero word. The run's passes follow through the gate (the graph asks this pass before them).
    fn is_member(&mut self, scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.live = scene.holds_rows(STORED_LAYER_FLAGS);
        self.gate.set(self.live);
        self.live
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.gate.set(false);
    }

    fn scene_buffers(&self) -> &'static [&'static str] {
        const LIST: &[&str] = &[
            STORED_INSTANCES_BUFFER,
            STORED_CELLS_BUFFER,
            STORED_TYPES_BUFFER,
            STORED_TYPES_HANDLES,
            STORED_LAYER_FLAGS,
            STORED_LAYER_FLAG_HANDLES,
            STORED_TYPE_GEOMETRY_BUFFER,
            OWNED_GEOMETRY.name(),
            OWNED_GEOMETRY_SECTIONS.name(),
            OWNED_COMPOSED.name(),
            OWNED_PLACEMENTS.name(),
            OWNED_COMPOSED_PARTS.name(),
        ];
        LIST
    }

    fn reads(&self) -> &'static [&'static str] {
        &[STORED_VISIBLE, STORED_COUNTERS]
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        let (instances, objects) = run_keys();
        builder.write_buffer(instances);
        builder.write_buffer(objects);
        if let Some(parts) = VgRun::FOLIAGE.composed_parts() {
            builder.write_buffer(parts);
        }
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        // SAFETY: the buffers are this pass's, owned by the graph past the frame's registry, as
        // every pass's publication (a rebuilt buffer is replaced only in `prepare`).
        let own = |buffer: &wgpu::Buffer| -> &'a wgpu::Buffer { unsafe { std::mem::transmute(buffer) } };
        let (instances, objects) = run_keys();
        frame.write_buffer(ResourceKey::new(instances), own(&self.buffers.instances), "StoredFoliageVg");
        frame.write_buffer(ResourceKey::new(objects), own(&self.buffers.objects), "StoredFoliageVg");
        // The run's part table: the meshes' (`OWNED_COMPOSED_PARTS`), else a stand-in no instance reads.
        if let Some(key) = VgRun::FOLIAGE.composed_parts() {
            let parts = self.composed_parts.as_ref().unwrap_or(&self.parts_stand_in);
            frame.write_buffer(ResourceKey::new(key), own(parts), "StoredFoliageVg");
        }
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
        self.follow_totals(ctx.device);
        if let Some((stats, slot)) = &self.stats {
            stats.add(*slot, u64::from(self.last_instances));
        }
        self.composed_parts = ctx.scene_buffers.get(key(OWNED_COMPOSED_PARTS.name())).map(|handle| handle.buffer.clone());
        ctx.write_buffer(
            &self.buffers.uniforms,
            0,
            bytemuck::bytes_of(&self.buffers.uniforms_in(helio_foliage_api::VISIBLE_CAPACITY, crate::stored_pass::origin_of(ctx.world_origin))),
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let pool = |name: &'static str| ctx.scene_buffers.get(key(name)).map(|handle| handle.buffer.clone());
        let (visible, counters) = match (
            ctx.registry.buffer_binding(STORED_VISIBLE),
            ctx.registry.buffer_binding(STORED_COUNTERS),
        ) {
            (Some(visible), Some(counters)) => (Some(visible.clone()), Some(counters.clone())),
            _ => (None, None),
        };
        let inputs = (
            visible,
            counters,
            pool(STORED_INSTANCES_BUFFER),
            pool(STORED_CELLS_BUFFER),
            pool(STORED_TYPES_BUFFER),
            pool(STORED_TYPES_HANDLES),
            pool(STORED_TYPE_GEOMETRY_BUFFER),
            pool(STORED_LAYER_FLAGS),
            pool(STORED_LAYER_FLAG_HANDLES),
            pool(OWNED_GEOMETRY.name()),
            pool(OWNED_GEOMETRY_SECTIONS.name()),
        );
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
        ) = inputs
        else {
            // Nothing to expand from: the run still reads this frame's rows, so they are emptied.
            ctx.graphics_cmds().clear_buffer(&self.buffers.instances, 0, None);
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
        ];
        // The composed plants and placements, when the meshes publish them (stand-ins otherwise).
        let composed = pool(OWNED_COMPOSED.name()).zip(pool(OWNED_PLACEMENTS.name()));
        if let Some((rows, placements)) = &composed {
            held.push(rows.clone());
            held.push(placements.clone());
        }
        // The pools can be replaced when they grow: rebuilt only then.
        let stale = self
            .bind_group
            .as_ref()
            .is_none_or(|(buffers, _)| buffers.len() != held.len() || buffers.iter().zip(&held).any(|(a, b)| a != b));
        if stale {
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
                    owned_composed: held.get(11),
                    placements: held.get(12),
                },
            );
            self.bind_group = Some((held, group));
        }
        let (_, group) = self.bind_group.as_ref().expect("built above");
        let mut encoder = ctx.graphics_cmds();
        record_vg(&mut encoder, &self.stages, group, &self.buffers);
        // The totals, read back to grow the buffers.
        if self.readback.is_none() {
            let buffer = self.readbacks.get(ctx.device, 8);
            encoder.copy_buffer_to_buffer(&self.buffers.work, u64::from(VG_W_INSTANCES) * 4, &buffer, 0, 8);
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
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacities_grow_to_a_power_of_two_and_never_shrink() {
        assert_eq!(grown_capacities((MIN_INSTANCES, MIN_OBJECTS), 0, 0), (MIN_INSTANCES, MIN_OBJECTS));
        assert_eq!(grown_capacities((MIN_INSTANCES, MIN_OBJECTS), 1025, 5000), (2048, 8192));
        assert_eq!(grown_capacities((4096, 16384), 10, 10), (4096, 16384));
    }

    #[test]
    fn the_work_words_are_distinct_and_in_the_buffer() {
        let words = [VG_W_INSTANCES, VG_W_OBJECTS, VG_W_OVERFLOW, VG_W_LISTED];
        assert!(words.iter().all(|word| *word >= 4 && *word < WORK_WORDS));
        assert_eq!(words.len(), words.iter().collect::<std::collections::BTreeSet<_>>().len());
    }

    #[test]
    fn the_run_publishes_where_the_meshes_read() {
        let (instances, objects) = run_keys();
        assert_eq!((instances, objects), ("vg_foliage_instances", "vg_foliage_objects"));
        assert!(!VgRun::FOLIAGE.chained());
    }
}
