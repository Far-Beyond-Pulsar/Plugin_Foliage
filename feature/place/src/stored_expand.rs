//! Stored foliage drawn far away as impostors: the pass that turns the cull's list into what the
//! impostor G-buffer drawer draws.
//!
//! The stored plants have no entity, so the impostor cull of the object batch never sees them.
//! This pass reads the plants [`crate::StoredCullPass`] listed with the far class, finds the
//! atlas each type was baked to, and writes per atlas slot a run of instance rows and an
//! indirect draw. The pass offers them through `helio_mesh_api::ImpostorSources`; the drawer
//! (the meshes' feature) draws them after the batch's with the same atlases and shader. Nothing
//! here knows how an atlas is marched. `shaders/stored_expand.wgsl` has the stages.
//!
//! A plant whose type has no resident atlas draws nothing as an impostor. How a type gets an
//! atlas (and its key in `foliage_stored_type_atlas`) is the type's owner's business
//! (`.agents/FOLIAGE_STORED_PLAN.md`); until it publishes the table this pass records nothing.

use helio_core::graph::ports::{Buffer, Io, Opt, Port, PortDecl, Ports};
use helio_core::{PassIo, PortReads};
use helio_foliage_api::{STORED_CELLS, STORED_INSTANCES, STORED_TYPES};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crate::stored_hold::ListHold;
use crate::stored_pass::{origin_of, PoolPorts, StoredListRevision};
use bytemuck::{Pod, Zeroable};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_foliage_api::{
    depth_bin_of_distance, DEPTH_BINS, STORED_CELLS_BUFFER, STORED_CELLS_HANDLES, STORED_COUNTERS,
    STORED_IMPOSTOR_ARGS, STORED_INSTANCES_BUFFER, STORED_INSTANCES_HANDLES, STORED_LAYER_FLAGS,
    STORED_LAYER_FLAG_HANDLES, STORED_LAYER_ROWS, STORED_LIMITED_ROWS, STORED_TYPES_BUFFER,
    STORED_TYPES_HANDLES, STORED_TYPE_ATLAS, STORED_VISIBLE,
};
use helio_mesh_api::{
    GpuInstanceData, ImpostorInstanceSource, ImpostorSourceBuffers, IMPOSTOR_ARGS_BYTES,
    IMPOSTOR_MAX_BANDS, IMPOSTOR_MAX_SLOTS, IMPOSTOR_READY,
};

/// The rows a pass starts with (27 MB). The rows grow to what the frame needs, from the counts read
/// back a frame or two late, up to the memory budget ([`rows_in`]); plants past the rows are thinned
/// or dropped, farthest band first, and counted ([`W_OVERFLOW`] of the work buffer).
pub const DEFAULT_INSTANCE_CAPACITY: u32 = 1 << 17;

/// Bytes of memory a plant drawn as an impostor takes: its [`GpuInstanceData`] row and its visible entry.
pub const ROW_BYTES: u64 = std::mem::size_of::<GpuInstanceData>() as u64 + 4;

/// Rows a budget of `mebibytes` holds, at least [`DEFAULT_INSTANCE_CAPACITY`] (the pass starts there).
pub fn rows_in(mebibytes: u32) -> u32 {
    ((u64::from(mebibytes) << 20) / ROW_BYTES).clamp(
        u64::from(DEFAULT_INSTANCE_CAPACITY),
        u64::from(u32::MAX >> 1),
    ) as u32
}

/// The rows to hold next: `current` while `wanted` (rows the frame needed, plants lost included)
/// fits, else the next power of two with a quarter to spare, at most `limit` rows.
pub fn grown_rows(current: u32, wanted: u32, limit: u32) -> u32 {
    if wanted <= current || current >= limit {
        return current;
    }
    let grown = (u64::from(wanted) + u64::from(wanted) / 4)
        .next_power_of_two()
        .min(u64::from(limit));
    (grown as u32).max(current)
}

/// Frames the rows must be more than four times what the frame needs before they shrink, by default
/// (`FoliageSettings::impostor_row_shrink_frames`): a view that looks down at the forest for a few
/// seconds does not make the walk after it reallocate.
pub const SHRINK_AFTER_FRAMES: u32 = 600;

/// The rows to hold next frame, and the frames the rows have been far larger than needed: grows at
/// once as [`grown_rows`]; shrinks, to what `wanted` needs with a quarter to spare (at least
/// [`DEFAULT_INSTANCE_CAPACITY`]), only after [`SHRINK_AFTER_FRAMES`] frames in a row of needing under a
/// quarter of them, so the memory of a past view is given back but a frame is never short for it.
pub fn next_rows(
    current: u32,
    wanted: u32,
    limit: u32,
    quiet: u32,
    shrink_after: u32,
) -> (u32, u32) {
    let grown = grown_rows(current, wanted, limit);
    if grown != current {
        return (grown, 0);
    }
    let fitted = ((u64::from(wanted) + u64::from(wanted) / 4).next_power_of_two() as u32)
        .max(DEFAULT_INSTANCE_CAPACITY);
    if shrink_after == 0 || u64::from(wanted) * 4 >= u64::from(current) || fitted >= current {
        return (current, 0);
    }
    if quiet + 1 >= shrink_after {
        (fitted, 0)
    } else {
        (current, quiet + 1)
    }
}

/// The snippets `stored_expand.wgsl` is compiled with.
pub const STORED_EXPAND_SNIPPETS: [helio_core::shader::ShaderSnippet; 8] = [
    helio_frame_api::wind::SNIPPET,
    helio_foliage_api::SWAY_SNIPPET,
    helio_foliage_api::STORED_SWAY_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_EXPAND_SOURCE: &str = include_str!("../shaders/stored_expand.wgsl");

const WORKGROUP: u32 = 64;
/// Words of the work buffer before the slots' (`W_SLOTS`).
pub const WORK_HEADER_WORDS: u32 = 8;
/// Word counting the far plants thinned away (`W_THINNED`); 0 unless thinning is on.
pub const W_THINNED: u32 = 3;
/// Word of the work buffer counting the plants dropped for want of rows (`W_OVERFLOW`).
pub const W_OVERFLOW: u32 = 4;
/// Word counting the rows written (`W_LISTED`).
pub const W_LISTED: u32 = 5;
/// Word counting the far plants whose type had no resident atlas (`W_NO_ATLAS`).
pub const W_NO_ATLAS: u32 = 6;
/// Word counting the far plants with an atlas before thinning (`W_DEMAND`; 0 unless thinning is on).
pub const W_DEMAND: u32 = 7;
/// Entries: a depth band's draw of one atlas slot. The work buffer holds four words each from
/// [`WORK_HEADER_WORDS`] (plants, first row, room, 0), then [`OCTAVES`] words of the size histogram and
/// as many of the shares kept.
pub const MAX_ENTRIES: u32 = IMPOSTOR_MAX_SLOTS * IMPOSTOR_MAX_BANDS;
/// Depth bands drawn unless a setting says otherwise (`impostor_depth_bands`).
pub const DEFAULT_DEPTH_BANDS: u32 = 8;
/// Octaves of a plant's width in pixels (`helio_foliage_api::size_octave`).
pub const OCTAVES: u32 = 16;
/// The word of the work buffer where the size histogram starts.
pub const TAIL_WORD: u32 = WORK_HEADER_WORDS + MAX_ENTRIES * 4;

/// The far rectangle's split for `bands` depth bands and a far distance `metres` (`StoredExpandUniforms::far_split`):
/// a quarter of the bands, at least one, are boxes, from the nearest plants to the depth bin whose
/// plants are all beyond `metres`; the rest are rectangles. 0 where there is nothing to split: no
/// distance, fewer than two bands, or a distance past the last depth bin.
pub fn far_split(bands: u32, metres: f32) -> u32 {
    let first_far = depth_bin_of_distance(metres) + 1;
    if metres <= 0.0 || bands < 2 || first_far >= DEPTH_BINS {
        return 0;
    }
    ((bands / 4).max(1)).min(bands - 1) | (first_far << 8)
}

/// The bands of `bands` that draw boxes under `far_split` (all of them for 0).
pub fn near_bands_of(bands: u32, far_split: u32) -> u32 {
    match far_split & 0xff {
        0 => bands,
        near => near.min(bands),
    }
}

/// Mirrors `ExpandUniforms` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct StoredExpandUniforms {
    pub visible_capacity: u32,
    pub instance_capacity: u32,
    pub slot_count: u32,
    pub band_count: u32,
    /// [`THIN_FLAG`] and [`BALANCE_BY_WIDTH_FLAG`] bits.
    pub thin: u32,
    pub tail_word: u32,
    /// Thin by size under this many pixels of width (`FoliageSettings::thin_size`); 0: off.
    pub thin_pixels: f32,
    /// Bits 0..7: the bands drawn as boxes (0: all of them); bits 8..15: the first depth bin drawn as the
    /// far rectangle ([`far_split`]).
    pub far_split: u32,
    /// The frame's world origin, xyz; w unused.
    pub origin: [f32; 4],
    /// The wind clock of the plants' lean (`StoredSway::clock`); zeros: nothing leans.
    pub sway: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredExpandUniforms>() == 64);

/// Bit of [`StoredExpandUniforms::thin`]: thin the smallest plants when the rows are not enough.
pub const THIN_FLAG: u32 = 1;
/// Bit of [`StoredExpandUniforms::thin`]: cut the depth bands by the plants' width on screen instead of
/// their count (`FoliageSettings::impostor_band_balance`).
pub const BALANCE_BY_WIDTH_FLAG: u32 = 2;

/// Bytes of the work buffer: the header, the entries, then the size histogram and shares and the depth
/// bin histogram and bands.
pub const fn work_bytes() -> u64 {
    (TAIL_WORD as u64 + (2 * OCTAVES + 2 * helio_foliage_api::DEPTH_BINS) as u64) * 4
}

/// The workgroups along x and y the cull's list of `listed` plants is dispatched as
/// (`cs_args`): at most 65535 along x, the rest along y.
pub const fn dispatch_of(listed: u32) -> [u32; 3] {
    const X: u32 = 65535;
    let groups = listed.div_ceil(WORKGROUP);
    let x = if groups < X { groups } else { X };
    let y = groups.div_ceil(X);
    [x, if y == 0 { 1 } else { y }, 1]
}

/// What the pass last wrote, for the drawer.
#[derive(Default)]
pub struct StoredImpostorSource {
    held: Mutex<Option<ImpostorSourceBuffers>>,
    /// Percent of the bands the drawer's first node draws, the rest being tested and drawn late
    /// ([`crate::StoredLatePass`]); 0: all of them.
    early_percent: AtomicU32,
}

impl StoredImpostorSource {
    fn set(&self, buffers: Option<ImpostorSourceBuffers>) {
        *self.held.lock().unwrap_or_else(|p| p.into_inner()) = buffers;
    }

    /// Splits the bands for the late occlusion test: the drawer's first node gets `percent` of them
    /// ([`crate::early_bands_of`]). Set only where a late node draws the others.
    pub fn split_at(&self, percent: u32) {
        self.early_percent.store(percent, Ordering::Relaxed);
    }

    /// Every band written.
    pub fn whole(&self) -> Option<ImpostorSourceBuffers> {
        self.held.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// The bands of `bands` drawn before the test; 0: no split.
    pub fn early_bands(&self, bands: u32) -> u32 {
        match self.early_percent.load(Ordering::Relaxed) {
            0 => 0,
            percent => crate::early_bands_of(bands, percent),
        }
    }
}

impl ImpostorInstanceSource for StoredImpostorSource {
    fn buffers(&self) -> Option<ImpostorSourceBuffers> {
        let mut buffers = self.whole()?;
        let early = self.early_bands(buffers.bands);
        if early != 0 {
            buffers.bands = early;
            buffers.near_bands = buffers.near_bands.min(early);
        }
        Some(buffers)
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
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

/// The bind group layout of `stored_expand.wgsl`.
pub fn expand_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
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
    entries.extend((1..=8).map(|binding| storage_entry(binding, true)));
    entries.extend((9..=12).map(|binding| storage_entry(binding, false)));
    entries.push(storage_entry(13, true));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage Expand BGL"),
        entries: &entries,
    })
}

/// The stages' pipelines, in the order of [`StoredExpandStages`].
pub fn expand_pipelines(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> StoredExpandStages {
    expand_pipelines_zeroing(device, bgl, true)
}

/// [`expand_pipelines`], `zero`: the workgroup memory is cleared before each workgroup runs.
pub fn expand_pipelines_zeroing(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    zero: bool,
) -> StoredExpandStages {
    let module = helio_core::shader::module_with(
        device,
        "Stored Foliage Expand Shader",
        STORED_EXPAND_SOURCE,
        &STORED_EXPAND_SNIPPETS,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Stored Foliage Expand Layout"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let pipeline = |entry_point: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: zero,
                ..Default::default()
            },
            cache: None,
        })
    };
    StoredExpandStages {
        args: pipeline("cs_args"),
        measure: pipeline("cs_measure"),
        policy: pipeline("cs_policy"),
        count: pipeline("cs_count"),
        layout: pipeline("cs_layout"),
        list: pipeline("cs_list"),
        finish: pipeline("cs_finish"),
    }
}

/// The expansion's compute pipelines.
pub struct StoredExpandStages {
    pub args: wgpu::ComputePipeline,
    pub measure: wgpu::ComputePipeline,
    pub policy: wgpu::ComputePipeline,
    pub count: wgpu::ComputePipeline,
    pub layout: wgpu::ComputePipeline,
    pub list: wgpu::ComputePipeline,
    pub finish: wgpu::ComputePipeline,
}

/// The GPU timing scopes of the expansion, in order: what each stage costs is read from the graph's
/// timings under these names.
pub const EXPAND_SCOPES: [&str; 3] = [
    "Stored expand: count",
    "Stored expand: layout",
    "Stored expand: fill",
];

/// Records the stages over a bound group: `work` and `args` cleared first, the next stages'
/// dispatch copied from `work` into `dispatch` between the first stage and the rest (a buffer the
/// stages write as storage cannot be their indirect arguments).
pub fn record_expand(
    encoder: &mut helio_core::CommandRecorder<'_>,
    stages: &StoredExpandStages,
    group: &wgpu::BindGroup,
    buffers: &StoredExpandBuffers,
) {
    record_expand_scoped(encoder, stages, group, buffers, None);
}

/// Told that a scope of [`EXPAND_SCOPES`] begins (`true`) or ends, between passes.
pub type ExpandScope<'a> = dyn FnMut(&mut helio_core::CommandRecorder<'_>, &'static str, bool) + 'a;

/// [`record_expand`], with a timing scope around each of [`EXPAND_SCOPES`] when `scope` is given: the
/// stages are then three compute passes instead of one, with the same dispatches in the same order.
pub fn record_expand_scoped(
    encoder: &mut helio_core::CommandRecorder<'_>,
    stages: &StoredExpandStages,
    group: &wgpu::BindGroup,
    buffers: &StoredExpandBuffers,
    mut scope: Option<&mut ExpandScope<'_>>,
) {
    fn begin<'e>(
        encoder: &'e mut helio_core::CommandRecorder<'_>,
        label: &str,
    ) -> helio_core::ComputeCmds<'e> {
        encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        })
    }
    encoder.clear_buffer(&buffers.work, 0, None);
    encoder.clear_buffer(&buffers.args, 0, None);
    if let Some(scope) = scope.as_mut() {
        scope(encoder, EXPAND_SCOPES[0], true);
    }
    {
        let mut pass = begin(encoder, "Stored Foliage Expand Args");
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&stages.args);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&buffers.work, 0, &buffers.dispatch, 0, 16);
    let measured = |pass: &mut helio_core::ComputeCmds<'_>| {
        pass.set_pipeline(&stages.measure);
        pass.dispatch_workgroups_indirect(&buffers.dispatch, 0);
        pass.set_pipeline(&stages.policy);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&stages.count);
        pass.dispatch_workgroups_indirect(&buffers.dispatch, 0);
    };
    let laid_out = |pass: &mut helio_core::ComputeCmds<'_>| {
        pass.set_pipeline(&stages.layout);
        pass.dispatch_workgroups(1, 1, 1);
    };
    let filled = |pass: &mut helio_core::ComputeCmds<'_>| {
        pass.set_pipeline(&stages.list);
        pass.dispatch_workgroups_indirect(&buffers.dispatch, 0);
        pass.set_pipeline(&stages.finish);
        pass.dispatch_workgroups(MAX_ENTRIES.div_ceil(WORKGROUP), 1, 1);
    };
    let Some(scope) = scope else {
        let mut pass = begin(encoder, "Stored Foliage Expand");
        pass.set_bind_group(0, group, &[]);
        measured(&mut pass);
        laid_out(&mut pass);
        filled(&mut pass);
        return;
    };
    let parts: [&dyn Fn(&mut helio_core::ComputeCmds<'_>); 3] = [&measured, &laid_out, &filled];
    for (at, part) in parts.into_iter().enumerate() {
        // The first scope is already open: the args pass is part of the count.
        if at != 0 {
            scope(encoder, EXPAND_SCOPES[at], true);
        }
        {
            let mut pass = begin(encoder, "Stored Foliage Expand");
            pass.set_bind_group(0, group, &[]);
            part(&mut pass);
        }
        scope(encoder, EXPAND_SCOPES[at], false);
    }
}

/// What the expansion writes and the drawer reads.
pub struct StoredExpandBuffers {
    pub uniforms: wgpu::Buffer,
    /// Words the stages share ([`work_bytes`]); the first three are the dispatch.
    pub work: wgpu::Buffer,
    /// The dispatch's copy of `work`'s first words.
    pub dispatch: wgpu::Buffer,
    /// `DrawIndirectArgs` an entry (a band's draw of a slot).
    pub args: wgpu::Buffer,
    pub instances: wgpu::Buffer,
    pub visible: wgpu::Buffer,
    pub instance_capacity: u32,
    /// Zeros, bound for a wind or layer flags the caller has none of.
    still: wgpu::Buffer,
}

impl StoredExpandBuffers {
    pub fn new(device: &wgpu::Device, instance_capacity: u32) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            still: buffer(
                "Stored Foliage Expand Still",
                crate::RESOLVED_WIND_BYTES,
                storage,
            ),
            uniforms: buffer(
                "Stored Foliage Expand Uniforms",
                std::mem::size_of::<StoredExpandUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            work: buffer(
                "Stored Foliage Expand Work",
                work_bytes(),
                storage | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            ),
            dispatch: buffer(
                "Stored Foliage Expand Dispatch",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            args: buffer(
                "Stored Foliage Impostor Draws",
                u64::from(MAX_ENTRIES) * IMPOSTOR_ARGS_BYTES,
                storage
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            instances: buffer(
                "Stored Foliage Impostor Instances",
                u64::from(instance_capacity) * std::mem::size_of::<GpuInstanceData>() as u64,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            visible: buffer(
                "Stored Foliage Impostor Visible",
                u64::from(instance_capacity) * 4,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            instance_capacity,
        }
    }

    /// Holds `instance_capacity` rows from now on: new row and visible buffers (what the drawer reads is
    /// offered again each frame, and the pass rebuilds its bind group).
    pub fn grow(&mut self, device: &wgpu::Device, instance_capacity: u32) {
        let fresh = Self::new(device, instance_capacity);
        self.instances = fresh.instances;
        self.visible = fresh.visible;
        self.instance_capacity = instance_capacity;
    }

    /// The uniforms of a frame whose cull list holds `visible_capacity` entries at most; `thin`: thin
    /// the smallest plants when the rows are not enough. The frame origin is zero.
    pub fn uniforms_of(&self, visible_capacity: u32, thin: bool) -> StoredExpandUniforms {
        self.uniforms_in(visible_capacity, thin, [0.0; 4])
    }

    /// [`Self::uniforms_of`] for a frame whose world origin is `origin` ([`origin_of`]).
    pub fn uniforms_in(
        &self,
        visible_capacity: u32,
        thin: bool,
        origin: [f32; 4],
    ) -> StoredExpandUniforms {
        self.uniforms_banded(visible_capacity, thin, origin, DEFAULT_DEPTH_BANDS)
    }

    /// [`Self::uniforms_in`] with `bands` depth bands (1: one draw a slot, nothing ordered by depth).
    pub fn uniforms_banded(
        &self,
        visible_capacity: u32,
        thin: bool,
        origin: [f32; 4],
        bands: u32,
    ) -> StoredExpandUniforms {
        StoredExpandUniforms {
            visible_capacity,
            instance_capacity: self.instance_capacity,
            slot_count: IMPOSTOR_MAX_SLOTS,
            band_count: bands.clamp(1, IMPOSTOR_MAX_BANDS),
            thin: if thin { THIN_FLAG } else { 0 },
            tail_word: TAIL_WORD,
            thin_pixels: 0.0,
            far_split: 0,
            origin,
            sway: [0.0; 4],
        }
    }
    /// The bind group of the stages over the cull's list and the pools they read.
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        inputs: &StoredExpandInputs<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Stored Foliage Expand BG"),
            layout,
            entries: &[
                entry(0, &self.uniforms),
                entry(1, inputs.visible),
                entry(2, inputs.counters),
                entry(3, inputs.instances),
                entry(4, inputs.cells),
                entry(5, inputs.types),
                entry(6, inputs.type_handles),
                entry(7, inputs.type_atlas),
                entry(8, inputs.ready),
                entry(9, &self.work),
                entry(10, &self.args),
                entry(11, &self.instances),
                entry(12, &self.visible),
                entry(13, inputs.wind.unwrap_or(&self.still)),
            ],
        })
    }
}

/// The buffers the expansion reads.
pub struct StoredExpandInputs<'a> {
    /// The cull's list (`foliage_stored_visible`) and counters.
    pub visible: &'a wgpu::Buffer,
    pub counters: &'a wgpu::Buffer,
    /// The pools of the stored component: plants, cells, types and the types' handle rows.
    pub instances: &'a wgpu::Buffer,
    pub cells: &'a wgpu::Buffer,
    pub types: &'a wgpu::Buffer,
    pub type_handles: &'a wgpu::Buffer,
    /// Each type's atlas key, and the resident atlases' keys and slots.
    pub type_atlas: &'a wgpu::Buffer,
    pub ready: &'a wgpu::Buffer,
    /// The resolved wind the plants lean in. `None`: still air (the sun shadow casters stand
    /// upright).
    pub wind: Option<&'a wgpu::Buffer>,
}

/// The stored foliage impostor expansion pass.
pub struct StoredExpandPass {
    decls: Vec<PortDecl>,
    io: ExpandPorts,
    stages: StoredExpandStages,
    bgl: wgpu::BindGroupLayout,
    /// The rows, one until the level has a stored layer ([`Self::follow_layers`]).
    buffers: StoredExpandBuffers,
    hold: ListHold,
    held: bool,
    /// The rows it starts with.
    first_rows: u32,
    source: Arc<StoredImpostorSource>,
    bind_group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
    visible_capacity: u32,
    active: bool,
    /// The wind the rows' plants lean in.
    sway: crate::StoredSway,
    stats: Option<StoredStats>,
    /// The cull's list revision: with it, the rows are kept while the list and the tables hold.
    list: Option<StoredListRevision>,
    /// This frame's inputs besides the list, and those the rows were written from.
    frame_key: Option<(u64, StoredExpandUniforms)>,
    written_key: Option<(u64, u64, StoredExpandUniforms)>,
    /// Thin the smallest plants when the rows are not enough (`FoliageSettings::thin_distant_impostors`).
    thin: bool,
    /// Where the width under which the cull thins by size is read each frame (`foliage.thin_size`).
    live: crate::StoredLive,
    /// The most rows the memory budget allows (`rows_in`).
    row_limit: u32,
    /// Depth bands drawn (`impostor_depth_bands`).
    bands: u32,
    /// Cut the bands by screen width instead of count (`impostor_band_balance`).
    balance_by_width: bool,
    /// The stages zero no workgroup memory they write before reading (`stored_fast_workgroups`).
    fast_workgroups: bool,
    /// Where the far rectangle's distance is read (`impostors.far_quad_distance`), and the split it gave
    /// this frame ([`far_split`]).
    far_quads: Option<helio_mesh_api::ImpostorSources>,
    far_split: u32,
    /// Frames of needing under a quarter of the rows before they shrink (0: never).
    shrink_after: u32,
    /// The sun shadow faces' casters (`helio_mesh_api::ShadowCasterSource`), fed the pools each frame.
    shadow: Arc<crate::stored_shadow::StoredShadowSource>,
    /// The sun tracer's casters (`helio_mesh_api::TracedCasterSource`), fed the same pools each frame.
    traced: Arc<crate::stored_traced::StoredTracedSource>,
    /// The point the shadow casters measure draw distances from, while a plant has one
    /// (`crate::stored_shadow::LIMITS_EYE_STEP`).
    limits_eye: Option<glam::DVec3>,
    /// The shadow casters' stats: plants the busiest face listed, rows held.
    shadow_stats: Option<(helio_core::FrameStats, [helio_core::stats::StatSlot; 4])>,
}

/// The cull's counters and the expansion's, read back (64 bytes) and reported as frame stats.
struct StoredStats {
    stats: helio_core::FrameStats,
    slots: [helio_core::stats::StatSlot; STAT_NAMES.len()],
    readbacks: helio_core::gpu_cache::ReadbackPool,
    readback: Option<(helio_core::gpu_cache::PooledBuffer, Arc<AtomicBool>, bool)>,
    /// The last values read, reported every frame.
    last: [u32; STAT_NAMES.len()],
    /// Rows the last frame read back needed: those written and those lost.
    wanted_rows: u32,
    /// Frames in a row the rows were more than four times what the frame needed ([`next_rows`]).
    quiet_frames: u32,
    /// The rows the pass holds now, reported.
    rows: u32,
}

/// The stats, in the order of [`stat_values`].
const STAT_NAMES: [&str; 11] = [
    helio_foliage_api::stats::STORED_LISTED,
    helio_foliage_api::stats::STORED_TESTED,
    helio_foliage_api::stats::STORED_CELLS,
    helio_foliage_api::stats::STORED_CELLS_TESTED,
    helio_foliage_api::stats::STORED_FAR,
    helio_foliage_api::stats::STORED_NEAR,
    helio_foliage_api::stats::STORED_OVERFLOW,
    helio_foliage_api::stats::STORED_AS_IMPOSTORS,
    helio_foliage_api::stats::STORED_NO_ATLAS,
    helio_foliage_api::stats::STORED_THINNED,
    helio_foliage_api::stats::STORED_ROWS,
];

/// The stat values of the cull's counter words (`StoredCounters`: visible, overflow, cells, cells
/// tested, tested, near, far) and the expansion's work header (dispatch x3, overflow, rows listed,
/// no atlas), in the order of [`STAT_NAMES`].
pub fn stat_values(counters: [u32; 8], work: [u32; 8], rows: u32) -> [u32; 11] {
    [
        counters[0].min(helio_foliage_api::VISIBLE_CAPACITY),
        counters[4],
        counters[2],
        counters[3],
        counters[6],
        counters[5],
        counters[1].saturating_add(work[W_OVERFLOW as usize]),
        work[W_LISTED as usize],
        work[W_NO_ATLAS as usize],
        work[W_THINNED as usize],
        rows,
    ]
}

impl StoredStats {
    /// Takes what last frame's copy holds once it is mapped, and reports the last values.
    fn follow(&mut self) {
        if let Some((buffer, ready, mapping)) = self.readback.as_mut() {
            if !*mapping {
                buffer.map_read(Arc::clone(ready));
                *mapping = true;
            } else if ready.load(Ordering::Acquire) {
                let words: Vec<u32> = buffer
                    .slice(..64)
                    .get_mapped_range()
                    .map(|view| {
                        view.chunks_exact(4)
                            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                            .collect()
                    })
                    .unwrap_or_default();
                buffer.unmap();
                self.readback = None;
                if let (Some(counters), Some(work)) = (words.get(..8), words.get(8..16)) {
                    let work: [u32; 8] = work.try_into().unwrap();
                    self.wanted_rows =
                        work[W_LISTED as usize].saturating_add(work[W_OVERFLOW as usize]);
                    self.last = stat_values(counters.try_into().unwrap(), work, self.rows);
                }
            }
        }
        for (slot, value) in self.slots.iter().zip(self.last) {
            self.stats.add(*slot, u64::from(value));
        }
    }
}

/// What the expansion reads and writes.
#[derive(Clone)]
pub struct ExpandPorts {
    pools: PoolPorts,
    visible: Opt<Buffer>,
    counters: Opt<Buffer>,
    args: Port<Buffer>,
}

impl Ports for ExpandPorts {
    fn declare(io: &mut Io) -> Self {
        let mut pools = PoolPorts::default();
        pools.add(io, STORED_INSTANCES);
        pools.add(io, STORED_CELLS);
        pools.add(io, STORED_TYPES);
        pools.add(io, STORED_TYPES_HANDLES);
        pools.add(io, STORED_TYPE_ATLAS);
        pools.add(io, IMPOSTOR_READY);
        // The shadow casters' cull (`StoredShadowSource`) reads the pools' handle tables and the layers.
        pools.add(io, STORED_INSTANCES_HANDLES);
        pools.add(io, STORED_CELLS_HANDLES);
        pools.add(io, STORED_LAYER_ROWS);
        // Whether the casters depend on where the eye is.
        pools.add(io, STORED_LIMITED_ROWS);
        // Whether a layer's near plants are Clades, which do not lean.
        pools.add(io, STORED_LAYER_FLAGS);
        pools.add(io, STORED_LAYER_FLAG_HANDLES);
        Self {
            pools,
            visible: io.maybe("stored_visible", STORED_VISIBLE),
            counters: io.maybe("stored_counters", STORED_COUNTERS),
            args: io.publish("stored_impostor_args", STORED_IMPOSTOR_ARGS),
        }
    }
}

impl StoredExpandPass {
    pub fn new(device: &wgpu::Device, instance_capacity: u32) -> Self {
        let bgl = expand_layout(device);
        let (decls, io) = ExpandPorts::declared(Vec::new());
        Self {
            decls,
            io,
            stages: expand_pipelines(device, &bgl),
            buffers: StoredExpandBuffers::new(device, 1),
            hold: ListHold::default(),
            held: false,
            first_rows: instance_capacity,
            bgl,
            source: Arc::default(),
            bind_group: None,
            list: None,
            frame_key: None,
            written_key: None,
            visible_capacity: helio_foliage_api::VISIBLE_CAPACITY,
            active: false,
            sway: crate::StoredSway::off(device),
            stats: None,
            thin: false,
            live: crate::StoredLive::default(),
            row_limit: DEFAULT_INSTANCE_CAPACITY,
            bands: DEFAULT_DEPTH_BANDS,
            balance_by_width: false,
            fast_workgroups: false,
            far_quads: None,
            far_split: 0,
            shrink_after: SHRINK_AFTER_FRAMES,
            shadow: crate::stored_shadow::StoredShadowSource::new(DEFAULT_INSTANCE_CAPACITY),
            traced: crate::stored_traced::StoredTracedSource::new(1 << 20),
            limits_eye: None,
            shadow_stats: None,
        }
    }

    /// Holds rows while the level has a stored layer to draw (`layers`), and one otherwise.
    fn follow_layers(&mut self, device: &wgpu::Device, layers: bool) {
        let held = self.hold.follow(layers);
        if held != self.held {
            self.held = held;
            self.set_rows(device, if held { self.first_rows } else { 1 });
        }
    }

    fn set_rows(&mut self, device: &wgpu::Device, rows: u32) {
        for buffer in [&self.buffers.instances, &self.buffers.visible] {
            helio_core::gpu_cache::release_replaced_buffer(buffer);
        }
        self.buffers.grow(device, rows);
        self.bind_group = None;
    }

    /// Reads from `live` the width under which the cull thinned the plants
    /// (`FoliageSettings::thin_size`): the kept ones are enlarged to keep the coverage. The cull's
    /// own [`crate::StoredLive`], so both use one value.
    pub fn with_live(mut self, live: crate::StoredLive) -> Self {
        self.live = live;
        self
    }

    /// Cuts the depth bands by the plants' width on screen (`FoliageSettings::impostor_band_balance`), and
    /// leaves the workgroup memory of the stages uncleared (`stored_fast_workgroups`): every entry point
    /// writes what it reads of it first.
    pub fn with_cost(
        mut self,
        device: &wgpu::Device,
        balance_by_width: bool,
        fast_workgroups: bool,
    ) -> Self {
        self.balance_by_width = balance_by_width;
        if fast_workgroups != self.fast_workgroups {
            self.fast_workgroups = fast_workgroups;
            self.stages = expand_pipelines_zeroing(device, &self.bgl, !fast_workgroups);
        }
        self
    }

    /// Keeps the rows while the cull's list (`revision` of its [`StoredListRevision`]) and the tables hold.
    pub fn with_list_revision(mut self, revision: StoredListRevision) -> Self {
        self.list = Some(revision);
        self
    }

    /// The memory the rows may grow to (`FoliageSettings::impostor_row_budget_mb`) and whether to thin
    /// the smallest plants when they are not enough (`thin_distant_impostors`).
    pub fn with_budget(mut self, mebibytes: u32, thin: bool) -> Self {
        self.row_limit = rows_in(mebibytes);
        self.shadow.set_row_limit(self.row_limit);
        self.thin = thin;
        self
    }

    /// The depth bands the plants are drawn in (`impostor_depth_bands`, 1 to [`IMPOSTOR_MAX_BANDS`]) and the
    /// frames of needing a quarter of the rows before they shrink (`impostor_row_shrink_frames`, 0: never).
    /// Draws the far plants as rectangles past the distance `sources` holds (`impostors.far_quad_distance`).
    pub fn with_far_quads(mut self, sources: helio_mesh_api::ImpostorSources) -> Self {
        self.far_quads = Some(sources);
        self
    }

    /// The plants lean in `sway`'s wind, their rows rewritten each frame while it blows.
    pub fn with_sway(mut self, sway: crate::StoredSway) -> Self {
        self.sway = sway;
        self
    }

    pub fn with_bands(mut self, bands: u32, shrink_after: u32) -> Self {
        self.bands = bands.clamp(1, IMPOSTOR_MAX_BANDS);
        self.shrink_after = shrink_after;
        self
    }

    /// Reports the cull's and the expansion's counters as `foliage.stored.*` frame stats (a 64 byte
    /// readback a frame or two late; the last values are reported every frame).
    pub fn with_stats(mut self, stats: &helio_core::FrameStats) -> Self {
        self.stats = Some(StoredStats {
            slots: STAT_NAMES.map(|name| stats.slot(name)),
            stats: stats.clone(),
            readbacks: helio_core::gpu_cache::ReadbackPool::new("Stored Foliage Stats Readback"),
            readback: None,
            last: [0; STAT_NAMES.len()],
            wanted_rows: 0,
            quiet_frames: 0,
            rows: 0,
        });
        self.shadow_stats = Some((
            stats.clone(),
            [
                stats.slot(helio_foliage_api::stats::STORED_SHADOW_PLANTS),
                stats.slot(helio_foliage_api::stats::STORED_SHADOW_ROWS),
                stats.slot(helio_foliage_api::stats::STORED_SHADOW_FACES),
                stats.slot(helio_foliage_api::stats::STORED_SHADOW_SUM),
            ],
        ));
        self
    }

    /// What the impostor drawer is offered (`helio_mesh_api::ImpostorSources::offer`).
    pub fn source(&self) -> Arc<StoredImpostorSource> {
        Arc::clone(&self.source)
    }

    /// What the mesh shadow drawer is offered (`helio_mesh_api::ShadowProxies::offer_source`): the
    /// stored plants as casters of the sun's shadow faces.
    pub fn shadow_source(&self) -> Arc<crate::stored_shadow::StoredShadowSource> {
        Arc::clone(&self.shadow)
    }

    /// What the impostor feature's sun tracer is offered (`helio_mesh_api::ShadowProxies::offer_traced`): the
    /// stored plants as traced casters, at most `limit` a build.
    pub fn traced_source(&self, limit: u32) -> Arc<crate::stored_traced::StoredTracedSource> {
        self.traced.set_limit(limit);
        Arc::clone(&self.traced)
    }
}

impl RenderPass for StoredExpandPass {
    fn name(&self) -> &'static str {
        "StoredFoliageExpand"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish_buffer(self.io.args, &self.buffers.args);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // Nothing is offered until this frame's lists are written.
        self.source.set(None);
        self.follow_layers(ctx.device, self.io.pools.lists_layers(ctx));
        let mut wanted = None;
        if let Some(stats) = self.stats.as_mut() {
            stats.rows = if self.held {
                self.buffers.instance_capacity
            } else {
                0
            };
            stats.follow();
        }
        if let Some(stats) = self.stats.as_mut().filter(|_| self.held) {
            // Rows grow to what the frame needed, a frame or two late: no plant is lost to a
            // fixed count below the memory budget.
            let (rows, quiet) = next_rows(
                self.buffers.instance_capacity,
                stats.wanted_rows,
                self.row_limit,
                stats.quiet_frames,
                self.shrink_after,
            );
            stats.quiet_frames = quiet;
            if rows != self.buffers.instance_capacity {
                log::info!(
                    "stored foliage impostors: rows {} -> {} ({} wanted, budget {})",
                    self.buffers.instance_capacity,
                    rows,
                    stats.wanted_rows,
                    self.row_limit
                );
                wanted = Some(rows);
            }
        }
        if let Some(rows) = wanted {
            self.set_rows(ctx.device, rows);
        }
        // Without the type table of a layer, the types' atlas keys or the resident atlases there
        // is nothing to look an atlas up with.
        self.active = [
            STORED_INSTANCES_BUFFER,
            STORED_CELLS_BUFFER,
            STORED_TYPES_BUFFER,
            STORED_TYPES_HANDLES.name(),
            STORED_TYPE_ATLAS.name(),
            IMPOSTOR_READY.name(),
        ]
        .iter()
        .all(|name| self.io.pools.handle(ctx, name).is_some())
            // No layer to draw: the cull lists nothing, so its last list is not read again.
            && self.io.pools.lists_layers(ctx);
        // The sun shadows' casters read the same pools: they are listed when the shadow drawer asks.
        self.limits_eye = self
            .io
            .pools
            .handle(ctx, STORED_LIMITED_ROWS.name())
            .map(|_| {
                let [x, y, z, _] = ctx.camera_data.position_near;
                let eye = ctx.world_origin + glam::DVec3::new(x.into(), y.into(), z.into());
                crate::clade_budget::held_within(
                    self.limits_eye,
                    eye,
                    crate::stored_shadow::LIMITS_EYE_STEP,
                )
            });
        let pools = if self.active {
            crate::stored_shadow::StoredShadowPools::of(|name| self.io.pools.handle(ctx, name)).map(
                |pools| crate::stored_shadow::StoredShadowPools {
                    limits_eye: self.limits_eye,
                    ..pools
                },
            )
        } else {
            None
        };
        self.traced.set_pools(pools.clone());
        self.shadow.set_pools(pools);
        if let Some((stats, slots)) = self.shadow_stats.as_ref() {
            stats.add(slots[0], u64::from(self.shadow.last_plants()));
            stats.add(slots[1], u64::from(self.shadow.rows()));
            let (faces, sum) = self.shadow.last_faces();
            stats.add(slots[2], u64::from(faces));
            stats.add(slots[3], u64::from(sum));
        }
        if self.active {
            self.far_split = self.far_quads.as_ref().map_or(0, |sources| {
                far_split(self.bands, sources.far_quad_distance())
            });
            let flags = if self.balance_by_width {
                BALANCE_BY_WIDTH_FLAG
            } else {
                0
            };
            let mut uniforms = StoredExpandUniforms {
                thin_pixels: self.live.get().thin_size.at(ctx.render_scale()),
                far_split: self.far_split,
                sway: self.sway.clock(ctx.time, ctx.time_delta),
                ..self.buffers.uniforms_banded(
                    self.visible_capacity,
                    self.thin,
                    origin_of(ctx.world_origin),
                    self.bands,
                )
            };
            uniforms.thin |= flags;
            ctx.write_buffer(&self.buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));
            // The revision is read in `execute`, after the cull has decided.
            self.frame_key = self
                .list
                .is_some()
                .then(|| (self.io.pools.signature(ctx), uniforms));
        } else {
            self.written_key = None;
        }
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
        ) = (
            pool(STORED_INSTANCES_BUFFER),
            pool(STORED_CELLS_BUFFER),
            pool(STORED_TYPES_BUFFER),
            pool(STORED_TYPES_HANDLES.name()),
            pool(STORED_TYPE_ATLAS.name()),
            pool(IMPOSTOR_READY.name()),
        )
        else {
            return Ok(());
        };
        // The pools can be replaced when they grow: rebuilt only then.
        let held = vec![
            visible.clone(),
            counters.clone(),
            instances,
            cells,
            types,
            type_handles,
            type_atlas,
            ready,
            self.sway.buffer(),
        ];
        let stale = self
            .bind_group
            .as_ref()
            .is_none_or(|(buffers, _)| buffers.iter().zip(&held).any(|(a, b)| a != b));
        if stale {
            self.written_key = None;
            let group = self.buffers.bind_group(
                ctx.device,
                &self.bgl,
                &StoredExpandInputs {
                    visible: &held[0],
                    counters: &held[1],
                    instances: &held[2],
                    cells: &held[3],
                    types: &held[4],
                    type_handles: &held[5],
                    type_atlas: &held[6],
                    ready: &held[7],
                    wind: Some(&held[8]),
                },
            );
            self.bind_group = Some((held, group));
        }
        let (_, group) = self.bind_group.as_ref().expect("built above");
        // The graphics encoder, after the cull's dispatches that wrote the list.
        let mut encoder = ctx.graphics_cmds();
        let key = self.frame_key.map(|(pools, uniforms)| {
            (
                self.list.as_ref().map_or(0, StoredListRevision::get),
                pools,
                uniforms,
            )
        });
        if key.is_none() || key != self.written_key {
            if ctx.gpu_scopes_enabled() {
                let mut scope = |cmds: &mut helio_core::CommandRecorder<'_>,
                                 name: &'static str,
                                 begins: bool| {
                    if begins {
                        ctx.begin_gpu_scope(cmds, name);
                    } else {
                        ctx.end_gpu_scope(cmds, name);
                    }
                };
                record_expand_scoped(
                    &mut encoder,
                    &self.stages,
                    group,
                    &self.buffers,
                    Some(&mut scope),
                );
            } else {
                record_expand(&mut encoder, &self.stages, group, &self.buffers);
            }
            self.written_key = key;
        }
        if let Some(stats) = self.stats.as_mut().filter(|stats| stats.readback.is_none()) {
            let buffer = stats.readbacks.get(ctx.device, 64);
            encoder.copy_buffer_to_buffer(&counters, 0, &buffer, 0, 32);
            encoder.copy_buffer_to_buffer(&self.buffers.work, 0, &buffer, 32, 32);
            stats.readback = Some((buffer, Arc::new(AtomicBool::new(false)), false));
        }
        self.source.set(Some(ImpostorSourceBuffers {
            instances: self.buffers.instances.clone(),
            visible: self.buffers.visible.clone(),
            args: self.buffers.args.clone(),
            slots: IMPOSTOR_MAX_SLOTS,
            bands: self.bands,
            near_bands: near_bands_of(self.bands, self.far_split),
        }));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_are_held_only_with_a_stored_layer() {
        let (device, _queue) = crate::test_device::noop();
        let mut pass = StoredExpandPass::new(&device, 4096);
        pass.follow_layers(&device, false);
        assert_eq!(pass.buffers.instance_capacity, 1);
        pass.follow_layers(&device, true);
        assert_eq!(pass.buffers.instance_capacity, 4096);
        // What a view of many plants grew to goes with them, and it starts again as it did.
        pass.set_rows(&device, 8192);
        for _ in 0..crate::stored_hold::RELEASE_AFTER_FRAMES {
            assert_eq!(pass.buffers.instance_capacity, 8192);
            pass.follow_layers(&device, false);
        }
        assert_eq!(pass.buffers.instance_capacity, 1);
        pass.follow_layers(&device, true);
        assert_eq!(pass.buffers.instance_capacity, 4096);
    }

    #[test]
    fn a_list_is_dispatched_a_lane_a_plant_within_the_dimension_limit() {
        assert_eq!(dispatch_of(0), [0, 1, 1]);
        assert_eq!(dispatch_of(1), [1, 1, 1]);
        assert_eq!(dispatch_of(64), [1, 1, 1]);
        assert_eq!(dispatch_of(65), [2, 1, 1]);
        // The cull's whole list: 65536 groups do not fit along x.
        let [x, y, z] = dispatch_of(helio_foliage_api::VISIBLE_CAPACITY);
        assert_eq!((x, y, z), (65535, 2, 1));
        assert!(x * y * WORKGROUP >= helio_foliage_api::VISIBLE_CAPACITY);
    }

    #[test]
    fn the_work_buffer_holds_a_header_four_words_an_entry_and_the_size_tables() {
        assert_eq!(WORK_HEADER_WORDS, 8);
        let entries = IMPOSTOR_MAX_SLOTS * IMPOSTOR_MAX_BANDS;
        assert_eq!(MAX_ENTRIES, entries);
        assert_eq!(
            work_bytes(),
            4 * u64::from(8 + 4 * entries + 2 * 16 + 2 * 64)
        );
        assert_eq!(TAIL_WORD, 8 + 4 * entries);
    }

    #[test]
    fn rows_shrink_only_after_a_long_quiet_spell_and_to_what_is_needed() {
        let big = 1 << 20;
        // A frame that needs a third: nothing counted. Under a quarter: counted, nothing changes yet.
        assert_eq!(
            next_rows(big, big / 3, u32::MAX, 5, SHRINK_AFTER_FRAMES),
            (big, 0)
        );
        let mut quiet = 0;
        let mut rows = big;
        let mut frames = 0;
        while rows == big {
            (rows, quiet) = next_rows(rows, 186_000, u32::MAX, quiet, SHRINK_AFTER_FRAMES);
            frames += 1;
            assert!(frames <= SHRINK_AFTER_FRAMES, "never shrank");
        }
        assert_eq!(frames, SHRINK_AFTER_FRAMES);
        assert_eq!(
            rows,
            1 << 18,
            "186,000 and a quarter to spare, as a power of two"
        );
        // A frame needing more breaks the spell, and growing is at once.
        assert_eq!(
            next_rows(big, 300_000, u32::MAX, 599, SHRINK_AFTER_FRAMES),
            (big, 0)
        );
        assert_eq!(
            next_rows(1 << 18, 600_000, u32::MAX, 10, SHRINK_AFTER_FRAMES),
            (1 << 20, 0)
        );
        // Never below the start, and never a shrink that does not shrink.
        assert_eq!(
            next_rows(
                1 << 18,
                0,
                u32::MAX,
                SHRINK_AFTER_FRAMES,
                SHRINK_AFTER_FRAMES
            ),
            (DEFAULT_INSTANCE_CAPACITY, 0)
        );
        assert_eq!(
            next_rows(
                DEFAULT_INSTANCE_CAPACITY,
                0,
                u32::MAX,
                10_000,
                SHRINK_AFTER_FRAMES
            ),
            (DEFAULT_INSTANCE_CAPACITY, 0)
        );
        // A shorter delay shrinks sooner; 0 never shrinks.
        assert_eq!(
            next_rows(big, 1000, u32::MAX, 59, 60),
            (DEFAULT_INSTANCE_CAPACITY, 0)
        );
        assert_eq!(next_rows(big, 1000, u32::MAX, 1_000_000, 0), (big, 0));
    }

    #[test]
    fn rows_grow_to_the_need_within_the_budget_and_never_shrink() {
        let start = DEFAULT_INSTANCE_CAPACITY;
        assert_eq!(
            grown_rows(start, start, u32::MAX),
            start,
            "a frame that fits changes nothing"
        );
        assert_eq!(grown_rows(start, 0, u32::MAX), start);
        // 505k plants and a quarter to spare: the next power of two.
        assert_eq!(grown_rows(start, 505_439, u32::MAX), 1 << 20);
        assert_eq!(grown_rows(start, start + 1, u32::MAX), 1 << 18);
        // The budget stops it, and a smaller budget than the rows held keeps them.
        assert_eq!(grown_rows(start, 505_439, 300_000), 300_000);
        assert_eq!(grown_rows(1 << 20, 505_439, 300_000), 1 << 20);
        assert_eq!(grown_rows(1 << 20, 10, u32::MAX), 1 << 20);
    }

    #[test]
    fn a_memory_budget_is_rows_of_a_row_and_a_visible_entry() {
        assert_eq!(ROW_BYTES, 212);
        // 256 MiB: 1.26 million plants, enough for the centre of the 10 km forest (505k) twice.
        assert_eq!(rows_in(256), (256u64 * 1024 * 1024 / 212) as u32);
        assert!(rows_in(256) > 1_000_000);
        // Never below what the pass starts with.
        assert_eq!(rows_in(1), DEFAULT_INSTANCE_CAPACITY);
    }

    #[test]
    fn the_stats_are_the_cull_counters_and_the_expansion_words_in_order() {
        // StoredCounters: visible, overflow, cells, cells tested, tested, near, far.
        let counters = [40, 3, 5, 6390, 900, 1, 39, 0];
        let mut work = [0u32; 8];
        work[W_THINNED as usize] = 4;
        work[W_OVERFLOW as usize] = 2;
        work[W_LISTED as usize] = 30;
        work[W_NO_ATLAS as usize] = 9;
        let values = stat_values(counters, work, 131_072);
        assert_eq!(values, [40, 900, 5, 6390, 39, 1, 5, 30, 9, 4, 131_072]);
        assert_eq!(values.len(), STAT_NAMES.len());
        let mut names = STAT_NAMES.to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), STAT_NAMES.len(), "no two stats share a name");
    }

    #[test]
    fn a_type_atlas_row_is_sixteen_bytes() {
        assert_eq!(
            std::mem::size_of::<helio_foliage_api::StoredTypeAtlas>(),
            16
        );
    }
}
