//! Stored foliage as casters of the sun tracer (`helio_mesh_api::TracedCasterSource`).
//!
//! The impostor feature traces the sun's shadow of impostor casters per pixel, against a grid of casters built
//! across the sun (crown over crown and crown over ground, each tree's own atlas marched along the ray: the
//! references' shadow). Its grid lists instance rows, and a stored plant has none, so on every frame the grid
//! builds (the window round the eye moved 512 m, the sun, the plants or the atlases changed) it asks this
//! source to add the plants in its window as placed casters (`shaders/stored_traced.wgsl`: the plant's own
//! position, turn and scale and its type's atlas slot, `helio_mesh_api::TRACED_PLACED`). Nothing is done on the
//! frames between: the cost is one lane a plant of the window's cells on a building frame, and 64 bytes a plant
//! the window holds.
//!
//! Where the sun's maps shadow the surfaces, the plants cast only through the tracer: the stored plants are not
//! offered to the sun's shadow faces (`StoredShadowSource`), so no plant shades twice. Where rays shadow the
//! surfaces, the faces take them as well, for the maps' other readers (fog, flare, transparency):
//! [`crate::stored_sun_shadows`].

use std::sync::{Arc, Mutex, MutexGuard};

use bytemuck::{Pod, Zeroable};
use helio_foliage_api::{StoredInstance, MAX_CELLS_PER_LAYER};
use helio_mesh_api::{TracedCasterSource, TracedGather, IMPOSTOR_MAX_SLOTS};

use crate::stored_pass::CELL_CAPACITY;
use crate::stored_shadow::StoredShadowPools;

const WORKGROUP: u32 = 64;

/// The snippets `stored_traced.wgsl` is compiled with.
pub const STORED_TRACED_SNIPPETS: [helio_core::shader::ShaderSnippet; 7] = [
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_mesh_api::DRAW_ROWS_SNIPPET,
    helio_mesh_api::REPRESENTATION_ROWS_SNIPPET,
    helio_mesh_api::TRACED_SHADOWS_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_TRACED_SOURCE: &str = include_str!("../shaders/stored_traced.wgsl");

/// Mirrors `TracedParams` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct StoredTracedParams {
    pub layer_count: u32,
    pub cell_capacity: u32,
    pub slot_count: u32,
    pub _pad: u32,
    pub origin: [f32; 4],
    pub eye: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredTracedParams>() == 48);

/// The bind group layout of `stored_traced.wgsl`: the params, nine read pools, the grid's frame and dispatch
/// words (read), the grid's counters, cells and casters, the cell list and its dispatch (written).
pub fn traced_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
    entries.extend((1..=11).map(|binding| {
        entry(
            binding,
            wgpu::BufferBindingType::Storage { read_only: true },
        )
    }));
    entries.extend((12..=16).map(|binding| {
        entry(
            binding,
            wgpu::BufferBindingType::Storage { read_only: false },
        )
    }));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage Traced Casters BGL"),
        entries: &entries,
    })
}

/// The three stages' pipelines.
pub struct StoredTracedStages {
    pub begin: wgpu::ComputePipeline,
    pub cells: wgpu::ComputePipeline,
    pub plants: wgpu::ComputePipeline,
}

/// The stages' pipelines over `bgl`.
pub fn traced_pipelines(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> StoredTracedStages {
    let module = helio_core::shader::module_with(
        device,
        "Stored Foliage Traced Casters Shader",
        STORED_TRACED_SOURCE,
        &STORED_TRACED_SNIPPETS,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Stored Foliage Traced Casters Layout"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let pipeline = |entry_point: &str| {
        helio_core::shader::create_compute_pipeline(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            },
        )
    };
    StoredTracedStages {
        begin: pipeline("cs_begin"),
        cells: pipeline("cs_cells"),
        plants: pipeline("cs_plants"),
    }
}

/// What the gather works in. Made on the first gather.
struct Resources {
    stages: StoredTracedStages,
    bgl: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    cell_list: wgpu::Buffer,
    cell_args: wgpu::Buffer,
    cell_dispatch: wgpu::Buffer,
    group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
}

impl Resources {
    fn new(device: &wgpu::Device) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let bgl = traced_layout(device);
        Self {
            stages: traced_pipelines(device, &bgl),
            params: buffer(
                "Stored Foliage Traced Params",
                std::mem::size_of::<StoredTracedParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            cell_list: buffer(
                "Stored Foliage Traced Cell List",
                u64::from(CELL_CAPACITY) * 8,
                wgpu::BufferUsages::STORAGE,
            ),
            cell_args: buffer(
                "Stored Foliage Traced Cell Args",
                16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            cell_dispatch: buffer(
                "Stored Foliage Traced Cell Dispatch",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            bgl,
            group: None,
        }
    }
}

struct Inner {
    pools: Option<StoredShadowPools>,
    resources: Option<Resources>,
    /// Most plants one build lists (`FoliageSettings::traced_shadow_casters`).
    limit: u32,
    /// Moves when the pools change.
    revision: u64,
}

/// The stored foliage's casters of the sun tracer ([`TracedCasterSource`]).
pub struct StoredTracedSource {
    inner: Mutex<Inner>,
}

impl StoredTracedSource {
    /// A source that lists at most `limit` plants a build.
    pub fn new(limit: u32) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                pools: None,
                resources: None,
                limit,
                revision: 0,
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Takes the frame's pools (`None`: nothing to list). A change of any moves the revision, so the grid is
    /// built again.
    pub fn set_pools(&self, pools: Option<StoredShadowPools>) {
        let mut inner = self.lock();
        if inner.pools != pools {
            inner.revision += 1;
            inner.pools = pools;
        }
    }

    /// The most plants a build lists.
    pub fn set_limit(&self, limit: u32) {
        let mut inner = self.lock();
        if inner.limit != limit {
            inner.limit = limit;
            inner.revision += 1;
        }
    }
}

impl TracedCasterSource for StoredTracedSource {
    fn revision(&self) -> u64 {
        self.lock().revision
    }

    fn capacity(&self) -> u32 {
        let inner = self.lock();
        // No more than the pools hold, nor than the limit.
        inner.pools.as_ref().map_or(0, |pools| {
            let plants =
                (pools.instances.size() / std::mem::size_of::<StoredInstance>() as u64) as u32;
            plants.min(inner.limit)
        })
    }

    fn gather(&self, cmds: &mut helio_core::CommandRecorder<'_>, grid: &TracedGather<'_>) {
        let mut inner = self.lock();
        let inner = &mut *inner;
        let Some(pools) = inner.pools.as_ref() else {
            return;
        };
        let layers = pools.layer_count();
        if layers == 0 {
            return;
        }
        let device = grid.device;
        let resources = inner
            .resources
            .get_or_insert_with(|| Resources::new(device));
        let params = StoredTracedParams {
            layer_count: layers,
            cell_capacity: CELL_CAPACITY,
            slot_count: IMPOSTOR_MAX_SLOTS,
            _pad: 0,
            origin: grid.origin,
            eye: crate::stored_shadow::limits_eye(pools.limits_eye, grid.origin),
        };
        (grid.write)(&resources.params, 0, bytemuck::bytes_of(&params));
        let held = vec![
            resources.params.clone(),
            pools.instances.clone(),
            pools.instance_handles.clone(),
            pools.cells.clone(),
            pools.cell_handles.clone(),
            pools.types.clone(),
            pools.type_handles.clone(),
            pools.type_atlas.clone(),
            pools.ready.clone(),
            pools.layer_rows.clone(),
            grid.frame.clone(),
            grid.dispatches.clone(),
            grid.counts.clone(),
            grid.cells.clone(),
            grid.trees.clone(),
            resources.cell_list.clone(),
            resources.cell_args.clone(),
        ];
        if resources
            .group
            .as_ref()
            .is_none_or(|(buffers, _)| *buffers != held)
        {
            let entries: Vec<_> = held
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Stored Foliage Traced Casters BG"),
                layout: &resources.bgl,
                entries: &entries,
            });
            resources.group = Some((held, group));
        }
        let Some((_, group)) = resources.group.as_ref() else {
            return;
        };
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Stored Foliage Traced Cells"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, group, &[]);
            pass.set_pipeline(&resources.stages.begin);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&resources.stages.cells);
            pass.dispatch_workgroups(MAX_CELLS_PER_LAYER.div_ceil(WORKGROUP), layers, 1);
        }
        // The next stage's dispatch, copied: a buffer the stages write as storage cannot be their indirect
        // arguments.
        cmds.copy_buffer_to_buffer(&resources.cell_args, 0, &resources.cell_dispatch, 0, 16);
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Stored Foliage Traced Plants"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, group, &[]);
        pass.set_pipeline(&resources.stages.plants);
        pass.dispatch_workgroups_indirect(&resources.cell_dispatch, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parameters_are_the_shader_s_forty_eight_bytes() {
        assert_eq!(std::mem::size_of::<StoredTracedParams>(), 48);
        assert_eq!(std::mem::offset_of!(StoredTracedParams, origin), 16);
        assert_eq!(std::mem::offset_of!(StoredTracedParams, eye), 32);
    }

    #[test]
    fn the_tracer_s_slots_fit_the_impostor_slots() {
        const { assert!(helio_mesh_api::TRACED_SLOTS <= IMPOSTOR_MAX_SLOTS) };
    }
}
