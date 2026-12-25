//! The stored Clade plants as cluster casters of the sun's shadow faces
//! ([`ClusterCasterSource`], the project's `clade.shadow_source` set to geometry).
//!
//! The main view's composed rows are cut by its frustum, so the casters are a second expansion of
//! their own: the composed plants within the impostor switch's distance of a held eye point, with no
//! frustum test (`shaders/stored_clade_casters.wgsl`), expanded by `stored_vg.wgsl` into buffers of
//! its own with every placement written. The shadow drawer's cluster caster draws them into the
//! sun's static faces, and the impostor listing (`stored_shadow.rs`) leaves the same plants out
//! (`shaders/stored_clade_caster.wgsl`), so a plant casts once.
//!
//! Plants do not lean in the static layer, so the set changes only when the eye has moved
//! [`CASTER_EYE_STEP`], the pools change or the buffers grow. It is listed then, once, ahead of the
//! faces that hold it, and kept.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use bytemuck::{Pod, Zeroable};
use helio_foliage_api::{MAX_CELLS_PER_LAYER, MAX_LAYERS};
use helio_mesh_api::{ClusterCasterSource, PublishedCasters, ShadowSourceFrame};

use crate::stored_pass::CELL_CAPACITY;
use crate::stored_vg::{
    grown_capacities, record_vg, row_limits, vg_layout, vg_pipelines, RowLimits, StoredVgBuffers,
    StoredVgInputs, StoredVgStages, MIN_INSTANCES, MIN_JOBS, MIN_OBJECTS, PROXY_MAX_ERROR_PIXELS,
    VG_W_INSTANCES, VG_W_JOBS, VG_W_OBJECTS, WORK_WORDS,
};

/// How far the eye moves before the casters are listed again around it, in metres. The sun's static
/// faces that hold them are drawn again with it.
pub const CASTER_EYE_STEP: f64 = 8.0;

/// Plants the list starts with room for.
const MIN_PLANTS: u32 = 4096;
const WORKGROUP: u32 = 64;
const COUNTER_BYTES: u64 = 32;
/// Work words read back, from [`VG_W_INSTANCES`]: instances, object rows, ... jobs.
const READBACK_WORDS: u32 = VG_W_JOBS - VG_W_INSTANCES + 1;
const _: () = assert!(VG_W_INSTANCES + READBACK_WORDS <= WORK_WORDS);

/// The snippets `stored_clade_casters.wgsl` (and the impostor listing's test) is compiled with.
pub const CLADE_CASTER_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use helio_foliage_clade_caster",
    "../shaders/stored_clade_caster.wgsl"
);

/// The snippets `stored_clade_casters.wgsl` is compiled with.
pub const STORED_CLADE_CASTERS_SNIPPETS: [helio_core::shader::ShaderSnippet; 10] = [
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_foliage_api::STORED_GEOMETRY_SNIPPET,
    helio_foliage_api::STORED_LAYERS_SNIPPET,
    helio_mesh_api::OWNED_GEOMETRY_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
    helio_mesh_api::OWNED_COMPOSED_SNIPPET,
    helio_mesh_api::REPRESENTATION_SNIPPET,
    CLADE_CASTER_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_CLADE_CASTERS_SOURCE: &str = include_str!("../shaders/stored_clade_casters.wgsl");

/// Mirrors `CladeListParams` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct CladeListParams {
    layer_count: u32,
    visible_capacity: u32,
    cell_capacity: u32,
    view_height: f32,
    origin: [f32; 4],
    eye: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<CladeListParams>() == 48);

/// The buffers the casters are listed and expanded from, as the virtual-geometry expansion holds
/// them this frame.
#[derive(Clone, PartialEq)]
pub struct CladeCasterPools {
    pub instances: wgpu::Buffer,
    pub instance_handles: wgpu::Buffer,
    pub cells: wgpu::Buffer,
    pub cell_handles: wgpu::Buffer,
    pub types: wgpu::Buffer,
    pub type_handles: wgpu::Buffer,
    pub type_geometry: wgpu::Buffer,
    pub layer_rows: wgpu::Buffer,
    pub layer_flags: wgpu::Buffer,
    pub layer_flag_handles: wgpu::Buffer,
    pub owned_geometry: wgpu::Buffer,
    pub sections: wgpu::Buffer,
    pub owned_composed: wgpu::Buffer,
    pub placements: wgpu::Buffer,
    pub composed_parts: wgpu::Buffer,
    pub cameras: wgpu::Buffer,
}

/// What a frame's casters are listed from.
#[derive(Clone, PartialEq)]
pub struct CladeCasterInputs {
    pub pools: CladeCasterPools,
    /// A signature of the pools' contents (they are rewritten in place).
    pub content_signature: u64,
    /// The view's height in pixels and the impostor switch's size in them.
    pub view_height: f32,
    pub switch_pixels: f32,
    /// The view's vertical projection scale: it sets where the switch is.
    pub proj_scale: f32,
    /// The frame's world origin.
    pub origin: [f32; 4],
    /// The eye the casters are around, world space, held for [`CASTER_EYE_STEP`].
    pub eye: glam::DVec3,
}

impl CladeCasterInputs {
    /// The held eye in the frame's space, with the switch size.
    fn eye_param(&self) -> [f32; 4] {
        let origin = glam::Vec4::from_array(self.origin).truncate().as_dvec3();
        (self.eye - origin)
            .as_vec3()
            .extend(self.switch_pixels)
            .to_array()
    }
}

/// What the impostor listing needs to leave the cluster casters out.
pub(crate) struct CladeSkip {
    pub type_geometry: wgpu::Buffer,
    pub owned_geometry: wgpu::Buffer,
    pub owned_composed: wgpu::Buffer,
    pub layer_flags: wgpu::Buffer,
    pub layer_flag_handles: wgpu::Buffer,
    pub cameras: wgpu::Buffer,
    /// The held eye in the frame's space, with the switch size.
    pub eye: [f32; 4],
    pub view_height: f32,
}

struct Resources {
    begin: wgpu::ComputePipeline,
    cells: wgpu::ComputePipeline,
    plants: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    cell_list: wgpu::Buffer,
    cell_args: wgpu::Buffer,
    cell_dispatch: wgpu::Buffer,
    counters: wgpu::Buffer,
    visible: wgpu::Buffer,
    visible_capacity: u32,
    vg_bgl: wgpu::BindGroupLayout,
    vg_stages: StoredVgStages,
    vg: StoredVgBuffers,
    limits: RowLimits,
    readbacks: helio_core::gpu_cache::ReadbackPool,
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn visible_buffer(device: &wgpu::Device, plants: u32) -> wgpu::Buffer {
    buffer(
        device,
        "Clade Casters Plants",
        u64::from(plants) * std::mem::size_of::<helio_foliage_api::StoredVisible>() as u64,
        wgpu::BufferUsages::STORAGE,
    )
}

/// The bind group layout of `stored_clade_casters.wgsl`.
fn list_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: match binding {
                0 => wgpu::BufferBindingType::Uniform,
                _ => wgpu::BufferBindingType::Storage {
                    read_only: binding < 14,
                },
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Clade Casters BGL"),
        entries: &std::array::from_fn::<_, 18, _>(|binding| entry(binding as u32)),
    })
}

impl Resources {
    fn new(device: &wgpu::Device) -> Self {
        let bgl = list_layout(device);
        let module = helio_core::shader::module_with(
            device,
            "Clade Casters Shader",
            STORED_CLADE_CASTERS_SOURCE,
            &STORED_CLADE_CASTERS_SNIPPETS,
        );
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Clade Casters Layout"),
            bind_group_layouts: &[Some(&bgl)],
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
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let vg_bgl = vg_layout(device);
        let limits = device.limits();
        Self {
            begin: pipeline("cs_begin"),
            cells: pipeline("cs_cells"),
            plants: pipeline("cs_plants"),
            bgl,
            params: buffer(
                device,
                "Clade Casters Params",
                std::mem::size_of::<CladeListParams>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            cell_list: buffer(
                device,
                "Clade Casters Cells",
                u64::from(CELL_CAPACITY) * 8,
                wgpu::BufferUsages::STORAGE,
            ),
            cell_args: buffer(device, "Clade Casters Cell Args", 16, storage),
            cell_dispatch: buffer(
                device,
                "Clade Casters Cell Dispatch",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            counters: buffer(device, "Clade Casters Counters", COUNTER_BYTES, storage),
            visible: visible_buffer(device, MIN_PLANTS),
            visible_capacity: MIN_PLANTS,
            vg_stages: vg_pipelines(device, &vg_bgl),
            vg_bgl,
            vg: StoredVgBuffers::with_jobs(device, MIN_INSTANCES, MIN_OBJECTS, MIN_JOBS),
            limits: row_limits(
                limits.max_storage_buffer_binding_size,
                limits.max_buffer_size,
            ),
            readbacks: helio_core::gpu_cache::ReadbackPool::new("Clade Casters Readback"),
        }
    }
}

/// What a listing asked for, read back a frame or two after it.
struct Readback {
    buffer: helio_core::gpu_cache::PooledBuffer,
    ready: Arc<AtomicBool>,
    mapping: bool,
}

/// The rows the last listing asked for, where more than it had.
#[derive(Clone, Copy, Default)]
struct Wanted {
    plants: u32,
    instances: u32,
    objects: u32,
    jobs: u32,
}

#[derive(Default)]
struct Inner {
    inputs: Option<CladeCasterInputs>,
    /// The held eye, kept while the inputs are set.
    held_eye: Option<glam::DVec3>,
    resources: Option<Resources>,
    readback: Option<Readback>,
    wanted: Wanted,
    /// Moves when the inputs or the buffers change; the listing made last is of `listed`.
    revision: u64,
    listed: Option<u64>,
}

/// The stored foliage's cluster casters ([`ClusterCasterSource`]).
#[derive(Default)]
pub struct StoredCladeCasters {
    inner: Mutex<Inner>,
}

impl StoredCladeCasters {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The eye the casters are listed around, for a view's eye at `eye`.
    pub fn held_eye(&self, eye: glam::DVec3) -> glam::DVec3 {
        let mut inner = self.lock();
        let held = crate::clade_budget::held_within(inner.held_eye, eye, CASTER_EYE_STEP);
        inner.held_eye = Some(held);
        held
    }

    /// Takes what this frame's casters are listed from (`None`: there are none, or the setting is
    /// off). A change moves [`ClusterCasterSource::revision`].
    pub fn set_inputs(&self, inputs: Option<CladeCasterInputs>) {
        let mut inner = self.lock();
        if inner.inputs != inputs {
            inner.revision += 1;
            inner.inputs = inputs;
        }
    }

    /// What the impostor listing leaves out, while the casters of the current inputs are listed.
    pub(crate) fn skip(&self) -> Option<CladeSkip> {
        let inner = self.lock();
        let inputs = inner
            .inputs
            .as_ref()
            .filter(|_| inner.listed == Some(inner.revision))?;
        let pools = &inputs.pools;
        Some(CladeSkip {
            type_geometry: pools.type_geometry.clone(),
            owned_geometry: pools.owned_geometry.clone(),
            owned_composed: pools.owned_composed.clone(),
            layer_flags: pools.layer_flags.clone(),
            layer_flag_handles: pools.layer_flag_handles.clone(),
            cameras: pools.cameras.clone(),
            eye: inputs.eye_param(),
            view_height: inputs.view_height,
        })
    }

    /// Takes the last listing's totals once they are mapped, and asks for another listing where it
    /// wanted more rows than it had.
    fn follow(&self, inner: &mut Inner) {
        let Some(readback) = inner.readback.as_mut() else {
            return;
        };
        if !readback.mapping {
            readback.buffer.map_read(Arc::clone(&readback.ready));
            readback.mapping = true;
            return;
        }
        if !readback.ready.load(Ordering::Acquire) {
            return;
        }
        let bytes = COUNTER_BYTES + u64::from(READBACK_WORDS) * 4;
        let words: Vec<u32> = readback
            .buffer
            .slice(..bytes)
            .get_mapped_range()
            .map(|view| bytemuck::pod_collect_to_vec::<u8, u32>(&view))
            .unwrap_or_default();
        readback.buffer.unmap();
        inner.readback = None;
        let Some(resources) = inner.resources.as_ref() else {
            return;
        };
        let work = |word: u32| {
            words
                .get((COUNTER_BYTES as u32 / 4 + word - VG_W_INSTANCES) as usize)
                .copied()
                .unwrap_or(0)
        };
        let (limits, vg) = (resources.limits, &resources.vg);
        let wanted = Wanted {
            // Word 0 of the listing's counters counts every plant, listed or not.
            plants: words.first().copied().unwrap_or(0),
            instances: work(VG_W_INSTANCES).min(limits.instances),
            objects: work(VG_W_OBJECTS).min(limits.objects),
            jobs: work(VG_W_JOBS).min(limits.jobs),
        };
        if wanted.plants > resources.visible_capacity
            || wanted.instances > vg.instance_capacity
            || wanted.objects > vg.object_capacity
            || wanted.jobs > vg.job_capacity
        {
            inner.wanted = wanted;
            inner.revision += 1;
        }
    }
}

impl Resources {
    /// Grows to what the last listing asked for.
    fn grow(&mut self, device: &wgpu::Device, wanted: Wanted) {
        if wanted.plants > self.visible_capacity {
            self.visible_capacity = wanted.plants.next_power_of_two();
            self.visible = visible_buffer(device, self.visible_capacity);
        }
        let held = (self.vg.instance_capacity, self.vg.object_capacity);
        let (instances, objects) = grown_capacities(held, wanted.instances, wanted.objects);
        let (instances, objects) = (
            instances.min(self.limits.instances),
            objects.min(self.limits.objects),
        );
        let jobs = if wanted.jobs > self.vg.job_capacity {
            wanted.jobs.next_power_of_two().min(self.limits.jobs)
        } else {
            self.vg.job_capacity
        };
        if (instances, objects, jobs) != (held.0, held.1, self.vg.job_capacity) {
            self.vg = StoredVgBuffers::with_jobs(device, instances, objects, jobs);
        }
    }

    /// Records the listing and its expansion of `inputs`.
    fn record(
        &mut self,
        frame: &ShadowSourceFrame<'_>,
        cmds: &mut helio_core::CommandRecorder<'_>,
        inputs: &CladeCasterInputs,
    ) {
        let device = frame.device;
        let p = &inputs.pools;
        let eye = inputs.eye_param();
        let layers = ((p.layer_rows.size() / 4).saturating_sub(1) as u32).min(MAX_LAYERS);
        let params = CladeListParams {
            layer_count: layers,
            visible_capacity: self.visible_capacity,
            cell_capacity: CELL_CAPACITY,
            view_height: inputs.view_height,
            origin: inputs.origin,
            eye,
        };
        (frame.write)(&self.params, 0, bytemuck::bytes_of(&params));
        let held = [
            &self.params,
            &p.instances,
            &p.instance_handles,
            &p.cells,
            &p.cell_handles,
            &p.types,
            &p.type_handles,
            &p.layer_rows,
            &p.layer_flags,
            &p.layer_flag_handles,
            &p.type_geometry,
            &p.owned_geometry,
            &p.owned_composed,
            &p.cameras,
            &self.cell_list,
            &self.cell_args,
            &self.counters,
            &self.visible,
        ];
        let entries: Vec<_> = held
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let list = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Clade Casters BG"),
            layout: &self.bgl,
            entries: &entries,
        });
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Clade Casters Cells"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &list, &[]);
            pass.set_pipeline(&self.begin);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.cells);
            pass.dispatch_workgroups(MAX_CELLS_PER_LAYER.div_ceil(WORKGROUP), layers.max(1), 1);
        }
        cmds.copy_buffer_to_buffer(&self.cell_args, 0, &self.cell_dispatch, 0, 16);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Clade Casters Plants"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &list, &[]);
            pass.set_pipeline(&self.plants);
            pass.dispatch_workgroups_indirect(&self.cell_dispatch, 0);
        }

        // Every placement is written (`eye.w`): the faces test them, not the camera.
        let mut uniforms = self.vg.uniforms_in(self.visible_capacity, inputs.origin);
        uniforms.screen_height = inputs.view_height as u32;
        uniforms.limits = [inputs.view_height, PROXY_MAX_ERROR_PIXELS, 0.0, 0.0];
        uniforms.eye = [eye[0], eye[1], eye[2], 1.0];
        (frame.write)(&self.vg.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let group = self.vg.bind_group(
            device,
            &self.vg_bgl,
            &StoredVgInputs {
                visible: &self.visible,
                counters: &self.counters,
                instances: &p.instances,
                cells: &p.cells,
                types: &p.types,
                type_handles: &p.type_handles,
                type_geometry: &p.type_geometry,
                layer_flags: &p.layer_flags,
                layer_flag_handles: &p.layer_flag_handles,
                owned_geometry: &p.owned_geometry,
                sections: &p.sections,
                owned_composed: Some(&p.owned_composed),
                placements: Some(&p.placements),
                cameras: &p.cameras,
                hiz: None,
                near_list: None,
                wind: None,
            },
        );
        record_vg(cmds, &self.vg_stages, &group, &self.vg);
    }
}

impl ClusterCasterSource for StoredCladeCasters {
    fn revision(&self) -> u64 {
        let mut inner = self.lock();
        self.follow(&mut inner);
        inner.revision
    }

    fn casters(
        &self,
        frame: &ShadowSourceFrame<'_>,
        cmds: &mut helio_core::CommandRecorder<'_>,
    ) -> Option<PublishedCasters> {
        let mut inner = self.lock();
        let inner = &mut *inner;
        let inputs = inner.inputs.clone()?;
        let resources = inner
            .resources
            .get_or_insert_with(|| Resources::new(frame.device));
        if inner.listed != Some(inner.revision) {
            resources.grow(frame.device, std::mem::take(&mut inner.wanted));
            resources.record(frame, cmds, &inputs);
            inner.listed = Some(inner.revision);
            if inner.readback.is_none() {
                let buffer = resources.readbacks.get(
                    frame.device,
                    COUNTER_BYTES + u64::from(READBACK_WORDS) * 4,
                );
                cmds.copy_buffer_to_buffer(&resources.counters, 0, &buffer, 0, COUNTER_BYTES);
                cmds.copy_buffer_to_buffer(
                    &resources.vg.work,
                    u64::from(VG_W_INSTANCES) * 4,
                    &buffer,
                    COUNTER_BYTES,
                    u64::from(READBACK_WORDS) * 4,
                );
                inner.readback = Some(Readback {
                    buffer,
                    ready: Arc::new(AtomicBool::new(false)),
                    mapping: false,
                });
            }
        }
        Some(PublishedCasters {
            instances: resources.vg.instances.clone(),
            objects: resources.vg.objects.clone(),
            composed_parts: inputs.pools.composed_parts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_listing_shader_validates() {
        let resolved = helio_core::shader::resolve_with(
            STORED_CLADE_CASTERS_SOURCE,
            &STORED_CLADE_CASTERS_SNIPPETS,
        );
        let module = naga::front::wgsl::parse_str(&resolved)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&resolved)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }
}
