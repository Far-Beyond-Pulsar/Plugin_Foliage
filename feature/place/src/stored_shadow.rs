//! Stored foliage as casters of the sun's shadow faces.
//!
//! The mesh shadow drawer lists the casters of a face from the object batch, and a stored plant
//! has no entity, so it never reaches a face. The drawer asks every [`ShadowCasterSource`] offered
//! to it for the plants each static face it draws reaches (`helio_mesh_api::ShadowProxies::sources`),
//! one face at a time, and draws them with the impostor shadow caster inside the face's own
//! depth pass: the plant is its atlas, marched along the light's ray, as an entity's impostor
//! is where the face takes a proxy.
//!
//! A face is listed in two steps on the encoder, ahead of its pass (`shaders/stored_shadow.wgsl`):
//! the cells and plants its frustum reaches are written as the cull's own list (`StoredVisible`,
//! every plant far), then the impostor expansion (`stored_expand.wgsl`, one depth band, no
//! thinning) turns the list into instance rows and one indirect draw a resident atlas slot.
//! The next face reuses the buffers, so memory is one face's, not every face's, and cost follows
//! the plants a serviced face reaches, never the file's plant count. A face the shadow drawer
//! keeps cached is not listed again; [`ShadowCasterSource::revision`] moves when what it holds
//! changes, and the drawer redraws its faces.
//!
//! Rows grow to what the busiest face needed (read back, a frame or two late), up to the
//! impostor rows' memory budget; a plant past the rows is dropped and counted, as the drawn
//! impostors are.
//!
//! Which way the plants cast is [`stored_sun_shadows`]: through the impostor tracer (a term the
//! lighting multiplies into the sun), into these faces, or both. Both only while rays shadow the
//! sun's surfaces, so the faces are read by the maps' other readers alone (volumetric fog, flare
//! occlusion, transparent surfaces) and no surface counts a plant twice. The faces exist only while
//! one of those demands them (`helio_light_api::SUN_SHADOW_MAPS`); a plant is listed into a face's
//! cached static layer, so it costs anything only when the sun or the cascade's window moves.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use bytemuck::{Pod, Zeroable};
use helio_foliage_api::{
    MAX_CELLS_PER_LAYER, MAX_LAYERS, STORED_CELLS_BUFFER, STORED_CELLS_HANDLES,
    STORED_INSTANCES_BUFFER, STORED_INSTANCES_HANDLES, STORED_LAYER_ROWS, STORED_TYPES_BUFFER,
    STORED_TYPES_HANDLES, STORED_TYPE_ATLAS,
};
use helio_mesh_api::{
    ShadowCasterSource, ShadowSourceFrame, ShadowSourceJob, ShadowSourceLists, IMPOSTOR_MAX_SLOTS,
    IMPOSTOR_READY, MAX_SOURCE_FACES,
};

use crate::stored_expand::{
    expand_layout, expand_pipelines, next_rows, record_expand, StoredExpandBuffers,
    StoredExpandInputs, StoredExpandStages, DEFAULT_INSTANCE_CAPACITY,
};
use crate::stored_pass::{pools_signature, CELL_CAPACITY};

const WORKGROUP: u32 = 64;
/// Bytes between two jobs' parameters (the dynamic offset alignment's ceiling).
pub const JOB_STRIDE: u64 = 256;
/// Bytes read back of each face's counters.
const COUNTER_BYTES: u64 = 32;

/// How the stored plants cast the sun's shadow in a graph ([`stored_sun_shadows`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoredSunShadows {
    /// Offered to the impostor tracer (`helio_mesh_api::ShadowProxies::offer_traced`).
    pub traced: bool,
    /// Offered to the shadow drawer's faces (`helio_mesh_api::ShadowProxies::offer_source`).
    pub faces: bool,
}

/// How the stored plants cast the sun's shadow, from the foliage settings and whether the graph's
/// surfaces take the sun's shadow from rays rather than from its maps (`SunMode::traces` on the
/// primary view, as the lighting decides it).
///
/// Traced plants are in the lighting's traced term; the faces would put them in the maps as well.
/// That is right only where the surfaces do not read the maps for the sun: then the maps' readers are
/// the media, the flare and the transparent surfaces, which the trace never reaches, and without the
/// plants in the faces fog has no shafts through a canopy. Where the maps shadow the surfaces the
/// plants stay out of them, or every surface under a crown would be shaded twice.
pub fn stored_sun_shadows(
    settings: &crate::FoliageSettings,
    surfaces_traced: bool,
) -> StoredSunShadows {
    if !settings.stored_shadows {
        return StoredSunShadows::default();
    }
    let traced = settings.stored_traced_shadows;
    StoredSunShadows {
        traced,
        faces: !traced || (settings.stored_traced_in_maps && surfaces_traced),
    }
}

/// The snippets `stored_shadow.wgsl` is compiled with.
pub const STORED_SHADOW_SNIPPETS: [helio_core::shader::ShaderSnippet; 12] = [
    helio_light_api::SHADOW_ATLAS_SNIPPET,
    helio_mesh_api::FRUSTUM_SNIPPET,
    helio_mesh_api::MESH_INSTANCE_RECORD_SNIPPET,
    helio_foliage_api::STORED_SNIPPET,
    helio_foliage_api::STORED_VISIBLE_SNIPPET,
    helio_foliage_api::STORED_GEOMETRY_SNIPPET,
    helio_mesh_api::OWNED_GEOMETRY_SNIPPET,
    helio_mesh_api::IMPOSTOR_READY_SNIPPET,
    helio_mesh_api::OWNED_COMPOSED_SNIPPET,
    helio_mesh_api::REPRESENTATION_SNIPPET,
    helio_foliage_api::STORED_LAYERS_SNIPPET,
    crate::stored_clade_casters::CLADE_CASTER_SNIPPET,
];

/// The shader as given to the shader loader.
pub const STORED_SHADOW_SOURCE: &str = include_str!("../shaders/stored_shadow.wgsl");

/// How far the eye moves before the plants' draw distances are measured from it anew for the cached shadows, in
/// metres. Only while a plant shown has a draw distance does the eye decide what casts, and each step builds the
/// cached faces and the sun tracer's grid again. A plant casts this much farther than it is drawn, so
/// none in view lacks its shadow; one just out of view can cast for up to twice the step more.
pub const LIMITS_EYE_STEP: f64 = 16.0;

/// The point draw distances are measured from and the metres added to them, as the casters' shaders take them:
/// `eye` (world space) relative to `origin`. `None`: no plant has a distance, and none is left out.
pub(crate) fn limits_eye(eye: Option<glam::DVec3>, origin: [f32; 4]) -> [f32; 4] {
    let Some(eye) = eye else {
        return [0.0, 0.0, 0.0, 1e30];
    };
    let origin = glam::Vec4::from_array(origin).truncate().as_dvec3();
    (eye - origin)
        .as_vec3()
        .extend(LIMITS_EYE_STEP as f32)
        .to_array()
}

/// Mirrors `ShadowCullParams` (64 bytes): one job's face and the frame's constants.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct StoredShadowParams {
    pub face: u32,
    pub gate: u32,
    pub layer_count: u32,
    pub visible_capacity: u32,
    pub cell_capacity: u32,
    pub _pad: [u32; 3],
    pub origin: [f32; 4],
    pub eye: [f32; 4],
    /// The cluster casters' held eye (frame space) and the impostor switch in pixels; `w` under 0:
    /// there are none.
    pub clade_eye: [f32; 4],
    pub clade_view: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<StoredShadowParams>() == 96);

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

/// The bind group layout of `stored_shadow.wgsl`.
pub fn shadow_cull_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }];
    entries.extend((1..=9).map(|binding| storage_entry(binding, true)));
    entries.extend((10..=13).map(|binding| storage_entry(binding, false)));
    entries.extend((14..=19).map(|binding| storage_entry(binding, true)));
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Stored Foliage Shadow Cull BGL"),
        entries: &entries,
    })
}

/// The three stages' compute pipelines.
pub struct StoredShadowStages {
    pub begin: wgpu::ComputePipeline,
    pub cells: wgpu::ComputePipeline,
    pub plants: wgpu::ComputePipeline,
}

/// The stages' pipelines over `bgl`.
pub fn shadow_cull_pipelines(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
) -> StoredShadowStages {
    let module = helio_core::shader::module_with(
        device,
        "Stored Foliage Shadow Cull Shader",
        STORED_SHADOW_SOURCE,
        &STORED_SHADOW_SNIPPETS,
    );
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Stored Foliage Shadow Cull Layout"),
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
    StoredShadowStages {
        begin: pipeline("cs_begin"),
        cells: pipeline("cs_cells"),
        plants: pipeline("cs_plants"),
    }
}

/// What the cull works on, besides the faces: the stored pools and the atlases' tables, taken from
/// the frame each frame ([`StoredShadowSource::set_pools`]).
#[derive(Clone, PartialEq)]
pub struct StoredShadowPools {
    pub instances: wgpu::Buffer,
    pub instance_handles: wgpu::Buffer,
    pub cells: wgpu::Buffer,
    pub cell_handles: wgpu::Buffer,
    pub types: wgpu::Buffer,
    pub type_handles: wgpu::Buffer,
    pub layer_rows: wgpu::Buffer,
    /// What the buffers above and below hold ([`pools_signature`] of [`Self::NAMES`]). Plants,
    /// cells, types, handles, the layer list and the atlas tables are all rewritten in place, so
    /// the same buffers can hold other plants, and cached shadows must be built again then.
    pub content_signature: u64,
    pub type_atlas: wgpu::Buffer,
    pub ready: wgpu::Buffer,
    /// Where the eye is, world space, held for [`LIMITS_EYE_STEP`]: only while a plant listed has a draw distance
    /// (`helio_foliage_api::STORED_LIMITED_ROWS`), as moving it builds the cached shadows again.
    pub limits_eye: Option<glam::DVec3>,
}

impl StoredShadowPools {
    /// The pools of a frame's scene buffers, with no eye ([`Self::limits_eye`]), `None` while any is missing (nothing stored is
    /// resident, or no atlas is).
    pub fn of(rows: impl Fn(&'static str) -> Option<helio_core::BufferHandle>) -> Option<Self> {
        let pool = |name: &'static str| rows(name).map(|handle| handle.buffer);
        Some(Self {
            instances: pool(STORED_INSTANCES_BUFFER)?,
            instance_handles: pool(STORED_INSTANCES_HANDLES.name())?,
            cells: pool(STORED_CELLS_BUFFER)?,
            cell_handles: pool(STORED_CELLS_HANDLES.name())?,
            types: pool(STORED_TYPES_BUFFER)?,
            type_handles: pool(STORED_TYPES_HANDLES.name())?,
            layer_rows: pool(STORED_LAYER_ROWS.name())?,
            content_signature: pools_signature(&rows, &Self::NAMES),
            type_atlas: pool(STORED_TYPE_ATLAS.name())?,
            ready: pool(IMPOSTOR_READY.name())?,
            limits_eye: None,
        })
    }

    /// The scene buffers [`Self::of`] reads.
    pub const NAMES: [&'static str; 9] = [
        STORED_INSTANCES_BUFFER,
        STORED_INSTANCES_HANDLES.name(),
        STORED_CELLS_BUFFER,
        STORED_CELLS_HANDLES.name(),
        STORED_TYPES_BUFFER,
        STORED_TYPES_HANDLES.name(),
        STORED_LAYER_ROWS.name(),
        STORED_TYPE_ATLAS.name(),
        IMPOSTOR_READY.name(),
    ];

    /// The layers a cull visits: the list's room (word 0 is its count), at most [`MAX_LAYERS`].
    pub fn layer_count(&self) -> u32 {
        ((self.layer_rows.size() / 4).saturating_sub(1) as u32).min(MAX_LAYERS)
    }
}

/// The frame's faces: what the first stage of each job reads.
struct Frame {
    /// The buffers the cluster casters' test reads (bindings 14 to 19); stand-ins with none.
    clade: [wgpu::Buffer; 6],
    shadow_matrices: wgpu::Buffer,
    face_dirty: wgpu::Buffer,
    /// Jobs [`ShadowCasterSource::prepare_faces`] took.
    jobs: usize,
}

/// What a face's lists are built in. Made when the first face is listed.
struct Resources {
    stages: StoredShadowStages,
    cull_bgl: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    /// Bound as the cluster casters' test's buffers while there are none: never read.
    no_clade: wgpu::Buffer,
    cell_list: wgpu::Buffer,
    cell_args: wgpu::Buffer,
    cell_dispatch: wgpu::Buffer,
    counters: wgpu::Buffer,
    /// The face's plants (`StoredVisible`), as many as the rows.
    visible: wgpu::Buffer,
    expand: StoredExpandBuffers,
    expand_bgl: wgpu::BindGroupLayout,
    expand_stages: StoredExpandStages,
    cull_group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
    expand_group: Option<(Vec<wgpu::Buffer>, wgpu::BindGroup)>,
}

fn visible_buffer(device: &wgpu::Device, rows: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Stored Foliage Shadow Plants"),
        size: u64::from(rows) * std::mem::size_of::<helio_foliage_api::StoredVisible>() as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

impl Resources {
    fn new(device: &wgpu::Device, rows: u32) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let cull_bgl = shadow_cull_layout(device);
        let expand_bgl = expand_layout(device);
        Self {
            // Room for a pair of cameras, the largest binding it stands for.
            no_clade: buffer(
                "Stored Foliage Shadow No Casters",
                2048,
                wgpu::BufferUsages::STORAGE,
            ),
            stages: shadow_cull_pipelines(device, &cull_bgl),
            params: buffer(
                "Stored Foliage Shadow Params",
                JOB_STRIDE * MAX_SOURCE_FACES as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            cell_list: buffer(
                "Stored Foliage Shadow Cell List",
                u64::from(CELL_CAPACITY) * 8,
                wgpu::BufferUsages::STORAGE,
            ),
            cell_args: buffer(
                "Stored Foliage Shadow Cell Args",
                16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            cell_dispatch: buffer(
                "Stored Foliage Shadow Cell Dispatch",
                16,
                wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            ),
            counters: buffer(
                "Stored Foliage Shadow Counters",
                COUNTER_BYTES,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            visible: visible_buffer(device, rows),
            expand: StoredExpandBuffers::new(device, rows),
            expand_stages: expand_pipelines(device, &expand_bgl),
            cull_bgl,
            expand_bgl,
            cull_group: None,
            expand_group: None,
        }
    }
}

/// A frame's readback of the faces' counters, for the rows to grow to.
struct Readback {
    buffer: helio_core::gpu_cache::PooledBuffer,
    ready: Arc<AtomicBool>,
    mapping: bool,
    /// Faces (jobs) whose counters are copied into it.
    jobs: usize,
}

struct Inner {
    pools: Option<StoredShadowPools>,
    frame: Option<Frame>,
    resources: Option<Resources>,
    rows: u32,
    row_limit: u32,
    /// Face builds in a row under a quarter of the rows before they shrink (0: never), and how many so far.
    shrink_after: u32,
    quiet_builds: u32,
    /// The plants cast from clusters, which the faces' lists leave out while the drawer draws them.
    clade: Option<Arc<crate::StoredCladeCasters>>,
    /// Moves when the pools change or the rows grow: a cached face holds casters from before.
    revision: u64,
    readbacks: helio_core::gpu_cache::ReadbackPool,
    readback: Option<Readback>,
    /// The most plants a face listed in the last readback.
    last_plants: u32,
    last_faces: u32,
    last_sum: u32,
}

/// The stored foliage's shadow casters ([`ShadowCasterSource`]).
pub struct StoredShadowSource {
    inner: Mutex<Inner>,
}

impl StoredShadowSource {
    /// A source whose rows may grow to `row_limit` (`rows_in` of the impostor rows' budget).
    pub fn new(row_limit: u32) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                pools: None,
                clade: None,
                frame: None,
                resources: None,
                rows: DEFAULT_INSTANCE_CAPACITY,
                row_limit,
                shrink_after: 0,
                quiet_builds: 0,
                revision: 0,
                readbacks: helio_core::gpu_cache::ReadbackPool::new(
                    "Stored Foliage Shadow Readback",
                ),
                readback: None,
                last_plants: 0,
                last_faces: 0,
                last_sum: 0,
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Takes the frame's pools (`None`: nothing to list). A change of any moves [`Self::revision`].
    pub fn set_pools(&self, pools: Option<StoredShadowPools>) {
        let mut inner = self.lock();
        if inner.pools != pools {
            inner.revision += 1;
            inner.pools = pools;
        }
    }

    /// Leaves `casters`' plants out of the faces while the shadow drawer draws them from clusters.
    pub fn set_clade_casters(&self, casters: Arc<crate::StoredCladeCasters>) {
        self.lock().clade = Some(casters);
    }

    /// The most rows the lists may grow to (`rows_in` of the memory budget).
    pub fn set_row_limit(&self, rows: u32) {
        self.lock().row_limit = rows;
    }

    /// Gives rows back after `builds` face builds in a row needing under a quarter of them
    /// (`foliage.stored_shadow_row_shrink_builds`; 0: never).
    pub fn set_shrink_after(&self, builds: u32) {
        self.lock().shrink_after = builds;
    }

    /// Rows the lists hold now.
    pub fn rows(&self) -> u32 {
        self.lock().rows
    }

    /// The most plants one face listed in the last frames read back.
    pub fn last_plants(&self) -> u32 {
        self.lock().last_plants
    }

    /// Faces the last readback covered, and the plants they listed in all.
    pub fn last_faces(&self) -> (u32, u32) {
        let inner = self.lock();
        (inner.last_faces, inner.last_sum)
    }
}

impl Inner {
    /// The last readback once it is mapped, and the rows it asks for.
    fn follow(&mut self, device: &wgpu::Device) {
        let Some(readback) = self.readback.as_mut() else {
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
        let bytes = COUNTER_BYTES * readback.jobs as u64;
        let words: Vec<u32> = readback
            .buffer
            .slice(..bytes)
            .get_mapped_range()
            .map(|view| bytemuck::pod_collect_to_vec::<u8, u32>(&view))
            .unwrap_or_default();
        readback.buffer.unmap();
        self.readback = None;
        // Word 0 of a face's counters counts every plant it reached, listed or not.
        const FACE_WORDS: usize = COUNTER_BYTES as usize / 4;
        let wanted = words
            .as_chunks::<FACE_WORDS>()
            .0
            .iter()
            .map(|face| face[0])
            .max()
            .unwrap_or(0);
        self.last_plants = wanted;
        self.last_faces = words.len() as u32 / (COUNTER_BYTES as u32 / 4);
        self.last_sum = words
            .as_chunks::<FACE_WORDS>()
            .0
            .iter()
            .fold(0u32, |all, face| all.saturating_add(face[0]));
        let (rows, quiet) = next_rows(
            self.rows,
            wanted,
            self.row_limit,
            self.quiet_builds,
            self.shrink_after,
        );
        self.quiet_builds = quiet;
        if rows != self.rows {
            log::info!(
                "stored foliage shadows: rows {} -> {} ({} wanted, budget {})",
                self.rows,
                rows,
                wanted,
                self.row_limit
            );
            self.rows = rows;
            self.revision += 1;
            if let Some(resources) = self.resources.as_mut() {
                resources.visible = visible_buffer(device, rows);
                resources.expand.grow(device, rows);
                resources.cull_group = None;
                resources.expand_group = None;
            }
        }
    }
}

impl ShadowCasterSource for StoredShadowSource {
    fn revision(&self) -> u64 {
        self.lock().revision
    }

    fn prepare_faces(&self, frame: &ShadowSourceFrame<'_>, jobs: &[ShadowSourceJob]) {
        let mut inner = self.lock();
        inner.frame = None;
        let jobs = &jobs[..jobs.len().min(MAX_SOURCE_FACES)];
        let Some((layer_count, eye)) = inner.pools.as_ref().map(|pools| {
            (
                pools.layer_count(),
                limits_eye(pools.limits_eye, frame.origin),
            )
        }) else {
            return;
        };
        if layer_count == 0 || jobs.is_empty() {
            return;
        }
        let device = frame.device;
        inner.follow(device);
        if inner.resources.is_none() {
            inner.resources = Some(Resources::new(device, inner.rows));
        }
        let rows = inner.rows;
        // A readback is started when none is in flight: each face's counters are copied into it as
        // the face is listed.
        if inner.readback.is_none() {
            let buffer = inner
                .readbacks
                .get(device, COUNTER_BYTES * MAX_SOURCE_FACES as u64);
            inner.readback = Some(Readback {
                buffer,
                ready: Arc::new(AtomicBool::new(false)),
                mapping: false,
                jobs: jobs.len(),
            });
        }
        let skip = inner
            .clade
            .as_ref()
            .filter(|_| frame.cluster_casters)
            .and_then(|casters| casters.skip());
        let resources = inner.resources.as_ref().expect("made above");
        let clade = match &skip {
            Some(s) => [
                s.layer_flags.clone(),
                s.layer_flag_handles.clone(),
                s.type_geometry.clone(),
                s.owned_geometry.clone(),
                s.owned_composed.clone(),
                s.cameras.clone(),
            ],
            None => std::array::from_fn(|_| resources.no_clade.clone()),
        };
        let clade_eye = skip.as_ref().map_or([0.0, 0.0, 0.0, -1.0], |s| s.eye);
        let clade_view = [skip.as_ref().map_or(0.0, |s| s.view_height), 0.0, 0.0, 0.0];
        for (index, job) in jobs.iter().enumerate() {
            let params = StoredShadowParams {
                face: job.face,
                gate: job.gate,
                layer_count,
                visible_capacity: rows,
                cell_capacity: CELL_CAPACITY,
                _pad: [0; 3],
                origin: frame.origin,
                eye,
                clade_eye,
                clade_view,
            };
            (frame.write)(
                &resources.params,
                index as u64 * JOB_STRIDE,
                bytemuck::bytes_of(&params),
            );
        }
        // One band: a face orders nothing by depth, and thinning is off.
        let uniforms = resources
            .expand
            .uniforms_banded(rows, false, frame.origin, 1);
        (frame.write)(&resources.expand.uniforms, 0, bytemuck::bytes_of(&uniforms));
        inner.frame = Some(Frame {
            clade,
            shadow_matrices: frame.shadow_matrices.clone(),
            face_dirty: frame.face_dirty.clone(),
            jobs: jobs.len(),
        });
    }

    fn list_face(
        &self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        job: usize,
    ) -> Option<ShadowSourceLists> {
        let mut inner = self.lock();
        let inner = &mut *inner;
        let (pools, frame, resources) = (
            inner.pools.as_ref()?,
            inner.frame.as_ref()?,
            inner.resources.as_mut()?,
        );
        if job >= frame.jobs {
            return None;
        }
        let mut held = vec![
            resources.params.clone(),
            frame.shadow_matrices.clone(),
            frame.face_dirty.clone(),
            pools.instances.clone(),
            pools.instance_handles.clone(),
            pools.cells.clone(),
            pools.cell_handles.clone(),
            pools.types.clone(),
            pools.type_handles.clone(),
            pools.layer_rows.clone(),
            resources.cell_list.clone(),
            resources.cell_args.clone(),
            resources.counters.clone(),
            resources.visible.clone(),
        ];
        held.extend(frame.clade.iter().cloned());
        if resources
            .cull_group
            .as_ref()
            .is_none_or(|(buffers, _)| *buffers != held)
        {
            let entries: Vec<_> = held
                .iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    // The params are one job's row: the dynamic offset moves a window of that size.
                    resource: if binding == 0 {
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer,
                            offset: 0,
                            size: wgpu::BufferSize::new(
                                std::mem::size_of::<StoredShadowParams>() as u64
                            ),
                        })
                    } else {
                        buffer.as_entire_binding()
                    },
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Stored Foliage Shadow Cull BG"),
                layout: &resources.cull_bgl,
                entries: &entries,
            });
            resources.cull_group = Some((held, group));
        }
        let expand_held = vec![
            resources.visible.clone(),
            resources.counters.clone(),
            pools.instances.clone(),
            pools.cells.clone(),
            pools.types.clone(),
            pools.type_handles.clone(),
            pools.type_atlas.clone(),
            pools.ready.clone(),
        ];
        if resources
            .expand_group
            .as_ref()
            .is_none_or(|(buffers, _)| *buffers != expand_held)
        {
            let group = resources.expand.bind_group(
                device,
                &resources.expand_bgl,
                &StoredExpandInputs {
                    visible: &expand_held[0],
                    counters: &expand_held[1],
                    instances: &expand_held[2],
                    cells: &expand_held[3],
                    types: &expand_held[4],
                    type_handles: &expand_held[5],
                    type_atlas: &expand_held[6],
                    ready: &expand_held[7],
                    wind: None,
                },
            );
            resources.expand_group = Some((expand_held, group));
        }
        let (_, cull_group) = resources.cull_group.as_ref()?;
        let (_, expand_group) = resources.expand_group.as_ref()?;
        let offset = job as u32 * JOB_STRIDE as u32;
        let layers = pools.layer_count();
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Stored Foliage Shadow Cells"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, cull_group, &[offset]);
            pass.set_pipeline(&resources.stages.begin);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&resources.stages.cells);
            pass.dispatch_workgroups(MAX_CELLS_PER_LAYER.div_ceil(WORKGROUP), layers, 1);
        }
        // The next stage's dispatch, copied: a buffer the stages write as storage cannot be their
        // indirect arguments.
        cmds.copy_buffer_to_buffer(&resources.cell_args, 0, &resources.cell_dispatch, 0, 16);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Stored Foliage Shadow Plants"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, cull_group, &[offset]);
            pass.set_pipeline(&resources.stages.plants);
            pass.dispatch_workgroups_indirect(&resources.cell_dispatch, 0);
        }
        record_expand(
            cmds,
            &resources.expand_stages,
            expand_group,
            &resources.expand,
        );
        if let Some(readback) = inner
            .readback
            .as_ref()
            .filter(|readback| job < readback.jobs && !readback.mapping)
        {
            cmds.copy_buffer_to_buffer(
                &resources.counters,
                0,
                &readback.buffer,
                job as u64 * COUNTER_BYTES,
                COUNTER_BYTES,
            );
        }
        Some(ShadowSourceLists {
            instances: resources.expand.instances.clone(),
            visible: resources.expand.visible.clone(),
            args: resources.expand.args.clone(),
            slots: IMPOSTOR_MAX_SLOTS,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parameters_are_the_shaders_ninety_six_bytes_and_a_job_has_room_for_them() {
        assert_eq!(std::mem::size_of::<StoredShadowParams>(), 96);
        const { assert!(JOB_STRIDE >= 96 && JOB_STRIDE.is_multiple_of(256)) };
        assert_eq!(std::mem::offset_of!(StoredShadowParams, origin), 32);
    }

    #[test]
    fn the_pools_are_the_scene_buffers_the_expansion_pass_lists() {
        let mut names = StoredShadowPools::NAMES.to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 9, "no pool twice");
    }

    #[test]
    fn traced_plants_reach_the_faces_only_where_rays_shadow_the_surfaces() {
        let settings = crate::FoliageSettings::default();
        let both = StoredSunShadows {
            traced: true,
            faces: true,
        };
        let traced_only = StoredSunShadows {
            traced: true,
            faces: false,
        };
        // The bench case: traced plants, rays on the surfaces: the maps (fog, flare) hold them too.
        assert_eq!(stored_sun_shadows(&settings, true), both);
        // The maps shadow the surfaces: the traced term alone, never both.
        assert_eq!(stored_sun_shadows(&settings, false), traced_only);
        let off = crate::FoliageSettings {
            stored_traced_in_maps: false,
            ..settings
        };
        assert_eq!(stored_sun_shadows(&off, true), traced_only);
        let untraced = crate::FoliageSettings {
            stored_traced_shadows: false,
            ..settings
        };
        for surfaces_traced in [false, true] {
            assert_eq!(
                stored_sun_shadows(&untraced, surfaces_traced),
                StoredSunShadows {
                    traced: false,
                    faces: true
                }
            );
        }
        let none = crate::FoliageSettings {
            stored_shadows: false,
            ..settings
        };
        assert_eq!(stored_sun_shadows(&none, true), StoredSunShadows::default());
    }

    #[test]
    fn a_face_is_listed_by_one_job_of_the_shadow_drawers_room() {
        const { assert!(MAX_SOURCE_FACES >= 8) };
        assert!(COUNTER_BYTES as usize == std::mem::size_of::<helio_foliage_api::StoredCounters>());
    }
}
