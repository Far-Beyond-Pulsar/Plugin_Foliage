//! The expansion of near stored plants into virtual-geometry instances, run on a software adapter
//! over a synthetic list the cull would have written: which plants become instances, with which
//! asset slot, flags and object rows; which composed plants draw as their proxy and which as their
//! placements; which placements are written; the run's count and the trim of the rows past it.
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

mod common;

use common::{read, software_device, upload};
use helio_foliage_api::{
    PlacedInstance, StoredFoliage, StoredType, StoredTypeGeometry, StoredTypeGpu, StoredVisible,
    CLASS_FAR, CLASS_NEAR, LAYER_VIRTUAL_GEOMETRY, STORED_NEAR_LIST_COUNT_WORD,
    STORED_NEAR_LIST_HEADER_WORDS, VISIBLE_CAPACITY,
};
use helio_mesh_api::{
    crown_sky_plane, owned_geometry_key, pack_crown_sky, GpuVgInstance, OwnedComposedRow,
    OwnedGeometryRow, OwnedPlacement, StaticObjectRow, INST_COMPOSED, INST_ENABLED, INST_IMPOSTOR,
    INST_PUBLISHED, INST_SECTION_SHIFT, OWNED_GEOMETRY_NOT_READY,
};
use helio_pass_foliage_place::{
    face_camera_buffer, record_face_camera, record_vg, vg_layout, vg_pipelines, StoredVgBuffers,
    StoredVgInputs, StoredVgStages, MIN_INSTANCES, MIN_JOBS, MIN_OBJECTS, VG_W_INSTANCES,
    VG_W_LISTED, VG_W_OBJECTS, VG_W_OVERFLOW, WORK_WORDS,
};
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

/// Words of a `FrameWind`.
const WIND_WORDS: usize = helio_frame_api::wind::FRAME_BYTES as usize / 4;

/// The frame's wind (`FrameWind`): `speed` m/s along +x, no gusts.
fn blowing(speed: f32) -> [f32; WIND_WORDS] {
    let mut wind = [0.0; WIND_WORDS];
    wind[0] = speed;
    wind
}

/// The tint seed an object row carries (`object_row_tinted`), 0: none.
fn seed_of(row: &helio_mesh_api::StaticObjectRow) -> u32 {
    if row.flags & helio_mesh_api::INSTANCE_FLAG_TINT_SEED == 0 {
        0
    } else {
        row.vertex_offset as u32
    }
}

/// The plant at x = 20: the one in the dissolve band, and the one with no seed.
fn in_band_at(row: &helio_mesh_api::StaticObjectRow) -> bool {
    (row.transform[3][0] - 20.0).abs() < 1.0
}

struct Outcome {
    work: Vec<u32>,
    /// The run's count words: the rows written, where the next trim starts, where this one ended.
    count: Vec<u32>,
    instances: Vec<GpuVgInstance>,
    objects: Vec<StaticObjectRow>,
}

impl Outcome {
    fn word(&self, word: u32) -> u32 {
        self.work[word as usize]
    }

    fn enabled(&self) -> Vec<&GpuVgInstance> {
        self.instances
            .iter()
            .filter(|i| i.flags & ENABLED != 0)
            .collect()
    }

    /// Every row under the count is this frame's, and every row past it is zero: a reader that
    /// stops at the count and one that walks the buffer draw the same.
    fn assert_packed(&self) {
        let count = self.count[0] as usize;
        assert!(count <= self.instances.len());
        assert!(
            self.instances[count..]
                .iter()
                .all(|i| *i == bytemuck::Zeroable::zeroed()),
            "a row past the count is not zero"
        );
        assert_eq!(
            self.count[1], self.count[0],
            "the next trim starts at this frame's count"
        );
    }
}

fn section(material_slot: u32, section_index: u32) -> StaticObjectRow {
    let mut row: StaticObjectRow = bytemuck::Zeroable::zeroed();
    row.material_slot = material_slot;
    row.material_generation = 1;
    row.index_count = 30 + section_index;
    row.section_index = section_index;
    row
}

const SLOT: u32 = 5;
const FIRST_SECTION: u32 = 1;
/// The view's height where a test gives the stages one.
const VIEW_HEIGHT: u32 = 256;

/// A placement of the prototype in `slot`, moved by `t`, parts from `parts_base`, ranks from
/// `rank_base`, with the type's two sections; its bounds not known.
fn placement(
    index: u32,
    slot: u32,
    t: [f32; 3],
    parts_base: u32,
    rank_base: u32,
) -> OwnedPlacement {
    OwnedPlacement {
        transform: [
            [1.0, 0.0, 0.0, t[0]],
            [0.0, 1.0, 0.0, t[1]],
            [0.0, 0.0, 1.0, t[2]],
        ],
        asset_slot: slot,
        section_first: FIRST_SECTION,
        section_count: 2,
        parts_base,
        rank_base,
        object_offset: index * 2,
        ..Default::default()
    }
}

/// `placement` with its bounding sphere known: `radius` about where it was moved to.
fn bounded(mut placement: OwnedPlacement, radius: f32) -> OwnedPlacement {
    placement.sphere = [
        placement.transform[0][3],
        placement.transform[1][3],
        placement.transform[2][3],
        radius,
    ];
    placement
}

/// The sky the crown hides from the proxy, where a setup has one.
const PROXY_SKY: [f32; 4] = [0.125, -0.25, 0.0625, 0.5];

/// The crown sky occlusion a row carries, as a function of its asset's space: half floats in the
/// fourth words of its normal matrix's first two columns (`crown_sky_words`).
fn sky_of(row: &StaticObjectRow) -> [f32; 4] {
    let half = |bits: u32| {
        let (exponent, mantissa) = ((bits >> 10 & 0x1f) as i32, (bits & 0x3ff) as f32 / 1024.0);
        let size = if exponent == 0 {
            mantissa * 2f32.powi(-14)
        } else {
            (1.0 + mantissa) * 2f32.powi(exponent - 15)
        };
        if bits & 0x8000 == 0 {
            size
        } else {
            -size
        }
    };
    let (a, b) = (
        row.normal_mat[0][3].to_bits(),
        row.normal_mat[1][3].to_bits(),
    );
    [
        half(a & 0xffff),
        half(a >> 16),
        half(b & 0xffff),
        half(b >> 16),
    ]
}

/// Two placements of type 0 when it is drawn composed (`helio_mesh_api::OWNED_COMPOSED`): placement 0
/// moved 1 along x (prototype slot 11, parts from row 3, ranks from 0), placement 1 moved 2 along z
/// (slot 12, parts from 5, ranks from 4), each with the type's two sections.
const COMPOSED_PLACEMENTS: [(u32, [f32; 3], u32, u32); 2] =
    [(11, [1.0, 0.0, 0.0], 3, 0), (12, [0.0, 0.0, 2.0], 5, 4)];

fn composed_placements() -> Vec<OwnedPlacement> {
    COMPOSED_PLACEMENTS
        .iter()
        .enumerate()
        .map(|(i, &(slot, t, parts_base, rank_base))| {
            placement(i as u32, slot, t, parts_base, rank_base)
        })
        .collect()
}

/// What a run is given beyond the four plants.
struct Setup {
    instance_capacity: u32,
    object_capacity: u32,
    /// The whole world moved by this, and the frame's origin with it.
    shift: [f64; 3],
    /// Type 0's placements when it is drawn composed; empty: an ordinary type.
    placements: Vec<OwnedPlacement>,
    /// Type 0's proxy: its asset slot, its error in metres and the width in pixels under which it draws.
    proxy: Option<(u32, f32, f32)>,
    /// The view's height in pixels; 0: the stages know no size.
    view_height: u32,
    /// A depth pyramid whose every texel holds this depth, tested as the last frame's.
    hiz: Option<f32>,
    /// The cull's near list: the entries of the visible list it names.
    near_list: Option<Vec<u32>>,
    /// Composed plants a frame has jobs for.
    jobs: u32,
    /// The wind's speed along +x (m/s) and the lean's clock (t, the previous frame's, the strength);
    /// `None`: no wind bound and nothing leans.
    wind: Option<(f32, [f32; 4])>,
    /// A shadow face's expansion, of the face with this view-projection; `None`: the main view's.
    face: Option<glam::Mat4>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            instance_capacity: MIN_INSTANCES,
            object_capacity: MIN_OBJECTS,
            shift: [0.0; 3],
            placements: Vec::new(),
            proxy: None,
            view_height: 0,
            hiz: None,
            near_list: None,
            jobs: MIN_JOBS,
            wind: None,
            face: None,
        }
    }
}

/// A depth pyramid, 64 texels a side with every mip, every texel `depth`.
fn pyramid(device: &wgpu::Device, queue: &wgpu::Queue, depth: f32) -> wgpu::TextureView {
    let texels: u32 = (0..7).map(|mip| (64u32 >> mip) * (64 >> mip)).sum();
    let data = vec![depth; texels as usize];
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("pyramid"),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 7,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&data),
        )
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// The stages bound over four plants of two types in one cell, listed as: plant 0 near only, plant 1
/// in the dissolve band (near and far), plant 2 far only, plant 3 near of the type whose asset is
/// not resident. Type 0 has two sections. The eye is 2 m up at the frame's origin, looking along the
/// line the plants stand on (x = z = 10, 20, 30, 40).
struct Rig<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    buffers: StoredVgBuffers,
    stages: &'static StoredVgStages,
    group: wgpu::BindGroup,
    counters: wgpu::Buffer,
}

impl<'a> Rig<'a> {
    fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue, setup: &Setup) -> Self {
        let shift = setup.shift;
        let layer = StoredFoliage::build(
            128.0,
            vec![
                StoredType {
                    mesh: "a.mesh".into(),
                    materials: String::new(),
                    radius: 2.0,
                    height: 6.0,
                },
                StoredType {
                    mesh: "b.mesh".into(),
                    materials: String::new(),
                    radius: 1.0,
                    height: 3.0,
                },
            ],
            [(0u16, 10.0), (0, 20.0), (0, 30.0), (1, 40.0)].map(|(kind, at)| PlacedInstance {
                // A tint seed of its own, but for the plant at 20.
                variant: if at == 20.0 { 0 } else { at as u16 },
                ..PlacedInstance::upright(kind, [at + shift[0], shift[1], at + shift[2]], 0.0, 1.0)
            }),
        );
        let class = |far: bool, near: bool| {
            ((u32::from(far) * CLASS_FAR) | (u32::from(near) * CLASS_NEAR)) << 16
        };
        let listed = [
            StoredVisible {
                instance: 0,
                cell: 0,
                layer: 0,
                kind_class: class(false, true),
            },
            StoredVisible {
                instance: 1,
                cell: 0,
                layer: 0,
                kind_class: class(true, true),
            },
            StoredVisible {
                instance: 2,
                cell: 0,
                layer: 0,
                kind_class: class(true, false),
            },
            StoredVisible {
                instance: 3,
                cell: 0,
                layer: 0,
                kind_class: 1 | class(false, true),
            },
        ];
        let counters = [listed.len() as u32, 0, 1, 1, 4, 3, 2, 0];
        let types = [
            // Takes no decals.
            StoredTypeGpu {
                radius: 2.0,
                height: 6.0,
                draw_ends: 0,
                flags: helio_mesh_api::INSTANCE_FLAG_NO_DECALS,
                sway: 1.0,
                options: 0,
            },
            StoredTypeGpu {
                radius: 1.0,
                height: 3.0,
                draw_ends: 0,
                flags: 0,
                sway: 1.0,
                options: 0,
            },
        ];
        let key = |mesh: &str| owned_geometry_key(mesh, "");
        let type_geometry = [
            StoredTypeGeometry::new(key("a.mesh")),
            StoredTypeGeometry::new(key("b.mesh")),
        ];
        // The meshes' rows, sorted by key as the table is: type 0 resident, type 1 not.
        let mut owned = vec![
            OwnedGeometryRow::new(key("a.mesh"), SLOT, FIRST_SECTION, 2, 2.0),
            OwnedGeometryRow::new(key("b.mesh"), OWNED_GEOMETRY_NOT_READY, 3, 1, 1.0),
        ];
        let word = |row: &OwnedGeometryRow| {
            row.key
                .iter()
                .rev()
                .fold(0u128, |all, &w| all << 32 | u128::from(w))
        };
        owned.sort_by_key(word);
        owned.push(OwnedGeometryRow::PADDING);
        // Row 0 is unrelated; the sections of type 0 follow it.
        let sections = [section(99, 0), section(7, 0), section(8, 1), section(9, 0)];

        let visible = upload(device, "visible", &listed);
        let counters = upload(device, "counters", &counters);
        let instances = upload(device, "instances", &layer.instances);
        let cells = upload(device, "cells", &layer.cells);
        let types = upload(device, "types", &types);
        let type_handles = upload(device, "type handles", &[[0u32, 2]]);
        let type_geometry = upload(device, "type geometry", &type_geometry);
        let layer_flags = upload(device, "layer flags", &[LAYER_VIRTUAL_GEOMETRY]);
        let layer_flag_handles = upload(device, "layer flag handles", &[[0u32, 1]]);
        // The composed rows, one a row of `owned` (after the sort): type 0's names the placements
        // and, when the setup has one, the proxy (drawn with the type's two sections).
        let composed_rows: Vec<OwnedComposedRow> = owned
            .iter()
            .map(|row| {
                if setup.placements.is_empty() || word(row) != key("a.mesh") {
                    return OwnedComposedRow::default();
                }
                let mut composed = OwnedComposedRow {
                    placement_first: 0,
                    placement_count: setup.placements.len() as u32,
                    ..Default::default()
                };
                if let Some((slot, error, pixels)) = setup.proxy {
                    composed.proxy_asset_slot = slot;
                    composed.proxy_section_first = FIRST_SECTION;
                    composed.proxy_section_count = 2;
                    composed.proxy_error = error;
                    composed.proxy_pixels = pixels;
                    composed.proxy_sky = PROXY_SKY;
                }
                composed
            })
            .collect();
        let placements = if setup.placements.is_empty() {
            vec![OwnedPlacement::default()]
        } else {
            setup.placements.clone()
        };
        let composed_rows = upload(device, "owned composed", &composed_rows);
        let placements = upload(device, "owned placements", &placements);
        let owned = upload(device, "owned geometry", &owned);
        let sections = upload(device, "sections", &sections);

        let eye = glam::Vec3::new(0.0, 2.0, 0.0);
        let view = glam::camera::rh::view::look_to_mat4(
            eye,
            glam::Vec3::new(1.0, 0.0, 1.0).normalize(),
            glam::Vec3::Y,
        );
        let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.5, 1.0, 0.1);
        let camera = helio_core::GpuCameraUniforms::new(
            view,
            proj,
            eye,
            0.1,
            1000.0,
            0,
            [0.0; 2],
            proj * view,
        );
        let cameras = match setup.face {
            None => upload(device, "cameras", &[camera, camera]),
            // The face's matrix as the shadow drawer's buffer holds it, in row 1.
            Some(matrix) => {
                let mut rows: [helio_light_api::GpuShadowMatrix; 2] = bytemuck::Zeroable::zeroed();
                let bytes: &mut [u8] = bytemuck::bytes_of_mut(&mut rows[1]);
                bytes[..64].copy_from_slice(bytemuck::cast_slice(&matrix.to_cols_array()));
                let matrices = upload(device, "shadow matrices", &rows);
                let face_camera = face_camera_buffer(device);
                let mut encoder = device.create_command_encoder(&Default::default());
                record_face_camera(
                    &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
                    &matrices,
                    1,
                    &face_camera,
                );
                queue.submit([encoder.finish()]);
                face_camera
            }
        };
        let hiz = setup.hiz.map(|depth| pyramid(device, queue, depth));
        let near_list = setup.near_list.as_ref().map(|entries| {
            let mut words = vec![0u32; STORED_NEAR_LIST_HEADER_WORDS as usize];
            words[STORED_NEAR_LIST_COUNT_WORD as usize] = entries.len() as u32;
            words.extend(entries);
            upload(device, "near list", &words)
        });

        let wind = setup
            .wind
            .map(|(speed, _)| upload(device, "wind", &blowing(speed)));
        let buffers = StoredVgBuffers::with_jobs(
            device,
            setup.instance_capacity,
            setup.object_capacity,
            setup.jobs,
        );
        let origin = [shift[0] as f32, shift[1] as f32, shift[2] as f32, 0.0];
        let mut uniforms = if setup.face.is_some() {
            buffers.face_uniforms(VISIBLE_CAPACITY, origin)
        } else {
            let mut main = buffers.uniforms_in(VISIBLE_CAPACITY, origin);
            main.near_list = u32::from(near_list.is_some());
            main
        };
        uniforms.hiz_valid = u32::from(hiz.is_some());
        uniforms.hiz_mip_count = 7;
        uniforms.screen_height = setup.view_height;
        uniforms.limits[0] = setup.view_height as f32;
        uniforms.sway = setup.wind.map_or([0.0; 4], |(_, sway)| sway);
        queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));
        static STAGES: OnceLock<(wgpu::BindGroupLayout, StoredVgStages)> = OnceLock::new();
        let (layout, stages) = STAGES.get_or_init(|| {
            let layout = vg_layout(device);
            let stages = vg_pipelines(device, &layout);
            (layout, stages)
        });
        let group = buffers.bind_group(
            device,
            layout,
            &StoredVgInputs {
                visible: &visible,
                counters: &counters,
                instances: &instances,
                cells: &cells,
                types: &types,
                type_handles: &type_handles,
                type_geometry: &type_geometry,
                layer_flags: &layer_flags,
                layer_flag_handles: &layer_flag_handles,
                owned_geometry: &owned,
                sections: &sections,
                owned_composed: Some(&composed_rows),
                placements: Some(&placements),
                cameras: &cameras,
                hiz: hiz.as_ref(),
                near_list: near_list.as_ref(),
                wind: wind.as_ref(),
            },
        );
        Self {
            device,
            queue,
            buffers,
            stages,
            group,
            counters,
        }
    }

    /// One frame over the first `listed` entries of the visible list; the buffers keep what the
    /// frames before left, as the pass's do.
    fn frame(&self, listed: u32) -> Outcome {
        let (device, queue) = (self.device, self.queue);
        queue.write_buffer(&self.counters, 0, bytemuck::bytes_of(&listed));
        let mut encoder = device.create_command_encoder(&Default::default());
        record_vg(
            &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
            self.stages,
            &self.group,
            &self.buffers,
        );
        queue.submit([encoder.finish()]);
        Outcome {
            work: bytemuck::pod_collect_to_vec(&read(
                device,
                queue,
                &self.buffers.work,
                4 * u64::from(WORK_WORDS),
            )),
            count: bytemuck::pod_collect_to_vec(&read(
                device,
                queue,
                &self.buffers.count,
                self.buffers.count.size(),
            )),
            instances: bytemuck::pod_collect_to_vec(&read(
                device,
                queue,
                &self.buffers.instances,
                std::mem::size_of::<GpuVgInstance>() as u64
                    * u64::from(self.buffers.instance_capacity),
            )),
            objects: bytemuck::pod_collect_to_vec(&read(
                device,
                queue,
                &self.buffers.objects,
                std::mem::size_of::<StaticObjectRow>() as u64
                    * u64::from(self.buffers.object_capacity),
            )),
        }
    }
}

/// One frame of `setup` over the four listed plants.
fn run(device: &wgpu::Device, queue: &wgpu::Queue, setup: &Setup) -> Outcome {
    Rig::new(device, queue, setup).frame(4)
}

/// Every row is live and indexes the owner's own object rows.
const ENABLED: u32 = INST_ENABLED | INST_PUBLISHED;
const IMPOSTOR: u32 = INST_IMPOSTOR;
const SECTIONS_SHIFT: u32 = INST_SECTION_SHIFT;
const W_CULLED: u32 = StoredVgBuffers::W_CULLED;
const W_PROXIES: u32 = StoredVgBuffers::W_PROXIES;
const W_CUT: u32 = StoredVgBuffers::W_CUT;
const W_JOBS: u32 = StoredVgBuffers::W_JOBS;

#[test]
fn near_plants_with_a_resident_asset_become_instances_with_a_row_a_section() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, &Setup::default());
    // Plants 0 and 1: near, type 0 resident, two sections. Plant 2 is far only; plant 3's type has
    // no resident asset.
    assert_eq!(out.word(VG_W_LISTED), 2);
    assert_eq!(out.word(VG_W_INSTANCES), 2);
    assert_eq!(out.word(VG_W_OBJECTS), 4);
    assert_eq!(out.word(VG_W_OVERFLOW), 0);
    assert_eq!(
        (
            out.word(W_JOBS),
            out.word(W_PROXIES),
            out.word(W_CULLED),
            out.word(W_CUT)
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(out.count[0], 2, "the run's count is the rows written");
    out.assert_packed();
    let live = out.enabled();
    assert_eq!(live.len(), 2, "the rest of the buffer is disabled");
    let mut bands = 0;
    let mut places = Vec::new();
    for instance in live {
        assert_eq!(instance.asset_slot, SLOT);
        assert_eq!(instance.lod_error_scale, 2.0);
        assert_eq!(instance.flags & !IMPOSTOR, ENABLED | (2 << SECTIONS_SHIFT));
        // Only the plant in the dissolve band is also the impostor's.
        bands += u32::from(instance.flags & IMPOSTOR != 0);
        let first = instance.object_row as usize;
        let (a, b) = (&out.objects[first], &out.objects[first + 1]);
        assert_eq!(
            (
                a.material_slot,
                a.section_index,
                b.material_slot,
                b.section_index
            ),
            (7, 0, 8, 1)
        );
        // Unit scale and no turn: the plant stands where it was put, the sphere half its height up
        // and as far round as the larger of its radius and half its height.
        assert!((a.transform[3][1]).abs() < 1e-3);
        assert!(
            (a.bounds[1] - 3.0).abs() < 1e-3 && (a.bounds[3] - 3.0).abs() < 1e-3,
            "{:?}",
            a.bounds
        );
        assert_eq!(a.transform, a.prev_transform);
        assert_eq!(a.transform, b.transform);
        assert_eq!(sky_of(a), [0.0; 4], "an ordinary type is open");
        assert!(
            [a, b]
                .iter()
                .all(|row| row.flags & helio_mesh_api::INSTANCE_FLAG_NO_DECALS != 0),
            "as its type says"
        );
        assert_eq!(
            [seed_of(a), seed_of(b)],
            [if in_band_at(a) {
                0
            } else {
                a.transform[3][0].round() as u32
            }; 2]
        );
        for column in 0..3 {
            assert!((a.normal_mat[column][column] - 1.0).abs() < 1e-3);
        }
        places.push(a.transform[3][0]);
    }
    assert_eq!(bands, 1);
    places.sort_by(f32::total_cmp);
    assert!(
        (places[0] - 10.0).abs() < 0.01 && (places[1] - 20.0).abs() < 0.01,
        "{places:?}"
    );
}

#[test]
fn plants_past_the_capacity_are_counted_not_written_and_the_totals_say_how_much_to_grow() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(
        &device,
        &queue,
        &Setup {
            instance_capacity: 1,
            ..Default::default()
        },
    );
    assert_eq!(out.enabled().len(), 1);
    assert_eq!(out.word(VG_W_LISTED), 1);
    assert_eq!(out.word(VG_W_OVERFLOW), 1);
    assert_eq!(out.word(VG_W_INSTANCES), 2, "asked for, written or not");
    assert_eq!(out.count[0], 1, "the count never passes the buffer");
}

/// A plant whose object rows find no room has its instance row under the count, so the row is
/// written, disabled: a row the last frame left there is never drawn for it.
#[test]
fn an_instance_without_room_for_its_object_rows_is_written_disabled() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Room for one plant's two object rows.
    let rig = Rig::new(
        &device,
        &queue,
        &Setup {
            object_capacity: 2,
            ..Default::default()
        },
    );
    let out = rig.frame(4);
    assert_eq!(out.word(VG_W_INSTANCES), 2);
    assert_eq!(out.word(VG_W_OVERFLOW), 1);
    assert_eq!(out.count[0], 2, "both rows are under the count");
    assert_eq!(out.enabled().len(), 1, "one of them is disabled");
    assert_eq!(
        out.instances[..2]
            .iter()
            .filter(|i| **i == bytemuck::Zeroable::zeroed())
            .count(),
        1
    );
}

#[test]
fn a_step_of_the_world_origin_leaves_the_rows_frame_relative() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The same plants, the whole world moved by a step of the origin (a multiple of 1024 m) and the
    // frame's origin moved with it: every row is as it was.
    let here = run(&device, &queue, &Setup::default());
    let there = run(
        &device,
        &queue,
        &Setup {
            shift: [1024.0, 2048.0, -3072.0],
            ..Default::default()
        },
    );
    assert_eq!(there.word(VG_W_LISTED), here.word(VG_W_LISTED));
    let close = |a: f32, b: f32| (a - b).abs() < 0.02;
    // The rows are packed in the order the lanes reserved them, so the two runs are matched by
    // where each plant stands.
    let rows = |out: &Outcome| -> Vec<(u32, StaticObjectRow, StaticObjectRow)> {
        let mut rows: Vec<_> = out
            .enabled()
            .iter()
            .map(|i| {
                (
                    i.flags,
                    out.objects[i.object_row as usize],
                    out.objects[i.object_row as usize + 1],
                )
            })
            .collect();
        rows.sort_by(|a, b| a.1.transform[3][0].total_cmp(&b.1.transform[3][0]));
        rows
    };
    let (here, there) = (rows(&here), rows(&there));
    assert_eq!(here.len(), 2);
    assert_eq!(there.len(), here.len());
    for ((flags_a, a0, a1), (flags_b, b0, b1)) in here.iter().zip(&there) {
        assert_eq!(flags_a, flags_b, "the instances are the same");
        for (a, b) in [(a0, b0), (a1, b1)] {
            for column in 0..4 {
                for lane in 0..3 {
                    assert!(
                        close(a.transform[column][lane], b.transform[column][lane]),
                        "transform {:?} {:?}",
                        a.transform,
                        b.transform
                    );
                    assert!(close(
                        a.normal_mat[lane][column.min(2)],
                        b.normal_mat[lane][column.min(2)]
                    ));
                }
            }
            assert_eq!(b.transform, b.prev_transform);
            for lane in 0..4 {
                assert!(
                    close(a.bounds[lane], b.bounds[lane]),
                    "bounds {:?} {:?}",
                    a.bounds,
                    b.bounds
                );
            }
        }
    }
}

/// A type drawn composed: each near plant becomes one composed instance a placement (the
/// prototype's slot, the type's sections), its object rows placed by the plant times the placement
/// and carrying the prototype's first part row and the placement's first rank; the plant in the
/// dissolve band keeps its impostor share; far and not-resident plants write nothing. Placements
/// whose bounds are not known are all written.
#[test]
fn a_composed_type_writes_an_instance_a_placement_with_its_part_and_rank_words() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // A view height, so sizes are known: unknown bounds are still never culled by them.
    let out = run(
        &device,
        &queue,
        &Setup {
            placements: composed_placements(),
            view_height: VIEW_HEIGHT,
            ..Default::default()
        },
    );
    // Plants 0 and 1 (near, type 0): two placements each, two rows a placement.
    assert_eq!(out.word(W_JOBS), 2);
    assert_eq!(out.word(VG_W_INSTANCES), 4);
    assert_eq!(out.word(VG_W_OBJECTS), 8);
    assert_eq!(out.word(VG_W_OVERFLOW), 0);
    assert_eq!(
        (out.word(W_PROXIES), out.word(W_CULLED), out.word(W_CUT)),
        (0, 0, 0)
    );
    assert_eq!(out.count[0], 4);
    out.assert_packed();
    let written: Vec<&GpuVgInstance> = out.instances.iter().filter(|i| i.flags != 0).collect();
    assert_eq!(written.len(), 4);
    let mut seen = Vec::new();
    for instance in written {
        assert_eq!(
            instance.flags & (ENABLED | INST_COMPOSED),
            ENABLED | INST_COMPOSED
        );
        assert_eq!(instance.flags >> SECTIONS_SHIFT & 0xff, 2);
        let placement = COMPOSED_PLACEMENTS
            .iter()
            .position(|p| p.0 == instance.asset_slot)
            .expect("a prototype's slot");
        let (_, t, parts_base, rank_base) = COMPOSED_PLACEMENTS[placement];
        let rows = &out.objects[instance.object_row as usize..instance.object_row as usize + 2];
        // The plant stands at x = z = 10 (plant 0) or 20 (plant 1), unrotated, scale 1.
        let x = rows[0].transform[3][0] - t[0];
        let z = rows[0].transform[3][2] - t[2];
        assert!(
            (x - z).abs() < 1e-3 && ((x - 10.0).abs() < 1e-3 || (x - 20.0).abs() < 1e-3),
            "placed at {x}, {z}"
        );
        let in_band = (x - 20.0).abs() < 1e-3;
        assert_eq!(instance.flags & IMPOSTOR != 0, in_band);
        for (s, row) in rows.iter().enumerate() {
            assert_eq!(row.first_index, parts_base);
            assert_eq!(row.index_count, rank_base);
            assert_eq!(row.material_slot, [7, 8][s]);
            assert_eq!(row.section_index, s as u32);
            assert_ne!(
                row.flags & helio_mesh_api::INSTANCE_FLAG_NO_DECALS,
                0,
                "as its type says"
            );
            assert_eq!(
                seed_of(row),
                if in_band { 0 } else { 10 },
                "the plant's seed is on every row of it"
            );
        }
        seen.push((placement, in_band));
    }
    seen.sort();
    assert_eq!(seen, vec![(0, false), (0, true), (1, false), (1, true)]);
}

/// A placement's rows carry the sky its crown hides from it, in its prototype's space, whichever
/// way it is turned and scaled; one with none is open, and so is one whose bounds are not known.
#[test]
fn a_placement_s_rows_carry_its_crown_sky() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let word = pack_crown_sky(0.6, [0.5, -0.25, 0.1]);
    let mut turned = placement(0, 11, [1.0, 0.0, 0.0], 3, 0);
    // A quarter turn about up, half as large again.
    turned.transform = [
        [0.0, 0.0, 1.5, 1.0],
        [0.0, 1.5, 0.0, 0.5],
        [-1.5, 0.0, 0.0, 0.25],
    ];
    let turned = OwnedPlacement {
        sky: word,
        ..bounded(turned, 0.8)
    };
    let open = bounded(placement(1, 12, [0.0, 0.0, 1.0], 5, 4), 0.5);
    let unknown = OwnedPlacement {
        sky: word,
        ..placement(2, 13, [0.0, 0.0, 1.0], 7, 8)
    };
    let out = run(
        &device,
        &queue,
        &Setup {
            placements: vec![turned, open, unknown],
            ..Default::default()
        },
    );
    assert_eq!(out.word(VG_W_INSTANCES), 6);
    let wants = crown_sky_plane(word, turned.sphere, &turned.transform);
    for instance in out.enabled() {
        for row in &out.objects[instance.object_row as usize..instance.object_row as usize + 2] {
            let got = sky_of(row);
            if instance.asset_slot == 11 {
                for k in 0..4 {
                    assert!((got[k] - wants[k]).abs() < 2e-3, "{got:?}, wants {wants:?}");
                }
            } else {
                assert_eq!(got, [0.0; 4], "slot {} is open", instance.asset_slot);
            }
        }
    }
}

/// A placement whose sphere is outside the view writes no instance and no object row, and reserves
/// none; one in the same place whose bounds are not known is written.
#[test]
fn a_placement_outside_the_frustum_writes_no_row() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Placement 0 a metre from the plant, in view. Placements 1 and 2 thirty metres back along the
    // view's axis: behind the eye for both plants (they stand 14 m and 28 m in front of it).
    let behind = [-30.0, 0.0, -30.0];
    let placements = vec![
        bounded(placement(0, 11, [1.0, 0.0, 0.0], 3, 0), 0.5),
        bounded(placement(1, 12, behind, 5, 4), 0.5),
        placement(2, 13, behind, 7, 8),
    ];
    let out = run(
        &device,
        &queue,
        &Setup {
            placements,
            ..Default::default()
        },
    );
    assert_eq!(out.word(W_JOBS), 2);
    assert_eq!(out.word(W_CULLED), 2, "one placement a plant");
    assert_eq!(
        out.word(VG_W_INSTANCES),
        4,
        "rows are asked for the placements that pass only"
    );
    assert_eq!(out.word(VG_W_OBJECTS), 8);
    assert_eq!(out.word(VG_W_OVERFLOW), 0);
    assert_eq!(out.count[0], 4);
    out.assert_packed();
    let mut slots: Vec<u32> = out.enabled().iter().map(|i| i.asset_slot).collect();
    slots.sort_unstable();
    assert_eq!(
        slots,
        vec![11, 11, 13, 13],
        "the culled placement's prototype is in no row"
    );
}

/// A composed plant narrower than its proxy's size, whose proxy error is under a pixel, writes one
/// ordinary instance of the proxy and queues no placements.
#[test]
fn a_plant_under_the_proxy_size_writes_one_instance() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    const PROXY: u32 = 21;
    // Both plants are about 58 and 29 pixels wide in a view 256 high; a centimetre of error is
    // about an eighth of a pixel at the nearer one.
    let setup = |proxy, view_height| Setup {
        placements: composed_placements(),
        proxy: Some(proxy),
        view_height,
        ..Default::default()
    };
    let out = run(&device, &queue, &setup((PROXY, 0.01, 1.0e6), VIEW_HEIGHT));
    assert_eq!(out.word(W_PROXIES), 2);
    assert_eq!(out.word(W_JOBS), 0, "no placements are queued");
    assert_eq!(out.word(VG_W_INSTANCES), 2);
    assert_eq!(out.word(VG_W_OBJECTS), 4);
    assert_eq!(out.word(VG_W_LISTED), 2);
    assert_eq!(out.count[0], 2);
    out.assert_packed();
    let live = out.enabled();
    assert_eq!(live.len(), 2);
    let mut bands = 0;
    for instance in live {
        assert_eq!(instance.asset_slot, PROXY);
        assert_eq!(
            instance.flags & INST_COMPOSED,
            0,
            "a proxy is an ordinary instance: its clusters carry no parts"
        );
        assert_eq!(instance.flags & !IMPOSTOR, ENABLED | (2 << SECTIONS_SHIFT));
        bands += u32::from(instance.flags & IMPOSTOR != 0);
        let rows = &out.objects[instance.object_row as usize..instance.object_row as usize + 2];
        assert_eq!(
            (rows[0].material_slot, rows[1].material_slot),
            (7, 8),
            "the proxy's sections"
        );
        assert_eq!(
            [sky_of(&rows[0]), sky_of(&rows[1])],
            [PROXY_SKY; 2],
            "the sky the crown hides from the proxy"
        );
        // Placed as the plant, with the plant's sphere.
        let x = rows[0].transform[3][0];
        assert!(
            (x - 10.0).abs() < 1e-2 || (x - 20.0).abs() < 1e-2,
            "placed at {x}"
        );
        assert!((rows[0].bounds[3] - 3.0).abs() < 1e-3);
    }
    assert_eq!(
        bands, 1,
        "the plant in the dissolve band keeps its impostor share"
    );

    // 12 cm of error is over a pixel at the nearer plant (about 1.5) and under one at the farther
    // (about 0.65): each plant decides for itself.
    let mixed = run(&device, &queue, &setup((PROXY, 0.12, 1.0e6), VIEW_HEIGHT));
    assert_eq!((mixed.word(W_PROXIES), mixed.word(W_JOBS)), (1, 1));
    assert_eq!(mixed.word(VG_W_INSTANCES), 3, "a proxy and two placements");
    let proxies: Vec<&GpuVgInstance> = mixed
        .enabled()
        .into_iter()
        .filter(|i| i.asset_slot == PROXY)
        .collect();
    assert_eq!(proxies.len(), 1);
    assert!(
        (mixed.objects[proxies[0].object_row as usize].transform[3][0] - 20.0).abs() < 1e-2,
        "the farther plant"
    );
    mixed.assert_packed();

    // Never the proxy: an error over a pixel everywhere, a plant wider than the proxy's size, a
    // proxy that is not resident, an error that is not known, a view whose size is not known.
    for (why, proxy, view_height) in [
        ("error over a pixel", (PROXY, 0.5, 1.0e6), VIEW_HEIGHT),
        (
            "wider than the proxy's size",
            (PROXY, 0.01, 10.0),
            VIEW_HEIGHT,
        ),
        (
            "proxy not resident",
            (OWNED_GEOMETRY_NOT_READY, 0.01, 1.0e6),
            VIEW_HEIGHT,
        ),
        ("error not known", (PROXY, 0.0, 1.0e6), VIEW_HEIGHT),
        ("size not known", (PROXY, 0.01, 0.0), VIEW_HEIGHT),
        ("view height not known", (PROXY, 0.01, 1.0e6), 0),
    ] {
        let out = run(&device, &queue, &setup(proxy, view_height));
        assert_eq!((out.word(W_PROXIES), out.word(W_JOBS)), (0, 2), "{why}");
        assert_eq!(out.word(VG_W_INSTANCES), 4, "{why}: every placement");
        assert!(
            out.enabled().iter().all(|i| i.flags & INST_COMPOSED != 0),
            "{why}"
        );
    }
}

/// A placement narrower than the size floor is not written; with no view height nothing is decided
/// by a size, and it is.
/// A composed plant there is no job for draws as its proxy, the coarser form, rather than not at all;
/// without a resident proxy it is counted as dropped.
#[test]
fn a_plant_without_a_compose_job_draws_as_its_proxy() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    const PROXY: u32 = 21;
    // 100 m of error: by size neither plant draws as its proxy.
    let setup = |proxy| Setup {
        placements: composed_placements(),
        proxy,
        view_height: VIEW_HEIGHT,
        jobs: 1,
        ..Default::default()
    };
    let out = run(&device, &queue, &setup(Some((PROXY, 100.0, 1.0e6))));
    assert_eq!(
        (
            out.word(W_JOBS),
            out.word(W_PROXIES),
            out.word(VG_W_OVERFLOW)
        ),
        (2, 1, 0)
    );
    assert_eq!(
        out.word(VG_W_INSTANCES),
        3,
        "one plant's two placements and the other's proxy"
    );
    assert_eq!(
        out.enabled()
            .iter()
            .filter(|i| i.asset_slot == PROXY && i.flags & INST_COMPOSED == 0)
            .count(),
        1
    );
    out.assert_packed();

    let without = run(&device, &queue, &setup(None));
    assert_eq!(
        (
            without.word(W_JOBS),
            without.word(W_PROXIES),
            without.word(VG_W_OVERFLOW)
        ),
        (2, 0, 1)
    );
    assert_eq!(without.word(VG_W_INSTANCES), 2);
}

#[test]
fn a_placement_under_the_size_floor_writes_no_row() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Half a metre is about ten pixels wide at the nearer plant; two millimetres is a fiftieth of one.
    let placements = || {
        vec![
            bounded(placement(0, 11, [1.0, 0.0, 0.0], 3, 0), 0.5),
            bounded(placement(1, 12, [0.0, 0.0, 2.0], 5, 4), 0.001),
        ]
    };
    let out = run(
        &device,
        &queue,
        &Setup {
            placements: placements(),
            view_height: VIEW_HEIGHT,
            ..Default::default()
        },
    );
    assert_eq!(out.word(W_CULLED), 2);
    assert_eq!(out.word(VG_W_INSTANCES), 2);
    assert!(out.enabled().iter().all(|i| i.asset_slot == 11));
    out.assert_packed();
    let unbounded = run(
        &device,
        &queue,
        &Setup {
            placements: placements(),
            ..Default::default()
        },
    );
    assert_eq!(
        (unbounded.word(W_CULLED), unbounded.word(VG_W_INSTANCES)),
        (0, 4)
    );
}

/// A placement behind the depth the last frame drew writes no row; one in front of it, and one
/// whose bounds are not known, are written.
#[test]
fn a_placement_hidden_by_the_last_frame_s_depth_writes_no_row() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let placements = || {
        vec![
            bounded(placement(0, 11, [1.0, 0.0, 0.0], 3, 0), 0.5),
            placement(1, 12, [0.0, 0.0, 2.0], 5, 4),
        ]
    };
    // Reversed depth: 1 is the near plane, so every texel is an occluder in front of everything.
    let hidden = run(
        &device,
        &queue,
        &Setup {
            placements: placements(),
            view_height: VIEW_HEIGHT,
            hiz: Some(1.0),
            ..Default::default()
        },
    );
    assert_eq!(
        hidden.word(W_CULLED),
        2,
        "the bounded placement of each plant"
    );
    assert_eq!(hidden.word(VG_W_INSTANCES), 2);
    assert!(
        hidden.enabled().iter().all(|i| i.asset_slot == 12),
        "the placement with no bounds is never hidden"
    );
    hidden.assert_packed();
    // 0 is the sky: nothing was drawn, nothing is hidden.
    let open = run(
        &device,
        &queue,
        &Setup {
            placements: placements(),
            view_height: VIEW_HEIGHT,
            hiz: Some(0.0),
            ..Default::default()
        },
    );
    assert_eq!((open.word(W_CULLED), open.word(VG_W_INSTANCES)), (0, 4));
}

/// A frame that writes fewer rows than the last leaves none of the last frame's past its count,
/// with no clear of the buffer: the rows between the two counts are zeroed.
#[test]
fn rows_the_last_frame_wrote_past_this_frame_s_count_are_zeroed() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let rig = Rig::new(
        &device,
        &queue,
        &Setup {
            placements: composed_placements(),
            ..Default::default()
        },
    );
    let first = rig.frame(4);
    assert_eq!(first.count, vec![4, 4, 4, 0], "four rows, nothing to trim");
    assert_eq!(first.enabled().len(), 4);
    // Only plant 0 is listed: its two placements.
    let second = rig.frame(1);
    assert_eq!(
        second.count,
        vec![2, 2, 4, 0],
        "two rows; the last frame's third and fourth are trimmed"
    );
    assert_eq!(second.enabled().len(), 2);
    second.assert_packed();
    let third = rig.frame(0);
    assert_eq!(third.count, vec![0, 0, 2, 0]);
    assert!(third
        .instances
        .iter()
        .all(|i| *i == bytemuck::Zeroable::zeroed()));
    // And it grows again.
    let fourth = rig.frame(4);
    assert_eq!(fourth.count[0], 4);
    assert_eq!(fourth.enabled().len(), 4);
    fourth.assert_packed();
}

/// With the cull's near list a lane reads one of its entries, never the rest of the visible list.
#[test]
fn the_near_list_names_the_plants_read() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The list names plant 1 only (the cull would name plants 0, 1 and 3: this is a shorter list to
    // show it is the one read).
    let out = run(
        &device,
        &queue,
        &Setup {
            near_list: Some(vec![1]),
            ..Default::default()
        },
    );
    assert_eq!(out.word(VG_W_INSTANCES), 1);
    let live = out.enabled();
    assert_eq!(live.len(), 1);
    assert_ne!(
        live[0].flags & IMPOSTOR,
        0,
        "plant 1 is the one in the dissolve band"
    );
    assert!((out.objects[live[0].object_row as usize].transform[3][0] - 20.0).abs() < 1e-2);
    // An entry past the visible list's count is skipped.
    let past = run(
        &device,
        &queue,
        &Setup {
            near_list: Some(vec![9, 0]),
            ..Default::default()
        },
    );
    assert_eq!(past.word(VG_W_INSTANCES), 1);
}

/// The compose stage's loop is bounded: a plant with more placements than the bound walks the
/// bound's worth and counts the rest (`SHADER_LOOP_AUDIT.md`); an ordinary plant cuts none (the
/// tests above assert 0).
#[test]
fn a_plant_with_more_placements_than_the_bound_is_cut_and_counted() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Every placement behind the eye, so none is written: the walk is what is measured.
    let over: u32 = 100;
    let count = 65536 + over;
    let placements: Vec<OwnedPlacement> = (0..count)
        .map(|i| bounded(placement(i, 11, [-30.0, 0.0, -30.0], 3, 0), 0.5))
        .collect();
    let out = run(
        &device,
        &queue,
        &Setup {
            placements,
            ..Default::default()
        },
    );
    assert_eq!(out.word(W_JOBS), 2);
    assert_eq!(
        out.word(W_CUT),
        2 * over,
        "the placements past the bound, of both plants"
    );
    assert_eq!(out.word(W_CULLED), 2 * 65536, "the placements walked");
    assert_eq!(out.word(VG_W_INSTANCES), 0);
    assert_eq!(out.count[0], 0);
}

/// The switch between a plant's proxy and its placements is a choice of one, a plant at a time: at
/// every error a plant is drawn exactly once, as its proxy or as its placements, never as both (a
/// doubled plant) and never as neither (a hole), and a larger error never brings a proxy back. With
/// the proxy drawn only where its error is under a pixel (`PROXY_MAX_ERROR_PIXELS`) and under the
/// size its cook gated it at against the full plant, the change of representation moves nothing by
/// a pixel: there is no frame in which a plant is missing or drawn twice for a pop to show in.
#[test]
fn a_plant_is_drawn_as_its_proxy_or_as_its_placements_never_both_and_never_neither() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    const PROXY: u32 = 21;
    let mut last = 2;
    // From an eighth of a pixel of error at the nearer plant to many pixels at both, through each
    // plant's own threshold (about 8 cm for the nearer, 18 cm for the farther).
    for error in [0.005, 0.01, 0.05, 0.07, 0.09, 0.12, 0.17, 0.2, 0.5, 2.0] {
        let setup = Setup {
            placements: composed_placements(),
            proxy: Some((PROXY, error, 1.0e6)),
            view_height: VIEW_HEIGHT,
            ..Default::default()
        };
        let out = run(&device, &queue, &setup);
        let (proxies, jobs) = (out.word(W_PROXIES), out.word(W_JOBS));
        assert_eq!(
            proxies + jobs,
            2,
            "error {error}: {proxies} proxies, {jobs} drawn as placements"
        );
        assert!(
            proxies <= last,
            "error {error}: a larger error brought a proxy back"
        );
        last = proxies;
        let live = out.enabled();
        let as_proxy = live
            .iter()
            .filter(|i| i.asset_slot == PROXY && i.flags & INST_COMPOSED == 0)
            .count() as u32;
        let as_placements = live.iter().filter(|i| i.flags & INST_COMPOSED != 0).count() as u32;
        assert_eq!(
            (as_proxy, as_placements),
            (proxies, 2 * jobs),
            "error {error}: a proxy a plant, or its two placements"
        );
        out.assert_packed();
    }
    assert_eq!(last, 0, "many pixels of error: no proxy");
}

/// `helio_vg_format::INST_SWAYS`.
const SWAYS: u32 = 1 << 10;

/// The object rows of the enabled instances, a list a row of `out` in the order of where the plant
/// and the placement stand, which the lean does not change (a row's `bounds`, its parts).
fn rows_in_place_order(out: &Outcome) -> Vec<(u32, StaticObjectRow)> {
    let mut rows: Vec<_> = out
        .enabled()
        .iter()
        .map(|i| (i.flags, out.objects[i.object_row as usize]))
        .collect();
    rows.sort_by(|(_, a), (_, b)| {
        a.bounds[0]
            .total_cmp(&b.bounds[0])
            .then(a.first_index.cmp(&b.first_index))
            .then(a.index_count.cmp(&b.index_count))
    });
    rows
}

/// The plant tier of the wind on the virtual-geometry rows, ordinary types and composed placements
/// alike: without a wind they are bit for bit the upright ones; in one they lean about the root and
/// move from the previous frame's lean, and their instances say they sway.
#[test]
fn virtual_geometry_rows_lean_in_the_wind_and_move_from_the_previous_frame() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    for placements in [Vec::new(), composed_placements()] {
        let composed = !placements.is_empty();
        let case = |wind| {
            let setup = Setup {
                placements: placements.clone(),
                wind,
                ..Default::default()
            };
            rows_in_place_order(&run(&device, &queue, &setup))
        };
        let still = case(None);
        assert!(!still.is_empty());
        for (flags, row) in &still {
            assert_eq!(flags & SWAYS, 0);
            assert_eq!(row.transform, row.prev_transform);
        }
        // A wind of no speed leaves every row as it was.
        let calm = case(Some((0.0, [1.0, 0.9, 1.0, 0.0])));
        for ((_, a), (_, b)) in calm.iter().zip(&still) {
            assert_eq!(bytemuck::bytes_of(a), bytemuck::bytes_of(b));
        }

        let leaned = case(Some((8.0, [1.0, 0.9, 1.0, 0.0])));
        assert_eq!(leaned.len(), still.len(), "composed: {composed}");
        for ((flags, row), (_, upright)) in leaned.iter().zip(&still) {
            assert_eq!(flags & SWAYS, SWAYS);
            assert_eq!(
                row.bounds, upright.bounds,
                "the sphere keys the hand-over and stays upright"
            );
            assert_ne!(row.transform, upright.transform, "the wind leans the plant");
            assert_ne!(
                row.transform, row.prev_transform,
                "it moved since the previous frame"
            );
            // A horizontal shear moves no height.
            for column in 0..4 {
                assert_eq!(row.transform[column][1], upright.transform[column][1]);
            }
            // The normal matrix stays the inverse transpose (these plants have unit scale).
            for n in 0..3 {
                for m in 0..3 {
                    let dot: f32 = (0..3)
                        .map(|i| row.normal_mat[n][i] * row.transform[m][i])
                        .sum();
                    assert!(
                        (dot - f32::from(n == m)).abs() < 1e-3,
                        "normal {n} against column {m}: {dot}"
                    );
                }
            }
        }

        // No time passed: the previous position is the current one.
        for (_, row) in case(Some((8.0, [1.0, 1.0, 1.0, 0.0]))) {
            assert_eq!(row.transform, row.prev_transform);
        }
    }
}

/// A sun's face looking straight down on the box `x`, `z`, 200 m deep from 100 m up.
fn face_over(x: [f32; 2], z: [f32; 2]) -> glam::Mat4 {
    let centre = glam::Vec3::new((x[0] + x[1]) * 0.5, 0.0, (z[0] + z[1]) * 0.5);
    let half = [(x[1] - x[0]) * 0.5, (z[1] - z[0]) * 0.5];
    let view = glam::camera::rh::view::look_at_mat4(
        centre + glam::Vec3::Y * 100.0,
        centre,
        glam::Vec3::NEG_Z,
    );
    glam::camera::rh::proj::directx::orthographic(-half[0], half[0], -half[1], half[1], 0.0, 200.0)
        * view
}

/// The composed placements with a sphere of a quarter metre each: placement 0 of the plant at
/// (p, p) stands at (p + 1, p), placement 1 at (p, p + 2).
fn small_placements() -> Vec<OwnedPlacement> {
    composed_placements()
        .into_iter()
        .map(|p| bounded(p, 0.25))
        .collect()
}

/// A shadow face expands the composed plants of its list against its own side planes
/// (Plugin_Meshes#46). No camera is bound: the plant the main view only has in its far band (at
/// 30) is expanded like the others where the face reaches it.
#[test]
fn a_face_writes_the_placements_inside_its_planes_and_none_outside() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let rows = |face: glam::Mat4| {
        run(
            &device,
            &queue,
            &Setup {
                placements: small_placements(),
                face: Some(face),
                ..Default::default()
            },
        )
    };
    let places = |out: &Outcome| {
        let mut places: Vec<[i32; 2]> = out
            .enabled()
            .iter()
            .map(|i| {
                assert_eq!(
                    i.flags,
                    ENABLED | INST_COMPOSED | (2 << SECTIONS_SHIFT),
                    "no impostor share: the face has no other caster of this plant's pixels"
                );
                let row = &out.objects[i.object_row as usize];
                [
                    row.transform[3][0].round() as i32,
                    row.transform[3][2].round() as i32,
                ]
            })
            .collect();
        places.sort_unstable();
        places
    };

    // Both placements of the plant at 10, and of the plant at 20 the one short of z = 21.
    let out = rows(face_over([0.0, 25.0], [-1.0, 21.0]));
    assert_eq!(places(&out), [[10, 12], [11, 10], [21, 20]]);
    assert_eq!(out.word(W_CULLED), 3);
    assert_eq!(out.word(VG_W_OVERFLOW), 0);
    out.assert_packed();

    // Around the plant the main view has as far only.
    let out = rows(face_over([25.0, 35.0], [25.0, 35.0]));
    assert_eq!(places(&out), [[30, 32], [31, 30]]);

    // A face that reaches no plant.
    let out = rows(face_over([200.0, 300.0], [200.0, 300.0]));
    assert!(out.enabled().is_empty());
    assert_eq!(out.count[0], 0);
}

/// An ordinary type casts its impostor: a face writes no geometry for it, and none draws as a proxy
/// for being small, as a face has no size on screen.
#[test]
fn a_face_writes_composed_types_only_and_never_their_proxy_for_size() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let everything = face_over([0.0, 50.0], [0.0, 50.0]);
    let ordinary = run(
        &device,
        &queue,
        &Setup {
            face: Some(everything),
            ..Default::default()
        },
    );
    assert!(ordinary.enabled().is_empty());
    assert_eq!(ordinary.word(VG_W_OVERFLOW), 0);

    // A proxy the main view would take for so small a plant.
    let out = run(
        &device,
        &queue,
        &Setup {
            placements: small_placements(),
            proxy: Some((5, 0.001, 1.0e6)),
            face: Some(everything),
            ..Default::default()
        },
    );
    assert_eq!(out.word(W_PROXIES), 0);
    assert_eq!(
        out.enabled().len(),
        6,
        "two placements of each of three plants"
    );
}
