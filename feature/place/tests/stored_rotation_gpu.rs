//! Stored plants that do not stand upright, on a software adapter: sloped, hanging, stretched and
//! mirrored ones beside an upright one. A drawer draws a plant from its row alone, so each row is held
//! against the one an object of that transform has: its matrix, the inverse transpose for its normals, a
//! sphere round all of it. The Clade's row, the impostor's row, the sun tracer's caster, and the cull
//! of a plant that hangs into the view from outside it. Skipped (it says so) where the machine has no
//! software adapter.

mod common;

use std::sync::OnceLock;

use common::{read, software_device, upload};
use glam::{Mat3, Quat, Vec3, Vec4Swizzles};
use helio_core::{CommandRecorder, GpuCameraUniforms};
use helio_foliage_api::{
    size_octave, PlacedInstance, StoredCounters, StoredFoliage, StoredForm, StoredType,
    StoredTypeAtlas, StoredTypeGeometry, StoredTypeGpu, StoredVisible, CLASS_FAR, CLASS_NEAR,
    DEPTH_BIN_SHIFT, LAYER_VIRTUAL_GEOMETRY, SIZE_SHIFT, VISIBLE_CAPACITY,
};
use helio_mesh_api::{
    owned_geometry_key, GpuInstanceData, GpuVgInstance, ImpostorReadyRow, OwnedComposedRow,
    OwnedGeometryRow, OwnedPlacement, StaticObjectRow, TracedCasterSource, TracedGather,
    TracedTree, INST_ENABLED, OWNED_GEOMETRY_NOT_READY, TRACED_COUNT_TREES, TRACED_PLACED,
};
use helio_pass_foliage_place::{
    cull_layout, cull_pipelines, expand_layout, expand_pipelines, record_expand, record_vg,
    vg_layout, vg_pipelines, StoredCullStages, StoredCullUniforms, StoredExpandBuffers,
    StoredExpandInputs, StoredExpandStages, StoredExpandUniforms, StoredShadowPools,
    StoredTracedSource, StoredVgBuffers, StoredVgInputs, StoredVgStages, CELL_CAPACITY,
    MIN_INSTANCES, MIN_JOBS, MIN_OBJECTS,
};
use wgpu::util::DeviceExt;

const RADIUS: f32 = 2.0;
const HEIGHT: f32 = 20.0;
const ATLAS: [u32; 4] = [1, 2, 3, 4];
const ATLAS_SLOT: u32 = 6;

struct Stages {
    cull: (wgpu::BindGroupLayout, StoredCullStages),
    expand: (wgpu::BindGroupLayout, StoredExpandStages),
    vg: (wgpu::BindGroupLayout, StoredVgStages),
}

/// Words of a `FrameWind`.
const WIND_WORDS: usize = helio_frame_api::wind::FRAME_BYTES as usize / 4;

/// The frame's wind (`FrameWind`): `speed` m/s along +x, no gusts.
fn blowing(speed: f32) -> [f32; WIND_WORDS] {
    let mut wind = [0.0; WIND_WORDS];
    wind[0] = speed;
    wind
}

/// The pipelines under test, compiled once.
fn stages(device: &wgpu::Device) -> &'static Stages {
    static STAGES: OnceLock<Stages> = OnceLock::new();
    STAGES.get_or_init(|| {
        let (cull, expand, vg) = (
            cull_layout(device),
            expand_layout(device),
            vg_layout(device),
        );
        let made = (
            cull_pipelines(device, &cull),
            expand_pipelines(device, &expand),
            vg_pipelines(device, &vg),
        );
        Stages {
            cull: (cull, made.0),
            expand: (expand, made.1),
            vg: (vg, made.2),
        }
    })
}

/// The plants, each at its own place on the ground.
fn poses() -> Vec<PlacedInstance> {
    let turn = |yaw: f32, pitch: f32, roll: f32| {
        Quat::from_euler(
            glam::EulerRot::YXZ,
            yaw.to_radians(),
            pitch.to_radians(),
            roll.to_radians(),
        )
    };
    [
        (turn(140.0, 0.0, 0.0), Vec3::splat(1.2)),
        (turn(90.0, 25.0, -12.0), Vec3::splat(0.8)),
        (turn(30.0, 178.0, 20.0), Vec3::ONE),
        (turn(-70.0, 95.0, 0.0), Vec3::new(1.0, 1.4, 0.8)),
        (turn(10.0, 60.0, 45.0), Vec3::new(-1.0, 1.0, 1.0)),
        (turn(0.0, 0.0, 0.0), Vec3::new(0.7, 1.0, -1.3)),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (rotation, scale))| {
        PlacedInstance::new(
            0,
            [10.0 + 8.0 * i as f64, 3.0 * i as f64, 20.0],
            rotation,
            scale,
        )
    })
    .collect()
}

/// The buffers of a layer of `placed`, all of one type, in row 0 of every table.
struct Scene {
    layer: StoredFoliage,
    instances: wgpu::Buffer,
    instance_handles: wgpu::Buffer,
    cells: wgpu::Buffer,
    cell_handles: wgpu::Buffer,
    types: wgpu::Buffer,
    type_handles: wgpu::Buffer,
    type_atlas: wgpu::Buffer,
    ready: wgpu::Buffer,
    layer_rows: wgpu::Buffer,
    layer_flags: wgpu::Buffer,
    layer_flag_handles: wgpu::Buffer,
    type_geometry: wgpu::Buffer,
}

impl Scene {
    fn new(device: &wgpu::Device, placed: Vec<PlacedInstance>) -> Self {
        let types = vec![StoredType {
            mesh: "a.mesh".into(),
            materials: String::new(),
            radius: RADIUS,
            height: HEIGHT,
        }];
        let layer = StoredFoliage::build(128.0, types, placed);
        Self {
            instances: upload(device, "instances", &layer.instances),
            instance_handles: upload(
                device,
                "instance handles",
                &[[0u32, layer.instances.len() as u32]],
            ),
            cells: upload(device, "cells", &layer.cells),
            cell_handles: upload(device, "cell handles", &[[0u32, layer.cells.len() as u32]]),
            types: upload(
                device,
                "types",
                &[StoredTypeGpu {
                    radius: RADIUS,
                    height: HEIGHT,
                    draw_ends: 0,
                    flags: 0,
                    sway: 1.0,
                    options: 0,
                }],
            ),
            type_handles: upload(device, "type handles", &[[0u32, 1]]),
            type_atlas: upload(device, "type atlas", &[StoredTypeAtlas { key: ATLAS }]),
            ready: upload(
                device,
                "ready",
                &[
                    ImpostorReadyRow {
                        key: ATLAS,
                        slot: ATLAS_SLOT,
                        _pad: [0; 3],
                    },
                    ImpostorReadyRow::PADDING,
                ],
            ),
            layer_rows: upload(device, "layer rows", &[1u32, 0, 0, 0]),
            layer_flags: upload(device, "layer flags", &[LAYER_VIRTUAL_GEOMETRY]),
            layer_flag_handles: upload(device, "layer flag handles", &[[0u32, 1]]),
            type_geometry: upload(
                device,
                "type geometry",
                &[StoredTypeGeometry::new(owned_geometry_key("a.mesh", ""))],
            ),
            layer,
        }
    }

    /// Every plant of the layer as the cull lists it, of `class`.
    fn listed(&self, class: u32) -> Vec<StoredVisible> {
        let bits = class << 16 | 100 << DEPTH_BIN_SHIFT | size_octave(100.0) << SIZE_SHIFT;
        let cells = self.layer.cells.iter().enumerate();
        cells
            .flat_map(|(i, cell)| {
                (0..cell.count).map(move |k| StoredVisible {
                    instance: cell.first_slot() + k * cell.form().slots(),
                    cell: i as u32,
                    layer: 0,
                    kind_class: bits,
                })
            })
            .collect()
    }
}

/// A row as a drawer reads it.
#[derive(Clone, Copy)]
struct Row {
    model: glam::Mat4,
    previous: glam::Mat4,
    normals: Mat3,
    sphere: glam::Vec4,
}

fn row_of(model: &[f32], previous: &[f32], normals: &[f32], sphere: [f32; 4]) -> Row {
    let column = |i: usize| Vec3::new(normals[i * 4], normals[i * 4 + 1], normals[i * 4 + 2]);
    Row {
        model: glam::Mat4::from_cols_slice(model),
        previous: glam::Mat4::from_cols_slice(previous),
        normals: Mat3::from_cols(column(0), column(1), column(2)),
        sphere: sphere.into(),
    }
}

/// `rows` are the rows an object of each of `placed` has, one a plant.
fn assert_rows(rows: &[Row], placed: &[PlacedInstance], what: &str) {
    assert_eq!(rows.len(), placed.len(), "{what}");
    for plant in placed {
        let at = Vec3::from_array(plant.position.map(|v| v as f32));
        let row = rows
            .iter()
            .find(|row| row.model.w_axis.xyz().distance(at) < 0.01)
            .unwrap_or_else(|| panic!("{what}: {at}"));
        let want = plant.matrix();
        // A one-slot record keeps its tilts to an eighth of a degree.
        let narrow = (want.x_axis.length() - want.y_axis.length()).abs() < 1e-3
            && want.determinant() > 0.0
            && want.y_axis.y > 0.0;
        let within = if narrow { 0.004 } else { 0.0002 };
        let got = Mat3::from_mat4(row.model);
        assert!(got.abs_diff_eq(want, within), "{what}: {got} {want}");
        // The drawers use its normals' direction only.
        let normals = want.inverse().transpose();
        for i in 0..3 {
            let (got, want) = (row.normals.col(i), normals.col(i));
            assert!(
                got.abs_diff_eq(want, 0.01 * want.length()),
                "{what}: normal {i} {got} {want}"
            );
        }
        // The plant's own axis from its base to its top is in the sphere, wherever it points.
        let middle = at + want * Vec3::Y * HEIGHT * 0.5;
        assert!(
            row.sphere.xyz().distance(middle) < 0.1,
            "{what}: {} {middle}",
            row.sphere
        );
        for end in [0.0, HEIGHT] {
            let end = at + want * Vec3::Y * end;
            assert!(
                row.sphere.xyz().distance(end) <= row.sphere.w + 0.05,
                "{what}: {} {end}",
                row.sphere
            );
        }
    }
}

/// The impostor rows of every plant of the scene, the wind along +x at 8 m/s with the lean's clock `sway`.
fn impostors(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    sway: [f32; 4],
) -> Vec<Row> {
    let (layout, stages) = &stages(device).expand;
    let listed = scene.listed(CLASS_FAR);
    let n = listed.len() as u32;
    let visible = upload(device, "visible", &listed);
    let counters = upload(device, "counters", &[n, 0, 1, 1, n, 0, n, 0]);
    let wind = upload(device, "wind", &blowing(8.0));
    let buffers = StoredExpandBuffers::new(device, 16);
    let uniforms = StoredExpandUniforms {
        sway,
        ..buffers.uniforms_of(VISIBLE_CAPACITY, false)
    };
    queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));
    let group = buffers.bind_group(
        device,
        layout,
        &StoredExpandInputs {
            visible: &visible,
            counters: &counters,
            instances: &scene.instances,
            cells: &scene.cells,
            types: &scene.types,
            type_handles: &scene.type_handles,
            type_atlas: &scene.type_atlas,
            ready: &scene.ready,
            wind: Some(&wind),
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_expand(
        &mut CommandRecorder::from_encoder(&mut encoder),
        stages,
        &group,
        &buffers,
    );
    queue.submit([encoder.finish()]);
    let bytes = u64::from(n) * std::mem::size_of::<GpuInstanceData>() as u64;
    bytemuck::pod_collect_to_vec::<u8, GpuInstanceData>(&read(
        device,
        queue,
        &buffers.instances,
        bytes,
    ))
    .iter()
    .map(|row| row_of(&row.model, &row.prev_model, &row.normal_mat, row.bounds))
    .collect()
}

/// The rows of every plant of the scene drawn with virtual geometry: as its one mesh, or, given
/// `placements`, as its Clade.
fn geometry(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    placements: &[OwnedPlacement],
) -> Vec<Row> {
    let (layout, stages) = &stages(device).vg;
    let listed = scene.listed(CLASS_NEAR);
    let n = listed.len() as u32;
    let visible = upload(device, "visible", &listed);
    let counters = upload(device, "counters", &[n, 0, 1, 1, n, n, 0, 0]);
    let owned = [
        OwnedGeometryRow::new(owned_geometry_key("a.mesh", ""), 3, 0, 1, 1.0),
        OwnedGeometryRow::PADDING,
    ];
    let owned = upload(device, "owned geometry", &owned);
    let composed = OwnedComposedRow {
        placement_count: placements.len() as u32,
        ..Default::default()
    };
    let composed = upload(
        device,
        "owned composed",
        &[composed, OwnedComposedRow::default()],
    );
    let none = [OwnedPlacement::default()];
    let placements = upload(
        device,
        "placements",
        if placements.is_empty() {
            &none
        } else {
            placements
        },
    );
    let mut section: StaticObjectRow = bytemuck::Zeroable::zeroed();
    section.index_count = 30;
    let sections = upload(device, "sections", &[section]);
    let eye = Vec3::new(30.0, 0.0, 120.0);
    let view = glam::camera::rh::view::look_to_mat4(eye, Vec3::NEG_Z, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.5, 1.0, 0.1);
    let camera = GpuCameraUniforms::new(view, proj, eye, 0.1, 1000.0, 0, [0.0; 2], proj * view);
    let cameras = upload(device, "cameras", &[camera, camera]);
    let buffers = StoredVgBuffers::with_jobs(device, MIN_INSTANCES, MIN_OBJECTS, MIN_JOBS);
    queue.write_buffer(
        &buffers.uniforms,
        0,
        bytemuck::bytes_of(&buffers.uniforms_in(VISIBLE_CAPACITY, [0.0; 4])),
    );
    let group = buffers.bind_group(
        device,
        layout,
        &StoredVgInputs {
            visible: &visible,
            counters: &counters,
            instances: &scene.instances,
            cells: &scene.cells,
            types: &scene.types,
            type_handles: &scene.type_handles,
            type_geometry: &scene.type_geometry,
            layer_flags: &scene.layer_flags,
            layer_flag_handles: &scene.layer_flag_handles,
            owned_geometry: &owned,
            sections: &sections,
            owned_composed: Some(&composed),
            placements: Some(&placements),
            cameras: &cameras,
            hiz: None,
            near_list: None,
            wind: None,
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_vg(
        &mut CommandRecorder::from_encoder(&mut encoder),
        stages,
        &group,
        &buffers,
    );
    queue.submit([encoder.finish()]);
    let bytes = |rows: u32, row: usize| u64::from(rows) * row as u64;
    let drawn: Vec<GpuVgInstance> = bytemuck::pod_collect_to_vec(&read(
        device,
        queue,
        &buffers.instances,
        bytes(MIN_INSTANCES, std::mem::size_of::<GpuVgInstance>()),
    ));
    let drawn = drawn
        .iter()
        .filter(|instance| instance.flags & INST_ENABLED != 0)
        .count() as u32;
    // One section each, so one object row an instance.
    let objects: Vec<StaticObjectRow> = bytemuck::pod_collect_to_vec(&read(
        device,
        queue,
        &buffers.objects,
        bytes(drawn, std::mem::size_of::<StaticObjectRow>()),
    ));
    objects
        .iter()
        .map(|row| {
            let (model, previous) = (
                row.transform.as_flattened(),
                row.prev_transform.as_flattened(),
            );
            row_of(model, previous, row.normal_mat.as_flattened(), row.bounds)
        })
        .collect()
}

#[test]
fn a_plant_at_any_rotation_has_the_rows_an_object_of_its_transform_has() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let placed = poses();
    let scene = Scene::new(&device, placed.clone());
    let forms: Vec<_> = scene
        .layer
        .cells
        .iter()
        .map(|cell| (cell.form(), cell.count))
        .collect();
    assert_eq!(forms, [(StoredForm::Slope, 2), (StoredForm::Free, 4)]);
    // What Rust reads out of the records is what the shaders drew.
    let cpu: Vec<_> = scene.layer.iter_placed().collect();

    let far = impostors(&device, &queue, &scene, [0.0; 4]);
    assert_rows(&far, &placed, "impostor");
    let near = geometry(&device, &queue, &scene, &[]);
    assert_rows(&near, &placed, "geometry");
    for plant in &cpu {
        let at = Vec3::from_array(plant.position.map(|v| v as f32));
        for row in [&far, &near].map(|rows| {
            rows.iter()
                .find(|row| row.model.w_axis.xyz().distance(at) < 1e-3)
                .unwrap()
        }) {
            assert!(
                Mat3::from_mat4(row.model).abs_diff_eq(plant.matrix(), 2e-6),
                "{} {}",
                row.model,
                plant.matrix()
            );
            assert_eq!(row.model, row.previous, "a still plant does not move");
        }
    }

    // The Clade: each of its parts is where the plant's matrix puts it.
    let part = glam::Mat4::from_rotation_translation(
        Quat::from_rotation_z(0.6),
        Vec3::new(0.5, 12.0, -0.3),
    );
    let rows = part.transpose().to_cols_array_2d();
    let placement = OwnedPlacement {
        transform: [rows[0], rows[1], rows[2]],
        asset_slot: 9,
        section_count: 1,
        ..Default::default()
    };
    let clade = geometry(&device, &queue, &scene, &[placement]);
    assert_eq!(clade.len(), cpu.len());
    for plant in &cpu {
        let at = Vec3::from_array(plant.position.map(|v| v as f32));
        let want = glam::Mat4::from_translation(at) * glam::Mat4::from_mat3(plant.matrix()) * part;
        let row = clade
            .iter()
            .find(|row| row.model.abs_diff_eq(want, 1e-3))
            .unwrap_or_else(|| panic!("no part at {want}"));
        let normals = Mat3::from_mat4(want).inverse().transpose();
        assert!(
            row.normals.abs_diff_eq(normals, 1e-2),
            "{} {normals}",
            row.normals
        );
        // The whole plant's sphere, so that it dissolves into its impostor as one.
        let same = far
            .iter()
            .any(|impostor| impostor.sphere.abs_diff_eq(row.sphere, 1e-3));
        assert!(same, "{}", row.sphere);
    }
}

/// The wind bends a plant away from its own axis: what hangs swings, its root stays, and it bends with the
/// wind and not in the plant's own turned directions.
#[test]
fn a_hanging_plant_swings_with_the_wind_from_its_root() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let hanging = PlacedInstance::new(
        0,
        [10.0, 30.0, 20.0],
        Quat::from_rotation_x(std::f32::consts::PI),
        Vec3::ONE,
    );
    let scene = Scene::new(&device, vec![hanging]);
    let still = impostors(&device, &queue, &scene, [0.0; 4])[0];
    let swung = impostors(&device, &queue, &scene, [1.0, 0.9, 1.0, 0.0])[0];
    assert_eq!(swung.model.w_axis, still.model.w_axis, "the root stays");
    let tip = |row: &glam::Mat4| (*row * glam::Vec4::new(0.0, HEIGHT, 0.0, 1.0)).xyz();
    let moved = tip(&swung.model) - tip(&still.model);
    assert!(moved.x > 0.01, "downwind: {moved}");
    assert!(
        moved.y.abs() < 1e-3 && moved.z.abs() < 0.5 * moved.x,
        "{moved}"
    );
    assert!(
        tip(&swung.previous) != tip(&swung.model),
        "it moved since the previous frame"
    );
    // The normals still are the inverse transpose.
    let product = swung.normals.transpose() * Mat3::from_mat4(swung.model);
    assert!(product.abs_diff_eq(Mat3::IDENTITY, 1e-3), "{product}");
}

/// What the cull lists of `placed` from 2 m above the ground, looking level along x = z.
fn culled(device: &wgpu::Device, queue: &wgpu::Queue, placed: Vec<PlacedInstance>) -> Vec<u32> {
    const LIST: u32 = 64;
    let (layout, stages) = &stages(device).cull;
    let scene = Scene::new(device, placed);
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let view =
        glam::camera::rh::view::look_to_mat4(eye, Vec3::new(1.0, 0.0, 1.0).normalize(), Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.0, 0.1);
    let camera = GpuCameraUniforms::new(view, proj, eye, 0.1, 1000.0, 0, [0.0; 2], proj * view);
    let cameras = upload(device, "cameras", &[camera, camera]);
    let uniforms = StoredCullUniforms {
        layer_count: 1,
        screen_width: 256,
        screen_height: 256,
        hiz_mip_count: 1,
        hiz_valid: 0,
        visible_capacity: LIST,
        cell_capacity: CELL_CAPACITY,
        sway_lean: 0.0,
        origin: [0.0; 4],
        points: [0.0, 0.25, 0.0, 0.0],
        clade_eye: [
            eye.x,
            eye.y,
            eye.z,
            helio_pass_foliage_place::PROXY_MAX_ERROR_PIXELS,
        ],
        stand_in_slots: 0,
        _pad: [0; 3],
        view_height: 256.0,
        switch_pixels: 0.0,
        dissolve_band: 0.0,
        draw_distance: 0.0,
    };
    let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let owned = [
        OwnedGeometryRow::new(
            owned_geometry_key("a.mesh", ""),
            OWNED_GEOMETRY_NOT_READY,
            0,
            1,
            1.0,
        ),
        OwnedGeometryRow::PADDING,
    ];
    let owned = upload(device, "owned geometry", &owned);
    let composed = upload(device, "owned composed", &[OwnedComposedRow::default(); 2]);
    let buffers = StoredCullStages::buffers(device, LIST, 1, 1);
    let group = buffers.bind_group(
        device,
        layout,
        &uniforms,
        &StoredCullStages::open_depth(device),
        &[
            &cameras,
            &scene.instances,
            &scene.instance_handles,
            &scene.cells,
            &scene.cell_handles,
            &scene.types,
            &scene.type_handles,
            &scene.layer_flags,
            &scene.layer_flag_handles,
            &scene.type_geometry,
            &owned,
            &scene.layer_rows,
            &composed,
            &scene.type_atlas,
            &scene.ready,
        ],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    stages.record(
        &mut CommandRecorder::from_encoder(&mut encoder),
        &group,
        &buffers,
        true,
    );
    queue.submit([encoder.finish()]);
    let counters: StoredCounters =
        bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.counters, 32))[0];
    let listed: Vec<StoredVisible> =
        bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.visible, 16 * u64::from(LIST)));
    let mut plants: Vec<u32> = listed[..counters.visible as usize]
        .iter()
        .map(|plant| plant.instance)
        .collect();
    plants.sort();
    plants
}

/// A plant rooted above the view (or beside it, on another square of ground) that reaches into it is listed, and
/// the same plant turned the other way is not.
#[test]
fn a_plant_that_hangs_into_the_view_is_listed() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // 28 m ahead the view is 15 m tall either way: 17 m.
    let above = |turn: Quat| vec![PlacedInstance::new(0, [20.0, 34.0, 20.0], turn, Vec3::ONE)];
    assert!(
        culled(&device, &queue, above(Quat::IDENTITY)).is_empty(),
        "it stands above the view"
    );
    assert_eq!(
        culled(
            &device,
            &queue,
            above(Quat::from_rotation_x(std::f32::consts::PI))
        ),
        [0]
    );
    // Rooted on the square west of the eye's, out of the view to the side.
    let beside = |along: f32| {
        let axis = Vec3::new(1.0, 0.0, -1.0).normalize() * along;
        vec![PlacedInstance::new(
            0,
            [-1.0, 2.0, 41.0],
            Quat::from_rotation_arc(Vec3::Y, axis),
            Vec3::ONE,
        )]
    };
    assert_eq!(
        culled(&device, &queue, beside(1.0)),
        [0],
        "it lies into the view"
    );
    assert!(
        culled(&device, &queue, beside(-1.0)).is_empty(),
        "it lies away from it"
    );
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TracedFrame {
    toward: [f32; 4],
    cascades: [u32; 4],
    u: [f32; 4],
    v: [f32; 4],
    window: [f32; 4],
    key: [u32; 4],
}

/// `mesh_traced_home` of a row.
fn home(tree: &TracedTree) -> Mat3 {
    let half = |word: u32, i: u32| f32::from((word >> (16 * i)) as u16 as i16) / 32767.0;
    let bits = tree.size & 0xffff;
    // A positive, normal half float.
    let largest = (1.0 + (bits & 0x3ff) as f32 / 1024.0) * 2f32.powi((bits >> 10) as i32 - 15);
    let at = |i: u32| {
        if i == 8 {
            half(tree.size, 1)
        } else {
            half(tree.home[i as usize / 2], i % 2)
        }
    };
    Mat3::from_cols_array(&std::array::from_fn(|i| at(i as u32) * largest))
}

/// The sun tracer marches a plant's atlas in its mesh's space: the row of each plant takes it there.
#[test]
fn the_sun_tracer_s_casters_hold_every_pose() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    const SIDE: u32 = 64;
    let scene = Scene::new(&device, poses());
    let source = StoredTracedSource::new(1 << 20);
    source.set_pools(Some(StoredShadowPools {
        instances: scene.instances.clone(),
        instance_handles: scene.instance_handles.clone(),
        cells: scene.cells.clone(),
        cell_handles: scene.cell_handles.clone(),
        types: scene.types.clone(),
        type_handles: scene.type_handles.clone(),
        layer_rows: scene.layer_rows.clone(),
        content_signature: 1,
        type_atlas: scene.type_atlas.clone(),
        ready: scene.ready.clone(),
        limits_eye: None,
    }));
    // The sun straight above, cells of 4 m from -64 m.
    let frame = TracedFrame {
        toward: [0.0, 1.0, 0.0, 1.0],
        cascades: [0; 4],
        u: [1.0, 0.0, 0.0, 4.0],
        v: [0.0, 0.0, 1.0, 0.0],
        window: [-64.0, -64.0, SIDE as f32, 4096.0],
        key: [0; 4],
    };
    let frame = upload(&device, "frame", &[frame]);
    let counts = upload(&device, "counts", &[0u32; 16]);
    let cells = upload(
        &device,
        "grid cells",
        &vec![[0u32; 2]; (SIDE * SIDE) as usize],
    );
    let trees = upload(&device, "trees", &[TracedTree::default(); 16]);
    let dispatches = upload(&device, "dispatches", &[1u32; 12]);
    let mut encoder = device.create_command_encoder(&Default::default());
    source.gather(
        &mut CommandRecorder::from_encoder(&mut encoder),
        &TracedGather {
            device: &device,
            frame: &frame,
            counts: &counts,
            cells: &cells,
            trees: &trees,
            dispatches: &dispatches,
            origin: [0.0; 4],
            write: &|buffer, offset, bytes| queue.write_buffer(buffer, offset, bytes),
        },
    );
    queue.submit([encoder.finish()]);
    let plants: Vec<_> = scene.layer.iter_placed().collect();
    let counted: Vec<u32> = bytemuck::pod_collect_to_vec(&read(&device, &queue, &counts, 64));
    assert_eq!(counted[TRACED_COUNT_TREES as usize] as usize, plants.len());
    let trees: Vec<TracedTree> =
        bytemuck::pod_collect_to_vec(&read(&device, &queue, &trees, 16 * 64));
    for plant in &plants {
        let at = Vec3::from_array(plant.position.map(|v| v as f32));
        let tree = trees
            .iter()
            .find(|tree| Vec3::from_array(tree.origin).distance(at) < 1e-3)
            .expect("a caster");
        assert_eq!((tree.instance, tree.slot), (TRACED_PLACED, ATLAS_SLOT));
        let (got, want) = (home(tree), plant.matrix().inverse());
        assert!(got.abs_diff_eq(want, 2e-4), "{got} {want}");
        // Its tip is in its sphere and in the cells it covers.
        let tip = at + plant.matrix() * Vec3::Y * HEIGHT;
        assert!(tip.distance(Vec3::from_array(tree.center)) <= tree.radius);
        let cell = |v: f32| ((v + 64.0) / 4.0) as u32;
        let inside = |v: f32, shift: u32| {
            (tree.lo >> shift & 0xffff..=tree.hi >> shift & 0xffff).contains(&cell(v))
        };
        assert!(
            inside(tip.x, 0) && inside(tip.z, 16),
            "{tip} {:x} {:x}",
            tree.lo,
            tree.hi
        );
    }
}
