//! The plant tier of the wind on a software adapter: one stored plant in the dissolve band, expanded
//! into its near geometry row and its impostor row. Both lean alike, the previous transform is the
//! previous frame's lean, and a still plant (no wind, the setting off)
//! keeps its rows bit for bit. A layer of virtual geometry's impostor leans as its Clade does
//! (`stored_vg_gpu.rs`). Skipped (it says so) where the machine has no software adapter.

use helio_foliage_api::{
    size_octave, PlacedInstance, StoredFoliage, StoredType, StoredTypeAtlas, StoredTypeGeometry,
    StoredTypeGpu, StoredVisible, CLASS_FAR, CLASS_NEAR, DEPTH_BIN_SHIFT, LAYER_VIRTUAL_GEOMETRY,
    SIZE_SHIFT, STORED_NEAR_LIST_COUNT_WORD, STORED_NEAR_LIST_HEADER_WORDS, VISIBLE_CAPACITY,
};
use helio_mesh_api::{
    owned_geometry_key, GpuInstanceData, ImpostorReadyRow, OwnedGeometryRow, StaticObjectRow,
    OWNED_GEOMETRY_NOT_READY,
};
use helio_pass_foliage_place::{
    expand_layout, expand_pipelines, near_layout, near_pipelines, record_expand, record_near,
    StoredExpandBuffers, StoredExpandInputs, StoredExpandStages, StoredExpandUniforms,
    StoredNearBuffers, StoredNearInputs, StoredNearStages, StoredNearUniforms, OPEN_PLANES,
};
mod common;
use common::{read, software_device, upload};
use std::sync::OnceLock;

const ATLAS: [u32; 4] = [1, 2, 3, 4];
const WIND_SPEED: f32 = 8.0;

/// The pipelines under test, compiled once.
struct Stages {
    expand_layout: wgpu::BindGroupLayout,
    expand: StoredExpandStages,
    near_layout: wgpu::BindGroupLayout,
    near: StoredNearStages,
}

impl Stages {
    fn of(device: &wgpu::Device) -> &'static Self {
        static STAGES: OnceLock<Stages> = OnceLock::new();
        STAGES.get_or_init(|| Self::new(device))
    }

    fn new(device: &wgpu::Device) -> Self {
        let expand_layout = expand_layout(device);
        let near_layout = near_layout(device);
        Self {
            expand: expand_pipelines(device, &expand_layout),
            near: near_pipelines(device, &near_layout),
            expand_layout,
            near_layout,
        }
    }
}

/// Words of a `FrameWind`.
const WIND_WORDS: usize = helio_frame_api::wind::FRAME_BYTES as usize / 4;

/// The frame's wind (`FrameWind`): `speed` m/s along +x, no gusts.
fn blowing(speed: f32) -> [f32; WIND_WORDS] {
    let mut wind = [0.0; WIND_WORDS];
    wind[0] = speed;
    wind
}

/// The near row and the impostor row of the plant under a wind of `speed` m/s, the lean's `sway`
/// uniform (clock, previous clock, strength), in a layer of `layer_flags`. The near row is `None`
/// where the layer's plants are not drawn as geometry.
fn rows(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stages: &Stages,
    speed: f32,
    sway: [f32; 4],
    layer_flags: u32,
) -> (Option<GpuInstanceData>, GpuInstanceData) {
    let layer = StoredFoliage::build(
        128.0,
        vec![StoredType {
            mesh: "a.mesh".into(),
            materials: String::new(),
            radius: 2.0,
            height: 6.0,
        }],
        [PlacedInstance::upright(0, [10.0, 0.0, 10.0], 30.0, 1.0)],
    );
    // One plant in the dissolve band: both near and far.
    let listed = [StoredVisible {
        instance: 0,
        cell: 0,
        layer: 0,
        kind_class: (CLASS_FAR | CLASS_NEAR) << 16
            | 100 << DEPTH_BIN_SHIFT
            | size_octave(100.0) << SIZE_SHIFT,
    }];
    let counters = upload(device, "counters", &[1u32, 0, 1, 1, 1, 1, 1, 0]);
    let visible = upload(device, "visible", &listed);
    let instances = upload(device, "instances", &layer.instances);
    let cells = upload(device, "cells", &layer.cells);
    let types = upload(
        device,
        "types",
        &[StoredTypeGpu {
            radius: 2.0,
            height: 6.0,
            draw_ends: 0,
            flags: 0,
            sway: 1.0,
            options: 0,
        }],
    );
    let type_handles = upload(device, "type handles", &[[0u32, 1]]);
    let type_atlas = upload(device, "type atlas", &[StoredTypeAtlas { key: ATLAS }]);
    let ready = upload(
        device,
        "ready",
        &[
            ImpostorReadyRow {
                key: ATLAS,
                slot: 0,
                _pad: [0; 3],
            },
            ImpostorReadyRow::PADDING,
        ],
    );
    let flags = upload(device, "layer flags", &[layer_flags]);
    let flag_handles = upload(device, "layer flag handles", &[[0u32, 1]]);
    // Wind along +x.
    let wind = upload(device, "wind", &blowing(speed));
    let row_bytes = std::mem::size_of::<GpuInstanceData>() as u64;
    let first_row = |buffer: &wgpu::Buffer| {
        bytemuck::pod_read_unaligned::<GpuInstanceData>(&read(device, queue, buffer, row_bytes))
    };

    let expand = StoredExpandBuffers::new(device, 4);
    queue.write_buffer(
        &expand.uniforms,
        0,
        bytemuck::bytes_of(&StoredExpandUniforms {
            sway,
            ..expand.uniforms_of(VISIBLE_CAPACITY, false)
        }),
    );
    let group = expand.bind_group(
        device,
        &stages.expand_layout,
        &StoredExpandInputs {
            visible: &visible,
            counters: &counters,
            instances: &instances,
            cells: &cells,
            types: &types,
            type_handles: &type_handles,
            type_atlas: &type_atlas,
            ready: &ready,
            wind: Some(&wind),
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_expand(
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        &stages.expand,
        &group,
        &expand,
    );
    queue.submit([encoder.finish()]);
    let impostor = first_row(&expand.instances);

    let geometry = upload(
        device,
        "type geometry",
        &[StoredTypeGeometry::new(owned_geometry_key("a.mesh", ""))],
    );
    let owned = upload(
        device,
        "owned geometry",
        &[
            OwnedGeometryRow::new(
                owned_geometry_key("a.mesh", ""),
                OWNED_GEOMETRY_NOT_READY,
                0,
                1,
                1.0,
            ),
            OwnedGeometryRow::PADDING,
        ],
    );
    let mut section: StaticObjectRow = bytemuck::Zeroable::zeroed();
    section.index_count = 30;
    section.bounds = [0.0, 3.0, 0.0, 3.0];
    let sections = upload(device, "sections", &[section]);
    let near_list = {
        let mut words = vec![0u32; STORED_NEAR_LIST_HEADER_WORDS as usize];
        words[STORED_NEAR_LIST_COUNT_WORD as usize] = 1;
        words.push(0);
        upload(device, "near list", &words)
    };
    let near = StoredNearBuffers::new(device, 4);
    queue.write_buffer(
        &near.uniforms,
        0,
        bytemuck::bytes_of(&StoredNearUniforms {
            sway,
            ..near.uniforms_in(VISIBLE_CAPACITY, 1, [0.0; 4], OPEN_PLANES)
        }),
    );
    let group = near.bind_group(
        device,
        &stages.near_layout,
        &StoredNearInputs {
            visible: &visible,
            counters: &counters,
            instances: &instances,
            cells: &cells,
            types: &types,
            type_handles: &type_handles,
            type_geometry: &geometry,
            owned_geometry: &owned,
            sections: &sections,
            layer_flags: &flags,
            layer_flag_handles: &flag_handles,
            type_atlas: &type_atlas,
            ready: &ready,
            near_list: &near_list,
            wind: &wind,
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_near(
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        &stages.near,
        &group,
        &near,
    );
    queue.submit([encoder.finish()]);
    let draws: Vec<u32> = bytemuck::pod_collect_to_vec(&read(device, queue, &near.draws, 20));
    (
        (draws[1] == 1).then(|| first_row(&near.instances)),
        impostor,
    )
}

fn assert_rows_alike(near: &GpuInstanceData, impostor: &GpuInstanceData) {
    let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
    assert!(
        close(&near.model, &impostor.model),
        "{:?} {:?}",
        near.model,
        impostor.model
    );
    assert!(
        close(&near.prev_model, &impostor.prev_model),
        "{:?} {:?}",
        near.prev_model,
        impostor.prev_model
    );
    assert!(
        close(&near.normal_mat, &impostor.normal_mat),
        "{:?} {:?}",
        near.normal_mat,
        impostor.normal_mat
    );
    assert_eq!(
        near.bounds, impostor.bounds,
        "the sphere keys the hand-over and stays upright"
    );
}

#[test]
fn geometry_and_impostor_lean_alike_and_move_from_the_previous_frame() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let stages = Stages::of(&device);
    let (near, still) = rows(&device, &queue, stages, WIND_SPEED, [0.0; 4], 0);
    let still_near = near.expect("drawn near");
    assert_rows_alike(&still_near, &still);
    assert_eq!(still.model, still.prev_model, "a still plant does not move");

    let (near, leaned) = rows(&device, &queue, stages, WIND_SPEED, [1.0, 0.9, 1.0, 0.0], 0);
    let near = near.expect("drawn near");
    assert_rows_alike(&near, &leaned);
    assert_ne!(leaned.model, still.model, "the wind leans the plant");
    assert_ne!(
        leaned.model, leaned.prev_model,
        "it moved since the previous frame"
    );
    assert_eq!(leaned.model[12..], still.model[12..], "the root stays put");
    // The up column tips, horizontally, by at most the bound.
    assert_eq!(leaned.model[5], still.model[5]);
    let (dx, dz) = (
        leaned.model[4] - still.model[4],
        leaned.model[6] - still.model[6],
    );
    assert!((dx * dx + dz * dz).sqrt() <= helio_foliage_api::STORED_SWAY_MAX_LEAN + 1e-5);
    // The normal matrix stays the inverse transpose (the plant's scale is 1).
    for n in 0..3 {
        for m in 0..3 {
            let dot: f32 = (0..3)
                .map(|i| leaned.normal_mat[n * 4 + i] * leaned.model[m * 4 + i])
                .sum();
            assert!(
                (dot - f32::from(n == m)).abs() < 1e-3,
                "normal {n} against column {m}: {dot}"
            );
        }
    }

    let (_, paused) = rows(&device, &queue, stages, WIND_SPEED, [1.0, 1.0, 1.0, 0.0], 0);
    assert_eq!(
        paused.model, paused.prev_model,
        "no time passed: the previous position is the current one"
    );
}

#[test]
fn without_a_wind_rows_are_bit_for_bit_the_upright_ones_and_a_clade_layer_s_impostor_leans() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let stages = Stages::of(&device);
    let (near, still) = rows(&device, &queue, stages, WIND_SPEED, [0.0; 4], 0);
    let (calm_near, calm) = rows(&device, &queue, stages, 0.0, [1.0, 0.9, 1.0, 0.0], 0);
    assert_eq!(bytemuck::bytes_of(&calm), bytemuck::bytes_of(&still));
    assert_eq!(
        bytemuck::bytes_of(&calm_near.expect("drawn")),
        bytemuck::bytes_of(&near.expect("drawn"))
    );

    let (clade_near, clade) = rows(
        &device,
        &queue,
        stages,
        WIND_SPEED,
        [1.0, 0.9, 1.0, 0.0],
        LAYER_VIRTUAL_GEOMETRY,
    );
    assert!(
        clade_near.is_none(),
        "a Clade layer's plants are not drawn here"
    );
    let (_, classic) = rows(&device, &queue, stages, WIND_SPEED, [1.0, 0.9, 1.0, 0.0], 0);
    assert_eq!(
        bytemuck::bytes_of(&clade),
        bytemuck::bytes_of(&classic),
        "its impostor leans, as its Clade does"
    );
}
