//! The expansion of near stored plants into the classic drawer's instances, run on a software adapter
//! over a synthetic list the cull would have written: which plants draw, how many rows each section's
//! draw holds, where each row is placed, the hand-over flags, the row budget and the frame origin.
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

mod common;

use common::{read, software_device, upload};
use helio_foliage_api::{
    PlacedInstance, StoredFoliage, StoredType, StoredTypeAtlas, StoredTypeGeometry, StoredTypeGpu,
    StoredVisible, CLASS_FAR, CLASS_NEAR, LAYER_VIRTUAL_GEOMETRY, STORED_NEAR_LIST_COUNT_WORD,
    STORED_NEAR_LIST_HEADER_WORDS, VISIBLE_CAPACITY,
};
use helio_mesh_api::{
    owned_geometry_key, GpuInstanceData, ImpostorReadyRow, OwnedGeometryRow, StaticObjectRow,
    INSTANCE_FLAG_IMPOSTOR_READY, OWNED_GEOMETRY_NOT_READY,
};
use helio_pass_foliage_place::{
    near_layout, near_pipelines, record_near, StoredNearBuffers, StoredNearInputs,
    StoredNearStages, NEAR_WORK_WORDS, NEAR_W_OVERFLOW, NEAR_W_PLANTS, NEAR_W_ROWS_ASKED,
    NEAR_W_TRIANGLES, OPEN_PLANES,
};
use std::sync::OnceLock;

struct Outcome {
    work: Vec<u32>,
    /// Five words a draw.
    draws: Vec<u32>,
    instances: Vec<GpuInstanceData>,
    visible: Vec<u32>,
}

impl Outcome {
    fn instance_count(&self, row: usize) -> u32 {
        self.draws[row * 5 + 1]
    }

    /// The x of the plants a draw holds, sorted.
    fn xs(&self, row: usize) -> Vec<f32> {
        let (count, first) = (
            self.instance_count(row) as usize,
            self.draws[row * 5 + 4] as usize,
        );
        let mut xs: Vec<f32> = self.instances[first..first + count]
            .iter()
            .map(|i| i.model[12])
            .collect();
        xs.sort_by(f32::total_cmp);
        xs
    }
}

/// Positions are 16 bit within a cell: equal to a few millimetres.
fn assert_near(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{got:?} {want:?}");
    assert!(
        got.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.01),
        "{got:?} {want:?}"
    );
}

fn section(
    material_slot: u32,
    index_count: u32,
    first_index: u32,
    vertex_offset: i32,
) -> StaticObjectRow {
    let mut row: StaticObjectRow = bytemuck::Zeroable::zeroed();
    row.material_slot = material_slot;
    row.index_count = index_count;
    row.first_index = first_index;
    row.vertex_offset = vertex_offset;
    row.bounds = [0.0, 0.0, 0.0, 1.0];
    row
}

const ATLAS_A: [u32; 4] = [1, 2, 3, 4];

/// Four plants of two types in one cell, listed as: plant 0 near only, plant 1 in the dissolve band
/// (near and far), plant 2 far only, plant 3 near, of the type with no atlas. Type 0 has the section
/// rows 1 and 2, type 1 the row 3; row 0 is unrelated. Type 0's atlas is resident.
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rows: u32,
    layer_flags: u32,
    shift: [f64; 3],
) -> Outcome {
    run_in(
        device,
        queue,
        rows,
        layer_flags,
        shift,
        OPEN_PLANES,
        [OWNED_GEOMETRY_NOT_READY; 2],
    )
}

/// [`run`] seen through `planes`, the two types' virtual-geometry slots `vg_slots` (`OWNED_GEOMETRY_NOT_READY` where
/// the asset is not resident).
fn run_in(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rows: u32,
    layer_flags: u32,
    shift: [f64; 3],
    planes: [[f32; 4]; 5],
    vg_slots: [u32; 2],
) -> Outcome {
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
        [(0u16, 10.0), (0, 20.0), (0, 30.0), (1, 40.0)].map(|(kind, at)| {
            PlacedInstance::upright(kind, [at + shift[0], shift[1], at + shift[2]], 0.0, 1.0)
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
    // The cull's near list: the header (three entries), then the index in the list of each plant with the near
    // class, in no order.
    let near_list = near_list_of(&[3, 0, 1]);
    run_listed(
        device,
        queue,
        rows,
        layer_flags,
        shift,
        planes,
        vg_slots,
        &layer,
        &listed,
        &counters,
        &near_list,
    )
}

/// The words of a near list holding `entries` (`helio_foliage_api::STORED_NEAR_LIST`).
fn near_list_of(entries: &[u32]) -> Vec<u32> {
    let mut words = vec![0u32; STORED_NEAR_LIST_HEADER_WORDS as usize];
    words[STORED_NEAR_LIST_COUNT_WORD as usize] = entries.len() as u32;
    words.extend_from_slice(entries);
    words
}

/// The near stages over `layer`'s plants, the visible list `listed` with its `counters`, and the near list
/// `near_list`.
#[expect(clippy::too_many_arguments)]
fn run_listed(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rows: u32,
    layer_flags: u32,
    shift: [f64; 3],
    planes: [[f32; 4]; 5],
    vg_slots: [u32; 2],
    layer: &StoredFoliage,
    listed: &[StoredVisible],
    counters: &[u32; 8],
    near_list: &[u32],
) -> Outcome {
    let types = [
        StoredTypeGpu {
            radius: 2.0,
            height: 6.0,
            draw_ends: 0,
            flags: 0,
            sway: 1.0,
            options: 0,
        },
        // Takes no decals.
        StoredTypeGpu {
            radius: 1.0,
            height: 3.0,
            draw_ends: 0,
            flags: helio_mesh_api::INSTANCE_FLAG_NO_DECALS,
            sway: 1.0,
            options: 0,
        },
    ];
    let key = |mesh: &str| owned_geometry_key(mesh, "");
    let type_geometry = [
        StoredTypeGeometry::new(key("a.mesh")),
        StoredTypeGeometry::new(key("b.mesh")),
    ];
    // The classic drawer needs no virtual-geometry asset (`run` gives neither type one).
    let mut owned = vec![
        OwnedGeometryRow::new(key("a.mesh"), vg_slots[0], 1, 2, 1.0),
        OwnedGeometryRow::new(key("b.mesh"), vg_slots[1], 3, 1, 1.0),
    ];
    let word = |row: &OwnedGeometryRow| {
        row.key
            .iter()
            .rev()
            .fold(0u128, |all, &w| all << 32 | u128::from(w))
    };
    owned.sort_by_key(word);
    owned.push(OwnedGeometryRow::PADDING);
    let mut far_part = section(8, 31, 200, 5);
    far_part.bounds = [0.0, 0.0, 500.0, 1.0];
    let sections = [
        section(99, 10, 0, 0),
        section(7, 30, 100, 5),
        far_part,
        section(9, 12, 300, 9),
    ];
    let type_atlas = [
        StoredTypeAtlas { key: ATLAS_A },
        StoredTypeAtlas { key: [0; 4] },
    ];
    let ready = [
        ImpostorReadyRow {
            key: ATLAS_A,
            slot: 0,
            _pad: [0; 3],
        },
        ImpostorReadyRow::PADDING,
    ];

    let visible = upload(device, "visible", listed);
    let near_list = upload(device, "near list", near_list);
    let counters = upload(device, "counters", counters);
    let instances = upload(device, "instances", &layer.instances);
    let cells = upload(device, "cells", &layer.cells);
    let types = upload(device, "types", &types);
    let type_handles = upload(device, "type handles", &[[0u32, 2]]);
    let type_geometry = upload(device, "type geometry", &type_geometry);
    let layer_flags = upload(device, "layer flags", &[layer_flags]);
    let layer_flag_handles = upload(device, "layer flag handles", &[[0u32, 1]]);
    let owned = upload(device, "owned geometry", &owned);
    let sections = upload(device, "sections", &sections);
    let type_atlas = upload(device, "type atlas", &type_atlas);
    let ready = upload(device, "ready", &ready);
    // Still air.
    let still = [0u8; helio_frame_api::wind::FRAME_BYTES as usize];
    let wind = upload(device, "wind", &still);

    let buffers = StoredNearBuffers::new(device, rows);
    queue.write_buffer(
        &buffers.uniforms,
        0,
        bytemuck::bytes_of(&buffers.uniforms_in(
            VISIBLE_CAPACITY,
            4,
            [shift[0] as f32, shift[1] as f32, shift[2] as f32, 0.0],
            planes,
        )),
    );
    static STAGES: OnceLock<(wgpu::BindGroupLayout, StoredNearStages)> = OnceLock::new();
    let (layout, stages) = STAGES.get_or_init(|| {
        let layout = near_layout(device);
        let stages = near_pipelines(device, &layout);
        (layout, stages)
    });
    let group = buffers.bind_group(
        device,
        layout,
        &StoredNearInputs {
            visible: &visible,
            counters: &counters,
            instances: &instances,
            cells: &cells,
            types: &types,
            type_handles: &type_handles,
            type_geometry: &type_geometry,
            owned_geometry: &owned,
            sections: &sections,
            layer_flags: &layer_flags,
            layer_flag_handles: &layer_flag_handles,
            type_atlas: &type_atlas,
            ready: &ready,
            near_list: &near_list,
            wind: &wind,
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_near(
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        stages,
        &group,
        &buffers,
    );
    queue.submit([encoder.finish()]);
    Outcome {
        work: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &buffers.work,
            4 * u64::from(NEAR_WORK_WORDS),
        )),
        draws: bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.draws, 4 * 5 * 4)),
        instances: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &buffers.instances,
            std::mem::size_of::<GpuInstanceData>() as u64 * u64::from(rows),
        )),
        visible: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &buffers.visible,
            4 * u64::from(rows),
        )),
    }
}

#[test]
fn near_plants_fill_one_draw_a_section_and_no_plant_is_drawn_twice_or_dropped() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, 64, 0, [0.0; 3]);
    // Plants 0, 1 (the dissolve band: near and far) and 3 are near; plant 2 is far only.
    assert_eq!(out.work[NEAR_W_PLANTS as usize], 3);
    assert_eq!(
        out.work[NEAR_W_TRIANGLES as usize], 44,
        "plants 0 and 1: 10 + 10; plant 3: 4"
    );
    assert_eq!(
        out.work[NEAR_W_ROWS_ASKED as usize], 5,
        "two plants of two sections, one of one"
    );
    assert_eq!(out.work[NEAR_W_OVERFLOW as usize], 0);
    assert_eq!(out.instance_count(0), 0, "the unrelated row draws nothing");
    // Each of type 0's sections draws plants 0 and 1 exactly once; plant 2 (far only) in neither.
    assert_near(&out.xs(1), &[10.0, 20.0]);
    assert_near(&out.xs(2), &[10.0, 20.0]);
    assert_near(&out.xs(3), &[40.0]);
    // The draws are the sections': their indices and vertex offset, the rows in a run of their own.
    assert_eq!(&out.draws[5..10], &[30, 2, 100, 5, out.draws[9]]);
    assert_eq!(&out.draws[10..14], &[31, 2, 200, 5]);
    assert_eq!(&out.draws[15..19], &[12, 1, 300, 9]);
    let mut firsts: Vec<(u32, u32)> = (1..4)
        .map(|row| (out.draws[row * 5 + 4], out.instance_count(row)))
        .collect();
    firsts.sort();
    assert!(
        firsts.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0),
        "the runs do not overlap: {firsts:?}"
    );
    // Every row is its own visible entry, and carries the section's material.
    for (draw, material) in [(1usize, 7u32), (2, 8), (3, 9)] {
        let first = out.draws[draw * 5 + 4] as usize;
        for row in first..first + out.instance_count(draw) as usize {
            assert_eq!(out.visible[row], row as u32);
            assert_eq!(out.instances[row].material_id, material);
            assert_eq!(out.instances[row].object_row, u32::MAX);
        }
    }
}

#[test]
fn a_row_keeps_the_impostors_sphere_and_gives_pixels_up_only_where_the_atlas_is_resident() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, 64, 0, [0.0; 3]);
    let row = |draw: usize| &out.instances[out.draws[draw * 5 + 4] as usize];
    // The sphere the impostor rows carry (`stored_sphere`): half the height up, wide as the larger of
    // the radius and half the height, which is what both drawers key the dissolve by.
    assert!(
        (row(1).bounds[1] - 3.0).abs() < 1e-3 && (row(1).bounds[3] - 3.0).abs() < 1e-3,
        "{:?}",
        row(1).bounds
    );
    assert!(
        (row(3).bounds[1] - 1.5).abs() < 1e-3 && (row(3).bounds[3] - 1.5).abs() < 1e-3,
        "{:?}",
        row(3).bounds
    );
    assert_ne!(
        row(1).flags & INSTANCE_FLAG_IMPOSTOR_READY,
        0,
        "type 0 has its atlas: the impostor draws the other pixels"
    );
    assert_eq!(
        row(3).flags & INSTANCE_FLAG_IMPOSTOR_READY,
        0,
        "type 1 has none: the geometry keeps every pixel"
    );
    let no_decals = helio_mesh_api::INSTANCE_FLAG_NO_DECALS;
    assert_eq!(
        [1, 3].map(|draw| row(draw).flags & no_decals),
        [0, no_decals],
        "each row says what its type does"
    );
}

#[test]
fn plants_past_the_row_budget_are_counted_not_written() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, 3, 0, [0.0; 3]);
    assert_eq!(out.work[NEAR_W_ROWS_ASKED as usize], 5);
    let drawn: u32 = (0..4).map(|row| out.instance_count(row)).sum();
    assert_eq!(drawn, 3, "the rows that fit, no more");
    assert!(out.work[NEAR_W_OVERFLOW as usize] >= 1 || drawn < 5);
    for row in 1..4 {
        let first = out.draws[row * 5 + 4];
        assert!(
            first + out.instance_count(row) <= 3,
            "no run reaches past the capacity"
        );
    }
}

#[test]
fn a_section_the_view_does_not_reach_costs_no_row_and_no_draw() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // A plane that keeps what is within 100 m along z: type 0's second section sits 500 m along its own z.
    let mut planes = OPEN_PLANES;
    planes[0] = [0.0, 0.0, -1.0, 100.0];
    let out = run_in(
        &device,
        &queue,
        64,
        0,
        [0.0; 3],
        planes,
        [OWNED_GEOMETRY_NOT_READY; 2],
    );
    assert_near(&out.xs(1), &[10.0, 20.0]);
    assert_eq!(
        out.instance_count(2),
        0,
        "the part out of view draws nothing"
    );
    assert_near(&out.xs(3), &[40.0]);
    assert_eq!(
        out.work[NEAR_W_ROWS_ASKED as usize], 3,
        "and asks for no row"
    );
}

#[test]
fn a_layer_that_asked_for_virtual_geometry_draws_no_plant_here_resident_or_not() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Both types' virtual-geometry assets resident: virtual geometry draws every near plant, this drawer none.
    let out = run_in(
        &device,
        &queue,
        64,
        LAYER_VIRTUAL_GEOMETRY,
        [0.0; 3],
        OPEN_PLANES,
        [5, 6],
    );
    assert_eq!(out.work[NEAR_W_PLANTS as usize], 0);
    assert!((0..4).all(|row| out.instance_count(row) == 0));
    // Neither resident (their Clades being derived, cooked or streamed, or refused): still none. There is no
    // fallback to the full mesh, so this drawer draws nothing of such a layer even for a list that names its
    // plants near (the cull lists them far, `stored_cull.wgsl`). A layer that did not ask draws them here.
    let asked = run(&device, &queue, 64, LAYER_VIRTUAL_GEOMETRY, [0.0; 3]);
    assert_eq!(asked.work[NEAR_W_PLANTS as usize], 0);
    assert_eq!(
        asked.work[NEAR_W_ROWS_ASKED as usize], 0,
        "and asks for no row"
    );
    assert!((0..4).all(|row| asked.instance_count(row) == 0));
    let classic = run(&device, &queue, 64, 0, [0.0; 3]);
    assert!(
        classic.work[NEAR_W_PLANTS as usize] > 0,
        "the same plants, a layer drawn classically"
    );
}

#[test]
fn a_step_of_the_world_origin_leaves_the_rows_frame_relative() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let here = run(&device, &queue, 64, 0, [0.0; 3]);
    let there = run(&device, &queue, 64, 0, [1024.0, 2048.0, -3072.0]);
    for draw in 1..4 {
        assert_eq!(there.instance_count(draw), here.instance_count(draw));
        let (a, b) = (
            here.draws[draw * 5 + 4] as usize,
            there.draws[draw * 5 + 4] as usize,
        );
        for i in 0..here.instance_count(draw) as usize {
            let (x, y) = (&here.instances[a + i], &there.instances[b + i]);
            for lane in 0..4 {
                assert!(
                    (x.bounds[lane] - y.bounds[lane]).abs() < 0.02,
                    "{:?} {:?}",
                    x.bounds,
                    y.bounds
                );
                assert!((x.model[12 + lane] - y.model[12 + lane]).abs() < 0.02);
            }
        }
    }
}

#[test]
fn only_the_plants_the_near_list_names_are_read() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // A visible list of the four plants, all near, and a thousand far entries after them that the near
    // stages must never visit: the near list names two of the four, one index past the list, and one far
    // entry. Only the two named near plants draw; the entry past the list and the far one draw nothing.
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
        [(0u16, 10.0), (0, 20.0), (0, 30.0), (1, 40.0)]
            .map(|(kind, at)| PlacedInstance::upright(kind, [at, 0.0, at], 0.0, 1.0)),
    );
    let near = CLASS_NEAR << 16;
    let mut listed = vec![
        StoredVisible {
            instance: 0,
            cell: 0,
            layer: 0,
            kind_class: near,
        },
        StoredVisible {
            instance: 1,
            cell: 0,
            layer: 0,
            kind_class: near,
        },
        StoredVisible {
            instance: 2,
            cell: 0,
            layer: 0,
            kind_class: near,
        },
        StoredVisible {
            instance: 3,
            cell: 0,
            layer: 0,
            kind_class: 1 | near,
        },
    ];
    listed.extend((0..1000).map(|_| StoredVisible {
        instance: 2,
        cell: 0,
        layer: 0,
        kind_class: CLASS_FAR << 16,
    }));
    let counters = [listed.len() as u32, 0, 1, 1, 1004, 4, 1000, 0];
    let out = run_listed(
        &device,
        &queue,
        64,
        0,
        [0.0; 3],
        OPEN_PLANES,
        [OWNED_GEOMETRY_NOT_READY; 2],
        &layer,
        &listed,
        &counters,
        &near_list_of(&[3, 1, 5000, 500]),
    );
    assert_eq!(out.work[NEAR_W_PLANTS as usize], 2);
    assert_near(&out.xs(1), &[20.0]);
    assert_near(&out.xs(3), &[40.0]);
    // The dispatch the first stage wrote covers the near list (four entries: one workgroup), not the
    // thousand-entry visible list (sixteen).
    assert_eq!(&out.work[..3], &[1, 1, 1]);
}

#[test]
fn an_empty_near_list_draws_nothing_whatever_the_visible_list_holds() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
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
        [PlacedInstance::upright(0, [10.0, 0.0, 10.0], 0.0, 1.0)],
    );
    let listed = [StoredVisible {
        instance: 0,
        cell: 0,
        layer: 0,
        kind_class: CLASS_NEAR << 16,
    }];
    let out = run_listed(
        &device,
        &queue,
        64,
        0,
        [0.0; 3],
        OPEN_PLANES,
        [OWNED_GEOMETRY_NOT_READY; 2],
        &layer,
        &listed,
        &[1, 0, 1, 1, 1, 1, 0, 0],
        &near_list_of(&[]),
    );
    assert_eq!(out.work[NEAR_W_PLANTS as usize], 0);
    assert!((0..4).all(|row| out.instance_count(row) == 0));
    assert_eq!(out.work[0], 0, "no workgroup is dispatched");
}
