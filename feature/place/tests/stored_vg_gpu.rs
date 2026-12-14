//! The expansion of near stored plants into virtual-geometry instances, run on a software adapter
//! over a synthetic list the cull would have written: which plants become instances, with which
//! asset slot, flags and object rows. Skipped (it says so) where the machine has no software
//! adapter: it never takes the machine's GPU.

use helio_foliage_api::{
    PlacedInstance, StoredFoliage, StoredType, StoredTypeGeometry, StoredTypeGpu, StoredVisible, CLASS_FAR, CLASS_NEAR,
    LAYER_VIRTUAL_GEOMETRY, VISIBLE_CAPACITY,
};
use helio_mesh_api::{
    owned_geometry_key, GpuVgInstance, OwnedComposedRow, OwnedGeometryRow, OwnedPlacement, StaticObjectRow, INST_COMPOSED, INST_CONE_CULL, INST_ENABLED, INST_IMPOSTOR,
    INST_SECTION_SHIFT, OWNED_GEOMETRY_NOT_READY,
};
use helio_pass_foliage_place::{
    record_vg, vg_layout, vg_pipelines, StoredVgBuffers, StoredVgInputs, MIN_INSTANCES, MIN_OBJECTS, VG_W_INSTANCES, VG_W_LISTED, VG_W_OBJECTS, VG_W_OVERFLOW, WORK_WORDS,
};
use wgpu::util::DeviceExt;

/// A software adapter's device, or `None`.
fn software_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        force_fallback_adapter: true,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()
}

fn upload<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, rows: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(rows),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    })
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |result| result.expect("maps"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("polls");
    let data = staging.slice(..).get_mapped_range().expect("range").to_vec();
    data
}

struct Outcome {
    work: Vec<u32>,
    instances: Vec<GpuVgInstance>,
    objects: Vec<StaticObjectRow>,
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

/// Four plants of two types in one cell, listed as: plant 0 near only, plant 1 in the dissolve band
/// (near and far), plant 2 far only, plant 3 near of the type whose asset is not resident. Type 0
/// has two sections.
fn run(device: &wgpu::Device, queue: &wgpu::Queue, instance_capacity: u32, object_capacity: u32) -> Outcome {
    run_at(device, queue, instance_capacity, object_capacity, [0.0; 3])
}

/// [`run`] with the whole world moved by `shift` and the frame's origin moved with it.
fn run_at(device: &wgpu::Device, queue: &wgpu::Queue, instance_capacity: u32, object_capacity: u32, shift: [f64; 3]) -> Outcome {
    run_with(device, queue, instance_capacity, object_capacity, shift, false)
}

/// Two placements of type 0 when it is drawn composed (`helio_mesh_api::OWNED_COMPOSED`): placement 0
/// moved 1 along x (prototype slot 11, parts from row 3, ranks from 0), placement 1 moved 2 along z
/// (slot 12, parts from 5, ranks from 4), each with the type's two sections.
const COMPOSED_PLACEMENTS: [(u32, [f32; 3], u32, u32); 2] = [(11, [1.0, 0.0, 0.0], 3, 0), (12, [0.0, 0.0, 2.0], 5, 4)];

fn run_with(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    instance_capacity: u32,
    object_capacity: u32,
    shift: [f64; 3],
    composed: bool,
) -> Outcome {
    let layer = StoredFoliage::build(
        128.0,
        vec![
            StoredType { mesh: "a.mesh".into(), materials: String::new(), radius: 2.0, height: 6.0 },
            StoredType { mesh: "b.mesh".into(), materials: String::new(), radius: 1.0, height: 3.0 },
        ],
        [(0u16, 10.0), (0, 20.0), (0, 30.0), (1, 40.0)].map(|(kind, at)| PlacedInstance {
            kind,
            position: [at + shift[0], shift[1], at + shift[2]],
            yaw_degrees: 0.0,
            tilt_degrees: [0.0; 2],
            scale: 1.0,
            variant: 0,
        }),
    );
    let class = |far: bool, near: bool| (u32::from(far) * CLASS_FAR | u32::from(near) * CLASS_NEAR) << 16;
    let listed = [
        StoredVisible { instance: 0, cell: 0, layer: 0, kind_class: class(false, true) },
        StoredVisible { instance: 1, cell: 0, layer: 0, kind_class: class(true, true) },
        StoredVisible { instance: 2, cell: 0, layer: 0, kind_class: class(true, false) },
        StoredVisible { instance: 3, cell: 0, layer: 0, kind_class: 1 | class(false, true) },
    ];
    let counters = [listed.len() as u32, 0, 1, 1, 4, 3, 2, 0];
    let types = [
        StoredTypeGpu { radius: 2.0, height: 6.0, asset_slot: u32::MAX, flags: 0 },
        StoredTypeGpu { radius: 1.0, height: 3.0, asset_slot: u32::MAX, flags: 0 },
    ];
    let key = |mesh: &str| owned_geometry_key(mesh, "");
    let type_geometry = [StoredTypeGeometry::new(key("a.mesh")), StoredTypeGeometry::new(key("b.mesh"))];
    // The meshes' rows, sorted by key as the table is: type 0 resident, type 1 not.
    let mut owned = vec![
        OwnedGeometryRow::new(key("a.mesh"), SLOT, FIRST_SECTION, 2, 2.0),
        OwnedGeometryRow::new(key("b.mesh"), OWNED_GEOMETRY_NOT_READY, 3, 1, 1.0),
    ];
    let word = |row: &OwnedGeometryRow| row.key.iter().rev().fold(0u128, |all, &w| all << 32 | u128::from(w));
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
    // The composed rows, one a row of `owned` (after the sort): type 0's names the placements.
    let composed_rows: Vec<OwnedComposedRow> = owned
        .iter()
        .map(|row| {
            if composed && word(row) == key("a.mesh") {
                OwnedComposedRow { placement_first: 0, placement_count: 2, object_rows: 4, _pad: 0 }
            } else {
                OwnedComposedRow::default()
            }
        })
        .collect();
    let placements: Vec<OwnedPlacement> = COMPOSED_PLACEMENTS
        .iter()
        .enumerate()
        .map(|(i, &(slot, t, parts_base, rank_base))| OwnedPlacement {
            transform: [[1.0, 0.0, 0.0, t[0]], [0.0, 1.0, 0.0, t[1]], [0.0, 0.0, 1.0, t[2]]],
            asset_slot: slot,
            section_first: FIRST_SECTION,
            section_count: 2,
            parts_base,
            rank_base,
            object_offset: i as u32 * 2,
            _pad: [0; 2],
        })
        .collect();
    let composed_rows = upload(device, "owned composed", &composed_rows);
    let placements = upload(device, "owned placements", &placements);
    let owned = upload(device, "owned geometry", &owned);
    let sections = upload(device, "sections", &sections);

    let buffers = StoredVgBuffers::new(device, instance_capacity, object_capacity);
    queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&buffers.uniforms_in(VISIBLE_CAPACITY, [shift[0] as f32, shift[1] as f32, shift[2] as f32, 0.0])));
    let layout = vg_layout(device);
    let stages = vg_pipelines(device, &layout);
    let group = buffers.bind_group(
        device,
        &layout,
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
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_vg(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), &stages, &group, &buffers);
    queue.submit([encoder.finish()]);

    Outcome {
        work: bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.work, 4 * u64::from(WORK_WORDS))),
        instances: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &buffers.instances,
            std::mem::size_of::<GpuVgInstance>() as u64 * u64::from(instance_capacity),
        )),
        objects: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &buffers.objects,
            std::mem::size_of::<StaticObjectRow>() as u64 * u64::from(object_capacity),
        )),
    }
}

const ENABLED: u32 = INST_ENABLED;
const CONE_CULL: u32 = INST_CONE_CULL;
const IMPOSTOR: u32 = INST_IMPOSTOR;
const SECTIONS_SHIFT: u32 = INST_SECTION_SHIFT;

#[test]
fn near_plants_with_a_resident_asset_become_instances_with_a_row_a_section() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, MIN_INSTANCES, MIN_OBJECTS);
    // Plants 0 and 1: near, type 0 resident, two sections. Plant 2 is far only; plant 3's type has
    // no resident asset.
    assert_eq!(out.work[VG_W_LISTED as usize], 2);
    assert_eq!(out.work[VG_W_INSTANCES as usize], 2);
    assert_eq!(out.work[VG_W_OBJECTS as usize], 4);
    assert_eq!(out.work[VG_W_OVERFLOW as usize], 0);
    let live: Vec<&GpuVgInstance> = out.instances.iter().filter(|i| i.flags & ENABLED != 0).collect();
    assert_eq!(live.len(), 2, "the rest of the buffer is disabled");
    let mut bands = 0;
    let mut places = Vec::new();
    for instance in live {
        assert_eq!(instance.asset_slot, SLOT);
        assert_eq!(instance.lod_error_scale, 2.0);
        assert_eq!(instance.flags & !IMPOSTOR, ENABLED | CONE_CULL | (2 << SECTIONS_SHIFT));
        // Only the plant in the dissolve band is also the impostor's.
        bands += u32::from(instance.flags & IMPOSTOR != 0);
        let first = instance.object_row as usize;
        let (a, b) = (&out.objects[first], &out.objects[first + 1]);
        assert_eq!((a.material_slot, a.section_index, b.material_slot, b.section_index), (7, 0, 8, 1));
        // Unit scale and no turn: the plant stands where it was put, the sphere half its height up
        // and as far round as the larger of its radius and half its height.
        assert!((a.transform[3][1]).abs() < 1e-3);
        assert!((a.bounds[1] - 3.0).abs() < 1e-3 && (a.bounds[3] - 3.0).abs() < 1e-3, "{:?}", a.bounds);
        assert_eq!(a.transform, a.prev_transform);
        assert_eq!(a.transform, b.transform);
        for column in 0..3 {
            assert!((a.normal_mat[column][column] - 1.0).abs() < 1e-3);
        }
        places.push(a.transform[3][0]);
    }
    assert_eq!(bands, 1);
    places.sort_by(f32::total_cmp);
    assert!((places[0] - 10.0).abs() < 0.01 && (places[1] - 20.0).abs() < 0.01, "{places:?}");
}

#[test]
fn plants_past_the_capacity_are_counted_not_written_and_the_totals_say_how_much_to_grow() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, 1, MIN_OBJECTS);
    assert_eq!(out.instances.iter().filter(|i| i.flags & ENABLED != 0).count(), 1);
    assert_eq!(out.work[VG_W_LISTED as usize], 1);
    assert_eq!(out.work[VG_W_OVERFLOW as usize], 1);
    assert_eq!(out.work[VG_W_INSTANCES as usize], 2, "asked for, written or not");
}


#[test]
fn a_step_of_the_world_origin_leaves_the_rows_frame_relative() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The same plants, the whole world moved by a step of the origin (a multiple of 1024 m) and the
    // frame's origin moved with it: every row is as it was.
    let here = run(&device, &queue, MIN_INSTANCES, MIN_OBJECTS);
    let there = run_at(&device, &queue, MIN_INSTANCES, MIN_OBJECTS, [1024.0, 2048.0, -3072.0]);
    assert_eq!(there.work[VG_W_LISTED as usize], here.work[VG_W_LISTED as usize]);
    let close = |a: f32, b: f32| (a - b).abs() < 0.02;
    let live = |out: &Outcome| -> Vec<(u32, u32)> {
        let mut rows: Vec<_> = out.instances.iter().filter(|i| i.flags & ENABLED != 0).map(|i| (i.flags, i.object_row)).collect();
        rows.sort();
        rows
    };
    assert_eq!(live(&there), live(&here), "the instances are the same");
    let used = out_rows(&here);
    assert!(used > 0);
    for row in 0..used {
        let (a, b) = (&here.objects[row], &there.objects[row]);
        for column in 0..4 {
            for lane in 0..3 {
                assert!(close(a.transform[column][lane], b.transform[column][lane]), "row {row} transform {:?} {:?}", a.transform, b.transform);
                assert!(close(a.normal_mat[lane][column.min(2)], b.normal_mat[lane][column.min(2)]));
            }
        }
        assert_eq!(b.transform, b.prev_transform);
        for lane in 0..4 {
            assert!(close(a.bounds[lane], b.bounds[lane]), "row {row} bounds {:?} {:?}", a.bounds, b.bounds);
        }
    }
}

/// Object rows the first run wrote: two plants of two sections.
fn out_rows(out: &Outcome) -> usize {
    out.work[VG_W_OBJECTS as usize] as usize
}

/// A type drawn composed: each near plant becomes one composed instance a placement (the
/// prototype's slot, the type's sections), its object rows placed by the plant times the placement
/// and carrying the prototype's first part row and the placement's first rank; the plant in the
/// dissolve band keeps its impostor share; far and not-resident plants write nothing.
#[test]
fn a_composed_type_writes_an_instance_a_placement_with_its_part_and_rank_words() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run_with(&device, &queue, MIN_INSTANCES, MIN_OBJECTS, [0.0; 3], true);
    // Plants 0 and 1 (near, type 0): two placements each, two rows a placement.
    assert_eq!(out.work[VG_W_INSTANCES as usize], 4);
    assert_eq!(out.work[VG_W_OBJECTS as usize], 8);
    assert_eq!(out.work[VG_W_OVERFLOW as usize], 0);
    let written: Vec<&GpuVgInstance> = out.instances.iter().filter(|i| i.flags != 0).collect();
    assert_eq!(written.len(), 4);
    let mut seen = Vec::new();
    for instance in written {
        assert_ne!(instance.flags & INST_COMPOSED, 0);
        assert_eq!(instance.flags >> SECTIONS_SHIFT & 0xff, 2);
        let placement = COMPOSED_PLACEMENTS.iter().position(|p| p.0 == instance.asset_slot).expect("a prototype's slot");
        let (_, t, parts_base, rank_base) = COMPOSED_PLACEMENTS[placement];
        let rows = &out.objects[instance.object_row as usize..instance.object_row as usize + 2];
        // The plant stands at x = z = 10 (plant 0) or 20 (plant 1), unrotated, scale 1.
        let x = rows[0].transform[3][0] - t[0];
        let z = rows[0].transform[3][2] - t[2];
        assert!((x - z).abs() < 1e-3 && ((x - 10.0).abs() < 1e-3 || (x - 20.0).abs() < 1e-3), "placed at {x}, {z}");
        let in_band = (x - 20.0).abs() < 1e-3;
        assert_eq!(instance.flags & IMPOSTOR != 0, in_band);
        for (s, row) in rows.iter().enumerate() {
            assert_eq!(row.first_index, parts_base);
            assert_eq!(row.index_count, rank_base);
            assert_eq!(row.material_slot, [7, 8][s]);
            assert_eq!(row.section_index, s as u32);
        }
        seen.push((placement, in_band));
    }
    seen.sort();
    assert_eq!(seen, vec![(0, false), (0, true), (1, false), (1, true)]);
}
