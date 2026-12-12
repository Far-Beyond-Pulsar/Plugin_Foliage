//! The stored foliage cull's near/far classification on a software adapter, over a synthetic layer
//! in front of a synthetic camera: a layer that did not ask for virtual geometry lists every plant
//! far (impostors at every distance, the default), one that did lists a plant near only where its
//! type's geometry is resident. Skipped (it says so) where the machine has no software adapter: it
//! never takes the machine's GPU.

use helio_foliage_api::{
    PlacedInstance, StoredCounters, StoredFoliage, StoredType, StoredTypeGeometry, StoredTypeGpu, StoredVisible,
    CLASS_CLASSIC, CLASS_FAR, CLASS_NEAR, LAYER_VIRTUAL_GEOMETRY, MAX_CELLS_PER_LAYER,
};
use helio_mesh_api::{owned_geometry_key, OwnedComposedRow, OwnedGeometryRow, OWNED_GEOMETRY_NOT_READY};
use helio_pass_foliage_place::{cull_layout, cull_pipelines, StoredCullUniforms, CELL_CAPACITY, CLADE_WORDS};
use wgpu::util::DeviceExt;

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

fn upload<T: bytemuck::Pod>(device: &wgpu::Device, label: &str, rows: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(rows),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | usage,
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

/// What a layer asks and what the meshes have resident, and what the cull listed.
struct Setup {
    /// The layer's flag word.
    flags: u32,
    /// Whether type 0's and type 1's geometry rows are resident.
    resident: [bool; 2],
    /// `ImpostorSwitch::pixels`: 0 draws geometry at every distance.
    switch_pixels: f32,
    /// Placements of type 0's and type 1's plants (0: not a Clade).
    placements: [u32; 2],
    /// The Clade budget in placements (0: none).
    clade_budget: u32,
    /// Frames culled; the classes are the last one's.
    frames: u32,
    /// The virtual-geometry run's pipelines are still compiling (`StoredCullUniforms::origin` w).
    vg_compiling: bool,
}

/// The class of each plant by its index in the file, and the counters.
fn cull(device: &wgpu::Device, queue: &wgpu::Queue, setup: &Setup) -> (Vec<(u32, u32)>, StoredCounters) {
    let layer = StoredFoliage::build(
        128.0,
        vec![
            StoredType { mesh: "a.mesh".into(), materials: String::new(), radius: 2.0, height: 6.0 },
            StoredType { mesh: "b.mesh".into(), materials: String::new(), radius: 1.0, height: 3.0 },
        ],
        [(0u16, 10.0), (0, 20.0), (0, 30.0), (1, 40.0)].map(|(kind, at)| PlacedInstance {
            kind,
            position: [at, 0.0, at],
            yaw_degrees: 0.0,
            tilt_degrees: [0.0; 2],
            scale: 1.0,
            variant: 0,
        }),
    );
    let eye = glam::Vec3::new(0.0, 2.0, 0.0);
    let view = glam::Mat4::look_to_rh(eye, glam::Vec3::new(1.0, 0.0, 1.0).normalize(), glam::Vec3::Y);
    let proj = glam::Mat4::perspective_infinite_reverse_rh(1.5, 1.0, 0.1);
    let camera = helio_core::GpuCameraUniforms::new(view, proj, eye, 0.1, 1000.0, 0, [0.0; 2], proj * view);
    let cameras = [camera, camera];

    let uniforms = StoredCullUniforms {
        layer_count: 1,
        screen_width: 256,
        screen_height: 256,
        hiz_mip_count: 8,
        hiz_valid: 0,
        visible_capacity: 1024,
        cell_capacity: CELL_CAPACITY,
        occlusion: 0,
        origin: [0.0, 0.0, 0.0, if setup.vg_compiling { 1.0 } else { 0.0 }],
        points: [0.0, 0.0, 0.0, setup.clade_budget as f32],
        view_height: 256.0,
        switch_pixels: setup.switch_pixels,
        dissolve_band: 0.0,
        draw_distance: 0.0,
    };
    let key = |mesh: &str| owned_geometry_key(mesh, "");
    let mut owned: Vec<(OwnedGeometryRow, OwnedComposedRow)> = ["a.mesh", "b.mesh"]
        .iter()
        .zip(setup.resident)
        .zip(setup.placements)
        .map(|((mesh, resident), placements)| {
            (
                OwnedGeometryRow::new(key(mesh), if resident { 3 } else { OWNED_GEOMETRY_NOT_READY }, 0, 1, 1.0),
                OwnedComposedRow { placement_count: placements, ..Default::default() },
            )
        })
        .collect();
    owned.sort_by_key(|(row, _)| row.key.iter().rev().fold(0u128, |all, &w| all << 32 | u128::from(w)));
    owned.push((OwnedGeometryRow::PADDING, OwnedComposedRow::default()));
    let (owned, composed): (Vec<_>, Vec<_>) = owned.into_iter().unzip();

    let rw = wgpu::BufferUsages::COPY_SRC;
    let cameras_buffer = upload(device, "cameras", &cameras, wgpu::BufferUsages::empty());
    let uniforms_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    // The one layer is row 0: the list is its count, then the row.
    let layer_rows = upload(device, "layer rows", &[1u32, 0, 0, 0], wgpu::BufferUsages::empty());
    let instances = upload(device, "instances", &layer.instances, wgpu::BufferUsages::empty());
    let instance_handles = upload(device, "instance handles", &[[0u32, layer.instances.len() as u32]], wgpu::BufferUsages::empty());
    let cells = upload(device, "cells", &layer.cells, wgpu::BufferUsages::empty());
    let cell_handles = upload(device, "cell handles", &[[0u32, layer.cells.len() as u32]], wgpu::BufferUsages::empty());
    let types = upload(
        device,
        "types",
        &[
            StoredTypeGpu { radius: 2.0, height: 6.0, asset_slot: u32::MAX, flags: 0 },
            StoredTypeGpu { radius: 1.0, height: 3.0, asset_slot: u32::MAX, flags: 0 },
        ],
        wgpu::BufferUsages::empty(),
    );
    let type_handles = upload(device, "type handles", &[[0u32, 2]], wgpu::BufferUsages::empty());
    let hiz = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("hiz"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let sampler = device.create_sampler(&Default::default());
    let cell_list = upload(device, "cell list", &vec![0u32; CELL_CAPACITY as usize * 2], wgpu::BufferUsages::empty());
    let cell_args = upload(device, "cell args", &[0u32, 1, 1, 0], rw);
    let counters = upload(device, "counters", &[0u32; 8], rw);
    let visible = upload(device, "visible", &[StoredVisible::default(); 1024], rw);
    let layer_flags = upload(device, "layer flags", &[setup.flags], wgpu::BufferUsages::empty());
    let layer_flag_handles = upload(device, "layer flag handles", &[[0u32, 1]], wgpu::BufferUsages::empty());
    let type_geometry = upload(
        device,
        "type geometry",
        &[StoredTypeGeometry::new(key("a.mesh")), StoredTypeGeometry::new(key("b.mesh"))],
        wgpu::BufferUsages::empty(),
    );
    let owned = upload(device, "owned geometry", &owned, wgpu::BufferUsages::empty());
    let composed = upload(device, "owned composed", &composed, wgpu::BufferUsages::empty());
    let clade = upload(device, "clade budget", &vec![0u32; CLADE_WORDS as usize], rw);
    let dispatch = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dispatch"),
        size: 16,
        usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let layout = cull_layout(device);
    let stages = cull_pipelines(device, &layout);
    fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
    }
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cull"),
        layout: &layout,
        entries: &[
            entry(0, &cameras_buffer),
            entry(1, &uniforms_buffer),
            entry(2, &instances),
            entry(3, &instance_handles),
            entry(4, &cells),
            entry(5, &cell_handles),
            entry(6, &types),
            entry(7, &type_handles),
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&hiz) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(&sampler) },
            entry(10, &cell_list),
            entry(11, &cell_args),
            entry(12, &counters),
            entry(13, &visible),
            entry(14, &layer_flags),
            entry(15, &layer_flag_handles),
            entry(16, &type_geometry),
            entry(17, &owned),
            entry(18, &layer_rows),
            entry(19, &composed),
            entry(20, &clade),
        ],
    });
    for _ in 0..setup.frames.max(1) {
        queue.write_buffer(&counters, 0, bytemuck::cast_slice(&[0u32; 8]));
        queue.write_buffer(&cell_args, 0, bytemuck::cast_slice(&[0u32, 1, 1, 0]));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&stages.cells);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(MAX_CELLS_PER_LAYER.div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&cell_args, 0, &dispatch, 0, 16);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&stages.instances);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups_indirect(&dispatch, 0);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&stages.clade);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
    }

    let counters: StoredCounters = bytemuck::pod_collect_to_vec(&read(device, queue, &counters, 32))[0];
    let listed: Vec<StoredVisible> = bytemuck::pod_collect_to_vec(&read(device, queue, &visible, 16 * 1024));
    let mut classes: Vec<(u32, u32)> = listed[..counters.visible as usize]
        .iter()
        .map(|plant| (plant.instance, plant.class()))
        .collect();
    classes.sort();
    (classes, counters)
}

#[test]
fn a_layer_without_the_flag_draws_its_near_plants_with_the_classic_drawer() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Geometry is resident for both types and no switch distance is set (every plant is near). Without the
    // virtual geometry flag a near plant draws with the classic drawer wherever the meshes hold its type's
    // sections (`stored_classic_geometry`), so the flag does not keep it off the geometry path (it did before
    // the classic near drawer, which this test's old name described).
    let setup = Setup { flags: 0, resident: [true, true], switch_pixels: 0.0, placements: [0, 0], clade_budget: 0, frames: 1, vg_compiling: false };
    let (classes, counters) = cull(&device, &queue, &setup);
    assert_eq!(classes.len(), 4, "every plant is in view: {classes:?}");
    assert!(classes.iter().all(|&(_, class)| class == CLASS_NEAR), "{classes:?}");
    assert_eq!((counters.near, counters.far), (4, 0));
}

#[test]
fn a_layer_with_the_flag_draws_a_type_without_a_resident_asset_with_the_classic_drawer() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let setup = Setup { flags: LAYER_VIRTUAL_GEOMETRY, resident: [true, false], switch_pixels: 0.0, placements: [0, 0], clade_budget: 0, frames: 1, vg_compiling: false };
    let (classes, counters) = cull(&device, &queue, &setup);
    // Plants 0 to 2 are type 0 (its virtual-geometry asset resident), plant 3 type 1 (not): it stays near and
    // draws with the classic drawer, whose sections the meshes hold (`stored_near_draws_vg`), rather than
    // falling back to the impostor at close range.
    assert_eq!(classes, vec![(0, CLASS_NEAR), (1, CLASS_NEAR), (2, CLASS_NEAR), (3, CLASS_NEAR)]);
    assert_eq!((counters.near, counters.far), (4, 0));
}

#[test]
fn the_clade_budget_keeps_the_nearest_plants_as_placements_and_gives_the_rest_to_the_classic_drawer() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Type 0 is a Clade of 100 placements (plants 0 to 2, nearest first), type 1 an ordinary plant. A budget
    // of 150 holds the nearest Clade plant only: from the second frame (the budget is one frame late) the
    // two farther ones draw with the classic drawer, and the ordinary plant is never touched.
    let setup = Setup {
        flags: LAYER_VIRTUAL_GEOMETRY,
        resident: [true, true],
        switch_pixels: 0.0,
        placements: [100, 0],
        clade_budget: 150,
        frames: 2,
        vg_compiling: false,
    };
    let (classes, _) = cull(&device, &queue, &setup);
    let classic = CLASS_NEAR | CLASS_CLASSIC;
    assert_eq!(classes, vec![(0, CLASS_NEAR), (1, classic), (2, classic), (3, CLASS_NEAR)]);
    // No budget: every Clade keeps its placements.
    let (classes, _) = cull(&device, &queue, &Setup { clade_budget: 0, ..setup });
    assert!(classes.iter().all(|&(_, class)| class == CLASS_NEAR), "{classes:?}");
}

#[test]
fn while_the_virtual_geometry_pipelines_compile_every_plant_they_would_draw_goes_to_the_classic_drawer() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Type 0 is a Clade with its asset resident and type 1 an ordinary plant, both on a virtual-geometry layer.
    // While the run's pipelines compile on their worker, every one of them draws with the classic drawer (the
    // path a Clade past the budget takes) instead of not drawing; the budget counts nothing meanwhile.
    let setup = Setup {
        flags: LAYER_VIRTUAL_GEOMETRY,
        resident: [true, true],
        switch_pixels: 0.0,
        placements: [100, 0],
        clade_budget: 150,
        frames: 2,
        vg_compiling: true,
    };
    let (classes, counters) = cull(&device, &queue, &setup);
    let classic = CLASS_NEAR | CLASS_CLASSIC;
    assert_eq!(classes, vec![(0, classic), (1, classic), (2, classic), (3, classic)]);
    assert_eq!((counters.near, counters.far), (4, 0));
    // Once they landed, the run draws them again.
    let (classes, _) = cull(&device, &queue, &Setup { clade_budget: 0, vg_compiling: false, ..setup });
    assert!(classes.iter().all(|&(_, class)| class == CLASS_NEAR), "{classes:?}");
}
