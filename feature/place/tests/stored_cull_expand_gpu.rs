//! A stored layer from the packed file's cells to the impostor drawer's instance rows, run on a
//! software adapter: the cull lists what is in view as far (frustum and switch), and the
//! expansion turns the plants of a type whose atlas key is published and whose atlas is resident
//! into rows of its slot. Skipped (it says so) where the machine has no software adapter: it never
//! takes the machine's GPU.
//!
//! The types' atlas keys are the table `foliage_stored_type_atlas` as the foliage host part
//! publishes it (`foliage_component::stored_host::atlas_rows`); the resident atlases are the table
//! `impostor_ready` as the meshes' host publishes it.

mod common;

use common::{read, software_device, upload};
use glam::Vec3;
use helio_core::GpuCameraUniforms;
use helio_foliage_api::{
    PlacedInstance, StoredCounters, StoredFoliage, StoredType, StoredTypeAtlas, StoredTypeGeometry, StoredTypeGpu,
    StoredVisible, VISIBLE_CAPACITY,
};
use helio_mesh_api::{
    GpuInstanceData, ImpostorReadyRow, ImpostorSwitch, OwnedGeometryRow,
};
use helio_pass_foliage_place::{
    cull_layout, cull_pipelines, expand_layout, expand_pipelines, record_expand, work_bytes, StoredCullUniforms,
    StoredExpandBuffers, StoredExpandInputs, CELL_CAPACITY, MAX_ENTRIES, W_LISTED, W_NO_ATLAS, W_OVERFLOW,
};

/// Type 0 (a tree) has an atlas key and a resident atlas; type 1 (a rock) has a key whose atlas is
/// not resident; type 2 has no key at all.
const TREE_KEY: u128 = 0x0000_0004_0000_0003_0000_0002_0000_0001;
const ROCK_KEY: u128 = 0x0000_0008_0000_0007_0000_0006_0000_0005;
const TREE_SLOT: u32 = 6;
/// The layer's row: its entity's index, past `MAX_LAYERS`.
const LAYER_ROW: u32 = 100;

struct Outcome {
    counters: StoredCounters,
    visible: Vec<StoredVisible>,
    work: Vec<u32>,
    args: Vec<u32>,
    instances: Vec<GpuInstanceData>,
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
}

fn run(device: &wgpu::Device, queue: &wgpu::Queue, atlas_keys: &[Option<u128>; 3]) -> Outcome {
    run_at(device, queue, atlas_keys, glam::DVec3::ZERO, None, false)
}

/// [`run`] in a frame whose world origin is `origin`: the plants stay where they are in the world
/// (shifted by `origin`) and the camera, relative to the origin, does not move.
fn run_at(device: &wgpu::Device, queue: &wgpu::Queue, atlas_keys: &[Option<u128>; 3], origin: glam::DVec3, hiz: Option<u16>, occlusion: bool) -> Outcome {
    run_scene(device, queue, atlas_keys, origin, hiz, occlusion, None, 0.0)
}

/// [`run_at`] over `plants` (type, x, z; None: the six of the other tests) with thinning by size under
/// `thin_pixels` of width (0: off).
#[allow(clippy::too_many_arguments)]
fn run_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas_keys: &[Option<u128>; 3],
    origin: glam::DVec3,
    hiz: Option<u16>,
    occlusion: bool,
    plants: Option<Vec<(u16, f64, f64)>>,
    thin_pixels: f32,
) -> Outcome {
    let rows = plants.as_ref().map_or(64, |p| p.len().max(64) as u32);
    // Plants of three types, a camera at the origin looking down -Z at 2 m height: five in view
    // (two trees, a rock, a type with no key... and a tree) and one tree behind the camera.
    let place = |kind: u16, x: f64, z: f64| PlacedInstance {
        kind,
        position: [x + origin.x, origin.y, z + origin.z],
        yaw_degrees: 0.0,
        tilt_degrees: [0.0; 2],
        scale: 1.0,
        variant: 0,
    };
    let layer = StoredFoliage::build(
        128.0,
        ["tree", "rock", "bush"]
            .map(|name| StoredType { mesh: format!("{name}.mesh"), materials: String::new(), radius: 2.0, height: 6.0 })
            .to_vec(),
        plants.clone().unwrap_or_else(|| {
            vec![(0, 0.0, -300.0), (0, 10.0, -320.0), (1, 0.0, -340.0), (2, -10.0, -350.0), (0, 0.0, 200.0)]
        })
        .into_iter()
        .map(|(kind, x, z)| place(kind, x, z)),
    );
    assert_eq!(layer.instances.len(), plants.as_ref().map_or(5, Vec::len));

    let eye = Vec3::new(0.0, 2.0, 0.0);
    let view = glam::camera::rh::view::look_at_mat4(eye, eye - Vec3::Z, Vec3::Y);
    let proj = helio_core::depth::perspective(0.8, 16.0 / 9.0, 0.1);
    let camera = GpuCameraUniforms::new(view, proj, eye, 0.1, 1000.0, 1, [0.0; 2], proj * view);
    let cameras = upload(device, "cameras", &[camera, camera]);

    let types = [StoredTypeGpu { radius: 2.0, height: 6.0, asset_slot: u32::MAX, flags: 0 }; 3];
    let layer_flags = upload(device, "layer flags", &[0u32]);
    // The layer is the entity at row 100: past `MAX_LAYERS`, as a level with many entities has it.
    let handles = |handle: [u32; 2]| {
        let mut table = vec![[0u32; 2]; LAYER_ROW as usize + 1];
        table[LAYER_ROW as usize] = handle;
        table
    };
    let layer_rows = upload(device, "layer rows", &[1u32, LAYER_ROW, 0, 0]);
    let layer_flag_handles = upload(device, "layer flag handles", &handles([0u32, 1]));
    let type_geometry = upload(device, "type geometry", &[StoredTypeGeometry::new(0); 3]);
    let owned = upload(device, "owned geometry", &[OwnedGeometryRow::PADDING]);
    // No Clade: one zero composed row, and the budget's words (unused at a budget of 0).
    let composed = upload(device, "owned composed", &[0u32; 4]);
    let clade = upload(device, "clade budget", &[0u32; helio_pass_foliage_place::CLADE_WORDS as usize]);
    let instances = upload(device, "instances", &layer.instances);
    let instance_handles = upload(device, "instance handles", &handles([0u32, layer.instances.len() as u32]));
    let cells = upload(device, "cells", &layer.cells);
    let cell_handles = upload(device, "cell handles", &handles([0u32, layer.cells.len() as u32]));
    let types = upload(device, "types", &types);
    let type_handles = upload(device, "type handles", &handles([0u32, 3]));

    // The cull.
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
        device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
    };
    let uniforms = buffer("cull uniforms", 80, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let cell_list = buffer("cell list", u64::from(CELL_CAPACITY) * 8, storage);
    let cell_args = buffer("cell args", 16, storage);
    let cell_dispatch = buffer("cell dispatch", 16, wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST);
    let counters = buffer("counters", std::mem::size_of::<StoredCounters>() as u64, storage);
    let visible = buffer(
        "visible",
        u64::from(VISIBLE_CAPACITY) * std::mem::size_of::<StoredVisible>() as u64,
        storage,
    );
    let hiz_texture = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("placeholder hiz"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
    // A depth pyramid of one depth over the whole screen (half float bits; reversed depth: 0x3c00 is 1, the
    // nearest: a test against it calls every plant hidden).
    queue.write_texture(
        hiz_texture.as_image_copy(),
        &hiz.unwrap_or(0).to_le_bytes(),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2), rows_per_image: None },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    let hiz_view = hiz_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    // An impostor takes a plant whose bounding sphere is no wider than 200 pixels.
    let switch = ImpostorSwitch { pixels: 200.0, dissolve_band: 0.0 };
    queue.write_buffer(
        &uniforms,
        0,
        bytemuck::bytes_of(&StoredCullUniforms {
            layer_count: 1,
            screen_width: 1920,
            screen_height: 1080,
            hiz_mip_count: 1,
            hiz_valid: u32::from(hiz.is_some()),
            visible_capacity: VISIBLE_CAPACITY,
            cell_capacity: CELL_CAPACITY,
            occlusion: u32::from(occlusion),
            origin: helio_pass_foliage_place::origin_of(origin),
            points: [0.0, 0.0, thin_pixels, 0.0],
            view_height: 1080.0,
            switch_pixels: switch.pixels,
            dissolve_band: switch.dissolve_band,
            draw_distance: 0.0,
        }),
    );
    queue.write_buffer(&cell_args, 0, bytemuck::cast_slice(&[0u32, 1, 1, 0]));
    let bgl = cull_layout(device);
    let stages = cull_pipelines(device, &bgl);
    let cull_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cull"),
        layout: &bgl,
        entries: &[
            entry(0, &cameras),
            entry(1, &uniforms),
            entry(2, &instances),
            entry(3, &instance_handles),
            entry(4, &cells),
            entry(5, &cell_handles),
            entry(6, &types),
            entry(7, &type_handles),
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&hiz_view) },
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
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.clear_buffer(&counters, 0, None);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&stages.cells);
        pass.set_bind_group(0, &cull_group, &[]);
        pass.dispatch_workgroups(8192u32.div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&cell_args, 0, &cell_dispatch, 0, 16);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&stages.instances);
        pass.set_bind_group(0, &cull_group, &[]);
        pass.dispatch_workgroups_indirect(&cell_dispatch, 0);
    }
    queue.submit([encoder.finish()]);

    // The expansion over the cull's own list and counters.
    let type_atlas: Vec<StoredTypeAtlas> = atlas_keys.iter().map(|key| StoredTypeAtlas::of(*key)).collect();
    let type_atlas = upload(device, "type atlas", &type_atlas);
    // The meshes' `impostor_ready`: sorted by key, padded; the rock's atlas is not in it.
    let ready = upload(
        device,
        "ready",
        &[ImpostorReadyRow::new(TREE_KEY, TREE_SLOT), ImpostorReadyRow::new(1 << 100, 9), ImpostorReadyRow::PADDING],
    );
    let expand = StoredExpandBuffers::new(device, rows);
    queue.write_buffer(&expand.uniforms, 0, bytemuck::bytes_of(&helio_pass_foliage_place::StoredExpandUniforms { thin_pixels, ..expand.uniforms_in(VISIBLE_CAPACITY, false, helio_pass_foliage_place::origin_of(origin)) }));
    let layout = expand_layout(device);
    let expand_stages = expand_pipelines(device, &layout);
    let group = expand.bind_group(
        device,
        &layout,
        &StoredExpandInputs {
            visible: &visible,
            counters: &counters,
            instances: &instances,
            cells: &cells,
            types: &types,
            type_handles: &type_handles,
            type_atlas: &type_atlas,
            ready: &ready,
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_expand(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), &expand_stages, &group, &expand);
    queue.submit([encoder.finish()]);

    let words = |bytes: Vec<u8>| bytemuck::pod_collect_to_vec::<u8, u32>(&bytes);
    let counters_out: Vec<StoredCounters> =
        bytemuck::pod_collect_to_vec(&read(device, queue, &counters, std::mem::size_of::<StoredCounters>() as u64));
    let listed = counters_out[0].visible.min(rows) as u64;
    Outcome {
        counters: counters_out[0],
        visible: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &visible,
            listed.max(1) * std::mem::size_of::<StoredVisible>() as u64,
        ))
        .into_iter()
        .take(listed as usize)
        .collect(),
        work: words(read(device, queue, &expand.work, work_bytes())),
        args: words(read(device, queue, &expand.args, 16 * u64::from(MAX_ENTRIES))),
        instances: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &expand.instances,
            std::mem::size_of::<GpuInstanceData>() as u64 * u64::from(rows),
        )),
    }
}

#[test]
fn a_types_resident_atlas_draws_its_plants_in_view_as_rows_of_its_slot() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, &[Some(TREE_KEY), Some(ROCK_KEY), None]);

    // The cull: the plant behind the camera is not listed; the four in view are, all far (an
    // impostor takes a plant this small) and none near.
    assert_eq!(out.counters.visible, 4, "{:?}", out.counters);
    assert_eq!((out.counters.far, out.counters.near, out.counters.overflow), (4, 0, 0), "{:?}", out.counters);
    let mut kinds: Vec<u32> = out.visible.iter().map(|v| v.kind_class & 0xffff).collect();
    kinds.sort_unstable();
    assert_eq!(kinds, [0, 0, 1, 2]);
    assert!(out.visible.iter().all(|v| v.layer == LAYER_ROW), "listed by the layer's row, past MAX_LAYERS");

    // The expansion: the two trees are rows of the tree's slot; the rock's atlas is not resident
    // and the bush has no key, so neither is drawn (and neither is lost: both are counted).
    // Both are about 300 m away. Which depth band the frame cuts them into depends on how the
    // four far plants split over the depth bins, so the tree slot's draws are summed over the bands.
    let bands = out.args.len() / 4 / 1024;
    let trees: u32 = (0..bands).map(|band| out.args[(band * 1024 + TREE_SLOT as usize) * 4 + 1]).sum();
    assert_eq!(trees, 2, "two trees in the tree slot's draws, whichever bands");
    assert_eq!(out.args.chunks(4).map(|d| d[1]).sum::<u32>(), 2, "and nothing else is drawn");
    assert_eq!(out.work[W_LISTED as usize], 2);
    assert_eq!(out.work[W_NO_ATLAS as usize], 2);
    assert_eq!(out.work[W_OVERFLOW as usize], 0);
    let mut places: Vec<(f32, f32)> =
        out.instances[..2].iter().map(|row| (row.model[12], row.model[14])).collect();
    places.sort_by(|a, b| a.1.total_cmp(&b.1));
    assert!((places[0].1 + 320.0).abs() < 0.01 && (places[0].0 - 10.0).abs() < 0.01, "{places:?}");
    assert!((places[1].1 + 300.0).abs() < 0.01 && places[1].0.abs() < 0.01, "{places:?}");
}

#[test]
fn a_type_whose_key_is_not_published_yet_draws_nothing_and_loses_no_plant() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The atlases are still being loaded: no type has a key.
    let out = run(&device, &queue, &[None, None, None]);
    assert_eq!(out.counters.visible, 4, "the cull lists every plant in view regardless");
    assert_eq!(out.work[W_LISTED as usize], 0);
    assert_eq!(out.work[W_NO_ATLAS as usize], 4);
    assert!(out.args.chunks(4).all(|draw| draw[1] == 0), "nothing is drawn");

    // The next frame the trees' key is published: the same list now draws them.
    let out = run(&device, &queue, &[Some(TREE_KEY), None, None]);
    assert_eq!(out.work[W_LISTED as usize], 2);
    assert_eq!(out.work[W_NO_ATLAS as usize], 2);
}

/// The renderer's frame origin steps as the eye travels (`follow_origin`, 1024 m cells) and every
/// camera is relative to it. Stored plants are in world metres: the same world, seen from the same
/// place relative to a different origin, must list and place the same plants relative to it.
#[test]
fn a_step_of_the_frame_origin_moves_no_plant() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let keys = [Some(TREE_KEY), Some(ROCK_KEY), None];
    let base = run(&device, &queue, &keys);
    for origin in [glam::DVec3::new(1024.0, 2048.0, -3072.0)] {
        let moved = run_at(&device, &queue, &keys, origin, Some(0x3c00), false);
        assert_eq!(moved.counters.visible, base.counters.visible, "{origin:?} {:?}", moved.counters);
        assert_eq!(moved.work[W_LISTED as usize], base.work[W_LISTED as usize], "{origin:?}");
        let mut a: Vec<(f32, f32, f32)> = base.instances[..2].iter().map(|r| (r.model[12], r.model[13], r.model[14])).collect();
        let mut b: Vec<(f32, f32, f32)> = moved.instances[..2].iter().map(|r| (r.model[12], r.model[13], r.model[14])).collect();
        a.sort_by(|p, q| p.2.total_cmp(&q.2));
        b.sort_by(|p, q| p.2.total_cmp(&q.2));
        for (p, q) in a.iter().zip(&b) {
            assert!((p.0 - q.0).abs() < 0.02 && (p.1 - q.1).abs() < 0.02 && (p.2 - q.2).abs() < 0.02, "{origin:?}: {a:?} vs {b:?}");
        }
    }
}

/// The setting `foliage.stored_occlusion`: with the pyramid the previous frame drew (here one nearest depth
/// over the whole screen) a plant fully on screen is dropped; with an empty pyramid (the farthest depth)
/// nothing is, and with the setting off the nearest pyramid drops nothing (the stored far field draws what is
/// in view).
#[test]
fn the_occlusion_setting_drops_only_what_the_previous_depth_hides() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let keys = [Some(TREE_KEY), Some(ROCK_KEY), None];
    let origin = glam::DVec3::ZERO;
    let hidden = run_at(&device, &queue, &keys, origin, Some(0x3c00), true);
    assert_eq!(hidden.counters.visible, 0, "everything in view is behind the nearest depth: {:?}", hidden.counters);
    let empty = run_at(&device, &queue, &keys, origin, Some(0), true);
    assert_eq!(empty.counters.visible, 4, "an empty pyramid hides nothing: {:?}", empty.counters);
}

/// The setting `foliage.stored_thin_pixels`, decided in the cull: a thousand far trees about 20 px wide, thinned
/// under 64 px. Fewer are listed (a thinned plant is never listed, so the expansion never sees it), the survivors
/// are drawn wider so the area the thousand covered is kept, and the same plants survive every frame.
#[test]
fn thinning_in_the_cull_lists_fewer_keeps_the_area_and_the_same_plants() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let keys = [Some(TREE_KEY), Some(ROCK_KEY), None];
    let plants: Vec<(u16, f64, f64)> =
        (0..1000).map(|i| (0u16, -20.0 + f64::from(i % 20) * 2.0, -300.0 - f64::from(i / 20) * 2.4)).collect();
    let off = run_scene(&device, &queue, &keys, glam::DVec3::ZERO, None, false, Some(plants.clone()), 0.0);
    assert_eq!(off.counters.visible, 1000, "every tree in view is listed with thinning off");
    let on = run_scene(&device, &queue, &keys, glam::DVec3::ZERO, None, false, Some(plants.clone()), 64.0);
    let listed = on.counters.visible;
    assert!((90..=170).contains(&listed), "{listed} listed of 1000 at a share near an eighth");
    // What the expansion draws is what the cull listed, each wider by the root of the share's inverse.
    let drawn = on.work[W_LISTED as usize] as usize;
    assert_eq!(drawn as u32, listed);
    let area: f32 = on.instances[..drawn].iter().map(|row| row.model[0] * row.model[0]).sum();
    // The kept area is a sum of ~125 survivors weighted by 8: its spread is 1000 x sqrt(7/8 / 125) = 84 (8.4%),
    // so 150 was 1.8 sigma and failed for a perfectly unbiased hash (indices 0..999 keep 95 of an expected 125;
    // the rank hash keeps 25157 of 200000 over 200k consecutive indices, 1 sigma). Allowed: 3.5 sigma.
    assert!((area - 1000.0).abs() < 300.0, "the survivors cover {area} of 1000 trees' area");
    let again = run_scene(&device, &queue, &keys, glam::DVec3::ZERO, None, false, Some(plants), 64.0);
    let mut a: Vec<u32> = on.visible.iter().map(|v| v.instance).collect();
    let mut b: Vec<u32> = again.visible.iter().map(|v| v.instance).collect();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b, "the same plants every frame");
}
