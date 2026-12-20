//! The far points' compute stages on a software adapter over a synthetic list the cull would have written:
//! which pixels a point owns, the colour it carries (the atlas's mean look), that the nearest plant wins,
//! that the same frame gives the same pixels, and that a slot with no mean draws nothing.
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

use glam::Vec3;
use helio_core::GpuCameraUniforms;
use helio_foliage_api::{
    PlacedInstance, StoredFoliage, StoredType, StoredTypeAtlas, StoredTypeGpu, StoredVisible, CLASS_FAR,
};
use helio_mesh_api::{ImpostorMeanRow, ImpostorReadyRow};
use helio_pass_foliage_place::{
    points_layout, points_pipelines, record_points, StoredPointsBuffers, StoredPointsInputs, StoredPointsUniforms,
};
mod common;
use common::{read, software_device, upload};

const ATLAS: [u32; 4] = [1, 2, 3, 4];
const SLOT: u32 = 3;
const WIDTH: u32 = 960;
const HEIGHT: u32 = 540;
/// The mean look of the atlas: linear albedo, foliage share, normal, occlusion, spread, roughness, transmission;
/// no view rows.
const MEAN: ImpostorMeanRow = ImpostorMeanRow {
    albedo: [0.2, 0.4, 0.1, 0.5],
    normal: [0.0, 1.0, 0.0, 0.8],
    surface: [0.6, 0.6, 0.0, 0.3],
    views: [0; 4],
};

struct Frame {
    depth: Vec<u32>,
    ids: Vec<u32>,
    pixels: Vec<[u32; 4]>,
}

/// Points at the (x, z) of `places`, all of type 0, seen from 1500 m away looking down -Z, with `mean` published
/// for the atlas's slot and `frame` the frame number.
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    places: &[(f64, f64)],
    mean: ImpostorMeanRow,
    frame: u32,
) -> Frame {
    run_listed(device, queue, places, &[mean], frame, None)
}

/// [`run`] with the cull listing only the plant `only` of the layer (by its index in the layer's own order): a
/// point's seed is its plant's index, so that plant has the same sample points listed alone as with the others.
fn run_listed(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    places: &[(f64, f64)],
    mean: &[ImpostorMeanRow],
    frame: u32,
    only: Option<u32>,
) -> Frame {
    let layer = StoredFoliage::build(
        128.0,
        vec![StoredType { mesh: "a.mesh".into(), materials: String::new(), radius: 2.0, height: 6.0 }],
        places.iter().map(|&(x, z)| PlacedInstance {
            kind: 0,
            position: [x, 0.0, z],
            yaw_degrees: 0.0,
            tilt_degrees: [0.0; 2],
            scale: 1.0,
            variant: 0,
        }),
    );
    assert_eq!(layer.cells.len(), 1, "one cell");
    let n = places.len() as u32;
    let eye = Vec3::new(60.0, 4.0, 1500.0);
    let view = glam::camera::rh::view::look_at_mat4(eye, eye - Vec3::Z, Vec3::Y);
    let proj = helio_core::depth::perspective(0.8, WIDTH as f32 / HEIGHT as f32, 0.1);
    let camera = GpuCameraUniforms::new(view, proj, eye, 0.1, 10000.0, 1, [0.0; 2], proj * view);
    let cameras = upload(device, "cameras", &[camera, camera]);
    // The instances sort by type then position, all one type: listed in their order; the list holds them from the
    // end, the counters say how many.
    let listed_instances: Vec<u32> = match only {
        Some(k) => vec![k],
        None => (0..n).map(|i| n - 1 - i).collect(),
    };
    let m = listed_instances.len() as u32;
    let plants: Vec<StoredVisible> = listed_instances
        .iter()
        .map(|&instance| StoredVisible { instance, cell: 0, layer: 0, kind_class: CLASS_FAR << 16 })
        .collect();
    let visible = upload(device, "visible", &plants);
    let counters = upload(device, "counters", &[0u32, 0, 0, 0, 0, 0, 0, m]);
    let instances = upload(device, "instances", &layer.instances);
    let cells = upload(device, "cells", &layer.cells);
    let types = upload(device, "types", &[StoredTypeGpu { radius: 2.0, height: 6.0, asset_slot: u32::MAX, flags: 0 }]);
    let type_handles = upload(device, "type handles", &[[0u32, 1]]);
    let type_atlas = upload(device, "type atlas", &[StoredTypeAtlas { key: ATLAS }]);
    let key = ATLAS.iter().rev().fold(0u128, |all, &word| all << 32 | u128::from(word));
    let ready = upload(device, "ready", &[ImpostorReadyRow::new(key, SLOT), ImpostorReadyRow::PADDING]);
    // The slot row, then (from row 8) the view rows it names.
    let mut means = vec![ImpostorMeanRow::default(); 8];
    means[SLOT as usize] = mean[0];
    means.extend_from_slice(&mean[1..]);
    let means = upload(device, "means", &means);

    let buffers = StoredPointsBuffers::new(device, WIDTH * HEIGHT);
    queue.write_buffer(
        &buffers.uniforms,
        0,
        bytemuck::bytes_of(&StoredPointsUniforms { screen: [WIDTH, HEIGHT], capacity: m, frame, origin: [0.0; 4] }),
    );
    let layout = points_layout(device);
    let stages = points_pipelines(device, &layout);
    let group = buffers.bind_group(
        device,
        &layout,
        &StoredPointsInputs {
            camera: &cameras,
            visible: &visible,
            counters: &counters,
            instances: &instances,
            cells: &cells,
            types: &types,
            type_handles: &type_handles,
            type_atlas: &type_atlas,
            ready: &ready,
            means: &means,
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_points(&mut helio_core::CommandRecorder::from_encoder(&mut encoder), &stages, &group, &buffers);
    queue.submit([encoder.finish()]);
    let pixels = u64::from(WIDTH * HEIGHT);
    Frame {
        depth: bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.depth, pixels * 4)),
        ids: bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.ids, pixels * 4)),
        pixels: bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.pixels, pixels * 16)),
    }
}

/// Linear colour of a shared-exponent word (`pack_rgb9e5`).
fn unpack_rgb9e5(word: u32) -> [f32; 3] {
    let scale = 2f32.powi((word >> 27) as i32 - 16 - 9);
    [(word & 511) as f32 * scale, ((word >> 9) & 511) as f32 * scale, ((word >> 18) & 511) as f32 * scale]
}

/// Ten plants 12 m apart along x, a plant a few pixels wide at this distance, so none overlaps another.
fn row() -> Vec<(f64, f64)> {
    (0..10).map(|i| (10.0 + f64::from(i) * 12.0, 60.0)).collect()
}

#[test]
fn points_own_the_pixels_their_rectangles_hold_with_the_atlas_s_mean_colour() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, &row(), MEAN, 0);
    let owned: Vec<usize> = out.ids.iter().enumerate().filter(|(_, &id)| id != 0).map(|(i, _)| i).collect();
    // Ten rectangles about 3.6 pixels wide, covered by half: about 65 pixels in all.
    assert!((25..=130).contains(&owned.len()), "{} pixels owned", owned.len());
    for &i in &owned {
        let [r, g, b] = unpack_rgb9e5(out.pixels[i][0]);
        // The mean albedo, a plant's own tint of up to 10% either way.
        assert!((r / 0.2 - 1.0).abs() < 0.12 && (g / 0.4 - 1.0).abs() < 0.12 && (b / 0.1 - 1.0).abs() < 0.12, "{r} {g} {b}");
        assert!(out.depth[i] != 0, "an owned pixel has a depth");
    }
    // A pixel nobody owns packs nothing.
    let empty = out.ids.iter().position(|&id| id == 0).expect("most pixels are empty");
    assert_eq!(out.pixels[empty], [0; 4]);
    // The same frame, the same pixels; another frame samples other points of the rectangles.
    let again = run(&device, &queue, &row(), MEAN, 0);
    assert_eq!(out.ids, again.ids);
    let later = run(&device, &queue, &row(), MEAN, 1);
    assert_ne!(out.ids, later.ids, "a new frame draws new samples");
}

#[test]
fn the_nearest_of_two_plants_on_a_pixel_wins() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The same x, 80 m apart in depth, both in one 128 m cell and close enough to the eye at z 1500 (470 m and
    // 390 m) to be five to seven pixels wide: their half-covered rectangles share pixels. (At 1400 m they were
    // two pixels wide and the two random halves could miss each other, so the test proved nothing.) z 1110 is
    // nearer than z 1030.
    // Each plant listed alone has the same sample points as listed with the other (a point's seed is its
    // plant's index): where both own a pixel the nearer wins it, everywhere else the owner keeps it.
    // A plant owns a sparse random share of its rectangle a frame, so one frame's two shares can miss each other:
    // the invariant is checked on every frame until enough of them shared pixels.
    let places = [(60.0, 1030.0), (60.0, 1110.0)];
    let owned = |f: &Frame| f.ids.iter().filter(|&&id| id != 0).count();
    let mut shared = 0;
    let mut seen = (0, 0);
    for frame in 0..32 {
        let a = run_listed(&device, &queue, &places, &[MEAN], frame, Some(0));
        let b = run_listed(&device, &queue, &places, &[MEAN], frame, Some(1));
        let both = run(&device, &queue, &places, MEAN, frame);
        for i in 0..both.ids.len() {
            // Reversed depth: nearer is larger; 0 where nobody draws.
            assert_eq!(both.depth[i], a.depth[i].max(b.depth[i]), "frame {frame} pixel {i}: the nearest of the two plants owns it");
            assert_eq!(both.ids[i] != 0, a.ids[i] != 0 || b.ids[i] != 0, "frame {frame} pixel {i}: owned exactly where one plant draws");
            if a.ids[i] != 0 && b.ids[i] != 0 {
                shared += 1;
            }
        }
        seen = (seen.0 + owned(&a), seen.1 + owned(&b));
        if shared >= 4 {
            break;
        }
    }
    assert!(shared > 0, "the two plants share no pixel in 32 frames ({} and {} owned), the test says nothing", seen.0, seen.1);
}

#[test]
fn a_slot_with_no_mean_yet_draws_nothing() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, &row(), ImpostorMeanRow::default(), 0);
    assert!(out.ids.iter().all(|&id| id == 0));
    assert!(out.pixels.iter().all(|p| *p == [0; 4]));
}

#[test]
fn a_point_takes_the_look_of_the_views_facing_the_eye() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // A 2 x 2 upper-hemisphere grid. The eye is far along +z of every plant, level with them: the direction to it
    // maps to cell (1, 0), view row 1, whose sharpened weight is all but 1. That view is red and fully covered,
    // facing the eye; the others blue.
    let view = |albedo: [f32; 4], normal: [f32; 4]| ImpostorMeanRow { albedo, normal, surface: [0.5, 0.7, 0.0, 0.2], views: [0; 4] };
    let blue = view([0.0, 0.0, 0.5, 1.0], [0.0, 1.0, 0.0, 1.0]);
    let red = view([0.5, 0.0, 0.0, 1.0], [0.0, 0.0, 0.9, 0.5]);
    let slot = ImpostorMeanRow { views: [8, 2, 0, 0], ..MEAN };
    let out = run_listed(&device, &queue, &row(), &[slot, blue, red, blue, blue], 0, None);
    let owned: Vec<usize> = out.ids.iter().enumerate().filter(|(_, &id)| id != 0).map(|(i, _)| i).collect();
    // Covered all over now (the view's share is 1, the atlas's 0.5): about twice the pixels of the first test.
    assert!(owned.len() >= 60, "{} pixels owned", owned.len());
    for &i in &owned {
        let [r, g, b] = unpack_rgb9e5(out.pixels[i][0]);
        assert!(r > 0.4 && g < 0.01 && b < 0.05, "the eye's view: {r} {g} {b}");
        // The view's normal, unit, toward the eye.
        let xz = [(out.pixels[i][1] & 0xffff) as i16 as f32 / 32767.0, (out.pixels[i][1] >> 16) as i16 as f32 / 32767.0];
        let y = f32::from_bits(out.pixels[i][2]);
        assert!(xz[1] > 0.99 && y.abs() < 0.05 && xz[0].abs() < 0.05, "normal {xz:?} {y}");
        // Roughness, occlusion, spread, transmission.
        let look = out.pixels[i][3].to_le_bytes().map(|v| f32::from(v) / 255.0);
        assert!((look[0] - 0.7).abs() < 0.01 && (look[1] - 0.5).abs() < 0.01, "{look:?}");
        // Transmission is stored over its range (`IMPOSTOR_TRANSMISSION_SCALE`, 8), which the resolve restores.
        assert!((look[2] - 0.5).abs() < 0.01 && (look[3] - 0.2 / 8.0).abs() < 0.01, "{look:?}");
    }
}
