//! The far points' compute stages on a software adapter over a synthetic list the cull would have written:
//! which pixels a point owns, the look it carries (its atlas's thumbs: a texel of the view facing the eye), that
//! the nearest plant wins, that the same frame gives the same pixels, and that a slot with no thumbs draws nothing.
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

use glam::Vec3;
use helio_core::GpuCameraUniforms;
use helio_foliage_api::{
    PlacedInstance, StoredFoliage, StoredType, StoredTypeAtlas, StoredTypeGpu, StoredVisible,
    CLASS_FAR,
};
use helio_mesh_api::{
    ImpostorMeanRow, ImpostorReadyRow, ImpostorThumbTexel, IMPOSTOR_MAX_SLOTS,
    IMPOSTOR_THUMB_TEXELS,
};
use helio_pass_foliage_place::{
    points_layout, points_pipelines, record_points, StoredPointsBuffers, StoredPointsInputs,
    StoredPointsStages, StoredPointsUniforms,
};
mod common;
use common::{read, software_device, upload};
use std::sync::OnceLock;

const ATLAS: [u32; 4] = [1, 2, 3, 4];
const SLOT: u32 = 3;
const WIDTH: u32 = 960;
const HEIGHT: u32 = 540;
/// The mean surface of every view: spread, roughness, metallic, transmission.
const SURFACE: [f32; 4] = [0.6, 0.6, 0.0, 0.3];
/// The normal's octahedron map for up, and for +Z.
const UP: [u8; 2] = [128, 128];
const SOUTH: [u8; 2] = [128, 255];
/// A thumb texel of the plainest view: linear albedo (0.2, 0.4, 0.1), half covered, facing up, occlusion 0.8, at the
/// plant's middle.
const TEXEL: ImpostorThumbTexel = ImpostorThumbTexel {
    look: [114, 161, 81, 128],
    shape: [UP[0], UP[1], 204, 128],
};

/// What is published for the one atlas: its slot row's `views` words after the first (the grid, the mapping and the
/// radius, the frame's half extent), and its views' thumbs.
#[derive(Clone)]
struct Atlas {
    views: [u32; 3],
    thumbs: Vec<ImpostorThumbTexel>,
    /// The light its texels let through, packed (`impostor_light_through`; 0: the colour's).
    through: u32,
}

/// The first texel of a thumb's right or upper half.
const MIDDLE: u32 = IMPOSTOR_THUMB_TEXELS / 2;

/// Half a frame 3 m either way (two half floats), and an upper-hemisphere atlas of radius 3.
const HALF_3: u32 = 0x4200_4200;
const RADIUS_3: u32 = 0x4200_0000;

/// A 2 x 2 upper-hemisphere atlas over a sphere of 3 m, view `v`'s texel (column, row up) being `texel(v, x, y)`.
fn atlas(texel: impl Fn(u32, u32, u32) -> ImpostorThumbTexel) -> Atlas {
    let side = IMPOSTOR_THUMB_TEXELS;
    let thumbs = (0..4 * side * side)
        .map(|i| texel(i / (side * side), i % side, i / side % side))
        .collect();
    Atlas {
        views: [2, RADIUS_3, HALF_3],
        thumbs,
        through: 0,
    }
}

/// [`TEXEL`] all over every view.
fn plain() -> Atlas {
    atlas(|_, _, _| TEXEL)
}

/// [`TEXEL`] with the coverage `share`.
fn covered(share: u8) -> ImpostorThumbTexel {
    let [r, g, b, _] = TEXEL.look;
    ImpostorThumbTexel {
        look: [r, g, b, share],
        ..TEXEL
    }
}

struct Frame {
    depth: Vec<u32>,
    ids: Vec<u32>,
    pixels: Vec<[u32; 4]>,
}

/// Points at the (x, z) of `places`, all of type 0, seen from 1500 m away looking down -Z, with `atlas` published
/// for their type (or none) and `frame` the frame number.
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    places: &[(f64, f64)],
    atlas: Option<&Atlas>,
    frame: u32,
) -> Frame {
    run_listed(device, queue, places, atlas, frame, None)
}

/// [`run`] with the cull listing only the plant `only` of the layer (by its index in the layer's own order): a
/// point's seed is its plant's index, so that plant has the same sample points listed alone as with the others.
fn run_listed(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    places: &[(f64, f64)],
    atlas: Option<&Atlas>,
    frame: u32,
    only: Option<u32>,
) -> Frame {
    let layer = StoredFoliage::build(
        128.0,
        vec![StoredType {
            mesh: "a.mesh".into(),
            materials: String::new(),
            radius: 2.0,
            height: 6.0,
        }],
        places
            .iter()
            .map(|&(x, z)| PlacedInstance::upright(0, [x, 0.0, z], 0.0, 1.0)),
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
        .map(|&instance| StoredVisible {
            instance,
            cell: 0,
            layer: 0,
            kind_class: CLASS_FAR << 16,
        })
        .collect();
    let visible = upload(device, "visible", &plants);
    let counters = upload(device, "counters", &[0u32, 0, 0, 0, 0, 0, 0, m]);
    let instances = upload(device, "instances", &layer.instances);
    let cells = upload(device, "cells", &layer.cells);
    let types = upload(
        device,
        "types",
        &[StoredTypeGpu {
            radius: 2.0,
            height: 6.0,
            draw_ends: 0,
            flags: helio_mesh_api::INSTANCE_FLAG_NO_DECALS,
            sway: 1.0,
            options: 0,
        }],
    );
    let type_handles = upload(device, "type handles", &[[0u32, 1]]);
    let type_atlas = upload(device, "type atlas", &[StoredTypeAtlas { key: ATLAS }]);
    let key = ATLAS
        .iter()
        .rev()
        .fold(0u128, |all, &word| all << 32 | u128::from(word));
    let ready = upload(
        device,
        "ready",
        &[ImpostorReadyRow::new(key, SLOT), ImpostorReadyRow::PADDING],
    );
    // The slot rows, then the view rows and thumbs the atlas's slot names.
    let mut means = vec![ImpostorMeanRow::default(); IMPOSTOR_MAX_SLOTS as usize];
    let mut thumbs = vec![ImpostorThumbTexel::default()];
    if let Some(Atlas {
        views: [grid, mapping, half_extent],
        thumbs: held,
        through,
    }) = atlas
    {
        means[SLOT as usize].views = [IMPOSTOR_MAX_SLOTS, *grid, *mapping, *half_extent];
        means.extend((0..grid * grid).map(|_| ImpostorMeanRow {
            surface: SURFACE,
            views: [*through, 0, 0, 0],
            ..Default::default()
        }));
        thumbs = held.clone();
    }
    let means = upload(device, "means", &means);
    let thumbs = upload(device, "thumbs", &thumbs);

    let buffers = StoredPointsBuffers::new(device, WIDTH * HEIGHT);
    queue.write_buffer(
        &buffers.uniforms,
        0,
        bytemuck::bytes_of(&StoredPointsUniforms {
            screen: [WIDTH, HEIGHT],
            capacity: m,
            frame,
            origin: [0.0; 4],
        }),
    );
    static STAGES: OnceLock<(wgpu::BindGroupLayout, StoredPointsStages)> = OnceLock::new();
    let (layout, stages) = STAGES.get_or_init(|| {
        let layout = points_layout(device);
        let stages = points_pipelines(device, &layout);
        (layout, stages)
    });
    let group = buffers.bind_group(
        device,
        layout,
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
            thumbs: &thumbs,
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_points(
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        stages,
        &group,
        &buffers,
    );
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
    [
        (word & 511) as f32 * scale,
        ((word >> 9) & 511) as f32 * scale,
        ((word >> 18) & 511) as f32 * scale,
    ]
}

/// Ten plants 12 m apart along x, a plant a few pixels wide at this distance, so none overlaps another.
fn row() -> Vec<(f64, f64)> {
    (0..10)
        .map(|i| (10.0 + f64::from(i) * 12.0, 60.0))
        .collect()
}

#[test]
fn points_own_the_pixels_their_rectangles_hold_with_their_texel_s_colour() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, &row(), Some(&plain()), 0);
    let owned: Vec<usize> = out
        .ids
        .iter()
        .enumerate()
        .filter(|(_, &id)| id != 0)
        .map(|(i, _)| i)
        .collect();
    // Ten rectangles about 3.6 pixels wide, covered by half: about 65 pixels in all.
    assert!(
        (25..=130).contains(&owned.len()),
        "{} pixels owned",
        owned.len()
    );
    for &i in &owned {
        let [r, g, b] = unpack_rgb9e5(out.pixels[i][0]);
        assert_eq!(out.pixels[i][2] & 1, 1, "the plant's type takes no decals");
        // The texel's albedo, as an impostor of a plant with no tint seed.
        assert!(
            (r / 0.2 - 1.0).abs() < 0.02
                && (g / 0.4 - 1.0).abs() < 0.02
                && (b / 0.1 - 1.0).abs() < 0.02,
            "{r} {g} {b}"
        );
        assert!(out.depth[i] != 0, "an owned pixel has a depth");
    }
    // A pixel nobody owns packs nothing.
    let empty = out
        .ids
        .iter()
        .position(|&id| id == 0)
        .expect("most pixels are empty");
    assert_eq!(out.pixels[empty], [0; 4]);
    // The same frame, the same pixels; another frame samples other points of the rectangles.
    let again = run(&device, &queue, &row(), Some(&plain()), 0);
    assert_eq!(out.ids, again.ids);
    let later = run(&device, &queue, &row(), Some(&plain()), 1);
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
    let atlas = plain();
    let atlas = Some(&atlas);
    let owned = |f: &Frame| f.ids.iter().filter(|&&id| id != 0).count();
    let mut shared = 0;
    let mut seen = (0, 0);
    for frame in 0..32 {
        let a = run_listed(&device, &queue, &places, atlas, frame, Some(0));
        let b = run_listed(&device, &queue, &places, atlas, frame, Some(1));
        let both = run(&device, &queue, &places, atlas, frame);
        for i in 0..both.ids.len() {
            // Reversed depth: nearer is larger; 0 where nobody draws.
            assert_eq!(
                both.depth[i],
                a.depth[i].max(b.depth[i]),
                "frame {frame} pixel {i}: the nearest of the two plants owns it"
            );
            assert_eq!(
                both.ids[i] != 0,
                a.ids[i] != 0 || b.ids[i] != 0,
                "frame {frame} pixel {i}: owned exactly where one plant draws"
            );
            if a.ids[i] != 0 && b.ids[i] != 0 {
                shared += 1;
            }
        }
        seen = (seen.0 + owned(&a), seen.1 + owned(&b));
        if shared >= 4 {
            break;
        }
    }
    assert!(
        shared > 0,
        "the two plants share no pixel in 32 frames ({} and {} owned), the test says nothing",
        seen.0,
        seen.1
    );
}

#[test]
fn a_slot_with_no_thumbs_yet_draws_nothing() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = run(&device, &queue, &row(), None, 0);
    assert!(out.ids.iter().all(|&id| id == 0));
    assert!(out.pixels.iter().all(|p| *p == [0; 4]));
}

/// The pixels one plant owns over `frames` frames, 480 m from the eye (its 6 m are 8 pixels), as
/// (columns, rows) either side of its centre column and row.
fn shape(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    atlas: &Atlas,
    frames: u32,
) -> Vec<(i32, i32)> {
    (0..frames)
        .flat_map(|frame| {
            let out = run_listed(device, queue, &[(60.0, 1020.0)], Some(atlas), frame, None);
            #[expect(clippy::needless_collect, reason = "`out` ends with this closure")]
            let owned: Vec<_> = (0..out.ids.len() as i32)
                .filter(|&i| out.ids[i as usize] != 0)
                .collect();
            owned.into_iter().map(|i| {
                (
                    i % WIDTH as i32 - WIDTH as i32 / 2,
                    i / WIDTH as i32 - HEIGHT as i32 / 2,
                )
            })
        })
        .collect()
}

#[test]
fn a_point_has_the_size_of_its_frame_and_the_shape_of_its_views() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Covered all over: the 8 x 8 pixels of its square.
    let whole = shape(&device, &queue, &atlas(|_, _, _| covered(255)), 1);
    assert!(
        (49..=81).contains(&whole.len()),
        "{} pixels owned",
        whole.len()
    );
    let extent = |pixels: &[(i32, i32)]| {
        let span = |v: Vec<i32>| v.iter().max().unwrap() - v.iter().min().unwrap() + 1;
        (
            span(pixels.iter().map(|p| p.0).collect()),
            span(pixels.iter().map(|p| p.1).collect()),
        )
    };
    // A frame 2 m wide and 6 m high (halves 1 and 3): under 3 by 8 pixels.
    let narrow = Atlas {
        views: [2, RADIUS_3, 0x4200_3c00],
        ..atlas(|_, _, _| covered(255))
    };
    let (wide, high) = extent(&shape(&device, &queue, &narrow, 1));
    assert!(
        (2..=4).contains(&wide) && (7..=9).contains(&high),
        "{wide} x {high}"
    );
    // Foliage only in the upper half: the crown, above the plant's middle (rows go down the screen).
    let middle = |pixels: &[(i32, i32)]| {
        let n = pixels.len() as f32;
        (
            pixels.iter().map(|p| p.0 as f32).sum::<f32>() / n,
            pixels.iter().map(|p| p.1 as f32).sum::<f32>() / n,
        )
    };
    let whole = middle(&whole);
    let crown = middle(&shape(
        &device,
        &queue,
        &atlas(|_, _, y| covered(if y >= MIDDLE { 255 } else { 0 })),
        1,
    ));
    assert!(
        (1.0..=3.0).contains(&(whole.1 - crown.1)) && (crown.0 - whole.0).abs() < 0.5,
        "whole {whole:?}, crown {crown:?}"
    );
    // Only in the right half, as the eye sees the view.
    let right = middle(&shape(
        &device,
        &queue,
        &atlas(|_, x, _| covered(if x >= MIDDLE { 255 } else { 0 })),
        1,
    ));
    assert!(
        (1.0..=3.0).contains(&(right.0 - whole.0)) && (right.1 - whole.1).abs() < 0.5,
        "whole {whole:?}, right {right:?}"
    );
}

#[test]
fn a_point_s_pixels_settle_on_its_share() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Covered by a quarter: over 16 frames each pixel of the square is drawn about four times.
    let owned = shape(&device, &queue, &atlas(|_, _, _| covered(64)), 16);
    let mut counts = std::collections::HashMap::new();
    for p in owned {
        *counts.entry(p).or_insert(0u32) += 1;
    }
    assert!((49..=81).contains(&counts.len()), "{} pixels", counts.len());
    assert!(counts.values().all(|n| (2..=6).contains(n)), "{counts:?}");
}

#[test]
fn a_point_takes_the_look_of_the_views_facing_the_eye() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The eye is far along +z of every plant, level with them: the direction to it maps to cell (1, 0), view 1,
    // whose sharpened weight is all but 1. That view is red below and green above, facing the eye; the others blue.
    let texel = |look: [u8; 4], normal: [u8; 2]| ImpostorThumbTexel {
        look,
        shape: [normal[0], normal[1], 128, 128],
    };
    let atlas = atlas(|view, _, y| match (view, y) {
        (1, 0..MIDDLE) => texel([181, 0, 0, 255], SOUTH),
        (1, _) => texel([0, 181, 0, 255], SOUTH),
        _ => texel([0, 0, 181, 255], UP),
    });
    let out = run_listed(&device, &queue, &[(60.0, 1020.0)], Some(&atlas), 0, None);
    let owned: Vec<usize> = out
        .ids
        .iter()
        .enumerate()
        .filter(|(_, &id)| id != 0)
        .map(|(i, _)| i)
        .collect();
    assert!(
        (49..=81).contains(&owned.len()),
        "{} pixels owned",
        owned.len()
    );
    let (top, bottom) = (
        owned[0] / WIDTH as usize,
        owned[owned.len() - 1] / WIDTH as usize,
    );
    for &i in &owned {
        let [r, g, b] = unpack_rgb9e5(out.pixels[i][0]);
        assert_eq!(out.pixels[i][2] & 1, 1, "the plant's type takes no decals");
        assert!(
            b < 0.05 && r.max(g) > 0.4 && r.min(g) < 0.01,
            "the eye's view: {r} {g} {b}"
        );
        if i / WIDTH as usize == top {
            assert!(g > r, "the frame's top is the screen's");
        } else if i / WIDTH as usize == bottom {
            assert!(r > g, "the frame's foot is the screen's");
        }
        // The texel's normal, unit, toward the eye.
        let xz = [
            (out.pixels[i][1] & 0xffff) as i16 as f32 / 32767.0,
            (out.pixels[i][1] >> 16) as i16 as f32 / 32767.0,
        ];
        let y = f32::from_bits(out.pixels[i][2]);
        assert!(
            xz[1] > 0.99 && y.abs() < 0.05 && xz[0].abs() < 0.05,
            "normal {xz:?} {y}"
        );
        // The view's roughness, the texel's occlusion, the view's spread and transmission.
        let look = out.pixels[i][3].to_le_bytes().map(|v| f32::from(v) / 255.0);
        assert!(
            (look[0] - SURFACE[1]).abs() < 0.01 && (look[1] - 0.5).abs() < 0.01,
            "{look:?}"
        );
        // Transmission is stored over its range (`IMPOSTOR_TRANSMISSION_SCALE`, 8), which the resolve restores.
        assert!(
            (look[2] - SURFACE[0]).abs() < 0.01 && (look[3] - SURFACE[3] / 8.0).abs() < 0.01,
            "{look:?}"
        );
    }
}

/// A pixel of a plant whose leaves give the light through its own colour and direction holds both beside the normal,
/// as `points_resolve.wgsl` takes them out.
#[test]
fn a_point_carries_its_atlas_s_light_through() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Tint steps 127, 200, 30 and a directional share of 1.
    let through = 127 | 127 << 7 | 200 << 15 | 30 << 23;
    let own = Atlas { through, ..plain() };
    let out = run(&device, &queue, &row(), Some(&own), 0);
    let even = run(&device, &queue, &row(), Some(&plain()), 0);
    assert_eq!(out.ids, even.ids);
    let owned: Vec<usize> = (0..out.ids.len()).filter(|&i| out.ids[i] != 0).collect();
    assert!(!owned.is_empty());
    for i in owned {
        let (held, plain) = (out.pixels[i], even.pixels[i]);
        assert_eq!(
            [held[0], held[1], held[3]],
            [plain[0], plain[1], plain[3]],
            "all else is the same"
        );
        assert_eq!((held[2] & 3, plain[2] & 3), (3, 1), "marked, and no decals");
        let share = held[2] >> 3 & 31;
        assert_eq!(
            (held[2] >> 1 & 0x7fff_ff80) | share << 2 | share >> 3,
            through
        );
        assert_eq!(
            held[2] & 4 != 0,
            f32::from_bits(plain[2]) < 0.0,
            "the normal's sign"
        );
    }
}

#[test]
fn a_point_is_as_deep_as_its_texels() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The left half a radius (3 m) toward the eye, the right half as far behind the plant's middle.
    let atlas = atlas(|_, x, _| {
        let [u, v, occlusion, _] = TEXEL.shape;
        ImpostorThumbTexel {
            look: covered(255).look,
            shape: [u, v, occlusion, if x < MIDDLE { 255 } else { 0 }],
        }
    });
    let out = run_listed(&device, &queue, &[(60.0, 1020.0)], Some(&atlas), 0, None);
    // Infinite reversed depth: near / distance.
    let distances: Vec<f32> = out
        .depth
        .iter()
        .filter(|&&d| d != 0)
        .map(|&d| 0.1 / f32::from_bits(d))
        .collect();
    assert!(!distances.is_empty());
    let near = distances
        .iter()
        .filter(|d| (**d - 477.0).abs() < 0.3)
        .count();
    let far = distances
        .iter()
        .filter(|d| (**d - 483.0).abs() < 0.3)
        .count();
    assert_eq!(near + far, distances.len(), "{distances:?}");
    assert!(near >= 20 && far >= 20, "{near} near, {far} far");
}
