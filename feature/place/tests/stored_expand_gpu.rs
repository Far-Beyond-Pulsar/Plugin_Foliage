//! The expansion of stored plants into impostor instances, run on a software adapter over a
//! synthetic list the cull would have written: which plants are drawn, in which atlas slot and
//! depth band, as what rows, what is lost when the rows are not enough and what is thinned.
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

use helio_foliage_api::{
    depth_bin_of_distance, size_octave, PlacedInstance, StoredFoliage, StoredType, StoredTypeAtlas,
    StoredTypeGpu, StoredVisible, CLASS_FAR, CLASS_NEAR, DEPTH_BIN_SHIFT, SIZE_SHIFT,
    VISIBLE_CAPACITY,
};
use helio_mesh_api::{GpuInstanceData, ImpostorReadyRow, IMPOSTOR_MAX_SLOTS};
use helio_pass_foliage_place::{
    expand_layout, expand_pipelines, record_expand, work_bytes, StoredExpandBuffers,
    StoredExpandInputs, StoredExpandStages, OCTAVES, TAIL_WORD, WORK_HEADER_WORDS, W_LISTED,
    W_NO_ATLAS, W_OVERFLOW, W_THINNED,
};
mod common;
use common::{read, software_device, upload};
use std::sync::OnceLock;

const ATLAS_A: [u32; 4] = [1, 2, 3, 4];
const ATLAS_B: [u32; 4] = [9, 9, 9, 9];
const SLOT_A: u32 = 3;
/// Past the slots counted in workgroup memory (`FAST_SLOTS` of the shader).
const SLOT_FAR: u32 = 300;

struct Outcome {
    /// The work buffer.
    work: Vec<u32>,
    /// Four words an entry (a band's draw of a slot).
    args: Vec<u32>,
    instances: Vec<GpuInstanceData>,
    visible: Vec<u32>,
}

impl Outcome {
    /// The draw of `slot` in `band`.
    fn draw(&self, band: u32, slot: u32) -> &[u32] {
        let entry = (band * IMPOSTOR_MAX_SLOTS + slot) as usize;
        &self.args[entry * 4..entry * 4 + 4]
    }

    /// The share of an octave kept.
    fn share(&self, octave: u32) -> u32 {
        self.work[(TAIL_WORD + OCTAVES + octave) as usize]
    }
}

/// What a plant is listed as: far or near, in a depth bin (not a draw band: the expansion cuts the
/// bins into bands by what the frame holds), with a width in pixels.
fn listed(instance: u32, kind: u32, far: bool, bin: u32, pixels: f32) -> StoredVisible {
    let class = if far { CLASS_FAR } else { CLASS_NEAR };
    StoredVisible {
        instance,
        cell: 0,
        layer: 0,
        kind_class: kind | class << 16 | bin << DEPTH_BIN_SHIFT | size_octave(pixels) << SIZE_SHIFT,
    }
}

/// Type 0 (atlas resident at `SLOT_A`, or at `SLOT_FAR` with `far_slot`) and type 1 (no atlas), the
/// plants at `places` along the diagonal of one cell, the list `plants` over them.
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    places: &[(u16, f64)],
    plants: &[StoredVisible],
    capacity: u32,
    thin: bool,
    slot_of_a: u32,
) -> Outcome {
    run_px(
        device, queue, places, plants, capacity, thin, 0.0, slot_of_a,
    )
}

/// [`run`] with thinning by size under `thin_pixels` of width.
#[expect(clippy::too_many_arguments)]
fn run_px(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    places: &[(u16, f64)],
    plants: &[StoredVisible],
    capacity: u32,
    thin: bool,
    thin_pixels: f32,
    slot_of_a: u32,
) -> Outcome {
    run_full(
        device,
        queue,
        places,
        plants,
        capacity,
        thin,
        thin_pixels,
        slot_of_a,
        0,
    )
}

/// run_px with the far rectangle's split (far_split).
#[expect(clippy::too_many_arguments)]
fn run_full(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    places: &[(u16, f64)],
    plants: &[StoredVisible],
    capacity: u32,
    thin: bool,
    thin_pixels: f32,
    slot_of_a: u32,
    far_split: u32,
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
        places
            .iter()
            .map(|&(kind, at)| PlacedInstance::upright(kind, [at, 0.0, at], 0.0, 1.0)),
    );
    assert_eq!(layer.cells.len(), 1, "one cell");
    // The build sorts a cell's plants by type: the list names them in that order.
    let counters = [
        plants.len() as u32,
        0,
        1,
        1,
        plants.len() as u32,
        1,
        plants.len() as u32,
        0,
    ];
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
    let key = |words: [u32; 4]| {
        words
            .iter()
            .rev()
            .fold(0u128, |all, &word| all << 32 | u128::from(word))
    };
    let mut ready = vec![
        ImpostorReadyRow::new(key(ATLAS_A), slot_of_a),
        ImpostorReadyRow::new(key([5, 5, 5, 5]), 7),
    ];
    ready.sort_by_key(|row| {
        row.key
            .iter()
            .rev()
            .fold(0u128, |all, &word| all << 32 | u128::from(word))
    });
    ready.push(ImpostorReadyRow::PADDING);

    let visible = upload(device, "visible", plants);
    let counters = upload(device, "counters", &counters);
    let instances = upload(device, "instances", &layer.instances);
    let cells = upload(device, "cells", &layer.cells);
    let types = upload(device, "types", &types);
    let type_handles = upload(device, "type handles", &[[0u32, 2]]);
    let type_atlas = upload(
        device,
        "type atlas",
        &[
            StoredTypeAtlas { key: ATLAS_A },
            StoredTypeAtlas { key: ATLAS_B },
        ],
    );
    let ready = upload(device, "ready", &ready);

    let buffers = StoredExpandBuffers::new(device, capacity);
    queue.write_buffer(
        &buffers.uniforms,
        0,
        bytemuck::bytes_of(&helio_pass_foliage_place::StoredExpandUniforms {
            thin_pixels,
            far_split,
            ..buffers.uniforms_of(VISIBLE_CAPACITY, thin)
        }),
    );
    let expand = expand_of(device);
    let (layout, stages) = expand;
    let group = buffers.bind_group(
        device,
        layout,
        &StoredExpandInputs {
            visible: &visible,
            counters: &counters,
            instances: &instances,
            cells: &cells,
            types: &types,
            type_handles: &type_handles,
            type_atlas: &type_atlas,
            ready: &ready,
            wind: None,
        },
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    record_expand(
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        stages,
        &group,
        &buffers,
    );
    queue.submit([encoder.finish()]);

    let words = |bytes: Vec<u8>| bytemuck::pod_collect_to_vec::<u8, u32>(&bytes);
    Outcome {
        work: words(read(device, queue, &buffers.work, work_bytes())),
        args: words(read(
            device,
            queue,
            &buffers.args,
            16 * u64::from(helio_pass_foliage_place::MAX_ENTRIES),
        )),
        instances: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &buffers.instances,
            std::mem::size_of::<GpuInstanceData>() as u64 * u64::from(capacity),
        )),
        visible: words(read(
            device,
            queue,
            &buffers.visible,
            4 * u64::from(capacity),
        )),
    }
}

/// The expansion's layout and stages, compiled once.
fn expand_of(device: &wgpu::Device) -> &'static (wgpu::BindGroupLayout, StoredExpandStages) {
    static STAGES: OnceLock<(wgpu::BindGroupLayout, StoredExpandStages)> = OnceLock::new();
    STAGES.get_or_init(|| {
        let layout = expand_layout(device);
        let stages = expand_pipelines(device, &layout);
        (layout, stages)
    })
}

/// Three plants of type 0 (two far, one near only) and one of type 1 (far): one cell.
fn four(device: &wgpu::Device, queue: &wgpu::Queue, capacity: u32) -> Outcome {
    let places = [(0u16, 10.0), (0, 20.0), (0, 30.0), (1, 40.0)];
    let plants = [
        listed(0, 0, true, 0, 100.0),
        listed(1, 0, true, 0, 100.0),
        listed(2, 0, false, 0, 100.0),
        listed(3, 1, true, 0, 100.0),
    ];
    run(device, queue, &places, &plants, capacity, false, SLOT_A)
}

#[test]
fn far_plants_with_a_resident_atlas_become_instances_of_their_slot() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = four(&device, &queue, 64);
    // Two plants of type 0 are far: one draw of the proxy box with two instances from row 0. The
    // three far plants share one depth bin, whose middle (1.5 of 3) falls in band 4 of the 8.
    assert_eq!(out.draw(4, SLOT_A), [36, 2, 0, 0]);
    assert_eq!(out.draw(4, 0), [36, 0, 0, 0]);
    assert_eq!(out.draw(4, 7), [36, 0, 0, 2]);
    assert_eq!(out.work[W_LISTED as usize], 2);
    // The far plant of type 1 has no atlas, the near-only plant is not this pass's.
    assert_eq!(out.work[W_NO_ATLAS as usize], 1);
    assert_eq!(out.work[W_OVERFLOW as usize], 0);
    assert_eq!(out.work[W_THINNED as usize], 0);

    let mut places: Vec<f32> = Vec::new();
    for row in 0..2 {
        let instance = &out.instances[row];
        assert_eq!(out.visible[row], row as u32);
        // Listed far only: nothing else draws the plant, so the switch's dissolve band takes no pixel of it.
        let alone = helio_mesh_api::INSTANCE_FLAG_IMPOSTOR_ALONE;
        let of_the_type = helio_mesh_api::INSTANCE_FLAG_NO_DECALS;
        assert_eq!(
            instance.flags,
            65536 | 128 | 2 | alone | of_the_type,
            "impostor, ready, receives shadows, space 0"
        );
        assert_eq!(instance.object_row, row as u32);
        // The base at the plant's place; the bounds the cull's sphere: reach 3 m (half the
        // height), centred half the height up.
        assert!((instance.model[13]).abs() < 1e-3);
        assert!((instance.bounds[1] - 3.0).abs() < 1e-3 && (instance.bounds[3] - 3.0).abs() < 1e-3);
        assert_eq!(instance.model, instance.prev_model);
        // Unit scale and no turn: the model is the identity and so is its normal matrix.
        for (word, expected) in [(0, 1.0), (5, 1.0), (10, 1.0), (15, 1.0)] {
            assert!(
                (instance.model[word] - expected).abs() < 1e-3,
                "model[{word}]"
            );
        }
        assert!([0, 5, 10]
            .iter()
            .all(|&word| (instance.normal_mat[word] - 1.0).abs() < 1e-3));
        places.push(instance.model[12]);
    }
    places.sort_by(f32::total_cmp);
    assert!(
        (places[0] - 10.0).abs() < 0.01 && (places[1] - 20.0).abs() < 0.01,
        "{places:?}"
    );
}

#[test]
fn rows_past_the_capacity_are_counted_and_not_drawn() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let out = four(&device, &queue, 1);
    assert_eq!(
        out.draw(4, SLOT_A)[1],
        1,
        "the draw takes the room that was"
    );
    assert_eq!(out.work[W_LISTED as usize], 1);
    assert_eq!(out.work[W_OVERFLOW as usize], 1);
}

/// Far plants of type 0 listed in the given (depth bin, pixels), in a cell, one plant each.
fn many(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bands: &[(u32, f32)],
    capacity: u32,
    thin: bool,
    slot: u32,
) -> Outcome {
    let places: Vec<(u16, f64)> = (0..bands.len())
        .map(|i| (0u16, 1.0 + i as f64 * (120.0 / bands.len() as f64)))
        .collect();
    let plants: Vec<StoredVisible> = bands
        .iter()
        .enumerate()
        .map(|(i, &(bin, pixels))| listed(i as u32, 0, true, bin, pixels))
        .collect();
    run(device, queue, &places, &plants, capacity, thin, slot)
}

#[test]
fn the_bands_are_drawn_nearest_first_and_each_keeps_its_plants() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // 200 plants (several workgroups): 50 each in depth bins 0, 10, 30 and 63. The frame cuts the
    // far plants into 8 bands of 25 each, a bin going to the band its middle falls in: bands 1, 3, 5
    // and 7 (the middles are plants 25, 75, 125 and 175).
    let bands: Vec<(u32, f32)> = (0..200)
        .map(|i| ([0u32, 10, 30, 63][i % 4], 40.0))
        .collect();
    let out = many(&device, &queue, &bands, 1000, false, SLOT_A);
    assert_eq!(out.draw(1, SLOT_A), [36, 50, 0, 0]);
    assert_eq!(out.draw(3, SLOT_A), [36, 50, 0, 50]);
    assert_eq!(out.draw(5, SLOT_A), [36, 50, 0, 100]);
    assert_eq!(out.draw(7, SLOT_A), [36, 50, 0, 150]);
    assert_eq!(out.draw(0, SLOT_A)[1], 0);
    assert_eq!(out.draw(2, SLOT_A)[1], 0);
    assert_eq!(out.work[W_LISTED as usize], 200);
    // Every row was written once: the 200 places are all there.
    let mut places: Vec<i32> = out.instances[..200]
        .iter()
        .map(|row| (row.model[12] * 10.0).round() as i32)
        .collect();
    places.sort_unstable();
    places.dedup();
    assert_eq!(places.len(), 200);
    // Within a run, the rows belong to its band's plants: the plants of the nearest bin are every fourth.
    let first_band: Vec<f32> = out.instances[..50]
        .iter()
        .map(|row| row.model[12])
        .collect();
    for place in first_band {
        let index = ((place - 1.0) / (120.0 / 200.0)).round() as usize;
        assert_eq!(index % 4, 0, "{place}");
    }
}

#[test]
fn past_the_far_distance_the_bands_draw_rectangles_and_the_near_ones_keep_boxes() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The same 200 plants (bins 0, 10, 30, 63; 50 each). With 8 bands and a far distance of 192 m the
    // bins under 24 are cut into 2 bands of boxes, the others into the 6 bands of rectangles.
    let split = helio_pass_foliage_place::far_split(8, 192.0);
    assert_eq!(split, 2 | 24 << 8);
    let bands: Vec<(u32, f32)> = (0..200)
        .map(|i| ([0u32, 10, 30, 63][i % 4], 40.0))
        .collect();
    let places: Vec<(u16, f64)> = (0..200).map(|i| (0u16, 1.0 + i as f64 * 0.6)).collect();
    let plants: Vec<StoredVisible> = bands
        .iter()
        .enumerate()
        .map(|(i, &(bin, pixels))| listed(i as u32, 0, true, bin, pixels))
        .collect();
    let out = run_full(
        &device, &queue, &places, &plants, 1000, false, 0.0, SLOT_A, split,
    );
    // Near bins: bin 0's middle is plant 25 of 100 (band 0), bin 10's is 75 (band 1).
    assert_eq!(out.draw(0, SLOT_A), [36, 50, 0, 0]);
    assert_eq!(out.draw(1, SLOT_A), [36, 50, 0, 50]);
    // Far bins: bin 30's middle is 25 of 100 over 6 bands from band 2 (band 3), bin 63's is 75 (band 6).
    assert_eq!(out.draw(3, SLOT_A), [6, 50, 0, 100]);
    assert_eq!(out.draw(6, SLOT_A), [6, 50, 0, 150]);
    // An empty far band holds a rectangle's vertex count too.
    assert_eq!(out.draw(2, SLOT_A)[0], 6);
    assert_eq!(out.draw(7, SLOT_A)[0], 6);
    assert_eq!(out.work[W_LISTED as usize], 200);
}

#[test]
fn the_far_split_needs_two_bands_a_distance_and_a_bin_to_cut_at() {
    use helio_pass_foliage_place::{far_split, near_bands_of};
    assert_eq!(far_split(8, 192.0), 2 | 24 << 8);
    assert_eq!(far_split(2, 192.0), 1 | 24 << 8);
    assert_eq!(far_split(1, 192.0), 0);
    assert_eq!(far_split(8, 0.0), 0);
    assert_eq!(far_split(8, 1.0e9), 0);
    assert_eq!(near_bands_of(8, 0), 8);
    assert_eq!(near_bands_of(8, far_split(8, 192.0)), 2);
    // The first far bin starts beyond the distance: a plant 192 m away is in a box bin.
    assert!(helio_foliage_api::depth_bin_of_distance(192.0) < 24);
    assert!(helio_foliage_api::depth_bin_of_distance(195.0) >= 24);
}

#[test]
fn when_the_rows_run_out_the_farthest_band_loses_plants_never_a_slot_of_the_nearest() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // 120 plants in depth bin 0 and 120 in bin 6 (bands 2 and 6 of the frame), room for 150.
    let bands: Vec<(u32, f32)> = (0..240)
        .map(|i| (if i % 2 == 0 { 0 } else { 6 }, 30.0))
        .collect();
    let out = many(&device, &queue, &bands, 150, false, SLOT_A);
    assert_eq!(out.draw(2, SLOT_A)[1], 120, "the near band is whole");
    assert_eq!(
        out.draw(6, SLOT_A),
        [36, 30, 0, 120],
        "the far band has what is left"
    );
    assert_eq!(out.work[W_LISTED as usize], 150);
    assert_eq!(out.work[W_OVERFLOW as usize], 90);
    assert_eq!(out.work[W_THINNED as usize], 0);
}

#[test]
fn a_slot_counted_past_the_workgroup_table_is_drawn_as_well() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let bands: Vec<(u32, f32)> = (0..130).map(|i| (i as u32 % 2, 30.0)).collect();
    let out = many(&device, &queue, &bands, 500, false, SLOT_FAR);
    assert_eq!(out.draw(2, SLOT_FAR), [36, 65, 0, 0]);
    assert_eq!(out.draw(6, SLOT_FAR), [36, 65, 0, 65]);
    assert_eq!(out.work[W_LISTED as usize], 130);
}

#[test]
fn thinning_drops_the_smallest_by_a_stable_rank_and_enlarges_the_rest() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // 400 plants a few pixels wide and 100 a few hundred, room for 400.
    let mut bands: Vec<(u32, f32)> = (0..400).map(|_| (5, 3.0)).collect();
    bands.extend((0..100).map(|_| (1, 300.0)));
    let small = size_octave(3.0);
    let large = size_octave(300.0);
    let first = many(&device, &queue, &bands, 400, true, SLOT_A);
    let again = many(&device, &queue, &bands, 400, true, SLOT_A);
    // The big plants all stay at their size; the small give up exactly what the rows lack (100),
    // none keeping less than a quarter.
    assert_eq!(first.share(large), 65536);
    assert!(first.share(small) < 65536 && first.share(small) >= 65536 / 4);
    // The hash decides which, so the count is near the 100 the rows lack, not exactly it; every plant
    // is drawn, thinned or lost.
    let thinned = first.work[W_THINNED as usize];
    assert!((60..=140).contains(&thinned), "{thinned} thinned");
    assert!(first.work[W_LISTED as usize] <= 400);
    assert_eq!(
        first.work[W_LISTED as usize] + thinned + first.work[W_OVERFLOW as usize],
        500
    );
    assert_eq!(first.draw(0, SLOT_A)[1], 100);
    // Survivors are as wide as their share asks: one over the root of the share.
    let boost = 1.0 / (first.share(small) as f32 / 65536.0).sqrt();
    let band5 = first.draw(4, SLOT_A);
    let from = band5[3] as usize;
    for row in &first.instances[from..from + band5[1] as usize] {
        assert!(
            (row.model[0] - boost).abs() < 0.01,
            "{} against {boost}",
            row.model[0]
        );
        assert!(
            (row.bounds[3] - 3.0 * boost).abs() < 0.05,
            "the sphere is the enlarged one"
        );
    }
    // The same plants every frame, whichever workgroup got them.
    let mut a: Vec<i32> = first.instances[from..from + band5[1] as usize]
        .iter()
        .map(|r| (r.model[12] * 100.0) as i32)
        .collect();
    let band5 = again.draw(4, SLOT_A);
    let mut b: Vec<i32> = again.instances[band5[3] as usize..(band5[3] + band5[1]) as usize]
        .iter()
        .map(|r| (r.model[12] * 100.0) as i32)
        .collect();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
}

#[test]
fn without_thinning_nothing_is_thinned_and_no_plant_is_enlarged() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let mut bands: Vec<(u32, f32)> = (0..400).map(|_| (5, 3.0)).collect();
    bands.extend((0..100).map(|_| (1, 300.0)));
    let out = many(&device, &queue, &bands, 400, false, SLOT_A);
    assert_eq!(out.work[W_THINNED as usize], 0);
    assert_eq!(out.share(size_octave(3.0)), 65536);
    // The near band has its 100; the far has the 300 that fit, and 100 are lost.
    assert_eq!(out.draw(0, SLOT_A)[1], 100);
    assert_eq!(out.draw(4, SLOT_A)[1], 300);
    assert_eq!(out.work[W_OVERFLOW as usize], 100);
    for row in &out.instances[..400] {
        assert!((row.model[0] - 1.0).abs() < 1e-3);
    }
}

#[test]
fn the_depth_bin_of_a_distance_has_the_cull_s_edges() {
    // Bin 0 ends at 8 m; each bin after it is a fifth of an octave deeper.
    assert_eq!(depth_bin_of_distance(5.0), 0);
    assert_eq!(depth_bin_of_distance(8.0), 1);
    assert_eq!(depth_bin_of_distance(10.0), 2);
    assert_eq!(depth_bin_of_distance(1000.0), 35);
    assert_eq!(depth_bin_of_distance(5000.0), 47);
    // Past the last bin they all count in it.
    assert_eq!(depth_bin_of_distance(1.0e6), 63);
    assert_eq!(WORK_HEADER_WORDS, 8);
}

/// 2000 plants of 3 px and 200 of 300 px as the cull lists them under thinning by size (it has already dropped
/// what it drops: here, all are listed), room for all.
fn sized(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    thin_pixels: f32,
    capacity: u32,
    thin: bool,
) -> Outcome {
    let mut bands: Vec<(u32, f32)> = (0..2000).map(|_| (5, 3.0)).collect();
    bands.extend((0..200).map(|_| (1, 300.0)));
    let places: Vec<(u16, f64)> = (0..bands.len())
        .map(|i| (0u16, 1.0 + i as f64 * (120.0 / bands.len() as f64)))
        .collect();
    let plants: Vec<StoredVisible> = bands
        .iter()
        .enumerate()
        .map(|(i, &(bin, pixels))| listed(i as u32, 0, true, bin, pixels))
        .collect();
    run_px(
        device,
        queue,
        &places,
        &plants,
        capacity,
        thin,
        thin_pixels,
        SLOT_A,
    )
}

#[test]
fn the_expansion_widens_the_survivors_of_the_cull_s_thinning_by_the_share_it_used() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The cull decides what is kept (`stored_cull_expand_gpu`); the expansion draws every listed plant and
    // widens the far ones by the inverse root of their octave's share: the middle of the octave of 3 px is
    // 2.83 px, so under 6 px a share of 0.222 and a boost of 2.12. Plants over the width are not touched.
    let out = sized(&device, &queue, 6.0, 4096, false);
    assert_eq!(out.work[W_OVERFLOW as usize], 0);
    assert_eq!(
        out.work[W_THINNED as usize], 0,
        "the expansion thins nothing by size"
    );
    assert_eq!(out.work[W_LISTED as usize], 2200);
    let small = out.draw(4, SLOT_A);
    let from = small[3] as usize;
    for row in &out.instances[from..from + small[1] as usize] {
        assert!((row.model[0] - 2.12).abs() < 0.02, "boost {}", row.model[0]);
    }
    let large = out.draw(0, SLOT_A);
    for row in &out.instances[large[3] as usize..(large[3] + large[1]) as usize] {
        assert!(
            (row.model[0] - 1.0).abs() < 1e-3,
            "plants over the width keep their size"
        );
    }
    // Off: no plant is widened.
    let off = sized(&device, &queue, 0.0, 4096, false);
    let small = off.draw(4, SLOT_A);
    for row in &off.instances[small[3] as usize..(small[3] + small[1]) as usize] {
        assert!((row.model[0] - 1.0).abs() < 1e-3);
    }
    // With the rows short as well the row budget thins on top and widens by both shares.
    let short = sized(&device, &queue, 6.0, 600, true);
    assert!(short.work[W_LISTED as usize] <= 600);
    assert!(
        short.share(size_octave(3.0)) < 65536,
        "the row policy thins the small octave"
    );
}
