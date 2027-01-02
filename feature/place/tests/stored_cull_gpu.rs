//! The stored foliage cull on a software adapter, over a synthetic layer in front of a synthetic camera.
//!
//! Near and far: a layer that did not ask for virtual geometry lists a near plant for the classic
//! drawer, one that did lists it for virtual geometry only where its type's geometry is resident; the
//! near plants are listed again on their own (`STORED_NEAR_LIST`); the cell stage is sized by the
//! layer's cells.
//!
//! Depth, in two passes: the first half sets aside the cells and far plants the last frame's depth
//! hides, and the second half lists those this frame's depth does not hide. A plant is left out only
//! when both hide it; near plants are never set aside; what the late list has no room for is listed by
//! the first half.
//!
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

mod common;

use common::{read, software_device, upload};
use helio_foliage_api::{
    pack_draw_ends, plant_draw_end, PlacedInstance, StoredCounters, StoredFoliage, StoredType,
    StoredTypeAtlas, StoredTypeGeometry, StoredTypeGpu, StoredVisible, CLASS_FAR, CLASS_NEAR,
    LAYER_KEEP_CLASSIC, LAYER_VIRTUAL_GEOMETRY, STORED_NEAR_LIST_COUNT_WORD,
    STORED_NEAR_LIST_HEADER_WORDS, STORED_NEAR_LIST_OVERFLOW_WORD,
};
use helio_mesh_api::{
    owned_geometry_key, ImpostorReadyRow, OwnedComposedRow, OwnedGeometryRow, IMPOSTOR_MAX_SLOTS,
    OWNED_GEOMETRY_NOT_READY,
};
use helio_pass_foliage_place::{
    cull_layout, cull_pipelines, StoredCullStages, StoredCullUniforms, CELL_CAPACITY,
};
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

/// Entries the test's visible list holds.
const LIST: u32 = 1024;
/// The camera's near plane, metres.
const NEAR: f32 = 0.1;
/// The side of the test's depth pyramid, pixels (the view is square).
const SCREEN: u32 = 256;

/// What a layer asks and what the meshes have resident, and what the cull is run with.
#[derive(Clone, Copy)]
struct Setup {
    /// The layer's flag word.
    flags: u32,
    /// Whether type 0's and type 1's geometry rows are resident.
    resident: [bool; 2],
    /// `ImpostorSwitch::pixels`: 0 draws geometry at every distance.
    switch_pixels: f32,
    /// Placements of type 0's and type 1's plants (0: not a Clade), each of one cluster at its coarsest.
    placements: [u32; 2],
    /// The Clade budget in clusters (0: no Clade is drawn; the budget itself: `stored_clade_budget_gpu.rs`).
    clade_budget: u32,
    /// Frames culled; the classes are the last one's.
    frames: u32,
    /// The virtual-geometry run's pipelines are still compiling (`StoredCullUniforms::origin` w).
    vg_compiling: bool,
    /// Metres the four plants stand farther along x and z (0: round the eye, in its cell).
    offset: f32,
    /// The handover size of the far points, pixels (0: none).
    point_pixels: f32,
    /// The last frame's depth: a wall across the whole view this many metres from the eye. `None`: the
    /// first half culls by the view alone.
    last_wall: Option<f32>,
    /// The second half: `None` it is not run, `Some(None)` this frame's depth is empty,
    /// `Some(Some(d))` a wall `d` metres from the eye.
    late: Option<Option<f32>>,
    /// Plants the late list holds.
    late_plants: u32,
    /// Whether type 0's and type 1's impostor atlases are resident, with plants that have none filled in
    /// (`foliage.fill_missing_stand_ins`); `None`: the setting is off.
    atlases: Option<[bool; 2]>,
    /// Where type 0's and type 1's plants stop being drawn (`pack_draw_ends`).
    draw_ends: [u32; 2],
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            flags: 0,
            resident: [true, true],
            switch_pixels: 0.0,
            placements: [0, 0],
            clade_budget: 0,
            frames: 1,
            vg_compiling: false,
            offset: 0.0,
            point_pixels: 0.0,
            last_wall: None,
            late: None,
            late_plants: StoredCullStages::LATE_PLANT_CAPACITY,
            atlases: None,
            draw_ends: [0; 2],
        }
    }
}

/// What a run listed.
struct Outcome {
    /// The class of each plant listed from the front, by its index in the file, sorted.
    classes: Vec<(u32, u32)>,
    /// The entries listed from the front, sorted.
    entries: Vec<(u32, u32)>,
    /// The far points listed from the end: (plant, `kind_class`), sorted.
    points: Vec<(u32, u32)>,
    counters: StoredCounters,
    /// The counters after the first half, before the second.
    first: StoredCounters,
    /// The near list's header, and the plant each of its entries names, sorted.
    near_header: Vec<u32>,
    near: Vec<u32>,
    /// The stages' words.
    work: Vec<u32>,
}

impl Outcome {
    fn word(&self, word: u32) -> u32 {
        self.work[word as usize]
    }
}

/// A depth pyramid of a wall across the whole view `distance` metres from the eye (reversed depth, no
/// far plane: `near / distance`), or of nothing drawn (the farthest depth).
fn wall(device: &wgpu::Device, queue: &wgpu::Queue, distance: Option<f32>) -> wgpu::TextureView {
    let mips = SCREEN.trailing_zeros() + 1;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth pyramid"),
        size: wgpu::Extent3d {
            width: SCREEN,
            height: SCREEN,
            depth_or_array_layers: 1,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth = distance.map_or(0.0, |metres| NEAR / metres);
    for mip in 0..mips {
        let side = SCREEN >> mip;
        let texels = vec![depth; (side * side) as usize];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * 4),
                rows_per_image: Some(side),
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
    }
    texture.create_view(&Default::default())
}

/// Four plants on the view's axis, 14, 28, 42 and 57 metres from the eye plus `offset` along x and z:
/// three of type 0 (2 m wide, 6 m tall), the farthest of type 1 (1 m, 3 m).
fn cull(device: &wgpu::Device, queue: &wgpu::Queue, setup: &Setup) -> Outcome {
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
            PlacedInstance::upright(
                kind,
                [
                    f64::from(at + setup.offset),
                    0.0,
                    f64::from(at + setup.offset),
                ],
                0.0,
                1.0,
            )
        }),
    );
    let eye = glam::Vec3::new(0.0, 2.0, 0.0);
    let view = glam::camera::rh::view::look_to_mat4(
        eye,
        glam::Vec3::new(1.0, 0.0, 1.0).normalize(),
        glam::Vec3::Y,
    );
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.5, 1.0, NEAR);
    // The camera did not move: the last frame's view-projection is this frame's.
    let camera =
        helio_core::GpuCameraUniforms::new(view, proj, eye, NEAR, 1000.0, 0, [0.0; 2], proj * view);
    let cameras = [camera, camera];

    let uniforms = StoredCullUniforms {
        layer_count: 1,
        screen_width: SCREEN,
        screen_height: SCREEN,
        hiz_mip_count: SCREEN.trailing_zeros() + 1,
        hiz_valid: u32::from(setup.last_wall.is_some()),
        visible_capacity: LIST,
        cell_capacity: CELL_CAPACITY,
        sway_lean: 0.0,
        origin: [0.0, 0.0, 0.0, if setup.vg_compiling { 1.0 } else { 0.0 }],
        points: [setup.point_pixels, 0.25, 0.0, setup.clade_budget as f32],
        clade_eye: [
            eye.x,
            eye.y,
            eye.z,
            helio_pass_foliage_place::PROXY_MAX_ERROR_PIXELS,
        ],
        stand_in_slots: if setup.atlases.is_some() {
            IMPOSTOR_MAX_SLOTS
        } else {
            0
        },
        _pad: [0; 3],
        view_height: SCREEN as f32,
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
                OwnedGeometryRow::new(
                    key(mesh),
                    if resident {
                        3
                    } else {
                        OWNED_GEOMETRY_NOT_READY
                    },
                    0,
                    1,
                    1.0,
                ),
                OwnedComposedRow {
                    placement_count: placements,
                    placement_clusters: placements,
                    ..Default::default()
                },
            )
        })
        .collect();
    owned.sort_by_key(|(row, _)| {
        row.key
            .iter()
            .rev()
            .fold(0u128, |all, &w| all << 32 | u128::from(w))
    });
    owned.push((OwnedGeometryRow::PADDING, OwnedComposedRow::default()));
    let (owned, composed): (Vec<_>, Vec<_>) = owned.into_iter().unzip();

    let uniform = |label: &str, uniforms: StoredCullUniforms| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let first_uniforms = uniform("uniforms", uniforms);
    // The second half's: the same, culling by its own depth.
    let late_uniforms = uniform(
        "late uniforms",
        StoredCullUniforms {
            hiz_valid: 1,
            ..uniforms
        },
    );
    let cameras_buffer = upload(device, "cameras", &cameras);
    // The one layer is row 0: the list is its count, then the row.
    let layer_rows = upload(device, "layer rows", &[1u32, 0, 0, 0]);
    let instances = upload(device, "instances", &layer.instances);
    let instance_handles = upload(
        device,
        "instance handles",
        &[[0u32, layer.instances.len() as u32]],
    );
    let cells = upload(device, "cells", &layer.cells);
    let cell_handles = upload(device, "cell handles", &[[0u32, layer.cells.len() as u32]]);
    let types = upload(
        device,
        "types",
        &[
            StoredTypeGpu {
                radius: 2.0,
                height: 6.0,
                draw_ends: setup.draw_ends[0],
                flags: 0,
                sway: 1.0,
                options: 0,
            },
            StoredTypeGpu {
                radius: 1.0,
                height: 3.0,
                draw_ends: setup.draw_ends[1],
                flags: 0,
                sway: 1.0,
                options: 0,
            },
        ],
    );
    let type_handles = upload(device, "type handles", &[[0u32, 2]]);
    let layer_flags = upload(device, "layer flags", &[setup.flags]);
    let layer_flag_handles = upload(device, "layer flag handles", &[[0u32, 1]]);
    let type_geometry = upload(
        device,
        "type geometry",
        &[
            StoredTypeGeometry::new(key("a.mesh")),
            StoredTypeGeometry::new(key("b.mesh")),
        ],
    );
    let owned = upload(device, "owned geometry", &owned);
    let composed = upload(device, "owned composed", &composed);

    let buffers = StoredCullStages::buffers(
        device,
        LIST,
        StoredCullStages::LATE_CELL_CAPACITY,
        setup.late_plants,
    );
    static STAGES: OnceLock<(wgpu::BindGroupLayout, StoredCullStages)> = OnceLock::new();
    let (layout, stages) = STAGES.get_or_init(|| {
        let layout = cull_layout(device);
        let stages = cull_pipelines(device, &layout);
        (layout, stages)
    });
    // Every type has an atlas key; only the resident ones are in the meshes' table.
    let atlas_key = |kind: u128| 100 + kind;
    let type_atlas = upload(
        device,
        "type atlas",
        &[0, 1].map(|kind| StoredTypeAtlas::of(Some(atlas_key(kind)))),
    );
    let held = setup.atlases.unwrap_or([true, true]);
    let mut ready: Vec<ImpostorReadyRow> = [0u32, 1]
        .into_iter()
        .filter(|&kind| held[kind as usize])
        .map(|kind| ImpostorReadyRow::new(atlas_key(kind.into()), kind))
        .collect();
    ready.push(ImpostorReadyRow::PADDING);
    let ready = upload(device, "ready", &ready);
    let pools = [
        &cameras_buffer,
        &instances,
        &instance_handles,
        &cells,
        &cell_handles,
        &types,
        &type_handles,
        &layer_flags,
        &layer_flag_handles,
        &type_geometry,
        &owned,
        &layer_rows,
        &composed,
        &type_atlas,
        &ready,
    ];
    let last_depth = wall(device, queue, setup.last_wall);
    let group = buffers.bind_group(device, layout, &first_uniforms, &last_depth, &pools);
    for _ in 0..setup.frames.max(1) {
        let mut encoder = device.create_command_encoder(&Default::default());
        stages.record(
            &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
            &group,
            &buffers,
            true,
        );
        queue.submit([encoder.finish()]);
    }
    let counters_now = || -> StoredCounters {
        bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.counters, 32))[0]
    };
    let first = counters_now();
    if let Some(depth) = setup.late {
        let depth = wall(device, queue, depth);
        let group = buffers.bind_group(device, layout, &late_uniforms, &depth, &pools);
        let mut encoder = device.create_command_encoder(&Default::default());
        stages.record_late(
            &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
            &group,
            &buffers,
        );
        queue.submit([encoder.finish()]);
    }

    let counters = counters_now();
    let listed: Vec<StoredVisible> =
        bytemuck::pod_collect_to_vec(&read(device, queue, &buffers.visible, 16 * u64::from(LIST)));
    let front = &listed[..counters.visible as usize];
    let mut classes: Vec<(u32, u32)> = front
        .iter()
        .map(|plant| (plant.instance, plant.class()))
        .collect();
    classes.sort();
    let mut entries: Vec<(u32, u32)> = front
        .iter()
        .map(|plant| (plant.instance, plant.kind_class))
        .collect();
    entries.sort();
    let mut points: Vec<(u32, u32)> = listed[(LIST - counters.points) as usize..]
        .iter()
        .map(|plant| (plant.instance, plant.kind_class))
        .collect();
    points.sort();
    let near_words: Vec<u32> = bytemuck::pod_collect_to_vec(&read(
        device,
        queue,
        &buffers.near_list,
        4 * u64::from(STORED_NEAR_LIST_HEADER_WORDS + LIST),
    ));
    let (near_header, near_entries) = near_words.split_at(STORED_NEAR_LIST_HEADER_WORDS as usize);
    let mut near: Vec<u32> = near_entries
        [..near_header[STORED_NEAR_LIST_COUNT_WORD as usize] as usize]
        .iter()
        .map(|&at| listed[at as usize].instance)
        .collect();
    near.sort();
    Outcome {
        classes,
        entries,
        points,
        counters,
        first,
        near_header: near_header.to_vec(),
        near,
        work: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &buffers.work,
            4 * u64::from(StoredCullStages::WORK_WORDS),
        )),
    }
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
    let out = cull(&device, &queue, &Setup::default());
    assert_eq!(
        out.classes.len(),
        4,
        "every plant is in view: {:?}",
        out.classes
    );
    assert!(
        out.classes.iter().all(|&(_, class)| class == CLASS_NEAR),
        "{:?}",
        out.classes
    );
    assert_eq!((out.counters.near, out.counters.far), (4, 0));
}

/// A plant past its kind's draw distance is in no list, whatever would have drawn it, and is counted.
#[test]
fn a_plant_past_its_kinds_draw_distance_is_not_listed() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let plants = |out: &Outcome| {
        out.classes
            .iter()
            .map(|&(plant, _)| plant)
            .collect::<Vec<_>>()
    };
    // Type 0's plants have their middles 14.2, 28.3 and 42.4 m from the eye, type 1's is not limited.
    let ends = [pack_draw_ends(35.0, 35.0), 0];
    for setup in [
        Setup::default(),
        Setup {
            switch_pixels: 10_000.0,
            ..Setup::default()
        },
        Setup {
            flags: LAYER_VIRTUAL_GEOMETRY,
            placements: [100, 100],
            clade_budget: 1 << 19,
            frames: 2,
            ..Setup::default()
        },
    ] {
        let out = cull(
            &device,
            &queue,
            &Setup {
                draw_ends: ends,
                ..setup
            },
        );
        assert_eq!(
            (plants(&out), out.word(StoredCullStages::W_ENDED)),
            (vec![0, 1, 3], 1)
        );
        assert_eq!(plants(&cull(&device, &queue, &setup)), [0, 1, 2, 3]);
    }
    let points = Setup {
        switch_pixels: 10_000.0,
        point_pixels: 10_000.0,
        draw_ends: ends,
        ..Setup::default()
    };
    assert_eq!(cull(&device, &queue, &points).points.len(), 3);
    // Inside the fade a plant ends where the Rust twin says.
    for end in [30.0, 60.0, 90.0, 120.0] {
        let fade = pack_draw_ends(5.0, end);
        let out = cull(
            &device,
            &queue,
            &Setup {
                draw_ends: [fade; 2],
                ..Setup::default()
            },
        );
        let kept: Vec<u32> = (0..4u32)
            .filter(|&plant| {
                let (along, up) = if plant < 3 {
                    (10.0 * (plant + 1) as f32, 1.0)
                } else {
                    (40.0, -0.5)
                };
                glam::Vec3::new(along, up, along).length() < plant_draw_end(fade, plant).unwrap()
            })
            .collect();
        assert_eq!(plants(&out), kept, "fade 5 to {end} m");
    }
    // A cell with every kind past its end is left whole, its plants counted.
    let far = Setup {
        offset: 700.0,
        draw_ends: [pack_draw_ends(0.0, 100.0); 2],
        ..Setup::default()
    };
    let out = cull(&device, &queue, &far);
    assert_eq!(
        (
            out.counters.cells,
            out.counters.tested,
            out.word(StoredCullStages::W_ENDED)
        ),
        (0, 0, 4)
    );
    let one_unlimited = cull(
        &device,
        &queue,
        &Setup {
            draw_ends: [far.draw_ends[0], 0],
            ..far
        },
    );
    assert_eq!(
        (
            plants(&one_unlimited),
            one_unlimited.word(StoredCullStages::W_ENDED)
        ),
        (vec![3], 3)
    );
}

#[test]
fn a_layer_with_the_flag_lists_a_type_without_a_resident_clade_far_and_never_as_its_mesh() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let setup = Setup {
        flags: LAYER_VIRTUAL_GEOMETRY,
        resident: [true, false],
        ..Setup::default()
    };
    let out = cull(&device, &queue, &setup);
    // Plants 0 to 2 are type 0 (its Clade resident), plant 3 type 1 (not: being derived, cooked or streamed, or
    // refused by its gate). A layer that asked for virtual geometry draws a near plant as its Clade or not as
    // geometry at all: plant 3 is listed far (its impostor stands in), is not in the near list, and so reaches
    // neither the classic drawer nor the virtual-geometry compose. The meshes hold its sections all the while.
    assert_eq!(
        out.classes,
        vec![
            (0, CLASS_NEAR),
            (1, CLASS_NEAR),
            (2, CLASS_NEAR),
            (3, CLASS_FAR)
        ]
    );
    assert_eq!((out.counters.near, out.counters.far), (3, 1));
    assert_eq!(
        out.near,
        vec![0, 1, 2],
        "the near list names no plant without a Clade"
    );
    // No type resident: nothing of the layer is near.
    let out = cull(
        &device,
        &queue,
        &Setup {
            resident: [false, false],
            ..setup
        },
    );
    assert!(
        out.classes.iter().all(|&(_, class)| class == CLASS_FAR),
        "{:?}",
        out.classes
    );
    assert_eq!((out.counters.near, out.near.len()), (0, 0));
}

#[test]
fn a_layer_switching_to_clades_draws_as_before_until_they_are_resident() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // No Clade is resident and the run's pipelines compile: a layer switched from the classic drawer
    // (`LAYER_KEEP_CLASSIC`) keeps listing its plants near for that drawer, as a layer without the flag.
    let setup = Setup {
        flags: LAYER_VIRTUAL_GEOMETRY | LAYER_KEEP_CLASSIC,
        resident: [false, false],
        vg_compiling: true,
        ..Setup::default()
    };
    let out = cull(&device, &queue, &setup);
    assert!(
        out.classes.iter().all(|&(_, class)| class == CLASS_NEAR),
        "{:?}",
        out.classes
    );
    assert_eq!((out.counters.near, out.counters.far), (4, 0));
    assert_eq!(out.near, vec![0, 1, 2, 3]);
}

#[test]
fn the_clade_budget_keeps_the_nearest_plants_as_clades_and_lists_the_rest_far() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Type 0 is a Clade of 100 clusters (plants 0 to 2, nearest first), type 1 an ordinary plant. A budget
    // of 150 holds the nearest Clade plant only: from the second frame (a plant let in is drawn from the next)
    // the two farther ones are listed far (their impostor, never their mesh), and the ordinary plant is never
    // touched.
    let setup = Setup {
        flags: LAYER_VIRTUAL_GEOMETRY,
        placements: [100, 0],
        clade_budget: 150,
        frames: 2,
        ..Setup::default()
    };
    let out = cull(&device, &queue, &setup);
    assert_eq!(
        out.classes,
        vec![
            (0, CLASS_NEAR),
            (1, CLASS_FAR),
            (2, CLASS_FAR),
            (3, CLASS_NEAR)
        ]
    );
    assert_eq!(
        out.near,
        vec![0, 3],
        "a plant past the budget is in no near drawer's list"
    );
    // A budget that holds them all: every one is drawn as its Clade.
    let out = cull(
        &device,
        &queue,
        &Setup {
            clade_budget: 1 << 19,
            ..setup
        },
    );
    assert!(
        out.classes.iter().all(|&(_, class)| class == CLASS_NEAR),
        "{:?}",
        out.classes
    );
}

#[test]
fn a_plant_too_small_for_its_geometry_draws_as_its_clade_until_its_atlas_is_resident() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Every plant is past the switch size. Type 0 (plants 0 to 2) is a Clade of 100 clusters, type 1 is not.
    let setup = Setup {
        flags: LAYER_VIRTUAL_GEOMETRY,
        switch_pixels: 10_000.0,
        placements: [100, 0],
        clade_budget: 1 << 19,
        frames: 2,
        atlases: Some([true, true]),
        ..Setup::default()
    };
    let gone = |out: &Outcome| {
        (
            out.word(StoredCullStages::W_MISSING),
            out.word(StoredCullStages::W_FILLED),
        )
    };
    let far = |out: &Outcome| {
        out.classes.iter().all(|&(_, class)| class == CLASS_FAR) && out.near.is_empty()
    };
    // Atlases resident: impostors, as without the setting.
    let out = cull(&device, &queue, &setup);
    assert!(far(&out), "{:?}", out.classes);
    assert_eq!(gone(&out), (0, 0));
    // None resident: the Clades draw at that size too; the plant with no Clade has nothing, and is counted.
    let bare = Setup {
        atlases: Some([false, false]),
        ..setup
    };
    let out = cull(&device, &queue, &bare);
    assert_eq!(
        out.classes,
        vec![
            (0, CLASS_NEAR),
            (1, CLASS_NEAR),
            (2, CLASS_NEAR),
            (3, CLASS_FAR)
        ]
    );
    assert_eq!((out.near.clone(), gone(&out)), (vec![0, 1, 2], (1, 3)));
    // Only what lacks its atlas changes form.
    let out = cull(
        &device,
        &queue,
        &Setup {
            atlases: Some([true, false]),
            ..setup
        },
    );
    assert!(far(&out), "{:?}", out.classes);
    assert_eq!(gone(&out), (1, 0));
    // The Clade budget bounds them, nearest first, and what it leaves out is counted.
    let out = cull(
        &device,
        &queue,
        &Setup {
            clade_budget: 150,
            ..bare
        },
    );
    assert_eq!((out.near.clone(), gone(&out)), (vec![0], (3, 1)));
    // Small enough to be points: the same.
    let out = cull(
        &device,
        &queue,
        &Setup {
            point_pixels: 10_000.0,
            ..bare
        },
    );
    assert_eq!(
        (out.near.clone(), out.points.len(), gone(&out)),
        (vec![0, 1, 2], 1, (1, 3))
    );
    // Off: listed far, whether or not anything can draw them.
    let out = cull(
        &device,
        &queue,
        &Setup {
            atlases: None,
            ..setup
        },
    );
    assert!(far(&out), "{:?}", out.classes);
    assert_eq!(gone(&out), (0, 0));
}

#[test]
fn while_the_virtual_geometry_pipelines_compile_every_plant_they_would_draw_is_listed_far() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Type 0 is a Clade with its asset resident and type 1 an ordinary plant, both on a virtual-geometry layer.
    // While the run's pipelines compile on their worker, every one of them is listed far (its impostor stands
    // in for those frames; none is drawn as its mesh); the budget counts nothing meanwhile.
    let setup = Setup {
        flags: LAYER_VIRTUAL_GEOMETRY,
        placements: [100, 0],
        clade_budget: 150,
        frames: 2,
        vg_compiling: true,
        ..Setup::default()
    };
    let out = cull(&device, &queue, &setup);
    assert_eq!(
        out.classes,
        vec![
            (0, CLASS_FAR),
            (1, CLASS_FAR),
            (2, CLASS_FAR),
            (3, CLASS_FAR)
        ]
    );
    assert_eq!((out.counters.near, out.counters.far), (0, 4));
    assert!(out.near.is_empty());
    // Once they landed, the run draws them again.
    let out = cull(
        &device,
        &queue,
        &Setup {
            clade_budget: 1 << 19,
            vg_compiling: false,
            ..setup
        },
    );
    assert!(
        out.classes.iter().all(|&(_, class)| class == CLASS_NEAR),
        "{:?}",
        out.classes
    );
}

#[test]
fn the_cell_stage_is_dispatched_over_the_layer_s_cells_not_the_most_a_layer_may_have() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The layer has one cell: one workgroup of 64 lanes, one row of layers, where the stage used to run
    // `MAX_CELLS_PER_LAYER / 64` workgroups whatever the level held.
    let out = cull(&device, &queue, &Setup::default());
    let dispatch = StoredCullStages::W_CELLS_DISPATCH as usize;
    assert_eq!(&out.work[dispatch..dispatch + 3], &[1, 1, 1]);
    assert_eq!((out.counters.cells_tested, out.counters.cells), (1, 1));
    assert_eq!(out.counters.tested, 4);
}

#[test]
fn the_near_list_names_each_near_plant_once_and_no_far_one() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Every plant near: the list names all four.
    let out = cull(&device, &queue, &Setup::default());
    assert_eq!(out.near, vec![0, 1, 2, 3]);
    assert_eq!(out.near_header[STORED_NEAR_LIST_OVERFLOW_WORD as usize], 0);
    assert_eq!(out.word(StoredCullStages::W_NEAR_ASKED), 4);
    // A switch size of 50 pixels: the nearest plant is 58 pixels wide against the 37 its size switches
    // at (near), the next 29 (far), and the two beyond smaller still. One entry, the near plant's.
    let out = cull(
        &device,
        &queue,
        &Setup {
            switch_pixels: 50.0,
            ..Setup::default()
        },
    );
    assert_eq!(
        out.classes,
        vec![
            (0, CLASS_NEAR),
            (1, CLASS_FAR),
            (2, CLASS_FAR),
            (3, CLASS_FAR)
        ]
    );
    assert_eq!(out.near, vec![0]);
    assert_eq!((out.counters.near, out.counters.far), (1, 3));
    // A second cull over the same buffers starts the list again: it does not grow.
    let out = cull(
        &device,
        &queue,
        &Setup {
            switch_pixels: 50.0,
            frames: 3,
            ..Setup::default()
        },
    );
    assert_eq!(out.near, vec![0]);
}

/// The four plants 300 m farther along x and z (438 to 481 m from the eye, alone in a cell that starts
/// 358 m away), every one far: an impostor takes a plant no wider than 200 pixels.
fn far_field() -> Setup {
    Setup {
        offset: 300.0,
        switch_pixels: 200.0,
        ..Setup::default()
    }
}

#[test]
fn a_cell_both_depths_hide_is_left_out_and_one_only_the_last_frame_hid_is_listed_in_full() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let open = cull(&device, &queue, &far_field());
    assert_eq!(
        open.classes,
        vec![
            (0, CLASS_FAR),
            (1, CLASS_FAR),
            (2, CLASS_FAR),
            (3, CLASS_FAR)
        ]
    );
    assert_eq!(
        open.word(StoredCullStages::W_HIDDEN_CELLS),
        0,
        "no depth, nothing set aside"
    );

    // A wall 100 m away in the last frame's depth hides the whole cell: the first half lists nothing of it
    // and tests none of its plants.
    let hidden = Setup {
        last_wall: Some(100.0),
        ..far_field()
    };
    let first = cull(&device, &queue, &hidden);
    assert_eq!(
        (
            first.counters.visible,
            first.counters.cells,
            first.counters.tested
        ),
        (0, 0, 0)
    );
    assert_eq!(first.word(StoredCullStages::W_HIDDEN_CELLS), 1);
    assert_eq!(first.word(StoredCullStages::W_LATE_CELLS), 1);

    // The wall still stands this frame: the second half leaves the cell out too.
    let still = cull(
        &device,
        &queue,
        &Setup {
            late: Some(Some(100.0)),
            ..hidden
        },
    );
    assert_eq!(still.counters.visible, 0);
    assert_eq!(still.word(StoredCullStages::W_RECOVERED_CELLS), 0);

    // The wall is gone this frame (the camera passed it, or it moved): the second half lists the cell's
    // plants in this same frame, exactly as a cull with no depth lists them.
    let revealed = cull(
        &device,
        &queue,
        &Setup {
            late: Some(None),
            ..hidden
        },
    );
    assert_eq!(
        revealed.first.visible, 0,
        "the first half had set them aside"
    );
    assert_eq!(revealed.word(StoredCullStages::W_RECOVERED_CELLS), 1);
    assert_eq!(
        revealed.entries, open.entries,
        "nothing that shows is missing, and nothing differs"
    );
    assert_eq!((revealed.counters.far, revealed.counters.near), (4, 0));
}

#[test]
fn a_plant_is_left_out_only_when_the_last_frame_s_depth_and_this_frame_s_both_hide_it() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The last frame's wall stands 450 m away: behind the cell's front (358 m) and the boxes of plants 0 and
    // 1 (their nearest corners 433 and 447 m), in front of plants 2 and 3 (461 and 478 m). The first half
    // lists the first two and sets the other two aside.
    let setup = Setup {
        last_wall: Some(450.0),
        ..far_field()
    };
    let first = cull(&device, &queue, &setup);
    assert_eq!(first.classes, vec![(0, CLASS_FAR), (1, CLASS_FAR)]);
    assert_eq!(first.word(StoredCullStages::W_HIDDEN_CELLS), 0);
    assert_eq!(first.word(StoredCullStages::W_HIDDEN_PLANTS), 2);
    assert_eq!(first.word(StoredCullStages::W_LATE_PLANTS), 2);

    // This frame the wall is 470 m away: plant 2 shows in front of it and is listed now, plant 3 is still
    // behind it and is the only one left out.
    let out = cull(
        &device,
        &queue,
        &Setup {
            late: Some(Some(470.0)),
            ..setup
        },
    );
    assert_eq!(
        out.classes,
        vec![(0, CLASS_FAR), (1, CLASS_FAR), (2, CLASS_FAR)]
    );
    assert_eq!(out.word(StoredCullStages::W_RECOVERED_PLANTS), 1);
    assert_eq!(out.counters.far, 3);

    // The entry of a plant listed late is the one the first half would have listed.
    let open = cull(&device, &queue, &far_field());
    assert_eq!(out.entries[..], open.entries[..3]);
}

#[test]
fn a_far_point_set_aside_is_listed_from_the_end_of_the_list_like_any_other() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Under two pixels wide against a handover of four: every plant is a far point.
    let points = Setup {
        point_pixels: 4.0,
        ..far_field()
    };
    let open = cull(&device, &queue, &points);
    assert_eq!((open.counters.visible, open.counters.points), (0, 4));
    // A wall 400 m away in the last frame's depth hides every plant (not their cell); none this frame.
    let out = cull(
        &device,
        &queue,
        &Setup {
            last_wall: Some(400.0),
            late: Some(None),
            ..points
        },
    );
    assert_eq!((out.first.visible, out.first.points), (0, 0));
    assert_eq!(out.word(StoredCullStages::W_HIDDEN_PLANTS), 4);
    assert_eq!((out.counters.visible, out.counters.points), (0, 4));
    assert_eq!(
        out.points, open.points,
        "the late list's mark is not left on a listed point"
    );
    assert!(out
        .points
        .iter()
        .all(|&(_, kind_class)| (kind_class >> 16) & 0xf == CLASS_FAR));
}

#[test]
fn a_plant_drawn_with_its_geometry_is_never_set_aside() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // Round the eye, a wall one metre away in the last frame's depth. Every plant near (no switch size):
    // all four are listed by the first half, whose near drawers read the list before the second half runs.
    let near = Setup {
        last_wall: Some(1.0),
        ..Setup::default()
    };
    let out = cull(&device, &queue, &near);
    assert_eq!(out.classes.len(), 4);
    assert_eq!(out.near, vec![0, 1, 2, 3]);
    assert_eq!(
        (
            out.word(StoredCullStages::W_HIDDEN_CELLS),
            out.word(StoredCullStages::W_HIDDEN_PLANTS)
        ),
        (0, 0)
    );

    // With a switch size the nearest is near and listed at once; the three far ones are set aside, and the
    // second half lists them when this frame's depth shows them. The cell holds a near plant, so it is not
    // set aside as a whole.
    let mixed = Setup {
        switch_pixels: 50.0,
        ..near
    };
    let first = cull(&device, &queue, &mixed);
    assert_eq!(first.classes, vec![(0, CLASS_NEAR)]);
    assert_eq!(
        (
            first.word(StoredCullStages::W_HIDDEN_CELLS),
            first.word(StoredCullStages::W_HIDDEN_PLANTS)
        ),
        (0, 3)
    );
    let out = cull(
        &device,
        &queue,
        &Setup {
            late: Some(None),
            ..mixed
        },
    );
    assert_eq!(
        out.classes,
        vec![
            (0, CLASS_NEAR),
            (1, CLASS_FAR),
            (2, CLASS_FAR),
            (3, CLASS_FAR)
        ]
    );
    assert_eq!(out.near, vec![0], "the second half lists no near plant");
}

#[test]
fn a_plant_the_late_list_has_no_room_for_is_listed_by_the_first_half() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The last frame's wall hides all four plants, and the late list holds one: the other three are listed
    // untested rather than lost, and the one set aside comes back with this frame's depth.
    let setup = Setup {
        last_wall: Some(400.0),
        late_plants: 1,
        ..far_field()
    };
    let first = cull(&device, &queue, &setup);
    assert_eq!(first.word(StoredCullStages::W_HIDDEN_PLANTS), 4);
    assert_eq!(first.word(StoredCullStages::W_LATE_PLANTS), 1);
    assert_eq!(first.counters.visible, 3);
    let out = cull(
        &device,
        &queue,
        &Setup {
            late: Some(None),
            ..setup
        },
    );
    assert_eq!(
        out.classes,
        vec![
            (0, CLASS_FAR),
            (1, CLASS_FAR),
            (2, CLASS_FAR),
            (3, CLASS_FAR)
        ]
    );
    assert_eq!(out.counters.overflow, 0);
}
