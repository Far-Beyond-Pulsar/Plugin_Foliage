//! Stored plants as casters of a sun shadow face, run on a software adapter through the
//! `ShadowCasterSource` the mesh shadow drawer asks: which plants a face reaches (the face's
//! frustum, not the camera's), which of them draw (a resident atlas), the rows the impostor shadow
//! caster marches (frame-relative), and what keeps a face from listing anything (a perspective
//! face, a layer not gated on, a clean face). Skipped (it says so) where the machine has no
//! software adapter: it never takes the machine's GPU.

mod common;

use common::{read, software_device, upload};
use glam::{Mat4, Vec3};
use helio_core::{BufferHandle, BufferKey, SceneBufferProjection};
use helio_foliage_api::{
    PlacedInstance, StoredFoliage, StoredType, StoredTypeAtlas, StoredTypeGpu, CLASS_FAR,
};
use helio_mesh_api::{
    GpuInstanceData, ImpostorReadyRow, ShadowCasterSource, ShadowSourceFrame, ShadowSourceJob,
    TracedCasterSource, IMPOSTOR_MAX_SLOTS,
};
use helio_pass_foliage_place::{StoredShadowPools, StoredShadowSource, StoredTracedSource};

const TREE_KEY: [u32; 4] = [1, 2, 3, 4];
const TREE_SLOT: u32 = 6;
/// The layer's row: its entity's index, past `MAX_LAYERS`.
const LAYER_ROW: u32 = 100;
/// The dirty bit of a face's static layer (`FACE_REGION_GATES[2]` of the shadow drawer).
const STATIC_BIT: u32 = 2;

/// A `LightMatrix` row: the matrix, then the atlas and policy words (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LightMatrix {
    mat: [f32; 16],
    atlas: [f32; 4],
    policy: [u32; 4],
}

/// A sun's face over x and z in `0..100`, looking straight down from 100 m, 200 m deep.
fn sun_face() -> LightMatrix {
    face(glam::camera::rh::proj::directx::orthographic(
        -50.0, 50.0, -50.0, 50.0, 0.0, 200.0,
    ))
}

/// A perspective face (a spot light's) over the same place.
fn spot_face() -> LightMatrix {
    face(glam::camera::rh::proj::directx::perspective(
        1.0, 1.0, 0.1, 200.0,
    ))
}

fn face(projection: Mat4) -> LightMatrix {
    let view = glam::camera::rh::view::look_at_mat4(
        Vec3::new(50.0, 100.0, 50.0),
        Vec3::new(50.0, 0.0, 50.0),
        Vec3::NEG_Z,
    );
    LightMatrix {
        mat: (projection * view).to_cols_array(),
        atlas: [0.0; 4],
        policy: [0; 4],
    }
}

struct Scene {
    pools: StoredShadowPools,
    source: std::sync::Arc<StoredShadowSource>,
    matrices: wgpu::Buffer,
    dirty: wgpu::Buffer,
}

/// A layer of plants: type 0 (a tree, atlas resident at `TREE_SLOT`) at (10, 10), (20, 20) and, far
/// from the face, (300, 300); type 1 (no atlas) at (30, 30). Faces: 0 a sun's over 0..100, 1 a
/// perspective one. `dirty` is the face-dirty words.
fn scene(device: &wgpu::Device, origin_shift: f64, dirty: [u32; 2]) -> Scene {
    let place = |kind: u16, x: f64, z: f64| {
        PlacedInstance::upright(kind, [x + origin_shift, 0.0, z + origin_shift], 0.0, 1.0)
    };
    let layer = StoredFoliage::build(
        128.0,
        ["tree", "rock"]
            .map(|name| StoredType {
                mesh: format!("{name}.mesh"),
                materials: String::new(),
                radius: 2.0,
                height: 6.0,
            })
            .to_vec(),
        [
            place(0, 10.0, 10.0),
            place(0, 20.0, 20.0),
            place(1, 30.0, 30.0),
            place(0, 300.0, 300.0),
        ],
    );
    let handles = |handle: [u32; 2]| {
        let mut table = vec![[0u32; 2]; LAYER_ROW as usize + 1];
        table[LAYER_ROW as usize] = handle;
        table
    };
    let key = |words: [u32; 4]| {
        words
            .iter()
            .rev()
            .fold(0u128, |all, &word| all << 32 | u128::from(word))
    };
    let mut ready = vec![ImpostorReadyRow::new(key(TREE_KEY), TREE_SLOT)];
    ready.push(ImpostorReadyRow::PADDING);
    let types = [StoredTypeGpu {
        radius: 2.0,
        height: 6.0,
        draw_ends: 0,
        flags: 0,
        sway: 1.0,
        options: 0,
    }; 2];
    let pools = StoredShadowPools {
        instances: upload(device, "instances", &layer.instances),
        instance_handles: upload(
            device,
            "instance handles",
            &handles([0u32, layer.instances.len() as u32]),
        ),
        cells: upload(device, "cells", &layer.cells),
        cell_handles: upload(
            device,
            "cell handles",
            &handles([0u32, layer.cells.len() as u32]),
        ),
        types: upload(device, "types", &types),
        type_handles: upload(device, "type handles", &handles([0u32, 2])),
        layer_rows: upload(device, "layer rows", &[1u32, LAYER_ROW, 0, 0]),
        content_signature: 1,
        type_atlas: upload(
            device,
            "type atlas",
            &[
                StoredTypeAtlas { key: TREE_KEY },
                StoredTypeAtlas::default(),
            ],
        ),
        ready: upload(device, "ready", &ready),
        limits_eye: None,
    };
    let source = StoredShadowSource::new(1 << 20);
    source.set_pools(Some(pools.clone()));
    Scene {
        pools,
        source,
        matrices: upload(device, "shadow matrices", &[sun_face(), spot_face()]),
        dirty: upload(device, "face dirty", &dirty),
    }
}

struct Listed {
    /// Instances of the tree slot's draw: the draw's four words.
    draw: [u32; 4],
    instances: Vec<GpuInstanceData>,
    visible: Vec<u32>,
    /// Whether any slot other than the tree's drew anything.
    other_draws: bool,
}

/// Lists job `job` of `jobs` (`None`: the source listed nothing).
fn list(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &Scene,
    origin: [f32; 4],
    jobs: &[ShadowSourceJob],
    job: usize,
) -> Option<Listed> {
    let write =
        |buffer: &wgpu::Buffer, offset: u64, data: &[u8]| queue.write_buffer(buffer, offset, data);
    scene.source.prepare_faces(
        &ShadowSourceFrame {
            device,
            shadow_matrices: &scene.matrices,
            face_dirty: &scene.dirty,
            origin,
            write: &write,
            cluster_casters: false,
        },
        jobs,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    let lists = scene.source.list_face(
        device,
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        job,
    );
    queue.submit([encoder.finish()]);
    let lists = lists?;
    assert_eq!(lists.slots, IMPOSTOR_MAX_SLOTS);
    let words = |bytes: Vec<u8>| bytemuck::pod_collect_to_vec::<u8, u32>(&bytes);
    let args = words(read(
        device,
        queue,
        &lists.args,
        16 * u64::from(IMPOSTOR_MAX_SLOTS),
    ));
    let draw = |slot: usize| -> [u32; 4] { args[slot * 4..slot * 4 + 4].try_into().unwrap() };
    let rows = (lists.instances.size() / std::mem::size_of::<GpuInstanceData>() as u64) as usize;
    Some(Listed {
        draw: draw(TREE_SLOT as usize),
        instances: bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &lists.instances,
            (rows * std::mem::size_of::<GpuInstanceData>()) as u64,
        )),
        visible: words(read(device, queue, &lists.visible, (rows * 4) as u64)),
        other_draws: (0..IMPOSTOR_MAX_SLOTS as usize)
            .any(|slot| slot != TREE_SLOT as usize && draw(slot)[1] != 0),
    })
}

fn sun_job(gate: u32) -> [ShadowSourceJob; 1] {
    [ShadowSourceJob { face: 0, gate }]
}

#[test]
fn a_sun_face_lists_the_plants_of_its_frustum_with_an_atlas_and_not_those_outside() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let scene = scene(&device, 0.0, [0; 2]);
    let listed =
        list(&device, &queue, &scene, [0.0; 4], &sun_job(0), 0).expect("the sun's face lists");
    // The two trees at (10, 10) and (20, 20): the third tree is 300 m away, the rock has no atlas.
    assert_eq!(listed.draw[0], 36, "a box's thirty-six vertices");
    assert_eq!(listed.draw[1], 2, "two trees in the face");
    let first = listed.draw[3] as usize;
    let mut places: Vec<(f32, f32)> = (0..2)
        .map(|i| {
            let row = listed.visible[first + i] as usize;
            (
                listed.instances[row].model[12],
                listed.instances[row].model[14],
            )
        })
        .collect();
    places.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(
        (places[0].0 - 10.0).abs() < 0.05 && (places[0].1 - 10.0).abs() < 0.05,
        "{places:?}"
    );
    assert!(
        (places[1].0 - 20.0).abs() < 0.05 && (places[1].1 - 20.0).abs() < 0.05,
        "{places:?}"
    );
    assert!(
        !listed.other_draws,
        "the rock has no atlas and the third tree is outside"
    );
    // The row is what the impostor shadow caster reads of an instance.
    let row = &listed.instances[listed.visible[first] as usize];
    assert_ne!(row.flags & helio_mesh_api::INSTANCE_FLAG_IMPOSTOR, 0);
    assert_eq!(
        row.object_row, listed.visible[first],
        "the row is its own seed"
    );
    let _ = CLASS_FAR;
}

#[test]
fn rows_are_relative_to_the_frames_origin() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The plants stand 1024 m on, the face too (its frame-relative matrix is the same): with the
    // frame's origin there, the same two trees are listed at the same frame-relative places.
    let scene = scene(&device, 1024.0, [0; 2]);
    let listed = list(
        &device,
        &queue,
        &scene,
        [1024.0, 0.0, 1024.0, 0.0],
        &sun_job(0),
        0,
    )
    .expect("lists");
    assert_eq!(listed.draw[1], 2);
    let row = listed.visible[listed.draw[3] as usize] as usize;
    let x = listed.instances[row].model[12];
    assert!((x - 10.0).abs() < 0.05 || (x - 20.0).abs() < 0.05, "x {x}");
}

/// A plant past its kind's draw distance casts nothing. The point the distance is measured from is held, so the
/// casters reach that step farther: no plant in view is without its shadow.
#[test]
fn a_plant_past_its_draw_distance_casts_nothing_a_step_later() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let trees = |end: f32, eye: Option<glam::DVec3>, shift: f64| {
        let mut scene = scene(&device, shift, [0; 2]);
        let ends = helio_foliage_api::pack_draw_ends(end, end);
        scene.pools.types = upload(
            &device,
            "types",
            &[StoredTypeGpu {
                radius: 2.0,
                height: 6.0,
                draw_ends: ends,
                flags: 0,
                sway: 1.0,
                options: 0,
            }; 2],
        );
        scene.pools.limits_eye = eye;
        scene.source.set_pools(Some(scene.pools.clone()));
        let shift = shift as f32;
        list(
            &device,
            &queue,
            &scene,
            [shift, 0.0, shift, 0.0],
            &sun_job(0),
            0,
        )
        .expect("lists")
        .draw[1]
    };
    // The trees' middles are 14.5 and 28.4 m from the eye, the step is 16 m.
    let step = helio_pass_foliage_place::LIMITS_EYE_STEP as f32;
    assert_eq!(step, 16.0);
    let eye = Some(glam::DVec3::ZERO);
    assert_eq!(trees(13.0, eye, 0.0), 2, "29 m reaches both");
    assert_eq!(trees(5.0, eye, 0.0), 1, "21 m reaches the nearer one");
    assert_eq!(
        trees(
            5.0,
            eye.map(|eye| eye + glam::DVec3::new(-500.0, 0.0, 0.0)),
            0.0
        ),
        0
    );
    assert_eq!(
        trees(5.0, Some(glam::DVec3::new(1024.0, 0.0, 1024.0)), 1024.0),
        1,
        "the eye is in world space"
    );
    assert_eq!(trees(5.0, None, 0.0), 2, "no eye: nothing is left out");
}

/// The eye held for the draw distances is part of what the cached faces hold.
#[test]
fn moving_the_eye_of_the_draw_distances_moves_both_casters_revisions() {
    let Some((device, _queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let scene = scene(&device, 0.0, [0; 2]);
    let tracer = StoredTracedSource::new(1 << 20);
    let with = |x: f64| {
        Some(StoredShadowPools {
            limits_eye: Some(glam::DVec3::X * x),
            ..scene.pools.clone()
        })
    };
    scene.source.set_pools(with(0.0));
    tracer.set_pools(with(0.0));
    let held = (scene.source.revision(), tracer.revision());
    scene.source.set_pools(with(0.0));
    tracer.set_pools(with(0.0));
    assert_eq!((scene.source.revision(), tracer.revision()), held);
    scene.source.set_pools(with(20.0));
    tracer.set_pools(with(20.0));
    assert!(scene.source.revision() != held.0 && tracer.revision() != held.1);
}

#[test]
fn a_perspective_face_lists_nothing() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let scene = scene(&device, 0.0, [0; 2]);
    let listed = list(
        &device,
        &queue,
        &scene,
        [0.0; 4],
        &[ShadowSourceJob { face: 1, gate: 0 }],
        0,
    )
    .expect("a list is recorded, empty");
    assert_eq!(listed.draw[1], 0, "only a sun's face takes plants");
    assert!(!listed.other_draws);
}

#[test]
fn a_gated_face_lists_only_where_its_dirty_bit_is_set() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // The face's static layer is not rebuilt (gate 2) and no change dirtied it: nothing is drawn
    // into the layer it keeps. With the bit set the plants are listed again.
    let clean = scene(&device, 0.0, [0, 0]);
    let listed =
        list(&device, &queue, &clean, [0.0; 4], &sun_job(STATIC_BIT), 0).expect("recorded");
    assert_eq!(listed.draw[1], 0);
    let dirty = scene(&device, 0.0, [STATIC_BIT, 0]);
    let listed =
        list(&device, &queue, &dirty, [0.0; 4], &sun_job(STATIC_BIT), 0).expect("recorded");
    assert_eq!(listed.draw[1], 2);
    // A rebuilt layer (gate 0) lists whatever the bits say.
    let listed = list(&device, &queue, &clean, [0.0; 4], &sun_job(0), 0).expect("recorded");
    assert_eq!(listed.draw[1], 2);
}

#[test]
fn a_second_face_reuses_the_buffers_and_lists_its_own_plants() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let scene = scene(&device, 0.0, [0; 2]);
    // Face 0 reaches two trees; face 1 (perspective) none. Listed in turn from one frame's jobs.
    let jobs = [
        ShadowSourceJob { face: 0, gate: 0 },
        ShadowSourceJob { face: 1, gate: 0 },
    ];
    let first = list(&device, &queue, &scene, [0.0; 4], &jobs, 0).expect("lists");
    let second = list(&device, &queue, &scene, [0.0; 4], &jobs, 1).expect("lists");
    assert_eq!(first.draw[1], 2);
    assert_eq!(second.draw[1], 0, "the first face's draw is not left over");
}

/// Hiding one of several layers rewrites the list in place: the cached shadows are built again.
#[test]
fn a_changed_layer_list_moves_the_revision() {
    let Some((device, _queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let scene = scene(&device, 0.0, [0; 2]);
    let held = scene.source.revision();
    scene.source.set_pools(Some(scene.pools.clone()));
    assert_eq!(scene.source.revision(), held, "nothing changed");
    scene.source.set_pools(Some(StoredShadowPools {
        content_signature: 2,
        ..scene.pools.clone()
    }));
    assert_ne!(scene.source.revision(), held);
}

/// Plants painted, moved or erased are rewritten in the buffers already held: the casters of the
/// shadow faces and of the sun tracer both report a new revision, whichever pool was written.
#[test]
fn a_pool_rewritten_in_place_moves_both_casters_revisions() {
    let Some((device, _queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let buffers: Vec<_> = StoredShadowPools::NAMES
        .iter()
        .map(|name| upload(&device, name, &[0u32; 4]))
        .collect();
    let frame = |written: Option<usize>| {
        let mut projection = SceneBufferProjection::default();
        for (index, (&name, buffer)) in StoredShadowPools::NAMES.iter().zip(&buffers).enumerate() {
            let handle = BufferHandle {
                buffer: buffer.clone(),
                epoch: 0,
                row_bytes: 4,
                content_generation: 1 + u64::from(written == Some(index)),
            };
            projection.insert(BufferKey::of(name), handle);
        }
        StoredShadowPools::of(|name| projection.get(BufferKey::of(name)).cloned())
    };
    let faces = StoredShadowSource::new(1 << 20);
    let tracer = StoredTracedSource::new(1 << 20);
    for (index, name) in StoredShadowPools::NAMES.iter().enumerate() {
        faces.set_pools(frame(None));
        tracer.set_pools(frame(None));
        let held = (faces.revision(), tracer.revision());
        faces.set_pools(frame(None));
        tracer.set_pools(frame(None));
        assert_eq!(
            (faces.revision(), tracer.revision()),
            held,
            "nothing written"
        );
        faces.set_pools(frame(Some(index)));
        tracer.set_pools(frame(Some(index)));
        assert_ne!(faces.revision(), held.0, "{name}: shadow faces");
        assert_ne!(tracer.revision(), held.1, "{name}: sun tracer");
    }
}

#[test]
fn nothing_is_listed_without_pools_or_jobs() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let scene = scene(&device, 0.0, [0; 2]);
    scene.source.set_pools(None);
    assert!(
        list(&device, &queue, &scene, [0.0; 4], &sun_job(0), 0).is_none(),
        "no pools: no list"
    );
}
