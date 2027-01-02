//! The Clade budget of the stored cull on a software adapter, over a grove of plants and a camera that
//! stands, drifts and jumps (`helio_pass_foliage_place::clade_clusters`, `cs_clade` and `cs_settle` of
//! `stored_cull.wgsl`).
//!
//! The virtual-geometry cull drops random clusters past what a bin holds, so in every frame, the first after
//! a camera cut included, the plants listed near never cost more than the budget at their coarsest; the
//! nearest plants have it; and neither a still camera nor a drifting one changes which.
//!
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use common::{read, software_device, upload};
use glam::Vec3;
use helio_foliage_api::{
    PlacedInstance, StoredCounters, StoredFoliage, StoredType, StoredTypeAtlas, StoredTypeGeometry,
    StoredTypeGpu, StoredVisible, CLASS_FAR, CLASS_NEAR, LAYER_VIRTUAL_GEOMETRY,
    STORED_NEAR_LIST_COUNT_WORD, STORED_NEAR_LIST_HEADER_WORDS,
};
use helio_mesh_api::{owned_geometry_key, ImpostorReadyRow, OwnedComposedRow, OwnedGeometryRow};
use helio_pass_foliage_place::{
    clade_clusters, cull_layout, cull_pipelines, held_eye, StoredCullBuffers, StoredCullStages,
    StoredCullUniforms, CELL_CAPACITY, CLADE_ASKED, CLADE_BINS, CLADE_CUT, CLADE_KEPT, CLADE_WORDS,
    PROXY_MAX_ERROR_PIXELS,
};

/// Entries the test's visible list holds.
const LIST: u32 = 1024;
const PLANTS: u32 = 400;
/// The clusters a plant of the grove costs as its placements.
const COST: u32 = 100;
const NEAR: f32 = 0.1;
/// The view's side, pixels.
const SCREEN: u32 = 1080;
/// The middle of a plant above its base.
const MIDDLE: f32 = 3.0;

/// A type drawn as a Clade of three placements costing [`COST`], with no proxy.
fn clade() -> OwnedComposedRow {
    OwnedComposedRow {
        placement_count: 3,
        placement_clusters: COST,
        ..Default::default()
    }
}

/// Where a frame is seen from.
#[derive(Clone, Copy)]
struct View {
    eye: Vec3,
    /// Radians turned from the grove's axis.
    yaw: f32,
    /// What the distances are measured from.
    held: Vec3,
}

impl View {
    /// From `eye`, down the grove's axis, the distances measured from the eye.
    fn at(eye: Vec3) -> Self {
        Self {
            eye,
            yaw: 0.0,
            held: eye,
        }
    }
}

const START: Vec3 = Vec3::new(0.0, 2.0, 0.0);

/// What one frame listed.
struct Frame {
    /// The class of each plant listed.
    classes: BTreeMap<u32, u32>,
    /// The plants of the near list.
    near: BTreeSet<u32>,
    counters: StoredCounters,
    asked: u32,
    kept: u32,
    cut: u32,
}

/// 400 plants in a fan, 12 to 192 m from the start, some beside the view.
struct Grove {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Each plant's middle, by its index.
    middles: Vec<Vec3>,
    stages: &'static StoredCullStages,
    buffers: StoredCullBuffers,
    uniforms: wgpu::Buffer,
    cameras: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl Grove {
    fn of(row: OwnedComposedRow) -> Option<Self> {
        let (device, queue) = software_device()?;
        let layer = StoredFoliage::build(
            128.0,
            vec![StoredType {
                mesh: "a.mesh".into(),
                materials: String::new(),
                radius: 2.0,
                height: 6.0,
            }],
            (0..PLANTS).map(|i| {
                let away = 12.0 + 0.45 * f64::from(i);
                let turn = (45.0 + (f64::from((i * 37) % 101) - 50.0)).to_radians();
                PlacedInstance::upright(0, [away * turn.sin(), 0.0, away * turn.cos()], 0.0, 1.0)
            }),
        );
        let middles = layer
            .iter_placed()
            .map(|p| {
                Vec3::new(
                    p.position[0] as f32,
                    p.position[1] as f32 + MIDDLE,
                    p.position[2] as f32,
                )
            })
            .collect();
        let key = owned_geometry_key("a.mesh", "");
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<StoredCullUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cameras = upload(&device, "cameras", &[camera(View::at(START)); 2]);
        let pools = [
            upload(&device, "instances", &layer.instances),
            upload(
                &device,
                "instance handles",
                &[[0u32, layer.instances.len() as u32]],
            ),
            upload(&device, "cells", &layer.cells),
            upload(&device, "cell handles", &[[0u32, layer.cells.len() as u32]]),
            upload(
                &device,
                "types",
                &[StoredTypeGpu {
                    radius: 2.0,
                    height: 6.0,
                    draw_ends: 0,
                    flags: 0,
                    sway: 1.0,
                    options: 0,
                }],
            ),
            upload(&device, "type handles", &[[0u32, 1]]),
            upload(&device, "layer flags", &[LAYER_VIRTUAL_GEOMETRY]),
            upload(&device, "layer flag handles", &[[0u32, 1]]),
            upload(&device, "type geometry", &[StoredTypeGeometry::new(key)]),
            upload(
                &device,
                "owned geometry",
                &[
                    OwnedGeometryRow::new(key, 3, 0, 1, 1.0),
                    OwnedGeometryRow::PADDING,
                ],
            ),
            upload(&device, "layer rows", &[1u32, 0, 0, 0]),
            upload(
                &device,
                "owned composed",
                &[row, OwnedComposedRow::default()],
            ),
            upload(&device, "type atlas", &[StoredTypeAtlas::default()]),
            upload(&device, "ready", &[ImpostorReadyRow::PADDING]),
        ];
        let [instances, instance_handles, cells, cell_handles, types, type_handles, flags, flag_handles, geometry, owned, rows, composed, atlas, ready] =
            &pools;
        static STAGES: OnceLock<(wgpu::BindGroupLayout, StoredCullStages)> = OnceLock::new();
        let (layout, stages) = STAGES.get_or_init(|| {
            let layout = cull_layout(&device);
            let stages = cull_pipelines(&device, &layout);
            (layout, stages)
        });
        let buffers = StoredCullStages::buffers(&device, LIST, 1, 1);
        let group = buffers.bind_group(
            &device,
            layout,
            &uniforms,
            &StoredCullStages::open_depth(&device),
            &[
                &cameras,
                instances,
                instance_handles,
                cells,
                cell_handles,
                types,
                type_handles,
                flags,
                flag_handles,
                geometry,
                owned,
                rows,
                composed,
                atlas,
                ready,
            ],
        );
        Some(Self {
            middles,
            stages,
            buffers,
            uniforms,
            cameras,
            group,
            device,
            queue,
        })
    }

    /// One frame from `view` with `budget` clusters, over what the frames before it left.
    fn frame(&self, view: View, budget: u32) -> Frame {
        let (device, queue) = (&self.device, &self.queue);
        queue.write_buffer(&self.cameras, 0, bytemuck::cast_slice(&[camera(view); 2]));
        queue.write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&StoredCullUniforms {
                layer_count: 1,
                screen_width: SCREEN,
                screen_height: SCREEN,
                hiz_mip_count: 1,
                hiz_valid: 0,
                visible_capacity: LIST,
                cell_capacity: CELL_CAPACITY,
                sway_lean: 0.0,
                view_height: SCREEN as f32,
                // Geometry at every distance: only the budget lists a plant far.
                switch_pixels: 0.0,
                dissolve_band: 0.0,
                draw_distance: 0.0,
                origin: [0.0; 4],
                points: [0.0, 0.25, 0.0, budget as f32],
                clade_eye: [
                    view.held.x,
                    view.held.y,
                    view.held.z,
                    PROXY_MAX_ERROR_PIXELS,
                ],
                stand_in_slots: 0,
                _pad: [0; 3],
            }),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        self.stages.record(
            &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
            &self.group,
            &self.buffers,
            true,
        );
        queue.submit([encoder.finish()]);

        let counters: StoredCounters =
            bytemuck::pod_collect_to_vec(&read(device, queue, &self.buffers.counters, 32))[0];
        let visible: Vec<StoredVisible> = bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &self.buffers.visible,
            16 * u64::from(LIST),
        ));
        let listed = &visible[..counters.visible as usize];
        let classes: BTreeMap<u32, u32> = listed
            .iter()
            .map(|plant| (plant.instance, plant.class()))
            .collect();
        assert_eq!(classes.len(), listed.len(), "no plant is listed twice");
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &self.buffers.near_list,
            4 * u64::from(STORED_NEAR_LIST_HEADER_WORDS + LIST),
        ));
        let (header, entries) = words.split_at(STORED_NEAR_LIST_HEADER_WORDS as usize);
        let entries = &entries[..header[STORED_NEAR_LIST_COUNT_WORD as usize] as usize];
        let near: BTreeSet<u32> = entries
            .iter()
            .map(|&at| visible[at as usize].instance)
            .collect();
        assert_eq!(
            near.len(),
            entries.len(),
            "no plant is in the near list twice"
        );
        let clade: Vec<u32> = bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &self.buffers.clade,
            4 * u64::from(CLADE_WORDS),
        ));
        let frame = Frame {
            near,
            counters,
            asked: clade[CLADE_ASKED as usize],
            kept: clade[CLADE_KEPT as usize],
            cut: clade[CLADE_CUT as usize],
            classes,
        };
        // Whatever the budget did: a plant is near or far, never both or neither; the near list names exactly
        // the near ones; and the counters say the same.
        let classed: BTreeSet<u32> = frame
            .classes
            .iter()
            .filter(|(_, &class)| class == CLASS_NEAR)
            .map(|(&plant, _)| plant)
            .collect();
        assert_eq!(frame.near, classed);
        assert!(frame
            .classes
            .values()
            .all(|&class| class == CLASS_NEAR || class == CLASS_FAR));
        assert_eq!(
            (frame.counters.near as usize, frame.counters.far as usize),
            (frame.near.len(), frame.classes.len() - frame.near.len())
        );
        frame
    }

    /// How far a plant is from `from`.
    fn away(&self, plant: u32, from: Vec3) -> f32 {
        self.middles[plant as usize].distance(from)
    }
}

fn camera(at: View) -> helio_core::GpuCameraUniforms {
    let turn = std::f32::consts::FRAC_PI_4 + at.yaw;
    let view = glam::camera::rh::view::look_to_mat4(
        at.eye,
        Vec3::new(turn.sin(), 0.0, turn.cos()),
        Vec3::Y,
    );
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(1.5, 1.0, NEAR);
    helio_core::GpuCameraUniforms::new(view, proj, at.eye, NEAR, 1000.0, 0, [0.0; 2], proj * view)
}

#[test]
fn no_frame_is_over_budget_not_even_the_first_after_a_cut() {
    let Some(grove) = Grove::of(clade()) else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let all = 1 << 19;
    grove.frame(View::at(START), all);
    let every = grove.frame(View::at(START), all);
    assert!(
        every.near.len() > 250 && every.near.len() == every.classes.len(),
        "all near: {}",
        every.near.len()
    );
    assert_eq!(
        (every.asked, every.kept),
        (
            every.near.len() as u32 * COST,
            every.near.len() as u32 * COST
        )
    );

    // The budget falls while everything is near: the same frame already fits it. Then the camera jumps into
    // the grove, turns round and jumps back, a frame each.
    let inside = View::at(Vec3::new(55.0, 2.0, 55.0));
    let behind = View {
        yaw: std::f32::consts::PI,
        ..View::at(Vec3::new(100.0, 2.0, 100.0))
    };
    for budget in [20_000, 6_000, 1_000, 99, 0] {
        for view in [
            View::at(START),
            inside,
            behind,
            View::at(START),
            View::at(START),
        ] {
            let frame = grove.frame(view, budget);
            let cost = frame.near.len() as u32 * COST;
            assert!(cost <= budget, "{cost} clusters of {budget}");
            assert_eq!(
                frame.kept, cost,
                "what the cull says it kept is what it listed"
            );
            assert_eq!(
                frame.asked,
                frame.classes.len() as u32 * COST,
                "every plant in view is counted, drawn or not"
            );
        }
    }
    // Under one plant's cost, none is drawn as its Clade; every one is still listed.
    let none = grove.frame(View::at(START), 99);
    assert!(none.near.is_empty() && none.classes.len() == every.classes.len());
}

#[test]
fn the_nearest_plants_have_the_budget_and_use_most_of_it() {
    let Some(grove) = Grove::of(clade()) else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let budget = 10_000;
    grove.frame(View::at(START), budget);
    let frame = grove.frame(View::at(START), budget);
    let farthest_near = frame
        .near
        .iter()
        .map(|&p| grove.away(p, START))
        .fold(0.0, f32::max);
    let nearest_far = frame
        .classes
        .keys()
        .filter(|p| !frame.near.contains(p))
        .map(|&p| grove.away(p, START))
        .fold(f32::MAX, f32::min);
    // A bin of distance goes in or out whole: its width is the order's grain.
    assert!(
        farthest_near <= nearest_far * 1.012,
        "near to {farthest_near} m, far from {nearest_far} m"
    );
    assert!(
        frame.kept > budget / 4 * 3 && frame.kept <= budget,
        "{} of {budget}",
        frame.kept
    );
}

#[test]
fn a_still_camera_and_a_drifting_one_keep_the_same_plants() {
    let Some(grove) = Grove::of(clade()) else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let budget = 10_000;
    grove.frame(View::at(START), budget);
    let settled = grove.frame(View::at(START), budget);
    assert!(
        !settled.near.is_empty() && settled.near.len() < settled.classes.len(),
        "the budget cuts the grove"
    );
    for _ in 0..4 {
        let still = grove.frame(View::at(START), budget);
        assert_eq!(
            (still.cut, &still.near),
            (settled.cut, &settled.near),
            "a still camera"
        );
    }
    // The eye sways by up to 60 cm and the view by under a degree, as a hand holds it: plants at the frame's
    // edges come and go, and the clusters asked for with them, but no plant in both frames changes form.
    let mut held = Some(START.as_dvec3());
    let mut asked = BTreeSet::new();
    for i in 0..24 {
        let t = i as f32;
        let eye = START + Vec3::new((t * 0.9).sin(), 0.0, (t * 0.7).cos()) * 0.42;
        held = Some(held_eye(held, eye.as_dvec3()));
        let view = View {
            eye,
            yaw: (t * 1.3).sin() * 0.015,
            held: held.expect("set above").as_vec3(),
        };
        let frame = grove.frame(view, budget);
        assert!(frame.near.len() as u32 * COST <= budget);
        assert_eq!(frame.cut, settled.cut, "frame {i}: the cut stands");
        for (plant, class) in &frame.classes {
            if let Some(before) = settled.classes.get(plant) {
                assert_eq!(
                    class,
                    before,
                    "frame {i}: plant {plant} at {} m changed form",
                    grove.away(*plant, START)
                );
            }
        }
        asked.insert(frame.asked);
    }
    assert!(
        asked.len() > 1,
        "the sway changed what is in view, or the test shows nothing"
    );
}

#[test]
fn a_plant_far_enough_for_its_proxy_costs_its_proxy() {
    // As its proxy a plant is narrower than 60 pixels, past about 58 m, and costs 4 clusters.
    let row = OwnedComposedRow {
        proxy_asset_slot: 5,
        proxy_section_count: 1,
        proxy_error: 0.001,
        proxy_pixels: 60.0,
        proxy_clusters: 4,
        ..clade()
    };
    let (Some(plain), Some(with_proxy)) = (Grove::of(clade()), Grove::of(row)) else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let budget = 16_000;
    let second = |grove: &Grove| {
        grove.frame(View::at(START), budget);
        grove.frame(View::at(START), budget)
    };
    let (plain, with_proxy) = (second(&plain), second(&with_proxy));
    assert!(plain.near.len() < plain.classes.len());
    assert_eq!(
        with_proxy.near.len(),
        with_proxy.classes.len(),
        "the whole grove fits: {} clusters",
        with_proxy.asked
    );
    assert_eq!(with_proxy.cut, CLADE_BINS, "nothing is cut");
    let nearer = with_proxy.near.len() as u32 * COST;
    assert!(with_proxy.kept < nearer && with_proxy.kept <= budget);
    assert_eq!(
        (nearer - with_proxy.kept) % (COST - 4),
        0,
        "each plant costs one form or the other"
    );
}

#[test]
fn a_plant_whose_cost_is_not_known_is_never_a_clade() {
    let Some(grove) = Grove::of(OwnedComposedRow {
        placement_clusters: 0,
        ..clade()
    }) else {
        eprintln!("skipped: no software adapter");
        return;
    };
    for _ in 0..3 {
        let frame = grove.frame(View::at(START), 1 << 19);
        assert!(
            frame.near.is_empty() && !frame.classes.is_empty(),
            "listed far: its cost cannot be bounded"
        );
    }
}

#[test]
fn the_default_budget_fits_the_bins_with_everything_in_one() {
    let Some(grove) = Grove::of(clade()) else {
        eprintln!("skipped: no software adapter");
        return;
    };
    // A run whose bins hold 20,000 clusters, with the setting at its default: the grove asks for more.
    let bin = 20_000;
    let budget = clade_clusters(
        helio_pass_foliage_place::FoliageSettings::default().clade_max_clusters,
        bin,
    );
    grove.frame(View::at(START), budget);
    let frame = grove.frame(View::at(START), budget);
    assert!(frame.asked > bin, "{} clusters asked for", frame.asked);
    assert!(
        !frame.near.is_empty() && frame.near.len() as u32 * COST <= bin / 2,
        "half the bin is left for detail"
    );
}
