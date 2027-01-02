//! What a big stored foliage file costs, without the editor or a level: load time and process
//! memory of reading it as the loader does, the bytes of the GPU buffers the cull and the impostor
//! expansion use, and the GPU time of both passes at a set of camera stations. No level object is
//! made for any plant.
//!
//! Ignored: it needs a foliage file, and takes minutes on a software adapter. Run it in release:
//!
//! ```text
//! PULSAR_FOLIAGE_FILES="<1x>.foliage;<2x>.foliage" PULSAR_STATIONS=<stations>.json \
//! HELIO_TEST_REAL_ADAPTER=1 cargo test --release -p helio-pass-foliage-place \
//!     --test stored_scale_gpu -- --ignored --nocapture
//! ```
//!
//! - `PULSAR_FOLIAGE_FILES`: files to measure, `;` separated, smallest first (peaks are the
//!   process's). Unset: skipped.
//! - `PULSAR_STATIONS`: `{"stations":[{"name","x","y","z","yaw_rad","pitch_rad"}]}`. Unset: two
//!   views made from the file's bounds.
//! - `PULSAR_SCALE_MEMORY_CAP_MB` (4096): aborts before a step that would take the process past it,
//!   or leave the machine under [`SPARE_MB`] of free physical memory.
//! - `PULSAR_SWITCH_PIXELS` (640), `PULSAR_ROW_BUDGET_MB` (256, the setting's default),
//!   `PULSAR_FRAMES` (16).
//! - `HELIO_TEST_REAL_ADAPTER`: on the machine's GPU; unset, on the software adapter (memory and
//!   counters mean the same, times do not).
//!
//! Not measured: occlusion (no depth pyramid), far points, the near, Clade, virtual-geometry and
//! shadow passes, drawing, and what SceneDB holds beside the component's arrays.

#![expect(clippy::disallowed_methods)]

#[expect(dead_code)]
mod common;

use std::sync::Arc;
use std::time::Instant;

use common::{read, upload};
use glam::Vec3;
use helio_core::{CommandRecorder, GpuCameraUniforms};
use helio_foliage_api::{
    StoredCell, StoredCounters, StoredFoliage, StoredInstance, StoredTypeAtlas, StoredTypeGeometry,
    StoredTypeGpu, MAX_CELLS_PER_LAYER, VISIBLE_CAPACITY,
};
use helio_mesh_api::{
    GpuInstanceData, ImpostorReadyRow, OwnedComposedRow, OwnedGeometryRow, IMPOSTOR_MAX_SLOTS,
};
use helio_pass_foliage_place::{
    cull_layout, cull_pipelines, expand_layout, expand_pipelines, record_expand, rows_in,
    StoredCullStages, StoredCullUniforms, StoredExpandBuffers, StoredExpandInputs, CELL_CAPACITY,
    W_LISTED, W_NO_ATLAS, W_OVERFLOW,
};

/// Free physical memory the harness leaves the machine, MiB.
const SPARE_MB: u64 = 3072;
/// The view every station is culled for, pixels, and its vertical field of view (the editor's).
const VIEW: (u32, u32) = (1920, 1080);
const FOV_Y: f32 = std::f32::consts::FRAC_PI_4;
const NEAR_PLANE: f32 = 0.1;

fn env_number(name: &str, or: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(or)
}

/// The process's memory and the machine's free physical memory, MiB.
#[derive(Clone, Copy, Default)]
struct Memory {
    working_set: u64,
    peak_working_set: u64,
    private: u64,
    free_physical: u64,
}

#[cfg(windows)]
fn memory() -> Memory {
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_non_paged: usize,
        quota_non_paged: usize,
        pagefile: usize,
        peak_pagefile: usize,
        private: usize,
    }
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total_physical: u64,
        available_physical: u64,
        total_page_file: u64,
        available_page_file: u64,
        total_virtual: u64,
        available_virtual: u64,
        available_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(
            process: isize,
            counters: *mut ProcessMemoryCountersEx,
            size: u32,
        ) -> i32;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    let mut process = ProcessMemoryCountersEx {
        cb: std::mem::size_of::<ProcessMemoryCountersEx>() as u32,
        ..Default::default()
    };
    let mut machine = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    // SAFETY: both structs are the documented layouts, with their sizes set.
    let ok = unsafe {
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process, process.cb) != 0
            && GlobalMemoryStatusEx(&mut machine) != 0
    };
    assert!(ok, "the memory cap cannot be kept: no memory counters");
    Memory {
        working_set: process.working_set as u64 >> 20,
        peak_working_set: process.peak_working_set as u64 >> 20,
        private: process.private as u64 >> 20,
        free_physical: machine.available_physical >> 20,
    }
}

#[cfg(not(windows))]
fn memory() -> Memory {
    let field = |file: &str, name: &str| {
        std::fs::read_to_string(file)
            .ok()
            .and_then(|text| {
                text.lines().find_map(|line| {
                    line.strip_prefix(name)?
                        .split_whitespace()
                        .next()?
                        .parse::<u64>()
                        .ok()
                })
            })
            .expect("the memory cap cannot be kept: no memory counters")
            >> 10
    };
    Memory {
        working_set: field("/proc/self/status", "VmRSS:"),
        peak_working_set: field("/proc/self/status", "VmHWM:"),
        private: field("/proc/self/status", "VmData:"),
        free_physical: field("/proc/meminfo", "MemAvailable:"),
    }
}

/// Aborts before a step that will add `more` MiB would pass the cap or exhaust the machine.
fn guard(step: &str, more: u64) {
    let cap = env_number("PULSAR_SCALE_MEMORY_CAP_MB", 4096);
    let now = memory();
    let held = now.private.max(now.working_set);
    assert!(
        held + more <= cap,
        "memory cap: '{step}' needs about {more} MiB on top of {held} MiB, over the {cap} MiB cap"
    );
    assert!(
        now.free_physical >= more + SPARE_MB,
        "memory cap: '{step}' needs about {more} MiB and only {} MiB are free",
        now.free_physical
    );
}

fn report(step: &str) {
    let m = memory();
    println!(
        "  memory after {step}: working set {} MiB (peak {}), private {} MiB",
        m.working_set, m.peak_working_set, m.private
    );
}

/// The arrays a bound component holds (`foliage_component::stored::LoadedFoliage`).
struct Loaded {
    types: Vec<StoredTypeGpu>,
    cells: Arc<[StoredCell]>,
    instances: Arc<[StoredInstance]>,
    plants: u64,
}

/// The steps of `foliage_component::stored::load`, each timed.
fn load(path: &str) -> Loaded {
    let size = std::fs::metadata(path).expect("the file is there").len();
    // The bytes, the decoded arrays and their shared copy at once.
    guard("load", (size * 3) >> 20);
    let timed = |label: &str, start: Instant| {
        println!("  {label}: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    };
    let total = Instant::now();
    let start = Instant::now();
    let bytes = std::fs::read(path).expect("readable");
    timed("read (the OS cache decides how cold)", start);
    let start = Instant::now();
    let layer = StoredFoliage::decode(&bytes).expect("a stored foliage file");
    timed("decode and checksum", start);
    assert!(
        layer.cells.len() as u64 <= u64::from(MAX_CELLS_PER_LAYER),
        "more cells than a layer may have"
    );
    drop(bytes);
    let start = Instant::now();
    let mut kind_counts = vec![0u64; layer.types.len()];
    for plant in layer
        .cells
        .iter()
        .flat_map(|cell| cell.records(&layer.instances))
    {
        kind_counts[usize::from(plant.kind)] += 1;
    }
    timed("count kinds", start);
    let start = Instant::now();
    let types = layer
        .types
        .iter()
        .map(|t| StoredTypeGpu {
            radius: t.radius,
            height: t.height,
            draw_ends: 0,
            flags: 0,
            sway: 1.0,
            options: 0,
        })
        .collect();
    let cells: Arc<[StoredCell]> = Arc::from(layer.cells);
    let instances: Arc<[StoredInstance]> = Arc::from(layer.instances);
    timed("shared arrays", start);
    timed("load, all of it", total);
    let plants = kind_counts.iter().sum();
    println!(
        "  {size} bytes, {plants} plants, {} cells, {} types {kind_counts:?}",
        cells.len(),
        layer.types.len()
    );
    Loaded {
        types,
        cells,
        instances,
        plants,
    }
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let real = std::env::var_os("HELIO_TEST_REAL_ADAPTER").is_some();
    let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: if real {
            wgpu::PowerPreference::HighPerformance
        } else {
            wgpu::PowerPreference::LowPower
        },
        force_fallback_adapter: !real,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok()?;
    println!("adapter: {}", adapter.get_info().name);
    let timestamps =
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & timestamps,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()
}

struct Station {
    name: String,
    eye: Vec3,
    yaw: f32,
    pitch: f32,
}

fn stations(cells: &[StoredCell]) -> Vec<Station> {
    if let Ok(path) = std::env::var("PULSAR_STATIONS") {
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).expect("the stations file")).expect("JSON");
        return json["stations"]
            .as_array()
            .expect("a list of stations")
            .iter()
            .map(|s| {
                let number = |key: &str| s[key].as_f64().expect("a station's number") as f32;
                Station {
                    name: s["name"].as_str().expect("a station's name").to_string(),
                    eye: Vec3::new(number("x"), number("y"), number("z")),
                    yaw: number("yaw_rad"),
                    pitch: number("pitch_rad"),
                }
            })
            .collect();
    }
    let centre = |cell: &StoredCell| {
        Vec3::new(
            (cell.coord[0] as f32 + 0.5) * cell.edge,
            cell.max_y,
            (cell.coord[1] as f32 + 0.5) * cell.edge,
        )
    };
    let (min, max) = cells
        .iter()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(min, max), c| {
            (min.min(centre(c)), max.max(centre(c)))
        });
    let middle = (min + max) * 0.5;
    let half = (max - min) * 0.5;
    vec![
        Station {
            name: "eye".into(),
            eye: Vec3::new(middle.x, max.y + 2.0, middle.z),
            yaw: 0.4,
            pitch: 0.0,
        },
        Station {
            name: "high".into(),
            eye: Vec3::new(middle.x, max.y + half.x.max(half.z), middle.z + half.z),
            yaw: 0.0,
            pitch: -0.66,
        },
    ]
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn measure(device: &wgpu::Device, queue: &wgpu::Queue, loaded: &Loaded) {
    let row_budget = env_number("PULSAR_ROW_BUDGET_MB", 256) as u32;
    let rows = rows_in(row_budget);
    let visible_bytes = u64::from(VISIBLE_CAPACITY) * 16;
    let pool_bytes = loaded.instances.len() as u64 * 16 + loaded.cells.len() as u64 * 32;
    let row_bytes = u64::from(rows) * std::mem::size_of::<GpuInstanceData>() as u64;
    // Twice the pools for the upload's staging; the rest on top is the driver and, on a software
    // adapter, its own working memory.
    guard(
        "GPU buffers",
        ((2 * pool_bytes + visible_bytes + row_bytes) >> 20) + 512,
    );

    let start = Instant::now();
    let type_count = loaded.types.len() as u32;
    assert!(
        type_count <= IMPOSTOR_MAX_SLOTS,
        "more types than impostor slots"
    );
    let handles = |count: u32| [[0u32, count]];
    let instances = upload(device, "instances", &loaded.instances);
    let cells = upload(device, "cells", &loaded.cells);
    let types = upload(device, "types", &loaded.types);
    let instance_handles = upload(
        device,
        "instance handles",
        &handles(loaded.instances.len() as u32),
    );
    let cell_handles = upload(device, "cell handles", &handles(loaded.cells.len() as u32));
    let type_handles = upload(device, "type handles", &handles(type_count));
    let layer_flags = upload(device, "layer flags", &[0u32]);
    let layer_flag_handles = upload(device, "layer flag handles", &handles(1));
    // One layer, the entity at row 0.
    let layer_rows = upload(device, "layer rows", &[1u32, 0]);
    let type_geometry = upload(
        device,
        "type geometry",
        &vec![StoredTypeGeometry::new(0); type_count as usize],
    );
    let owned = upload(device, "owned geometry", &[OwnedGeometryRow::PADDING]);
    let composed = upload(device, "owned composed", &[OwnedComposedRow::default()]);
    // Every type's atlas resident, type i in slot i; no Clade and no virtual geometry.
    let keys = 1..=u128::from(type_count);
    let type_atlas: Vec<StoredTypeAtlas> = keys
        .clone()
        .map(|key| StoredTypeAtlas::of(Some(key)))
        .collect();
    let type_atlas = upload(device, "type atlas", &type_atlas);
    let mut ready: Vec<ImpostorReadyRow> = keys
        .zip(0..)
        .map(|(key, slot)| ImpostorReadyRow::new(key, slot))
        .collect();
    ready.push(ImpostorReadyRow::PADDING);
    let ready = upload(device, "ready", &ready);
    queue.submit([]);
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("polls");
    println!(
        "  upload of the pools: {:.1} ms",
        start.elapsed().as_secs_f64() * 1e3
    );

    let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let cameras = buffer(
        "cameras",
        2 * std::mem::size_of::<GpuCameraUniforms>() as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let uniforms = buffer(
        "cull uniforms",
        std::mem::size_of::<StoredCullUniforms>() as u64,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    // The lists as the pass makes them for a level with a layer.
    let cull = StoredCullStages::buffers(
        device,
        VISIBLE_CAPACITY,
        StoredCullStages::LATE_CELL_CAPACITY,
        StoredCullStages::LATE_PLANT_CAPACITY,
    );
    let expand = StoredExpandBuffers::new(device, rows);

    let start = Instant::now();
    let cull_bgl = cull_layout(device);
    let cull_stages = cull_pipelines(device, &cull_bgl);
    let expand_bgl = expand_layout(device);
    let expand_stages = expand_pipelines(device, &expand_bgl);
    println!("  pipelines: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);

    let cull_group = cull.bind_group(
        device,
        &cull_bgl,
        &uniforms,
        &StoredCullStages::open_depth(device),
        &[
            &cameras,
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
        ],
    );
    let expand_group = expand.bind_group(
        device,
        &expand_bgl,
        &StoredExpandInputs {
            visible: &cull.visible,
            counters: &cull.counters,
            instances: &instances,
            cells: &cells,
            types: &types,
            type_handles: &type_handles,
            type_atlas: &type_atlas,
            ready: &ready,
            wind: None,
        },
    );

    let groups: [(&str, Vec<&wgpu::Buffer>); 3] = [
        ("component pools", vec![&instances, &cells, &types]),
        (
            "cull lists",
            vec![
                &cull.visible,
                &cull.near_list,
                &cull.late_plants,
                &cull.late_cells,
                &cull.cell_list,
                &cull.clade,
            ],
        ),
        (
            "impostor rows",
            vec![
                &expand.instances,
                &expand.visible,
                &expand.args,
                &expand.work,
            ],
        ),
    ];
    let mut all = 0;
    for (name, buffers) in &groups {
        let bytes: u64 = buffers.iter().map(|b| b.size()).sum();
        all += bytes;
        let each: Vec<u64> = buffers.iter().map(|b| b.size()).collect();
        println!("  GPU bytes, {name}: {bytes} {each:?}");
    }
    println!(
        "  GPU bytes, all of these: {all} ({} MiB), {rows} rows of a {row_budget} MiB budget",
        all >> 20
    );
    report("GPU buffers");

    let stamps = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
        .then(|| {
            (
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("scale timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 3,
                }),
                buffer(
                    "resolved",
                    24,
                    wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                ),
            )
        });
    let frames = env_number("PULSAR_FRAMES", 16).max(1);
    let switch_pixels = env_number("PULSAR_SWITCH_PIXELS", 640) as f32;

    for station in stations(&loaded.cells) {
        let (sin_yaw, cos_yaw) = station.yaw.sin_cos();
        let (sin_pitch, cos_pitch) = station.pitch.sin_cos();
        let forward = Vec3::new(sin_yaw * cos_pitch, sin_pitch, -cos_yaw * cos_pitch);
        let view = glam::camera::rh::view::look_to_mat4(station.eye, forward, Vec3::Y);
        let proj = helio_core::depth::perspective(FOV_Y, VIEW.0 as f32 / VIEW.1 as f32, NEAR_PLANE);
        let camera = GpuCameraUniforms::new(
            view,
            proj,
            station.eye,
            NEAR_PLANE,
            20_000.0,
            0,
            [0.0; 2],
            proj * view,
        );
        queue.write_buffer(&cameras, 0, bytemuck::cast_slice(&[camera, camera]));
        queue.write_buffer(
            &uniforms,
            0,
            bytemuck::bytes_of(&StoredCullUniforms {
                layer_count: 1,
                screen_width: VIEW.0,
                screen_height: VIEW.1,
                hiz_mip_count: 1,
                hiz_valid: 0,
                visible_capacity: VISIBLE_CAPACITY,
                cell_capacity: CELL_CAPACITY,
                sway_lean: 0.0,
                origin: [0.0; 4],
                points: [0.0; 4],
                clade_eye: [0.0; 4],
                stand_in_slots: 0,
                _pad: [0; 3],
                view_height: VIEW.1 as f32,
                switch_pixels,
                dissolve_band: 0.0,
                draw_distance: 0.0,
            }),
        );
        queue.write_buffer(
            &expand.uniforms,
            0,
            bytemuck::bytes_of(&expand.uniforms_of(VISIBLE_CAPACITY, false)),
        );

        let (mut cull_ms, mut expand_ms, mut wall_ms) = (Vec::new(), Vec::new(), Vec::new());
        // The first frame is left out of the figures.
        for frame in 0..=frames {
            let start = Instant::now();
            let mut encoder = device.create_command_encoder(&Default::default());
            if let Some((set, _)) = &stamps {
                encoder.write_timestamp(set, 0);
            }
            cull_stages.record(
                &mut CommandRecorder::from_encoder(&mut encoder),
                &cull_group,
                &cull,
                false,
            );
            if let Some((set, _)) = &stamps {
                encoder.write_timestamp(set, 1);
            }
            record_expand(
                &mut CommandRecorder::from_encoder(&mut encoder),
                &expand_stages,
                &expand_group,
                &expand,
            );
            if let Some((set, resolved)) = &stamps {
                encoder.write_timestamp(set, 2);
                encoder.resolve_query_set(set, 0..3, resolved, 0);
            }
            queue.submit([encoder.finish()]);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("polls");
            if frame == 0 {
                continue;
            }
            wall_ms.push(start.elapsed().as_secs_f64() * 1e3);
            if let Some((_, resolved)) = &stamps {
                let ticks: Vec<u64> =
                    bytemuck::pod_collect_to_vec(&read(device, queue, resolved, 24));
                let ms = |from: usize, to: usize| {
                    ticks[to].wrapping_sub(ticks[from]) as f64
                        * f64::from(queue.get_timestamp_period())
                        / 1e6
                };
                cull_ms.push(ms(0, 1));
                expand_ms.push(ms(1, 2));
            }
        }

        let counters: Vec<StoredCounters> = bytemuck::pod_collect_to_vec(&read(
            device,
            queue,
            &cull.counters,
            std::mem::size_of::<StoredCounters>() as u64,
        ));
        let work: Vec<u32> = bytemuck::pod_collect_to_vec(&read(device, queue, &expand.work, 32));
        let c = counters[0];
        let gpu = if cull_ms.is_empty() {
            "no timestamps".to_string()
        } else {
            format!(
                "cull {:.3} ms, expand {:.3} ms",
                median(cull_ms),
                median(expand_ms)
            )
        };
        println!(
            "  station {}: {gpu}, submit to idle {:.3} ms; cells {}/{}, tested {}, listed {}, \
             list overflow {}, far {}, near {}; rows {}, over the budget {}, no atlas {}",
            station.name,
            median(wall_ms),
            c.cells,
            c.cells_tested,
            c.tested,
            c.visible.min(VISIBLE_CAPACITY),
            c.overflow,
            c.far,
            c.near,
            work[W_LISTED as usize],
            work[W_OVERFLOW as usize],
            work[W_NO_ATLAS as usize],
        );
        assert!(
            u64::from(c.tested) <= loaded.plants,
            "more plants tested than the file has"
        );
    }
    report("passes");
}

#[test]
#[ignore = "needs PULSAR_FOLIAGE_FILES; run in release"]
fn stored_file_scale() {
    let Ok(files) = std::env::var("PULSAR_FOLIAGE_FILES") else {
        eprintln!("skipped: PULSAR_FOLIAGE_FILES is not set");
        return;
    };
    let Some((device, queue)) = device() else {
        eprintln!("skipped: no adapter");
        return;
    };
    report("device");
    for path in files.split(';').filter(|p| !p.is_empty()) {
        println!("{path}");
        let loaded = load(path);
        report("load");
        measure(&device, &queue, &loaded);
    }
}
