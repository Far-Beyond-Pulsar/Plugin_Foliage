//! How plants move in the frame's wind (`helio_wind_offset_pair`), on a software adapter: over a field
//! of them, the gusts are the only waves. Skipped (it says so) where the machine has no software
//! adapter.

mod common;
use common::{read, software_device, upload};

/// Plants a side of the field, and metres between them.
const SIDE: usize = 128;
const APART: f32 = 0.4;

const FIELD: &str = r"
//!use frame_wind
//!use frame_wind_resolve
//!use helio_foliage_sway
struct Ask {
    // How strong the gusts are, the time, the frame before's, how tall the plants are.
    said: vec4<f32>,
    // The plants' up, and a metre along the field's rows.
    up: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> ask: Ask;
@group(0) @binding(1) var<storage, read_write> field: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let speed = vec3<f32>(4.0, 0.0, 0.0);
    let row = WindRow(speed, ask.said.x, speed, 20.0, vec3<f32>(0.0), 0u, vec3<f32>(0.0), 0.0);
    let frame = WindFrame(vec3<i32>(0), ask.said.y, vec3<f32>(0.0), ask.said.y - ask.said.z);
    let wind = wind_frame(row, frame, ask.said.y);
    let up = ask.up.xyz;
    let right = normalize(cross(up, vec3<f32>(0.0, 0.0, 1.0)));
    let axes = mat3x3<f32>(right, up, cross(right, up));
    let place = vec2<f32>(f32(id.x % 128u), f32(id.x / 128u)) * 0.4;
    let root = right * place.x + axes[2] * place.y;
    let plant = HelioWindPlant(root, ask.said.w, axes,
        helio_wind_hash_unorm(id.x ^ 0x3c6ef372u), helio_wind_hash_unorm(id.x ^ 0xdaa66d2bu));
    let pair = helio_wind_offset_pair(wind, plant, ask.said.w, 1.0, id.x, vec3<f32>(1.0, 0.0, 0.0), ask.said.y, ask.said.z);
    field[2u * id.x] = vec4<f32>(pair.now, wind_air(wind, root).gust);
    // How far a blade's face and its stem's end are from square, once the wind bent it.
    let faces = helio_wind_leant(axes[0], up, axes * pair.now, ask.said.w);
    let ends = helio_wind_leant(up, up, axes * pair.now, ask.said.w);
    let skewed = abs(dot(faces, ends)) + abs(length(faces) - 1.0) + abs(length(ends) - 1.0);
    // The end points where the stem went: a parabola's end, twice as steep as its chord.
    let along = pair.now.x / ask.said.w;
    let steep = dot(ends, axes[0]) / dot(ends, up);
    field[2u * id.x + 1u] = vec4<f32>(pair.prev, skewed + abs(steep - 2.0 * along));
}
";

/// The field at a time.
struct Field {
    now: Vec<[f32; 4]>,
    prev: Vec<[f32; 4]>,
}

fn field(gusts: f32, time: f32, before: f32, height: f32, up: [f32; 3]) -> Option<Field> {
    let (device, queue) = software_device()?;
    let module = helio_core::shader::module_with(
        &device,
        "a field in the wind",
        FIELD,
        &[
            helio_frame_api::wind::SNIPPET,
            helio_frame_api::wind::RESOLVE_SNIPPET,
            helio_foliage_api::SWAY_SNIPPET,
        ],
    );
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("a field in the wind"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let ask = upload(
        &device,
        "ask",
        &[[gusts, time, before, height], [up[0], up[1], up[2], 0.0]],
    );
    let out = upload(&device, "field", &vec![[0.0f32; 4]; 2 * SIDE * SIDE]);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ask.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((SIDE * SIDE / 64) as u32, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let rows: Vec<[f32; 4]> =
        bytemuck::pod_collect_to_vec(&read(&device, &queue, &out, (32 * SIDE * SIDE) as u64));
    Some(Field {
        now: rows.iter().step_by(2).copied().collect(),
        prev: rows.iter().skip(1).step_by(2).copied().collect(),
    })
}

/// How alike `values` are `apart` plants away along the wind (1: the same, 0: nothing to do with it).
fn alike(values: &[f32], apart: usize) -> f32 {
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let spread: f32 = values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32;
    let pairs = (0..SIDE * SIDE).filter(|n| n % SIDE + apart < SIDE);
    let (sum, count) = pairs.fold((0.0, 0), |(sum, count), n| {
        (
            sum + (values[n] - mean) * (values[n + apart] - mean),
            count + 1,
        )
    });
    sum / count as f32 / spread
}

/// Without gusts no wave runs through a field: a plant swings by itself, whatever stands beside it, a
/// metre away or ten.
#[test]
fn even_air_makes_no_rows() {
    for time in [3.0, 97.3] {
        let Some(field) = field(0.0, time, time - 0.016, 0.4, [0.0, 1.0, 0.0]) else {
            eprintln!("skipped: no software adapter");
            return;
        };
        let lean: Vec<f32> = field.now.iter().map(|o| o[0]).collect();
        assert!(lean.iter().all(|&l| l > 0.0), "every plant leans downwind");
        for apart in 1..40 {
            let r = alike(&lean, apart);
            assert!(
                r.abs() < 0.06,
                "{} m apart they move alike by {r}",
                apart as f32 * APART
            );
        }
    }
}

/// With gusts the lean follows them: far where a gust is, little where none is.
#[test]
fn a_gust_is_seen_in_the_field() {
    let mut seen = 0;
    for time in [5.0, 20.0, 35.0, 50.0] {
        let Some(field) = field(1.0, time, time - 0.016, 0.4, [0.0, 1.0, 0.0]) else {
            eprintln!("skipped: no software adapter");
            return;
        };
        let mean = |from: f32, to: f32| {
            let of: Vec<f32> = (field.now.iter())
                .filter(|o| (from..=to).contains(&o[3]))
                .map(|o| o[0])
                .collect();
            (of.len() > 200).then(|| of.iter().sum::<f32>() / of.len() as f32)
        };
        if let (Some(calm), Some(gust)) = (mean(0.0, 0.1), mean(0.6, 1.0)) {
            assert!(gust > 1.4 * calm, "{gust} m in a gust, {calm} m out of it");
            seen += 1;
        }
    }
    assert!(seen > 0, "no gust crossed the field");
}

/// What a plant is said to have done a frame ago is what it did then.
#[test]
fn the_frame_before_is_what_it_was() {
    let up = [0.0, 1.0, 0.0];
    let Some(now) = field(1.0, 12.0, 11.984, 0.4, up) else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let then = field(1.0, 11.984, 11.968, 0.4, up).expect("a device");
    for (n, (a, b)) in now.prev.iter().zip(&then.now).enumerate() {
        for axis in 0..3 {
            assert!((a[axis] - b[axis]).abs() < 1e-3, "plant {n}: {a:?} {b:?}");
        }
    }
}

/// A blade that lies over in the wind is lit as it lies.
#[test]
fn a_bent_blade_faces_where_it_was_bent() {
    for up in [[0.0, 1.0, 0.0], [0.6, 0.8, 0.0]] {
        let Some(field) = field(1.0, 12.0, 11.984, 0.4, up) else {
            eprintln!("skipped: no software adapter");
            return;
        };
        let worst = field.prev.iter().map(|o| o[3]).fold(0.0, f32::max);
        assert!(worst < 1e-3, "off by {worst}");
    }
}

/// On any side of a planet a plant leans along its own ground, as far as it does on top.
#[test]
fn a_planets_side_is_as_windy_as_its_top() {
    let far = |up: [f32; 3]| {
        field(0.0, 7.0, 6.984, 0.4, up).map(|f| {
            let sum: f32 = f.now.iter().map(|o| o[0].hypot(o[2])).sum();
            assert!(f.now.iter().all(|o| o[1] <= 1e-6 && o[1] > -0.2));
            sum / f.now.len() as f32
        })
    };
    let Some(top) = far([0.0, 1.0, 0.0]) else {
        eprintln!("skipped: no software adapter");
        return;
    };
    for up in [
        [0.6, 0.8, 0.0],
        [0.8, -0.6, 0.0],
        [0.0, -1.0, 0.0],
        [0.96, 0.0, 0.28],
    ] {
        let there = far(up).expect("a device");
        assert!(
            (there - top).abs() < 0.1 * top,
            "{there} m at {up:?}, {top} m on top"
        );
    }
}
