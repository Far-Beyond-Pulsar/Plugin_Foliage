//! The trail somebody leaves in foliage (`foliage_interactors.wgsl` lays it, `foliage_press` reads
//! it), on a software adapter: it lies where they went, on any side of a planet and wherever the
//! frame's origin is, and gets up again. Skipped (it says so) where the machine has no software
//! adapter.

mod common;
use common::{read, software_device, upload};
use glam::{DVec3, Vec3};
use helio_pass_foliage_place::{
    trail_origin, FoliageInteractorRow, FOLIAGE_MAX_INTERACTORS, INTERACTORS_HEADER_BYTES,
    INTERACTOR_BYTES, INTERACTOR_SNIPPETS, TRAIL_CELLS, TRAIL_CELL_BYTES,
};

const LIES: &str = r"
//!use helio_foliage_press
//!use helio_foliage_pressed
struct Ask {
    up: vec3<f32>,
    clock: f32,
    back: f32,
    stiffness: f32,
}
@group(0) @binding(0) var<storage, read> ask: Ask;
@group(0) @binding(1) var<storage, read> interactors: Interactors;
@group(0) @binding(2) var<storage, read> roots: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> lies: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&roots) {
        lies[id.x] = foliage_press(roots[id.x].xyz, ask.up, ask.clock, ask.back, 1.0, ask.stiffness);
    }
}
";

struct Meadow {
    device: wgpu::Device,
    queue: wgpu::Queue,
    gather: wgpu::ComputePipeline,
    lies: wgpu::ComputePipeline,
    table: wgpu::Buffer,
}

fn compute(
    device: &wgpu::Device,
    text: &str,
    snippets: &[helio_core::shader::ShaderSnippet],
    entry: &str,
) -> wgpu::ComputePipeline {
    let module = helio_core::shader::module_with(device, entry, text, snippets);
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl Meadow {
    fn new() -> Option<Self> {
        let (device, queue) = software_device()?;
        let gather = include_str!("../shaders/foliage_interactors.wgsl");
        let table = INTERACTORS_HEADER_BYTES
            + u64::from(FOLIAGE_MAX_INTERACTORS) * INTERACTOR_BYTES
            + TRAIL_CELLS * TRAIL_CELL_BYTES;
        Some(Self {
            gather: compute(&device, gather, &INTERACTOR_SNIPPETS, "cs_gather"),
            lies: compute(
                &device,
                LIES,
                &[
                    helio_foliage_api::PRESS_SNIPPET,
                    helio_foliage_api::PRESSED_SNIPPET,
                ],
                "main",
            ),
            table: upload(&device, "table", &vec![0u8; table as usize]),
            device,
            queue,
        })
    }

    fn run(&self, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) {
        let entries: Vec<_> = (0..)
            .zip(buffers)
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
    }

    /// A frame at `clock` seen from `origin`, with `rows` pressing.
    fn frame(&self, origin: DVec3, clock: f32, seconds: f32, rows: &[FoliageInteractorRow]) {
        let (hi, lo) = helio_scene_join::origin_pair(origin);
        let mut words = [0u32; 16];
        words[..4].copy_from_slice(&hi.map(f32::to_bits));
        words[4..8].copy_from_slice(&lo.map(f32::to_bits));
        words[8] = rows.len() as u32;
        words[9..12].copy_from_slice(&[clock, clock - seconds, 250.0].map(f32::to_bits));
        words[15] = 60.0f32.to_bits();
        let gather = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let write = |buffer, at, words: &[u32]| {
            self.queue
                .write_buffer(buffer, at, bytemuck::cast_slice(words));
        };
        write(&gather, 0, &words);
        write(&self.table, 0, &[0]);
        write(&self.table, 16, &trail_origin(origin));
        let rows = upload(&self.device, "rows", rows);
        self.run(&self.gather, &[&gather, &rows, &self.table]);
    }

    /// How foliage at `roots` (from the frame's origin) lies.
    fn lies(&self, roots: &[Vec3], up: Vec3, clock: f32, back: f32, stiff: f32) -> Vec<[f32; 4]> {
        let ask = [up.x, up.y, up.z, clock, back, stiff, 0.0, 0.0];
        let ask = upload(&self.device, "ask", &ask);
        let roots: Vec<[f32; 4]> = roots.iter().map(|r| r.extend(0.0).to_array()).collect();
        let out = upload(&self.device, "lies", &vec![[0f32; 4]; roots.len()]);
        let roots = upload(&self.device, "roots", &roots);
        self.run(&self.lies, &[&ask, &self.table, &roots, &out]);
        let bytes = read(&self.device, &self.queue, &out, out.size());
        bytemuck::pod_collect_to_vec(&bytes)
    }
}

/// Who walks at 1.4 m/s.
fn walker(at: DVec3, way: Vec3) -> FoliageInteractorRow {
    FoliageInteractorRow::new(at, 0.5, 1.0, way * 1.4, 1.0)
}

#[test]
fn grass_stays_down_where_somebody_walked_and_gets_up() {
    let Some(meadow) = Meadow::new() else {
        return eprintln!("no software adapter");
    };
    // On two sides of a planet, and at an origin that f32 cannot say.
    for (n, up) in [Vec3::Y, Vec3::new(-0.6, 0.48, 0.64)]
        .into_iter()
        .enumerate()
    {
        let start = 1000.0 * n as f32;
        let ground = up.as_dvec3() * 6_371_000.3;
        let way = up.any_orthonormal_vector();
        let side = way.cross(up);
        let origin = ground + DVec3::new(3.1, -2.7, 0.9);
        let from = (ground - origin).as_vec3();
        // Five metres, half of them seen from another origin.
        let moved = origin + DVec3::new(-7.35, 4.0, 11.9);
        let frames = 40;
        for frame in 0..frames {
            let far = 5.0 * frame as f64 / f64::from(frames);
            let at = ground + way.as_dvec3() * far;
            let from = if frame % 2 == 0 { origin } else { moved };
            meadow.frame(
                from,
                start + far as f32 / 1.4,
                5.0 / 40.0 / 1.4,
                &[walker(at, way)],
            );
        }
        let end = start + 5.0 / 1.4;
        // Nobody presses any more.
        meadow.frame(origin, end + 0.1, 0.1, &[bytemuck::Zeroable::zeroed()]);
        let along: Vec<Vec3> = (0..20).map(|i| from + way * 0.23 * i as f32).collect();
        for lies in meadow.lies(&along, up, end + 0.2, 0.0, 1.0) {
            assert!(lies[3] > 0.7, "it lies in the middle of the path: {lies:?}");
            let leans = Vec3::new(lies[0], lies[1], lies[2]);
            assert!(
                leans.dot(up).abs() < 1.0e-3 && leans.dot(way) > 0.3,
                "{leans}"
            );
        }
        let beside: Vec<Vec3> = along.iter().map(|at| at + side * 0.8).collect();
        for lies in meadow.lies(&beside, up, end + 0.2, 0.0, 1.0) {
            assert_eq!(lies[3], 0.0, "it stands beside the path");
        }
        // It rises slowly, stiff grass faster; before anybody came it stood.
        let mut last = f32::INFINITY;
        for (seconds, stiffness) in [(0.2, 1.0), (100.0, 1.0), (200.0, 1.0), (100.0, 3.1)] {
            let lies = meadow.lies(&along[9..10], up, end + seconds, 0.0, stiffness)[0][3];
            assert!(lies < last, "{lies} after {seconds} s, {last} before");
            last = lies;
        }
        assert_eq!(last, 0.0);
        let before = meadow.lies(&along[9..10], up, end + 0.2, 60.0, 1.0)[0][3];
        assert_eq!(before, 0.0);
    }
}

#[test]
fn a_thousand_walkers_leave_trails_and_the_oldest_are_forgotten() {
    let Some(meadow) = Meadow::new() else {
        return eprintln!("no software adapter");
    };
    // Far more places than there are cells: 64 rows a frame, each on new ground.
    let place = |n: i32| DVec3::new(f64::from(n % 200) * 1.2, 0.0, f64::from(n / 200) * 1.2);
    let frames = 60;
    for frame in 0..frames {
        let rows: Vec<_> = (0..64)
            .map(|i| walker(place(frame * 64 + i), Vec3::X))
            .collect();
        meadow.frame(DVec3::ZERO, frame as f32 * 0.1, 0.1, &rows);
    }
    let clock = frames as f32 * 0.1;
    let down = |from: i32| {
        let roots: Vec<_> = (from..from + 64).map(|n| place(n).as_vec3()).collect();
        let lies = meadow.lies(&roots, Vec3::Y, clock + 2.0, 0.0, 1.0);
        lies.iter().filter(|lies| lies[3] > 0.5).count()
    };
    let (new, old) = (down((frames - 2) * 64), down(0));
    assert!(new >= 60, "{new} of 64 new places lie");
    assert!(old < new, "{old} of the oldest are kept, {new} of the new");
}
