//! A blade's height as the placement shader packs it (`foliage_height_bits`) against the CPU's
//! `f32_to_f16_bits`, bit for bit, on a software adapter. Skipped (it says so) where the machine
//! has none.

mod common;
use common::{read, software_device, upload};
use helio_foliage_api::f32_to_f16_bits;

const PACK: &str = r"
//!use frame_hash
//!use helio_foliage_common
@group(0) @binding(2) var<uniform> foliage_bands: FoliageBands;
@group(0) @binding(0) var<storage, read> heights: array<f32>;
@group(0) @binding(1) var<storage, read_write> bits: array<vec2<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&heights) {
        let height = heights[id.x];
        bits[id.x] = vec2<u32>(foliage_height_bits(height), pack2x16float(vec2<f32>(height, 0.0)) & 0xffffu);
    }
}
";

/// From a millimetre to beyond the tallest tile, both ways: between two half-floats a quarter, a
/// half (a tie) and three quarters of the way, and on them.
fn heights() -> Vec<f32> {
    let mut out = Vec::new();
    for code in (f32_to_f16_bits(0.001)..f32_to_f16_bits(200.0)).step_by(3) {
        let at = |code: u16| helio_foliage_api::f16_bits_to_f32(code);
        let (low, high) = (at(code), at(code + 1));
        for part in [0.0, 0.25, 0.5, 0.75] {
            let height = low + (high - low) * part;
            out.extend([height, -height]);
        }
    }
    out
}

#[test]
fn a_height_is_packed_to_the_nearest_on_every_driver() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let module = helio_core::shader::module_with(
        &device,
        "height packing",
        PACK,
        &[
            helio_frame_api::sampling::HASH_SNIPPET,
            helio_foliage_api::COMMON_SNIPPET,
        ],
    );
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("height packing"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let heights = heights();
    let asked = upload(&device, "heights", &heights);
    let out = upload(&device, "bits", &vec![[0u32; 2]; heights.len()]);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: asked.as_entire_binding(),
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
        pass.dispatch_workgroups(heights.len().div_ceil(64) as u32, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let bits: Vec<[u32; 2]> =
        bytemuck::pod_collect_to_vec(&read(&device, &queue, &out, 8 * heights.len() as u64));
    let wrong = |which: usize| {
        let is_wrong = |(height, bits): &(&f32, &[u32; 2])| {
            bits[which] != u32::from(f32_to_f16_bits(**height))
        };
        heights.iter().zip(&bits).filter(is_wrong).count()
    };
    eprintln!(
        "of {} heights the driver's own packing gives other bits for {}",
        heights.len(),
        wrong(1)
    );
    assert_eq!(wrong(0), 0, "heights packed to other bits than the CPU's");
}
