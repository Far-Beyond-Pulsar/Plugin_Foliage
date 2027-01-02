//! The grass cull (`foliage_cull.wgsl`) keeps what the wind bends into the view, on a software
//! adapter. Skipped (it says so) where the machine has no software adapter.

use glam::Vec3;
use helio_core::GpuCameraUniforms;
use helio_frame_api::wind::{FRAME_BYTES, SNIPPET as WIND};
use helio_pass_foliage_place::bands::{GpuFoliageBand, GpuFoliageBands};
use helio_pass_foliage_place::{
    FoliageCullUniforms, GpuBladeInstance, GpuFoliageTile, GpuFoliageType, GpuTileFrame, TileState,
    CULL_SNIPPETS, SWAY_SNIPPET,
};
use wgpu::util::DeviceExt;

mod common;
use common::{read, software_device, upload};

/// Plants, how fast the wind blows, how much the gusts add, and their response.
const FARTHEST: &str = r"
//!use frame_wind
//!use frame_wind_resolve
//!use helio_foliage_sway
struct Ask { speed_gusts: vec4<f32>, response: vec4<f32> }
@group(0) @binding(0) var<storage, read> asks: array<Ask>;
@group(0) @binding(1) var<storage, read_write> moved: array<vec2<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ask = asks[id.y];
    let speed = vec3<f32>(ask.speed_gusts.x, 0.0, 0.0);
    let row = WindRow(speed, ask.speed_gusts.y, speed, 20.0, vec3<f32>(0.0), 0u, vec3<f32>(0.0), 0.0);
    let time = f32(id.x) * 0.37;
    let frame = WindFrame(vec3<i32>(0), time, vec3<f32>(0.0), time - 0.016);
    let wind = wind_frame(row, frame, time);
    let axes = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    let root = vec3<f32>(f32(id.x % 97u), 0.0, f32(id.x / 97u));
    let height = 0.2 + 0.1 * f32(id.x % 40u);
    let plant = HelioWindPlant(root, height, axes,
        helio_wind_hash_unorm(id.x ^ 0x3c6ef372u), helio_wind_hash_unorm(id.x ^ 0xdaa66d2bu));
    // `along` 0: how far it is moved, before the stem's length is kept.
    let pair = helio_wind_offset_pair(wind, plant, 0.0, 1.0, id.x, ask.response.xyz, time, time - 0.016);
    moved[id.y * 4096u + id.x] =
        vec2<f32>(max(length(pair.now), length(pair.prev)), helio_wind_farthest(wind, ask.response.xyz));
}
";

fn bound(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    buffers: &[(u32, wgpu::BindingResource)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

/// No plant is moved farther than the bounds of what sways allow for, however strong the wind,
/// and the bounds are not wider than three times what one is moved.
#[test]
fn the_wind_moves_nothing_past_its_farthest() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let module = helio_core::shader::module_with(
        &device,
        "farthest",
        FARTHEST,
        &[WIND, helio_frame_api::wind::RESOLVE_SNIPPET, SWAY_SNIPPET],
    );
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("farthest"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let asks = [
        [[2.0f32, 0.6, 0.0, 0.0], [0.0f32, 0.35, 1.0, 0.0]],
        [[12.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]],
        [[30.0, 0.6, 0.0, 0.0], [2.0, 2.0, 2.0, 0.0]],
        [[30.0, 10.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]],
        [[30.0, 1.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]],
        [[30.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]],
    ];
    let ask = upload(&device, "asks", &asks);
    let moved = upload(&device, "moved", &vec![[0.0f32; 2]; 4096 * asks.len()]);
    let group = bound(
        &device,
        &pipeline,
        &[(0, ask.as_entire_binding()), (1, moved.as_entire_binding())],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(64, asks.len() as u32, 1);
    }
    queue.submit([encoder.finish()]);
    let moved: Vec<[f32; 2]> =
        bytemuck::pod_collect_to_vec(&read(&device, &queue, &moved, moved.size()));
    for (ask, moved) in asks.iter().zip(moved.chunks(4096)) {
        let farthest = moved.iter().map(|m| m[0]).fold(0.0, f32::max);
        eprintln!("{ask:?}: {farthest} m of {} m", moved[0][1]);
        assert!(farthest <= moved[0][1], "{ask:?}: {farthest} m");
        assert!(farthest * 3.0 >= moved[0][1], "{ask:?}: {farthest} m");
    }
}

/// How many blades of one tuft 3 m outside of the view's left edge are drawn, whose type is
/// `height` metres tall, in a wind of `speed` m/s that blows into the view.
fn drawn_from_outside(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    height: f32,
    speed: f32,
) -> [u32; 2] {
    let module = helio_core::shader::module_with(
        device,
        "grass cull",
        include_str!("../shaders/foliage_cull.wgsl"),
        &CULL_SNIPPETS,
    );
    let pipeline = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    // Looking along -z with a right angle between the sides: the left one goes along x = z.
    let view = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
    let proj = helio_core::depth::perspective(std::f32::consts::FRAC_PI_2, 1.0, 0.1);
    let vp = proj * view;
    let camera = GpuCameraUniforms::new(view, proj, Vec3::ZERO, 0.1, 1000.0, 0, [0.0; 2], vp);
    // A tile a centimetre across, so that its size widens nothing.
    let outside = 3.0;
    let root = Vec3::new(-10.0, 0.0, -10.0)
        + Vec3::new(-1.0, 0.0, 1.0) * std::f32::consts::FRAC_1_SQRT_2 * outside;
    let frame = GpuTileFrame {
        origin: root.to_array(),
        axis_u: [0.01, 0.0, 0.0],
        axis_v: [0.0, 0.0, 0.01],
        up: [0.0, 1.0, 0.0],
        ..bytemuck::Zeroable::zeroed()
    };
    let tile = GpuFoliageTile {
        blade_count: 1,
        state: TileState::Resident as u32,
        ..GpuFoliageTile::EMPTY
    };
    let mut kind = GpuFoliageType {
        height_range: [height; 2],
        wind_response: [2.0, 0.0, 0.0],
        ..GpuFoliageType::default()
    };
    kind.set_blades_per_tuft([1, 1]);
    let mut bands = GpuFoliageBands {
        count: 1,
        keep_distance: 1.0e4,
        keep_power: 1.0,
        growth_max: 1.0,
        range: 1.0e4,
        keep_knee: 1.0e5,
        keep_far_power: 1.0,
        ..Default::default()
    };
    bands.bands[0] = GpuFoliageBand {
        slot_count: 1,
        slab: 1,
        tile_size: 0.01,
        tile_span: 1,
        outer: 1.0e4,
        fade_out: 1.0,
        share: 1.0,
        ..Default::default()
    };
    let uniforms = FoliageCullUniforms {
        tile_count: 1,
        screen_width: 256,
        screen_height: 256,
        hiz_mip_count: 1,
        hiz_valid: 0,
        cluster_size: 16,
        clusters_per_tile: 1,
        per_lod_capacity: 8,
        tile_size: 0.01,
        lod_quality_scale: 1.0,
        type_count: 1,
        cluster_dispatch_width: 1,
        max_foliage_height: 1.5,
        wpo_extent: 0.5,
        lod_fade_band: 0.0,
        chain_count: 0,
    };
    // `FrameWind`: the velocity, and no gusts.
    let mut wind = vec![0.0f32; FRAME_BYTES as usize / 4];
    wind[0] = speed * std::f32::consts::FRAC_1_SQRT_2;
    wind[2] = -wind[0];
    let uniform = |bytes: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    };
    let (uniforms, bands) = (
        uniform(bytemuck::bytes_of(&uniforms)),
        uniform(bytemuck::bytes_of(&bands)),
    );
    let cameras = upload(device, "cameras", &[camera, camera]);
    let tiles = upload(device, "tiles", &[tile]);
    let blades = upload(
        device,
        "blades",
        &[<GpuBladeInstance as bytemuck::Zeroable>::zeroed()],
    );
    let types = upload(device, "types", &[kind]);
    let visible = upload(device, "visible", &[0u32; 32]);
    let counters = upload(device, "counters", &[0u32; 8]);
    let tile_visible = upload(device, "tile visible", &[0u32]);
    let frames = upload(device, "frames", &[frame]);
    let wind = upload(device, "wind", &wind);
    let hiz = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("no pyramid"),
            size: wgpu::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let shared = [
        (0, cameras.as_entire_binding()),
        (1, uniforms.as_entire_binding()),
        (2, tiles.as_entire_binding()),
        (4, types.as_entire_binding()),
        (8, tile_visible.as_entire_binding()),
        (9, wgpu::BindingResource::TextureView(&hiz)),
        (10, wind.as_entire_binding()),
        (11, frames.as_entire_binding()),
        (12, bands.as_entire_binding()),
    ];
    let own = [
        (3, blades.as_entire_binding()),
        (5, visible.as_entire_binding()),
        (6, counters.as_entire_binding()),
    ];
    let mut encoder = device.create_command_encoder(&Default::default());
    for (entry, more) in [("cs_tile_cull", &own[..0]), ("cs_cluster_cull", &own[..])] {
        let pipeline = pipeline(entry);
        let group = bound(device, &pipeline, &[&shared[..], more].concat());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    let words = |buffer: &wgpu::Buffer| -> Vec<u32> {
        bytemuck::pod_collect_to_vec(&read(device, queue, buffer, buffer.size()))
    };
    [words(&tile_visible)[0], words(&counters)[..4].iter().sum()]
}

/// A tuft that stands 3 m outside of the view is drawn where its blades are that tall or the
/// wind bends them into it, and is not where they are short in a calm.
#[test]
fn blades_that_the_wind_bends_into_the_view_are_drawn() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let drawn = |height, speed| drawn_from_outside(&device, &queue, height, speed);
    assert_eq!(drawn(0.5, 0.0), [0, 0], "short grass in a calm");
    assert_eq!(drawn(4.0, 0.0), [1, 1], "reeds that lean into the view");
    // A blade of 1.5 m whose top leans 2.8 m and more: 3 m from its root.
    assert_eq!(drawn(1.5, 30.0), [1, 1], "grass in a storm");
    assert_eq!(drawn(0.5, 3.0), [0, 0], "short grass in a breeze");
}
