//! The depth pyramid tests every foliage cull shares (`foliage_visibility.wgsl`), on a software adapter: a wall
//! covers the screen but for a gap one pixel wide, and spheres and boxes stand behind it. Whatever shows through
//! the gap must stay, wherever the gap and the thing are and whatever the screen's size.
//!
//! The expected answer comes from points of the thing itself: one of them projected into a gap pixel is seen. An
//! odd-sized screen matters because a level of the pyramid rounds its size down and its last texel also holds the
//! odd rest of the one below, so a pixel's texel is not where its share of the screen says.
//! Skipped (it says so) where the machine has no software adapter: it never takes the machine's GPU.

use glam::{Mat4, Vec3, Vec4};
use helio_core::GpuCameraUniforms;

mod common;
use common::{read, software_device, upload};

const NEAR: f32 = 0.1;
/// How far the wall stands, and the things behind it.
const WALL: f32 = 5.0;
const BEHIND: f32 = 10.0;

const SHADER: &str = "//!use helio_prelude
//!use helio_foliage_visibility
struct Cull { hiz_valid: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> cameras: array<Camera, 2>;
@group(0) @binding(1) var<storage, read> cull: Cull;
@group(0) @binding(2) var hiz_tex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> things: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> hidden: array<vec2<u32>>;
var<workgroup> wg_planes: array<vec4<f32>, 5>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&things) { return; }
    let thing = things[id.x];
    hidden[id.x] = vec2<u32>(
        u32(hiz_occluded(thing.xyz, thing.w)),
        u32(hiz_box_occluded(cameras[0].view_proj, thing.xyz - thing.w, thing.xyz + thing.w)));
}
";

/// The pyramid of `depth` (row by row, `width` a row) as `helio-pass-hiz` builds it: the farthest depth of two
/// texels a side, and for the last texel of a side also the odd rest.
fn pyramid(depth: Vec<f32>, [width, height]: [u32; 2]) -> Vec<(Vec<f32>, [u32; 2])> {
    let mut levels = vec![(depth, [width, height])];
    while let Some((below, size)) = levels.last().filter(|(_, size)| *size != [1, 1]) {
        let half = size.map(|side| (side / 2).max(1));
        let span = |at: u32, axis: usize| {
            let end = if at + 1 == half[axis] {
                size[axis]
            } else {
                at * 2 + 2
            };
            at * 2..end
        };
        let mut level = Vec::new();
        for y in 0..half[1] {
            for x in 0..half[0] {
                let texels = span(y, 1).flat_map(|v| span(x, 0).map(move |u| (u, v)));
                level.push(
                    texels
                        .map(|(u, v)| below[(v * size[0] + u) as usize])
                        .fold(1.0, f32::min),
                );
            }
        }
        levels.push((level, half));
    }
    levels
}

/// Points all over the surface of a unit sphere, and of the box around it.
fn surface() -> [Vec<Vec3>; 2] {
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let sphere = (0..2000).map(|i| {
        let y = 1.0 - (i as f32 + 0.5) / 1000.0;
        let turn = golden * i as f32;
        let across = (1.0 - y * y).sqrt();
        Vec3::new(turn.cos() * across, y, turn.sin() * across)
    });
    let step = |i: i32| i as f32 / 8.0;
    let cube = (-8..=8)
        .flat_map(|x| (-8..=8).flat_map(move |y| (-8..=8).map(move |z| (x, y, z))))
        .filter(|&(x, y, z): &(i32, i32, i32)| x.abs() == 8 || y.abs() == 8 || z.abs() == 8)
        .map(|(x, y, z)| Vec3::new(step(x), step(y), step(z)));
    [sphere.collect(), cube.collect()]
}

#[test]
fn what_shows_through_a_gap_of_one_pixel_stays() {
    let Some((device, queue)) = software_device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let module = helio_core::shader::module_with(
        &device,
        "Foliage Visibility Test",
        SHADER,
        &[helio_foliage_api::VISIBILITY_SNIPPET],
    );
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Foliage Visibility Test"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let surface = surface();
    for screen in [[95u32, 79u32], [64, 48]] {
        let [width, height] = screen.map(|side| side as f32);
        let view = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        // Wide, so that a sphere at the side is stretched.
        let proj = helio_core::depth::perspective(80f32.to_radians(), width / height, NEAR);
        let vp: Mat4 = proj * view;
        let camera = GpuCameraUniforms::new(view, proj, Vec3::ZERO, NEAR, 1000.0, 0, [0.0; 2], vp);
        let slope = 40f32.to_radians().tan();
        let mut things = Vec::new();
        for radius in [0.15f32, 0.4, 1.2] {
            for step in 0..60 {
                let share = (step as f32 + 0.5) / 30.0 - 1.0;
                for (x, y) in [(share, 0.3), (-0.4, share), (share, share)] {
                    things.push(Vec4::new(
                        x * slope * width / height * BEHIND,
                        y * slope * BEHIND,
                        -BEHIND,
                        radius,
                    ));
                }
            }
        }
        for share in [0.3f32, 0.55, 0.77, 0.9] {
            let gap = [share * width, share * height].map(|at| at as u32);
            let is_gap = |x: u32, y: u32| x == gap[0] || y == gap[1];
            let wall = NEAR / WALL;
            let depth = (0..screen[1])
                .flat_map(|y| (0..screen[0]).map(move |x| if is_gap(x, y) { 0.0 } else { wall }))
                .collect();
            let levels = pyramid(depth, screen);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pyramid"),
                size: wgpu::Extent3d {
                    width: screen[0],
                    height: screen[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            for (mip, (texels, size)) in levels.iter().enumerate() {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        mip_level: mip as u32,
                        ..texture.as_image_copy()
                    },
                    bytemuck::cast_slice(texels),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size[0] * 4),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                );
            }
            let answers = upload(&device, "hidden", &vec![[0u32; 2]; things.len()]);
            let buffers = [
                upload(&device, "cameras", &[camera, camera]),
                upload(&device, "cull", &[1u32, 0, 0, 0]),
                upload(&device, "things", &things),
            ];
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    entry(0, buffers[0].as_entire_binding()),
                    entry(1, buffers[1].as_entire_binding()),
                    entry(
                        2,
                        wgpu::BindingResource::TextureView(
                            &texture.create_view(&Default::default()),
                        ),
                    ),
                    entry(3, buffers[2].as_entire_binding()),
                    entry(4, answers.as_entire_binding()),
                ],
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups((things.len() as u32).div_ceil(64), 1, 1);
            }
            queue.submit([encoder.finish()]);
            let bytes = read(&device, &queue, &answers, answers.size());
            let hidden: &[[u32; 2]] = bytemuck::cast_slice(&bytes);
            for (form, name) in ["sphere", "box"].into_iter().enumerate() {
                for (thing, hidden) in things.iter().zip(hidden) {
                    let seen = surface[form].iter().any(|point| {
                        let clip = vp * (thing.truncate() + *point * thing.w).extend(1.0);
                        let x = (clip.x / clip.w * 0.5 + 0.5) * width;
                        let y = (0.5 - clip.y / clip.w * 0.5) * height;
                        (0.0..width).contains(&x)
                            && (0.0..height).contains(&y)
                            && is_gap(x as u32, y as u32)
                    });
                    assert!(
                        hidden[form] == 0 || !seen,
                        "{screen:?}, gap {gap:?}: the {name} at {thing} shows through it"
                    );
                }
                let count = hidden.iter().filter(|hidden| hidden[form] != 0).count();
                assert!(
                    count * 10 > things.len(),
                    "{screen:?}, gap {gap:?}: only {count} of {} are hidden, by the {name} test",
                    things.len()
                );
            }
        }
    }
}
