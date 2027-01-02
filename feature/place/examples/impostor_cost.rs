//! What a camera asks of the stored plants' impostor drawer, from a stored file alone (no GPU).
//!
//! `cargo run --release -p helio-pass-foliage-place --example impostor_cost -- <file.foliage> <cameras.json>`
//!
//! For each camera of the bench's cameras file it applies the cull's own tests on the CPU (frustum
//! sphere, draw distance, the switch ratio of `representation.wgsl`) and reports: the plants it
//! lists, their sizes on screen in octaves of pixels, the pixels the proxy boxes cover (the
//! fragments the drawer marches, before occlusion), and how far plants nearer than the switch are
//! magnified past the atlas's texels. Nothing here is a model of cost: it is the counts the GPU
//! time has to be divided by. Plants hidden behind terrain or other plants are not removed
//! (the GPU's Hi-Z does that for terrain), so the counts are upper bounds on the listed set.

#![expect(clippy::disallowed_methods)]

use helio_foliage_api::{placed_instance, StoredFoliage};
use serde_json::Value;

const FOV_Y: f64 = std::f64::consts::FRAC_PI_4;
const FAR: f64 = 10_000.0;
const MESH_SWITCH_FULL_RADIUS: f64 = 4.0;

struct View {
    eye: [f64; 3],
    forward: [f64; 3],
}

fn norm(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Default)]
struct Report {
    listed: u64,
    area_px: f64,
    box_area_px: f64,
    /// Plants by size octave: index n holds plants whose diameter is in [2^n, 2^(n+1)) pixels.
    octaves: [u64; 16],
    area_octaves: [f64; 16],
    /// Plants wider than the switch, and the pixels they cover.
    over_switch: u64,
    over_switch_area: f64,
    /// Largest magnification of an atlas texel (diameter over the atlas frame, 256 texels).
    worst_magnification: f64,
    nearest: f64,
    /// Cells whose bounding sphere the frustum keeps.
    cells: u32,
    /// Frustum cells by the distance of their nearest point, in steps of 1 km.
    cells_by_km: [u32; 12],
}

fn analyse(
    layer: &StoredFoliage,
    view: &View,
    view_height: f64,
    aspect: f64,
    switch: f64,
    frame_texels: f64,
) -> Report {
    let up_hint = if view.forward[1].abs() > 0.99 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let right = norm(cross(view.forward, up_hint));
    let up = cross(right, view.forward);
    let tan_y = (FOV_Y * 0.5).tan();
    let tan_x = tan_y * aspect;
    let proj11 = 1.0 / tan_y;
    let mut report = Report {
        nearest: f64::MAX,
        ..Default::default()
    };
    for cell in &layer.cells {
        if cell.count > 0 {
            let half = f64::from(cell.edge) * 0.5;
            let rise = f64::from(cell.top_y - cell.min_y) * 0.5;
            let c = [
                (f64::from(cell.coord[0]) + 0.5) * f64::from(cell.edge),
                f64::from(cell.min_y) + rise,
                (f64::from(cell.coord[1]) + 0.5) * f64::from(cell.edge),
            ];
            let radius = (2.0 * half * half + rise * rise).sqrt();
            let d = [c[0] - view.eye[0], c[1] - view.eye[1], c[2] - view.eye[2]];
            let (z, x, y) = (dot(d, view.forward), dot(d, right), dot(d, up));
            let side = (1.0 + tan_x * tan_x).sqrt();
            let vertical = (1.0 + tan_y * tan_y).sqrt();
            if !(z + radius < 0.1
                || z - radius > FAR
                || x.abs() - tan_x * z > radius * side
                || y.abs() - tan_y * z > radius * vertical)
            {
                report.cells += 1;
                let away = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() - radius;
                report.cells_by_km[((away.max(0.0) / 1000.0) as usize).min(11)] += 1;
            }
        }
        for index in 0..cell.count {
            let placed =
                placed_instance(cell, &layer.instances, index).expect("a plant of the cell");
            let info = &layer.types[placed.kind as usize];
            let scale = f64::from(placed.stretch());
            let reach = f64::from(info.radius).max(f64::from(info.height) * 0.5) * scale;
            let rise = placed.axes[1].map(|v| f64::from(v) * f64::from(info.height) * 0.5);
            let centre = [
                placed.position[0] + rise[0],
                placed.position[1] + rise[1],
                placed.position[2] + rise[2],
            ];
            let d = [
                centre[0] - view.eye[0],
                centre[1] - view.eye[1],
                centre[2] - view.eye[2],
            ];
            let (z, x, y) = (dot(d, view.forward), dot(d, right), dot(d, up));
            if z + reach < 0.1 || z - reach > FAR {
                continue;
            }
            // Side planes: the sphere may not lie wholly outside.
            let side = (1.0 + tan_x * tan_x).sqrt();
            let vertical = (1.0 + tan_y * tan_y).sqrt();
            if x.abs() - tan_x * z > reach * side || y.abs() - tan_y * z > reach * vertical {
                continue;
            }
            let away = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let width = switch * (reach / MESH_SWITCH_FULL_RADIUS).min(1.0);
            let diameter = if away <= reach {
                1.0e9
            } else {
                reach * proj11 * view_height / away
            };
            let diameter = diameter.min(1.0e5);
            report.listed += 1;
            report.nearest = report.nearest.min(away);
            // The proxy box: its footprint is about the sphere's disc (radius `reach`), the box
            // hugging a tree that is taller than wide, so its projected area is the plant's
            // height times its width.
            let h_px = f64::from(info.height) * scale * proj11 * view_height * 0.5 / away.max(0.1);
            let w_px =
                f64::from(info.radius) * scale * 2.0 * proj11 * view_height * 0.5 / away.max(0.1);
            let area = (std::f64::consts::FRAC_PI_4 * diameter * diameter)
                .min(view_height * view_height * aspect * 4.0);
            report.area_px += area;
            report.box_area_px += (h_px * w_px).min(view_height * view_height * aspect * 4.0);
            let octave = (diameter.max(1.0).log2().floor() as usize).min(15);
            report.octaves[octave] += 1;
            report.area_octaves[octave] += area;
            // `width` is the switch width, `diameter` the sphere's width: the atlas frame holds
            // the sphere in `frame_texels` texels, so one atlas texel is this many pixels.
            if diameter > width {
                report.over_switch += 1;
                report.over_switch_area += area;
            }
            report.worst_magnification = report.worst_magnification.max(diameter / frame_texels);
        }
    }
    report
}

fn main() {
    let mut args = std::env::args().skip(1);
    let file = args.next().expect("the .foliage file");
    let cameras: Value = serde_json::from_slice(
        &std::fs::read(args.next().expect("the cameras json")).expect("cameras"),
    )
    .expect("json");
    let layer =
        StoredFoliage::decode(&std::fs::read(&file).expect("foliage file")).expect("decode");
    println!(
        "{} plants, {} cells, {} types",
        layer.plants(),
        layer.cells.len(),
        layer.types.len()
    );
    for (i, t) in layer.types.iter().enumerate() {
        println!(
            "  type {i}: radius {:.1} m, height {:.1} m, {}",
            t.radius, t.height, t.mesh
        );
    }
    let (height, aspect, switch, frame_texels) = (1440.0, 16.0 / 9.0, 512.0, 256.0);
    let mut views: Vec<(String, View)> = Vec::new();
    for (name, c) in cameras["paths"].as_object().expect("paths") {
        let p: Vec<f64> = c["p"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let look = [
            c["look"][0].as_f64().unwrap(),
            c["look"][1].as_f64().unwrap(),
        ];
        let pitch = c["pitch"].as_f64().unwrap();
        let yaw = look[0].atan2(-look[1]);
        views.push((
            name.clone(),
            View {
                eye: [p[0], p[1], p[2]],
                forward: [
                    yaw.sin() * pitch.cos(),
                    pitch.sin(),
                    -yaw.cos() * pitch.cos(),
                ],
            },
        ));
    }
    for i in [0usize, 100, 200, 300, 400, 500] {
        let w: Vec<f64> = cameras["walk"][i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let yaw = w[3].atan2(-w[4]);
        let pitch = 0.05f64;
        views.push((
            format!("walk{i}"),
            View {
                eye: [w[0], w[1], w[2]],
                forward: [
                    yaw.sin() * pitch.cos(),
                    pitch.sin(),
                    -yaw.cos() * pitch.cos(),
                ],
            },
        ));
    }
    println!("view {height} px high, switch {switch} px, atlas frame {frame_texels} texels");
    for (name, view) in views {
        let r = analyse(&layer, &view, height, aspect, switch, frame_texels);
        let screen = height * height * aspect;
        println!(
            "{name}: listed {} (before occlusion), nearest {:.1} m, sphere area {:.2} screens, box area {:.2} screens, \
             {} cells in the frustum, {} plants over the switch cover {:.2} screens, worst texel magnification {:.1}x",
            r.listed,
            r.nearest,
            r.area_px / screen,
            r.box_area_px / screen,
            r.cells,
            r.over_switch,
            r.over_switch_area / screen,
            r.worst_magnification
        );
        println!("    frustum cells by km of distance: {:?}", r.cells_by_km);
        let line: Vec<String> = (0..16)
            .filter(|&n| r.octaves[n] > 0)
            .map(|n| {
                format!(
                    "{}px:{}({:.2})",
                    1u32 << n,
                    r.octaves[n],
                    r.area_octaves[n] / screen
                )
            })
            .collect();
        println!("    octaves (plants, screens covered): {}", line.join(" "));
    }
}
