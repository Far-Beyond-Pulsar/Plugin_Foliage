//! One stored plant: the packed record, how a cell's records say which way a
//! plant is turned ([`StoredForm`]), and the plant in world terms
//! ([`PlacedInstance`]).
//!
//! ```text
//! form     slots  bytes  holds                                  written for
//! Tilted     1     16    yaw, then two tilts to 30 degrees      upright plants; every older file
//! Slope      1     16    two tilts to 30 degrees, then yaw      a cell with a leaning plant
//! Free       2     32    any matrix (`MeshInstanceRecord`)      hanging, stretched, mirrored plants
//! ```
//!
//! The form is a cell's, not a plant's, so a shader that has the cell knows how
//! long its records are; the few free plants of a square of ground get a cell of
//! their own beside it, and only they pay for the second slot.
//!
//! `Tilted` applies the tilts outside the yaw (`Rx * Ry * Rz`): at a yaw of 90
//! degrees both turn the plant about the same axis, so a lean the other way
//! cannot be written. `Slope` is the order a level's rotation has (`Ry * Rx * Rz`),
//! which holds every lean at every yaw.

use bytemuck::{Pod, Zeroable};
use glam::{EulerRot, Mat3, Quat, Vec3};
use helio_mesh_api::MeshInstanceRecord;

use crate::StoredCell;

/// The largest tilt a one-slot record keeps, in degrees, either way.
pub const MAX_TILT_DEGREES: f32 = 30.0;
/// Scale is kept in steps of `1 / SCALE_STEPS`, up to `65535 / SCALE_STEPS`.
pub const SCALE_STEPS: f32 = 2048.0;
/// How far (relative) the axes of a plant may be from one length and square to
/// each other for a one-slot record, which holds one scale.
const UNIFORM_TOLERANCE: f32 = 0.005;

/// One stored plant: where it stands in its cell, how it is turned and
/// scaled, and which type it is. 16 bytes; the same layout in WGSL
/// ([`crate::STORED_SNIPPET`]). In a [`StoredForm::Free`] cell a second slot
/// follows it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StoredInstance {
    /// East-west position: 0 is the cell's west edge, 65535 its east edge.
    pub x: u16,
    /// North-south position, as `x`.
    pub z: u16,
    /// Height: 0 is the cell's lowest plant ([`StoredCell::min_y`]), 65535
    /// its highest.
    pub y: u16,
    /// Turn about the vertical axis, in 65536ths of a turn. Free: the low half
    /// of the last word of the plant's [`MeshInstanceRecord`].
    pub yaw: u16,
    /// Tilt about the x and z axes: -127..=127 spans `MAX_TILT_DEGREES` either
    /// way. Free: the high half of that word.
    pub tilt: [i8; 2],
    /// Uniform scale in `1 / SCALE_STEPS`. Free: the most the plant is
    /// stretched along any direction, rounded up.
    pub scale: u16,
    /// Index into the file's type table.
    pub kind: u16,
    /// Free bits for variation (a seed): the tint of a plant.
    pub variant: u16,
}

const _: () = assert!(std::mem::size_of::<StoredInstance>() == 16);
// SAFETY: plain integers, no padding (the size assert above), every bit pattern valid.
unsafe impl pulsar_scenedb::Pod for StoredInstance {}

/// How the plants of a cell are turned. See the module doc.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum StoredForm {
    #[default]
    Tilted = 0,
    Slope = 1,
    Free = 2,
}

/// Where the form sits in [`StoredCell::first`].
const FORM_SHIFT: u32 = 30;

impl StoredForm {
    /// 16-byte slots a plant takes.
    pub fn slots(self) -> u32 {
        if self == Self::Free {
            2
        } else {
            1
        }
    }
}

impl StoredCell {
    /// What [`StoredCell::first`] holds for plants of `form` from slot `slot`.
    pub(crate) fn pack_first(form: StoredForm, slot: u32) -> u32 {
        assert!(slot >> FORM_SHIFT == 0, "a layer holds at most 2^30 slots");
        slot | (form as u32) << FORM_SHIFT
    }

    /// The form's bits as they are, of a file not checked yet.
    pub(crate) fn form_bits(&self) -> u32 {
        self.first >> FORM_SHIFT
    }

    /// How its plants are turned (a decoded file has no other bits).
    pub fn form(&self) -> StoredForm {
        match self.form_bits() {
            0 => StoredForm::Tilted,
            1 => StoredForm::Slope,
            _ => StoredForm::Free,
        }
    }

    /// This cell with `count` plants from slot `slot`, for a reader that lays cells out itself. With
    /// none, the cull visits nothing of it.
    pub fn placed_at(&self, slot: u32, count: u32) -> StoredCell {
        StoredCell {
            first: StoredCell::pack_first(self.form(), slot),
            count,
            ..*self
        }
    }

    /// The slot its first plant starts at.
    pub fn first_slot(&self) -> u32 {
        self.first & ((1 << FORM_SHIFT) - 1)
    }

    /// The slot after its last plant.
    pub fn end_slot(&self) -> Option<u32> {
        self.count
            .checked_mul(self.form().slots())?
            .checked_add(self.first_slot())
    }

    /// Every slot of its plants in `instances`; none where they do not reach that far.
    pub(crate) fn held<'a>(&self, instances: &'a [StoredInstance]) -> &'a [StoredInstance] {
        let end = self.end_slot().map_or(0, |end| end as usize);
        instances
            .get(self.first_slot() as usize..end)
            .unwrap_or_default()
    }

    /// The first slots of its plants, in order.
    pub fn records<'a>(
        &self,
        instances: &'a [StoredInstance],
    ) -> impl Iterator<Item = &'a StoredInstance> + 'a {
        let first = self.first_slot() as usize;
        let slots = self.form().slots() as usize;
        instances
            .get(first..first + self.count as usize * slots)
            .unwrap_or_default()
            .iter()
            .step_by(slots)
    }

    /// How far its plants reach past the box of their bases and `top_y`, for the widest type
    /// `spread` (a type's radius over its height, at least a half), and how much of that is for
    /// not standing upright (`stored_cell_margin` and `stored_cell_lean` in `stored_visible.wgsl`).
    pub fn margin(&self, spread: f32) -> f32 {
        let lean = match self.form() {
            StoredForm::Tilted => 0.0,
            StoredForm::Slope => 0.35,
            StoredForm::Free => 0.5,
        };
        (spread + lean) * ((self.top_y - self.min_y) * 1.001 + 0.05).max(0.0)
    }
}

/// A plant in world terms: what a writer takes and a reader gives back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedInstance {
    pub kind: u16,
    /// World position of the plant's base, metres.
    pub position: [f64; 3],
    /// What the plant's x, y and z axes are in the world, scale included: any
    /// turn, stretch or mirror.
    pub axes: [[f32; 3]; 3],
    pub variant: u16,
}

impl PlacedInstance {
    /// A plant turned by `rotation`, then `scale` along its own axes (negative: mirrored).
    pub fn new(kind: u16, position: [f64; 3], rotation: Quat, scale: Vec3) -> Self {
        let axes = Mat3::from_quat(rotation) * Mat3::from_diagonal(scale);
        Self {
            kind,
            position,
            axes: axes.to_cols_array_2d(),
            variant: 0,
        }
    }

    /// A plant that stands upright, turned about the vertical.
    pub fn upright(kind: u16, position: [f64; 3], yaw_degrees: f32, scale: f32) -> Self {
        Self::new(
            kind,
            position,
            Quat::from_rotation_y(yaw_degrees.to_radians()),
            Vec3::splat(scale),
        )
    }

    /// The matrix from the plant's mesh to the world, without the position.
    pub fn matrix(&self) -> Mat3 {
        Mat3::from_cols_array_2d(&self.axes)
    }

    /// The most the plant is stretched along any direction: exact where its axes are square to each
    /// other, else a bound (the largest row of the axes' products).
    pub fn stretch(&self) -> f32 {
        let m = self.matrix();
        let products = m.transpose() * m;
        (0..3)
            .map(|i| products.row(i).abs().element_sum())
            .fold(0.0, f32::max)
            .sqrt()
    }

    /// Turn, scale, and pitch and roll in degrees where a one-slot record holds the plant:
    /// one scale, not mirrored, leaning no farther than [`MAX_TILT_DEGREES`].
    fn slope(&self) -> Option<Slope> {
        let m = self.matrix();
        let scale = m.determinant().max(0.0).cbrt();
        if !(scale.is_finite() && scale > 0.0) {
            return None;
        }
        let turn = m * (1.0 / scale);
        let off = turn.transpose() * turn - Mat3::IDENTITY;
        if off
            .to_cols_array()
            .iter()
            .any(|v| v.abs() > 2.0 * UNIFORM_TOLERANCE)
        {
            return None;
        }
        let (yaw, pitch, roll) = Quat::from_mat3(&turn).normalize().to_euler(EulerRot::YXZ);
        let tilt = [pitch.to_degrees(), roll.to_degrees()];
        // Half a step over the limit still rounds to it.
        let most = MAX_TILT_DEGREES * (1.0 + 0.5 / 127.0);
        (tilt.iter().all(|t| t.abs() <= most)).then_some(Slope { yaw, tilt, scale })
    }

    /// The form a plant needs; [`StoredForm::Tilted`] only for one that stands upright.
    pub(crate) fn form(&self) -> StoredForm {
        match self.slope() {
            Some(slope) if slope.steps() == [0, 0] => StoredForm::Tilted,
            Some(_) => StoredForm::Slope,
            None => StoredForm::Free,
        }
    }
}

/// A plant as a one-slot record holds it: yaw in radians, tilts in degrees.
struct Slope {
    yaw: f32,
    tilt: [f32; 2],
    scale: f32,
}

impl Slope {
    fn steps(&self) -> [i8; 2] {
        self.tilt
            .map(|t| (t / MAX_TILT_DEGREES * 127.0).round().clamp(-127.0, 127.0) as i8)
    }
}

fn quantize(value: f64, low: f64, high: f64) -> u16 {
    if high <= low {
        return 0;
    }
    (((value - low) / (high - low)).clamp(0.0, 1.0) * 65535.0).round() as u16
}

/// Appends the record of `p` (one slot or two) to `out`. `form` holds the plant: its own
/// ([`PlacedInstance::form`]), or `Slope` for an upright one.
pub(crate) fn pack(
    p: &PlacedInstance,
    cell: &StoredCell,
    form: StoredForm,
    out: &mut Vec<StoredInstance>,
) {
    let edge = f64::from(cell.edge);
    let west = f64::from(cell.coord[0]) * edge;
    let north = f64::from(cell.coord[1]) * edge;
    let mut head = StoredInstance {
        x: quantize(p.position[0], west, west + edge),
        z: quantize(p.position[2], north, north + edge),
        y: quantize(p.position[1], f64::from(cell.min_y), f64::from(cell.max_y)),
        kind: p.kind,
        variant: p.variant,
        ..Default::default()
    };
    if form != StoredForm::Free {
        if let Some(slope) = p.slope() {
            head.yaw = ((slope.yaw / std::f32::consts::TAU).rem_euclid(1.0) * 65536.0).round()
                as u32 as u16;
            head.tilt = slope.steps();
            head.scale = (slope.scale * SCALE_STEPS).round().clamp(0.0, 65535.0) as u16;
        }
        out.push(head);
        return;
    }
    // A plant larger than the scale holds is drawn at the largest it does, as in the other forms.
    let most = 65535.0 / SCALE_STEPS;
    let stretch = p.stretch();
    let fit = if stretch > most { most / stretch } else { 1.0 };
    let axes = p.axes.map(|axis| axis.map(|v| v * fit));
    // An axis that is no number draws nothing.
    let record = MeshInstanceRecord::new([0.0; 3], axes, p.variant as u8).unwrap_or_default();
    let words: [u32; 8] = bytemuck::cast(record);
    head.yaw = words[7] as u16;
    head.tilt = bytemuck::cast((words[7] >> 16) as u16);
    // Rounding an axis to 1/32767 may lengthen it by that much.
    head.scale = (stretch * fit * SCALE_STEPS * (1.0 + 1.0 / 16384.0))
        .ceil()
        .clamp(0.0, 65535.0) as u16;
    out.push(head);
    out.push(bytemuck::cast([words[3], words[4], words[5], words[6]]));
}

/// The plant `index` of `cell` in world terms: what a reader that holds the records and cells
/// (a layer component, not a whole [`crate::StoredFoliage`]) takes one plant out with. `None` past
/// the cell's plants.
pub fn placed_instance(
    cell: &StoredCell,
    instances: &[StoredInstance],
    index: u32,
) -> Option<PlacedInstance> {
    if index >= cell.count {
        return None;
    }
    let form = cell.form();
    let slot = (cell.first_slot() + index * form.slots()) as usize;
    let record = instances.get(slot)?;
    let edge = f64::from(cell.edge);
    let along = |q: u16, low: f64, span: f64| low + f64::from(q) / 65535.0 * span;
    let axes = if form == StoredForm::Free {
        let axes: [u32; 4] = bytemuck::cast(*instances.get(slot + 1)?);
        let last = u32::from(record.yaw) | u32::from(bytemuck::cast::<_, u16>(record.tilt)) << 16;
        let words = [0, 0, 0, axes[0], axes[1], axes[2], axes[3], last];
        bytemuck::cast::<_, MeshInstanceRecord>(words).columns()
    } else {
        let tilt = record
            .tilt
            .map(|t| (f32::from(t) / 127.0 * MAX_TILT_DEGREES).to_radians());
        let (rx, ry, rz) = (
            Mat3::from_rotation_x(tilt[0]),
            Mat3::from_rotation_y(f32::from(record.yaw) / 65536.0 * std::f32::consts::TAU),
            Mat3::from_rotation_z(tilt[1]),
        );
        let turn = if form == StoredForm::Slope {
            ry * rx * rz
        } else {
            rx * ry * rz
        };
        (turn * (f32::from(record.scale) / SCALE_STEPS)).to_cols_array_2d()
    };
    Some(PlacedInstance {
        kind: record.kind,
        position: [
            along(record.x, f64::from(cell.coord[0]) * edge, edge),
            along(
                record.y,
                f64::from(cell.min_y),
                f64::from(cell.max_y - cell.min_y),
            ),
            along(record.z, f64::from(cell.coord[1]) * edge, edge),
        ],
        axes,
        variant: record.variant,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StoredFoliage, StoredType};
    use proptest::prelude::*;

    /// `placed` through a layer and back.
    fn stored(placed: PlacedInstance) -> (StoredForm, PlacedInstance) {
        let types = vec![StoredType {
            radius: 2.0,
            height: 5.0,
            ..Default::default()
        }];
        let layer = StoredFoliage::build(128.0, types, [placed]);
        let read = StoredFoliage::decode(&layer.encode()).unwrap();
        assert_eq!(read, layer);
        let placed = read.iter_placed().next().unwrap();
        (read.cells[0].form(), placed)
    }

    /// The farthest any corner of a one metre cube is from where it belongs.
    fn miss(a: &PlacedInstance, b: &PlacedInstance) -> f32 {
        let corner =
            |i: u32| Vec3::from_array([0, 1, 2].map(|b| if i >> b & 1 == 0 { -1.0 } else { 1.0 }));
        (0..8)
            .map(|i| (a.matrix() * corner(i) - b.matrix() * corner(i)).length())
            .fold(0.0, f32::max)
    }

    /// Rotations all over the sphere, evenly enough: a spiral of axes at several angles.
    fn rotations() -> impl Iterator<Item = Quat> {
        (0..60).flat_map(|i| {
            let y = 1.0 - (i as f32 + 0.5) / 30.0;
            let around = i as f32 * 2.399_963;
            let r = (1.0 - y * y).sqrt();
            let axis = Vec3::new(r * around.cos(), y, r * around.sin());
            (0..13)
                .map(move |k| Quat::from_axis_angle(axis, k as f32 / 12.0 * std::f32::consts::PI))
        })
    }

    #[test]
    fn stretch_and_mirror_come_back() {
        for (i, turn) in rotations().enumerate() {
            for scale in [
                Vec3::new(1.0, 1.5, 0.7),
                Vec3::new(-1.0, 1.0, 1.0),
                Vec3::new(-0.4, 2.0, 1.1),
            ] {
                let placed = PlacedInstance::new(0, [10.0, 3.0, 20.0], turn, scale);
                let (form, back) = stored(placed);
                assert_eq!(form, StoredForm::Free);
                assert!(
                    miss(&placed, &back) < 0.0003,
                    "{i} {scale}: {}",
                    miss(&placed, &back)
                );
                assert_eq!(back.matrix().determinant() < 0.0, scale.x < 0.0);
                assert!((placed.stretch() - scale.abs().max_element()).abs() < 0.002);
            }
        }
    }

    /// The scale of a free record bounds how far any point of the plant moves from its base.
    #[test]
    fn a_free_records_scale_bounds_its_plant() {
        let mut cell = StoredCell {
            edge: 128.0,
            max_y: 1.0,
            ..Default::default()
        };
        cell.first = StoredCell::pack_first(StoredForm::Free, 0);
        cell.count = 1;
        let sheared = [[1.0, 0.2, 0.0], [0.4, 1.7, -0.3], [0.0, 0.5, 0.6]];
        for (axes, most) in [
            (sheared, 2.2),
            ([[50.0, 0.0, 0.0], [0.0, 60.0, 0.0], [0.0, 0.0, 1.0]], 32.0),
        ] {
            let placed = PlacedInstance {
                axes,
                ..PlacedInstance::upright(0, [1.0; 3], 0.0, 1.0)
            };
            let mut records = Vec::new();
            pack(&placed, &cell, StoredForm::Free, &mut records);
            let back = placed_instance(&cell, &records, 0).unwrap().matrix();
            let bound = f32::from(records[0].scale) / SCALE_STEPS;
            for turn in rotations() {
                let along = turn * Vec3::X;
                assert!((back * along).length() <= bound, "{along}");
            }
            assert!(bound <= most, "{bound}");
        }
    }

    /// What the old order loses: at a yaw of 90 degrees both tilts turn the plant about one axis, so
    /// a plant on a slope that leans the other way cannot be written. The slope form holds it in the
    /// same 16 bytes.
    #[test]
    fn a_lean_at_a_yaw_of_ninety_degrees_is_kept() {
        let yaw = Quat::from_rotation_y(90f32.to_radians());
        for lean in [Vec3::X, Vec3::Z] {
            // Turned about the vertical, then leaned 20 degrees towards `lean`.
            let turn = Quat::from_rotation_arc(
                Vec3::Y,
                Quat::from_axis_angle(Vec3::Y.cross(lean), 20f32.to_radians()) * Vec3::Y,
            ) * yaw;
            let placed = PlacedInstance::new(0, [10.0, 3.0, 20.0], turn, Vec3::ONE);
            let (form, back) = stored(placed);
            assert_eq!(form, StoredForm::Slope);
            let degrees =
                |p: &PlacedInstance| p.matrix().y_axis.angle_between(turn * Vec3::Y).to_degrees();
            assert!(degrees(&back) < 0.3, "{lean}: {}", degrees(&back));
            // The nearest of every tilt the old order writes at that yaw.
            let cell = StoredCell {
                edge: 128.0,
                count: 1,
                ..Default::default()
            };
            let nearest = (-127..=127i8)
                .step_by(4)
                .flat_map(|x| (-127..=127i8).step_by(4).map(move |z| [x, z]))
                .map(|tilt| {
                    let record = StoredInstance {
                        yaw: 16384,
                        tilt,
                        scale: 2048,
                        ..Default::default()
                    };
                    degrees(&placed_instance(&cell, &[record], 0).unwrap())
                })
                .fold(f32::MAX, f32::min);
            if lean == Vec3::X {
                assert!(nearest > 19.0, "the old order lost all of it: {nearest}");
            } else {
                assert!(nearest < 1.0, "{nearest}");
            }
        }
    }

    /// Upright plants of a layer keep one slot each in the old form; the free ones of the same square
    /// of ground get a cell of their own.
    #[test]
    fn only_free_plants_pay_for_a_second_slot() {
        let at = |i: f64| [i, 0.0, 5.0];
        let standing =
            (0..10).map(|i| PlacedInstance::upright(0, at(f64::from(i)), 40.0 * i as f32, 1.0));
        let hanging = (0..3).map(|i| {
            PlacedInstance::new(
                0,
                at(20.0 + f64::from(i)),
                Quat::from_rotation_x(2.5),
                Vec3::ONE,
            )
        });
        let types = vec![StoredType {
            radius: 2.0,
            height: 5.0,
            ..Default::default()
        }];
        let upright = StoredFoliage::build(128.0, types.clone(), standing.clone());
        let mixed = StoredFoliage::build(128.0, types, standing.chain(hanging));
        assert_eq!(
            mixed.instances[..10],
            upright.instances[..],
            "the same records"
        );
        assert_eq!(mixed.cells[0], upright.cells[0], "in the same cell");
        assert_eq!(
            (mixed.cells.len(), mixed.instances.len(), mixed.plants()),
            (2, 16, 13)
        );
        assert_eq!(StoredFoliage::decode(&mixed.encode()).as_ref(), Ok(&mixed));
    }

    /// Any turn: about the vertical only, leaning within what one slot holds, or anywhere.
    fn any_turn() -> impl Strategy<Value = Quat> {
        use std::f32::consts::PI;
        let tilt = MAX_TILT_DEGREES.to_radians();
        prop_oneof![
            (-PI..PI).prop_map(Quat::from_rotation_y),
            (-PI..PI, -tilt..=tilt, -tilt..=tilt).prop_map(|(yaw, x, z)| Quat::from_euler(
                EulerRot::YXZ,
                yaw,
                x,
                z
            )),
            prop::array::uniform4(-1.0f32..1.0)
                .prop_filter("too short to be a direction", |v| {
                    v.iter().map(|x| x * x).sum::<f32>() > 0.01
                })
                .prop_map(|v| Quat::from_array(v).normalize()),
        ]
    }

    /// Where a plant stands from the others (east, up, north), how it is turned and its scale.
    fn any_plant() -> impl Strategy<Value = ([f64; 3], Quat, f32)> {
        (
            (-200.0f64..200.0, -1000.0f64..1000.0, -200.0f64..200.0).prop_map(<[f64; 3]>::from),
            any_turn(),
            0.1f32..16.0,
        )
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        /// Position to half a step of the cell; turn and scale to what the plant's form holds.
        #[test]
        fn any_plants_position_and_rotation_come_back(
            edge in 1.0f32..1024.0,
            origin in (-100_000.0f64..100_000.0, -100_000.0f64..100_000.0),
            plants in prop::collection::vec(any_plant(), 1..8),
        ) {
            let placed: Vec<_> = (0u16..)
                .zip(&plants)
                .map(|(variant, &([x, y, z], turn, scale))| PlacedInstance {
                    variant,
                    ..PlacedInstance::new(0, [origin.0 + x, y, origin.1 + z], turn, Vec3::splat(scale))
                })
                .collect();
            let types = vec![StoredType {
                radius: 2.0,
                height: 5.0,
                ..Default::default()
            }];
            let layer = StoredFoliage::build(edge, types, placed.clone());
            let read = StoredFoliage::decode(&layer.encode()).unwrap();
            prop_assert_eq!(&read, &layer);
            prop_assert_eq!(read.plants(), placed.len());

            let heights = placed.iter().map(|p| p.position[1]);
            let span = heights.clone().fold(f64::MIN, f64::max) - heights.fold(f64::MAX, f64::min);
            let across = f64::from(edge) * 0.5 / 65535.0 + 1.0e-6;
            // Heights are counted from `f32` ends.
            let up = span * 0.5 / 65535.0 + 2.0e-4;
            for back in read.iter_placed() {
                let index = usize::from(back.variant);
                let (want, scale) = (&placed[index], plants[index].2);
                for (axis, most) in [across, up, across].into_iter().enumerate() {
                    let error = (back.position[axis] - want.position[axis]).abs();
                    prop_assert!(error <= most, "axis {axis} off by {error}, allowed {most}");
                }
                let most = if want.form() == StoredForm::Free {
                    // Axes in 1/32767 of the next power of two.
                    2.0e-4 * scale + 1.0e-5
                } else {
                    // Two tilts in 127ths of 30 degrees and the scale in 1/2048, at a corner.
                    3f32.sqrt() * (0.0043 * scale + 0.00025)
                };
                let error = miss(want, &back);
                prop_assert!(error <= most, "{:?}: off by {error}, allowed {most}", want.form());
            }
        }
    }
}
