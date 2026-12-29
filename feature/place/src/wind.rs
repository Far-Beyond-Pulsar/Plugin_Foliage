//! A wind as a source row says it: the level's, or a plant type's own.
//!
//! [`crate::FoliagePlacePass`] makes the wind the frame's foliage sways in of
//! it (`foliage_wind_resolve.wgsl`). Grass blades, stored plants and their
//! impostors all read that one, so what draws the same plant at two distances
//! never moves it in two ways.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// [`Wind`] for the GPU: `Wind` of `foliage_wind.wgsl`, 48 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuWind {
    /// xyz the direction, normalised ([`Wind::to_gpu`] does it: shaders do not),
    /// w the speed between the gusts in m/s.
    pub direction_speed: [f32; 4],
    /// What a gust adds as a share of the wind, gusts per second, unused, how
    /// close the gusts are in 1/m.
    pub gust: [f32; 4],
    /// Unused: the frame's clock moves the gusts.
    pub time_prev_time: [f32; 2],
    /// x: 1 where this wind comes before the others (the level's, or that of a
    /// plant type that opted out of it). y: 1 in the level's, whose gusts are
    /// the frame's (`helio_frame_api::wind`).
    pub _pad: [f32; 2],
}

const _: () = assert!(size_of::<GpuWind>() == 48);

impl Default for GpuWind {
    fn default() -> Self {
        Wind::default().to_gpu()
    }
}

/// A wind as it is authored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wind {
    /// World-space wind direction. Need not be normalised.
    pub direction: Vec3,
    /// The speed between the gusts, m/s.
    pub speed: f32,
    /// What the strongest gust adds, as a multiple of the speed.
    pub gust_amplitude: f32,
    /// Gusts per second, at one place.
    pub gust_frequency: f32,
    /// How close the gusts are, in 1/m. Larger makes them smaller; 0 makes all
    /// plants gust together.
    pub turbulence_scale: f32,
}

impl Default for Wind {
    /// A light breeze along +X.
    fn default() -> Self {
        Self {
            direction: Vec3::X,
            speed: 2.0,
            gust_amplitude: 0.35,
            gust_frequency: 0.15,
            turbulence_scale: 0.05,
        }
    }
}

impl Wind {
    /// The row of it. A direction that is none becomes +X: a NaN would throw
    /// away every plant's vertices.
    pub fn to_gpu(&self) -> GpuWind {
        let dir = self.direction.normalize_or(Vec3::X);
        GpuWind {
            direction_speed: [dir.x, dir.y, dir.z, self.speed],
            gust: [
                self.gust_amplitude,
                self.gust_frequency,
                0.0,
                self.turbulence_scale,
            ],
            time_prev_time: [0.0; 2],
            _pad: [0.0; 2],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Wind;
    use glam::Vec3;

    #[test]
    fn a_row_has_a_unit_direction_whatever_is_authored() {
        for (authored, unit) in [
            (Vec3::new(0.0, 0.0, 3.0), Vec3::Z),
            (Vec3::ZERO, Vec3::X),
            (Vec3::splat(f32::NAN), Vec3::X),
            (Vec3::splat(f32::INFINITY), Vec3::X),
        ] {
            let wind = Wind {
                direction: authored,
                speed: 7.5,
                gust_amplitude: 0.6,
                gust_frequency: 0.2,
                turbulence_scale: 0.08,
            };
            let row = wind.to_gpu();
            assert_eq!(row.direction_speed, unit.extend(7.5).to_array());
            assert_eq!(row.gust, [0.6, 0.2, 0.0, 0.08]);
        }
    }
}

impl From<GpuWind> for crate::FoliageWindRow {
    fn from(v: GpuWind) -> Self {
        bytemuck::cast(v)
    }
}
impl From<crate::FoliageWindRow> for GpuWind {
    fn from(v: crate::FoliageWindRow) -> Self {
        bytemuck::cast(v)
    }
}

// The host row of the wind (`host_rows`, the foliage api's) converts to and
// from this crate's wind record.
#[cfg(feature = "host-rows")]
mod host_rows {
    use super::GpuWind;

    impl From<GpuWind> for helio_foliage_api::host_rows::FoliageWindComponent {
        fn from(value: GpuWind) -> Self {
            crate::FoliageWindRow::from(value).into()
        }
    }

    impl From<helio_foliage_api::host_rows::FoliageWindComponent> for GpuWind {
        fn from(value: helio_foliage_api::host_rows::FoliageWindComponent) -> Self {
            crate::FoliageWindRow::from(value).into()
        }
    }
}
