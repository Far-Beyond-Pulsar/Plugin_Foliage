//! The wind as the foliage passes' row.

use super::*;


impl WindComponent {
    /// The foliage passes' wind row: direction (normalised), speed and
    /// gusts. Its wind clock is zero (the passes read the frame clock); its
    /// `_pad[0]` is 1, the join's mark of a global wind row, and the whole
    /// row is zero while disabled.
    pub fn to_row(&self) -> helio_pass_foliage_place::GpuWind {
        if !self.enabled {
            return bytemuck::Zeroable::zeroed();
        }
        let mut row = helio_pass_foliage_place::Wind {
            direction: glam::Vec3::from_array(self.direction),
            speed: self.speed.max(0.0),
            gust_amplitude: self.gust_amplitude.max(0.0),
            gust_frequency: self.gust_frequency.max(0.0),
            turbulence_scale: self.turbulence_scale.max(0.0),
            ..Default::default()
        }
        .to_gpu();
        row._pad[0] = 1.0;
        row
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_row_is_the_foliage_wind_row_marked_global() {
        let wind = WindComponent {
            direction: [0.0, 0.0, 2.0],
            speed: 5.0,
            ..Default::default()
        };
        let row = wind.to_row();
        assert_eq!(row.direction_speed, [0.0, 0.0, 1.0, 5.0]);
        assert_eq!(row.time_prev_time, [0.0; 2]);
        assert_eq!(row._pad[0], 1.0);
        let calm = WindComponent {
            speed: 0.0,
            ..Default::default()
        };
        assert_eq!(
            calm.to_row()._pad[0],
            1.0,
            "a calm wind is still the level's wind"
        );
        let off = WindComponent {
            enabled: false,
            ..Default::default()
        };
        assert!(bytemuck::bytes_of(&off.to_row()).iter().all(|b| *b == 0));
    }
}
