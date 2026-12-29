//! The wind as the foliage passes' row.

use super::*;

impl WindComponent {
    /// The foliage passes' wind row, of the wind that it is now: direction
    /// (normalised), speed and gusts, marked as the level's (`GpuWind::_pad`). The whole row is zero
    /// while disabled.
    pub fn to_row(&self) -> helio_pass_foliage_place::GpuWind {
        if !self.enabled {
            return bytemuck::Zeroable::zeroed();
        }
        let now = self.now();
        let mut row = helio_pass_foliage_place::Wind {
            direction: now.velocity.normalize_or(glam::Vec3::X),
            speed: now.velocity.length(),
            gust_amplitude: now.gust_amplitude,
            gust_frequency: now.gust_frequency,
            turbulence_scale: self.turbulence_scale.max(0.0),
        }
        .to_gpu();
        row._pad = [1.0; 2];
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
        assert_eq!(row._pad, [1.0; 2]);
        let calm = WindComponent {
            speed: 0.0,
            ..Default::default()
        };
        assert_eq!(
            calm.to_row()._pad[0],
            1.0,
            "a calm wind is still the level's wind"
        );
        let stormy = WindComponent {
            weathers: Some(glam::Vec3::new(0.0, 0.0, -10.0)),
            ..wind.clone()
        };
        let row = stormy.to_row();
        assert_eq!(row.direction_speed, [0.0, 0.0, -1.0, 10.0]);
        assert_eq!(stormy.now().gust_frequency, 0.5, "twice as fast");
        let own = WindComponent {
            follows_weather: false,
            ..stormy
        };
        assert_eq!(own.to_row().direction_speed, wind.to_row().direction_speed);
        let off = WindComponent {
            enabled: false,
            ..Default::default()
        };
        assert!(bytemuck::bytes_of(&off.to_row()).iter().all(|b| *b == 0));
    }
}
