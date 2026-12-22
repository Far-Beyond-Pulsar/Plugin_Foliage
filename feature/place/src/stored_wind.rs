//! The level's wind as the stored plants' passes read it, for the plant tier of the wind: the whole
//! plant leaning about its base (`helio_foliage_stored_sway`).
//!
//! There is one wind: the row the foliage placement resolves each frame from the level's wind column
//! ([`crate::FoliagePlacePass`]), which its grass moves in. [`StoredWind`] hands that buffer to the
//! stored passes. They rewrite their rows each frame only while it blows, so it also carries whether
//! it does, read back from the resolved row a frame or two late: without a wind the rows are kept and
//! every plant stands as authored.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Bytes of the resolved wind row (`Wind` of the foliage wind snippet).
pub const RESOLVED_WIND_BYTES: u64 = 48;
/// Where the row holds its base speed (`direction_speed.w`).
const SPEED_AT: usize = 12;

#[derive(Default)]
struct Held {
    buffer: Option<wgpu::Buffer>,
    blowing: bool,
}

/// The resolved wind, shared by the pass that resolves it and the passes that lean plants in it.
#[derive(Clone, Default)]
pub struct StoredWind(Arc<Mutex<Held>>);

impl StoredWind {
    /// Offers the resolved row's buffer (a storage buffer of [`RESOLVED_WIND_BYTES`]).
    pub fn offer(&self, buffer: &wgpu::Buffer) {
        self.held().buffer = Some(buffer.clone());
    }

    /// Whether the row last read back had a speed.
    pub fn set_blowing(&self, blowing: bool) {
        self.held().blowing = blowing;
    }

    fn held(&self) -> std::sync::MutexGuard<'_, Held> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// What one stored pass leans its plants by: the wind and `foliage.stored_sway`.
pub struct StoredSway {
    wind: StoredWind,
    strength: f32,
    /// A still wind, bound where none is offered.
    still: wgpu::Buffer,
}

impl StoredSway {
    /// Nothing leans.
    pub fn off(device: &wgpu::Device) -> Self {
        Self::new(device, StoredWind::default(), 0.0)
    }

    /// Plants lean in `wind`, `strength` times the model's sway (0: not at all).
    pub fn new(device: &wgpu::Device, wind: StoredWind, strength: f32) -> Self {
        Self {
            wind,
            strength: if strength.is_finite() {
                strength.max(0.0)
            } else {
                0.0
            },
            still: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Stored Foliage Still Wind"),
                size: RESOLVED_WIND_BYTES,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }

    /// The wind row the pass's shader binds.
    pub fn buffer(&self) -> wgpu::Buffer {
        self.wind
            .held()
            .buffer
            .clone()
            .unwrap_or_else(|| self.still.clone())
    }

    fn leaning(&self) -> bool {
        self.strength > 0.0 && self.wind.held().blowing
    }

    /// The uniform `stored_lean` reads: the wind clock `time` and the previous frame's, and the
    /// strength. All zero while nothing leans, so the pass's inputs do not change with the clock.
    pub fn clock(&self, time: f32, time_delta: f32) -> [f32; 4] {
        if self.leaning() {
            [time, time - time_delta.max(0.0), self.strength, 0.0]
        } else {
            [0.0; 4]
        }
    }

    /// The most a plant leans this frame (metres a metre of height), for the cull's bounds.
    pub fn lean_bound(&self) -> f32 {
        if self.leaning() {
            helio_foliage_api::STORED_SWAY_MAX_LEAN
        } else {
            0.0
        }
    }
}

/// The resolving pass's side: offers the buffer and reads back whether it blows.
pub(crate) struct WindReadback {
    wind: StoredWind,
    pool: helio_core::gpu_cache::ReadbackPool,
    /// The copy in flight, whether it is mapped, whether its mapping was asked for.
    pending: Option<(helio_core::gpu_cache::PooledBuffer, Arc<AtomicBool>, bool)>,
}

impl WindReadback {
    pub(crate) fn new(wind: StoredWind, resolved: &wgpu::Buffer) -> Self {
        wind.offer(resolved);
        Self {
            wind,
            pool: helio_core::gpu_cache::ReadbackPool::new("Stored Foliage Wind Readback"),
            pending: None,
        }
    }

    /// Takes what an earlier frame's copy holds once it is mapped.
    pub(crate) fn follow(&mut self) {
        let Some((buffer, ready, mapping)) = self.pending.as_mut() else {
            return;
        };
        if !*mapping {
            buffer.map_read(Arc::clone(ready));
            *mapping = true;
        } else if ready.load(Ordering::Acquire) {
            let speed = buffer
                .slice(..RESOLVED_WIND_BYTES)
                .get_mapped_range()
                .map(|view| {
                    f32::from_le_bytes([
                        view[SPEED_AT],
                        view[SPEED_AT + 1],
                        view[SPEED_AT + 2],
                        view[SPEED_AT + 3],
                    ])
                })
                .unwrap_or(0.0);
            buffer.unmap();
            self.pending = None;
            self.wind.set_blowing(speed > 0.0);
        }
    }

    /// Copies the row just resolved, one copy in flight at a time.
    pub(crate) fn copy(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut helio_core::CommandRecorder<'_>,
        resolved: &wgpu::Buffer,
    ) {
        if self.pending.is_none() {
            let buffer = self.pool.get(device, RESOLVED_WIND_BYTES);
            encoder.copy_buffer_to_buffer(resolved, 0, &buffer, 0, RESOLVED_WIND_BYTES);
            self.pending = Some((buffer, Arc::new(AtomicBool::new(false)), false));
        }
    }

    /// The level has no wind column.
    pub(crate) fn none(&mut self) {
        self.wind.set_blowing(false);
    }
}
