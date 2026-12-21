//! A GPU buffer created the first time a pass needs it, shared by every pass
//! that binds it.

use std::sync::{Arc, OnceLock};

/// A GPU buffer created on first use and shared by every pass that binds or
/// writes it.
///
/// Placement sizes its arena and lists from the band plan, but a level with
/// no foliage never places: the `foliage_types` column is what says foliage
/// is there, and every pass binds these buffers only while it is alive (each
/// pass's own gate, the same liveness the placement work runs under). So the
/// big buffers stay uncreated until the first frame foliage exists — a level
/// without any holds none of their memory — and whichever pass needs one
/// first creates it.
///
/// One size for the pass's lifetime: the band table fixes the slots and the
/// slabs, so a buffer is never resized, only created once. Cloning a handle
/// is cheap (an `Arc`): the producer and every consumer hold the same
/// buffer.
#[derive(Clone)]
pub struct SharedBuffer {
    device: wgpu::Device,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
    buffer: Arc<OnceLock<wgpu::Buffer>>,
}

impl SharedBuffer {
    /// A handle to a buffer of `size` bytes and `usage`, created by the
    /// first [`Self::get`].
    pub fn new(
        device: &wgpu::Device,
        label: &'static str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Self {
        Self {
            device: device.clone(),
            label,
            size,
            usage,
            buffer: Arc::new(OnceLock::new()),
        }
    }

    /// The buffer, created the first time this is called.
    pub fn get(&self) -> &wgpu::Buffer {
        self.buffer.get_or_init(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: self.size.max(4),
                usage: self.usage,
                mapped_at_creation: false,
            })
        })
    }

    /// The buffer's size, whether it exists or not.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Whether the buffer has been created yet. False while nothing has
    /// bound it: a level with no foliage never gets here.
    pub fn created(&self) -> bool {
        self.buffer.get().is_some()
    }
}