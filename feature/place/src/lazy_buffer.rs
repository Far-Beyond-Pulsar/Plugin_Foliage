//! Foliage's large buffers, made the first frame the level has foliage and kept from then on.
//!
//! A level with no foliage pays nothing for the blade arena, the visible lists or the boxes,
//! in every view that renders it. Placement, the box expansion and the draws share each
//! buffer through one [`LazyBuffer`]; whoever needs it first makes it, and until placement has
//! made the arena every one of them records nothing. Nothing is freed again: a level that
//! loses its foliage keeps the buffers until the renderer goes, so editing never churns them.

use std::sync::{Arc, OnceLock};

/// A storage buffer of a fixed size that exists only after [`Self::allocate`]. Clones share it.
#[derive(Clone)]
pub struct LazyBuffer(Arc<Inner>);

struct Inner {
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
    buffer: OnceLock<wgpu::Buffer>,
}

impl LazyBuffer {
    /// Describes a buffer of `size` bytes without making it.
    pub fn new(label: &'static str, size: u64, usage: wgpu::BufferUsages) -> Self {
        Self(Arc::new(Inner {
            label,
            size,
            usage,
            buffer: OnceLock::new(),
        }))
    }

    /// Bytes the buffer holds once made (what region layouts derive from).
    pub fn full_size(&self) -> u64 {
        self.0.size
    }

    /// The buffer, once made.
    pub fn get(&self) -> Option<&wgpu::Buffer> {
        self.0.buffer.get()
    }

    /// Makes the buffer if it is not yet made. A new buffer reads as zeroes.
    pub fn allocate(&self, device: &wgpu::Device) -> &wgpu::Buffer {
        self.0.buffer.get_or_init(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.0.label),
                size: self.0.size,
                usage: self.0.usage,
                mapped_at_creation: false,
            })
        })
    }
}

/// The buffer, for a reader that runs only once the level has foliage (a pass past that
/// check, a test reading placement back).
///
/// # Panics
///
/// Before the buffer is made: ask [`LazyBuffer::get`] where that can happen.
impl std::ops::Deref for LazyBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &wgpu::Buffer {
        self.get()
            .expect("foliage records nothing until its buffers exist")
    }
}

/// Whether the level has foliage the large buffers must exist for.
///
/// `source` is the authored source column (its content generation and, once read back,
/// whether a row has a density); `types` is the same answer for the published type table,
/// for hosts that publish it themselves.
///
/// The source column is written only when foliage is, so a changed column whose readback has
/// not arrived counts as present: the first plant draws in the frame it is added. The type
/// table is rewritten on unrelated changes (the join that derives it), so only a confirmed
/// answer counts there.
pub fn foliage_present(source: Option<(u64, Option<bool>)>, types: Option<bool>) -> bool {
    types == Some(true)
        || source.is_some_and(|(generation, live)| generation != 0 && live != Some(false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_without_foliage_allocates_nothing() {
        // Columns registered up front, never written.
        assert!(!foliage_present(Some((0, None)), None));
        assert!(!foliage_present(Some((0, Some(false))), Some(false)));
        // The type table is rewritten by an unrelated change: its answer is pending.
        assert!(!foliage_present(Some((0, Some(false))), None));
        assert!(!foliage_present(None, None));
        assert!(!foliage_present(None, Some(false)));
    }

    #[test]
    fn the_first_plant_allocates_without_waiting_for_a_readback() {
        // The source column was just written; no answer for these contents yet.
        assert!(foliage_present(Some((1, None)), None));
        assert!(foliage_present(Some((7, Some(true))), None));
        // A host that publishes the type table itself.
        assert!(foliage_present(None, Some(true)));
    }

    #[test]
    fn a_written_but_empty_source_column_does_not_allocate() {
        assert!(!foliage_present(Some((3, Some(false))), Some(false)));
    }

    #[test]
    fn a_lazy_buffer_reports_its_size_before_it_exists() {
        let buffer = LazyBuffer::new("test", 4096, wgpu::BufferUsages::STORAGE);
        assert_eq!(buffer.full_size(), 4096);
        assert!(buffer.get().is_none());
        assert!(buffer.clone().get().is_none());
    }
}
