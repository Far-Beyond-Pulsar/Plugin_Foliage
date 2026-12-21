//! The placement's big buffers are created the first frame something binds
//! them: a level with no foliage holds none of their memory (Pulsar-Native#2262).
//!
//! The arena, the visible list and the occurrences' lists are the hundreds of
//! MiB a placement stack would otherwise hold on every level; the passes that
//! bind them do so only while the `foliage_types` table is alive, so the first
//! bind is the first frame foliage exists.

use helio_pass_foliage_place::{FoliagePlacePass, FoliageQuality};

/// A software adapter's device, or `None` where the machine has none.
fn software_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        force_fallback_adapter: true,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()
}

#[test]
fn a_shared_buffer_creates_nothing_until_the_first_use() {
    let Some((device, _queue)) = software_device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: SharedBuffer");
        return;
    };
    let handle = helio_pass_foliage_place::SharedBuffer::new(
        &device,
        "test shared",
        1024,
        wgpu::BufferUsages::STORAGE,
    );
    // A fresh handle is a plan, not an allocation.
    assert!(!handle.created());
    assert_eq!(handle.size(), 1024);
    // The first use creates it, once.
    let first = handle.get();
    assert!(handle.created());
    assert_eq!(first.size(), 1024);
    // Clones are the same buffer: every pass that binds it binds the one.
    let clone = handle.clone();
    assert!(clone.created(), "a clone of a used handle is used");
    assert!(std::ptr::eq(clone.get(), first));
    assert!(std::ptr::eq(handle.get(), first), "no second creation");
}

#[test]
fn the_placement_stack_holds_nothing_on_a_level_with_no_foliage() {
    let Some((device, _queue)) = software_device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: FoliagePlacePass");
        return;
    };
    let stats = helio_core::stats::FrameStats::new(&device);
    let place = FoliagePlacePass::new(&device, FoliageQuality::Medium, &stats);
    // Constructing the pass plans the bands and their buffers; nothing is
    // bound yet (a level with no foliage never binds them), so the big
    // buffers hold no memory.
    assert!(!place.blade_arena.created(), "the arena is uncreated");
    assert!(!place.visible_blades.created(), "the visible list is uncreated");
    assert!(!place.occurrence_blades.created(), "the occurrences are uncreated");
    assert!(!place.occurrence_chains.created(), "the chains are uncreated");
    // The plans are the band plan's sizes: the arena one 16-byte record per
    // slot-slab, the visible list four regions of a million indices.
    let records = place.bands().records();
    assert!(records > 0);
    assert_eq!(place.blade_arena.size(), records * 16);
    assert_eq!(place.visible_blades.size(), 4 * (1 << 20) * 4);
    // The first bind creates the arena — the same buffer for every holder of
    // the handle, at the planned size.
    let arena = place.blade_arena.get();
    assert!(place.blade_arena.created());
    assert_eq!(arena.size(), place.blade_arena.size());
    assert!(std::ptr::eq(place.blade_arena.clone().get(), arena));
}
