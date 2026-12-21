//! The foliage stack the registrar builds (`foliage_passes`) holds no
//! placement memory on a level with no foliage (Pulsar-Native#2262): the
//! arena, the visible list and the occurrences' lists are created the first
//! frame something binds them, and the draws bind them only while the
//! `foliage_types` table is alive.

use helio_pass_foliage_gbuffer::feature::foliage_passes;
use helio_pass_foliage_place::FoliageSettings;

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
fn the_stack_holds_no_placement_memory_until_foliage_exists() {
    let Some((device, _queue)) = software_device() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: foliage stack");
        return;
    };
    let stats = helio_core::stats::FrameStats::new(&device);
    let settings = FoliageSettings::default();
    let passes =
        foliage_passes(&device, &settings, &stats, helio_core::ViewDescription::PRIMARY);
    // The whole stack is built — placement, the two draws, the two box
    // expansions — and nothing is bound: no level foliage. The big buffers
    // hold no memory.
    assert!(!passes.place.blade_arena.created(), "the arena is uncreated");
    assert!(!passes.place.visible_blades.created(), "the visible list is uncreated");
    assert!(!passes.place.occurrence_blades.created(), "the occurrences are uncreated");
    assert!(!passes.place.occurrence_chains.created(), "the chains are uncreated");
    // The arena is the band plan's: one 16-byte record per slot-slab, per eye
    // set (the settings keep one portal eye beside the camera's).
    let records = passes.place.bands().records();
    let eye_sets = 1 + settings.portal_eyes.min(4);
    assert!(records > 0);
    assert_eq!(
        passes.place.blade_arena.size(),
        records * u64::from(eye_sets) * 16
    );
    // The first bind creates it — once, for every holder of the handle.
    let arena = passes.place.blade_arena.get();
    assert!(passes.place.blade_arena.created());
    assert_eq!(arena.size(), passes.place.blade_arena.size());
    assert!(std::ptr::eq(passes.place.blade_arena.clone().get(), arena));
}
