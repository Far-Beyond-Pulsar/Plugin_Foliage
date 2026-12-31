//! Grass turned off and on again stands where it stood, blade for blade.
//!
//! The whole deferred graph on a real device: a type that loses its density and gets it
//! back is another change of the type table, so every tile is placed again. Where the
//! tufts go must not follow how many changes there were.

#[path = "../common.rs"]
mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use helio::{
    required_experimental_features, required_wgpu_features, required_wgpu_limits, Camera, Renderer,
    RendererBuilder, RendererConfig,
};
use helio_pass_foliage_place::host_rows::FoliageTypeComponent;
use helio_pass_foliage_place::{
    FoliageSettings, FoliageTypeRow, GpuFoliageType, TileRing, TileState, FOLIAGE_PLACE,
};
use pulsar_scenedb::{Entity, SceneDb};

const SIZE: [u32; 2] = [320, 180];
const DENSITY: f32 = 6.0;
/// Bytes of a tile header and of a blade record.
const TILE: usize = size_of::<helio_pass_foliage_place::GpuFoliageTile>();
const BLADE: usize = size_of::<helio_pass_foliage_place::GpuBladeInstance>();

/// Every tile's records (band, tile coordinate), sorted: they land in any order.
type Placed = BTreeMap<(usize, u32, u32), Vec<Vec<u8>>>;

struct Meadow {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    renderer: Renderer,
    scene: SceneDb,
    grass: Entity,
    view: wgpu::TextureView,
}

fn grass(density: f32) -> FoliageTypeComponent {
    let mut grass = GpuFoliageType {
        density,
        slope_range: [-1.0, 1.0],
        ..GpuFoliageType::default()
    };
    grass.set_blades_per_tuft([4, 8]);
    FoliageTypeComponent::from(FoliageTypeRow::from(grass))
}

impl Meadow {
    fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(helio::wgpu_instance_descriptor());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: required_wgpu_features(adapter.features()),
            required_limits: required_wgpu_limits(adapter.limits()),
            experimental_features: required_experimental_features(adapter.features()),
            ..Default::default()
        }))
        .ok()?;
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let mut scene = common::new_scene_db_with_gpu_mirror(&device, &queue);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut config = RendererConfig::new(SIZE[0], SIZE[1], format);
        let settings = config.features.edit::<FoliageSettings>();
        settings.enabled = true;
        settings.range = Some(40.0);
        settings.tufts_per_m2 = Some(DENSITY);
        let renderer = RendererBuilder::new(config.clone(), common::scene_db_handle(&scene))
            .with_external_device()
            .with_graph(common::preset())
            .build(device.clone(), queue.clone(), SIZE[0], SIZE[1], format);
        let entity = scene.world.spawn();
        scene.world.insert(entity, grass(DENSITY));
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&Default::default());
        Some(Self {
            device,
            queue,
            renderer,
            scene,
            grass: entity,
            view,
        })
    }

    fn frame(&mut self) {
        let camera = Camera::perspective_look_at(
            glam::Vec3::new(0.0, 1.7, 0.0),
            glam::Vec3::new(0.0, 1.5, -1.0),
            glam::Vec3::Y,
            std::f32::consts::FRAC_PI_4,
            SIZE[0] as f32 / SIZE[1] as f32,
            0.1,
            1000.0,
        );
        common::flush_scene_db(&self.scene, &self.queue);
        self.renderer.render(&camera, &self.view).unwrap();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    fn set_density(&mut self, density: f32) {
        self.scene.world.insert(self.grass, grass(density));
    }

    fn read(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |mapped| mapped.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let bytes = staging.slice(..).get_mapped_range().unwrap().to_vec();
        bytes
    }

    /// What the first ring was last placed for: it moves when the type table does.
    fn generation(&self) -> u32 {
        let place = self.renderer.offered(FOLIAGE_PLACE).unwrap();
        let place = place.lock();
        place.rings()[0].generation()
    }

    /// The records of every tile, or `None` while some are still to be placed.
    fn placed(&self) -> Option<Placed> {
        let place = self.renderer.offered(FOLIAGE_PLACE).unwrap();
        let place = place.lock();
        // Made with the first grass.
        let arena = place.blade_arena.get()?;
        if place.rings().iter().any(TileRing::waiting) {
            return None;
        }
        let bands = *place.bands();
        let (tiles, arena) = (self.read(&place.tile_table), self.read(arena));
        let mut placed = Placed::new();
        for (slot, tile) in tiles.chunks_exact(TILE).enumerate() {
            let word = |at: usize| u32::from_le_bytes(tile[at..at + 4].try_into().unwrap());
            match TileState::from_u32(word(24)) {
                Some(TileState::Resident) => {}
                Some(TileState::Placing) => return None,
                _ => continue,
            }
            let band = bands.band_of_slot(slot as u32).unwrap();
            let (first, count) = (word(8) as usize, word(12) as usize);
            let mut blades: Vec<Vec<u8>> = arena[first * BLADE..(first + count) * BLADE]
                .chunks_exact(BLADE)
                .map(<[u8]>::to_vec)
                .collect();
            blades.sort();
            placed.insert((band, word(0), word(4)), blades);
        }
        placed
            .values()
            .any(|blades| !blades.is_empty())
            .then_some(placed)
    }

    /// Draws until the grass has been placed for a type table other than that of
    /// `before`.
    fn grown(&mut self, before: Option<u32>) -> Placed {
        let started = Instant::now();
        loop {
            self.frame();
            if before != Some(self.generation()) {
                if let Some(placed) = self.placed() {
                    return placed;
                }
            }
            assert!(
                started.elapsed() < Duration::from_secs(600),
                "the grass was not placed in ten minutes"
            );
        }
    }
}

#[test]
fn grass_turned_off_and_on_stands_where_it_stood() {
    let Some(mut meadow) = Meadow::new() else {
        eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: grass placed again");
        return;
    };
    let first = meadow.grown(None);
    let before = meadow.generation();
    // A few frames for the pass to see that it is gone: it reads the table back.
    meadow.set_density(0.0);
    for _ in 0..8 {
        meadow.frame();
    }
    meadow.set_density(DENSITY);
    let again = meadow.grown(Some(before));
    assert_eq!(first.len(), again.len(), "tiles");
    let moved = first
        .iter()
        .filter(|(tile, blades)| again.get(*tile) != Some(*blades))
        .count();
    assert_eq!(moved, 0, "of {} tiles, the grass moved", first.len());
}
