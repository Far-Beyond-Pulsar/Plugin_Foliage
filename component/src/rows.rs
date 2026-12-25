//! The GPU half of the foliage: its source rows, the join that places them, the passes that draw it and their settings.

use super::*;

use crate::{MAX_PLANT_TYPES, PlantType, plant};
use pulsar_scenedb::gpu::{GpuMirrorHandle, SceneGpuStore};
use pulsar_scenedb_derive::SceneStore;

/// Where the foliage components' source rows live.
pub const FOLIAGE_SOURCES_BUFFER: &str = helio_foliage_api::FOLIAGE_SOURCES.name();

/// Words of one plant record: the foliage type row (32), the layer (4), the wind (12).
pub const PLANT_RECORD_WORDS: usize = 48;

/// A foliage volume's procedural plant types as the passes' rows: a record per type, each
/// the foliage type row (density, size, slope and altitude ranges, LOD distances and wind
/// response; the interaction stiffness, material and kind/flags words; the colour and
/// ground mask; blades a tuft, lean, curve, fall, tip colour and patches), its layer (half
/// extent, infinite-extent flag, altitude min and max) and its wind row. The record of a
/// disabled type, of a disabled volume or of a kind that is not procedural is zero, which
/// the join skips (it places only records with a density).
///
/// The layer is a world-aligned square centred on the owner. The foliage passes grow every
/// type in every layer and read one wind row: the first type that opts out of the global
/// wind (its wind's `_pad[0]`, word 46 of the record, is 1), else the level's global wind,
/// else the first type's own wind. So with several plant types their types share their
/// layers and one wind applies to all of them.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "foliage_sources")]
pub struct FoliageSourceRow {
    #[gpu]
    pub records: [[u32; PLANT_RECORD_WORDS]; MAX_PLANT_TYPES],
}

/// The level's global wind: the foliage passes' wind row
/// (`helio_pass_foliage_place::GpuWind`, bit for bit: direction and speed,
/// gusts, an unused clock and the global mark in word 10). A disabled
/// wind's row is zero, which the join skips.
#[derive(SceneStore, bytemuck::Pod, bytemuck::Zeroable, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[gpu(layout = packed, buffer = "wind_sources")]
pub struct GlobalWindSourceRow {
    #[gpu]
    pub wind: [f32; 12],
}

/// `bytes`, which must be exactly a `T`, as a `T`.
fn read<T: bytemuck::Pod>(bytes: &[u8]) -> T {
    bytemuck::pod_read_unaligned(bytes)
}

impl FoliageSourceRow {
    pub fn of(volume: &crate::FoliageVolume) -> Self {
        let mut row: Self = bytemuck::Zeroable::zeroed();
        if !volume.enabled {
            return row;
        }
        let plants = volume.plants.iter().filter(|plant| plant.general.enabled);
        for (record, plant) in row.records.iter_mut().zip(plants) {
            let Some(foliage_type) = plant.type_row() else {
                continue;
            };
            let layer = [
                plant.placement.layer_extent,
                if plant.placement.has_infinite_extent {
                    1.0
                } else {
                    0.0
                },
                plant.placement.altitude_min,
                plant.placement.altitude_max,
            ];
            let wind = plant::row::wind(plant);
            *record = read(
                &[
                    bytemuck::bytes_of(&foliage_type),
                    bytemuck::bytes_of(&layer),
                    bytemuck::bytes_of(&wind),
                ]
                .concat(),
            );
        }
        row
    }
}

impl GlobalWindSourceRow {
    pub fn of(wind: &WindComponent) -> Self {
        read(bytemuck::bytes_of(&wind.to_row()))
    }
}

macro_rules! derived_row {
    ($authored:ty, $row:ty, $dispatch:ident, $clear:ident) => {
        fn $dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
            // SAFETY: SceneDB reaches this only through the authored
            // component's own `ComponentId`, with a pointer to a live value.
            let authored = unsafe { &*(data as *const $authored) };
            pulsar_scenedb::gpu::write_derived_row(
                mirror,
                row,
                &<$row>::of(authored),
                is_new_insert,
            );
        }

        fn $clear(mirror: &GpuMirrorHandle, row: u32) {
            pulsar_scenedb::gpu::clear_derived_row::<$row>(mirror, row);
        }

        pulsar_scenedb::pulsar_reflection::inventory::submit! {
            pulsar_scenedb::gpu::GpuMirrorRegistration {
                component_id: pulsar_scenedb::component_id::<$authored>,
                dispatch: $dispatch,
            }
        }

        pulsar_scenedb::pulsar_reflection::inventory::submit! {
            pulsar_scenedb::gpu::GpuClearRegistration {
                component_id: pulsar_scenedb::component_id::<$authored>,
                clear: $clear,
            }
        }
    };
}

derived_row!(
    crate::FoliageVolume,
    FoliageSourceRow,
    foliage_dispatch,
    foliage_clear
);

derived_row!(
    WindComponent,
    GlobalWindSourceRow,
    wind_dispatch,
    wind_clear
);

/// Registers the foliage and wind source rows (the scene rows' columns).
pub fn register_columns(store: &mut SceneGpuStore, device: &std::sync::Arc<wgpu::Device>) {
    FoliageSourceRow::register_gpu_columns_growable(store, 8, device);
    // A stored layer's packed plants and cells, uploaded once per file (content-interned).
    crate::stored::FoliageVolume::register_gpu_columns_growable(store, 8, device);
    GlobalWindSourceRow::register_gpu_columns_growable(store, 2, device);
}

/// The plugin's row join: places the foliage types, their layers and the
/// wind rows (`helio_pass_foliage_place::scene_rows`).
pub fn derivation(
    device: &wgpu::Device,
    keys: helio_scene_join::RowJoinKeys,
) -> Box<dyn helio_scene_join::SceneDerivation> {
    let key = helio_scene_join::BufferKey::of;
    Box::new(helio_pass_foliage_place::scene_rows::scene_rows(
        device,
        keys,
        helio_pass_foliage_place::FoliageRowSources {
            foliage: key(FOLIAGE_SOURCES_BUFFER),
            wind: key(helio_foliage_api::WIND_SOURCES_BUFFER),
        },
    ))
}

/// The foliage passes' one wind (as the join picks it): a plant type's own wind when one
/// opts out of the global wind, else the level's global wind, else the types' own.
/// Approximated by the fastest candidate at the deciding level. Foliage in a wind faster
/// than calm keeps a realtime viewport drawing.
pub fn foliage_in_wind(world: &World) -> bool {
    use pulsar_scene_model::attachments;
    let plants: Vec<&PlantType> = world
        .query::<&crate::FoliageVolume>()
        .filter(|(instance, volume)| volume.enabled && attachments::is_enabled(world, *instance))
        .flat_map(|(_, volume)| volume.plants.iter())
        .filter(|plant| plant.general.enabled && plant.procedural_kind().is_some())
        .collect();
    if plants.is_empty() {
        return false;
    }
    let own_speed = |plant: &PlantType| {
        if plant.wind.wind_enabled {
            plant.wind.wind_speed
        } else {
            0.0
        }
    };
    let opted_out: Vec<f32> = plants
        .iter()
        .filter(|plant| !plant.wind.use_global_wind)
        .map(|plant| own_speed(plant))
        .collect();
    if !opted_out.is_empty() {
        return opted_out.iter().any(|speed| *speed > 0.0);
    }
    let global = world
        .query::<&WindComponent>()
        .find(|(instance, wind)| wind.enabled && attachments::is_enabled(world, *instance))
        .map(|(_, wind)| wind.speed);
    match global {
        Some(speed) => speed > 0.0,
        None => plants.iter().any(|plant| own_speed(plant) > 0.0),
    }
}

/// Foliage's features: placement (before the G-buffer) and its drawer.
pub fn render_features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new().with(helio_pass_foliage_gbuffer::FoliageFeature)
}

/// The features' settings from the project's foliage settings: those the graph is built with, and where its
/// passes read the live ones every frame (`helio_pass_foliage_place::StoredLive`).
pub fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use helio_pass_foliage_place::{StoredLive, StoredLiveValues};
    let mut config = config.with_feature(project_foliage_settings());
    config.features.insert_scaled(|scale| {
        StoredLive::from_source(move || {
            StoredLiveValues::from(&project_foliage_settings()).at_scale(scale)
        })
    });
    config
}

/// The project's foliage settings now (resolved again only after a project setting changed).
pub(crate) fn project_foliage_settings() -> helio_pass_foliage_place::FoliageSettings {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    helio_pass_foliage_place::FoliageSettings::from_settings(&project_settings::resolved(
        &helio_pass_foliage_place::FOLIAGE,
    ))
}

// The join reads rows of these sizes.
const _: () = assert!(
    size_of::<FoliageSourceRow>() as u64 == helio_pass_foliage_place::scene_rows::FOLIAGE_SOURCE_ROW_BYTES
);
const _: () = assert!(
    size_of::<GlobalWindSourceRow>() as u64 == helio_foliage_api::WIND_SOURCE_ROW_BYTES
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_have_the_documented_word_counts() {
        assert_eq!(
            std::mem::size_of::<FoliageSourceRow>(),
            48 * 4 * MAX_PLANT_TYPES
        );
        assert_eq!(std::mem::size_of::<GlobalWindSourceRow>(), 12 * 4);
        assert_eq!(
            std::mem::size_of::<helio_pass_foliage_place::components::FoliageTypeRow>(),
            32 * 4
        );
        assert_eq!(
            std::mem::size_of::<helio_pass_foliage_place::components::FoliageWindRow>(),
            12 * 4
        );
        assert_eq!(
            std::mem::size_of::<FoliageSourceRow>() as u64,
            helio_pass_foliage_place::scene_rows::FOLIAGE_SOURCE_ROW_BYTES
        );
        assert_eq!(
            std::mem::size_of::<GlobalWindSourceRow>() as u64,
            helio_foliage_api::WIND_SOURCE_ROW_BYTES
        );
    }

    #[test]
    fn a_volume_holds_a_record_a_procedural_type() {
        let mut volume = crate::FoliageVolume::default();
        volume.enabled = true;
        let mut plant = PlantType::default();
        plant.general.density = 12.0;
        plant.placement.layer_extent = 25.0;
        let mut off = PlantType::default();
        off.general.enabled = false;
        let mut stored = PlantType::default();
        stored.kind = crate::MESH_PLANT_KIND.to_string();
        volume.plants = vec![off, plant.clone(), stored];
        let row = FoliageSourceRow::of(&volume);
        let foliage_type = plant.type_row().expect("blades are procedural");
        let type_bytes = bytemuck::bytes_of(&foliage_type);
        assert_eq!(&bytemuck::bytes_of(&row.records[0])[..type_bytes.len()], type_bytes);
        assert_eq!(row.records[0][0], 12.0_f32.to_bits(), "density first: the join's gate");
        assert_eq!(row.records[0][32], 25.0_f32.to_bits(), "the layer after the type");
        assert!(row.records[1].iter().all(|word| *word == 0), "a stored kind is no record");
        volume.enabled = false;
        let row = FoliageSourceRow::of(&volume);
        assert!(bytemuck::bytes_of(&row).iter().all(|byte| *byte == 0));
    }
}
