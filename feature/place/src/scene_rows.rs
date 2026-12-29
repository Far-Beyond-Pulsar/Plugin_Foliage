//! Foliage's scene rows (a row join, see `helio_scene_join::RowJoin`): a
//! foliage volume's source row holds a record per plant type, and feeds three
//! tables, each taking the records whose type has a density (word 0): the types, packed; the layers, packed (a
//! world-aligned square centred on the owner); and the one wind row the
//! foliage passes read: the first plant type's own wind, under the
//! level's global wind, under the first plant type that opts out of
//! the global wind (its wind's `_pad[0]`).
use helio_scene_join::{placement::*, BufferKey, Placement, RowJoin, RowJoinKeys, RowTable};

use helio_foliage_api::{GLOBAL_WIND_MARK_WORD, WIND_SOURCE_ROW_BYTES};

/// Records of a volume's source row, a plant type each.
const RECORDS: u32 = helio_foliage_api::FOLIAGE_VOLUME_PLANT_TYPES as u32;
/// A foliage volume's records.
const FOLIAGE_SOURCE_ROW_BYTES: u64 = size_of::<helio_foliage_api::FoliageSourceRecords>() as u64;
/// Words of a foliage type row ([`crate::GpuFoliageType`]).
const FOLIAGE_TYPE_WORDS: u32 = (std::mem::size_of::<crate::GpuFoliageType>() / 4) as u32;
/// Words of a wind row.
const WIND_WORDS: u32 = (size_of::<helio_foliage_api::FoliageWindRow>() / 4) as u32;
/// A record's wind `_pad[0]` (36 + 10): 1 when the type
/// opts out of the global wind.
const FOLIAGE_OWN_WIND_WORD: u32 = FOLIAGE_TYPE_WORDS + 4 + 10;
/// Foliage types the join publishes. Placement draws each candidate's type
/// from the live leading rows, so the table's capacity costs only a short
/// per-workgroup scan.
pub const MAX_FOLIAGE_TYPES: u32 = 64;

/// A layer: a world-aligned square centred on its owner (`rows_layers.wgsl`).
const LAYERS_PLACEMENT: Placement = Placement::new(
    helio_foliage_api::FOLIAGE_LAYERS.name(),
    include_str!("../shaders/rows_layers.wgsl"),
)
.from_owner();

pub const FOLIAGE_TYPES_KEY: BufferKey = helio_foliage_api::FOLIAGE_TYPES.key();
pub const FOLIAGE_LAYERS_KEY: BufferKey = helio_foliage_api::FOLIAGE_LAYERS.key();
pub const FOLIAGE_WIND_KEY: BufferKey = helio_foliage_api::FOLIAGE_WIND.key();

/// The epoch of a `helio_frame_api::wind::WindRow`: 0 where there is no wind.
const LEVEL_WIND_EPOCH_WORD: u32 = 11;

/// Where foliage's source rows live.
#[derive(Clone, Copy, Debug)]
pub struct FoliageRowSources {
    pub foliage: BufferKey,
    /// The level's wind rows (`helio_foliage_api::WIND_SOURCE_ROW_BYTES`).
    pub wind: BufferKey,
    /// What is said of the level's wind and its gusts
    /// (`helio_frame_api::wind::WindRow`).
    pub level_wind: BufferKey,
}

/// Foliage's row join.
pub fn scene_rows(device: &wgpu::Device, keys: RowJoinKeys, sources: FoliageRowSources) -> RowJoin {
    RowJoin::new(
        device,
        "FoliageRows",
        keys,
        vec![
            RowTable::new(
                "Foliage Rows Types",
                FOLIAGE_TYPES_KEY,
                sources.foliage,
                FOLIAGE_SOURCE_ROW_BYTES,
                FOLIAGE_TYPE_WORDS,
                GATE_HIDDEN,
            )
            .records(RECORDS)
            .packed(MAX_FOLIAGE_TYPES)
            .slice(0, FOLIAGE_TYPE_WORDS)
            .gated_on(0),
            RowTable::new(
                "Foliage Rows Layers",
                FOLIAGE_LAYERS_KEY,
                sources.foliage,
                FOLIAGE_SOURCE_ROW_BYTES,
                (size_of::<helio_foliage_api::FoliageLayerRow>() / 4) as u32,
                GATE_HIDDEN,
            )
            .records(RECORDS)
            .placed_by(LAYERS_PLACEMENT)
            .packed(crate::MAX_FOLIAGE_LAYERS)
            .slice(FOLIAGE_TYPE_WORDS, 0)
            .gated_on(0),
            RowTable::new(
                "Foliage Rows Wind",
                FOLIAGE_WIND_KEY,
                sources.foliage,
                FOLIAGE_SOURCE_ROW_BYTES,
                WIND_WORDS,
                GATE_HIDDEN,
            )
            .records(RECORDS)
            .packed(1)
            .slice(FOLIAGE_TYPE_WORDS + 4, WIND_WORDS)
            .gated_on(0)
            .over(
                RowTable::new(
                    "Foliage Rows Global Wind",
                    FOLIAGE_WIND_KEY,
                    sources.wind,
                    WIND_SOURCE_ROW_BYTES,
                    WIND_WORDS,
                    0,
                )
                .gated_on(GLOBAL_WIND_MARK_WORD),
            )
            .over(
                RowTable::new(
                    "Foliage Rows Own Wind",
                    FOLIAGE_WIND_KEY,
                    sources.foliage,
                    FOLIAGE_SOURCE_ROW_BYTES,
                    WIND_WORDS,
                    GATE_HIDDEN,
                )
                .records(RECORDS)
                .slice(FOLIAGE_TYPE_WORDS + 4, WIND_WORDS)
                .gated_on(FOLIAGE_OWN_WIND_WORD),
            ),
            RowTable::new(
                "Level Wind",
                helio_frame_api::wind::LEVEL.key(),
                sources.level_wind,
                size_of::<helio_frame_api::wind::WindRow>() as u64,
                (size_of::<helio_frame_api::wind::WindRow>() / 4) as u32,
                0,
            )
            .packed(1)
            .gated_on(LEVEL_WIND_EPOCH_WORD),
        ],
    )
}
