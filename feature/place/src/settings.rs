//! The foliage feature's settings: what a renderer config carries for it
//! (`RendererConfig::features`) and the node builds read, and their host
//! description ([`FOLIAGE`], as `helio_settings` describes the renderer's):
//! engines build their settings UI from it and read the values back
//! through it.

use helio_settings::{choice, integer, number, pick, toggle, Choice, Group, Resolved};

use crate::FoliageQuality;

/// How much foliage to place, and how far.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoliageSettings {
    /// Build the foliage passes. A scene with no `foliage_types` rows pays
    /// nothing for this being on.
    pub enabled: bool,
    /// Densest ground in tufts per square metre, or `None` for the default.
    pub tufts_per_m2: Option<f32>,
    /// Blades per tuft, or `None` for the default.
    pub blades_per_tuft: Option<f32>,
    /// The quality preset: default range, density multiplier, near LOD
    /// distance scale and cull granularity.
    pub quality: FoliageQuality,
    /// Metres foliage reaches, or `None` for the quality preset's. Bands of
    /// tiles (`plan_bands`) carry it out there.
    pub range: Option<f32>,
    /// Places besides the camera's foliage keeps resident for what portals
    /// show (`helio_portal_api::PORTAL_LIVE_CHAINS`): each holds its own
    /// tile rings, about the arena's memory again. 0: foliage shows only
    /// where the camera's rings reach.
    pub portal_eyes: u32,
    /// Times the quality's density, 0.1 to 1: thins foliage without moving
    /// its range or LOD distances.
    pub density_scale: f32,
    /// Times the quality's near LOD distances, 0.25 to 2.
    pub lod_distance_scale: f32,
    /// Stored plants drawn as impostors: when more of them are on screen than the rows the budget
    /// holds, drop the smallest by a stable rank and enlarge the survivors to keep their coverage
    /// (instead of dropping the farthest). Off: the farthest past the budget are not drawn.
    pub thin_distant_impostors: bool,
    /// Memory the impostor rows of stored plants may take, in MiB: 212 bytes a plant drawn.
    pub impostor_row_budget_mb: u32,
    /// Depth bands the stored impostors are drawn in, nearest first (1 to 8): the depth test rejects the
    /// boxes behind what a nearer band covered. 1: one draw a slot, nothing ordered by depth.
    pub impostor_depth_bands: u32,
    /// Cut the depth bands so each holds about the same summed screen width of plants (finer order among the
    /// big near ones), instead of the same number of plants.
    pub impostor_band_balance: bool,
    /// The stored expansion's workgroup memory is not cleared by the driver before its stages, which write
    /// what they read of it themselves.
    pub stored_fast_workgroups: bool,
    /// Entries the list of visible stored plants holds, in thousands (16 bytes each); plants past it are
    /// dropped and counted.
    pub stored_list_capacity_k: u32,
    /// Shadow face builds in a row needing under a quarter of the shadow casters' rows before they shrink;
    /// 0: never.
    pub stored_shadow_row_shrink_builds: u32,
    /// Frames in a row the impostor rows must be more than four times the need before they shrink to it;
    /// 0: they never shrink.
    pub impostor_row_shrink_frames: u32,
    /// Stored plants cast the sun's shadows at the far cascades (the static layer), through the impostor
    /// shadow caster. Off: they cast none and cost nothing.
    pub stored_shadows: bool,
    /// Memory the shadow casters' rows may take, in MiB (the same 212 bytes a plant as the drawn rows).
    pub stored_shadow_row_budget_mb: u32,
    /// Stored plants cast the sun's shadow through the impostor feature's per-pixel tracer (each plant's
    /// atlas marched along the ray to the sun, as the references do), instead of into the sun's faces
    /// (or as well, [`Self::stored_traced_in_maps`]). Used when the impostors trace
    /// (`impostors.traced_shadows`); the faces take them otherwise.
    pub stored_traced_shadows: bool,
    /// While the stored plants are traced and rays shadow the sun's surfaces (`shadows.sun_mode`), they are
    /// also drawn into the sun's cached shadow faces, which then only the maps' other readers sample (the
    /// volumetric fog's shafts, flare occlusion, transparent surfaces). Never while the maps shadow the
    /// surfaces: the traced term and the maps would shade them twice ([`crate::stored_sun_shadows`]).
    pub stored_traced_in_maps: bool,
    /// Most stored plants one build of the tracer's grid lists, in thousands (64 bytes a plant).
    pub stored_traced_casters_k: u32,
    /// The stored impostors are drawn in two steps: the nearest depth bands, then the later bands less
    /// the plants a depth pyramid of this frame's depth proves hidden (`StoredLatePass`). Nothing that
    /// would have shown is dropped. Off by default: a new path, and the depth test already rejects the
    /// hidden boxes' fragments, so what it saves is their vertex work and raster.
    pub stored_occlusion: bool,
    /// Percent of the depth bands drawn before the test (at least one band, leaving one to test).
    pub stored_occlusion_early_percent: u32,
    /// The stored plants' list and impostor rows are kept while the camera, the pools and the settings hold,
    /// and the near geometry's rows likewise, instead of being made again every frame.
    pub stored_reuse_lists: bool,
    /// Stored plants narrower than this many pixels on screen are kept in proportion to their area
    /// and the kept ones enlarged to that width, before the rows run out (the reference's size
    /// schedule). 0: off, every plant drawn.
    pub stored_thin_pixels: u32,
    /// Stored far plants narrower than this many pixels (each at its own size within a quarter of it) are
    /// drawn as points by compute from the atlas's mean look, with no row, box or march. 0: off.
    pub far_point_pixels: u32,
    /// Placements Clade plants (plants drawn as their twig and leaf placements, `pulsar.meshes`) draw a
    /// frame, nearest plants first; the farthest plants past it draw with the classic drawer, which keeps
    /// their look at the cost of a mesh draw. 0: no limit.
    pub clade_max_placements: u32,
    /// Stored plants inside the impostor switch draw as real geometry from their records (the
    /// classic G-buffer drawer), dissolving into their impostors over the switch's band. Off: they
    /// draw as impostors at every distance.
    pub near_geometry: bool,
    /// Most plants drawn as real geometry at once: past it the farthest go back to their impostors
    /// (the near limit tightens while a frame is over it, and loosens when it is not).
    pub near_max_plants: u32,
    /// A leaf cut-out of a near plant is tested against a threshold hashed from the surface's
    /// position (keeps its coverage when minified, needs the temporal pass) instead of the
    /// material's fixed one.
    pub near_hashed_alpha: bool,
    /// Near plants follow the ground they stand on: the traced scene's ground under a 3 x 3 grid across each
    /// near plant lifts its vertices (fading out over its first metre), where a plant is placed on one flat plane.
    /// Needs ray queries and a mesh flagged `foliage_ground`; off: the plane.
    pub near_ground_conform: bool,
    /// The light a painted blade lets through from behind, a multiple of its colour (the frame's two-sided
    /// transmission, bounded by energy: colour and light through together never above one). 0: opaque blades.
    pub blade_transmission: f32,
}

impl Default for FoliageSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            tufts_per_m2: None,
            blades_per_tuft: None,
            quality: FoliageQuality::Medium,
            range: None,
            portal_eyes: 1,
            density_scale: 1.0,
            lod_distance_scale: 1.0,
            thin_distant_impostors: false,
            impostor_row_budget_mb: 256,
            impostor_depth_bands: 8,
            impostor_band_balance: false,
            stored_fast_workgroups: true,
            stored_list_capacity_k: 4096,
            stored_shadow_row_shrink_builds: 32,
            impostor_row_shrink_frames: 600,
            stored_shadows: true,
            stored_shadow_row_budget_mb: 256,
            stored_traced_shadows: true,
            stored_traced_in_maps: true,
            stored_traced_casters_k: 1024,
            stored_occlusion: false,
            stored_occlusion_early_percent: 50,
            stored_reuse_lists: true,
            stored_thin_pixels: 0,
            far_point_pixels: 2,
            clade_max_placements: 4096,
            near_geometry: true,
            near_max_plants: 8192,
            near_hashed_alpha: true,
            near_ground_conform: true,
            blade_transmission: 1.0,
        }
    }
}

/// The quality tiers [`FoliageQuality`] maps.
const QUALITY_TIERS: &[Choice] = &[
    choice("low", "Low"),
    choice("medium", "Medium"),
    choice("high", "High"),
    choice("ultra", "Ultra"),
];

/// What a depth band holds the same amount of ([`FoliageSettings::impostor_band_balance`]).
const BAND_BALANCE: &[Choice] = &[choice("plant_count", "Plant Count"), choice("screen_width", "Screen Width")];

/// How a near plant's leaf cut-out is tested ([`FoliageSettings::near_hashed_alpha`]).
const LEAF_ALPHA: &[Choice] = &[choice("hashed", "Hashed"), choice("test", "Fixed Test")];

/// The foliage feature's host settings: a host lists it with its other
/// settings groups.
pub static FOLIAGE: Group = Group {
    key: "foliage",
    title: "Foliage",
    description: "Scattered foliage (grass, flowers)",
    settings: &[
        toggle(
            "enabled",
            "Foliage",
            "Foliage",
            true,
            "Draw scattered foliage (grass, flowers)",
        ),
        pick(
            "quality",
            "Foliage Quality",
            "Foliage",
            QUALITY_TIERS,
            "medium",
            "Foliage range, density and LOD distances",
        ),
        number(
            "range",
            "Foliage Range",
            "Foliage",
            (0.0, 4000.0, 10.0),
            0.0,
            "Metres foliage reaches; 0: the quality's",
        ),
        number(
            "tufts_per_m2",
            "Foliage Max Density",
            "Foliage",
            (0.0, 64.0, 0.5),
            0.0,
            "Densest foliage in tufts a square metre (denser types are thinned); 0: 16",
        ),
        number(
            "blades_per_tuft",
            "Foliage Blades per Tuft",
            "Foliage",
            (0.0, 64.0, 1.0),
            0.0,
            "Blades a tuft averages, sizing the near band; 0: 10",
        ),
        number(
            "density_scale",
            "Foliage Density Scale",
            "Foliage",
            (0.1, 1.0, 0.05),
            1.0,
            "Times the quality's density: thins foliage without shortening its range",
        ),
        number(
            "lod_distance_scale",
            "Foliage Detail Distance",
            "Foliage",
            (0.25, 2.0, 0.05),
            1.0,
            "Times the quality's distances at which foliage drops to simpler forms: farther \n             keeps full blades longer and costs more to draw",
        ),
        integer(
            "portal_eyes",
            "Foliage Through Portals",
            "Foliage",
            (0, 4),
            1,
            "Places a portal shows that foliage keeps resident besides the camera's, the              nearest routes first; each costs about the foliage's memory again",
        ),
        toggle(
            "thin_distant_impostors",
            "Thin Distant Stored Plants",
            "Foliage",
            false,
            "When more stored plants are drawn as impostors than their row budget holds, drop the smallest on screen by a stable per-plant rank and enlarge the rest to keep the coverage, instead of dropping the farthest",
        ),
        integer(
            "impostor_row_budget_mb",
            "Stored Plant Impostor Memory (MiB)",
            "Foliage",
            (16, 2048),
            256,
            "Memory for the rows of stored plants drawn as impostors, 212 bytes a plant: the rows grow to what the frame needs up to this; plants past it are thinned or dropped and counted",
        ),
        integer(
            "impostor_depth_bands",
            "Stored Plant Depth Bands",
            "Foliage",
            (1, helio_mesh_api::IMPOSTOR_MAX_BANDS as i64),
            8,
            "Stored plants drawn as impostors are drawn in this many bands, nearest first, each holding as many plants as the others; the depth test then skips the boxes behind what a nearer band covered. More bands: less to draw behind, a few more draw calls and atlas switches. 1: no ordering by depth",
        ),
        pick(
            "impostor_band_balance",
            "Stored Plant Depth Band Balance",
            "Foliage",
            BAND_BALANCE,
            "plant_count",
            "What every depth band of the stored impostors holds the same amount of. Plant Count: as many plants. Screen Width: the same summed width on screen, so the few big near plants are spread over more bands and ordered among themselves (less drawn behind). The same picture",
        ),
        toggle(
            "stored_fast_workgroups",
            "Stored Plant Expansion Without Workgroup Clears",
            "Foliage",
            true,
            "The stages that turn stored plants into impostor rows clear the workgroup memory they use themselves; off has the driver clear it as well before every workgroup. The same picture",
        ),
        integer(
            "stored_list_capacity_k",
            "Stored Plant List Capacity (thousands)",
            "Foliage",
            (64, 4096),
            4096,
            "Entries the list of visible stored plants holds (16 bytes each: 4096 thousand is 64 MiB). Plants past it are not drawn and are counted in foliage.stored.overflow; lower it where the levels never list that many",
        ),
        integer(
            "stored_shadow_row_shrink_builds",
            "Stored Plant Shadow Memory Shrink Delay (builds)",
            "Foliage",
            (0, 1000),
            32,
            "The shadow casters' rows give memory back, to what the busiest face needs, after being more than four times that for this many shadow face builds in a row; growing is always at once. 0: they never shrink",
        ),
        integer(
            "impostor_row_shrink_frames",
            "Stored Plant Memory Shrink Delay (frames)",
            "Foliage",
            (0, 100000),
            600,
            "The impostor rows give memory back, to what the frame needs, after being more than four times that for this many frames in a row; growing is always at once. 0: they never shrink",
        ),
        integer(
            "far_point_pixels",
            "Stored Far Points (pixels)",
            "Foliage",
            (0, 16),
            2,
            "Stored plants whose crown is narrower than this on screen (each at its own size within a quarter of it) are drawn as points by compute, one mean colour of their atlas, with no impostor row, box or march; the web far field's recommended handover is 2. Needs the meshes' mean atlas look. 0: off, every plant is an impostor",
        ),
        integer(
            "clade_max_placements",
            "Clade Placements A Frame",
            "Foliage",
            (0, 262_144),
            4096,
            "Stored plants drawn as their twig and leaf placements (Clade) draw at most this many placements a frame, nearest plants first: the farthest plants past it draw with the classic drawer, the same plant as one mesh, rather than every plant losing detail. The count is from the last frame. 0: no limit (a dense stand can then run past what the frame holds, which coarsens every plant)",
        ),
        integer(
            "stored_thin_pixels",
            "Thin Small Stored Plants (pixels)",
            "Foliage",
            (0, 16),
            0,
            "Stored plants narrower than this on screen are kept in proportion to their area (a stable per-plant rank, so nothing flickers) and the kept ones enlarged to this width, so the coverage stays and only plants whose shape cannot be seen are dropped; at most 15 of 16 go. Cheaper expand and impostor draw in a far view. 0: off, every plant drawn",
        ),
        toggle(
            "stored_shadows",
            "Stored Plants Cast Sun Shadows",
            "Foliage",
            true,
            "Stored plants cast the sun's shadows at the far cascades, as their impostors (cached with the static layer); off: they cast none and cost nothing",
        ),
        integer(
            "stored_shadow_row_budget_mb",
            "Stored Plant Shadow Memory (MiB)",
            "Foliage",
            (16, 2048),
            256,
            "Memory for the rows of stored plants listed as shadow casters, 212 bytes a plant: the rows grow to what the busiest shadow face needs up to this; plants past it cast no shadow and are counted",
        ),
        toggle(
            "stored_traced_shadows",
            "Stored Plants Traced Sun Shadows",
            "Foliage",
            true,
            "When the mesh impostors trace the sun's shadows (Mesh Impostors: Traced Sun Shadows), stored plants are traced too: each plant's atlas is marched along every pixel's ray to the sun, so crowns shade the crowns and the ground behind them, within about 1.8 km of the eye. Off (or with the impostors not tracing): they cast into the sun's shadow faces",
        ),
        toggle(
            "stored_traced_in_maps",
            "Stored Plants In Sun Shadow Maps While Traced",
            "Foliage",
            true,
            "While stored plants are traced and rays shadow the sun (Shadows: Sun Shadow), they are also drawn into the sun's shadow maps, which only the volumetric fog's light shafts, lens flare occlusion and transparent surfaces then read: crowns cut shafts through the fog. Drawn into the cached static layer, again only when the sun or a cascade moves, and only while something reads the maps. Never while the maps shadow the surfaces (a plant would shade them twice). Off: fog and flares see no stored plants",
        ),
        integer(
            "stored_traced_casters_k",
            "Stored Plants Traced (thousands)",
            "Foliage",
            (16, 4096),
            1024,
            "Most stored plants the sun tracer's grid lists (64 bytes a plant), in thousands: the plants within about 2 km of the eye; plants past it cast no traced shadow",
        ),
        toggle(
            "stored_occlusion",
            "Stored Plants Occlusion Test",
            "Foliage",
            false,
            "Draw the stored impostors in two steps: the nearest depth bands first, then the later bands without the plants that this frame's depth so far (terrain, near geometry, near impostors) proves hidden. The same picture; needs two or more depth bands. Off: every listed plant is drawn and the depth test rejects the hidden ones' fragments",
        ),
        integer(
            "stored_occlusion_early_percent",
            "Stored Plants Occlusion Early Bands (%)",
            "Foliage",
            (5, 95),
            50,
            "With the occlusion test on: the share of the depth bands drawn before the test, nearest first. More: a fuller occluder depth, fewer plants left to test",
        ),
        toggle(
            "stored_reuse_lists",
            "Keep Stored Plant Lists While Still",
            "Foliage",
            true,
            "While the camera, the plants and these settings hold still, keep the list of visible stored plants, their impostor rows and the near geometry's rows instead of making them again each frame. The same picture; the cost returns as soon as anything moves",
        ),
        toggle(
            "near_geometry",
            "Stored Plants Near Geometry",
            "Foliage",
            true,
            "Stored plants close enough that their impostor would be magnified draw as real geometry, from their records on the GPU, and dissolve into their impostor over the impostor switch's band (Mesh Impostors: Switch Size, Switch Dissolve Band: the hand-over distance scales with the plant's size through them). Off: they draw as impostors at every distance, which smears below the horizon",
        ),
        integer(
            "near_max_plants",
            "Stored Plants Near Geometry Limit",
            "Foliage",
            (64, 65536),
            8192,
            "Most stored plants drawn as real geometry at once (instance rows are 208 bytes a plant and section). Past it the farthest plants go back to their impostors: the near limit tightens while a frame is over this and loosens when it is not",
        ),
        pick(
            "near_leaf_alpha",
            "Near Leaf Cut-Out",
            "Foliage",
            LEAF_ALPHA,
            "hashed",
            "How the cut-out leaves of near geometry are tested. Hashed: a threshold hashed from the surface's position, so a leaf keeps its coverage when minified (needs the temporal pass to settle). Test: the material's fixed threshold, which thins distant leaves and shimmers",
        ),
        toggle(
            "near_ground_conform",
            "Near Plants Follow The Ground",
            "Foliage",
            true,
            "Stored plants drawn as near geometry follow the ground under them: nine short rays a plant against the ground meshes (foliage_ground) lift each vertex near the root to the ground there, so a flat patch of grass sits on a bumpy ground instead of floating or sinking at its edge (tips stay where they were). Needs ray tracing; off: the plant's own plane",
        ),
        number(
            "blade_transmission",
            "Painted Blade Transmission",
            "Foliage",
            (0.0, 8.0, 0.1),
            1.0,
            "The light a painted grass blade lets through from behind, as a multiple of its colour: back-lit grass glows by it. 1 is a real blade (it passes about what it reflects); a dark, calibrated colour may need more. Bounded by energy (colour plus light through never above one); 0: opaque blades. Stored plants take their material's transmission instead",
        ),
    ],
};

impl FoliageSettings {
    /// The settings `settings` (of [`FOLIAGE`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &FOLIAGE));
        Self {
            enabled: settings.bool("enabled"),
            quality: match settings.text("quality") {
                "low" => FoliageQuality::Low,
                "high" => FoliageQuality::High,
                "ultra" => FoliageQuality::Ultra,
                _ => FoliageQuality::Medium,
            },
            range: settings.optional("range").map(|m| m as f32),
            tufts_per_m2: settings.optional("tufts_per_m2").map(|n| n as f32),
            blades_per_tuft: settings.optional("blades_per_tuft").map(|n| n as f32),
            portal_eyes: settings.number("portal_eyes").clamp(0.0, 4.0) as u32,
            density_scale: settings.number("density_scale") as f32,
            lod_distance_scale: settings.number("lod_distance_scale") as f32,
            thin_distant_impostors: settings.bool("thin_distant_impostors"),
            impostor_row_budget_mb: settings.number("impostor_row_budget_mb").clamp(16.0, 2048.0) as u32,
            impostor_depth_bands: settings.number("impostor_depth_bands").clamp(1.0, f64::from(helio_mesh_api::IMPOSTOR_MAX_BANDS)) as u32,
            impostor_band_balance: settings.text("impostor_band_balance") == "screen_width",
            stored_fast_workgroups: settings.bool("stored_fast_workgroups"),
            stored_list_capacity_k: settings.number("stored_list_capacity_k").clamp(64.0, 4096.0) as u32,
            stored_shadow_row_shrink_builds: settings.number("stored_shadow_row_shrink_builds").clamp(0.0, 1000.0) as u32,
            impostor_row_shrink_frames: settings.number("impostor_row_shrink_frames").clamp(0.0, 100_000.0) as u32,
            stored_shadows: settings.bool("stored_shadows"),
            stored_shadow_row_budget_mb: settings.number("stored_shadow_row_budget_mb").clamp(16.0, 2048.0) as u32,
            stored_traced_shadows: settings.bool("stored_traced_shadows"),
            stored_traced_in_maps: settings.bool("stored_traced_in_maps"),
            stored_traced_casters_k: settings.number("stored_traced_casters_k").clamp(16.0, 4096.0) as u32,
            stored_occlusion: settings.bool("stored_occlusion"),
            stored_occlusion_early_percent: settings.number("stored_occlusion_early_percent").clamp(5.0, 95.0) as u32,
            stored_reuse_lists: settings.bool("stored_reuse_lists"),
            stored_thin_pixels: settings.number("stored_thin_pixels").clamp(0.0, 16.0) as u32,
            far_point_pixels: settings.number("far_point_pixels").clamp(0.0, 16.0) as u32,
            clade_max_placements: settings.number("clade_max_placements").clamp(0.0, 262_144.0) as u32,
            near_geometry: settings.bool("near_geometry"),
            near_max_plants: settings.number("near_max_plants").clamp(64.0, 65_536.0) as u32,
            near_hashed_alpha: settings.text("near_leaf_alpha") == "hashed",
            near_ground_conform: settings.bool("near_ground_conform"),
            blade_transmission: (settings.number("blade_transmission") as f32).clamp(0.0, 8.0),
        }
    }

    /// Metres foliage reaches: the setting, or the quality's.
    pub fn reach(&self) -> f32 {
        self.range.unwrap_or(self.quality.range())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_defaults_are_the_default_settings() {
        assert_eq!(
            FoliageSettings::from_settings(&FOLIAGE.defaults()),
            FoliageSettings::default()
        );
    }

    #[test]
    fn every_quality_choice_maps() {
        let setting = FOLIAGE
            .settings
            .iter()
            .find(|s| s.key == "quality")
            .expect("the foliage settings describe its quality");
        let helio_settings::Kind::Choice(options) = setting.kind else {
            panic!("quality is a choice");
        };
        for option in options {
            let settings = FOLIAGE.resolve(|key| {
                (key == setting.key).then(|| helio_settings::Value::Text(option.value.into()))
            });
            let mapped = FoliageSettings::from_settings(&settings);
            let is_default = setting.default == helio_settings::Value::Text(option.value.into());
            assert_eq!(
                mapped == FoliageSettings::default(),
                is_default,
                "{}",
                option.value
            );
        }
    }
}

#[cfg(test)]
mod scale_tests {
    use super::*;
    use helio_settings::{Kind, Value};

    /// Changing any one setting changes what the passes are built with.
    #[test]
    fn every_setting_reaches_the_configuration() {
        for setting in FOLIAGE.settings {
            let other = match (setting.kind, &setting.default) {
                (Kind::Toggle, Value::Bool(on)) => Value::Bool(!on),
                (Kind::Number { min, max, .. }, Value::Number(n)) => {
                    Value::Number(if *n == max { min } else { max })
                }
                (Kind::Integer { min, max }, Value::Number(n)) => {
                    Value::Number(if *n == max as f64 {
                        min as f64
                    } else {
                        max as f64
                    })
                }
                (Kind::Choice(options), Value::Text(default)) => Value::Text(
                    options
                        .iter()
                        .find(|option| option.value != default)
                        .expect("another choice")
                        .value
                        .into(),
                ),
                _ => panic!("`{}`: a kind this test does not vary", setting.key),
            };
            let changed = FOLIAGE.resolve(|key| (key == setting.key).then(|| other.clone()));
            assert_ne!(
                FoliageSettings::from_settings(&changed),
                FoliageSettings::default(),
                "`{}` reaches nothing",
                setting.key
            );
        }
    }
}
