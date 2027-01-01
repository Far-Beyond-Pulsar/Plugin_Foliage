//! The foliage feature's settings: what a renderer config carries for it
//! (`RendererConfig::features`) and the node builds read, and their host
//! description ([`FOLIAGE`], as `helio_settings` describes the renderer's):
//! engines build their settings UI from it and read the values back
//! through it. Those marked `live` the passes ask for every frame ([`crate::StoredLive`]); the others are
//! read when the graph is built, so a change rebuilds it.
//!
//! The group's first section is the project's front page for plants and trees: one overall quality and
//! the few choices under it, which settings here and in the meshes' groups follow
//! (`helio_settings::Follows`, `helio_mesh_api::quality`). Everything else is advanced.
//!
//! Sizes on screen are in display pixels; the passes convert them each frame ([`crate::StoredLiveValues`]).

use helio_mesh_api::quality;
use helio_settings::quality_preset;
use helio_settings::{
    advanced, choice, display_pixels, following, integer, live, metres, number, only_when, pick,
    replaces, toggle, Choice, Fixed, Follows, Group, Resolved, WasUnit, CUSTOM,
};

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
    /// The stored cull tests cells and far plants against depth, in two passes: against the last
    /// frame's depth pyramid before anything is drawn, then, for what that hid, against this frame's
    /// depth once the meshes and the near plants are drawn (`StoredCullPass::late_pass`). A plant is
    /// left out only when both hide it, so nothing that shows is missing. The passes that draw far
    /// plants (the impostor expansion, the far points) then run inside the G-buffer phase, after the
    /// second pass. Off: the frustum alone, and those passes run before the phase.
    pub stored_cull_occlusion: bool,
    /// The stored plants' list and impostor rows are kept while the camera, the pools and the settings hold,
    /// and the near geometry's rows likewise, instead of being made again every frame.
    pub stored_reuse_lists: bool,
    /// Stored plants narrower than this many display pixels are kept in proportion to their area
    /// and the kept ones enlarged to that width, before the rows run out (the reference's size
    /// schedule). 0: off, every plant drawn.
    pub thin_size: f32,
    /// Stored far plants narrower than this many display pixels (each at its own size within a quarter of it) are
    /// drawn as points by compute from the atlas's thumbs, with no row, box or march. 0: off.
    pub far_point_size: f32,
    /// Clusters the Clade plants (plants drawn as their twig and leaf placements, `pulsar.meshes`) of a frame
    /// may cost at their coarsest, nearest plants first; the plants past it are listed far and draw as their
    /// impostors (never as their mesh). 0: what the virtual-geometry run's bins allow
    /// ([`crate::clade_clusters`]), which a larger number does not raise.
    pub clade_max_clusters: u32,
    /// A Clade's placements are tested against the last frame's depth before their rows are written, and
    /// the hidden ones are not written: fewer rows, but a placement that depth hid and this frame shows is
    /// drawn a frame late. Off: every placement in view is written and the virtual-geometry run's own
    /// two-pass depth test decides (last frame's depth, then this frame's), so none is late.
    pub clade_placement_depth_cull: bool,
    /// Plants past the switch size whose impostor atlas is not resident draw as geometry until it is: in a
    /// virtual-geometry layer as their Clade, within `clade_max_clusters`; else by the classic near drawer, in
    /// the rows of `near_max_plants` the near plants leave. Off: nothing is drawn of them meanwhile.
    pub fill_missing_stand_ins: bool,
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
    /// How far the plants of foliage layers lean in the level's wind, a multiple of the wind model's sway: the
    /// whole plant, its geometry and its impostor alike, with motion vectors from the previous frame's wind. Layers
    /// of virtual geometry stand still, as do the plants' shadows. While a wind blows the plants' rows are
    /// rewritten every frame; 0, or no wind, costs nothing.
    pub stored_sway: f32,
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
            stored_cull_occlusion: true,
            stored_reuse_lists: true,
            thin_size: 0.0,
            far_point_size: 2.7,
            clade_max_clusters: 0,
            clade_placement_depth_cull: false,
            fill_missing_stand_ins: true,
            near_geometry: true,
            near_max_plants: 8192,
            near_hashed_alpha: true,
            near_ground_conform: true,
            blade_transmission: 1.0,
            stored_sway: 0.0,
        }
    }
}

/// The choice the others of the front page follow.
const OVERALL: &str = "overall";

/// The quality tiers [`FoliageQuality`] maps.
const QUALITY_TIERS: &[Choice] = &[
    choice("low", "Low"),
    choice("medium", "Medium"),
    choice("high", "High"),
    choice("ultra", "Ultra"),
];

/// The options of a detail choice of the front page.
const DETAILS: &[Choice] = &[
    choice(quality::LEVELS[0], "Low"),
    choice(quality::LEVELS[1], "Medium"),
    choice(quality::LEVELS[2], "High"),
    choice(quality::LEVELS[3], "Ultra"),
    choice(CUSTOM, "Custom"),
];

const DISTANCES: &[Choice] = &[
    choice(quality::DISTANCES[0], "Near"),
    choice(quality::DISTANCES[1], "Medium"),
    choice(quality::DISTANCES[2], "Far"),
    choice(quality::DISTANCES[3], "Farthest"),
    choice(CUSTOM, "Custom"),
];

const HANDOVERS: &[Choice] = &[
    choice(quality::HANDOVERS[0], "Instant"),
    choice(quality::HANDOVERS[1], "Short Fade"),
    choice(quality::HANDOVERS[2], "Smooth Fade"),
    choice(quality::HANDOVERS[3], "Long Fade"),
    choice(CUSTOM, "Custom"),
];

/// What each overall quality chooses, by its options: low, medium, high, ultra.
const fn overall(values: &'static [(&'static str, Fixed)]) -> Follows {
    Follows {
        group: quality::GROUP,
        key: OVERALL,
        values,
    }
}

const SAME_LEVEL: &[(&str, Fixed)] = &[
    (quality::LEVELS[0], Fixed::Text(quality::LEVELS[0])),
    (quality::LEVELS[1], Fixed::Text(quality::LEVELS[1])),
    (quality::LEVELS[2], Fixed::Text(quality::LEVELS[2])),
    (quality::LEVELS[3], Fixed::Text(quality::LEVELS[3])),
];
const OVERALL_DISTANCES: &[(&str, Fixed)] = &[
    (quality::LEVELS[0], Fixed::Text(quality::DISTANCES[0])),
    (quality::LEVELS[1], Fixed::Text(quality::DISTANCES[1])),
    (quality::LEVELS[2], Fixed::Text(quality::DISTANCES[2])),
    (quality::LEVELS[3], Fixed::Text(quality::DISTANCES[3])),
];
const OVERALL_HANDOVERS: &[(&str, Fixed)] = &[
    (quality::LEVELS[0], Fixed::Text(quality::HANDOVERS[0])),
    (quality::LEVELS[1], Fixed::Text(quality::HANDOVERS[0])),
    (quality::LEVELS[2], Fixed::Text(quality::HANDOVERS[1])),
    (quality::LEVELS[3], Fixed::Text(quality::HANDOVERS[2])),
];

/// What each far detail means for a size.
const fn far_detail(values: &'static [(&'static str, Fixed)]) -> Follows {
    Follows {
        group: quality::GROUP,
        key: quality::FAR_DETAIL,
        values,
    }
}

const POINT_SIZES: &[(&str, Fixed)] = &[
    (quality::LEVELS[0], Fixed::Number(4.0)),
    (quality::LEVELS[1], Fixed::Number(2.7)),
    (quality::LEVELS[2], Fixed::Number(2.0)),
    (quality::LEVELS[3], Fixed::Number(1.3)),
];
const THIN_SIZES: &[(&str, Fixed)] = &[
    (quality::LEVELS[0], Fixed::Number(8.0)),
    (quality::LEVELS[1], Fixed::Number(0.0)),
    (quality::LEVELS[2], Fixed::Number(0.0)),
    (quality::LEVELS[3], Fixed::Number(0.0)),
];

/// What a depth band holds the same amount of ([`FoliageSettings::impostor_band_balance`]).
const BAND_BALANCE: &[Choice] = &[
    choice("plant_count", "Plants"),
    choice("screen_width", "Width on Screen"),
];

/// How a near plant's leaf cut-out is tested ([`FoliageSettings::near_hashed_alpha`]).
const LEAF_ALPHA: &[Choice] = &[choice("hashed", "Fine Dots"), choice("test", "Hard Edge")];

const FRONT: &str = "Trees and Plants";
const GENERAL: &str = "General";
const GRASS: &str = "Grass";
const NEAR: &str = "Near Trees";
const FAR: &str = "Far Trees";
const SHADOWS: &str = "Shadows";
const WORK: &str = "Saving Work";

/// The foliage feature's host settings: a host lists it with its other
/// settings groups.
pub static FOLIAGE: Group = Group {
    key: quality::GROUP,
    title: "Foliage",
    description: "How grass, plants and trees look and what they cost",
    settings: &[
        following(quality_preset!(Text: "low", "medium", "high", "ultra"), live(pick(
            OVERALL,
            "Overall Quality",
            FRONT,
            DETAILS,
            "medium",
            "One choice for everything below: how close trees are drawn in full, how fine they are, and how thick the grass is. Low is for modest graphics cards, Ultra for screenshots. Changing any setting below by hand turns this to Custom",
        ))),
        following(overall(SAME_LEVEL), live(pick(
            quality::NEAR_DETAIL,
            "Near Tree Detail",
            FRONT,
            DETAILS,
            "medium",
            "How finely the twigs and leaves of trees close to you are drawn. Each step up looks finer up close and draws more triangles, so it costs most in a forest. It affects foliage layers with Virtual Geometry on; others draw their near trees whole",
        ))),
        following(overall(OVERALL_DISTANCES), live(pick(
            quality::SIMPLIFY_DISTANCE,
            "Where Trees Simplify",
            FRONT,
            DISTANCES,
            "medium",
            "How far away a tree turns into its stand-in, a flat picture of itself. For a tree 10 m across on a 1080-line display (45 degree view): Near 14 m, Medium 19 m, Far 26 m, Farthest 38 m. Twice the distance means about four times as many full trees to draw. Closer than that, a stand-in looks soft",
        ))),
        following(overall(SAME_LEVEL), live(pick(
            quality::FAR_DETAIL,
            "Far Tree Detail",
            FRONT,
            DETAILS,
            "medium",
            "How finely stand-ins and the trees at the end of the view are drawn. Higher keeps tiny trees as shapes for longer, lower turns them into dots sooner. Low also draws fewer of the smallest ones, each a little larger, and lets dense crowns show a few small holes",
        ))),
        following(overall(OVERALL_HANDOVERS), live(pick(
            quality::HANDOVER,
            "Hand-Over",
            FRONT,
            HANDOVERS,
            "instant",
            "How a tree changes into its stand-in. Instant costs nothing and can be seen as a small jump. A fade hides the jump with a fine dot pattern, and draws every tree that is fading twice: the longer the fade, the more trees",
        ))),
        following(overall(SAME_LEVEL), pick(
            "quality",
            "Grass and Flowers",
            FRONT,
            QUALITY_TIERS,
            "medium",
            "How far grass reaches, how dense it is and how close its blades are drawn in full",
        )),
        advanced(toggle(
            "enabled",
            "Foliage",
            GENERAL,
            true,
            "Draw grass, flowers and the plants of foliage layers. Off: none of them, at no cost",
        )),
        advanced(integer(
            "portal_eyes",
            "Grass Seen Through Portals",
            GENERAL,
            (0, 4),
            1,
            "How many places seen through portals have grass ready besides the one you are in, nearest first. Each takes about the grass's video memory again",
        )),
        advanced(metres(number(
            "range",
            "Grass Range",
            GRASS,
            (0.0, 1280.0, 10.0),
            0.0,
            "How far grass reaches. Farther costs more video memory and drawing. 0: what Grass and Flowers chooses",
        ))),
        advanced(number(
            "tufts_per_m2",
            "Most Tufts per Square Metre",
            GRASS,
            (0.0, 64.0, 0.5),
            0.0,
            "The densest any grass gets; denser kinds are thinned to it. Higher costs more everywhere there is grass. 0: 16",
        )),
        advanced(number(
            "blades_per_tuft",
            "Blades per Tuft",
            GRASS,
            (0.0, 64.0, 1.0),
            0.0,
            "How many blades a tuft has on average, which decides how much memory the grass near you gets. 0: 10",
        )),
        advanced(number(
            "density_scale",
            "Grass Density",
            GRASS,
            (0.1, 1.0, 0.05),
            1.0,
            "Draw only this share of the grass, as far as before. Half is close to half the cost",
        )),
        advanced(number(
            "lod_distance_scale",
            "Grass Detail Distance",
            GRASS,
            (0.25, 2.0, 0.05),
            1.0,
            "Multiplies the distances at which blades get simpler. Higher keeps full blades farther out and costs more",
        )),
        advanced(number(
            "blade_transmission",
            "Light Through Blades",
            GRASS,
            (0.0, 8.0, 0.1),
            1.0,
            "How much grass glows with the sun behind it. 1 is a real blade, 0 lets no light through. No cost either way. Plants of foliage layers take this from their material",
        )),
        advanced(toggle(
            "near_geometry",
            "Full Trees Up Close",
            NEAR,
            true,
            "Draw the trees and plants of foliage layers in full when they are close. Off: they are flat stand-ins at every distance, which is fast and looks smeared up close",
        )),
        advanced(only_when("near_geometry", "true", integer(
            "near_max_plants",
            "Most Full Plants",
            NEAR,
            (64, 65_536),
            8192,
            "The most plants drawn in full at once; past it the farthest of them become stand-ins sooner. Higher takes more video memory and time in dense places",
        ))),
        advanced(live(integer(
            "clade_max_clusters",
            "Most Leaf-by-Leaf Detail",
            NEAR,
            (0, 1_048_576),
            0,
            "The most pieces the trees drawn leaf by leaf may take in a frame, nearest trees first; trees past it are drawn as stand-ins. Lower is faster and brings the stand-ins closer. 0: as many as the renderer has room for",
        ))),
        advanced(live(toggle(
            "fill_missing_stand_ins",
            "Show Plants While Stand-Ins Load",
            NEAR,
            true,
            "Draw a far tree in full while its stand-in is still being made or loaded: as its mesh within Most Full Plants, or in a Virtual Geometry layer leaf by leaf within Most Leaf-by-Leaf Detail. Costs time in the first seconds of a level; off: such trees are missing until their stand-in is there",
        ))),
        advanced(live(toggle(
            "clade_placement_depth_cull",
            "Skip Twigs Hidden Last Frame",
            NEAR,
            false,
            "Leave out twigs that something covered in the last frame. Faster in dense forests; a twig that comes into view appears one frame late",
        ))),
        advanced(only_when("near_geometry", "true", pick(
            "near_leaf_alpha",
            "Leaf Edges Up Close",
            NEAR,
            LEAF_ALPHA,
            "hashed",
            "How the outline of leaves on full plants is drawn. Fine Dots keeps distant leaves as full as near ones and needs the upscaler or anti-aliasing to smooth it. Hard Edge is crisp, thins out far leaves and shimmers",
        ))),
        advanced(only_when("near_geometry", "true", toggle(
            "near_ground_conform",
            "Plants Follow the Ground",
            NEAR,
            true,
            "Bend the foot of near plants to the ground under them, so grass does not float or sink on bumps. Costs a few rays a plant and needs ray tracing; without it plants stand on a flat plane",
        ))),
        advanced(number(
            "stored_sway",
            "Trees Sway in Wind",
            NEAR,
            (0.0, 4.0, 0.1),
            0.0,
            "How far trees and plants of foliage layers lean in the level's wind, near and far alike. 0: they stand still. Their shadows stand still",
        )),
        advanced(display_pixels(following(far_detail(POINT_SIZES), replaces("far_point_pixels", WasUnit::RenderPixels, live(number(
            "far_point_size",
            "Dots Below",
            FAR,
            (0.0, 16.0, 0.1),
            2.7,
            "A plant narrower than this on the display is drawn as a dot in its average colour, which costs almost nothing. Higher is faster and shows dots sooner. 0: never",
        )))))),
        advanced(display_pixels(following(far_detail(THIN_SIZES), replaces("stored_thin_pixels", WasUnit::RenderPixels, live(number(
            "thin_size",
            "Fewer Plants Below",
            FAR,
            (0.0, 16.0, 0.5),
            0.0,
            "Of the plants narrower than this on the display only some are drawn, each larger, so the forest stays as full for less work. It does something only above Dots Below. 0: every plant is drawn",
        )))))),
        advanced(integer(
            "impostor_row_budget_mb",
            "Far Plant Memory (MiB)",
            FAR,
            (16, 2048),
            256,
            "The most video memory for the list of plants drawn as stand-ins, 212 bytes a plant. Plants past it are missing, the farthest first, unless Thin When Full is on",
        )),
        advanced(toggle(
            "thin_distant_impostors",
            "Thin When Full",
            FAR,
            false,
            "When more plants are in view than Far Plant Memory holds, leave out some of the smallest and enlarge the rest instead of cutting off the farthest",
        )),
        advanced(integer(
            "impostor_depth_bands",
            "Near-to-Far Steps",
            FAR,
            (1, helio_mesh_api::IMPOSTOR_MAX_BANDS as i64),
            8,
            "Draw far plants in this many groups, nearest first, so what they hide is skipped. The picture is the same; more steps save work in dense forests for a few more draw calls",
        )),
        advanced(pick(
            "impostor_band_balance",
            "Steps Share",
            FAR,
            BAND_BALANCE,
            "plant_count",
            "What each near-to-far step gets the same amount of. Width on Screen splits the few large near plants over more steps. The picture is the same",
        )),
        advanced(toggle(
            "stored_shadows",
            "Plants Cast Sun Shadows",
            SHADOWS,
            true,
            "Plants of foliage layers cast the sun's shadow. Off: none, which saves their shadow work and looks flat",
        )),
        advanced(only_when("stored_shadows", "true", toggle(
            "stored_traced_shadows",
            "Traced Plant Shadows",
            SHADOWS,
            true,
            "Find these plants' sun shadow per pixel, so crowns shade each other in detail, to about 1.8 km. Works while Traced Tree Shadows (Mesh Impostors) is on. Off: softer shadows from shadow maps",
        ))),
        advanced(only_when("stored_shadows", "true", toggle(
            "stored_traced_in_maps",
            "Plants in Fog Light Shafts",
            SHADOWS,
            true,
            "While their shadows are traced, also draw the plants into the sun's shadow maps, so trees cut shafts of light through fog and cover lens flares. Off: fog and flares ignore them, and the maps cost less",
        ))),
        advanced(only_when("stored_shadows", "true", integer(
            "stored_traced_casters_k",
            "Most Plants Traced (thousands)",
            SHADOWS,
            (16, 4096),
            1024,
            "The most plants that cast a traced shadow, within about 2 km. 64 bytes of video memory each; plants past it cast none",
        ))),
        advanced(only_when("stored_shadows", "true", integer(
            "stored_shadow_row_budget_mb",
            "Plant Shadow Memory (MiB)",
            SHADOWS,
            (16, 2048),
            256,
            "The most video memory for the list of plants drawn into shadow maps, 212 bytes a plant. Plants past it cast no shadow there",
        ))),
        advanced(only_when("stored_shadows", "true", integer(
            "stored_shadow_row_shrink_builds",
            "Give Shadow Memory Back After (redraws)",
            SHADOWS,
            (0, 1000),
            32,
            "How many shadow redraws in a row must need far less memory before some is given back. 0: never",
        ))),
        advanced(toggle(
            "stored_cull_occlusion",
            "Skip Hidden Plants",
            WORK,
            true,
            "Leave out plants that terrain, meshes or nearer plants cover. Checked twice, so nothing that shows is missing. Saves most in hills and dense forests and costs a little in open views",
        )),
        advanced(only_when("impostor_depth_bands", "2|3|4|5|6|7|8", toggle(
            "stored_occlusion",
            "Skip Plants Behind Plants",
            WORK,
            false,
            "Draw the nearest stand-ins first and leave out the later ones they cover. The picture is the same. Can save work in very dense forests; needs at least two Near-to-Far Steps",
        ))),
        advanced(only_when("stored_occlusion", "true", integer(
            "stored_occlusion_early_percent",
            "Drawn Before That Check (%)",
            WORK,
            (5, 95),
            50,
            "The share of the near-to-far steps Skip Plants Behind Plants draws first. More hides more of the rest and leaves less to skip",
        ))),
        advanced(toggle(
            "stored_reuse_lists",
            "Reuse Lists While Still",
            WORK,
            true,
            "Keep the lists of visible plants while the camera and the plants hold still. The picture is the same for less work",
        )),
        advanced(integer(
            "stored_list_capacity_k",
            "Most Visible Plants (thousands)",
            WORK,
            (64, 4096),
            4096,
            "Room in the list of plants in view, 16 bytes of video memory each. Plants past it are missing; lower it only where levels never show that many",
        )),
        advanced(integer(
            "impostor_row_shrink_frames",
            "Give Memory Back After (frames)",
            WORK,
            (0, 100_000),
            600,
            "How many frames in a row must need far less memory for far plants before some is given back. 0: never",
        )),
        advanced(toggle(
            "stored_fast_workgroups",
            "Skip Driver Memory Clears",
            WORK,
            true,
            "Do not let the driver clear memory the renderer writes anyway. The picture is the same and slightly faster; off only to look for a fault",
        )),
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
            impostor_row_budget_mb: settings
                .number("impostor_row_budget_mb")
                .clamp(16.0, 2048.0) as u32,
            impostor_depth_bands: settings
                .number("impostor_depth_bands")
                .clamp(1.0, f64::from(helio_mesh_api::IMPOSTOR_MAX_BANDS))
                as u32,
            impostor_band_balance: settings.text("impostor_band_balance") == "screen_width",
            stored_fast_workgroups: settings.bool("stored_fast_workgroups"),
            stored_list_capacity_k: settings
                .number("stored_list_capacity_k")
                .clamp(64.0, 4096.0) as u32,
            stored_shadow_row_shrink_builds: settings
                .number("stored_shadow_row_shrink_builds")
                .clamp(0.0, 1000.0) as u32,
            impostor_row_shrink_frames: settings
                .number("impostor_row_shrink_frames")
                .clamp(0.0, 100_000.0) as u32,
            stored_shadows: settings.bool("stored_shadows"),
            stored_shadow_row_budget_mb: settings
                .number("stored_shadow_row_budget_mb")
                .clamp(16.0, 2048.0) as u32,
            stored_traced_shadows: settings.bool("stored_traced_shadows"),
            stored_traced_in_maps: settings.bool("stored_traced_in_maps"),
            stored_traced_casters_k: settings
                .number("stored_traced_casters_k")
                .clamp(16.0, 4096.0) as u32,
            stored_occlusion: settings.bool("stored_occlusion"),
            stored_occlusion_early_percent: settings
                .number("stored_occlusion_early_percent")
                .clamp(5.0, 95.0) as u32,
            stored_cull_occlusion: settings.bool("stored_cull_occlusion"),
            stored_reuse_lists: settings.bool("stored_reuse_lists"),
            thin_size: settings.number("thin_size") as f32,
            far_point_size: settings.number("far_point_size") as f32,
            clade_max_clusters: settings
                .number("clade_max_clusters")
                .clamp(0.0, 1_048_576.0) as u32,
            clade_placement_depth_cull: settings.bool("clade_placement_depth_cull"),
            fill_missing_stand_ins: settings.bool("fill_missing_stand_ins"),
            near_geometry: settings.bool("near_geometry"),
            near_max_plants: settings.number("near_max_plants").clamp(64.0, 65_536.0) as u32,
            near_hashed_alpha: settings.text("near_leaf_alpha") == "hashed",
            near_ground_conform: settings.bool("near_ground_conform"),
            stored_sway: (settings.number("stored_sway") as f32).clamp(0.0, 4.0),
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

    /// The front page is short, comes first and is all that is not advanced.
    #[test]
    fn the_front_page_is_six_choices() {
        let front: Vec<&str> = FOLIAGE
            .settings
            .iter()
            .filter(|s| !s.advanced)
            .map(|s| s.key)
            .collect();
        assert_eq!(
            front,
            [
                "overall",
                "near_detail",
                "simplify_distance",
                "far_detail",
                "handover",
                "quality"
            ]
        );
        for s in FOLIAGE.settings.iter() {
            assert_eq!(s.page == FRONT, !s.advanced, "{}", s.key);
            assert_eq!(
                s.accept(s.default.clone()).as_ref(),
                Some(&s.default),
                "{}",
                s.key
            );
            assert!(s.description.len() > 40, "{}", s.key);
            if let Some((key, _)) = s.enabled_when {
                assert!(FOLIAGE.setting(key).is_some(), "{} waits for {key}", s.key);
            }
        }
        assert!(
            FOLIAGE.settings[..front.len()].iter().all(|s| !s.advanced),
            "they come first"
        );
    }

    #[test]
    fn the_choices_lead_what_follows_them_without_a_fault() {
        let host = helio_settings::HostValues {
            groups: &[&helio_settings::RENDERER, &FOLIAGE],
            stored: &|_, _| None,
        };
        assert_eq!(host.faults(), Vec::<String>::new());
    }

    /// Medium, the default, is what a project without keys drew at the default render scale before the sizes
    /// were in display pixels; Low draws less far away and Ultra more.
    #[test]
    fn each_overall_quality_chooses_the_rest() {
        let at = |level: &'static str| {
            let stored = move |_: &str, key: &str| {
                (key == OVERALL).then(|| helio_settings::Value::Text(level.into()))
            };
            let host = helio_settings::HostValues {
                groups: &[&FOLIAGE],
                stored: &stored,
            };
            let resolved = host.resolve(&FOLIAGE);
            (FoliageSettings::from_settings(&resolved), resolved)
        };
        assert_eq!(at("medium").0, FoliageSettings::default());
        assert!((FoliageSettings::default().far_point_size * 0.75 - 2.0).abs() < 0.03);
        let (low, choices) = at("low");
        assert_eq!(
            (low.quality, low.far_point_size, low.thin_size),
            (FoliageQuality::Low, 4.0, 8.0)
        );
        assert_eq!(choices.text("simplify_distance"), "near");
        assert_eq!(choices.text("handover"), "instant");
        let (ultra, choices) = at("ultra");
        assert_eq!(
            (ultra.quality, ultra.far_point_size),
            (FoliageQuality::Ultra, 1.3)
        );
        assert_eq!(
            (choices.text("near_detail"), choices.text("handover")),
            ("ultra", "smooth")
        );
    }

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

    /// Changing any one setting changes what the passes are built with. (A choice that leads others
    /// reaches them, `each_overall_quality_chooses_the_rest`; it has no value of its own to read.)
    #[test]
    fn every_setting_reaches_the_configuration() {
        let leads = |key: &str| {
            [
                "overall",
                "near_detail",
                "simplify_distance",
                "far_detail",
                "handover",
            ]
            .contains(&key)
        };
        for setting in FOLIAGE.settings.iter().filter(|s| !leads(s.key)) {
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
