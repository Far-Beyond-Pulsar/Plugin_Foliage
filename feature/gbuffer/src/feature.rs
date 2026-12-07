//! Foliage as a feature: placement before the G-buffer phase, the blades'
//! drawer in it, and the step that grows placement on a terrain's ground.
//! Builds nothing while [`FoliageSettings::enabled`] is off.

use std::sync::Arc;

use helio_feature_api::{missing, pass_node, Feature, FeatureRegistrar};
use helio_frame_api::{FrameNode, Phase};
use helio_pass_foliage_place::{FoliagePlacePass, FoliageRange, FoliageSettings, OfferedGrounds};

use crate::{FoliageBoxesPass, FoliageGBufferPass, OccurrenceInputs};

/// The foliage passes `settings` asks for, which share the placement's buffers.
pub struct FoliagePasses {
    /// Placement and the culls (before the G-buffer phase).
    pub place: FoliagePlacePass,
    /// The boxes expansion of both draws (between placement and the G-buffer).
    pub boxes: FoliageBoxesPass,
    /// The frame's G-buffer draw.
    pub draw: FoliageGBufferPass,
    /// What portal chains show, drawn through them (after the portals' mask).
    pub occurrences: FoliageGBufferPass,
}

/// The foliage passes `settings` asks for ([`FoliagePasses`]).
pub fn foliage_passes(
    device: &wgpu::Device,
    settings: &FoliageSettings,
    stats: &helio_core::FrameStats,
    view: helio_core::ViewDescription,
) -> FoliagePasses {
    let defaults = FoliageRange::default();
    let mut place = FoliagePlacePass::new_with_portal_eyes(
        device,
        settings.quality,
        stats,
        FoliageRange {
            range: settings.reach(),
            tufts_per_m2: settings.tufts_per_m2.unwrap_or(defaults.tufts_per_m2),
            blades_per_tuft: settings.blades_per_tuft.unwrap_or(defaults.blades_per_tuft),
            ..defaults
        },
        settings.portal_eyes,
    );
    let mut draw = FoliageGBufferPass::new(
        device,
        Arc::clone(&place.blade_arena),
        Arc::clone(&place.tile_table),
        Arc::clone(&place.tile_frames),
        Arc::clone(&place.visible_blades),
        Arc::clone(&place.foliage_indirect),
        Arc::clone(&place.bands_buffer),
        Arc::clone(&place.interactors),
        view,
    );
    draw.quality = settings.quality;
    draw.lod_distance_scale = settings.lod_distance_scale;
    let mut occurrences = FoliageGBufferPass::new_portal_occurrences(
        device,
        Arc::clone(&place.blade_arena),
        Arc::clone(&place.tile_table),
        Arc::clone(&place.tile_frames),
        Arc::clone(&place.occurrence_blades),
        Arc::clone(&place.occurrence_indirect),
        Arc::clone(&place.bands_buffer),
        Arc::clone(&place.interactors),
        view,
        OccurrenceInputs {
            chains: Arc::clone(&place.occurrence_chains),
            chain_views: Arc::clone(&place.chain_views),
        },
    );
    occurrences.quality = settings.quality;
    occurrences.lod_distance_scale = settings.lod_distance_scale;
    place.density_scale = settings.density_scale;
    place.lod_distance_scale = settings.lod_distance_scale;
    let mut boxes = draw.boxes_pass(device);
    boxes.expand_for(device, &occurrences);
    FoliagePasses {
        place,
        boxes,
        draw,
        occurrences,
    }
}

/// What the placement node made for the nodes after it: the boxes expansion
/// and the G-buffer draws, which share its buffers, each taken by its own node.
#[derive(Default)]
struct PendingFoliage {
    boxes: Option<FoliageBoxesPass>,
    draw: Option<FoliageGBufferPass>,
    occurrences: Option<FoliageGBufferPass>,
}

/// Foliage ([`crate`] and `helio_pass_foliage_place`).
pub struct FoliageFeature;

impl Feature for FoliageFeature {
    fn id(&self) -> &'static str {
        "helio.foliage"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.consumes(helio_foliage_api::FOLIAGE_TYPES);
        registrar.consumes(helio_foliage_api::FOLIAGE_WIND);
        registrar.consumes(helio_foliage_api::FOLIAGE_LAYERS);
        registrar.consumes(helio_foliage_api::FOLIAGE_INTERACTORS);
        // Blades and tufts are placed on the GPU from the layers: no
        // acceleration structure holds them.
        registrar.untraced_geometry(helio_foliage_api::FOLIAGE_LAYERS.name());
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swap_group(&[
            helio_core::graph::type_name_of::<FoliagePlacePass>(),
            helio_core::graph::type_name_of::<FoliageGBufferPass>(),
            helio_core::graph::type_name_of::<FoliageBoxesPass>(),
        ]);
        // Foliage grows on the first present ground a terrain offered while
        // the graph was built (the voxel terrain's, a terrain mesh's); with
        // none, on its built-in one.
        registrar.finish(Arc::new(|env, graph| {
            let grounds = env
                .shared_existing::<OfferedGrounds>()
                .map(|offered| offered.0.clone())
                .unwrap_or_default();
            if let Some(place) = graph.find_pass_mut::<FoliagePlacePass>() {
                place.set_grounds(grounds);
            }
            Ok(())
        }));

        const CATEGORY: &str = "Passes: Geometry";

        registrar.node(
            pass_node(
                "foliage_place",
                "Foliage: Place Blades",
                CATEGORY,
                "Places foliage blades on the GPU, before the G-buffer phase so its drawers fuse.",
                |build| {
                    let settings = build
                        .env
                        .setting::<FoliageSettings>()
                        .cloned()
                        .unwrap_or_default();
                    if !settings.enabled {
                        return Ok(());
                    }
                    // The boxes and the draw share placement's buffers: made here,
                    // they wait for the Foliage Boxes and Foliage GBuffer nodes.
                    let passes = foliage_passes(
                        build.env.device,
                        &settings,
                        build.env.stats,
                        helio_frame_api::view::view_of(build.env),
                    );
                    build.graph.add_pass(Box::new(passes.place));
                    let pending = build.env.shared(PendingFoliage::default);
                    pending.boxes = Some(passes.boxes);
                    pending.draw = Some(passes.draw);
                    pending.occurrences = Some(passes.occurrences);
                    Ok(())
                },
            )
            .before_phase(Phase::GBuffer, 0),
        );

        registrar.node(
            pass_node(
                "foliage_boxes",
                "Foliage: Expand Boxes",
                CATEGORY,
                "Expands the placed tufts' boxes for the draw, between placement and the                  G-buffer. Needs Foliage Placement before it.",
                |build| {
                    let enabled = build
                        .env
                        .setting::<FoliageSettings>()
                        .is_none_or(|settings| settings.enabled);
                    if !enabled {
                        return Ok(());
                    }
                    let boxes = build
                        .env
                        .shared_existing::<PendingFoliage>()
                        .and_then(|pending| pending.boxes.take())
                        .ok_or_else(|| missing("Foliage Boxes", "Foliage Placement"))?;
                    build.graph.add_pass(Box::new(boxes));
                    Ok(())
                },
            )
            .before_phase(Phase::GBuffer, 5),
        );

        registrar.node(
            pass_node(
                "foliage_gbuffer",
                "Foliage: Draw to GBuffer",
                CATEGORY,
                "Rasterises placed foliage into the GBuffer. Needs Foliage Placement before it.",
                |build| {
                    let enabled = build
                        .env
                        .setting::<FoliageSettings>()
                        .is_none_or(|settings| settings.enabled);
                    if !enabled {
                        return Ok(());
                    }
                    let draw = build
                        .env
                        .shared_existing::<PendingFoliage>()
                        .and_then(|pending| pending.draw.take())
                        .ok_or_else(|| missing("Foliage GBuffer", "Foliage Placement"))?;
                    build.graph.add_pass(Box::new(draw));
                    Ok(())
                },
            )
            .drawer(Phase::GBuffer, 20),
        );

        registrar.node(
            pass_node(
                "foliage_gbuffer_portal_occurrences",
                "Foliage: Draw Through Portals",
                CATEGORY,
                "Rasterises the foliage portal chains show, through each chain, into the \
                 GBuffer after the portals' mask. A member while the frame has portal chains. \
                 Needs Foliage Placement before it.",
                |build| {
                    let enabled = build
                        .env
                        .setting::<FoliageSettings>()
                        .is_none_or(|settings| settings.enabled);
                    if !enabled {
                        return Ok(());
                    }
                    let draw = build
                        .env
                        .shared_existing::<PendingFoliage>()
                        .and_then(|pending| pending.occurrences.take())
                        .ok_or_else(|| missing("Foliage Through Portals", "Foliage Placement"))?;
                    build.graph.add_pass(Box::new(draw));
                    Ok(())
                },
            )
            .drawer(Phase::GBuffer, helio_portal_api::OCCURRENCE_ORDER),
        );
    }
}
