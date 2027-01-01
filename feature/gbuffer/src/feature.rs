//! Foliage as a feature: placement before the G-buffer phase, the blades'
//! drawer in it, and the step that grows placement on a terrain's ground.
//! Builds nothing while [`FoliageSettings::enabled`] is off.

use std::sync::Arc;

use helio_core::graph::ports::{Io, Ports};

use helio_feature_api::{missing, pass_kind, pass_node, Feature, FeatureRegistrar, NodeBuild};
use helio_frame_api::lighting::{lighting_model, model};
use helio_frame_api::{FrameNode, Phase};
use helio_light_api::ForwardLighting;
use helio_pass_foliage_place::{
    CullLatePorts, CullPorts, ExpandPorts, LatePorts, NearPorts, PointsPorts, StoredSelectionPass,
    StoredSelectionPorts, StoredVgPass, VgPorts, STORED_LATE_HIZ,
};
use helio_pass_foliage_place::{
    FoliagePlaceNode, FoliagePlaceNodePorts, FoliagePlacePass, FoliageRange, FoliageSettings,
    OfferedGrounds, StoredCullPass, StoredExpandPass, StoredLive, StoredSway, StoredWind,
    DEFAULT_INSTANCE_CAPACITY,
};
use helio_pass_hiz::HiZBuildPass;

use crate::draw::BladeDraw;
use crate::forward::ForwardDrawPorts;
use crate::points_resolve::ResolvePorts;
use crate::{
    BoxesPorts, DrawPorts, FoliageBoxesPass, FoliageForwardPass, FoliageGBufferPass, FoliageLook,
    OccurrenceDrawPorts, OccurrenceInputs,
};

/// Foliage: Recover Stored Plants: its pyramid and the cull's second half.
struct LateCullNodePorts;

impl Ports for LateCullNodePorts {
    fn declare(io: &mut Io) -> Self {
        HiZBuildPass::declare_mid_frame(io, StoredCullPass::LATE_HIZ);
        CullLatePorts::declare(io);
        Self
    }
}

/// Foliage: Occlude Far Stored Impostors: its pyramid and the pass.
struct LateNodePorts;

impl Ports for LateNodePorts {
    fn declare(io: &mut Io) -> Self {
        HiZBuildPass::declare_mid_frame(io, STORED_LATE_HIZ);
        LatePorts::declare(io);
        Self
    }
}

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
        place.blade_arena.clone(),
        Arc::clone(&place.tile_table),
        Arc::clone(&place.tile_frames),
        place.visible_blades.clone(),
        Arc::clone(&place.foliage_indirect),
        Arc::clone(&place.bands_buffer),
        Arc::clone(&place.interactors),
        Arc::clone(&place.wind),
        view,
    );
    let look = FoliageLook {
        quality: settings.quality,
        lod_distance_scale: settings.lod_distance_scale,
        blade_transmission: settings.blade_transmission,
        ..FoliageLook::default()
    };
    draw.blades.look = look;
    let mut occurrences = FoliageGBufferPass::new_portal_occurrences(
        device,
        place.blade_arena.clone(),
        Arc::clone(&place.tile_table),
        Arc::clone(&place.tile_frames),
        place.occurrence_blades.clone(),
        Arc::clone(&place.occurrence_indirect),
        Arc::clone(&place.bands_buffer),
        Arc::clone(&place.interactors),
        Arc::clone(&place.wind),
        view,
        OccurrenceInputs {
            chains: place.occurrence_chains.clone(),
            chain_views: Arc::clone(&place.chain_views),
        },
    );
    occurrences.blades.look = look;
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
/// The stored plants' gate to the frame's virtual-geometry run, shared by the
/// cull (which lists its plants far while the run's pipelines compile) and the
/// pass that opens it.
#[derive(Default)]
struct StoredVgGate(helio_mesh_api::VgRunGate);

#[derive(Default)]
struct StoredRows(Option<Arc<helio_pass_foliage_place::StoredImpostorSource>>);

/// The second half of the stored cull (`StoredCullPass::late_pass`), made with the first and waiting
/// for its node in the G-buffer phase. Only with `foliage.stored_cull_occlusion`.
#[derive(Default)]
struct StoredCullLate(Option<Box<dyn helio_core::RenderPass>>);

/// Where the stored cull's second half runs among the G-buffer phase's drawers: after the meshes'
/// batch (0) and the stored plants drawn with the classic drawer (`CLASSIC_SOURCES_ORDER`, 5), whose
/// depth it culls by, and before every drawer of far stored plants (the far points' resolve, 21; the
/// impostors, `IMPOSTOR_DRAWER_ORDER`).
const STORED_CULL_LATE_ORDER: i32 = 10;
// The passes that turn the list's far plants into draws follow it, in this order, before their drawers.
const STORED_EXPAND_LATE_ORDER: i32 = STORED_CULL_LATE_ORDER + 1;
const STORED_POINTS_LATE_ORDER: i32 = STORED_CULL_LATE_ORDER + 2;
const _: () = assert!(
    STORED_POINTS_LATE_ORDER < 21
        && STORED_POINTS_LATE_ORDER < helio_mesh_api::IMPOSTOR_DRAWER_ORDER
);

/// Whether the G-buffer phase draws the frame's depth, which a second look at the stored plants culls by.
/// In a forward frame the meshes are drawn after that phase: the depth there would be the last frame's.
fn has_gbuffer_depth(build: &NodeBuild<'_, '_>) -> bool {
    lighting_model(build.env).is_none_or(|id| id != model::FORWARD)
}

/// The foliage settings of a build, and whether its stored cull runs in two passes against depth: then
/// the passes that read the list's far plants are built by their nodes inside the G-buffer phase, after
/// the cull's second half, and not by their nodes before the phase.
fn stored_settings(build: &NodeBuild<'_, '_>) -> (FoliageSettings, bool) {
    let settings = build
        .env
        .setting::<FoliageSettings>()
        .copied()
        .unwrap_or_default();
    let late = settings.enabled && settings.stored_cull_occlusion && has_gbuffer_depth(build);
    (settings, late)
}

/// Where the stored passes read the settings that apply to the next frame: the host's
/// (`StoredLive::from_source` in its configuration), else the values this graph is built with.
fn stored_live(build: &NodeBuild<'_, '_>) -> StoredLive {
    build
        .env
        .setting::<StoredLive>()
        .cloned()
        .unwrap_or_else(|| StoredLive::fixed(&stored_settings(build).0))
}

/// The level's wind as the stored passes lean their plants in it (`foliage.stored_sway`; the
/// placement resolves it and offers it, whichever node runs first).
fn stored_sway(build: &mut NodeBuild<'_, '_>) -> StoredSway {
    let strength = stored_settings(build).0.stored_sway;
    let wind = build.env.shared(StoredWind::default).clone();
    StoredSway::new(build.env.device, wind, strength)
}

/// Whether the graph's surfaces take the sun's shadow from rays, not from its maps.
fn surfaces_traced(build: &NodeBuild<'_, '_>) -> bool {
    build
        .env
        .setting::<helio_light_api::ShadowSettings>()
        .copied()
        .unwrap_or_default()
        .sun_mode
        .traces(build.env.device)
        && helio_frame_api::view::view_of(build.env).is_primary()
}

/// The stored plants' cluster casters, shared by the node that lists their impostors and the node
/// that feeds them.
#[derive(Default)]
struct StoredCladeShadows(std::sync::Arc<helio_pass_foliage_place::StoredCladeCasters>);

/// The impostor expansion of the stored plants, where `in_phase` says this node is the one that builds
/// it (see [`stored_settings`]).
fn add_stored_expand(build: &mut NodeBuild<'_, '_>, in_phase: bool) -> Result<(), String> {
    let (settings, late) = stored_settings(build);
    if !settings.enabled || late != in_phase {
        return Ok(());
    }
    let pass = StoredExpandPass::new(build.env.device, DEFAULT_INSTANCE_CAPACITY)
        .with_budget(
            settings.impostor_row_budget_mb,
            settings.thin_distant_impostors,
        )
        .with_live(stored_live(build))
        .with_bands(
            settings.impostor_depth_bands,
            settings.impostor_row_shrink_frames,
        )
        .with_cost(
            build.env.device,
            settings.impostor_band_balance,
            settings.stored_fast_workgroups,
        )
        .with_stats(build.env.stats);
    let pass = pass.with_sway(stored_sway(build));
    let pass = if settings.stored_reuse_lists {
        pass.with_list_revision(
            build
                .env
                .shared(helio_pass_foliage_place::StoredListRevision::default)
                .clone(),
        )
    } else {
        pass
    };
    let sources = build
        .env
        .shared(helio_mesh_api::ImpostorSources::default)
        .clone();
    let pass = pass.with_far_quads(sources.clone());
    sources.offer("foliage.stored", pass.source());
    build.env.shared(StoredRows::default).0 = Some(pass.source());
    // The same plants cast the sun's shadows: traced per pixel by the impostor feature's tracer
    // (each plant's atlas along the ray to the sun), drawn into the sun's static faces, or
    // both where rays shadow the surfaces and the faces serve only fog, flare and
    // transparency (`stored_sun_shadows`): no surface counts a plant twice.
    let surfaces_traced = surfaces_traced(build);
    let casts = helio_pass_foliage_place::stored_sun_shadows(&settings, surfaces_traced);
    let proxies = build
        .env
        .shared(helio_mesh_api::ShadowProxies::default)
        .clone();
    if casts.traced {
        proxies.offer_traced(
            "foliage.stored",
            pass.traced_source(settings.stored_traced_casters_k.saturating_mul(1024)),
        );
    }
    if casts.faces {
        pass.shadow_source()
            .set_clade_casters(build.env.shared(StoredCladeShadows::default).0.clone());
        pass.shadow_source()
            .set_row_limit(helio_pass_foliage_place::rows_in(
                settings.stored_shadow_row_budget_mb,
            ));
        pass.shadow_source()
            .set_shrink_after(settings.stored_shadow_row_shrink_builds);
        proxies.offer_source("foliage.stored", pass.shadow_source());
    }
    build.graph.add_pass(Box::new(pass));
    Ok(())
}

/// The far points' compute raster, where `in_phase` says this node is the one that builds it.
fn add_stored_points(build: &mut NodeBuild<'_, '_>, in_phase: bool) -> Result<(), String> {
    let (settings, late) = stored_settings(build);
    // Built with no far points too: the size is live, and the pass is a member only while it is over 0.
    if !settings.enabled || late != in_phase {
        return Ok(());
    }
    build.graph.add_pass(Box::new(
        helio_pass_foliage_place::StoredPointsPass::new(build.env.device)
            .with_live(stored_live(build)),
    ));
    Ok(())
}

#[derive(Default)]
struct PendingFoliage {
    boxes: Option<FoliageBoxesPass>,
    draw: Option<FoliageGBufferPass>,
    /// The same records, for the draw that lights them at once.
    forward: Option<BladeDraw>,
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
        registrar.consumes(helio_foliage_api::FOLIAGE_SOURCES);
        registrar.consumes(helio_foliage_api::FOLIAGE_WIND);
        registrar.consumes(helio_foliage_api::FOLIAGE_LAYERS);
        registrar.consumes(helio_foliage_api::FOLIAGE_INTERACTORS);
        registrar.consumes(helio_foliage_api::STORED_INSTANCES);
        registrar.consumes(helio_foliage_api::STORED_CELLS);
        registrar.consumes(helio_foliage_api::STORED_TYPES);
        registrar.consumes(helio_foliage_api::STORED_SELECTED);
        registrar.consumes(helio_foliage_api::STORED_SELECTED_DRAWS);
        registrar.consumes(helio_foliage_api::STORED_TYPE_ATLAS);
        registrar.consumes(helio_foliage_api::STORED_LAYER_ROWS);
        registrar.consumes(helio_foliage_api::STORED_LIMITED_ROWS);
        registrar.consumes(helio_mesh_api::IMPOSTOR_READY);
        registrar.consumes(helio_mesh_api::MESH_VERTICES);
        registrar.consumes(helio_mesh_api::MESH_INDICES);
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        // Blades and tufts are placed on the GPU from the layers: no
        // acceleration structure holds them.
        registrar.untraced_geometry(helio_foliage_api::FOLIAGE_LAYERS.name());
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swap_group(&[
            helio_core::graph::type_name_of::<FoliagePlaceNode>(),
            helio_core::graph::type_name_of::<FoliageGBufferPass>(),
            helio_core::graph::type_name_of::<FoliageForwardPass>(),
            helio_core::graph::type_name_of::<FoliageBoxesPass>(),
        ]);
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
                    let mut passes = foliage_passes(
                        build.env.device,
                        &settings,
                        build.env.stats,
                        helio_frame_api::view::view_of(build.env),
                    );
                    // Foliage grows on the first present ground a terrain offers this
                    // list, whether its node runs before this one or after.
                    passes
                        .place
                        .set_grounds(build.env.shared(OfferedGrounds::default).clone());
                    if settings.stored_sway > 0.0 {
                        passes
                            .place
                            .set_stored_wind(build.env.shared(StoredWind::default).clone());
                    }
                    helio_frame_api::wind::request(build)?;
                    build
                        .graph
                        .add_pass(Box::new(FoliagePlaceNode::new(passes.place)));
                    let forward = passes.draw.blades.again(build.env.device);
                    let pending = build.env.shared(PendingFoliage::default);
                    pending.forward = Some(forward);
                    pending.boxes = Some(passes.boxes);
                    pending.draw = Some(passes.draw);
                    pending.occurrences = Some(passes.occurrences);
                    Ok(())
                },
            )
            .with_ports::<FoliagePlaceNodePorts>()
            .before_phase(Phase::GBuffer, 0),
        );

        registrar.node(
            pass_node(
                "foliage_stored_cull",
                "Foliage: Cull Stored Plants",
                CATEGORY,
                "Culls the level's stored foliage layers (cells, then plants) against the view and lists the survivors, near or far by the impostor switch, for the passes that draw them. With `foliage.stored_cull_occlusion`, sets aside the cells and far plants the last frame's depth hides, for Foliage: Recover Stored Plants.",
                |build| {
                    let enabled = build
                        .env
                        .setting::<FoliageSettings>()
                        .is_none_or(|settings| settings.enabled);
                    if !enabled {
                        return Ok(());
                    }
                    let switch = build
                        .env
                        .setting::<helio_mesh_api::ImpostorSwitch>()
                        .copied()
                        .unwrap_or_default();
                    let sway = stored_sway(build);
                    let mut cull =
                        StoredCullPass::new(build.env.device, switch, 0.0)
                        .with_sway(sway)
                        .with_listing(build.env.shared(helio_pass_foliage_place::StoredListing::default).clone())
                        .with_live(stored_live(build))
                        .with_row_budget(build.env.shared(helio_pass_foliage_place::CladeRowBudget::default).clone())
                        .with_stats(build.env.stats)
                        // The run is built after this node: it answers through the offers what its bins hold.
                        .with_vg_run(
                            build.env.shared(StoredVgGate::default).0.clone(),
                            build.env.shared(helio_mesh_api::VgRunOffers::default).clone(),
                        )
                        .with_list_capacity(
                            build.env.setting::<FoliageSettings>().map_or(u32::MAX, |settings| settings.stored_list_capacity_k.saturating_mul(1024)),
                        )
                        .with_reuse(build.env.setting::<FoliageSettings>().is_none_or(|settings| settings.stored_reuse_lists))
                        .with_list_revision(build.env.shared(helio_pass_foliage_place::StoredListRevision::default).clone());
                    // Depth, in two passes: the second half is made here, with the list it shares, and
                    // waits for its node in the phase. Without it the first half culls by the view alone.
                    if stored_settings(build).1 {
                        let late = cull.late_pass(build.env.device);
                        build.env.shared(StoredCullLate::default).0 = Some(Box::new(late));
                    }
                    build.graph.add_pass(Box::new(cull));
                    Ok(())
                },
            )
            .with_ports::<CullPorts>()
            .before_phase(Phase::GBuffer, 1),
        );

        registrar.node(
            pass_node(
                "foliage_stored_expand",
                "Foliage: Stored Plants As Impostors",
                CATEGORY,
                "Turns the stored plants the cull listed as far into impostor instances, a run a \
                 baked atlas, and offers them to the mesh impostor drawer, which draws them with \
                 the atlases it holds. A plant whose atlas is not resident draws nothing here.",
                |build| add_stored_expand(build, false),
            )
            .with_ports::<ExpandPorts>()
            .before_phase(Phase::GBuffer, 2),
        );

        registrar.node(
            pass_node(
                "foliage_stored_cull_late",
                "Foliage: Recover Stored Plants",
                CATEGORY,
                "The second half of the stored cull (`foliage.stored_cull_occlusion`): builds a depth pyramid from this frame's depth so far (the meshes, the near stored plants) and lists the cells and far plants the first half set aside that it does not hide. A plant is left out only when the last frame's depth and this frame's both hide it. Needs Foliage: Cull Stored Plants before it.",
                |build| {
                    let Some(late) = build.env.shared_existing::<StoredCullLate>().and_then(|shared| shared.0.take()) else {
                        return Ok(());
                    };
                    let (width, height) = build.env.internal_size();
                    let listing = build.env.shared(helio_pass_foliage_place::StoredListing::default).clone();
                    let outer = build.graph.member_gate();
                    build.graph.set_member_gate(Some(listing.gate(outer.clone())));
                    build.graph.add_pass(Box::new(HiZBuildPass::mid_frame(
                        build.env.device,
                        build.env.queue,
                        width,
                        height,
                        "StoredFoliageCullHiZ",
                        StoredCullPass::LATE_HIZ,
                    )));
                    build.graph.add_pass(late);
                    build.graph.set_member_gate(outer);
                    Ok(())
                },
            )
            .with_ports::<LateCullNodePorts>()
            .drawer(Phase::GBuffer, STORED_CULL_LATE_ORDER),
        );

        registrar.node(
            pass_node(
                "foliage_stored_expand_in_phase",
                "Foliage: Stored Plants As Impostors (After Recovery)",
                CATEGORY,
                "Foliage: Stored Plants As Impostors, run inside the G-buffer phase after Foliage: Recover Stored Plants so the plants that node lists are drawn in the frame it lists them. A member only with `foliage.stored_cull_occlusion`, in place of the node before the phase.",
                |build| add_stored_expand(build, true),
            )
            .with_ports::<ExpandPorts>()
            .drawer(Phase::GBuffer, STORED_EXPAND_LATE_ORDER),
        );

        registrar.node(
            pass_node(
                "foliage_stored_late",
                "Foliage: Occlude Far Stored Impostors",
                CATEGORY,
                "Between the two impostor drawers: builds a depth pyramid from the depth drawn so far and \
                 leaves out of the stored plants' later depth bands what it proves hidden, offering the rest to \
                 the late impostor drawer. A member only with `foliage.stored_occlusion`.",
                |build| {
                    let settings = build.env.setting::<FoliageSettings>().copied().unwrap_or_default();
                    if !settings.enabled || !settings.stored_occlusion || !has_gbuffer_depth(build) {
                        return Ok(());
                    }
                    let Some(rows) = build.env.shared(StoredRows::default).0.clone() else {
                        return Ok(());
                    };
                    let (width, height) = build.env.internal_size();
                    let late = helio_pass_foliage_place::StoredLatePass::new(build.env.device, rows.clone());
                    build.env.shared(helio_mesh_api::ImpostorLateSources::default).offer("foliage.stored.late", late.source());
                    // Split only here, where the other bands have a drawer.
                    rows.split_at(settings.stored_occlusion_early_percent);
                    let listing = build.env.shared(helio_pass_foliage_place::StoredListing::default).clone();
                    let outer = build.graph.member_gate();
                    build.graph.set_member_gate(Some(listing.gate(outer.clone())));
                    build.graph.add_pass(Box::new(HiZBuildPass::mid_frame(
                        build.env.device,
                        build.env.queue,
                        width,
                        height,
                        "StoredFoliageHiZ",
                        STORED_LATE_HIZ,
                    )));
                    build.graph.add_pass(Box::new(late));
                    build.graph.set_member_gate(outer);
                    Ok(())
                },
            )
            .with_ports::<LateNodePorts>()
            // After the impostor drawer, before its late one.
            .drawer(Phase::GBuffer, helio_mesh_api::IMPOSTOR_DRAWER_ORDER + 2),
        );

        registrar.node(
            pass_node(
                "foliage_stored_near",
                "Foliage: Stored Plants As Geometry",
                CATEGORY,
                "Turns the stored plants the cull listed as near into instances of the meshes' classic G-buffer \
                 drawer (real geometry from the plants' records, a counting sort into one draw a mesh section), \
                 which dissolves them into the impostors over the impostor switch's band. A plant whose mesh the \
                 meshes' host does not hold yet stays an impostor.",
                |build| {
                    let settings = build.env.setting::<FoliageSettings>().copied().unwrap_or_default();
                    if !settings.enabled || !settings.near_geometry {
                        return Ok(());
                    }
                    let Some(link) = build.env.setting::<helio_mesh_api::OwnedGeometryLink>().cloned() else {
                        return Ok(());
                    };
                    let pass = helio_pass_foliage_place::StoredNearPass::new(
                        build.env.device,
                        link,
                        settings.near_max_plants,
                        settings.near_hashed_alpha,
                        settings.near_ground_conform,
                    )
                    .with_sway(stored_sway(build))
                    .with_stats(build.env.stats);
                    let pass = if settings.stored_reuse_lists {
                        pass.with_list_revision(build.env.shared(helio_pass_foliage_place::StoredListRevision::default).clone())
                    } else {
                        pass
                    };
                    build.env.shared(helio_mesh_api::ClassicSources::default).offer("foliage.stored.near", pass.source());
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<NearPorts>()
            .before_phase(Phase::GBuffer, 4),
        );

        registrar.node(
            pass_node(
                "foliage_stored_vg",
                "Foliage: Stored Plants With Virtual Geometry",
                CATEGORY,
                "Turns the stored plants the cull listed as near into instances of the frame's virtual-geometry \
                 run, drawn with the meshes. A member only while some stored layer asked for virtual geometry \
                 (off by default).",
                |build| {
                    let enabled = build
                        .env
                        .setting::<FoliageSettings>()
                        .is_none_or(|settings| settings.enabled);
                    if !enabled {
                        return Ok(());
                    }
                    // Open while this pass is a member; the run says through it when it can draw.
                    let gate = build.env.shared(StoredVgGate::default).0.clone();
                    build
                        .env
                        .shared(helio_mesh_api::VgRunOffers::default)
                        .offer("foliage.stored", gate.clone());
                    // Placements are tested against the last frame's depth only where the setting asks: that test
                    // has no second chance, and the run's own depth test has two passes.
                    let live = stored_live(build);
                    let sway = stored_sway(build);
                    let mut pass = StoredVgPass::new(build.env.device, gate)
                        .with_live(live)
                        .with_sway(sway)
                        .with_stats(build.env.stats)
                        .with_row_budget(build.env.shared(helio_pass_foliage_place::CladeRowBudget::default).clone());
                    // Their clusters cast into the sun's faces where the stored plants are in them
                    // (`clade.shadow_source`); the expansion node offered the impostor side.
                    let in_faces = helio_pass_foliage_place::stored_sun_shadows(
                        &stored_settings(build).0,
                        surfaces_traced(build),
                    )
                    .faces;
                    if let Some(link) = build.env.setting::<helio_mesh_api::OwnedGeometryLink>().cloned() {
                        if in_faces {
                            let casters = build.env.shared(StoredCladeShadows::default).0.clone();
                            let switch = build
                                .env
                                .setting::<helio_mesh_api::ImpostorSwitch>()
                                .copied()
                                .unwrap_or_default();
                            build
                                .env
                                .shared(helio_mesh_api::ShadowProxies::default)
                                .offer_cluster_source(casters.clone());
                            pass = pass.with_clade_shadows(casters, link, switch);
                        }
                    }
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .with_ports::<VgPorts>()
            .before_phase(Phase::GBuffer, 3),
        );

        registrar.node(
            pass_node(
                "foliage_stored_points",
                "Foliage: Stored Far Points",
                CATEGORY,
                "Rasterises the stored plants the cull handed over as points (a far plant under the handover size) by compute from their atlas's thumbs (16 x 16 texels a view), nearest sample per pixel, for the resolve that writes them into the G-buffer. A member only while `foliage.far_point_size` is above 0.",
                |build| add_stored_points(build, false),
            )
            .with_ports::<PointsPorts>()
            .before_phase(Phase::GBuffer, 4),
        );

        registrar.node(
            pass_node(
                "foliage_stored_points_in_phase",
                "Foliage: Stored Far Points (After Recovery)",
                CATEGORY,
                "Foliage: Stored Far Points, run inside the G-buffer phase after Foliage: Recover Stored Plants and before the points' resolve. A member only with `foliage.stored_cull_occlusion` and `foliage.far_point_size` above 0, in place of the node before the phase.",
                |build| add_stored_points(build, true),
            )
            .with_ports::<PointsPorts>()
            .drawer(Phase::GBuffer, STORED_POINTS_LATE_ORDER),
        );

        registrar.node(
            pass_node(
                "foliage_stored_points_resolve",
                "Foliage: Draw Stored Far Points",
                CATEGORY,
                "Writes each pixel's far point into the G-buffer (colour, normal, roughness, depth), so the lighting shadows and lights it like geometry. Needs Foliage: Stored Far Points before it.",
                |build| {
                    let settings = build.env.setting::<FoliageSettings>().copied().unwrap_or_default();
                    if !settings.enabled {
                        return Ok(());
                    }
                    let view = helio_frame_api::view::view_of(build.env);
                    let live = stored_live(build);
                    build
                        .graph
                        .add_pass(Box::new(crate::StoredPointsResolvePass::new(build.env.device, view).with_live(live)));
                    Ok(())
                },
            )
            .with_ports::<ResolvePorts>()
            .drawer(Phase::GBuffer, 21),
        );

        registrar.node(
            pass_node(
                "foliage_stored_selection_mask",
                "Selection: Selected Foliage Plants",
                CATEGORY,
                "Draws the selected stored plants into the selection mask, for the outline. Editor only; idle while no plant is selected.",
                |build| {
                    let sway = stored_sway(build);
                    build.graph.add_pass(Box::new(StoredSelectionPass::new(
                        build.env.device,
                        sway,
                    )));
                    Ok(())
                },
            )
            .with_ports::<StoredSelectionPorts>()
            .drawer(Phase::SelectionMask, 1),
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
            .with_ports::<BoxesPorts>()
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
            .with_ports::<DrawPorts>()
            .drawer(Phase::GBuffer, 20),
        );

        registrar.node(
            pass_node(
                "foliage_forward",
                "Foliage: Draw Lit",
                CATEGORY,
                "Draws placed foliage lit, in one forward pass. Needs Foliage Placement before it.",
                |build| {
                    let enabled = build
                        .env
                        .setting::<FoliageSettings>()
                        .is_none_or(|settings| settings.enabled);
                    // A graph that says nothing of its lighting has no other light for them.
                    let forward = lighting_model(build.env).is_none_or(|id| id == model::FORWARD);
                    if !enabled || !forward {
                        return Ok(());
                    }
                    let blades = build
                        .env
                        .shared_existing::<PendingFoliage>()
                        .and_then(|pending| pending.forward.take())
                        .ok_or_else(|| missing("Foliage Lit", "Foliage Placement"))?;
                    let room = FoliageForwardPass::fragment_room(build.env.device);
                    let light = ForwardLighting::of(build.env, room);
                    let draw = FoliageForwardPass::new(
                        build.env.device,
                        blades,
                        light,
                        build.env.scene_format(),
                        helio_frame_api::view::view_of(build.env),
                    );
                    build.graph.add_pass(Box::new(draw));
                    Ok(())
                },
            )
            .with_ports::<ForwardDrawPorts>()
            .stands_in_for(&pass_kind("foliage_gbuffer"))
            .drawer(Phase::Forward, 20),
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
            .with_ports::<OccurrenceDrawPorts>()
            .drawer(Phase::GBuffer, helio_portal_api::OCCURRENCE_ORDER),
        );
    }
}
