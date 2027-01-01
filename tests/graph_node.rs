//! The foliage passes are nodes of render graphs: registered by the
//! plugin's root (through its render feature), placed where the default
//! pipeline ran them, with the pins their passes declare, built from a graph
//! asset, and absent (with the reason) while the plugin is disabled.

// The plugin as a game links it: its root, with every registration.
use foliage_plugin as _;

use std::sync::{Arc, Mutex};

use engine_backend::subsystems::render::helio_renderer::{pipelines, render_features};
use helio::{DebugDrawState, PassBuildContext, RendererConfig};
use helio_feature_api::{ExtensionPoint, Feature, FeatureRegistrar};
use helio_frame_api::lighting::{LightingModel, RegisterLightingModel, Shading, model};
use helio_graph_asset::{NodeInstance, NodeRegistry, validate};
use helio_presets::Preset;
use pulsar_scenedb::gpu::{EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore};

const PLUGIN: &str = "pulsar.foliage";

/// Every pass node of the plugin: kind, owning feature, a fragment of the
/// name of the pass it builds, and whether the pass declares ports.
const NODES: &[(&str, &str, &str, bool)] = &[
    (
        "helio.pass.foliage_place",
        "helio.foliage",
        "FoliagePlace",
        true,
    ),
    (
        "helio.pass.foliage_boxes",
        "helio.foliage",
        "FoliageBoxes",
        true,
    ),
    (
        "helio.pass.foliage_gbuffer",
        "helio.foliage",
        "FoliageGBuffer",
        true,
    ),
    // What portal chains show, drawn through them (a G-buffer drawer after the
    // portals' mask).
    (
        "helio.pass.foliage_gbuffer_portal_occurrences",
        "helio.foliage",
        "FoliageGBufferPortalOccurrences",
        true,
    ),
    (
        "helio.pass.foliage_forward",
        "helio.foliage",
        "FoliageForward",
        true,
    ),
];

/// A pipeline the plugin's nodes are placed in.
struct Case {
    name: &'static str,
    preset: fn(&NodeRegistry) -> Preset,
    /// The plugin's node kinds in the pipeline's order.
    kinds: &'static [&'static str],
    /// The plugin's passes the compiled pipeline holds, in order (a node that
    /// builds nothing under the default config is not listed).
    passes: &'static [&'static str],
}

const CASES: &[Case] = &[
    Case {
        name: "deferred",
        preset: |_| Preset::Deferred,
        kinds: &[
            "helio.pass.foliage_place",
            "helio.pass.foliage_boxes",
            "helio.pass.foliage_gbuffer",
            "helio.pass.foliage_gbuffer_portal_occurrences",
        ],
        // The draw through portals builds but is a member only while the frame
        // has portal chains: not among the scene-less graph's passes.
        passes: &["FoliagePlace", "FoliageBoxes", "FoliageGBuffer"],
    },
    // The G-buffer's draw is there for a frame whose surfaces something changes in the
    // G-buffer; in others its stand-in lights the foliage as it draws it. The
    // stand-in is a member only while the scene holds foliage types, so the
    // scene-less graph lists neither draw (`feature/gbuffer/tests/like_deferred_gpu.rs`
    // draws a meadow through it).
    Case {
        name: "forward",
        preset: |_| Preset::Forward,
        kinds: &[
            "helio.pass.foliage_place",
            "helio.pass.foliage_boxes",
            "helio.pass.foliage_gbuffer",
            "helio.pass.foliage_gbuffer_portal_occurrences",
            "helio.pass.foliage_forward",
        ],
        passes: &["FoliagePlace", "FoliageBoxes"],
    },
];

/// The plugin gate is process-wide state and a wgpu device is one at a time
/// (Pulsar-Native#1647): every test takes this first.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: helio::required_wgpu_features(adapter.features()),
                required_limits: helio::required_wgpu_limits(adapter.limits()),
                experimental_features: helio::required_experimental_features(adapter.features()),
                ..Default::default()
            })
            .await
            .ok()?;
        Some((Arc::new(device), Arc::new(queue)))
    })
}

fn buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::UNIFORM
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn configured() -> RendererConfig {
    // The renderer config with the plugins' settings, as a host makes it.
    render_features::configure(RendererConfig::new(
        320,
        180,
        wgpu::TextureFormat::Rgba8Unorm,
    ))
}

fn registry() -> NodeRegistry {
    let features = render_features::plugin_features().with(ForwardModel);
    helio_presets::graphs::registry_with(&features)
}

/// The `forward` lighting model, which the light plugin registers in a game and
/// this test links no other plugin for. Without a model the forward preset
/// resolves to unlit and has no forward phase to place a node in.
struct ForwardModel;

impl Feature for ForwardModel {
    fn id(&self) -> &'static str {
        "test.forward_model"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.lighting_model(
            LightingModel::new(model::FORWARD, Shading::Forward)
                .at(ExtensionPoint("test.forward_model")),
        );
    }
}

fn is_ours(kind: &str) -> bool {
    NODES.iter().any(|(ours, ..)| *ours == kind)
}

/// The case's pipeline as a graph asset over `registry`.
fn asset_of(case: &Case, registry: &NodeRegistry) -> helio_graph_asset::GraphAsset {
    helio_presets::graphs::graph_asset((case.preset)(registry), registry)
}

/// Every node instance of the asset, in its sections too.
fn instances_mut(
    asset: &mut helio_graph_asset::GraphAsset,
) -> impl Iterator<Item = &mut NodeInstance> {
    asset
        .nodes
        .iter_mut()
        .chain(asset.sections.iter_mut().flat_map(|s| s.nodes.iter_mut()))
}

/// Compiles `asset` and lists the plugin's passes in order (`None`: no GPU).
fn plugin_passes(asset: &helio_graph_asset::GraphAsset) -> Option<Vec<&'static str>> {
    let (device, queue) = device()?;
    let gpu = EngineGpuContext::new(Arc::clone(&device), Arc::clone(&queue));
    let store = SceneGpuStore::new(
        &gpu,
        SceneGpuConfig {
            classes: Vec::new(),
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    );
    let camera = buffer(&device, 512);
    let debug_camera = buffer(&device, 64);
    let stats = helio::FrameStats::new(&device);
    let mut env = helio_graph_asset::build_env(&PassBuildContext {
        device: &device,
        queue: &queue,
        config: configured(),
        debug_state: Arc::new(Mutex::new(DebugDrawState::default())),
        camera_buffer: &camera,
        debug_camera_buffer: &debug_camera,
        stats: &stats,
        owns_device: false,
        scene_db: GpuMirrorHandle::new(Arc::new(store), Arc::clone(&queue)),
    });
    let graph = helio_graph_asset::compile(asset, &registry(), &mut env)
        .unwrap_or_else(|errors| panic!("the graph builds: {errors:?}"));
    Some(
        graph
            .pass_states()
            .into_iter()
            .filter(|state| state.state != helio_core::graph::RunState::NotMember)
            .filter_map(|state| {
                NODES
                    .iter()
                    .map(|(_, _, name, _)| *name)
                    .find(|name| state.pass == *name)
            })
            .collect(),
    )
}

#[test]
fn the_plugin_registers_its_nodes_where_the_default_pipeline_ran_them() {
    let _serial = serial();
    pulsar_plugins::deactivate();
    let registry = registry();
    for (kind, feature, _, _) in NODES {
        let node = registry
            .get(kind)
            .unwrap_or_else(|| panic!("`{kind}` is registered"));
        assert_eq!(registry.feature_of(kind), Some(*feature), "{kind}");
        assert!(node.params.iter().any(|p| p.key == "enabled"), "{kind}");
        assert!(node.placement.is_some(), "{kind}: placed in the frame");
    }
    for case in CASES {
        let preset = (case.preset)(&registry);
        let kinds: Vec<String> = preset
            .nodes(&registry)
            .into_iter()
            .map(|node| node.kind)
            .filter(|kind| is_ours(kind))
            .collect();
        assert_eq!(
            kinds, case.kinds,
            "{}: the plugin's nodes in order",
            case.name
        );
    }
}

#[test]
fn the_graph_builds_the_passes_and_enabled_bypasses_them() {
    let _serial = serial();
    pulsar_plugins::deactivate();
    let registry = registry();
    for case in CASES {
        let mut asset = asset_of(case, &registry);
        let Some(passes) = plugin_passes(&asset) else {
            eprintln!("GPU_VALIDATION_SKIPPED_NO_ADAPTER: {PLUGIN} graph nodes");
            return;
        };
        assert_eq!(
            passes, case.passes,
            "{}: the plugin's passes in order",
            case.name
        );

        // The Enabled parameter bypasses the node: no pass.
        for node in instances_mut(&mut asset).filter(|n| is_ours(&n.kind)) {
            node.params.insert("enabled".into(), false.into());
        }
        assert_eq!(
            plugin_passes(&asset),
            Some(Vec::new()),
            "{}: every node bypassed",
            case.name
        );
    }
}

#[test]
fn each_node_has_the_pins_its_passes_declare() {
    let _serial = serial();
    pulsar_plugins::deactivate();
    let registry = pipelines::graph_node_registry();
    for (kind, _, _, declares) in NODES {
        let node = registry
            .get(kind)
            .unwrap_or_else(|| panic!("`{kind}` is registered"));
        let ports = node.ports(&Default::default());
        assert!(!*declares || !ports.is_empty(), "{kind} declares ports");
        eprintln!("NODE_PORTS {kind} {ports:?}");
    }
}

#[test]
fn a_disabled_plugin_has_no_nodes_and_a_graph_naming_them_says_so() {
    let _serial = serial();
    pulsar_plugins::deactivate();
    let with_plugin = registry();
    let mut asset = asset_of(&CASES[0], &with_plugin);
    asset.nodes.retain(|n| !is_ours(&n.kind));
    for (kind, ..) in NODES {
        asset
            .nodes
            .push(NodeInstance::new(format!("ours:{kind}"), *kind));
    }

    pulsar_plugins::activate(&pulsar_plugins::resolve(
        pulsar_plugins::installed(),
        &pulsar_plugins::ProjectPlugins::default().with(&[PLUGIN], false),
    ));
    let registry = pipelines::graph_node_registry();
    pulsar_plugins::deactivate();

    let validation = validate(&asset, &registry);
    let messages: Vec<_> = validation.errors().map(|d| d.message.clone()).collect();
    for (kind, ..) in NODES {
        assert!(registry.get(kind).is_none(), "`{kind}` is unregistered");
        assert_eq!(
            registry.absence(kind),
            Some(format!("plugin {PLUGIN} disabled").as_str()),
            "{kind}"
        );
        let expected = format!("missing node `{kind}` (plugin {PLUGIN} disabled)");
        assert!(messages.iter().any(|m| *m == expected), "{messages:?}");
    }
    // Enabled again, the registry follows.
    for (kind, ..) in NODES {
        assert!(pipelines::graph_node_registry().get(kind).is_some());
    }
}
