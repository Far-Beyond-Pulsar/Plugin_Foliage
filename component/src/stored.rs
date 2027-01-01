//! A foliage volume's stored layer in a level: the component that names the file, the
//! asset kind that decodes it on a SceneDB worker, and the binding that hands
//! the decoded layer to the component.
//!
//! The file is `helio_foliage_api::stored`'s format, beside the level (or
//! anywhere in the project). Decoding is the worker's job; the frame thread
//! only takes the finished `Arc` ([`bind`] runs during `World::pump_assets`),
//! so a level's trees never cost a frame.

mod assets;
mod brush_rule;
mod draw_distance;
#[cfg(feature = "gpu")]
mod edit;
mod file;
mod solid_kind;
#[cfg(feature = "gpu")]
mod stream;
pub use assets::*;
pub use brush_rule::*;
pub use draw_distance::*;
#[cfg(feature = "gpu")]
pub use edit::*;
pub use file::*;
pub use solid_kind::*;
#[cfg(feature = "gpu")]
pub use stream::*;

use engine_class_derive::{engine_class, world_component};
use helio_foliage_api::{
    LAYER_VIRTUAL_GEOMETRY, StoredCell, StoredInstance, StoredType, StoredTypeGeometry,
    StoredTypeGpu,
};
use pulsar_scenedb::AssetId;
use std::sync::Arc;

/// A build that draws nothing edits no plants.
#[cfg(not(feature = "gpu"))]
#[derive(Clone, Debug)]
pub enum VolumeEdit {}

/// A build that draws nothing shares no plant edits.
#[cfg(not(feature = "gpu"))]
#[derive(Clone, Debug, Default)]
pub struct SharedPlants;

/// A build that draws nothing loads every layer whole.
#[cfg(not(feature = "gpu"))]
#[derive(Debug)]
pub enum StreamedFile {}

/// The class name level files use.
pub const FOLIAGE_VOLUME_CLASS_NAME: &str = "FoliageVolume";
/// The SceneDB asset kind of a stored foliage file.
pub const STORED_FOLIAGE_ASSET_KIND: &str = "pulsar.foliage.stored";

/// Which loaded file a component's `instances` and `cells` hold: the content id
/// SceneDB interns their GPU copy under (zero until the file is bound).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StoredLayerKey(pub u128);

/// A foliage volume: all of a level's foliage. Plants of the `mesh` kind (trees,
/// bushes, rocks) are stored one by one in a binary file and drawn from their packed
/// records without a level object each; procedural types (`plants`: blades and blocky
/// grass) are placed on the GPU around the camera and pushed aside, swaying in the wind.
#[engine_class(
    category = "Rendering",
    clone,
    debug,
    serialize,
    deserialize,
    scene_store
)]
pub struct FoliageVolume {
    /// The foliage file, relative to the project (`assets/forest.foliage`).
    #[property]
    #[serde(default)]
    pub file: String,

    /// Off: the layer draws nothing and its file is not read.
    #[property]
    #[serde(default = "enabled")]
    pub enabled: bool,

    /// Draw near plants with virtual geometry; off: plants draw as impostors at every distance.
    /// Virtual geometry is opt-in per layer: off, no geometry is asked of the meshes' host for the
    /// layer's types and nothing of it enters the virtual-geometry run.
    #[property]
    #[serde(default)]
    pub virtual_geometry: bool,

    /// Decals paint these plants. Off: a decal whose box reaches one leaves it as it is, at every
    /// distance.
    #[property]
    #[serde(default = "enabled")]
    pub receives_decals: bool,

    /// The volume's plants cast shadows. Off: the sun's shadow maps and tracer, the canopy's cover
    /// and the ray-traced scene leave them out, so they are also missing from traced reflections.
    #[property]
    #[serde(default = "enabled")]
    pub casts_shadows: bool,

    /// How much the volume's plants move in the level's wind: 1 as authored, 0 still. The file's
    /// plants also need the project setting `foliage.stored_sway` above 0.
    #[property(min = 0.0, max = 4.0, step = 0.05)]
    #[serde(default = "one")]
    pub wind_strength: f32,

    /// Half the side, in metres, of the square around the object that holds the volume's plants;
    /// 0: no bounds of its own. Procedural plant types grow no farther, and the brush puts no plant
    /// outside it. The object's X and Z scale apply. Plants already in the file outside it stay.
    #[property(min = 0.0, max = 100000.0, step = 1.0)]
    #[serde(default)]
    pub bounds_half_extent: f32,

    /// The procedural plant types grown around the camera (blades, blocky grass), at most
    /// [`crate::MAX_PLANT_TYPES`]. A volume with none draws only its file.
    #[property]
    #[serde(default)]
    pub plants: Vec<crate::PlantType>,

    /// How the Foliage brush puts each of the file's meshes down; a mesh without a rule takes
    /// the defaults.
    #[property]
    #[serde(default)]
    pub brush_rules: Vec<PlantBrushRule>,

    /// How far the plants of each kind are drawn. Their Clade, their impostor and the shadow they
    /// cast end at the same distance. Empty: every plant is drawn at any distance.
    #[property]
    #[serde(default)]
    pub draw_distances: Vec<PlantDrawDistance>,

    /// Trunks and rocks are in the way of players, vehicles, shots and NPCs. Leaves, grass and
    /// thin twigs never are, nor is what `plants` grows. Off: nothing of the volume is.
    #[property]
    #[serde(default = "enabled")]
    pub solid: bool,

    /// Which kinds are solid, where not all of them are to be.
    #[property]
    #[serde(default)]
    pub solid_kinds: Vec<PlantSolidity>,

    /// The file as the world resolves it: set from `file`, never saved.
    #[serde(skip)]
    pub asset: AssetId,

    /// Which file the fields below hold; the id their GPU copy is interned under.
    #[serde(skip)]
    pub key: StoredLayerKey,

    /// Which type tables the component holds: `key` with the volume's own choices in it, so two
    /// volumes of one file that choose differently keep a table each and share the plants.
    #[serde(skip)]
    pub type_key: StoredLayerKey,

    /// The plants, packed in one 16-byte slot each, two for one that hangs, is stretched or
    /// mirrored (`helio_foliage_api::StoredInstance`): the cells say which.
    #[gpu(buffer = "foliage_stored_instances", mirror = Once, content_id = "key", patch)]
    #[serde(skip)]
    pub instances: Arc<[StoredInstance]>,

    /// The cells, 32 bytes each (`helio_foliage_api::StoredCell`).
    #[gpu(buffer = "foliage_stored_cells", mirror = Once, content_id = "key", patch)]
    #[serde(skip)]
    pub cells: Arc<[StoredCell]>,

    /// The types' sizes for the cull, one `StoredTypeGpu` each.
    #[gpu(buffer = "foliage_stored_types", mirror = Once, content_id = "type_key")]
    #[serde(skip)]
    pub type_params: Arc<[StoredTypeGpu]>,

    /// The layer's flags for the cull (`helio_foliage_api::LAYER_VIRTUAL_GEOMETRY`), a word a layer
    /// in a column of its own: all zero when no layer asked for virtual geometry, which keeps the
    /// virtual-geometry run out of the graph. Derived from `virtual_geometry`, never saved.
    #[gpu(buffer = "foliage_stored_layer_flags")]
    #[serde(skip)]
    pub layer_flags: Vec<u32>,

    /// Each type's geometry key for the meshes' host (`helio_mesh_api::owned_geometry_key` of its mesh
    /// and materials), one `StoredTypeGeometry` each.
    // Read at the type table's place in its pool, so interned under the same key.
    #[gpu(buffer = "foliage_stored_type_geometry", mirror = Once, content_id = "type_key")]
    #[serde(skip)]
    pub type_geometry: Arc<[StoredTypeGeometry]>,

    /// What the types are (mesh, materials, size), for the CPU side.
    #[serde(skip)]
    pub types: Arc<Vec<StoredType>>,

    /// How many plants there are of each type, in the types' order: counted by the loader.
    #[serde(skip)]
    pub kind_counts: Arc<[u32]>,

    /// Edge of a cell in metres.
    #[serde(skip)]
    pub cell_edge: f32,

    /// What has been changed about the plants since the file was loaded (`stored::edit`).
    #[serde(skip)]
    pub edit: Option<Arc<VolumeEdit>>,

    /// Edits of files this volume named before and names no more, at most one a file: a level save
    /// still writes them, and naming the file again brings them back.
    #[serde(skip)]
    pub aside: Vec<Arc<VolumeEdit>>,

    /// What has been changed, as a shared session tells it (`stored::edit::shared`).
    #[serde(skip)]
    pub shared: SharedPlants,

    /// The `file` the arrays were loaded for: they lag behind `file` while its load is under way.
    #[serde(skip)]
    pub bound_file: String,

    /// The file of a layer whose cells are loaded by distance (`stored::stream`): `instances`
    /// and `cells` then hold only the plants that are in.
    #[serde(skip)]
    pub stream: Option<Arc<StreamedFile>>,

    /// The cell table the viewport pick walks, built on the first pick (stored_pick); a new file resets it.
    #[serde(skip)]
    pub pick: crate::stored_pick::LazyPickGrid,
}

fn enabled() -> bool {
    true
}

fn one() -> f32 {
    1.0
}

/// The most a volume scales its plants' movement in the wind.
pub const MAX_WIND_STRENGTH: f32 = 4.0;

impl Default for FoliageVolume {
    /// A volume with no file, switched off.
    fn default() -> Self {
        Self {
            file: String::new(),
            enabled: false,
            virtual_geometry: false,
            receives_decals: true,
            casts_shadows: true,
            wind_strength: 1.0,
            bounds_half_extent: 0.0,
            plants: Vec::new(),
            brush_rules: Vec::new(),
            draw_distances: Vec::new(),
            solid: true,
            solid_kinds: Vec::new(),
            asset: AssetId::ZERO,
            key: StoredLayerKey::default(),
            type_key: StoredLayerKey::default(),
            instances: Arc::from([]),
            cells: Arc::from([]),
            type_params: Arc::from([]),
            layer_flags: Vec::new(),
            type_geometry: Arc::from([]),
            types: Arc::default(),
            kind_counts: Arc::from([]),
            cell_edge: 0.0,
            edit: None,
            aside: Vec::new(),
            shared: SharedPlants::default(),
            bound_file: String::new(),
            stream: None,
            pick: Default::default(),
        }
    }
}

#[world_component(
    decode = decode,
    property_written = property_written,
    carry_over = carry_over
)]
impl FoliageVolume {}

impl FoliageVolume {
    /// A switched-on volume drawing `file` (project-relative), loading it.
    pub fn naming(file: String) -> Self {
        let mut volume = Self {
            file,
            enabled: true,
            ..Self::default()
        };
        attach(&mut volume);
        volume
    }

    /// The meshes' geometry the layer asks for: `(mesh asset, materials)` of each type, keyed by
    /// `helio_mesh_api::owned_geometry_key`. Empty unless the layer draws near plants with virtual
    /// geometry (`virtual_geometry`), so a layer without it asks the meshes' host for nothing.
    pub fn geometry_wants(&self) -> Vec<(&str, &str)> {
        if !self.virtual_geometry || !self.enabled {
            return Vec::new();
        }
        self.types
            .iter()
            .map(|t| (t.mesh.as_str(), t.materials.as_str()))
            .collect()
    }
}

impl FoliageVolume {
    /// Whether the brush may put a plant at `x`, `z` of the volume's space ([`Self::bounds_half_extent`]).
    pub(crate) fn holds(&self, x: f32, z: f32) -> bool {
        let half = self.bounds_half_extent;
        !(half > 0.0) || (x.abs() <= half && z.abs() <= half)
    }
}

impl FoliageVolume {
    /// Takes the plants out of the arrays, so nothing draws, picks or collides with them: a volume
    /// switched off, or naming no file. Its types and plant edits are kept.
    pub(crate) fn unload(&mut self) {
        self.stream = None;
        self.key = StoredLayerKey::default();
        self.instances = Arc::from([]);
        self.cells = Arc::from([]);
        self.pick = Default::default();
        #[cfg(feature = "gpu")]
        self.lay_out_types();
    }
}

/// Points the component at the file `file` names; the world loads and binds it. Without one (no
/// file, or switched off) its plants are unloaded.
fn attach(component: &mut FoliageVolume) {
    component.layer_flags = vec![if component.virtual_geometry {
        LAYER_VIRTUAL_GEOMETRY
    } else {
        0
    }];
    component.asset = if component.enabled && !component.file.trim().is_empty() {
        match engine_state::get_project_path() {
            Some(root) => asset_of(&source_path(&root, &component.file)),
            None => {
                tracing::warn!(
                    "FoliageVolume: no project path, cannot resolve '{}'",
                    component.file
                );
                AssetId::ZERO
            }
        }
    } else {
        AssetId::ZERO
    };
    // Nothing binds a volume that names no asset: what an earlier one bound goes here.
    if component.asset == AssetId::ZERO {
        component.unload();
    }
}

/// The absolute path of a project-relative file (an absolute one stays).
pub fn source_path(project_root: &str, file: &str) -> String {
    let path = std::path::Path::new(file.trim());
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::path::Path::new(project_root).join(path)
    };
    abs.to_string_lossy().into_owned()
}

fn decode(data: &serde_json::Value) -> Result<FoliageVolume, String> {
    let mut component: FoliageVolume = pulsar_world_registry::decode_json(data)?;
    attach(&mut component);
    Ok(component)
}

/// A write to `file` or `enabled` (or the whole value) loads the file it now names.
fn property_written(component: &mut FoliageVolume, property: Option<&str>) {
    if matches!(
        property,
        None | Some("file") | Some("enabled") | Some("virtual_geometry")
    ) {
        attach(component);
    }
    // Without a renderer there are no tables to lay out.
    #[cfg(feature = "gpu")]
    if matches!(
        property,
        Some("receives_decals" | "casts_shadows" | "wind_strength" | "draw_distances")
    ) {
        component.lay_out_types();
    }
}

/// The volume being replaced hands its unsaved plant edits to the one taking its place
/// (`stored::edit`): the data a component decodes from never holds them.
fn carry_over(previous: &FoliageVolume, next: &mut FoliageVolume) {
    #[cfg(feature = "gpu")]
    next.take_edits(previous);
    #[cfg(not(feature = "gpu"))]
    let _ = (previous, next);
}

/// The asset a component names, declared so the world loads it.
pub fn asset_of(file: &str) -> AssetId {
    helio_component::asset_component::declared_asset_id(STORED_FOLIAGE_ASSET_KIND, file)
}

impl pulsar_scenedb::handle_ledger::ContentAddressed for StoredLayerKey {
    fn content_id(&self) -> pulsar_scenedb::handle_ledger::HandleId {
        pulsar_scenedb::handle_ledger::HandleId(self.0)
    }
}
