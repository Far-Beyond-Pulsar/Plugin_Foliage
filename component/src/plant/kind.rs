//! Plant kinds: one registration per kind, so a volume's types are not an enum
//! in the component and another plugin can add one.

use helio_foliage_api::FoliageKind;

/// The id of the kind stored plants are: a mesh drawn from the volume's file.
pub const MESH_PLANT_KIND: &str = "mesh";
/// The id of the procedural smooth blades.
pub const BLADES_PLANT_KIND: &str = "blades";
/// The id of the procedural blocky blades (voxel worlds' grass).
pub const BLOCKS_PLANT_KIND: &str = "blocks";

/// A plant kind.
#[derive(Clone, Copy, Debug)]
pub struct PlantKindRegistration {
    /// The package that submitted it (`pulsar_plugins::origin!`).
    pub origin: &'static str,
    pub id: &'static str,
    pub label: &'static str,
    /// How the foliage passes grow a type of this kind around the camera;
    /// `None`: its plants are stored in the volume's file.
    pub procedural: Option<FoliageKind>,
}

impl pulsar_plugins::Contribution for PlantKindRegistration {
    const CATEGORY: &'static str = "foliage.plant_kind";

    fn origin(&self) -> &'static str {
        self.origin
    }

    fn id(&self) -> String {
        self.id.to_string()
    }

    fn label(&self) -> String {
        self.label.to_string()
    }
}

pulsar_plugins::registration!(PlantKindRegistration);

/// The registered kind `id` of an enabled plugin.
pub fn plant_kind(id: &str) -> Option<&'static PlantKindRegistration> {
    pulsar_plugins::registered::<PlantKindRegistration>().find(|kind| kind.id == id)
}
