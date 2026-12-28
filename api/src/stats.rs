//! Foliage's frame statistics (`helio_core::stats`). The placement's finalize
//! lane adds each LOD's draw to Helio's shared `draw_calls`, `vertices` and
//! `instances`, and its blades to [`BLADES_DRAWN`].

/// Blades (tuft instances) the foliage draws this frame, over every LOD.
pub const BLADES_DRAWN: &str = "foliage.blades_drawn";

// The stored plants' (`StoredCullPass`, `StoredExpandPass`), read back from the GPU's counters a
// frame or two late and reported every frame as the last values read. A stored plant has no
// entity, so the meshes' own `meshes.impostor.instances` (the object batch's) never counts it.
/// Plants the cull listed (near or far), after the frustum and depth pyramid tests.
pub const STORED_LISTED: &str = "foliage.stored.listed";
/// Plants tested (those in the cells that passed the cell test).
pub const STORED_TESTED: &str = "foliage.stored.tested";
/// Cells that passed the cell test, and cells tested.
pub const STORED_CELLS: &str = "foliage.stored.cells";
pub const STORED_CELLS_TESTED: &str = "foliage.stored.cells_tested";
/// Listed plants with the far class, and with the near class.
pub const STORED_FAR: &str = "foliage.stored.far";
pub const STORED_NEAR: &str = "foliage.stored.near";
/// Triangles the near drawer's rows draw (the near plants without virtual geometry: the camera view's,
/// shadow casters not counted).
pub const STORED_NEAR_TRIANGLES: &str = "foliage.stored.near_triangles";
/// Plants dropped past the cull's list or the expansion's rows.
pub const STORED_OVERFLOW: &str = "foliage.stored.overflow";
/// Instance rows the expansion wrote for the impostor drawer: the plants drawn as impostors.
pub const STORED_AS_IMPOSTORS: &str = "foliage.stored.as_impostors";
/// Far plants thinned away (opt-in: `foliage.thin_distant_impostors`): the smallest on screen, by a
/// stable rank, the survivors enlarged to keep the coverage.
pub const STORED_THINNED: &str = "foliage.stored.thinned";
/// Rows the impostor expansion holds for stored plants: what it has grown to, up to its memory budget.
pub const STORED_ROWS: &str = "foliage.stored.rows";
/// Far plants whose type had no resident atlas (counted, drawn when it has one).
pub const STORED_NO_ATLAS: &str = "foliage.stored.no_atlas";
/// Plants past the switch size drawn as their Clade because their type had no resident atlas
/// (`foliage.fill_missing_stand_ins`), and plants in view that nothing drew: no atlas, and no Clade
/// within the budget.
pub const STORED_FILLED: &str = "foliage.stored.filled";
pub const STORED_MISSING: &str = "foliage.stored.missing";
/// Plants inside the view left out because they are past their kind's draw distance
/// (`FoliageVolume::draw_distances`), a cell wholly past it by its plants.
pub const STORED_PAST_DISTANCE: &str = "foliage.stored.past_draw_distance";
/// Plants the largest sun shadow face of the last frames listed as casters (read back a frame or two
/// late; the last value is reported every frame).
pub const STORED_SHADOW_PLANTS: &str = "foliage.stored.shadow_plants";
/// Rows the shadow casters' lists hold: what they have grown to, up to the impostor rows' memory budget.
pub const STORED_SHADOW_ROWS: &str = "foliage.stored.shadow_rows";
/// Sun shadow faces the last readback listed plants for, and the plants they listed in all: the
/// per-face split behind `shadow_plants` (the largest face). A face with far fewer than its neighbours
/// is one whose cull found little (a cascade over open ground, or one dropped by its gate).
pub const STORED_SHADOW_FACES: &str = "foliage.stored.shadow_faces";
pub const STORED_SHADOW_SUM: &str = "foliage.stored.shadow_plants_all_faces";
/// Virtual-geometry instances the stored foliage pass wrote for near plants (a frame or two late): one a
/// plant drawn whole, one a placement of a Clade plant (its composed pieces, before the run's cull).
pub const STORED_VG_INSTANCES: &str = "foliage.stored.vg_instances";
/// Near plants and Clade placements the stored foliage pass had no row for, as last read back: their
/// buffers were still growing, or are at what the device binds. They are not drawn that frame.
pub const STORED_VG_DROPPED: &str = "foliage.stored.vg_dropped";
/// Read-backs, since the pass was made, that found such a drop.
pub const STORED_VG_DROPPED_FRAMES: &str = "foliage.stored.vg_dropped_frames";
