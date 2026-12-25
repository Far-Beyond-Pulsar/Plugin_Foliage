// The fewest clusters a Clade (a plant drawn as a composed plant, `helio_mesh_api::OWNED_COMPOSED`) puts in
// the virtual-geometry cull's bins (`//!use helio_foliage_clade`): what the stored cull budgets the plants
// by. What it is drawn as in a view is the meshes' rule (`//!use mesh_clade_form`, `clade_draws_proxy`),
// which the stored cull and expansion include too.
//
// The reader includes `mesh_owned_composed`.

// The fewest clusters the plant can be drawn with, every part of it in view: the root clusters of its proxy
// or of its placements. 0: not known.
fn clade_least_clusters(composed: OwnedComposed, as_proxy: bool) -> u32 {
    return select(composed.placement_clusters, composed.proxy_clusters, as_proxy);
}
