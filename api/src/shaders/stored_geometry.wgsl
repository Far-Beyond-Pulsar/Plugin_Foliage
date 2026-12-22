// What the cull and the virtual-geometry expansion share of a stored plant's
// geometry: whether its layer draws near plants with virtual geometry, and the
// meshes' geometry row of its type once the asset is resident. The reader
// declares
//   layer_flags:   array<u32>                 (`foliage_stored_layer_flags`)
//   layer_flag_handles: array<vec2<u32>>      (its `::handles`: a layer's word)
//   type_handles:  array<vec2<u32>>           (the type table's `::handles`)
//   type_geometry: array<StoredTypeGeometry>  (`foliage_stored_type_geometry`)
//   owned_geometry: array<OwnedGeometry>      (`helio_mesh_api::OWNED_GEOMETRY`)
// and includes `helio_foliage_stored_visible`, `mesh_owned_geometry` and
// `mesh_impostor_ready`.

// Whether the layer draws near plants with virtual geometry: it asked for it,
// and is not still drawing them as before the switch (`LAYER_KEEP_CLASSIC`,
// until its Clades are resident). A layer past the column (no component column
// yet) has not asked.
fn stored_layer_draws_vg(layer: u32) -> bool {
    if layer >= arrayLength(&layer_flag_handles) {
        return false;
    }
    let handle = layer_flag_handles[layer];
    return handle.y != 0u && handle.x < arrayLength(&layer_flags)
        && (layer_flags[handle.x] & (LAYER_VIRTUAL_GEOMETRY | LAYER_KEEP_CLASSIC)) == LAYER_VIRTUAL_GEOMETRY;
}

// The row of `owned_geometry` of the plant's type if its asset is resident and
// it has sections, else OWNED_NONE.
fn stored_ready_geometry(layer: u32, kind: u32) -> u32 {
    if layer >= arrayLength(&type_handles) {
        return OWNED_NONE;
    }
    let handle = type_handles[layer];
    if kind >= handle.y || handle.x + kind >= arrayLength(&type_geometry) {
        return OWNED_NONE;
    }
    let found = owned_geometry_find(type_geometry[handle.x + kind].key);
    if found == OWNED_NONE || owned_geometry[found].asset_slot == OWNED_NOT_READY
        || owned_geometry[found].section_count == 0u {
        return OWNED_NONE;
    }
    return found;
}

// The row of `owned_geometry` of the plant's type if the meshes hold its sections for the classic
// drawer (the asset's virtual-geometry slot is not needed), else OWNED_NONE.
fn stored_classic_geometry(layer: u32, kind: u32) -> u32 {
    if layer >= arrayLength(&type_handles) {
        return OWNED_NONE;
    }
    let handle = type_handles[layer];
    if kind >= handle.y || handle.x + kind >= arrayLength(&type_geometry) {
        return OWNED_NONE;
    }
    let found = owned_geometry_find(type_geometry[handle.x + kind].key);
    if found == OWNED_NONE || owned_geometry[found].section_count == 0u {
        return OWNED_NONE;
    }
    return found;
}
