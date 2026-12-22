// What a stored layer asked for, read from the layers' flags. The reader declares
//   layer_flags:        array<u32>        (`foliage_stored_layer_flags`)
//   layer_flag_handles: array<vec2<u32>>  (its `::handles`: a layer's word)
// and includes `helio_foliage_stored_visible` (`LAYER_VIRTUAL_GEOMETRY`).

// Whether the layer asked for virtual geometry and is not still drawing as before
// the switch (`LAYER_KEEP_CLASSIC`). A layer past the column (no
// component column yet) has not.
fn stored_layer_draws_vg(layer: u32) -> bool {
    if layer >= arrayLength(&layer_flag_handles) {
        return false;
    }
    let handle = layer_flag_handles[layer];
    return handle.y != 0u && handle.x < arrayLength(&layer_flags)
        && (layer_flags[handle.x] & (LAYER_VIRTUAL_GEOMETRY | LAYER_KEEP_CLASSIC)) == LAYER_VIRTUAL_GEOMETRY;
}
