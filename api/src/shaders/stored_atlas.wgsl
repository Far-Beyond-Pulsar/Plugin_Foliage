// Whether a stored plant's type has an impostor atlas to be drawn from, and its slot. The reader declares
//   type_handles: array<vec2<u32>>        (the type table's `::handles`)
//   type_atlas:   array<StoredTypeAtlas>  (`foliage_stored_type_atlas`)
//   ready:        array<ImpostorReady>    (`helio_mesh_api::IMPOSTOR_READY`, sorted ascending by key)
// and includes `helio_foliage_stored_visible` and `mesh_impostor_ready`.

const STORED_NO_SLOT: u32 = 0xffffffffu;

// The slot of the resident atlas of type `kind` of layer `layer`, or STORED_NO_SLOT.
fn stored_atlas_slot(layer: u32, kind: u32) -> u32 {
    if layer >= arrayLength(&type_handles) {
        return STORED_NO_SLOT;
    }
    let handle = type_handles[layer];
    if kind >= handle.y || handle.x + kind >= arrayLength(&type_atlas) {
        return STORED_NO_SLOT;
    }
    let key = type_atlas[handle.x + kind].key;
    if all(key == vec4<u32>(0u)) {
        return STORED_NO_SLOT;
    }
    var low = 0u;
    var high = arrayLength(&ready);
    // At most 32 halvings.
    loop {
        if low >= high { break; }
        let mid = low + (high - low) / 2u;
        if content_less(ready[mid].key, key) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    if low < arrayLength(&ready) && all(ready[low].key == key) {
        return ready[low].slot;
    }
    return STORED_NO_SLOT;
}
