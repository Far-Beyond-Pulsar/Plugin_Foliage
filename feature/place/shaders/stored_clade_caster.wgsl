// Which stored plants cast the sun's shadow from their clusters (`clade.shadow_source` geometry):
// the one rule the cluster listing (`stored_clade_casters.wgsl`), which lists them, and the impostor
// listing (`stored_shadow.wgsl`), which leaves them out, share, so a plant casts once.
//
// A composed plant of a layer that asked for virtual geometry, resident, and nearer to `eye` (frame
// space) than where the impostor takes it over: what the main view draws as its Clade or its proxy,
// wherever the view looks.
//
// The reader declares what `helio_foliage_stored_geometry` and `helio_foliage_stored_layers` read,
// `owned_composed: array<OwnedComposed>` and `cameras: array<Camera, 2>`, and includes the Helio
// prelude, `helio_foliage_stored`, `mesh_owned_composed` and `mesh_representation`.
fn stored_casts_clade(layer: u32, kind: u32, info: StoredType, instance: u32, sphere: vec4<f32>,
    eye: vec3<f32>, view_height: f32, switch_pixels: f32) -> bool {
    if !stored_layer_draws_vg(layer) {
        return false;
    }
    let found = stored_ready_geometry(layer, kind);
    if found == OWNED_NONE || found >= arrayLength(&owned_composed) || owned_composed[found].placement_count == 0u {
        return false;
    }
    let away = distance(sphere.xyz, eye);
    if away >= stored_draw_end(info, instance) {
        return false;
    }
    let ratio = mesh_impostor_switch_ratio(cameras[0], sphere.w, away, view_height, switch_pixels);
    return !(switch_pixels > 0.0 && ratio >= 0.0 && ratio <= 1.0);
}
