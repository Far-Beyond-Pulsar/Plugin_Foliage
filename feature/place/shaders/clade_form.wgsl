// What a Clade (a plant drawn as a composed plant, `helio_mesh_api::OWNED_COMPOSED`) is drawn as in a view,
// and the fewest clusters that puts in the virtual-geometry cull's bins (`//!use helio_foliage_clade`). The
// stored cull budgets the plants by it (`stored_cull.wgsl`) and the expansion draws them by it
// (`stored_vg.wgsl`): one rule, so what is counted is what is drawn.
//
// The reader includes the Helio prelude (`Camera`), `mesh_owned_geometry` (`OWNED_NOT_READY`) and
// `mesh_owned_composed`.

// Pixels a metre covers at `away` from the eye in a view `view_height` pixels high (an orthographic view's
// distance does not matter). Huge when the height is not known (0): nothing is then small enough to be
// decided by its size.
fn clade_pixels_per_metre(camera: Camera, view_height: f32, away: f32) -> f32 {
    if !(view_height > 0.0) {
        return 1.0e30;
    }
    let reach = select(max(away, camera.position_near.w), 1.0, camera.proj[3][3] != 0.0);
    return abs(camera.proj[1][1]) * view_height * 0.5 / max(reach, 1.0e-6);
}

// Whether a Clade with the bounding sphere `sphere` (`stored_sphere`) and uniform scale `scale` draws as its
// proxy: the proxy is resident, the plant is narrower on screen than the size its cook chose
// (`proxy_pixels`, the width the stored cull measures: the plant's sphere at its centre's distance), and the
// proxy's error, at the plant's nearest point, projects under `max_error` pixels. An error or a size that is
// not known (0) never passes: the plant then draws as its placements.
fn clade_draws_proxy(composed: OwnedComposed, camera: Camera, view_height: f32, sphere: vec4<f32>, scale: f32, max_error: f32) -> bool {
    if !owned_composed_has_proxy(composed) || composed.proxy_asset_slot == OWNED_NOT_READY {
        return false;
    }
    if !(composed.proxy_pixels > 0.0) || !(composed.proxy_error > 0.0) {
        return false;
    }
    let away = distance(sphere.xyz, camera.position_near.xyz);
    let width = 2.0 * sphere.w * clade_pixels_per_metre(camera, view_height, away);
    let error = composed.proxy_error * scale * clade_pixels_per_metre(camera, view_height, away - sphere.w);
    return width < composed.proxy_pixels && error < max_error;
}

// The fewest clusters the plant can be drawn with, every part of it in view: the root clusters of its proxy
// or of its placements. 0: not known.
fn clade_least_clusters(composed: OwnedComposed, as_proxy: bool) -> u32 {
    return select(composed.placement_clusters, composed.proxy_clusters, as_proxy);
}
