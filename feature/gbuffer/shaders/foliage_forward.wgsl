//!use foliage_draw
//!use frame_wind
//!use helio_foliage_sway
//!use helio_foliage_common
//!use helio_foliage_press
//!use helio_foliage_pressed
//!use frame_hash
//!use forward_output

// Foliage lit as it is drawn (`helio_light_api::ForwardLighting`, bind group 3, whose
// markers come before this): the shapes and surfaces of `foliage_draw.wgsl`, sent through
// the lights' `forward_light` instead of into the G-buffer. A blade carries its own
// occlusion, by its height in the sward, as it does there.

@fragment
fn fs_main(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> ForwardOutput {
    let surface = foliage_surface(input, front_facing);
    // It takes a derivative: before the discard.
    let face = forward_light_face(input.world_position, surface.normal);
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, input.world_position) { discard; }
    return forward_output(forward_light(surface, input.world_position, face, input.clip_position.xy), foliage_motion(input));
}
