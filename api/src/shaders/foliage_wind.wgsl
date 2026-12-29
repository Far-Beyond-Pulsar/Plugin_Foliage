// The source row of a wind: the level's, or a plant type's own.
//
// Prepended to any shader whose source contains `//!use helio_foliage_wind`.
// What sways reads the frame's wind instead (`//!use frame_wind`), with the
// model of `//!use helio_foliage_sway`.

// ── Uniform layout ──────────────────────────────────────────────────────────
// Field-for-field mirror of `libhelio::wind::GpuWind` (48 bytes). The two must
// be edited together: a mismatch here does not error, it reinterprets the gust
// parameters as a direction and produces vegetation that either stands perfectly
// still or flies apart, with nothing to point at.
//
//   0..16  direction_speed  xyz = normalised direction, w = base speed (m/s)
//  16..32  gust             amplitude, frequency (Hz), phase (unused), turbulence (1/m)
//  32..40  time_prev_time   unused
//  40..48  _pad             y: 1 in the level's wind
struct Wind {
    /// xyz normalised on the CPU, w = base speed in m/s.
    ///
    /// Never re-normalised here. `Wind::to_gpu` guarantees unit length and falls
    /// back to +X for a degenerate direction, so a non-unit vector arriving here
    /// is a CPU bug that would scale every amplitude in the model rather than
    /// failing visibly.
    direction_speed: vec4<f32>,
    /// `[amplitude, frequency, phase, turbulence_scale]`.
    gust: vec4<f32>,
    /// Unused: the frame's clock moves the wind.
    time_prev_time: vec2<f32>,
    _pad: vec2<f32>,
}
