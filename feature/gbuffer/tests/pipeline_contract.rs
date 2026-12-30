//! The eight-target pipeline contract.
//!
//! Grass writes all eight G-buffer targets via `gbuffer_output`, matching
//! `GBufferPass`'s target count and formats so subpass fusion stays intact and
//! `sss` / `extra` (`SURFACE_FLAG_TWO_SIDED` and leaf transmission) reach
//! deferred lighting.

use helio_pass_foliage_gbuffer::*;

#[test]
fn there_are_exactly_eight_targets_in_gbuffer_order() {
    // The frame's G-buffer layout (`helio_frame_api::gbuffer::TARGETS`). The
    // chain will only fuse if the attachment lists match exactly, so a
    // divergence here does not error: it silently costs a store and reload of
    // the whole G-buffer.
    let targets = color_target_states();
    assert_eq!(targets.len(), 8);
    for (index, target) in targets.iter().enumerate() {
        let target = target.as_ref().expect("every target slot must be occupied");
        assert_eq!(
            target.format,
            helio_frame_api::gbuffer::TARGET_FORMATS[index],
            "target {index} format diverged from the G-buffer's"
        );
    }
}

#[test]
fn the_unwritten_targets_have_an_empty_write_mask() {
    assert!(UNWRITTEN_TARGET_INDICES.is_empty());
}

#[test]
fn the_written_targets_write_every_channel() {
    // All 8 targets are written, including lightmap UV (4) and sss/extra (5, 6)
    // carrying SURFACE_FLAG_TWO_SIDED and leaf transmission.
    let targets = color_target_states();
    for index in 0..8 {
        assert_eq!(
            targets[index].as_ref().unwrap().write_mask,
            wgpu::ColorWrites::ALL,
            "target {index} must write all channels"
        );
    }
}

#[test]
fn no_target_blends() {
    // The LOD cross-fade is a stochastic alpha *test* resolved by TAA, not a blend.
    // Blending grass into the G-buffer would write a half-weight normal and a
    // half-weight roughness, which is not a surface any deferred lighting model can
    // interpret — the pixel would be lit as a material that does not exist.
    for target in color_target_states().iter().flatten() {
        assert!(target.blend.is_none());
    }
}

#[test]
fn the_written_and_unwritten_sets_partition_the_eight_targets() {
    // A target that is in neither set is a target nobody thought about.
    let written = [0usize, 1, 2, 3, 4, 5, 6, 7];
    let mut seen = [false; 8];
    for index in written.iter().chain(UNWRITTEN_TARGET_INDICES.iter()) {
        assert!(!seen[*index], "target {index} is in both sets");
        seen[*index] = true;
    }
    assert!(seen.iter().all(|&s| s), "some target is in neither set");
}

#[test]
fn the_attachment_set_costs_forty_bytes_per_sample() {
    // Above WebGPU's guaranteed 32-byte floor. Keep foliage compatible with
    // the same eight attachments rather than adding another target.
    let bytes: u32 = helio_frame_api::gbuffer::TARGET_FORMATS
        .iter()
        .map(|format| match format {
            wgpu::TextureFormat::Rgba8Unorm => 4,
            wgpu::TextureFormat::R32Uint => 4,
            wgpu::TextureFormat::Rg16Float => 4,
            wgpu::TextureFormat::Rg32Uint => 8,
            wgpu::TextureFormat::Rgba16Float => 8,
            other => panic!("unbudgeted G-buffer format {other:?}"),
        })
        .sum();
    assert_eq!(bytes, 40);
}
