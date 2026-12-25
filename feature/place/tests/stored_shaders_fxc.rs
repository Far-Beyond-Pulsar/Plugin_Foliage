//! The stored foliage cull and virtual-geometry shaders compile under FXC, which DirectX 12
//! uses where there is no DXC and which is stricter than DXC and naga (X3695 and the like).
//! Skipped when the Windows SDK's `fxc` is not there.

#![cfg(windows)]

use helio_pass_foliage_place::{STORED_CULL_SNIPPETS, STORED_VG_SNIPPETS, STORED_VG_SOURCE};

#[path = "../../../../meshes/test-support/fxc.rs"]
mod fxc;

#[test]
fn the_stored_foliage_shaders_compile_under_fxc() {
    let Some(fxc_exe) = fxc::find_fxc() else {
        eprintln!("fxc not found; skipping");
        return;
    };
    let cull = helio_core::shader::resolve_with(
        include_str!("../shaders/stored_cull.wgsl"),
        &STORED_CULL_SNIPPETS,
    );
    let vg = helio_core::shader::resolve_with(STORED_VG_SOURCE, &STORED_VG_SNIPPETS);
    let mut failures = fxc::fxc_failures(&fxc_exe, "foliage_stored_cull", &cull);
    failures.extend(fxc::fxc_failures(&fxc_exe, "foliage_stored_vg", &vg));
    assert!(
        failures.is_empty(),
        "FXC rejected:\n{}",
        failures.join("\n")
    );
}
