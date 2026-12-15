//!use helio_foliage_wind
// Resolves the active foliage wind row from the sparse `FOLIAGE_WIND` SceneDB
// column into a single 48-byte `Wind` buffer (`FoliagePlacePass::wind`).
//
// In the full editor, `FoliageRows` (`RowJoin`) packs the chosen wind into
// element 0. In standalone hosts (`voxel_flight`, `voxel_craft`, tests),
// `FoliageWindComponent` writes at its entity's index, which is usually
// non-zero while slot 0 is all zeros. Scanning for the lowest live row once
// per frame makes both hosts share one wind path with zero per-vertex cost.

const WG: u32 = 64u;
const NONE: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> source: array<Wind>;
@group(0) @binding(1) var<storage, read_write> resolved: Wind;

var<workgroup> best_slot: array<u32, WG>;

fn is_live(w: Wind) -> bool {
    return dot(w.direction_speed.xyz, w.direction_speed.xyz) > 0.0
        || w.direction_speed.w > 0.0;
}

@compute @workgroup_size(64)
fn cs_resolve_wind(@builtin(local_invocation_index) lane: u32) {
    let n = arrayLength(&source);
    var first = NONE;
    for (var i = lane; i < n; i += WG) {
        if is_live(source[i]) {
            first = i;
            break;
        }
    }
    best_slot[lane] = first;
    workgroupBarrier();
    for (var stride = WG >> 1u; stride > 0u; stride >>= 1u) {
        if lane < stride {
            best_slot[lane] = min(best_slot[lane], best_slot[lane + stride]);
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let winner = best_slot[0];
        if winner != NONE {
            resolved = source[winner];
        } else {
            resolved = Wind(vec4<f32>(0.0), vec4<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
        }
    }
}
