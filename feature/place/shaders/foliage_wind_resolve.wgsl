//!use frame_wind
//!use frame_wind_resolve
//!use helio_foliage_wind
// The wind the frame's foliage sways in (`FoliagePlacePass::wind`): the level's,
// whose gusts are the frame's (`helio_frame_api::wind`), or the plant types'
// own, whose gusts go by the frame's clock.
//
// In the editor `FoliageRows` (`RowJoin`) packs the chosen row into element 0.
// In standalone hosts (`voxel_flight`, `voxel_craft`, tests) `FoliageWindComponent`
// writes at its entity's index, so the lowest live row is looked for once a frame.

const WG: u32 = 64u;
const NONE: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> source: array<Wind>;
@group(0) @binding(1) var<storage, read_write> resolved: FrameWind;
@group(0) @binding(2) var<storage, read> level: FrameWind;
@group(0) @binding(3) var<uniform> frame: WindFrame;

var<workgroup> best_slot: array<u32, WG>;

fn is_live(w: Wind) -> bool {
    return dot(w.direction_speed.xyz, w.direction_speed.xyz) > 0.0
        || w.direction_speed.w > 0.0;
}

/// `helio_foliage_api::gust_size`.
fn gust_size(turbulence_scale: f32) -> f32 {
    return max(round(1.0 / max(turbulence_scale, 0.001)), 1.0);
}

/// `w` by itself, in this frame.
fn blown(w: Wind) -> FrameWind {
    let size = gust_size(w.gust.w);
    let row = WindRow(
        w.direction_speed.xyz * w.direction_speed.w, w.gust.x,
        w.direction_speed.xyz * (size * w.gust.y), size,
        vec3<f32>(0.0), 0u, vec3<f32>(0.0), 0.0);
    return wind_frame(row, frame, frame.time);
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
        if winner == NONE {
            resolved = FrameWind();
        } else if source[winner]._pad.y == 1.0 && level.scales[0].size > 0.0 {
            resolved = level;
        } else {
            resolved = blown(source[winner]);
        }
    }
}
