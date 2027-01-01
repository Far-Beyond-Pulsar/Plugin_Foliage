//!use frame_ray_stream
//!use mesh_ray_rows
//!use mesh_ray_ground
//!use mesh_draw_rows
enable wgpu_ray_query;

// The ground under each near plant (`foliage.near_ground_conform`), after the near drawer's rows are written
// (`stored_near.wgsl`): a stored plant is placed on a flat plane through its root (a grass patch is a flat disc tilted
// to the slope, as the reference builds it), so on uneven ground the edge of a patch floats or sinks. This stage
// traces the traced scene's ground (`mesh_ground_hit`, the rows flagged `foliage_ground`) down through a 3 x 3 grid
// across the row's bounding radius about its root, and writes the heights, relative to the grid's centre (the root
// keeps its authored depth), into the row's `prev_model` with `INSTANCE_FLAG_GROUND_CONFORM`; the classic vertex
// stage lifts each vertex by them (`mesh_ground_conform`).
//
// One workgroup a section's draw (`table`: its first row and the rooms and rows written), its lanes over
// the draw's rows. Nine short rays a row, for the near plants only.

struct GroundUniforms {
    // Draws the table holds.
    draw_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> ground: GroundUniforms;
@group(0) @binding(1) var<storage, read> table: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_instances: array<GpuInstanceData>;
@group(0) @binding(3) var acc_struct: acceleration_structure;
@group(0) @binding(4) var<storage, read> instances: array<RayInstance>;

const LANES: u32 = 64u;
// Metres above the plane each ray starts, and twice that its length: the ground within two metres either way.
const GROUND_SEARCH: f32 = 2.0;
// The most a vertex is lifted or lowered (metres): past it the hit is something else (a ledge, a rock face).
const GROUND_MAX_LIFT: f32 = 0.5;

// The ground's height at frame-space `xz` near height `y`, or `y` itself where none is met.
fn ground_height(xz: vec2<f32>, y: f32) -> vec2<f32> {
    let start = vec3<f32>(xz.x, y + GROUND_SEARCH, xz.y);
    let c = mesh_ground_hit(start, vec3<f32>(0.0, -1.0, 0.0), 2.0 * GROUND_SEARCH);
    if c.kind == RAY_QUERY_INTERSECTION_NONE {
        return vec2<f32>(y, 0.0);
    }
    return vec2<f32>(start.y - c.t, 1.0);
}

@compute @workgroup_size(64)
fn cs_ground(@builtin(workgroup_id) workgroup: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let draw = workgroup.x;
    // Seven words a draw, as `stored_near.wgsl` lays them out (its `TABLE_WORDS`).
    if draw >= ground.draw_count || draw * 7u + 6u >= arrayLength(&table) {
        return;
    }
    let first = table[draw * 7u + 1u];
    let rows = min(table[draw * 7u + 3u], table[draw * 7u + 2u]) + min(table[draw * 7u + 6u], table[draw * 7u + 5u]);
    for (var k = lane; k < rows; k += LANES) {
        let at = first + k;
        if at >= arrayLength(&out_instances) {
            break;
        }
        var row = out_instances[at];
        // A plant leaning more than 45 degrees hangs on something: no ground it could follow.
        let upright = row.transform[1].xyz;
        if upright.y < 0.7071 * length(upright) {
            continue;
        }
        let root = row.transform[3].xyz;
        let reach = max(row.bounds.w, 1e-3);
        let centre = ground_height(root.xz, root.y);
        if centre.y < 0.5 {
            continue;
        }
        var lift: array<f32, 9>;
        for (var j = 0u; j < 9u; j++) {
            let offset = vec2<f32>(f32(j % 3u) - 1.0, f32(j / 3u) - 1.0) * reach;
            let here = ground_height(root.xz + offset, root.y);
            lift[j] = select(0.0, clamp(here.x - centre.x, -GROUND_MAX_LIFT, GROUND_MAX_LIFT), here.y > 0.5);
        }
        // The previous transform goes, but a leaning plant keeps how its lean changed since last frame
        // (`instance_prev_model` makes the previous model from it): exactly zero for a still one.
        let up = row.transform[1].y;
        var changed = vec2<f32>(0.0);
        if abs(up) > 1e-6 {
            changed = (row.prev_model[1].xz - row.transform[1].xz) / up;
        }
        row.prev_model = mat4x4<f32>(
            vec4<f32>(lift[0], lift[1], lift[2], lift[3]),
            vec4<f32>(lift[4], lift[5], lift[6], lift[7]),
            vec4<f32>(lift[8], changed.x, changed.y, 0.0),
            vec4<f32>(0.0),
        );
        row.flags = row.flags | INSTANCE_FLAG_GROUND_CONFORM;
        out_instances[at] = row;
    }
}
