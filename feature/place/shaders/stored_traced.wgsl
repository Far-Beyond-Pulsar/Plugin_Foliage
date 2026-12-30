//!use helio_foliage_stored
//!use mesh_instance_record
//!use helio_foliage_stored_visible
//!use mesh_draw_rows
//!use mesh_representation_rows
//!use mesh_traced_shadows
//!use mesh_impostor_ready

// Stored foliage as casters of the sun tracer (`helio_mesh_api::TracedCasterSource`). A stored plant has no
// instance row, so the impostor feature's grid (built across the sun, `traced_grid.wgsl`) never lists it from
// the object batch; on a frame the grid builds, it asks this source to add the plants in its window as placed
// casters (`MESH_TRACED_PLACED`: the plant's own position, turn and scale, its type's atlas slot). The tracer
// then marches each plant's atlas along a receiver's ray to the sun, crown over crown and crown over ground,
// as the references trace every tree's own impostor.
//
//   cs_cells    one lane a cell, one workgroup row a layer -> cell_list, cell_args (only on a building frame)
//   cs_plants   one workgroup a surviving cell             -> trees, the grid cells' counts
//
// Cost: nothing on a frame the grid keeps (the window moves every 512 m, or the sun, the plants or the atlases
// change); on a building frame one lane a plant of the cells the window reaches.

struct TracedParams {
    // Layers to visit (the length of `layer_rows`, bounded), cells `cell_list` holds, resident atlas slots.
    layer_count: u32,
    cell_capacity: u32,
    slot_count: u32,
    _pad0: u32,
    // The frame's world origin: plants are in world metres, the grid relative to it.
    origin: vec4<f32>,
    // xyz: the point the plants' draw distances are measured from, frame space, w: how much farther than its
    // own distance a plant casts (`stored_shadow.wgsl`, `ShadowCullParams`).
    eye: vec4<f32>,
}

// The grid's cells, as its builder declares them (an atomic count while it is built).
struct TracedGridCell {
    offset: u32,
    count: atomic<u32>,
}

const WG_SIZE: u32 = 64u;
const NO_SLOT: u32 = 0xffffffffu;
// How much wider than its type's box a plant is listed: the atlas's box is the mesh's, the type's is the
// placement's measure of it.
const BOX_MARGIN: f32 = 1.05;

@group(0) @binding(0)  var<uniform> params: TracedParams;
@group(0) @binding(1)  var<storage, read> instances: array<StoredInstance>;
@group(0) @binding(2)  var<storage, read> instance_handles: array<vec2<u32>>;
@group(0) @binding(3)  var<storage, read> cells: array<StoredCell>;
@group(0) @binding(4)  var<storage, read> cell_handles: array<vec2<u32>>;
@group(0) @binding(5)  var<storage, read> types: array<StoredType>;
@group(0) @binding(6)  var<storage, read> type_handles: array<vec2<u32>>;
@group(0) @binding(7)  var<storage, read> type_atlas: array<StoredTypeAtlas>;
@group(0) @binding(8)  var<storage, read> ready: array<ImpostorReady>;
// The layers to visit: word 0 their count, then their rows (`foliage_stored_layer_rows`).
@group(0) @binding(9)  var<storage, read> layer_rows: array<u32>;
// The grid's frame and its builder's dispatch words (word 0 not 0: it builds this frame).
@group(0) @binding(10) var<storage, read> traced_frame: TracedFrame;
@group(0) @binding(11) var<storage, read> grid_dispatches: array<u32, MESH_TRACED_DISPATCH_WORDS>;
@group(0) @binding(12) var<storage, read_write> counts: array<atomic<u32>, 16>;
@group(0) @binding(13) var<storage, read_write> grid_cells: array<TracedGridCell>;
@group(0) @binding(14) var<storage, read_write> trees: array<TracedTree>;
@group(0) @binding(15) var<storage, read_write> cell_list: array<vec2<u32>>;
// The next stage's dispatch: x = surviving cells, y = z = 1; then the count of surviving cells.
@group(0) @binding(16) var<storage, read_write> cell_args: array<atomic<u32>, 4>;

fn building() -> bool {
    return grid_dispatches[0] != 0u && traced_frame.toward.w > 0.5;
}

// The extent across the sun of an axis-aligned box from `low` to `high` (frame space): its corners' lowest and
// highest coordinates in the grid's plane.
fn across(low: vec3<f32>, high: vec3<f32>) -> vec4<f32> {
    var lowest = vec2<f32>(1e30);
    var highest = vec2<f32>(-1e30);
    for (var k = 0u; k < 8u; k++) {
        let pick = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
        let corner = mix(low, high, pick);
        let at = vec2<f32>(dot(corner, traced_frame.u.xyz), dot(corner, traced_frame.v.xyz));
        lowest = min(lowest, at);
        highest = max(highest, at);
    }
    return vec4<f32>(lowest, highest);
}

// Index of the key in `ready`, or NO_SLOT. Rows are sorted ascending.
fn find_ready(key: vec4<u32>) -> u32 {
    let n = arrayLength(&ready);
    var low = 0u;
    var high = n;
    loop {
        if low >= high { break; }
        let mid = low + (high - low) / 2u;
        if content_less(ready[mid].key, key) {
            low = mid + 1u;
        } else {
            high = mid;
        }
    }
    if low < n && all(ready[low].key == key) {
        return low;
    }
    return NO_SLOT;
}

// The tracer's atlas slot of a layer's type, or NO_SLOT (no resident atlas, or one past the tracer's slots).
fn traced_slot(layer: u32, kind: u32) -> u32 {
    let handle = type_handles[layer];
    if kind >= handle.y || handle.x + kind >= arrayLength(&type_atlas) {
        return NO_SLOT;
    }
    let key = type_atlas[handle.x + kind].key;
    if all(key == vec4<u32>(0u)) {
        return NO_SLOT;
    }
    let found = find_ready(key);
    if found == NO_SLOT || ready[found].slot >= min(params.slot_count, MESH_TRACED_SLOTS) {
        return NO_SLOT;
    }
    return ready[found].slot;
}

@compute @workgroup_size(1)
fn cs_begin() {
    atomicStore(&cell_args[0], 0u);
    atomicStore(&cell_args[1], 1u);
    atomicStore(&cell_args[2], 1u);
    atomicStore(&cell_args[3], 0u);
}

@compute @workgroup_size(64)
fn cs_cells(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    if workgroup_id.y >= params.layer_count || workgroup_id.y >= layer_rows[0] || !building() {
        return;
    }
    let layer = layer_rows[1u + workgroup_id.y];
    let handle = cell_handles[layer];
    let index = workgroup_id.x * WG_SIZE + lane;
    if index >= handle.y {
        return;
    }
    let at = handle.x + index;
    let cell = cells[at];
    if cell.count == 0u {
        return;
    }
    // The cell's box, widened by the widest crown it can hold reaching past its edge.
    let rise = max(cell.top_y - cell.min_y, 0.0);
    var reach = vec3<f32>(rise, 0.0, rise);
    if stored_form(cell) != 0u {
        // Plants that do not stand upright reach that far below and above it too.
        reach = vec3<f32>(stored_cell_margin(stored_layer_spread(layer), rise) + stored_cell_lean(stored_form(cell), rise));
    }
    let low = vec3<f32>(f32(cell.coord.x) * cell.edge, cell.min_y, f32(cell.coord.y) * cell.edge)
        - params.origin.xyz - reach;
    let high = vec3<f32>(f32(cell.coord.x + 1) * cell.edge, cell.top_y, f32(cell.coord.y + 1) * cell.edge)
        - params.origin.xyz + reach;
    let extent = across(low, high);
    let covered = mesh_traced_cells(traced_frame, extent.xy, extent.zw);
    if (covered.y & 0xffffu) < (covered.x & 0xffffu) {
        return;
    }
    // Every plant of the cell is past its kind's draw distance.
    if distance(0.5 * (low + high), params.eye.xyz) - 0.5 * distance(low, high) >= stored_layer_end(layer) + params.eye.w {
        return;
    }
    let slot = atomicAdd(&cell_args[3], 1u);
    if slot < params.cell_capacity {
        cell_list[slot] = vec2<u32>(layer, at);
        atomicMax(&cell_args[0], slot + 1u);
    }
}

@compute @workgroup_size(64)
fn cs_plants(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let entry = workgroup_id.x;
    if entry >= atomicLoad(&cell_args[0]) {
        return;
    }
    let source = cell_list[entry];
    let layer = source.x;
    let cell = cells[source.y];
    let first = instance_handles[layer].x;
    let type_base = type_handles[layer].x;
    let type_count = type_handles[layer].y;
    for (var i = lane; i < cell.count; i += WG_SIZE) {
        let instance = first + stored_slot(cell, i);
        let record = instances[instance];
        let kind = stored_kind(record);
        if kind >= type_count {
            continue;
        }
        let slot = traced_slot(layer, kind);
        if slot == NO_SLOT {
            continue;
        }
        let info = types[type_base + kind];
        if (info.options & STORED_TYPE_NO_SHADOW) != 0u {
            continue;
        }
        let scale = stored_scale(record);
        if scale <= 0.0 {
            continue;
        }
        let base = stored_position(record, cell, cell.edge) - params.origin.xyz;
        // A plant past its kind's draw distance casts nothing (the sphere the cull measures it by).
        let sphere = stored_sphere(base, stored_up(instance, cell, scale), scale, info.radius, info.height);
        if distance(sphere.xyz, params.eye.xyz) >= stored_draw_end(info, instance) + params.eye.w {
            continue;
        }
        let model = stored_model(instance, cell, base);
        // The type's box in mesh space, a little wider, placed: its corners' extent across the sun and the
        // sphere around it.
        let r = info.radius * BOX_MARGIN;
        let mesh_low = vec3<f32>(-r, -0.05 * info.height, -r);
        let mesh_high = vec3<f32>(r, info.height * BOX_MARGIN, r);
        var lowest = vec2<f32>(1e30);
        var highest = vec2<f32>(-1e30);
        let center = (model * vec4<f32>(0.5 * (mesh_low + mesh_high), 1.0)).xyz;
        var reach = 0.0;
        for (var k = 0u; k < 8u; k++) {
            let pick = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
            let corner = (model * vec4<f32>(mix(mesh_low, mesh_high, pick), 1.0)).xyz;
            let at = vec2<f32>(dot(corner, traced_frame.u.xyz), dot(corner, traced_frame.v.xyz));
            lowest = min(lowest, at);
            highest = max(highest, at);
            reach = max(reach, distance(corner, center));
        }
        if reach > MESH_TRACED_MAX_RADIUS {
            continue;
        }
        let covered = mesh_traced_cells(traced_frame, lowest, highest);
        let lo = vec2<u32>(covered.x & 0xffffu, covered.x >> 16u);
        let hi = vec2<u32>(covered.y & 0xffffu, covered.y >> 16u);
        if any(hi < lo) {
            continue;
        }
        let tree = atomicAdd(&counts[MESH_TRACED_COUNT_TREES], 1u);
        if tree >= arrayLength(&trees) {
            continue;
        }
        trees[tree] = mesh_traced_placed(vec4<f32>(center, reach * 1.0001 + 0.001), slot, covered, base,
            transpose(stored_normals(cell, model, scale)));
        for (var cy = lo.y; cy <= hi.y; cy++) {
            for (var cx = lo.x; cx <= hi.x; cx++) {
                atomicAdd(&grid_cells[cy * u32(traced_frame.window.z) + cx].count, 1u);
            }
        }
    }
}
