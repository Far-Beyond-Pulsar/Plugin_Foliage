// A stored foliage plant (`helio_foliage_api::StoredInstance`), one or two 16-byte
// slots, and the cell it stands in (`StoredCell`), 32 bytes. A shader binds the
// cells itself, the plants as `instances: array<StoredInstance>`, and decodes with
// these. A plant is named by the index of its first slot. Needs
// `//!use mesh_instance_record`.

struct StoredInstance {
    // x | z << 16: 0 is the cell's west and north edge, 65535 the opposite.
    xz: u32,
    // y | yaw << 16: y 0 is the cell's lowest base, 65535 its highest; yaw in 65536ths of a turn.
    y_yaw: u32,
    // tilt x (i8) | tilt z (i8) << 8 | scale << 16: tilt 127 is `MAX_TILT_DEGREES`, scale in 1/2048.
    // In a `STORED_FORM_FREE` cell the yaw and the tilts hold the last word of the plant's
    // `MeshInstanceRecord`, whose axes are its second slot.
    tilt_scale: u32,
    // type | variant << 16.
    kind_variant: u32,
}

struct StoredCell {
    coord: vec2<i32>,
    // The first plant's slot | the form of the cell's plants << STORED_FORM_SHIFT.
    first: u32,
    count: u32,
    min_y: f32,
    max_y: f32,
    top_y: f32,
    edge: f32,
}

const STORED_MAX_TILT: f32 = 0.5235988; // 30 degrees
const STORED_SCALE_STEPS: f32 = 2048.0;
const STORED_TAU: f32 = 6.2831855;

// How a cell's plants are turned (`helio_foliage_api::StoredForm`): the tilts applied last (a file from
// before the forms), the yaw applied last, or a matrix of their own in a second slot.
const STORED_FORM_SHIFT: u32 = 30u;
const STORED_FORM_SLOPE: u32 = 1u;
const STORED_FORM_FREE: u32 = 2u;

fn stored_form(cell: StoredCell) -> u32 {
    return cell.first >> STORED_FORM_SHIFT;
}

// The slot of the cell's plant `index`, from the layer's first slot.
fn stored_slot(cell: StoredCell, index: u32) -> u32 {
    return (cell.first & ((1u << STORED_FORM_SHIFT) - 1u)) + (index << select(0u, 1u, stored_form(cell) == STORED_FORM_FREE));
}

fn stored_i8(word: u32, shift: u32) -> f32 {
    return f32(bitcast<i32>((word >> shift) << 24u) >> 24u);
}

// The plant's base in world metres (before the frame's origin is taken off).
fn stored_position(r: StoredInstance, cell: StoredCell, edge: f32) -> vec3<f32> {
    let q = vec3<f32>(f32(r.xz & 0xffffu), f32(r.y_yaw & 0xffffu), f32(r.xz >> 16u)) / 65535.0;
    let west = f32(cell.coord.x) * edge;
    let north = f32(cell.coord.y) * edge;
    return vec3<f32>(west + q.x * edge, cell.min_y + q.y * (cell.max_y - cell.min_y), north + q.z * edge);
}

fn stored_scale(r: StoredInstance) -> f32 {
    return f32(r.tilt_scale >> 16u) / STORED_SCALE_STEPS;
}

fn stored_kind(r: StoredInstance) -> u32 {
    return r.kind_variant & 0xffffu;
}

fn stored_variant(r: StoredInstance) -> u32 {
    return r.kind_variant >> 16u;
}

// The model matrix of the plant at slot `instance` of `cell`, base at `position`. The drawers', the
// cull's and the CPU's (`helio_foliage_api::placed_instance`) one rule.
fn stored_model(instance: u32, cell: StoredCell, position: vec3<f32>) -> mat4x4<f32> {
    let r = instances[instance];
    let form = stored_form(cell);
    if form == STORED_FORM_FREE {
        let axes = instances[instance + 1u];
        return mesh_record_matrix(MeshInstanceRecord(
            position.x, position.y, position.z,
            array<u32, 4>(axes.xz, axes.y_yaw, axes.tilt_scale, axes.kind_variant),
            (r.y_yaw >> 16u) | (r.tilt_scale << 16u)));
    }
    let yaw = f32(r.y_yaw >> 16u) / 65536.0 * STORED_TAU;
    let tx = stored_i8(r.tilt_scale, 0u) / 127.0 * STORED_MAX_TILT;
    let tz = stored_i8(r.tilt_scale, 8u) / 127.0 * STORED_MAX_TILT;
    let s = stored_scale(r);
    let cy = cos(yaw); let sy = sin(yaw);
    let cx = cos(tx); let sx = sin(tx);
    let cz = cos(tz); let sz = sin(tz);
    let rx = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, cx, sx), vec3<f32>(0.0, -sx, cx));
    let ry = mat3x3<f32>(vec3<f32>(cy, 0.0, -sy), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(sy, 0.0, cy));
    let rz = mat3x3<f32>(vec3<f32>(cz, sz, 0.0), vec3<f32>(-sz, cz, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    var m = rx * ry * rz * s;
    if form == STORED_FORM_SLOPE {
        m = ry * rx * rz * s;
    }
    return mat4x4<f32>(
        vec4<f32>(m[0], 0.0), vec4<f32>(m[1], 0.0), vec4<f32>(m[2], 0.0), vec4<f32>(position, 1.0));
}

// The inverse transpose of `model`'s 3x3, for normals. `scale`: the plant's (`stored_scale`, times
// what the drawer widened `model` by), which is uniform except in a free cell.
fn stored_normals(cell: StoredCell, model: mat4x4<f32>, scale: f32) -> mat3x3<f32> {
    let x = model[0].xyz; let y = model[1].xyz; let z = model[2].xyz;
    if stored_form(cell) != STORED_FORM_FREE {
        let inverse = 1.0 / max(scale * scale, 1e-12);
        return mat3x3<f32>(x * inverse, y * inverse, z * inverse);
    }
    let yz = cross(y, z);
    let det = dot(x, yz);
    let inverse = 1.0 / select(det, 1e-18, abs(det) < 1e-18);
    return mat3x3<f32>(yz * inverse, cross(z, x) * inverse, cross(x, y) * inverse);
}

// Whether the plant is mirrored: its triangles wind the other way.
fn stored_mirrored(instance: u32, cell: StoredCell) -> bool {
    if stored_form(cell) != STORED_FORM_FREE {
        return false;
    }
    let m = stored_model(instance, cell, vec3<f32>(0.0));
    return dot(cross(m[0].xyz, m[1].xyz), m[2].xyz) < 0.0;
}

// What a metre of the plant's height is in the world: its own upright axis, scaled. In a cell from
// before the forms it is the vertical, as those plants have always been bounded and swayed.
fn stored_up(instance: u32, cell: StoredCell, scale: f32) -> vec3<f32> {
    if stored_form(cell) == 0u {
        return vec3<f32>(0.0, scale, 0.0);
    }
    return stored_model(instance, cell, vec3<f32>(0.0))[1].xyz;
}

// The sphere around a plant that its drawers cull and dissolve by: centre half
// its height along `up` (`stored_up`) from the base, reach the larger of its radius
// and half height times `scale`, the most the plant is stretched by (xyz centre, w
// reach). The impostor and the geometry draw the plants of the switch's dissolve
// band against the same centre (it keys the dither), so every drawer takes the
// sphere from here.
fn stored_sphere(position: vec3<f32>, up: vec3<f32>, scale: f32, radius: f32, height: f32) -> vec4<f32> {
    return vec4<f32>(position + up * (height * 0.5), max(radius, height * 0.5) * scale);
}
