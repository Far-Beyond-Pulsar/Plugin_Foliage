// A stored foliage instance (`helio_foliage_api::StoredInstance`), 16 bytes,
// and the cell it stands in (`StoredCell`), 32 bytes. A shader binds the
// cells and instances itself and decodes with these.

struct StoredInstance {
    // x | z << 16: 0 is the cell's west and north edge, 65535 the opposite.
    xz: u32,
    // y | yaw << 16: y 0 is the cell's lowest base, 65535 its highest; yaw in 65536ths of a turn.
    y_yaw: u32,
    // tilt x (i8) | tilt z (i8) << 8 | scale << 16: tilt 127 is `MAX_TILT_DEGREES`, scale in 1/2048.
    tilt_scale: u32,
    // type | variant << 16.
    kind_variant: u32,
}

struct StoredCell {
    coord: vec2<i32>,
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

// The model matrix (rotation and uniform scale, base at `position`): yaw about
// y, then the two tilts, in the order the level's euler rotation applies them.
fn stored_model(r: StoredInstance, position: vec3<f32>) -> mat4x4<f32> {
    let yaw = f32(r.y_yaw >> 16u) / 65536.0 * STORED_TAU;
    let tx = stored_i8(r.tilt_scale, 0u) / 127.0 * STORED_MAX_TILT;
    let tz = stored_i8(r.tilt_scale, 8u) / 127.0 * STORED_MAX_TILT;
    let s = stored_scale(r);
    let cy = cos(yaw); let sy = sin(yaw);
    let cx = cos(tx); let sx = sin(tx);
    let cz = cos(tz); let sz = sin(tz);
    // Rx * Ry * Rz, columns.
    let rx = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, cx, sx), vec3<f32>(0.0, -sx, cx));
    let ry = mat3x3<f32>(vec3<f32>(cy, 0.0, -sy), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(sy, 0.0, cy));
    let rz = mat3x3<f32>(vec3<f32>(cz, sz, 0.0), vec3<f32>(-sz, cz, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    let m = rx * ry * rz * s;
    return mat4x4<f32>(
        vec4<f32>(m[0], 0.0), vec4<f32>(m[1], 0.0), vec4<f32>(m[2], 0.0), vec4<f32>(position, 1.0));
}

// The sphere around a plant that its drawers cull and dissolve by: centre half
// its height above the base, reach the larger of its radius and half height,
// both scaled (xyz centre, w reach). The impostor and the geometry draw the
// plants of the switch's dissolve band against the same centre (it keys the
// dither), so every drawer takes the sphere from here.
fn stored_sphere(position: vec3<f32>, scale: f32, radius: f32, height: f32) -> vec4<f32> {
    return vec4<f32>(position + vec3<f32>(0.0, height * 0.5 * scale, 0.0), max(radius, height * 0.5) * scale);
}
