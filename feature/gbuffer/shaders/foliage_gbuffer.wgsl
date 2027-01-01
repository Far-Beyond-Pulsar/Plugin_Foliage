//!use gbuffer_output
//!use frame_surface
//!use helio_prelude
//!use frame_wind
//!use helio_foliage_sway
//!use helio_foliage_common
//!use helio_foliage_press
//!use helio_foliage_pressed
//!use frame_hash
//!use portal_chain
//!use foliage_draw

// Foliage in the G-buffer: the frame's draw and what portal chains show, over the shapes
// both drawers share (`foliage_draw.wgsl`), and the expansion of blocky foliage into the
// boxes either drawer draws.
//
// Every blade writes all eight targets (`gbuffer_output`), so the draw fuses into the
// G-buffer's pass. The surface channel is foliage's tag, `GBUFFER_TAG_OWN_OCCLUSION`.

/// The boxes so far, those that did not fit, and the box draw's indirect arguments.
struct BoxState {
    count: atomic<u32>,
    overflow: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

@group(2) @binding(0) var<storage, read_write> boxes_out: array<FoliageBox>;
@group(2) @binding(1) var<storage, read_write> box_state: BoxState;
/// The cull's draws (`DrawIndirectArgs` per LOD): each LOD's visible records.
@group(2) @binding(2) var<storage, read> lod_draws: array<vec4<u32>>;

// ── What portal chains show (the occurrence draw, `*_occurrence`) ─────────────
//
// The same records, drawn through a chain (`helio_portal_api`): the occurrence lists are
// bound where the frame's visible list is (binding 6), each record's chain alongside here.
// A record is shaped in its content's world as seen from the camera's place there
// (`FoliageChainView::eye`), mapped into the frame by the chain's matrix, and clipped to
// what the chain shows per fragment.
@group(3) @binding(0) var<storage, read> occurrence_chains: array<u32>;
@group(3) @binding(1) var<storage, read> portal_chains: array<GpuPortalChain>;
@group(3) @binding(2) var<storage, read> portal_stages: array<GpuPortalStage>;
@group(3) @binding(3) var portal_mask: texture_2d<u32>;
@group(3) @binding(4) var<storage, read> chain_views: array<FoliageChainView>;

/// A shape's box is written with its chain in the tint word's upper half (`FoliageBox`).
const FOLIAGE_BOX_NO_CHAIN: u32 = 0xffffu;

/// What a portal chain shows: occurrence `instance_index`'s record, shaped seen from the
/// camera's place in its content and drawn through its chain.
@vertex
fn vs_occurrence(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> VertexOutput {
    let chain_index = occurrence_chains[lod_info.region_base + instance_index];
    let chain = portal_chains[chain_index];
    var out = foliage_vertex(vertex_index, instance_index, chain_views[chain_index].eye, chain.content_to_drawn, chain.prev_content_to_drawn);
    out.chain = chain_index;
    if portal_chain_moved(chain) {
        out.moved = max(out.moved, 1.0);
    }
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Blocky foliage: boxes
// ═══════════════════════════════════════════════════════════════════════════════
//
// A blocky shape is boxes (a blade's runs of cubes, a tuft's blades, a far tuft's
// crossed pair), each drawn as the three faces turned to the eye. Everything a box shares
// (the record, the blade, its staircase, the wind and interactors at its centre) is
// worked out once a box in `cs_boxes`, not once a vertex: `vs_box` reads it and places
// nine corners.

/// `count` boxes' room in `boxes_out` (its first), or the overflow counted.
fn foliage_box_room(count: u32) -> u32 {
    let first = atomicAdd(&box_state.count, count);
    let room = arrayLength(&boxes_out);
    if first + count > room {
        atomicAdd(&box_state.overflow, first + count - min(first + count, max(first, room)));
    }
    return first;
}

/// Box `bx` of a shape of record `it` (its height `total`, its tip colour from
/// `tip_from`), at `at`: its centre in render space and its displacement by the wind (at
/// the box's centre, whole, never under the ground) and the interactors, now and last
/// frame.
fn foliage_box_write(at: u32, it: Instance, bx: Box, total: f32, tip_from: f32, seed: u32, tint: vec2<f32>, lod: u32, chain: u32) {
    if at >= arrayLength(&boxes_out) {
        return;
    }
    let ty = it.ty;
    let anchor = vec3<f32>(bx.centre.x, 0.5 * (bx.y0 + bx.y1), bx.centre.y);
    let response = vec3<f32>(ty.wind_trunk, ty.wind_branch, ty.wind_leaf);
    let sway = helio_wind_offset_pair(wind, foliage_in_wind(it), length(anchor), anchor.y / max(total, 1.0e-3), seed, response, globals.clock.x, globals.clock.y);
    var now = sway.now;
    var prev = sway.prev;
    now.y = max(now.y, -bx.y0);
    prev.y = max(prev.y, -bx.y0);
    var moved = foliage_to_world(it.basis, now);
    var moved_prev = foliage_to_world(it.basis, prev);
    if (ty.kind_and_flags & FOLIAGE_TYPE_FLAG_RECEIVES_INTERACTION) != 0u {
        let stiffness = max(ty.interaction_stiffness, 0.25);
        moved += foliage_pressed(foliage_press(it.root, it.basis.up, globals.clock.x, 0.0, globals.interaction_strength, stiffness), it.basis.up, anchor.y, bx.y0);
        moved_prev += foliage_pressed(foliage_press(it.root, it.basis.up, globals.clock.x, globals.clock.x - globals.clock.y, globals.interaction_strength, stiffness), it.basis.up, anchor.y, bx.y0);
    }
    var ground = 0u;
    if (ty.kind_and_flags & FOLIAGE_TYPE_FLAG_GROUND_COLOUR) != 0u {
        ground = it.record.packed_colour_seed & 0xffffu;
    }
    // Off the cube lattice by a hair: a box's faces lie on its grid, which is the
    // terrain's, and a face coplanar with the turf's (a blade leaning into a step, its top
    // level with the step's) would win and lose the depth test as the TSR jitter moves.
    let off = FOLIAGE_LATTICE_OFFSET * max(ty.width_min, 1.0e-3);
    boxes_out[at] = FoliageBox(
        it.root + foliage_to_world(it.basis, vec3<f32>(bx.centre.x + off, off, bx.centre.y + off)),
        it.slot,
        bx.half,
        pack2x16float(vec2<f32>(bx.y0, bx.y1)),
        pack2x16float(vec2<f32>(total, tip_from)),
        moved,
        ground | (((it.record.packed_scale_type >> 16u) & 0xffu) << 16u) | ((lod & 3u) << 24u),
        moved_prev,
        (pack4x8unorm(vec4<f32>(tint, 0.0, 0.0)) & 0xffffu) | (chain << 16u),
    );
}

/// The boxes of visible record `index` of LOD `lod`, if its type is blocky: L0 and L1 a
/// blade's runs of cubes (at L1 with fewer jogs sideways), L2 a tuft's blades a box each
/// from root to top, L3 a tuft as two crossed boxes as wide as its blades reach.
/// (`eye` the camera's place in the record's world; `chain` the chain it is drawn through,
/// `FOLIAGE_BOX_NO_CHAIN` directly.)
fn foliage_expand(lod: u32, index: u32, eye: vec3<f32>, chain: u32) {
    let it = foliage_instance(lod, lod * globals.region_stride, index, eye);
    if !it.blocky || !it.drawn {
        return;
    }
    let ty = it.ty;
    let cube = max(ty.width_min, 1.0e-3);
    let leafy = ty.width_max > 1.5 * ty.width_min;
    let tall = select(1.0, 0.6, leafy);
    if lod <= 1u {
        let j = foliage_blade_index(it.record);
        let b = tuft_blade(ty, it.record, j, it.n);
        let max_steps = select(FOLIAGE_L1_STEPS, FOLIAGE_STACK_STEPS, lod == 0u);
        let steps = block_steps(b, cube, it.scale, max_steps);
        if steps.x == 0u {
            return;
        }
        let count = min(block_path(b, j, cube, it.scale, leafy, 0xffffffffu, max_steps).boxes, select(FOLIAGE_L1_BOXES, FOLIAGE_L0_BOXES, lod == 0u));
        let total = f32(steps.x) * cube * tall;
        let tip_from = 1.0 - 1.0 / f32(steps.x) - 1.0e-3;
        let first = foliage_box_room(count);
        for (var k = 0u; k < count; k++) {
            foliage_box_write(first + k, it, block_path(b, j, cube, it.scale, leafy, k, max_steps).found, total, tip_from, b.seed, b.tint, lod, chain);
        }
    } else if lod == 2u {
        let first = foliage_box_room(it.n);
        for (var s = 0u; s < it.n; s++) {
            let b = tuft_blade(ty, it.record, s, it.n);
            let steps = block_steps(b, cube, it.scale, FOLIAGE_STACK_STEPS);
            let dir = compass_step(b.compass);
            let half_out = 0.5 * f32(steps.y) * cube;
            let across = select(cube, max(b.width, cube), leafy);
            let top = f32(steps.x) * cube * tall;
            let bx = Box(
                dir * half_out,
                max(abs(dir) * (0.5 * cube + half_out * 0.5), vec2<f32>(abs(dir.y), abs(dir.x)) * 0.5 * across) * select(0.0, 1.0, steps.x > 0u),
                0.0,
                top,
            );
            foliage_box_write(first + s, it, bx, top, 1.0 - 1.0 / f32(max(steps.x, 1u)) - 1.0e-3, it.record.packed_colour_seed >> 16u, b.tint, lod, chain);
        }
    } else {
        let tuft_height = mix(ty.height_min, ty.height_max, f32(it.record.packed_scale_type & 0xffu) / 255.0) * it.scale;
        // At least a pixel and a half across: thinner, a far tuft is a sliver the
        // jittered samples find on some frames and miss on others (shimmer at the
        // horizon); as wide, it covers the share of the ground its tufts would.
        let pixel = distance(it.root, eye) * 2.0 / max(cameras[0].proj[1][1] * globals.screen_size.y, 1.0e-6);
        let reach = max(0.5 * cube + tuft_height * mix(ty.lean_min, ty.lean_max, 0.6) * 0.8, 0.75 * pixel);
        let first = foliage_box_room(2u);
        for (var k = 0u; k < 2u; k++) {
            let half = select(vec2<f32>(0.5 * cube, reach), vec2<f32>(reach, 0.5 * cube), k == 0u);
            foliage_box_write(first + k, it, Box(vec2<f32>(0.0), half, 0.0, tuft_height * 0.8), tuft_height * 0.8, 0.72, it.record.packed_colour_seed >> 16u, vec2<f32>(0.5), lod, chain);
        }
    }
}

/// Every LOD's visible records (`lod_draws`' instance counts, one after another), the
/// grid's threads striding over them.
@compute @workgroup_size(64)
fn cs_boxes(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let stride = groups.x * 64u;
    let total = box_record_total();
    for (var i = id.x; i < total; i += stride) {
        let at = box_record(i);
        foliage_expand(at.x, at.y, cameras[0].position_near.xyz, FOLIAGE_BOX_NO_CHAIN);
    }
}

/// [`cs_boxes`] over the occurrences: each record's boxes shaped seen from the camera's
/// place in its chain's content, the chain kept in the box.
@compute @workgroup_size(64)
fn cs_boxes_occurrence(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let stride = groups.x * 64u;
    let total = box_record_total();
    for (var i = id.x; i < total; i += stride) {
        let at = box_record(i);
        let chain = occurrence_chains[at.x * globals.region_stride + at.y];
        foliage_expand(at.x, at.y, chain_views[chain].eye, chain);
    }
}

/// Every LOD's visible records together (`lod_draws`' instance counts).
fn box_record_total() -> u32 {
    if arrayLength(&lod_draws) < 4u {
        return 0u;
    }
    return lod_draws[0].y + lod_draws[1].y + lod_draws[2].y + lod_draws[3].y;
}

/// Record `i` of [`box_record_total`]: its LOD (x) and its index in that LOD's region (y).
fn box_record(i: u32) -> vec2<u32> {
    let counts = vec4<u32>(lod_draws[0].y, lod_draws[1].y, lod_draws[2].y, lod_draws[3].y);
    var lod = 0u;
    var index = i;
    if index >= counts.x {
        index -= counts.x;
        lod = 1u;
        if index >= counts.y {
            index -= counts.y;
            lod = 2u;
            if index >= counts.z {
                index -= counts.z;
                lod = 3u;
            }
        }
    }
    return vec2<u32>(lod, index);
}

/// The box draw's arguments: nine corners a box, the boxes that fit.
@compute @workgroup_size(1)
fn cs_boxes_finish() {
    box_state.vertex_count = 9u;
    box_state.instance_count = min(atomicLoad(&box_state.count), arrayLength(&boxes_out));
    box_state.first_vertex = 0u;
    box_state.first_instance = 0u;
}

/// A box of what a portal chain shows (`cs_boxes_occurrence`), drawn through its chain.
@vertex
fn vs_box_occurrence(@builtin(vertex_index) vertex_index: u32, @builtin(instance_index) instance_index: u32) -> VertexOutput {
    let chain_index = boxes[instance_index].tint >> 16u;
    let chain = portal_chains[chain_index];
    var out = foliage_box_vertex(vertex_index, instance_index, chain_views[chain_index].eye, chain.content_to_drawn, chain.prev_content_to_drawn);
    out.chain = chain_index;
    if portal_chain_moved(chain) {
        out.moved = max(out.moved, 1.0);
    }
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Fragment stage
// ═══════════════════════════════════════════════════════════════════════════════

// The fragment writes the frame's `GBufferOutput` (`//!use gbuffer_output`).
// `surface` is `GBUFFER_TAG_OWN_OCCLUSION`, `(-1, -1.5)`: foliage's tag. Negative
// x: a tag, not a surface payload; y -1.5 (clear of the voxel pass's -2 and of
// portal chains, below -2.5):
// the deferred pass leaves screen-space AO off it (dense blades overwhelm the kernel;
// they carry their own height AO).

@fragment
fn fs_main(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> GBufferOutput {
    if HELIO_VIEW_CLIP && helio_view_clipped(cameras[0].view_info.y, cameras[0].clip_plane, input.world_position) { discard; }
    return foliage_fragment(input, front_facing);
}

/// What a portal chain shows: kept only beyond its outermost opening where the aperture
/// mask holds it, beyond each deeper opening the camera sees through, and not behind a
/// deeper chain's opening; tagged with the chain's remap.
@fragment
fn fs_occurrence(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> GBufferOutput {
    let chain = portal_chains[input.chain];
    let p = input.world_position;
    let mask = textureLoad(portal_mask, vec2<i32>(input.clip_position.xy), 0).r;
    if !portal_outer_shows(chain, portal_stages[chain.first_stage], p, mask) { discard; }
    for (var s = 1u; s < chain.stage_count; s += 1u) {
        if !portal_stage_shows(portal_stages[chain.first_stage + s], p) { discard; }
    }
    for (var h = 0u; h < chain.hole_count; h += 1u) {
        if portal_hole_covers(portal_stages[chain.first_hole + h], p) { discard; }
    }
    var out = foliage_fragment(input, front_facing);
    out.surface = gbuffer_remap_tag(chain.remap, GBUFFER_TAG_OWN_OCCLUSION);
    return out;
}

fn foliage_fragment(input: VertexOutput, front_facing: bool) -> GBufferOutput {
    return gbuffer_output(foliage_surface(input, front_facing), GBUFFER_TAG_OWN_OCCLUSION, foliage_motion(input));
}
