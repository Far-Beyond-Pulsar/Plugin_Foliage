# Foliage

Cover the ground with grass and other plants, place trees and rocks, and set the wind of the level.

## Getting started

1. Choose **Create > Empty**.
2. In Properties, click **+** next to **Components** and choose **FoliageVolume**.
3. Turn on **Enabled**.
4. Click **+** next to **Plants**. Grass appears.

To paint trees and rocks by hand, open the tool mode menu and choose **Foliage**. To add wind, choose **Create > Wind**.

The [Foliage guide](https://github.com/Far-Beyond-Pulsar/docs/blob/main/public/docs/guides/game-dev/foliage.md) goes further.

## What you need

Pulsar. The plugin comes with the engine and is on by default, so there is nothing to install. A project can turn it off in its `Pulsar.toml`:

```toml
[plugins]
"pulsar.foliage" = false
```

## Procedural plant types

A `FoliageVolume`'s `plants` list (up to 8) holds the types grown around the camera and never stored. Each names a
registered plant kind (`PlantKindRegistration`): `blades` (smooth strips) or `blocks` (stacks of cubes on voxel
ground); `mesh` is the kind of the stored plants. A type holds its own placement, tufts, wind, interaction and
look. A volume with no file and only procedural types is what a `FoliageComponent` was. There is no alias for that
class: an old record is kept in the level but draws nothing until it is rewritten as a volume with the settings
under `plants[0]`. The `convert_level` example of `foliage_component` rewrites those records, and the
`StoredFoliageComponent` ones, when it converts a level. Opening a level in the editor does not.

A type with `patch_growth` grows as its ground does: taller and greener where the ground is rich, shorter and paler
where it is poor (the tint needs `ground_colour`). One noise, 16 m and 4 m across, serves every type that asks, so
they agree, and the mean height stays that of the type.

## Grass under feet and wheels

Whatever walks or drives and says so (`pulsar_treads`: the physics plugin's character, wheels, bodies) presses the
procedural types down that have `receives_interaction` on. No component is needed on it.

- `foliage_component::trodden` keeps a row for each walker and each wheel. The row follows its body, so somebody who
  jumps presses nothing.
- The place pass gathers the rows near the eye for the draw (16 at most, within 60 m), and lays the **trail** of every
  one within 250 m. The trail is a table of 0.2 m cells of the world, found by their hash (1.5 MB, about 1.5 km of
  steps, the oldest forgotten first). It has no edge and no up, so it works on any side of a planet and stays while the
  eye goes away and comes back.
- A type's `interaction_stiffness` is how little it is pressed and how soon it stands again: 1 lies flat and takes five
  minutes, 6 a sixth of both.
- Pressed grass is shaded as deep in the sward as it lies, which is what makes a trail show.
- Not done: stored plants (ferns, bushes) are not pressed, trails are not saved with the game, and on ground that itself
  moves (a turning planet) a trail stays behind.

## Solid plants

- Stored trees and rocks are solid (`component/src/solid`): the volume is a `pulsar_solids` source, so physics, shots and
  NPCs meet its trunks and rocks, and this plugin knows no physics.
- What of a mesh is solid is worked out from the mesh itself: closed outlines 8 cm thick or more, never leaves.
- `solid` switches it for the volume, `solid_kinds` for single kinds.
- Not done: a game cannot cut a tree down, a hit names no surface type, and NPCs on planets do not know the trees.

## Editing stored plants

New, not yet verified by a build or run (design and limits: Pulsar-Native's `.agents/FOLIAGE_VOLUME_PLAN.md`, V4).

- A selected plant can be deleted or moved with the gizmo, and undone. Saving the level writes the volume's edits
  back to its file.
- Safeguards of that save: the file is replaced whole or left as it was, and a layer too large to load is refused.
  A file changed on disk drops the unsaved edits, with a warning. Of two volumes that edited one file apart, only
  the first is saved (warning). In a shared project only the machine that owns the files writes them. A stroke not
  yet on the undo stack is made its own step before an undo.
- The Foliage mode's tools work on stored volumes: Paint (fills to each mesh's density), Scatter (random
  plants, once a click), Replace type and Erase. A stroke is one undo step. The meshes are those the volumes' files
  hold (a volume takes only the types its file already has, so one with no file cannot be painted), and how each is
  scattered is the volume's `brush_rules`. A box select takes the plants inside it, and the gizmo moves, turns and
  scales them as one group.
- "Place Along Spline" sets one of the chosen meshes down every **Spacing** metres of the selected object's spline
  (`splines_api`, an optional requirement), moved sideways by **Side Offset** and a random **Side Jitter**, on the
  ground under it. It uses the brush's rules and is one undo step. It compiles; its tests and the editor flow have not been run.
- "Convert trees to foliage volumes" turns the selected plant objects (all, with nothing selected) into one file
  and one volume per category. Undoing it leaves the files.

## Draw distances of a foliage volume

`FoliageVolume.draw_distances` is a list of entries `{ "mesh", "fade_start", "draw_distance" }`, in metres from the
camera to the plant's middle. An entry with an empty `mesh` stands for every kind without one of its own. Without an
entry, or with a `draw_distance` of 0, a kind is drawn at any distance. The list belongs to the volume, not to its
file: two volumes of one file can end their plants at different distances and still share them.

From `fade_start` to `draw_distance` the plants of a kind leave one by one, each at a distance of its own that every
reader computes alike (`stored_draw_end`, `plant_draw_end`), so a plant's Clade, impostor or point, its shadow and its
part of the traced canopy (thinned by the share still drawn) go together. The cached shadow faces and the sun
tracer's grid measure from a point that follows the eye in steps of 16 m (`LIMITS_EYE_STEP`) and cast one step
farther; they are built again at each step, only while a shown volume has a draw distance. The statistic
`foliage.stored.past_draw_distance` counts the plants in view left out. Picking does not know the distance: a plant
past it can still be hit.

## For developers

`pulsar.foliage` ("Foliage") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/foliage`.

### What it owns

Every object kind is a plugin. A plugin owns its SceneDB components (their
data and scriptable methods; the editor calls the same methods scripts do),
the contracts other kinds read (its `api` crate: graph keys, row ABIs, WGSL
snippets), the Helio feature that renders it (passes, scene derivations,
settings), its file formats and its editor UI. Helio knows no object kind,
and other kinds meet this one only through frame contracts, extension points,
draw phases and api crates.

| Crate | Path | What |
|---|---|---|
| `foliage_plugin` | `./` | Foliage (`pulsar.foliage`): the plugin's root crate, the one place it registers everything it contributes (runtime registrations always, the editor's with `editor`) |
| `helio-foliage-api` | `api/` | The foliage feature's public contract: GPU records, packing, placement reference maths, the ground protocol, SceneDB rows and the shared WGSL. No wgpu. |
| `foliage_component` | `component/` | Foliage (pulsar.foliage): the foliage and wind components, their rows, row join, level rule and the plugin's Helio feature set (placement and the G-buffer drawer); the plugin's root crate registers them |
| `foliage_editor` | `editor/` | Foliage (pulsar.foliage): the editor crate -- the Foliage tool mode, the level's wind entry and World Settings section, over the plugin's component crate |
| `foliage-examples` | `examples/` | The foliage plugin's standalone hosts on Helio: the foliage demo |
| `helio-pass-foliage-gbuffer` | `feature/gbuffer/` | Helio render pass: foliage blade/card rasterisation into the G-buffer |
| `helio-pass-foliage-place` | `feature/place/` | Foliage tile residency, GPU placement, tile/cluster culling and per-LOD compaction for Helio |

- **Root crate**: `foliage_plugin`. It is the one place the plugin registers
  its contributions (component classes, features, scene seams, settings,
  editor tools), each naming it as origin, so the plugin gate and the
  plugin catalog see all of them. The other crates submit none (only type
  attachments, such as a component's GPU mirror, stay with their types). A
  game links the root without its `editor` feature; the editor links it with.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Reads other kinds through**: none.
- **Its standalone hosts also compose**: `helio-pass-gi` (gi); `helio-light-api, helio-light-host` (lights); `helio-mats` (materials); `helio-mesh-api, helio-mesh-host, helio-pass-forward-lit` (meshes); `helio-pass-sky` (sky) (demos and GPU tests
  draw a whole scene; the plugin itself does not depend on these).

### Render graph nodes

Every pass the plugin's feature adds to the default pipeline is a node of `.rendergraph` assets, registered from its feature (`registrar.node`, so only while the plugin is enabled) with generated pins, an `Enabled` parameter and the default placement below. A graph naming one while `pulsar.foliage` is disabled fails validation with the plugin named. Test: `tests/graph_node.rs`; see Pulsar-Native's `.agents/RENDER_GRAPH.md` ("Plugin nodes").

| Node kind | Title | Default placement |
|---|---|---|
| `helio.pass.foliage_place` | Foliage: Place Blades | before the G-buffer phase, order 0 |
| `helio.pass.foliage_boxes` | Foliage: Expand Boxes | before the G-buffer phase, order 5; needs the placement node |
| `helio.pass.foliage_gbuffer` | Foliage: Draw to GBuffer | G-buffer phase drawer, order 20; needs the placement node |

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p helio-foliage-api -p foliage_component -p foliage_plugin -p foliage_editor -p foliage-examples -p helio-pass-foliage-gbuffer -p helio-pass-foliage-place --tests
cargo test -p helio-foliage-api -p foliage_plugin -p foliage_component -p helio-pass-foliage-gbuffer -p helio-pass-foliage-place
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/foliage` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`.agents/CRATES.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `.agents/PLUGIN_SYSTEM.md` and `.agents/CRATES.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/foliage`).

### License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
