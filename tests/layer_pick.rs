//! A stored foliage layer is clickable in the viewport: a ray through its plants picks the layer's
//! object, a ray beside it or over it picks nothing (the layer's `PickRegistration`).

// The plugin as a game links it: its root, with every registration.
use foliage_plugin as _;

use engine_backend::scene::{
    Parent, SceneWorldExt, SpawnObject, Transform, TransformValue, Visibility,
};
use engine_backend::subsystems::render::helio_renderer::SceneInteraction;
use foliage_component::FoliageVolume;
use glam::{DVec3, Vec3};
use helio_foliage_api::{PlacedInstance, StoredFoliage, StoredType};
use pulsar_scenedb::{Entity, World};
use std::sync::Arc;

/// A layer of four cells in a row along x (cells 0..=3, 128 m each), its plants 3 m to 13 m up.
fn layer() -> StoredFoliage {
    let types = vec![StoredType {
        mesh: "tree".into(),
        materials: String::new(),
        radius: 2.0,
        height: 10.0,
    }];
    let placed = (0..4).flat_map(|cell| {
        (0..8).map(move |k| {
            PlacedInstance::upright(
                0,
                [
                    f64::from(cell) * 128.0 + 10.0 + f64::from(k) * 12.0,
                    3.0,
                    20.0 + f64::from(k) * 9.0,
                ],
                0.0,
                1.0,
            )
        })
    });
    StoredFoliage::build(128.0, types, placed)
}

/// The layer's object at `position`, carrying a loaded `FoliageVolume`.
fn spawn_layer(world: &mut World, id: &str, position: [f64; 3]) -> Entity {
    let owner = world
        .spawn_object(
            SpawnObject::new(id)
                .with_id(id)
                .with_transform(TransformValue {
                    position,
                    ..Default::default()
                }),
        )
        .unwrap();
    let file = layer();
    let component = FoliageVolume {
        enabled: true,
        cells: Arc::from(file.cells.as_slice()),
        instances: Arc::from(file.instances.as_slice()),
        types: Arc::new(file.types.clone()),
        cell_edge: file.cell_edge,
        ..Default::default()
    };
    pulsar_world_registry::attach_value(world, owner, component).unwrap();
    owner
}

#[test]
fn a_stored_layer_is_picked_where_its_plants_are_and_not_beside_them() {
    let mut world = World::new();
    // The layer's cells cover x 0..512 and z 0..128 locally; here x -256..256, z -200..-72, y from -5.
    spawn_layer(&mut world, "forest", [-256.0, -5.0, -200.0]);
    let interaction = SceneInteraction::default();
    // Straight ahead at plant height, through the middle of the layer.
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, -Vec3::Z),
        Some("forest".into())
    );
    // Beside the layer: at its near edge (z = -72) the ray is already at x = 480, past the layer's 256.
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, Vec3::new(1000.0, 0.0, -150.0)),
        None
    );
    // Over the layer: the ray stays above the plants (they top out 8 m up here).
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, Vec3::new(0.0, 60.0, -150.0)),
        None
    );
    // Short of it: it ends at z = -72 and the ray turns away before that.
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, Vec3::new(0.0, 0.0, 100.0)),
        None
    );
}

#[test]
fn a_stored_layer_without_cells_is_not_picked() {
    let mut world = World::new();
    let owner = world
        .spawn_object(
            SpawnObject::new("empty")
                .with_id("empty")
                .with_transform(Transform::default()),
        )
        .unwrap();
    pulsar_world_registry::attach_value(
        &mut world,
        owner,
        FoliageVolume {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        SceneInteraction::default().pick(&world, DVec3::ZERO, -Vec3::Z),
        None
    );
}

#[test]
fn a_click_selects_the_plant_under_it_and_describes_it() {
    use engine_backend::subsystems::render::helio_renderer::{
        describe_sub_object, sub_object_summary,
    };
    let mut world = World::new();
    let owner = spawn_layer(&mut world, "forest", [-256.0, -5.0, -200.0]);
    let interaction = SceneInteraction::default();
    // Plant 19 (cell 2, its fourth plant) stands at layer x = 302, z = 47: world (46, -2.., -153).
    let at_plant = Vec3::new(46.0, 3.0, -153.0);
    let handle = interaction
        .pick_sub_object(&world, DVec3::ZERO, at_plant, "forest")
        .expect("a plant under the ray");
    assert_eq!(handle.0, 19);
    let info = describe_sub_object(&world, owner, handle).expect("it resolves");
    assert_eq!(info.label, "tree #19");
    assert!(
        (info.position[0] - 302.0).abs() < 0.05 && (info.position[2] - 47.0).abs() < 0.05,
        "{:?}",
        info.position
    );
    // Between two plants (7.5 m from both, more than a plant's 2 m): the layer is hit, no plant is.
    assert_eq!(
        interaction.pick(&world, DVec3::ZERO, Vec3::new(52.0, 3.0, -148.5)),
        Some("forest".into())
    );
    assert_eq!(
        interaction.pick_sub_object(&world, DVec3::ZERO, Vec3::new(52.0, 3.0, -148.5), "forest"),
        None
    );
    let summary = sub_object_summary(&world, owner).expect("a layer's plants");
    assert_eq!((summary.noun, summary.total), ("plants", 32));
}

/// Hidden plants are not drawn, so a click does not find them: the object hidden, or a parent of it.
#[test]
fn a_hidden_layer_is_not_picked() {
    let mut world = World::new();
    let owner = spawn_layer(&mut world, "forest", [-256.0, -5.0, -200.0]);
    let group = world
        .spawn_object(SpawnObject::new("group").with_id("group"))
        .unwrap();
    world.insert(owner, Parent(group));
    let interaction = SceneInteraction::default();
    let picked = |world: &World| interaction.pick(world, DVec3::ZERO, -Vec3::Z);
    assert_eq!(picked(&world), Some("forest".into()));
    for hidden in [owner, group] {
        world.insert(
            hidden,
            Visibility {
                visible: false,
                locked: false,
            },
        );
        assert_eq!(picked(&world), None);
        assert_eq!(
            interaction.pick_sub_object(&world, DVec3::ZERO, -Vec3::Z, "forest"),
            None
        );
        world.insert(hidden, Visibility::default());
        assert_eq!(picked(&world), Some("forest".into()));
    }
}

/// A left click as the render thread does it (`HelioRenderer::handle_left_click` after the gizmo
/// has refused the press): pick, select the object, then what the ray hits inside it.
fn click(interaction: &SceneInteraction, world: &mut World, direction: Vec3) {
    let picked = interaction
        .pick_query(world, DVec3::ZERO, direction)
        .resolve()
        .map(|picked| picked.id);
    SceneInteraction::select_picked(world, picked.as_deref());
    if let Some(id) = picked {
        interaction.select_picked_sub_object(world, DVec3::ZERO, direction, &id);
    }
}

/// The hand-test checklist of `.agents/INSTANCE_PICKING_PLAN.md`, P0 to P2, without a viewport:
/// the header line after each click and box.
#[test]
fn clicks_and_boxes_on_a_layer_leave_the_selection_and_the_header_line_the_checklist_names() {
    use engine_backend::scene::pick::sub_object_line;
    let mut world = World::new();
    let owner = spawn_layer(&mut world, "forest", [-256.0, -5.0, -200.0]);
    let mut interaction = SceneInteraction::default();
    let line = |world: &World| sub_object_line(world, owner);
    // Plant 19 stands at world (46, -2, -153), plant 18 at (34, -2, -162).
    let (plant_19, plant_18) = (Vec3::new(46.0, 3.0, -153.0), Vec3::new(34.0, 3.0, -162.0));
    let one = Some("1 of 32 plants selected".to_string());

    // 1. A click on a plant selects the layer and that plant.
    click(&interaction, &mut world, plant_19);
    assert_eq!(world.selection(), vec![owner]);
    assert_eq!(line(&world), one);
    // 2. Another plant replaces it.
    click(&interaction, &mut world, plant_18);
    assert_eq!(line(&world), one);
    let set = |world: &World| {
        let selection = world.get::<engine_backend::scene::InstanceSelection>(owner)?;
        Some(
            selection
                .set
                .iter()
                .map(|handle| handle.0)
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(set(&world), Some(vec![18]));
    // 3. The sky: nothing is selected and the line is gone.
    click(&interaction, &mut world, Vec3::new(0.0, 60.0, -150.0));
    assert!(world.selection().is_empty());
    assert_eq!(line(&world), None);
    // 4. Between plants: the layer, no plant.
    click(&interaction, &mut world, Vec3::new(52.0, 3.0, -148.5));
    assert_eq!(world.selection(), vec![owner]);
    assert_eq!(line(&world), None);
    // A placement rests on a plant, never on the invisible box of a cell.
    assert!(
        interaction
            .placement_point(&world, DVec3::ZERO, plant_19, None)
            .is_some()
    );
    assert_eq!(
        interaction.placement_point(&world, DVec3::ZERO, Vec3::new(52.0, 3.0, -148.5), None),
        None
    );

    // 8. A Shift-drag after a click takes the plants inside it: 17 to 20.
    interaction.set_view(
        DVec3::ZERO,
        -Vec3::Z,
        glam::camera::rh::proj::directx::perspective(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 1.0e4),
        glam::Vec2::splat(900.0),
        1.0e4,
    );
    click(&interaction, &mut world, plant_19);
    interaction.box_select(
        &mut world,
        glam::Vec2::new(0.55, 0.45),
        glam::Vec2::new(0.73, 0.53),
    );
    assert_eq!(set(&world), Some(vec![17, 18, 19, 20]));
    assert_eq!(line(&world).as_deref(), Some("4 of 32 plants selected"));
    // A box over no plant selects objects as usual (here none).
    interaction.box_select(
        &mut world,
        glam::Vec2::new(0.1, 0.0),
        glam::Vec2::new(0.2, 0.1),
    );
    assert!(world.selection().is_empty());
    assert_eq!(line(&world), None);
}
