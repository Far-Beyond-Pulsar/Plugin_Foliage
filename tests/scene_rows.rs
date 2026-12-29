//! The foliage plugin's join over the engine's rows: foliage types, layers
//! and the level's wind, authored as component instances, reach the rows
//! the foliage passes read. Placement and gating are read back from the
//! join's outputs. Needs a GPU adapter (lavapipe works); skips without one.

// The join harness is the engine's; not every test here uses every helper.
#![allow(dead_code)]

// The plugin as a game links it: its root, with every registration.
use foliage_plugin as _;

use std::sync::Arc;

use engine_backend::scene::{
    SceneWorldExt, SpawnObject, Transform, TransformValue, Visibility, attachments,
};
use foliage_plugin::foliage_component::{FoliageVolume, PlantType};
use helio_core::ENTITY_GENERATIONS_KEY;
use helio_scene_join::{
    BufferHandle, BufferKey, SceneBufferProjection, SceneDerivation, SceneDerivationContext,
};
use pulsar_scenedb::{Entity, SceneDb};

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

struct Join {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    join: Box<dyn SceneDerivation>,
}

impl Join {
    fn run(&mut self, scene: &mut SceneDb) -> SceneBufferProjection {
        self.run_after(scene, None)
    }

    /// Run the join after `before` (the scene join, whose lights the water
    /// rows read), as the renderer orders them.
    fn run_after(
        &mut self,
        scene: &mut SceneDb,
        before: Option<&mut Box<dyn SceneDerivation>>,
    ) -> SceneBufferProjection {
        // As the renderer does before it flushes (hidden rows).
        engine_backend::scene::shown::publish(&mut scene.world);
        scene.step();
        let mirror = scene.world.gpu_mirror().expect("mirror attached").clone();
        let mut inputs = SceneBufferProjection::from_store_all(mirror.store());
        let mut generations = None;
        mirror
            .generations()
            .with_buffer(&mut |buffer| generations = Some(buffer.clone()));
        inputs.insert(
            ENTITY_GENERATIONS_KEY,
            BufferHandle {
                buffer: generations.unwrap(),
                epoch: mirror.generations().epoch(),
                row_bytes: 4,
                content_generation: 0,
            },
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(before) = before {
            let output = before.derive(
                &SceneDerivationContext {
                    device: &self.device,
                    queue: &self.queue,
                    inputs: &inputs,
                    world_origin: glam::DVec3::ZERO,
                },
                &mut encoder,
            );
            for (key, handle) in output.buffers {
                inputs.insert(key, handle);
            }
        }
        let output = self.join.derive(
            &SceneDerivationContext {
                device: &self.device,
                queue: &self.queue,
                inputs: &inputs,
                world_origin: glam::DVec3::ZERO,
            },
            &mut encoder,
        );
        self.queue.submit([encoder.finish()]);
        for (key, handle) in output.buffers {
            inputs.insert(key, handle);
        }
        inputs
    }

    fn read<T: bytemuck::Pod>(&self, out: &SceneBufferProjection, key: &'static str) -> Vec<T> {
        let buffer = &out.get(BufferKey::of(key)).expect("published").buffer;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let out = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();
        staging.unmap();
        out
    }

    fn row<T: bytemuck::Pod>(
        &self,
        out: &SceneBufferProjection,
        key: &'static str,
        instance: Entity,
    ) -> T {
        self.read::<T>(out, key)[instance.index() as usize]
    }
}

fn place(scene: &mut SceneDb, name: &str, transform: Transform) -> Entity {
    let object = scene
        .world
        .spawn_object(SpawnObject::new(name))
        .expect("spawn object");
    *scene.world.get_mut::<Transform>(object).unwrap() = transform;
    object
}

fn at(position: [f64; 3]) -> Transform {
    Transform::new(TransformValue {
        position,
        ..TransformValue::default()
    })
}

/// A switched-on volume of `plants` with no file.
fn volume(plants: Vec<PlantType>) -> FoliageVolume {
    let mut volume = FoliageVolume::default();
    volume.enabled = true;
    volume.plants = plants;
    volume
}

fn close(a: [f32; 4], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3)
}

#[test]
fn foliage_types_layers_and_wind_are_packed() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    type TypeRow = helio_pass_foliage_place::components::FoliageTypeRow;
    type LayerRow = helio_pass_foliage_place::components::FoliageLayerRow;
    type WindRow = helio_pass_foliage_place::components::FoliageWindRow;

    let mut scene = SceneDb::new();
    let bystander = place(&mut scene, "bystander", at([0.0; 3]));
    let grass = |density: f32, extent: f32, wind_speed: f32| {
        let mut plant = PlantType::default();
        plant.general.density = density;
        plant.placement.layer_extent = extent;
        plant.placement.altitude_min = -5.0;
        plant.placement.altitude_max = 50.0;
        plant.wind.wind_enabled = true;
        plant.wind.wind_speed = wind_speed;
        volume(vec![plant])
    };
    let meadow = place(&mut scene, "meadow", at([10.0, 3.0, -20.0]));
    let meadow =
        pulsar_world_registry::attach_value(&mut scene.world, meadow, grass(8.0, 25.0, 2.0))
            .unwrap();
    let lawn_owner = place(
        &mut scene,
        "lawn",
        Transform::new(TransformValue {
            position: [-100.0, 0.0, 0.0],
            rotation: [0.0; 3],
            scale: [2.0, 1.0, 2.0],
        }),
    );
    let lawn =
        pulsar_world_registry::attach_value(&mut scene.world, lawn_owner, grass(4.0, 5.0, 7.0))
            .unwrap();

    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };

    let out = join.run(&mut scene);
    let types: Vec<TypeRow> = join.read(&out, "foliage_types");
    assert_eq!(
        types.len(),
        helio_pass_foliage_place::scene_rows::MAX_FOLIAGE_TYPES as usize
    );
    assert_eq!(
        (types[0].density, types[1].density, types[2].density),
        (8.0, 4.0, 0.0)
    );
    let layers: Vec<LayerRow> = join.read(&out, "foliage_layers");
    assert_eq!(layers[0].bounds_min, [-15.0, -5.0, -45.0, 0.0]);
    assert_eq!(layers[0].bounds_max, [35.0, 50.0, 5.0, 0.0]);
    assert_eq!(
        (layers[1].bounds_min[0], layers[1].bounds_max[0]),
        (-110.0, -90.0),
        "the lawn's square takes its owner's scale"
    );
    assert_eq!(layers[2].bounds_max, [0.0; 4]);
    let wind: Vec<WindRow> = join.read(&out, "foliage_wind");
    assert_eq!(wind.len(), 1);
    assert_eq!(
        wind[0].direction_speed[3], 2.0,
        "the first component's wind"
    );

    // Moving an unrelated object re-derives nothing the foliage passes key
    // their tiles on.
    let types_generation = out
        .get(BufferKey::of("foliage_types"))
        .unwrap()
        .content_generation;
    scene
        .world
        .get_mut::<Transform>(bystander)
        .unwrap()
        .get_mut()
        .position = [1.0, 0.0, 0.0];
    let out = join.run(&mut scene);
    assert_eq!(
        out.get(BufferKey::of("foliage_types"))
            .unwrap()
            .content_generation,
        types_generation
    );

    // Disabled or hidden foliage gives up its rows.
    attachments::set_enabled(&mut scene.world, meadow, false);
    let out = join.run(&mut scene);
    let types: Vec<TypeRow> = join.read(&out, "foliage_types");
    assert_eq!((types[0].density, types[1].density), (4.0, 0.0));
    let wind: Vec<WindRow> = join.read(&out, "foliage_wind");
    assert_eq!(wind[0].direction_speed[3], 7.0, "the lawn's wind now");
    scene
        .world
        .get_mut::<Visibility>(lawn_owner)
        .unwrap()
        .visible = false;
    let out = join.run(&mut scene);
    let types: Vec<TypeRow> = join.read(&out, "foliage_types");
    assert!(types.iter().all(|row| row.density == 0.0), "nothing placed");
    let _ = lawn;

    // One volume holding two plant types takes a row of each, in order.
    scene
        .world
        .get_mut::<Visibility>(lawn_owner)
        .unwrap()
        .visible = true;
    let mut plants = scene.world.get_mut::<FoliageVolume>(lawn).unwrap();
    plants.plants.push(PlantType {
        kind: foliage_plugin::foliage_component::BLOCKS_PLANT_KIND.to_string(),
        general: foliage_plugin::foliage_component::GeneralFoliageProps {
            density: 3.0,
            ..Default::default()
        },
        ..Default::default()
    });
    drop(plants);
    let out = join.run(&mut scene);
    let types: Vec<TypeRow> = join.read(&out, "foliage_types");
    assert_eq!(
        (types[0].density, types[1].density, types[2].density),
        (4.0, 3.0, 0.0)
    );
}

/// The foliage passes' one wind row (#1123): the first foliage component's
/// own wind without a global wind; the level's global wind (a
/// `WindComponent`) over it, even a calm one, whatever the owner's
/// visibility; a component that opts out of the global wind over both; a
/// disabled global wind gives the components their own wind back.
#[test]
fn foliage_sways_in_the_global_wind_unless_it_opts_out() {
    use foliage_plugin::foliage_component::WindComponent;
    type WindRow = helio_pass_foliage_place::components::FoliageWindRow;
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let grass = |wind_speed: f32| {
        let mut plant = PlantType::default();
        plant.wind.wind_speed = wind_speed;
        volume(vec![plant])
    };
    let meadow = place(&mut scene, "meadow", at([0.0; 3]));
    pulsar_world_registry::attach_value(&mut scene.world, meadow, grass(2.0)).unwrap();
    let lawn = place(&mut scene, "lawn", at([50.0, 0.0, 0.0]));
    let lawn = pulsar_world_registry::attach_value(&mut scene.world, lawn, grass(5.0)).unwrap();

    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };
    let speed = |join: &Join, out: &SceneBufferProjection| {
        let rows: Vec<WindRow> = join.read(out, "foliage_wind");
        assert_eq!(rows.len(), 1);
        rows[0].direction_speed
    };

    let out = join.run(&mut scene);
    assert_eq!(
        speed(&join, &out)[3],
        2.0,
        "no global wind: the first own wind"
    );

    let breeze = place(&mut scene, "wind", at([0.0; 3]));
    let global = WindComponent {
        direction: [0.0, 0.0, -3.0],
        speed: 9.0,
        ..Default::default()
    };
    let wind = pulsar_world_registry::attach_value(&mut scene.world, breeze, global).unwrap();
    let out = join.run(&mut scene);
    assert_eq!(speed(&join, &out), [0.0, 0.0, -1.0, 9.0], "the global wind");
    scene.world.get_mut::<Visibility>(breeze).unwrap().visible = false;
    let out = join.run(&mut scene);
    assert_eq!(speed(&join, &out)[3], 9.0, "visibility does not apply");
    scene.world.get_mut::<WindComponent>(wind).unwrap().speed = 0.0;
    let out = join.run(&mut scene);
    assert_eq!(
        speed(&join, &out)[3],
        0.0,
        "a calm global wind is still the wind"
    );

    scene.world.get_mut::<FoliageVolume>(lawn).unwrap().plants[0]
        .wind
        .use_global_wind = false;
    let out = join.run(&mut scene);
    assert_eq!(
        speed(&join, &out)[3],
        5.0,
        "an opted-out component's own wind"
    );
    scene.world.get_mut::<FoliageVolume>(lawn).unwrap().plants[0]
        .wind
        .use_global_wind = true;

    attachments::set_enabled(&mut scene.world, wind, false);
    let out = join.run(&mut scene);
    assert_eq!(speed(&join, &out)[3], 2.0, "a disabled global wind");
}

/// The game's wind (`pulsar_air`) and the frame's (`helio_frame_api::wind`) are
/// one: what the plugin says of the level's reaches the renderer, and the two
/// reckon the same air at every place, on a planet too, until the next word.
#[test]
fn the_frames_wind_is_the_games() {
    use foliage_plugin::foliage_component::WindComponent;
    use helio_frame_api::wind::{LEVEL, WindFrame, WindRow};
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let breeze = place(&mut scene, "wind", at([0.0; 3]));
    let wind = WindComponent {
        direction: [3.0, 0.5, -1.0],
        speed: 6.0,
        gust_amplitude: 1.4,
        gust_frequency: 0.4,
        turbulence_scale: 0.03,
        ..Default::default()
    };
    let wind = pulsar_world_registry::attach_value(&mut scene.world, breeze, wind).unwrap();
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };
    let events = pulsar_events::EventHub::default();
    let mut state = pulsar_world_registry::ComponentRuntimeState::default();
    let mut go_on = |scene: &mut SceneDb, seconds: f32| {
        pulsar_world_registry::tick_live_components(
            &mut scene.world,
            &events,
            seconds,
            0,
            &mut state,
        );
    };
    let told = |join: &mut Join, scene: &mut SceneDb| -> WindRow {
        let out = join.run(scene);
        join.read(&out, LEVEL.name())[0]
    };
    // Told after the first second and ten later: two seconds past the second word.
    for _ in 0..13 {
        go_on(&mut scene, 1.0);
    }
    let row = told(&mut join, &mut scene);
    assert_eq!((row.epoch, row.size), (2, 33.0));
    let air = pulsar_air::air(&scene.world).expect("the level has a wind");
    let travel = f64::from(0.4 * 33.0);
    assert!((air.carried.length() - 13.0 * travel).abs() < 1e-2);
    // The word is of the eleventh second.
    let gone = glam::Vec3::from_array(row.blown);
    assert!((gone - glam::Vec3::from_array(row.velocity) * 11.0).length() < 1e-3);
    let since = 2.0;

    for origin in [
        glam::DVec3::new(-812.6, 3.0, 77.0),
        glam::DVec3::new(3.1e6, -4.9e6, 2.6e6 + 0.4),
    ] {
        let places: Vec<[f32; 4]> = (0..1024)
            .map(|i| {
                let (x, z) = ((i % 32) as f32 * 4.3 - 60.0, (i / 32) as f32 * 7.1);
                [x, 0.3 * z, z, 0.0]
            })
            .collect();
        let blown = blown(&join, row, WindFrame::new(origin, since, 0.0), &places);
        let mut most = 0.0f32;
        for (place, blown) in places.iter().zip(&blown) {
            let place = origin + glam::Vec3::from_slice(place).as_dvec3();
            let games = air.at(place);
            let frames = glam::Vec3::from_slice(blown);
            assert!(
                games.abs_diff_eq(frames, 0.02),
                "{place}: {games} in the game, {frames} in the frame"
            );
            most = most.max(games.length());
        }
        assert!(most > 9.0, "there is a gust among them: {most} m/s");
    }

    scene.world.get_mut::<WindComponent>(wind).unwrap().speed = 2.0;
    go_on(&mut scene, 0.0);
    assert_eq!(told(&mut join, &mut scene).epoch, 3, "it changed");
    attachments::set_enabled(&mut scene.world, wind, false);
    go_on(&mut scene, 1.0);
    assert_eq!(told(&mut join, &mut scene), WindRow::default());
    assert_eq!(pulsar_air::air(&scene.world), None);
}

/// Nothing ticks a level that is being edited, and its wind blows.
#[test]
fn the_wind_blows_as_it_is_edited() {
    use foliage_plugin::foliage_component::WindComponent;
    use helio_frame_api::wind::{LEVEL, WindRow};
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let breeze = place(&mut scene, "wind", at([0.0; 3]));
    let wind = WindComponent {
        direction: [1.0, 0.0, 0.0],
        speed: 6.0,
        ..Default::default()
    };
    let wind = pulsar_world_registry::attach_value(&mut scene.world, breeze, wind).unwrap();
    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };
    let events = pulsar_events::EventHub::default();
    let mut session = pulsar_world_registry::ComponentRuntimeState::new(
        pulsar_world_registry::SessionKind::Editor,
    );
    let mut told = |scene: &mut SceneDb| -> WindRow {
        pulsar_world_registry::pump_construct(&mut scene.world, &events, &mut session);
        let out = join.run(scene);
        join.read(&out, LEVEL.name())[0]
    };
    let first = told(&mut scene);
    assert_eq!((first.epoch, first.velocity), (1, [6.0, 0.0, 0.0]));
    assert_eq!(told(&mut scene), first, "nothing was edited");

    std::thread::sleep(std::time::Duration::from_millis(50));
    scene.world.get_mut::<WindComponent>(wind).unwrap().speed = 2.0;
    let second = told(&mut scene);
    assert_eq!((second.epoch, second.velocity), (2, [2.0, 0.0, 0.0]));
    // What drifts goes on from where the frame's clock had brought it.
    assert!(second.blown[0] >= 6.0 * 0.05, "{second:?}");

    // Edited while its object is off, it blows once that is on again.
    attachments::set_enabled(&mut scene.world, wind, false);
    scene.world.get_mut::<WindComponent>(wind).unwrap().speed = 4.0;
    assert_eq!(told(&mut scene), WindRow::default());
    attachments::set_enabled(&mut scene.world, wind, true);
    assert_eq!(told(&mut scene).velocity, [4.0, 0.0, 0.0]);

    scene.world.get_mut::<WindComponent>(wind).unwrap().enabled = false;
    assert_eq!(told(&mut scene), WindRow::default());
}

/// The wind at `places` of a frame, as a shader reads it.
fn blown(
    join: &Join,
    row: helio_frame_api::wind::WindRow,
    frame: helio_frame_api::wind::WindFrame,
    places: &[[f32; 4]],
) -> Vec<[f32; 4]> {
    use helio_frame_api::wind::{RESOLVE_SNIPPET, SNIPPET};
    const BLOWN: &str = "
//!use frame_wind
//!use frame_wind_resolve
@group(0) @binding(0) var<uniform> row: WindRow;
@group(0) @binding(1) var<uniform> frame: WindFrame;
@group(0) @binding(2) var<storage, read_write> places: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let wind = wind_frame(row, frame, frame.time);
    places[id.x] = vec4<f32>(wind_at(wind, places[id.x].xyz), 0.0);
}
";
    let device = &join.device;
    let shader =
        helio_core::shader::module_with(device, "blown", BLOWN, &[SNIPPET, RESOLVE_SNIPPET]);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |bytes: &[u8]| {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        join.queue.write_buffer(&buffer, 0, bytes);
        buffer
    };
    let bound = [
        buffer(bytemuck::bytes_of(&row)),
        buffer(bytemuck::bytes_of(&frame)),
        buffer(bytemuck::cast_slice(places)),
    ];
    let entries: Vec<_> = (0..)
        .zip(&bound)
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((places.len() as u32).div_ceil(64), 1, 1);
    }
    join.queue.submit([encoder.finish()]);
    let mut out = SceneBufferProjection::default();
    out.insert(
        BufferKey::of("blown"),
        BufferHandle {
            buffer: bound[2].clone(),
            epoch: 0,
            row_bytes: 16,
            content_generation: 0,
        },
    );
    join.read(&out, "blown")
}
