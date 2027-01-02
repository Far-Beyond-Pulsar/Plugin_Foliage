//! What was saved before the foliage volume: a version 1 plant file and a level naming
//! `StoredFoliageComponent` (both frozen in `fixtures/`, neither written by this code). The old
//! class name is not read: the level loads and keeps its records as they were. Renaming the
//! class by hand in the level makes them `FoliageVolume`s with the rows the stored layer had.

// The plugin as a game links it: its root, with every registration.

#![expect(clippy::disallowed_methods)]

use foliage_plugin as _;

use engine_backend::scene::RuntimeLevel;
use engine_backend::scene::attachments::{ComponentMeta, UnresolvedComponent};
use foliage_component::FoliageVolume;
use helio_foliage_api::{
    LAYER_VIRTUAL_GEOMETRY, StoredCell, StoredInstance, StoredTypeGeometry, StoredTypeGpu,
};

const FILE: &[u8] = include_bytes!("fixtures/v1_layer.foliage");
const LEVEL: &[u8] = include_bytes!("fixtures/v1_level.level");

/// The records of the fixture file.
fn instances() -> [StoredInstance; 3] {
    let plant = |x, z, y, yaw, tilt, scale, kind, variant| StoredInstance {
        x,
        z,
        y,
        yaw,
        tilt,
        scale,
        kind,
        variant,
    };
    [
        plant(0, 65535, 0, 16384, [5, -5], 2048, 0, 7),
        plant(32768, 32768, 65535, 0, [0, 0], 4096, 1, 0),
        plant(1, 2, 0, 65535, [-127, 127], 2048, 1, 65535),
    ]
}

/// The cells of the fixture file.
fn cells() -> [StoredCell; 2] {
    [
        StoredCell {
            coord: [-1, 0],
            first: 0,
            count: 2,
            min_y: 1.0,
            max_y: 3.0,
            top_y: 15.0,
            edge: 128.0,
        },
        StoredCell {
            coord: [2, 3],
            first: 2,
            count: 1,
            min_y: 5.0,
            max_y: 5.0,
            top_y: 7.0,
            edge: 128.0,
        },
    ]
}

#[test]
fn a_level_naming_the_old_class_loads_and_keeps_its_data() {
    let dir = std::env::temp_dir().join(format!("foliage_old_name_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let level_path = dir.join("old.level");
    std::fs::write(&level_path, LEVEL).unwrap();

    let level =
        RuntimeLevel::load_with_classes(&level_path, &pulsar_class::ClassRegistry::default())
            .expect("a level with an unknown component loads");
    let scene = level.scene();
    let store = scene.read();
    assert_eq!(store.world.query::<&FoliageVolume>().count(), 0);
    let mut kept: Vec<_> = store
        .world
        .query::<(&ComponentMeta, &UnresolvedComponent)>()
        .map(|(_, (meta, unresolved))| (meta.class_name.to_string(), unresolved.data.clone()))
        .collect();
    kept.sort_by_key(|(_, data)| data.get("virtual_geometry").is_some());
    let file = "assets/v1_layer.foliage";
    assert_eq!(
        kept,
        [
            (
                "StoredFoliageComponent".to_string(),
                serde_json::json!({ "file": file, "enabled": true })
            ),
            (
                "StoredFoliageComponent".to_string(),
                serde_json::json!({ "file": file, "enabled": true, "virtual_geometry": true })
            ),
        ]
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_version_1_level_and_file_load_as_a_volume_with_the_same_rows() {
    let project = std::env::temp_dir().join(format!("foliage_volume_v1_{}", std::process::id()));
    std::fs::create_dir_all(project.join("assets")).unwrap();
    std::fs::create_dir_all(project.join("scene")).unwrap();
    std::fs::write(project.join("assets/v1_layer.foliage"), FILE).unwrap();
    let level_path = project.join("scene/v1_level.level");
    // The class renamed by hand, as a user migrates a level.
    let migrated = std::str::from_utf8(LEVEL)
        .unwrap()
        .replace("StoredFoliageComponent", "FoliageVolume");
    std::fs::write(&level_path, migrated).unwrap();
    engine_state::EngineContext::new().set_global();
    engine_state::set_project_path(project.to_string_lossy().into_owned());

    let level =
        RuntimeLevel::load_with_classes(&level_path, &pulsar_class::ClassRegistry::default())
            .expect("the migrated level loads");
    let scene = level.scene();
    // The file is read on a worker and bound by the frames that follow.
    let start = std::time::Instant::now();
    while scene
        .read()
        .world
        .query::<&FoliageVolume>()
        .any(|(_, volume)| volume.key.0 == 0)
    {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(10),
            "the foliage file was not bound: loading it gives {:?}, the volumes' assets are {:?}",
            foliage_component::stored::load(
                &project.join("assets/v1_layer.foliage").to_string_lossy()
            )
            .map(|_| "a layer"),
            scene
                .read()
                .world
                .query::<&FoliageVolume>()
                .map(|(_, volume)| (volume.asset, scene.read().world.asset_state(volume.asset)))
                .collect::<Vec<_>>()
        );
        engine_backend::scene::pump_assets(&scene);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let store = scene.read();
    let mut volumes: Vec<_> = store.world.query::<&FoliageVolume>().collect();
    volumes.sort_by_key(|(_, volume)| volume.virtual_geometry);
    assert_eq!(volumes.len(), 2, "both records are volumes, in one level");

    // The key the GPU copy is interned under: the file's checksum and length.
    let checksum = u64::from_le_bytes(FILE[FILE.len() - 8..].try_into().unwrap());
    let key = u128::from(checksum) << 64 | FILE.len() as u128;
    let types = [
        ("assets/trees/pine.mesh", r#"{"slots":[]}"#, 6.0, 12.0),
        ("assets/plants/bush.mesh", "", 1.5, 2.0),
    ];
    let type_params = types.map(|(_, _, radius, height)| StoredTypeGpu {
        radius,
        height,
        draw_ends: 0,
        flags: 0,
        sway: 1.0,
        options: 0,
    });
    let type_geometry = types.map(|(mesh, materials, _, _)| {
        StoredTypeGeometry::new(helio_mesh_api::owned_geometry_key(mesh, materials))
    });

    for ((instance, volume), virtual_geometry) in volumes.into_iter().zip([false, true]) {
        // What a save writes is the record's class name.
        let meta = store
            .world
            .get::<ComponentMeta>(instance)
            .expect("an attached instance");
        assert_eq!(&*meta.class_name, "FoliageVolume");
        assert_eq!(volume.file, "assets/v1_layer.foliage");
        assert!(volume.enabled);
        assert_eq!(volume.virtual_geometry, virtual_geometry);
        // The GPU columns, row for row.
        assert_eq!(volume.key.0, key, "the file was read");
        assert_eq!(volume.instances[..], instances());
        assert_eq!(volume.cells[..], cells());
        assert_eq!(volume.type_params[..], type_params);
        assert_eq!(volume.type_geometry[..], type_geometry);
        assert_eq!(
            volume.layer_flags,
            vec![if virtual_geometry {
                LAYER_VIRTUAL_GEOMETRY
            } else {
                0
            }]
        );
        assert_eq!(volume.cell_edge, 128.0);
    }
    std::fs::remove_dir_all(&project).ok();
}
