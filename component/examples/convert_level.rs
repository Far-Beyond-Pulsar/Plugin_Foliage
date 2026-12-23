//! Moves a level's plant objects into stored foliage layers, one file per category.
//!
//! `cargo run --release -p foliage_component --example convert_level -- <level> <out level> <out foliage prefix> [--rules <rules.json>]`
//!
//! Each non-empty category (trees, shrubs, ground cover by default, see
//! `foliage_component::stored_level::PlantRules`) is written to `<prefix>_<category>.foliage` and
//! gets one `FoliageVolume` object in the output level, naming its file relative to the
//! output project (the folder above the output level's folder), so the level is self-contained.
//! A rules file is JSON of the `PlantRules` shape; missing fields keep their defaults.
//! Plant sizes come from the glTF beside each mesh (`<mesh>.gltf`, else `<folder>.gltf`), when there
//! is one.

use foliage_component::stored_level::{PlantRules, RawLevel, add_layer, extract, gltf_size};
use std::path::{Path, PathBuf};

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let rules = match args.iter().position(|a| a == "--rules") {
        Some(at) => {
            let file = args.get(at + 1).expect("--rules needs a file").clone();
            args.drain(at..at + 2);
            serde_json::from_slice(&std::fs::read(&file).expect("read the rules"))
                .expect("the rules are JSON of the PlantRules shape")
        }
        None => PlantRules::default(),
    };
    let [level_path, out_level, prefix] = &args[..] else {
        eprintln!(
            "usage: convert_level <level> <out level> <out foliage prefix> [--rules <rules.json>]"
        );
        std::process::exit(2);
    };
    let level_path = PathBuf::from(level_path);
    // The project root: the folder holding `assets`, above the `scene` folder.
    let root = level_path
        .parent()
        .and_then(Path::parent)
        .unwrap_or(Path::new("."));
    // Read as text per object, not as a JSON value: a 4-million-plant level is 2 GB of text and ten times that as a value.
    let file = std::fs::File::open(&level_path).expect("open the level");
    let mut level: RawLevel =
        serde_json::from_reader(std::io::BufReader::with_capacity(1 << 20, file))
            .expect("the level is JSON");
    let size = |mesh: &str| {
        let mesh = root.join(mesh);
        gltf_size_of(&mesh.with_extension("gltf"))
            .or_else(|| {
                gltf_size_of(
                    &mesh
                        .parent()?
                        .join(mesh.parent()?.file_name()?)
                        .with_extension("gltf"),
                )
            })
            .unwrap_or_else(|| {
                eprintln!(
                    "no glTF size for {}: placeholder 8 m radius, 16 m height",
                    mesh.display()
                );
                (8.0, 16.0)
            })
    };
    let out = extract(&mut level, &rules, None, &size);
    // The files as the output project names them: relative to the folder above the output level's folder.
    let out_root = Path::new(out_level)
        .parent()
        .and_then(Path::parent)
        .unwrap_or(Path::new("."));
    let mut total_bytes = 0;
    for layer in &out.layers {
        let file = format!("{prefix}_{}.foliage", layer.category);
        let named = Path::new(&file)
            .strip_prefix(out_root)
            .unwrap_or(Path::new(&file))
            .to_string_lossy()
            .replace('\\', "/");
        add_layer(&mut level, &layer.category, &named);
        let bytes = layer.stored.encode();
        std::fs::write(&file, &bytes).expect("write the foliage file");
        total_bytes += bytes.len();
        println!(
            "layer {}: {} plants, {} types, {} cells (edge {} m), {} bytes -> {file}",
            layer.category,
            layer.moved,
            layer.stored.types.len(),
            layer.stored.cells.len(),
            layer.stored.cell_edge,
            bytes.len()
        );
        println!(
            "  {} of its plants hang, are stretched or mirrored (32 bytes each)",
            layer.stored.instances.len() - layer.stored.plants()
        );
    }
    let out_file = std::fs::File::create(out_level).expect("create the level");
    serde_json::to_writer(std::io::BufWriter::new(out_file), &level).expect("write the level");
    println!(
        "{} plants moved into {} layers, {total_bytes} bytes; level -> {out_level}",
        out.moved,
        out.layers.len()
    );
}

/// (radius, height) of the glTF's meshes ([`gltf_size`]).
fn gltf_size_of(path: &Path) -> Option<(f32, f32)> {
    gltf_size(&serde_json::from_slice(&std::fs::read(path).ok()?).ok()?)
}
