//! The `.foliage` file: round trips, old versions and damage.

use crate::stored::tests::forest;
use crate::stored_file::write_text;
use crate::stored_read::fnv1a;
use crate::*;

/// `forest` as a file of an old version: `kind` names the types' kind from version 2 on, and
/// `extra` bytes follow each mesh type's parameters.
fn old_file(forest: &StoredFoliage, version: u32, kind: &str, extra: &[u8]) -> Vec<u8> {
    let mut bytes = STORED_MAGIC.to_vec();
    bytes.extend_from_slice(&version.to_le_bytes());
    bytes.extend_from_slice(&forest.cell_edge.to_le_bytes());
    let counts = [
        forest.types.len(),
        forest.cells.len(),
        forest.instances.len(),
        0,
    ];
    for count in counts {
        bytes.extend_from_slice(&(count as u32).to_le_bytes());
    }
    for t in &forest.types {
        let mut params = Vec::new();
        write_text(&mut params, &t.mesh);
        write_text(&mut params, &t.materials);
        params.extend_from_slice(&t.radius.to_le_bytes());
        params.extend_from_slice(&t.height.to_le_bytes());
        params.extend_from_slice(extra);
        if version != STORED_VERSION {
            write_text(&mut bytes, kind);
            bytes.extend_from_slice(&(params.len() as u32).to_le_bytes());
        }
        bytes.extend_from_slice(&params);
    }
    bytes.resize(bytes.len().next_multiple_of(16), 0);
    bytes.extend_from_slice(bytemuck::cast_slice(&forest.cells));
    bytes.extend_from_slice(bytemuck::cast_slice(&forest.instances));
    let sum = fnv1a(&bytes);
    bytes.extend_from_slice(&sum.to_le_bytes());
    bytes
}

fn head_of(file: &[u8]) -> StoredHead {
    match decode_head(file) {
        Ok(StoredHeadRead::Head(head)) => head,
        other => panic!("no head: {other:?}"),
    }
}

fn head_len(file: &[u8]) -> usize {
    u32::from_le_bytes(file[28..32].try_into().unwrap()) as usize
}

/// Writes `word` at `at` in the head and sums the head again, so only the checks can refuse it.
fn forge(file: &[u8], at: usize, word: u32) -> Vec<u8> {
    let mut file = file.to_vec();
    let end = head_len(&file) - 8;
    file[at..at + 4].copy_from_slice(&word.to_le_bytes());
    let sum = fnv1a(&file[..end]);
    file[end..end + 8].copy_from_slice(&sum.to_le_bytes());
    file
}

fn cell_bytes<'a>(file: &'a [u8], head: &StoredHead, index: usize) -> &'a [u8] {
    let range = head.cell_range(index).unwrap();
    &file[range.start as usize..range.end as usize]
}

#[test]
fn a_file_reads_back_as_written() {
    let forest = forest();
    let file = forest.encode();
    assert_eq!(file[8..12], STORED_VERSION_CELLS.to_le_bytes());
    assert_eq!(StoredFoliage::decode(&file), Ok(forest));
}

#[test]
fn the_same_input_gives_the_same_file() {
    assert_eq!(forest().encode(), forest().encode());
}

#[test]
fn an_empty_layer_is_a_valid_file() {
    let empty = StoredFoliage::build(128.0, forest().types, []);
    assert_eq!(StoredFoliage::decode(&empty.encode()), Ok(empty));
}

#[test]
fn the_head_alone_leads_to_every_cell() {
    let forest = forest();
    let file = forest.encode();
    let len = head_len(&file);
    assert_eq!(
        decode_head(&file[..4]),
        Ok(StoredHeadRead::Need(HEADER_BYTES))
    );
    assert_eq!(
        decode_head(&file[..HEADER_BYTES]),
        Ok(StoredHeadRead::Need(len))
    );
    let head = head_of(&file[..len]);
    assert_eq!(
        (len % 16, head.file_bytes()),
        (0, file.len() as u64),
        "records start on sixteen bytes"
    );
    assert_eq!((&head.types, &head.cells), (&forest.types, &forest.cells));
    for (index, cell) in forest.cells.iter().enumerate() {
        let records = head.decode_cell(index, cell_bytes(&file, &head, index));
        assert_eq!(records.as_deref(), Ok(cell.held(&forest.instances)));
    }
    assert_eq!(head.cell_range(forest.cells.len()), None);
}

#[test]
fn old_versions_load_equal_and_are_written_as_the_new_one() {
    let forest = forest();
    for version in STORED_VERSION..=STORED_VERSION_FORMS {
        let old = old_file(&forest, version, MESH_KIND, &[]);
        assert_eq!(decode_head(&old), Ok(StoredHeadRead::Whole));
        let read = StoredFoliage::decode(&old).unwrap();
        assert_eq!(read, forest);
        assert_eq!(read.encode(), forest.encode());
    }
}

#[test]
fn an_old_file_of_an_unknown_kind_or_blob_is_refused() {
    let forest = forest();
    let read = |kind: &str, extra: &[u8]| {
        StoredFoliage::decode(&old_file(&forest, STORED_VERSION_KINDS, kind, extra))
    };
    assert_eq!(read("blades", &[]), Err(StoredError::Kind("blades".into())));
    assert_eq!(
        read(MESH_KIND, &[0; 4]),
        Err(StoredError::Corrupt("mesh type parameters"))
    );
}

/// A file from before the forms, leaning plants included: each plant is posed by the old order.
#[test]
fn an_old_files_leaning_plants_read_as_they_were_written() {
    let mut forest = forest();
    for (i, record) in forest.instances.iter_mut().enumerate() {
        record.tilt = [(i % 255) as u8 as i8, (i * 7 % 255) as u8 as i8];
    }
    let read = StoredFoliage::decode(&old_file(&forest, STORED_VERSION, MESH_KIND, &[])).unwrap();
    assert_eq!(read, forest);
    for (record, placed) in read.instances.iter().zip(read.iter_placed()) {
        let tilt = record
            .tilt
            .map(|t| (f32::from(t) / 127.0 * 30.0).to_radians());
        let yaw = f32::from(record.yaw) / 65536.0 * std::f32::consts::TAU;
        let turn = glam::Quat::from_euler(glam::EulerRot::XYZ, tilt[0], yaw, tilt[1]);
        let want = glam::Mat3::from_quat(turn) * (f32::from(record.scale) / SCALE_STEPS);
        assert!(placed.matrix().abs_diff_eq(want, 1e-5));
    }
}

#[test]
fn an_old_version_with_a_newer_form_is_refused() {
    let mut forest = forest();
    forest.cells[0].first = StoredCell::pack_first(StoredForm::Slope, 0);
    let read = |version| StoredFoliage::decode(&old_file(&forest, version, MESH_KIND, &[]));
    assert!(read(STORED_VERSION_FORMS).is_ok());
    assert_eq!(
        read(STORED_VERSION_KINDS),
        Err(StoredError::Corrupt(
            "a cell's plants are of a form this version lacks"
        ))
    );
}

#[test]
fn a_type_the_file_lacks_is_refused() {
    let mut forest = forest();
    forest.instances[3].kind = 9;
    let want = Err(StoredError::Corrupt(
        "an instance names a type the file lacks",
    ));
    // The counts leave such a plant out, so the head refuses the new version first.
    assert_eq!(
        StoredFoliage::decode(&forest.encode()),
        Err(StoredError::Corrupt("type counts"))
    );
    let old = old_file(&forest, STORED_VERSION, MESH_KIND, &[]);
    assert_eq!(StoredFoliage::decode(&old), want);
}

#[test]
fn a_damaged_cell_is_named_and_the_others_still_read() {
    let forest = forest();
    let mut file = forest.encode();
    let head = head_of(&file);
    let bad = forest.cells.len() / 2;
    file[head.cell_range(bad).unwrap().start as usize + 3] ^= 0x40;
    let error = StoredError::Cell {
        index: bad,
        coord: forest.cells[bad].coord,
    };
    assert_eq!(StoredFoliage::decode(&file), Err(error.clone()));
    for index in 0..forest.cells.len() {
        let read = head.decode_cell(index, cell_bytes(&file, &head, index));
        if index == bad {
            assert_eq!(read, Err(error.clone()));
        } else {
            assert!(read.is_ok(), "cell {index}");
        }
    }
}

#[test]
fn a_damaged_head_is_refused() {
    let file = forest().encode();
    for at in 0..head_len(&file) {
        let mut flipped = file.clone();
        flipped[at] ^= 0x40;
        assert!(StoredFoliage::decode(&flipped).is_err(), "byte {at}");
        let read = decode_head(&flipped);
        assert!(!matches!(read, Ok(StoredHeadRead::Head(_))), "byte {at}");
    }
    let mut other = file.clone();
    other[8] = 9;
    assert_eq!(StoredFoliage::decode(&other), Err(StoredError::Version(9)));
    assert_eq!(decode_head(b"nope"), Err(StoredError::NotStoredFoliage));
    assert_eq!(
        StoredFoliage::decode(b"nope"),
        Err(StoredError::NotStoredFoliage)
    );
}

#[test]
fn a_truncated_or_longer_file_is_refused() {
    let file = forest().encode();
    let head = head_of(&file);
    for len in [20, HEADER_BYTES, head_len(&file), file.len() - 1] {
        assert_eq!(
            StoredFoliage::decode(&file[..len]),
            Err(StoredError::Truncated),
            "{len} bytes"
        );
    }
    let mut longer = file.clone();
    longer.push(0);
    assert_eq!(StoredFoliage::decode(&longer), Err(StoredError::Truncated));
    let bytes = cell_bytes(&file, &head, 0);
    assert_eq!(
        head.decode_cell(0, &bytes[..bytes.len() - 16]),
        Err(StoredError::Truncated)
    );
}

#[test]
fn the_head_counts_the_plants_of_each_type() {
    let forest = forest();
    let file = forest.encode();
    let head = head_of(&file);
    assert_eq!(head.kind_counts, [250, 250]);
    assert_eq!(
        StoredFoliage::decode_counted(&file).map(|(_, counts)| counts),
        Ok(head.kind_counts.clone())
    );
    // The counts end where the padding before the cell table begins.
    let types: usize = forest
        .types
        .iter()
        .map(|t| 28 + t.mesh.len() + t.materials.len())
        .sum();
    let at = HEADER_BYTES + types;
    let refused = Err(StoredError::Corrupt("type counts"));
    assert_eq!(decode_head(&forge(&file, at, 251)).map(|_| ()), refused);
    // The same total, shared out wrongly: only the whole read sees it.
    let swapped = forge(&forge(&file, at, 251), at + 4, 249);
    assert_eq!(StoredFoliage::decode(&swapped).map(|_| ()), refused);
}

#[test]
fn impossible_sizes_are_refused_before_room_is_made() {
    let file = forest().encode();
    let refused = Err(StoredError::Corrupt("impossible sizes"));
    // Type count, cell count, record count, head length.
    for (at, word) in [
        (16, u32::MAX),
        (20, u32::MAX),
        (24, u32::MAX),
        (28, u32::MAX - 15),
    ] {
        let mut forged = file[..HEADER_BYTES].to_vec();
        forged[at..at + 4].copy_from_slice(&word.to_le_bytes());
        assert_eq!(decode_head(&forged), refused, "field at {at}");
    }
}

#[test]
fn the_content_key_stands_for_every_plant() {
    let mut forest = forest();
    let before = forest.encode();
    forest.instances[0].variant ^= 1;
    let after = forest.encode();
    assert_eq!(before.len(), after.len());
    assert_ne!(stored_content_key(&before), stored_content_key(&after));
    let old = old_file(&forest, STORED_VERSION, MESH_KIND, &[]);
    let tail = u64::from_le_bytes(old[old.len() - 8..].try_into().unwrap());
    assert_eq!(
        stored_content_key(&old),
        Some(u128::from(tail) << 64 | old.len() as u128)
    );
    assert_eq!(stored_content_key(&[0; 7]), None);
}

#[test]
fn damaged_copies_of_a_foliage_file_never_crash_the_reader() {
    let valid = forest().encode();
    assert!(StoredFoliage::decode(&valid).is_ok());
    pulsar_fuzz::survives(&pulsar_fuzz::bytes(&valid, 500), |file| {
        let _ = decode_head(file);
        let _ = StoredFoliage::decode_counted(file);
        // The checksum refuses most damage before the fields are read: make it
        // right for the damaged bytes, so they are.
        if let Some(body) = file.len().checked_sub(8) {
            let mut sealed = file[..body].to_vec();
            sealed.extend_from_slice(&crate::stored_read::fnv1a(&sealed).to_le_bytes());
            let _ = StoredFoliage::decode_counted(&sealed);
        }
    });
}
