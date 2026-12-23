//! Stored foliage: plants kept one by one (trees, bushes, rocks), packed 16
//! bytes each, grouped in cells, and saved as one binary file beside a level.
//!
//! A level object per tree costs a SceneDB entity, a transform row and a
//! component each, and a load that grows with the count. A stored layer is a
//! list: 4 million trees are about 64 MB, with no per-tree entity. The GPU
//! reads the records directly ([`crate::STORED_SNIPPET`] decodes one) and culls
//! cells first, then instances.
//!
//! Grass and other ground cover are not stored: they are placed on the GPU
//! around the camera (`helio-pass-foliage-place`).
//!
//! # File layout
//!
//! Little endian, in order: the header ([`HEADER_BYTES`]), the type table,
//! zero padding to a multiple of 16, the cell table ([`STORED_CELL_BYTES`]
//! each), the instance records (16 bytes each, so a reader can hand them to
//! the GPU as they are), and an FNV-1a 64 checksum of everything before it.
//! Instances of a cell are contiguous and sorted by type.
//!
//! # Versions
//!
//! A type table entry of version 1 is a mesh plant: mesh, materials, radius, height.
//! Version 2 ([`STORED_VERSION_KINDS`]) names the plant's kind and gives that kind's
//! parameters as a sized blob: kind id (text), blob length, blob. The one kind read
//! today is [`MESH_KIND`], whose blob is a version 1 entry, so a version 1 file reads
//! as mesh plants. An unknown kind refuses the file. Everything else is the same in
//! both, and [`StoredFoliage::encode`] still writes version 1.

use bytemuck::{Pod, Zeroable};

/// First eight bytes of a stored foliage file.
pub const STORED_MAGIC: [u8; 8] = *b"PULFOLI\0";
/// The file format this crate writes.
pub const STORED_VERSION: u32 = 1;
/// The newer format this crate also reads: a type table of plant kinds.
pub const STORED_VERSION_KINDS: u32 = 2;
/// The kind id of a mesh plant, the only kind a version 1 file holds.
pub const MESH_KIND: &str = "mesh";
/// Bytes before the type table.
pub const HEADER_BYTES: usize = 32;
/// Bytes of one cell in the file and on the GPU.
pub const STORED_CELL_BYTES: usize = 32;
/// Edge of a cell in metres, unless a writer picks another.
pub const DEFAULT_CELL_EDGE: f32 = 128.0;
/// The largest tilt a record keeps, in degrees, either way.
pub const MAX_TILT_DEGREES: f32 = 30.0;
/// Scale is kept in steps of `1 / SCALE_STEPS`, up to `65535 / SCALE_STEPS`.
pub const SCALE_STEPS: f32 = 2048.0;

/// One stored plant: where it stands in its cell, how it is turned and
/// scaled, and which type it is. 16 bytes; the same layout in WGSL
/// ([`crate::STORED_SNIPPET`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StoredInstance {
    /// East-west position: 0 is the cell's west edge, 65535 its east edge.
    pub x: u16,
    /// North-south position, as `x`.
    pub z: u16,
    /// Height: 0 is the cell's lowest plant ([`StoredCell::min_y`]), 65535
    /// its highest.
    pub y: u16,
    /// Turn about the vertical axis, in 65536ths of a turn.
    pub yaw: u16,
    /// Tilt about the x and z axes: -127..=127 spans `MAX_TILT_DEGREES` either way.
    pub tilt: [i8; 2],
    /// Uniform scale in `1 / SCALE_STEPS`.
    pub scale: u16,
    /// Index into the file's type table.
    pub kind: u16,
    /// Free bits for variation (a seed): shaders may use them, nothing reads them yet.
    pub variant: u16,
}

const _: () = assert!(std::mem::size_of::<StoredInstance>() == 16);
// SAFETY: plain integers, no padding (the size assert above), every bit pattern valid.
unsafe impl pulsar_scenedb::Pod for StoredInstance {}

/// A group of instances: a square of ground and what stands on it.
///
/// The cull tests the cell's box first and only then its instances.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct StoredCell {
    /// The cell's grid coordinate; it covers `coord * edge` to `(coord + 1) * edge`.
    pub coord: [i32; 2],
    /// Index of its first instance.
    pub first: u32,
    /// Its instance count.
    pub count: u32,
    /// Lowest instance base, metres (what [`StoredInstance::y`] counts from).
    pub min_y: f32,
    /// Highest instance base, metres.
    pub max_y: f32,
    /// Highest point of any plant: base plus its type's height times scale.
    pub top_y: f32,
    /// Edge of the cell in metres (the file's cell edge, repeated so a shader needs no side table).
    pub edge: f32,
}

const _: () = assert!(std::mem::size_of::<StoredCell>() == STORED_CELL_BYTES);
// SAFETY: plain integers and floats, explicit padding word, every bit pattern valid.
unsafe impl pulsar_scenedb::Pod for StoredCell {}

/// What a type of stored plant is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StoredType {
    /// The mesh asset, as the level names it.
    pub mesh: String,
    /// The material slot overrides as the level saved them (JSON); empty: the mesh's own.
    pub materials: String,
    /// Radius of a sphere around the plant at scale 1, from its base, metres.
    pub radius: f32,
    /// Height of the plant at scale 1, metres.
    pub height: f32,
}

/// A plant in world terms: what a writer takes and a reader gives back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedInstance {
    pub kind: u16,
    /// World position of the plant's base, metres.
    pub position: [f64; 3],
    /// Turn about the vertical axis, degrees.
    pub yaw_degrees: f32,
    /// Tilt about the x and z axes, degrees.
    pub tilt_degrees: [f32; 2],
    pub scale: f32,
    pub variant: u16,
}

/// A whole stored layer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StoredFoliage {
    pub cell_edge: f32,
    pub types: Vec<StoredType>,
    pub cells: Vec<StoredCell>,
    pub instances: Vec<StoredInstance>,
}

/// Why a file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoredError {
    NotStoredFoliage,
    Version(u32),
    Truncated,
    Checksum,
    /// A count or index that points outside the file.
    Corrupt(&'static str),
    /// A type of a plant kind this build does not know.
    Kind(String),
}

impl std::fmt::Display for StoredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotStoredFoliage => write!(f, "not a stored foliage file"),
            Self::Version(v) => write!(
                f,
                "stored foliage version {v} is not supported (this reads {STORED_VERSION} and {STORED_VERSION_KINDS})"
            ),
            Self::Truncated => write!(f, "the stored foliage file ends early"),
            Self::Checksum => write!(f, "the stored foliage file is damaged (checksum)"),
            Self::Corrupt(what) => write!(f, "the stored foliage file is damaged: {what}"),
            Self::Kind(kind) => write!(f, "the stored foliage file has plants of a kind this build does not know: '{kind}'"),
        }
    }
}

impl std::error::Error for StoredError {}

impl StoredFoliage {
    /// Groups `placed` into cells of `cell_edge` metres and packs them.
    ///
    /// Within a cell, instances are sorted by type, then by position, so the
    /// same input always gives the same file.
    pub fn build(
        cell_edge: f32,
        types: Vec<StoredType>,
        placed: impl IntoIterator<Item = PlacedInstance>,
    ) -> Self {
        assert!(cell_edge > 0.0, "a cell needs an edge");
        let mut placed: Vec<([i32; 2], PlacedInstance)> = placed
            .into_iter()
            .map(|p| {
                let cell = [
                    (p.position[0] / cell_edge as f64).floor() as i32,
                    (p.position[2] / cell_edge as f64).floor() as i32,
                ];
                (cell, p)
            })
            .collect();
        placed.sort_by(|(ca, a), (cb, b)| {
            (ca[1], ca[0], a.kind)
                .cmp(&(cb[1], cb[0], b.kind))
                .then(a.position[0].total_cmp(&b.position[0]))
                .then(a.position[2].total_cmp(&b.position[2]))
        });
        let mut out = Self {
            cell_edge,
            types,
            cells: Vec::new(),
            instances: Vec::with_capacity(placed.len()),
        };
        let mut start = 0;
        while start < placed.len() {
            let coord = placed[start].0;
            let end = start + placed[start..].iter().take_while(|(c, _)| *c == coord).count();
            let run = &placed[start..end];
            let min_y = run.iter().map(|(_, p)| p.position[1]).fold(f64::MAX, f64::min) as f32;
            let max_y = run.iter().map(|(_, p)| p.position[1]).fold(f64::MIN, f64::max) as f32;
            let top_y = run
                .iter()
                .map(|(_, p)| {
                    let height = out.types.get(p.kind as usize).map_or(0.0, |t| t.height);
                    p.position[1] as f32 + height * p.scale
                })
                .fold(f32::MIN, f32::max);
            let first = out.instances.len() as u32;
            for (_, p) in run {
                out.instances.push(pack(p, coord, cell_edge, min_y, max_y));
            }
            out.cells.push(StoredCell {
                coord,
                first,
                count: run.len() as u32,
                min_y,
                max_y,
                top_y,
                edge: cell_edge,
            });
            start = end;
        }
        out
    }

    /// The plant `index` of `cell` in world terms.
    pub fn placed(&self, cell: &StoredCell, index: u32) -> PlacedInstance {
        let record = &self.instances[(cell.first + index) as usize];
        unpack(record, cell, self.cell_edge)
    }

    /// Every plant, in file order.
    pub fn iter_placed(&self) -> impl Iterator<Item = PlacedInstance> + '_ {
        self.cells.iter().flat_map(move |cell| (0..cell.count).map(move |i| self.placed(cell, i)))
    }

    /// The file's bytes.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(
            HEADER_BYTES + self.cells.len() * STORED_CELL_BYTES + self.instances.len() * 16 + 64,
        );
        bytes.extend_from_slice(&STORED_MAGIC);
        bytes.extend_from_slice(&STORED_VERSION.to_le_bytes());
        bytes.extend_from_slice(&self.cell_edge.to_le_bytes());
        bytes.extend_from_slice(&(self.types.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(self.cells.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(self.instances.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        debug_assert_eq!(bytes.len(), HEADER_BYTES);
        for t in &self.types {
            for text in [&t.mesh, &t.materials] {
                bytes.extend_from_slice(&(text.len() as u32).to_le_bytes());
                bytes.extend_from_slice(text.as_bytes());
            }
            bytes.extend_from_slice(&t.radius.to_le_bytes());
            bytes.extend_from_slice(&t.height.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(16), 0);
        bytes.extend_from_slice(bytemuck::cast_slice(&self.cells));
        bytes.extend_from_slice(bytemuck::cast_slice(&self.instances));
        let sum = fnv1a(&bytes);
        bytes.extend_from_slice(&sum.to_le_bytes());
        bytes
    }

    /// Reads a file, refusing anything damaged.
    pub fn decode(bytes: &[u8]) -> Result<Self, StoredError> {
        if bytes.len() < HEADER_BYTES + 8 {
            return Err(if bytes.starts_with(&STORED_MAGIC) {
                StoredError::Truncated
            } else {
                StoredError::NotStoredFoliage
            });
        }
        if bytes[..8] != STORED_MAGIC {
            return Err(StoredError::NotStoredFoliage);
        }
        let mut at = Reader { bytes, at: 8 };
        let version = at.u32()?;
        if version != STORED_VERSION && version != STORED_VERSION_KINDS {
            return Err(StoredError::Version(version));
        }
        let cell_edge = f32::from_bits(at.u32()?);
        let type_count = at.u32()? as usize;
        let cell_count = at.u32()? as usize;
        let instance_count = at.u32()? as usize;
        at.u32()?;
        if !(cell_edge.is_finite() && cell_edge > 0.0) {
            return Err(StoredError::Corrupt("cell edge"));
        }
        let (body, sum) = bytes.split_at(bytes.len() - 8);
        if fnv1a(body).to_le_bytes() != sum {
            return Err(StoredError::Checksum);
        }
        let mut at = Reader { bytes: body, at: HEADER_BYTES };
        let mut types = Vec::with_capacity(type_count.min(4096));
        for _ in 0..type_count {
            types.push(if version == STORED_VERSION { at.mesh_type()? } else { at.kind_type()? });
        }
        at.at = at.at.next_multiple_of(16);
        let cells_end = at
            .at
            .checked_add(cell_count.checked_mul(STORED_CELL_BYTES).ok_or(StoredError::Truncated)?)
            .ok_or(StoredError::Truncated)?;
        let instances_end = cells_end
            .checked_add(instance_count.checked_mul(16).ok_or(StoredError::Truncated)?)
            .ok_or(StoredError::Truncated)?;
        if instances_end != body.len() {
            return Err(StoredError::Truncated);
        }
        let cells: Vec<StoredCell> = copy_pod(&body[at.at..cells_end]);
        let instances: Vec<StoredInstance> = copy_pod(&body[cells_end..instances_end]);
        let mut next = 0u32;
        for cell in &cells {
            if cell.first != next {
                return Err(StoredError::Corrupt("cells are not contiguous"));
            }
            next = cell.first.checked_add(cell.count).ok_or(StoredError::Corrupt("cell count"))?;
        }
        if next as usize != instances.len() {
            return Err(StoredError::Corrupt("cells do not cover the instances"));
        }
        if instances.iter().any(|i| i.kind as usize >= types.len()) {
            return Err(StoredError::Corrupt("an instance names a type the file lacks"));
        }
        Ok(Self { cell_edge, types, cells, instances })
    }
}

/// Copies `bytes` into a vector of `T` (the source may not be aligned).
fn copy_pod<T: Pod>(bytes: &[u8]) -> Vec<T> {
    let mut out = vec![T::zeroed(); bytes.len() / std::mem::size_of::<T>()];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(bytes);
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> Result<u32, StoredError> {
        let end = self.at.checked_add(4).ok_or(StoredError::Truncated)?;
        let word = self.bytes.get(self.at..end).ok_or(StoredError::Truncated)?;
        self.at = end;
        Ok(u32::from_le_bytes(word.try_into().expect("four bytes")))
    }

    /// A mesh plant's parameters.
    fn mesh_type(&mut self) -> Result<StoredType, StoredError> {
        let mesh = self.text()?;
        let materials = self.text()?;
        let radius = f32::from_bits(self.u32()?);
        let height = f32::from_bits(self.u32()?);
        Ok(StoredType { mesh, materials, radius, height })
    }

    /// A version 2 type: kind id, blob length, the kind's parameters.
    fn kind_type(&mut self) -> Result<StoredType, StoredError> {
        let kind = self.text()?;
        let len = self.u32()? as usize;
        let end = self.at.checked_add(len).ok_or(StoredError::Truncated)?;
        let blob = self.bytes.get(self.at..end).ok_or(StoredError::Truncated)?;
        self.at = end;
        if kind != MESH_KIND {
            return Err(StoredError::Kind(kind));
        }
        let mut params = Reader { bytes: blob, at: 0 };
        let mesh = params.mesh_type()?;
        if params.at != blob.len() {
            return Err(StoredError::Corrupt("mesh type parameters"));
        }
        Ok(mesh)
    }

    fn text(&mut self) -> Result<String, StoredError> {
        let len = self.u32()? as usize;
        let end = self.at.checked_add(len).ok_or(StoredError::Truncated)?;
        let text = self.bytes.get(self.at..end).ok_or(StoredError::Truncated)?;
        self.at = end;
        String::from_utf8(text.to_vec()).map_err(|_| StoredError::Corrupt("text is not UTF-8"))
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn quantize(value: f64, low: f64, high: f64) -> u16 {
    if high <= low {
        return 0;
    }
    (((value - low) / (high - low)).clamp(0.0, 1.0) * 65535.0).round() as u16
}

fn pack(p: &PlacedInstance, cell: [i32; 2], edge: f32, min_y: f32, max_y: f32) -> StoredInstance {
    let west = cell[0] as f64 * edge as f64;
    let north = cell[1] as f64 * edge as f64;
    let tilt = |degrees: f32| {
        (degrees / MAX_TILT_DEGREES * 127.0).round().clamp(-127.0, 127.0) as i8
    };
    StoredInstance {
        x: quantize(p.position[0], west, west + edge as f64),
        z: quantize(p.position[2], north, north + edge as f64),
        y: quantize(p.position[1], min_y as f64, max_y as f64),
        yaw: ((p.yaw_degrees / 360.0).rem_euclid(1.0) * 65536.0).round() as u32 as u16,
        tilt: [tilt(p.tilt_degrees[0]), tilt(p.tilt_degrees[1])],
        scale: (p.scale * SCALE_STEPS).round().clamp(0.0, 65535.0) as u16,
        kind: p.kind,
        variant: p.variant,
    }
}

/// The plant 
/// The plant `record` of `cell` in world terms: what a reader that holds the records and cells
/// (a layer component, not a whole [`StoredFoliage`]) takes one plant out with.
pub fn placed_instance(cell: &StoredCell, record: &StoredInstance, edge: f32) -> PlacedInstance {
    unpack(record, cell, edge)
}

fn unpack(record: &StoredInstance, cell: &StoredCell, edge: f32) -> PlacedInstance {
    let west = cell.coord[0] as f64 * edge as f64;
    let north = cell.coord[1] as f64 * edge as f64;
    let along = |q: u16, low: f64, span: f64| low + q as f64 / 65535.0 * span;
    PlacedInstance {
        kind: record.kind,
        position: [
            along(record.x, west, edge as f64),
            along(record.y, cell.min_y as f64, (cell.max_y - cell.min_y) as f64),
            along(record.z, north, edge as f64),
        ],
        yaw_degrees: record.yaw as f32 / 65536.0 * 360.0,
        tilt_degrees: [
            record.tilt[0] as f32 / 127.0 * MAX_TILT_DEGREES,
            record.tilt[1] as f32 / 127.0 * MAX_TILT_DEGREES,
        ],
        scale: record.scale as f32 / SCALE_STEPS,
        variant: record.variant,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(kind: u16, x: f64, y: f64, z: f64) -> PlacedInstance {
        PlacedInstance {
            kind,
            position: [x, y, z],
            yaw_degrees: 83.4,
            tilt_degrees: [1.2, -0.7],
            scale: 0.98,
            variant: 7,
        }
    }

    fn types() -> Vec<StoredType> {
        vec![
            StoredType { mesh: "assets/a.mesh".into(), materials: String::new(), radius: 6.0, height: 12.0 },
            StoredType { mesh: "assets/b.mesh".into(), materials: "{\"slots\":[]}".into(), radius: 2.0, height: 3.0 },
        ]
    }

    fn forest() -> StoredFoliage {
        let mut placed = Vec::new();
        for i in 0..500 {
            let f = i as f64;
            placed.push(tree((i % 2) as u16, (f * 7.31) % 700.0 - 350.0, (f * 0.37) % 40.0 - 5.0, (f * 3.77) % 900.0 - 450.0));
        }
        StoredFoliage::build(128.0, types(), placed)
    }

    #[test]
    fn a_file_reads_back_as_written() {
        let forest = forest();
        let read = StoredFoliage::decode(&forest.encode()).unwrap();
        assert_eq!(read, forest);
    }

    #[test]
    fn positions_come_back_within_a_few_millimetres() {
        let forest = forest();
        let mut want: Vec<[i64; 3]> = (0..500)
            .map(|i| {
                let f = i as f64;
                [((f * 7.31) % 700.0 - 350.0) as i64, 0, ((f * 3.77) % 900.0 - 450.0) as i64]
            })
            .collect();
        want.sort();
        for cell in &forest.cells {
            for i in 0..cell.count {
                let p = forest.placed(cell, i);
                let west = cell.coord[0] as f64 * 128.0;
                assert!(p.position[0] >= west - 1e-6 && p.position[0] <= west + 128.0 + 1e-6);
                assert!((p.yaw_degrees - 83.4).abs() < 0.01, "{}", p.yaw_degrees);
                assert!((p.tilt_degrees[0] - 1.2).abs() < 0.2);
                assert!((p.scale - 0.98).abs() < 1.0 / SCALE_STEPS);
            }
        }
        let first = &forest.cells[0];
        let again = forest.placed(first, 0);
        let repacked = StoredFoliage::build(128.0, types(), [again]);
        let moved = repacked.iter_placed().next().unwrap();
        for axis in 0..3 {
            assert!((moved.position[axis] - again.position[axis]).abs() < 0.005);
        }
    }

    #[test]
    fn a_cell_carries_its_edge() {
        assert!(forest().cells.iter().all(|c| c.edge == 128.0));
    }

    #[test]
    fn cells_hold_their_instances_and_cover_all() {
        let forest = forest();
        let total: u32 = forest.cells.iter().map(|c| c.count).sum();
        assert_eq!(total as usize, forest.instances.len());
        assert_eq!(forest.instances.len(), 500);
        for pair in forest.cells.windows(2) {
            assert_eq!(pair[1].first, pair[0].first + pair[0].count);
        }
        for cell in &forest.cells {
            let kinds: Vec<u16> = (0..cell.count).map(|i| forest.instances[(cell.first + i) as usize].kind).collect();
            assert!(kinds.windows(2).all(|k| k[0] <= k[1]), "sorted by type");
            assert!(cell.top_y >= cell.max_y);
        }
    }

    #[test]
    fn the_same_input_gives_the_same_file() {
        assert_eq!(forest().encode(), forest().encode());
    }

    #[test]
    fn records_start_on_sixteen_bytes() {
        let bytes = forest().encode();
        let cells = forest().cells.len();
        let records_at = bytes.len() - 8 - forest().instances.len() * 16;
        assert_eq!(records_at % 16, 0);
        assert_eq!((records_at - cells * STORED_CELL_BYTES) % 16, 0);
    }

    #[test]
    fn damage_is_refused() {
        let good = forest().encode();
        assert_eq!(StoredFoliage::decode(b"nope"), Err(StoredError::NotStoredFoliage));
        assert_eq!(StoredFoliage::decode(&good[..good.len() - 20]), Err(StoredError::Checksum));
        let mut flipped = good.clone();
        let middle = flipped.len() / 2;
        flipped[middle] ^= 0x40;
        assert_eq!(StoredFoliage::decode(&flipped), Err(StoredError::Checksum));
        let mut other = good.clone();
        other[8] = 9;
        assert_eq!(StoredFoliage::decode(&other), Err(StoredError::Version(9)));
        assert_eq!(StoredFoliage::decode(&good[..20]), Err(StoredError::Truncated));
    }

    #[test]
    fn an_empty_layer_is_a_valid_file() {
        let empty = StoredFoliage::build(128.0, types(), []);
        assert_eq!(StoredFoliage::decode(&empty.encode()).unwrap(), empty);
    }

    /// `forest` as a version 2 file whose types are of `kind`, with `extra` bytes after each
    /// mesh type's parameters.
    fn as_version_2(forest: &StoredFoliage, kind: &str, extra: &[u8]) -> Vec<u8> {
        fn text(out: &mut Vec<u8>, text: &str) {
            out.extend_from_slice(&(text.len() as u32).to_le_bytes());
            out.extend_from_slice(text.as_bytes());
        }
        let v1 = forest.encode();
        let mut bytes = v1[..HEADER_BYTES].to_vec();
        bytes[8..12].copy_from_slice(&STORED_VERSION_KINDS.to_le_bytes());
        for t in &forest.types {
            let mut params = Vec::new();
            text(&mut params, &t.mesh);
            text(&mut params, &t.materials);
            params.extend_from_slice(&t.radius.to_le_bytes());
            params.extend_from_slice(&t.height.to_le_bytes());
            params.extend_from_slice(extra);
            text(&mut bytes, kind);
            bytes.extend_from_slice(&(params.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&params);
        }
        bytes.resize(bytes.len().next_multiple_of(16), 0);
        bytes.extend_from_slice(bytemuck::cast_slice(&forest.cells));
        bytes.extend_from_slice(bytemuck::cast_slice(&forest.instances));
        let sum = fnv1a(&bytes);
        bytes.extend_from_slice(&sum.to_le_bytes());
        bytes
    }

    #[test]
    fn a_version_2_file_of_mesh_plants_reads_like_its_version_1() {
        let forest = forest();
        assert_eq!(StoredFoliage::decode(&as_version_2(&forest, MESH_KIND, &[])), Ok(forest));
    }

    #[test]
    fn a_version_2_file_of_an_unknown_kind_or_blob_is_refused() {
        let forest = forest();
        assert_eq!(
            StoredFoliage::decode(&as_version_2(&forest, "blades", &[])),
            Err(StoredError::Kind("blades".into()))
        );
        assert_eq!(
            StoredFoliage::decode(&as_version_2(&forest, MESH_KIND, &[0; 4])),
            Err(StoredError::Corrupt("mesh type parameters"))
        );
    }

    #[test]
    fn a_type_the_file_lacks_is_refused() {
        let mut forest = forest();
        forest.instances[3].kind = 9;
        assert_eq!(
            StoredFoliage::decode(&forest.encode()),
            Err(StoredError::Corrupt("an instance names a type the file lacks"))
        );
    }
}
