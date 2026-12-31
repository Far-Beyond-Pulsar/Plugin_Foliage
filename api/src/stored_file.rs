//! The `.foliage` file of a stored layer: written whole, read whole or a cell at a time.
//!
//! # File layout
//!
//! Little endian, in order:
//!
//! ```text
//! header   PULFOLI\0, version, cell edge, type count, cell count, record count, head length
//! types    per type: kind id, blob length, the kind's parameters
//! counts   plants of each type, a u32 each
//! padding  zeros to a multiple of 16
//! cells    the cell table, STORED_CELL_BYTES each
//! sums     the FNV-1a 64 of each cell's records, a u64 each
//! padding  zeros, so that the head ends on a multiple of 16
//! sum      the FNV-1a 64 of all of the head before it
//! records  16 bytes each, the cells' one after another
//! ```
//!
//! Everything before the records is the head. It says where each cell's records are
//! ([`StoredHead::cell_range`]) and holds their checksum, so a reader takes the head first
//! ([`decode_head`]) and then any cell by itself ([`StoredHead::decode_cell`]). Instances of a
//! cell are contiguous and sorted by type.
//!
//! # Versions
//!
//! Version 4 ([`STORED_VERSION_CELLS`]) is the one written. Versions 1 to 3 have one checksum
//! over the whole file, at its end, and are read whole. Their head is the first six fields, a zero
//! word, the types, padding and the cell table. A type of version 1 is a mesh plant: mesh,
//! materials, radius, height. Version 2 ([`STORED_VERSION_KINDS`]) names the plant's kind and
//! gives that kind's parameters as a sized blob, as version 4 does. Version 3
//! ([`STORED_VERSION_FORMS`]) is version 2 whose cells may hold plants of another
//! [`StoredForm`] than the old one. The one kind read today is [`MESH_KIND`], whose blob is a
//! version 1 entry. An unknown kind refuses the file.

use std::ops::Range;

use crate::stored_read::{check_cells, check_kinds, copy_pod, decode_unsummed, fnv1a, Reader};
use crate::{StoredCell, StoredFoliage, StoredForm, StoredInstance, StoredType, STORED_CELL_BYTES};

/// First eight bytes of a stored foliage file.
pub const STORED_MAGIC: [u8; 8] = *b"PULFOLI\0";
/// The oldest format: mesh plants that all stand upright.
pub const STORED_VERSION: u32 = 1;
/// The old format with a type table of plant kinds.
pub const STORED_VERSION_KINDS: u32 = 2;
/// The old format of a layer with plants of other forms.
pub const STORED_VERSION_FORMS: u32 = 3;
/// The format written: a checksum for the head and one for each cell.
pub const STORED_VERSION_CELLS: u32 = 4;
/// The kind id of a mesh plant, the only kind a version 1 file holds.
pub const MESH_KIND: &str = "mesh";
/// Bytes before the type table.
pub const HEADER_BYTES: usize = 32;

/// No head is longer; a file that says so is damaged.
const LARGEST_HEAD: usize = 64 << 20;
/// A record names its type in 16 bits.
const MOST_TYPES: usize = 1 << 16;
/// A cell's first slot has 30 bits.
const MOST_RECORDS: u32 = (1 << 30) - 1;
/// The fewest bytes a type takes in the head: its entry with empty names, and its count.
const LEAST_TYPE_BYTES: u64 = 32;
/// The bytes a cell takes in the head: its row and its checksum.
const CELL_HEAD_BYTES: u64 = STORED_CELL_BYTES as u64 + 8;
const RECORD_BYTES: u64 = std::mem::size_of::<StoredInstance>() as u64;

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
    /// The records of one cell are damaged; the head and the other cells may be sound.
    Cell {
        index: usize,
        coord: [i32; 2],
    },
}

impl std::fmt::Display for StoredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotStoredFoliage => write!(f, "not a stored foliage file"),
            Self::Version(v) => write!(
                f,
                "stored foliage version {v} is not supported (this reads {STORED_VERSION} to {STORED_VERSION_CELLS})"
            ),
            Self::Truncated => write!(f, "the stored foliage file ends early"),
            Self::Checksum => write!(f, "the stored foliage file is damaged (checksum)"),
            Self::Corrupt(what) => write!(f, "the stored foliage file is damaged: {what}"),
            Self::Kind(kind) => write!(f, "the stored foliage file has plants of a kind this build does not know: '{kind}'"),
            Self::Cell { index, coord: [x, z] } => write!(
                f,
                "the stored foliage file is damaged: the plants of cell {index} (at {x}, {z}) fail their checksum"
            ),
        }
    }
}

impl std::error::Error for StoredError {}

/// What a file says before its records.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredHead {
    pub cell_edge: f32,
    pub types: Vec<StoredType>,
    /// Plants of each type, in the types' order.
    pub kind_counts: Vec<u32>,
    pub cells: Vec<StoredCell>,
    /// Record slots of all cells together.
    pub record_count: u32,
    sums: Vec<u64>,
    head_bytes: usize,
    /// The head's own checksum.
    sum: u64,
}

/// What [`decode_head`] made of a file's first bytes.
#[derive(Clone, Debug, PartialEq)]
pub enum StoredHeadRead {
    /// Give it at least this many of the file's first bytes.
    Need(usize),
    /// A file of an old version has no head to verify on its own: read it whole
    /// ([`StoredFoliage::decode`]).
    Whole,
    Head(StoredHead),
}

/// Reads the head from `first`, the start of a file, which may hold more than the head.
pub fn decode_head(first: &[u8]) -> Result<StoredHeadRead, StoredError> {
    let magic = first.len().min(STORED_MAGIC.len());
    if first[..magic] != STORED_MAGIC[..magic] {
        return Err(StoredError::NotStoredFoliage);
    }
    if first.len() < HEADER_BYTES {
        return Ok(StoredHeadRead::Need(HEADER_BYTES));
    }
    let mut at = Reader::new(first, STORED_MAGIC.len());
    let version = at.u32()?;
    if (STORED_VERSION..=STORED_VERSION_FORMS).contains(&version) {
        return Ok(StoredHeadRead::Whole);
    }
    if version != STORED_VERSION_CELLS {
        return Err(StoredError::Version(version));
    }
    let cell_edge = f32::from_bits(at.u32()?);
    let type_count = at.u32()? as usize;
    let cell_count = at.u32()? as usize;
    let record_count = at.u32()?;
    let head_bytes = at.u32()? as usize;
    if !(cell_edge.is_finite() && cell_edge > 0.0) {
        return Err(StoredError::Corrupt("cell edge"));
    }
    // Before any room is made: the counts must be possible and fit in the head.
    let least = HEADER_BYTES as u64
        + type_count as u64 * LEAST_TYPE_BYTES
        + cell_count as u64 * CELL_HEAD_BYTES
        + 8;
    if type_count > MOST_TYPES
        || record_count > MOST_RECORDS
        || head_bytes > LARGEST_HEAD
        || !head_bytes.is_multiple_of(16)
        || least > head_bytes as u64
    {
        return Err(StoredError::Corrupt("impossible sizes"));
    }
    let Some(head) = first.get(..head_bytes) else {
        return Ok(StoredHeadRead::Need(head_bytes));
    };
    let (body, sum) = head.split_at(head_bytes - 8);
    if fnv1a(body).to_le_bytes() != sum {
        return Err(StoredError::Checksum);
    }
    let mut at = Reader::new(body, HEADER_BYTES);
    let types = (0..type_count)
        .map(|_| at.kind_type())
        .collect::<Result<Vec<_>, _>>()?;
    let kind_counts = (0..type_count)
        .map(|_| at.u32())
        .collect::<Result<Vec<_>, _>>()?;
    at.align();
    let cells: Vec<StoredCell> = copy_pod(at.bytes(cell_count * STORED_CELL_BYTES)?);
    let sums: Vec<u64> = copy_pod(at.bytes(cell_count * 8)?);
    if (at.position() + 8).next_multiple_of(16) != head_bytes {
        return Err(StoredError::Corrupt("head length"));
    }
    check_cells(&cells, record_count, StoredForm::Free)?;
    let counted: u64 = kind_counts.iter().map(|&n| u64::from(n)).sum();
    if counted != cells.iter().map(|c| u64::from(c.count)).sum::<u64>() {
        return Err(StoredError::Corrupt("type counts"));
    }
    Ok(StoredHeadRead::Head(StoredHead {
        cell_edge,
        types,
        kind_counts,
        cells,
        record_count,
        sums,
        head_bytes,
        sum: fnv1a(body),
    }))
}

impl StoredHead {
    /// Where the records of cell `index` are in the file.
    pub fn cell_range(&self, index: usize) -> Option<Range<u64>> {
        let cell = self.cells.get(index)?;
        let at = |slot: u32| self.head_bytes as u64 + u64::from(slot) * RECORD_BYTES;
        Some(at(cell.first_slot())..at(cell.end_slot()?))
    }

    /// [`stored_content_key`] of the whole file, from the head alone.
    pub fn content_key(&self) -> u128 {
        u128::from(self.sum) << 64 | u128::from(self.file_bytes())
    }

    /// The length of the whole file.
    pub fn file_bytes(&self) -> u64 {
        self.head_bytes as u64 + u64::from(self.record_count) * RECORD_BYTES
    }

    /// The records of cell `index` from `bytes`, its [`Self::cell_range`] of the file, verified.
    /// The first one returned is the cell's first slot.
    pub fn decode_cell(
        &self,
        index: usize,
        bytes: &[u8],
    ) -> Result<Vec<StoredInstance>, StoredError> {
        let (Some(cell), Some(range), Some(sum)) = (
            self.cells.get(index),
            self.cell_range(index),
            self.sums.get(index),
        ) else {
            return Err(StoredError::Corrupt("no such cell"));
        };
        if bytes.len() as u64 != range.end - range.start {
            return Err(StoredError::Truncated);
        }
        if fnv1a(bytes) != *sum {
            return Err(StoredError::Cell {
                index,
                coord: cell.coord,
            });
        }
        let records: Vec<StoredInstance> = copy_pod(bytes);
        let alone = StoredCell {
            first: StoredCell::pack_first(cell.form(), 0),
            ..*cell
        };
        check_kinds(&[alone], &records, self.types.len())?;
        Ok(records)
    }
}

/// The content id of a stored file: the checksum that stands for all of its bytes, and its
/// length. `None` for bytes too short to hold one. It verifies nothing.
pub fn stored_content_key(file: &[u8]) -> Option<u128> {
    let mut at = Reader::new(file, STORED_MAGIC.len());
    let summed_cells = file.starts_with(&STORED_MAGIC) && at.u32() == Ok(STORED_VERSION_CELLS);
    // The head's checksum covers the cells' checksums; an old file's is at its end.
    let end = if summed_cells {
        Reader::new(file, HEADER_BYTES - 4).u32().ok()? as usize
    } else {
        file.len()
    };
    let sum = file.get(end.checked_sub(8)?..end)?;
    let sum = u64::from_le_bytes(sum.try_into().ok()?);
    Some(u128::from(sum) << 64 | file.len() as u128)
}

impl StoredFoliage {
    /// The file's bytes. The layer's cells must be packed one after another.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = self.encode_head();
        bytes.extend_from_slice(bytemuck::cast_slice(&self.instances));
        bytes
    }

    fn encode_head(&self) -> Vec<u8> {
        let mut bytes = STORED_MAGIC.to_vec();
        bytes.extend_from_slice(&STORED_VERSION_CELLS.to_le_bytes());
        bytes.extend_from_slice(&self.cell_edge.to_le_bytes());
        for count in [self.types.len(), self.cells.len(), self.instances.len(), 0] {
            bytes.extend_from_slice(&(count as u32).to_le_bytes());
        }
        debug_assert_eq!(bytes.len(), HEADER_BYTES);
        for t in &self.types {
            write_type(&mut bytes, t);
        }
        for count in self.kind_counts() {
            bytes.extend_from_slice(&count.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(16), 0);
        bytes.extend_from_slice(bytemuck::cast_slice(&self.cells));
        for cell in &self.cells {
            let sum = fnv1a(bytemuck::cast_slice(cell.held(&self.instances)));
            bytes.extend_from_slice(&sum.to_le_bytes());
        }
        let head_bytes = (bytes.len() + 8).next_multiple_of(16);
        bytes.resize(head_bytes - 8, 0);
        bytes[HEADER_BYTES - 4..HEADER_BYTES].copy_from_slice(&(head_bytes as u32).to_le_bytes());
        let sum = fnv1a(&bytes);
        bytes.extend_from_slice(&sum.to_le_bytes());
        bytes
    }

    /// Reads a whole file of any version, refusing anything damaged: one bad cell refuses all of
    /// it, so that a layer is never saved without the plants that could not be read.
    pub fn decode(bytes: &[u8]) -> Result<Self, StoredError> {
        Self::decode_counted(bytes).map(|(layer, _)| layer)
    }

    /// [`Self::decode`], with the plants of each type ([`Self::kind_counts`]), which a file of
    /// the written version holds and is checked against.
    pub fn decode_counted(bytes: &[u8]) -> Result<(Self, Vec<u32>), StoredError> {
        if bytes.len() < HEADER_BYTES + 8 {
            return Err(if bytes.starts_with(&STORED_MAGIC) {
                StoredError::Truncated
            } else {
                StoredError::NotStoredFoliage
            });
        }
        let head = match decode_head(bytes)? {
            StoredHeadRead::Head(head) => head,
            StoredHeadRead::Need(_) => return Err(StoredError::Truncated),
            StoredHeadRead::Whole => {
                let layer = decode_unsummed(bytes)?;
                let counts = layer.kind_counts();
                return Ok((layer, counts));
            }
        };
        if bytes.len() as u64 != head.file_bytes() {
            return Err(StoredError::Truncated);
        }
        let mut instances = Vec::with_capacity(head.record_count as usize);
        for index in 0..head.cells.len() {
            let range = head
                .cell_range(index)
                .and_then(|r| bytes.get(r.start as usize..r.end as usize))
                .ok_or(StoredError::Truncated)?;
            instances.extend(head.decode_cell(index, range)?);
        }
        let layer = Self {
            cell_edge: head.cell_edge,
            types: head.types,
            cells: head.cells,
            instances,
        };
        if layer.kind_counts() != head.kind_counts {
            return Err(StoredError::Corrupt("type counts"));
        }
        Ok((layer, head.kind_counts))
    }
}

/// One entry of the type table: kind id, blob length, the kind's parameters.
fn write_type(bytes: &mut Vec<u8>, t: &StoredType) {
    write_text(bytes, MESH_KIND);
    let blob = t.mesh.len() + t.materials.len() + 16;
    bytes.extend_from_slice(&(blob as u32).to_le_bytes());
    write_text(bytes, &t.mesh);
    write_text(bytes, &t.materials);
    bytes.extend_from_slice(&t.radius.to_le_bytes());
    bytes.extend_from_slice(&t.height.to_le_bytes());
}

pub(crate) fn write_text(bytes: &mut Vec<u8>, text: &str) {
    bytes.extend_from_slice(&(text.len() as u32).to_le_bytes());
    bytes.extend_from_slice(text.as_bytes());
}
