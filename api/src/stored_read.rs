//! The parts of reading a `.foliage` file that every version shares, and the whole-file read of
//! the versions with one checksum at the end ([`crate::stored_file`]).

use bytemuck::Pod;

use crate::{
    StoredCell, StoredError, StoredFoliage, StoredForm, StoredInstance, StoredType, HEADER_BYTES,
    MESH_KIND, STORED_CELL_BYTES, STORED_VERSION, STORED_VERSION_FORMS,
};

/// A file of versions 1 to 3, whose magic and version the caller has checked.
pub(crate) fn decode_unsummed(bytes: &[u8]) -> Result<StoredFoliage, StoredError> {
    let mut at = Reader::new(bytes, 8);
    let version = at.u32()?;
    let cell_edge = f32::from_bits(at.u32()?);
    let type_count = at.u32()? as usize;
    let cell_count = at.u32()? as usize;
    let instance_count = at.u32()? as usize;
    if !(cell_edge.is_finite() && cell_edge > 0.0) {
        return Err(StoredError::Corrupt("cell edge"));
    }
    let (body, sum) = bytes.split_at(bytes.len() - 8);
    if fnv1a(body).to_le_bytes() != sum {
        return Err(StoredError::Checksum);
    }
    let mut at = Reader::new(body, HEADER_BYTES);
    let mut types = Vec::with_capacity(type_count.min(4096));
    for _ in 0..type_count {
        types.push(if version == STORED_VERSION {
            at.mesh_type()?
        } else {
            at.kind_type()?
        });
    }
    at.align();
    let sized = |count: usize, size: usize| count.checked_mul(size).ok_or(StoredError::Truncated);
    let cells: Vec<StoredCell> = copy_pod(at.bytes(sized(cell_count, STORED_CELL_BYTES)?)?);
    let instances: Vec<StoredInstance> = copy_pod(at.bytes(sized(instance_count, 16)?)?);
    if at.position() != body.len() {
        return Err(StoredError::Truncated);
    }
    let newest = if version == STORED_VERSION_FORMS {
        StoredForm::Free
    } else {
        StoredForm::Tilted
    };
    check_cells(&cells, instances.len() as u32, newest)?;
    check_kinds(&cells, &instances, types.len())?;
    Ok(StoredFoliage {
        cell_edge,
        types,
        cells,
        instances,
    })
}

/// The cells follow one another, cover `records` slots and use no form past `newest`.
pub(crate) fn check_cells(
    cells: &[StoredCell],
    records: u32,
    newest: StoredForm,
) -> Result<(), StoredError> {
    let mut next = 0u32;
    for cell in cells {
        if cell.form_bits() > newest as u32 {
            return Err(StoredError::Corrupt(
                "a cell's plants are of a form this version lacks",
            ));
        }
        if cell.first_slot() != next {
            return Err(StoredError::Corrupt("cells are not contiguous"));
        }
        next = cell.end_slot().ok_or(StoredError::Corrupt("cell count"))?;
    }
    if next != records {
        return Err(StoredError::Corrupt("cells do not cover the instances"));
    }
    Ok(())
}

pub(crate) fn check_kinds(
    cells: &[StoredCell],
    instances: &[StoredInstance],
    types: usize,
) -> Result<(), StoredError> {
    let mut records = cells.iter().flat_map(|cell| cell.records(instances));
    if records.any(|i| usize::from(i.kind) >= types) {
        return Err(StoredError::Corrupt(
            "an instance names a type the file lacks",
        ));
    }
    Ok(())
}

/// Copies `bytes` into a vector of `T` (the source may not be aligned).
pub(crate) fn copy_pod<T: Pod>(bytes: &[u8]) -> Vec<T> {
    let mut out = vec![T::zeroed(); bytes.len() / std::mem::size_of::<T>()];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(bytes);
    out
}

pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8], at: usize) -> Self {
        Self { bytes, at }
    }

    pub(crate) fn position(&self) -> usize {
        self.at
    }

    /// Skips the padding to a multiple of 16.
    pub(crate) fn align(&mut self) {
        self.at = self.at.next_multiple_of(16);
    }

    pub(crate) fn bytes(&mut self, count: usize) -> Result<&'a [u8], StoredError> {
        let end = self.at.checked_add(count).ok_or(StoredError::Truncated)?;
        let taken = self.bytes.get(self.at..end).ok_or(StoredError::Truncated)?;
        self.at = end;
        Ok(taken)
    }

    pub(crate) fn u32(&mut self) -> Result<u32, StoredError> {
        let word = self.bytes(4)?;
        word.try_into()
            .map(u32::from_le_bytes)
            .map_err(|_| StoredError::Truncated)
    }

    /// A mesh plant's parameters.
    fn mesh_type(&mut self) -> Result<StoredType, StoredError> {
        let mesh = self.text()?;
        let materials = self.text()?;
        let radius = f32::from_bits(self.u32()?);
        let height = f32::from_bits(self.u32()?);
        Ok(StoredType {
            mesh,
            materials,
            radius,
            height,
        })
    }

    /// A type of version 2 and later: kind id, blob length, the kind's parameters.
    pub(crate) fn kind_type(&mut self) -> Result<StoredType, StoredError> {
        let kind = self.text()?;
        let len = self.u32()? as usize;
        let blob = self.bytes(len)?;
        if kind != MESH_KIND {
            return Err(StoredError::Kind(kind));
        }
        let mut params = Reader::new(blob, 0);
        let mesh = params.mesh_type()?;
        if params.at != blob.len() {
            return Err(StoredError::Corrupt("mesh type parameters"));
        }
        Ok(mesh)
    }

    fn text(&mut self) -> Result<String, StoredError> {
        let len = self.u32()? as usize;
        let text = self.bytes(len)?;
        String::from_utf8(text.to_vec()).map_err(|_| StoredError::Corrupt("text is not UTF-8"))
    }
}
