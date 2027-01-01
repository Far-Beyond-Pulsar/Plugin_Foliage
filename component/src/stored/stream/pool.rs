//! The plants of the cells that are in, as one array of slots: each cell's records lie in one
//! piece anywhere in it, and the cell table says where.
//!
//! A cell that comes or goes moves no other cell's records, so the upload (`#[gpu(patch)]`)
//! writes the blocks of the cells that came and nothing else. Slots that are given up are not
//! used again at once: frames that are still being drawn may read them.
//!
//! The array is kept twice: the one the component was given last, and the one before, which is
//! given again with only what was written since copied into it.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use helio_foliage_api::StoredInstance;

/// Steps before slots that were given up are used again: more than the frames in flight.
pub(super) const COOLING: u64 = 4;
/// The array grows in steps, since each growth uploads all of it.
const LEAST_SLOTS: u32 = 4096;

pub(super) struct SlotPool {
    /// The array that was published last.
    front: Arc<[StoredInstance]>,
    /// The one published before it, written again once nothing else holds it.
    spare: Option<Arc<[StoredInstance]>>,
    /// The runs in which `spare` is not as `front`.
    behind: Vec<(u32, u32)>,
    /// The records written since, by their first slot: one run a cell.
    written: BTreeMap<u32, Vec<StoredInstance>>,
    /// Slots the next publish has.
    len: u32,
    /// Free runs by their first slot, none touching the next.
    free: BTreeMap<u32, u32>,
    /// Runs given up, with the step they were given up in.
    cooling: VecDeque<(u64, u32, u32)>,
    limit: u32,
}

impl SlotPool {
    pub(super) fn new(limit: u32) -> Self {
        Self {
            front: Arc::from([]),
            spare: None,
            behind: Vec::new(),
            written: BTreeMap::new(),
            len: 0,
            free: BTreeMap::new(),
            cooling: VecDeque::new(),
            limit,
        }
    }

    /// True when `limit` is another than before.
    pub(super) fn set_limit(&mut self, limit: u32) -> bool {
        std::mem::replace(&mut self.limit, limit) != limit
    }

    /// The first of `len` slots in one piece, growing the array up to the limit for them.
    pub(super) fn alloc(&mut self, len: u32) -> Option<u32> {
        let fits = |(&start, &free): (&u32, &u32)| (free >= len).then_some((start, free));
        let found = self.free.iter().find_map(fits).or_else(|| self.grow(len));
        let (start, free) = found?;
        self.free.remove(&start);
        if free > len {
            self.free.insert(start + len, free - len);
        }
        Some(start)
    }

    /// Makes the free run at the end at least `len` long.
    fn grow(&mut self, len: u32) -> Option<(u32, u32)> {
        let end = self.len;
        let tail = self.free.iter().next_back();
        let start = tail
            .filter(|&(&start, &free)| start + free == end)
            .map_or(end, |(&start, _)| start);
        let needed = start.checked_add(len).filter(|&to| to <= self.limit)?;
        let stepped = needed.max(LEAST_SLOTS).checked_next_power_of_two();
        let grown = stepped.unwrap_or(needed).min(self.limit);
        self.len = grown;
        self.free.insert(start, grown - start);
        Some((start, grown - start))
    }

    pub(super) fn write(&mut self, start: u32, records: Vec<StoredInstance>) {
        self.written.insert(start, records);
    }

    /// The records of a run that was written.
    pub(super) fn read(&self, start: u32, len: u32) -> Vec<StoredInstance> {
        match self.written.get(&start) {
            Some(records) => records.clone(),
            None => self.front[start as usize..(start + len) as usize].to_vec(),
        }
    }

    /// All slots, the free ones too, as they are now. Costs what was written since the publish
    /// before last, unless the array grew or someone still holds that one: then all of it.
    pub(super) fn publish(&mut self) -> Arc<[StoredInstance]> {
        let len = self.len as usize;
        if self.written.is_empty() && self.front.len() == len {
            return Arc::clone(&self.front);
        }
        let front = &self.front;
        let spare = self.spare.take().filter(|spare| spare.len() == len);
        let mut next = match spare.filter(|spare| Arc::strong_count(spare) == 1) {
            Some(mut spare) => {
                let slots = Arc::make_mut(&mut spare);
                for &(start, len) in &self.behind {
                    let run = start as usize..(start + len) as usize;
                    slots[run.clone()].copy_from_slice(&front[run]);
                }
                spare
            }
            None => {
                let grown = std::iter::repeat_n(StoredInstance::default(), len - front.len());
                front.iter().copied().chain(grown).collect()
            }
        };
        let slots = Arc::make_mut(&mut next);
        self.behind.clear();
        for (start, records) in std::mem::take(&mut self.written) {
            let at = start as usize;
            slots[at..at + records.len()].copy_from_slice(&records);
            self.behind.push((start, records.len() as u32));
        }
        self.spare = Some(std::mem::replace(&mut self.front, next));
        Arc::clone(&self.front)
    }

    pub(super) fn release(&mut self, start: u32, len: u32, step: u64) {
        self.cooling.push_back((step, start, len));
    }

    /// Makes the runs that have cooled free.
    pub(super) fn reclaim(&mut self, step: u64) {
        while let Some(&(given, start, len)) = self.cooling.front()
            && step >= given + COOLING
        {
            self.cooling.pop_front();
            self.insert(start, len);
        }
    }

    fn insert(&mut self, mut start: u32, mut len: u32) {
        if let Some((&before, &free)) = self.free.range(..start).next_back()
            && before + free == start
        {
            self.free.remove(&before);
            (start, len) = (before, len + free);
        }
        if let Some(after) = self.free.remove(&(start + len)) {
            len += after;
        }
        self.free.insert(start, len);
    }

    /// Frees everything, for a caller that lays all of its cells out anew in one upload.
    pub(super) fn clear(&mut self) {
        self.cooling.clear();
        self.free.clear();
        self.written.clear();
        if self.len > 0 {
            self.free.insert(0, self.len);
        }
    }
}
