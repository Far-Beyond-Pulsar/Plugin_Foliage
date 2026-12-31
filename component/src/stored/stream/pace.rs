//! When a volume gives its component what changed. A publish copies every record in, and the
//! renderer hashes them and draws cached shadows again, so changes are gathered: at once for a
//! cell somebody is waiting for, else [`PACE`] steps after the first change or as soon as nothing
//! is being read, and never two such within [`PACE`] steps.

use super::pool::SlotPool;

/// Steps between publishes nobody waits for.
pub(super) const PACE: u64 = 15;

#[derive(Default)]
pub(super) struct Pace {
    /// The step of the first change that has not been published.
    since: Option<u64>,
    /// The step of the last publish nobody waited for.
    unforced: Option<u64>,
    forced: bool,
    /// Slots given up since the last publish: it still names them.
    given_up: Vec<(u32, u32)>,
}

impl Pace {
    pub(super) fn changed(&mut self, step: u64) {
        self.since.get_or_insert(step);
    }

    /// Whether something has not been published.
    pub(super) fn pending(&self) -> bool {
        self.since.is_some()
    }

    /// Publish at this step.
    pub(super) fn force(&mut self) {
        self.forced = true;
    }

    pub(super) fn give_up(&mut self, start: u32, len: u32) {
        self.given_up.push((start, len));
    }

    /// Drops the slots given up: the pool was cleared.
    pub(super) fn forget_given_up(&mut self) {
        self.given_up.clear();
    }

    /// Whether to publish at `step`; `idle` when nothing is being read.
    pub(super) fn is_due(&self, step: u64, idle: bool) -> bool {
        let Some(since) = self.since else {
            return self.forced;
        };
        let spaced = self.unforced.is_none_or(|last| step - last >= PACE);
        self.forced || (spaced && (idle || step - since >= PACE))
    }

    /// The component was given everything: the slots given up cool from now.
    pub(super) fn published(&mut self, step: u64, pool: &mut SlotPool) {
        if !self.forced {
            self.unforced = Some(step);
        }
        (self.since, self.forced) = (None, false);
        for (start, len) in self.given_up.drain(..) {
            pool.release(start, len, step);
        }
    }
}
