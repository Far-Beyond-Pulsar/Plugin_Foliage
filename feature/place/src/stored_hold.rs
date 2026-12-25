//! When the stored passes hold their lists: the cull's visible list, the
//! expansion's rows and the near rows are made for the most plants a view may
//! list, over a hundred MiB, and a level with no stored layer lists none.

/// Frames without a stored layer after which the lists are given back. A level
/// that streams its layers, or an editor hiding and showing them, makes no
/// list again within it.
pub(crate) const RELEASE_AFTER_FRAMES: u32 = 120;

/// Whether a pass holds its lists: from the first frame with a stored layer to
/// draw (`lists_layers`) until [`RELEASE_AFTER_FRAMES`] without one.
#[derive(Default)]
pub(crate) struct ListHold {
    /// Frames the lists are still held for.
    left: u32,
}

impl ListHold {
    /// This frame's answer.
    pub(crate) fn follow(&mut self, layers: bool) -> bool {
        self.left = if layers {
            RELEASE_AFTER_FRAMES
        } else {
            self.left.saturating_sub(1)
        };
        self.left > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_are_held_from_the_first_layer_until_a_while_after_the_last() {
        let mut hold = ListHold::default();
        assert!(
            !hold.follow(false),
            "a level without stored plants never holds them"
        );
        assert!(hold.follow(true), "the first layer's own frame has them");
        for _ in 1..RELEASE_AFTER_FRAMES {
            assert!(hold.follow(false), "a layer hidden for a moment");
        }
        assert!(!hold.follow(false));
        assert!(hold.follow(true));
    }
}
