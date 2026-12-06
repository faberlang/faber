//! Bounded exploration of nested reduction publication and divergence decisions.
use super::{DivergenceMark, ReductionOutcome, finish_reduction_frame, frame_diverged_explicitly};
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Frame {
    cfg: u8,
    queue: u8,
    open: bool,
    alloc: u8,
    mark: Option<u8>,
}

impl Frame {
    /// The model tracks one allocation counter; the real fingerprint spans seven append-only
    /// surfaces, and any one of them growing past the mark has the same publication effect.
    fn mark(&self) -> Option<DivergenceMark> {
        self.mark.map(|at| DivergenceMark {
            temps: usize::from(at),
            blocks: usize::from(at),
            statements: usize::from(at),
            locals: usize::from(at),
            pending_limes: usize::from(at),
            pending_sort_directions: usize::from(at),
            pending_tensor_policies: usize::from(at),
        })
    }

    fn frozen(&self) -> DivergenceMark {
        DivergenceMark {
            temps: usize::from(self.alloc),
            blocks: usize::from(self.alloc),
            statements: usize::from(self.alloc),
            locals: usize::from(self.alloc),
            pending_limes: usize::from(self.alloc),
            pending_sort_directions: usize::from(self.alloc),
            pending_tensor_policies: usize::from(self.alloc),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Model {
    frames: Vec<Frame>,
    steps: u8,
}

#[test]
fn nested_reduction_publication_bfs() {
    let initial = Model { frames: vec![Frame { cfg: 0, queue: 0, open: true, alloc: 0, mark: None }], steps: 0 };
    let mut queue = VecDeque::from([initial.clone()]);
    let mut seen = BTreeSet::from([initial]);
    while let Some(state) = queue.pop_front() {
        if state.steps == 7 {
            continue;
        }
        let mut next = Vec::new();
        if state.frames.len() < 3 && state.frames.last().unwrap().open {
            let mut child = state.clone();
            child.frames.push(child.frames.last().unwrap().clone());
            next.push(child);
        }
        if state.frames.len() > 1 {
            for (value, error, closes, authored, drift) in [
                (true, false, false, false, 0),
                (true, false, false, true, 0),
                // A completed frame may publish a stale mark: Value wins, and the next
                // transaction clears its staged copy before lowering.
                (true, false, false, true, 1),
                (true, true, false, false, 0),
                (false, true, false, false, 0),
                (false, false, false, false, 0),
                // An authored outward exit seals the frontier; the drift variant allocates
                // after it, which must turn the divergence into a refused silent failure.
                (false, false, true, true, 0),
                (false, false, true, true, 1),
                (false, false, true, false, 0),
            ] {
                // Independent CFG and queue mutations must select the same frame, even when
                // only one changes; equal counters would hide a torn publication.
                for (cfg_delta, queue_delta) in [(1, 0), (0, 1), (1, 1)] {
                    let mut finished = state.clone();
                    let mut staged = finished.frames.pop().unwrap();
                    let outer = finished.frames.last_mut().unwrap();
                    staged.cfg += cfg_delta;
                    staged.queue += queue_delta;
                    if authored {
                        staged.mark = Some(staged.alloc);
                    }
                    staged.alloc += drift;
                    staged.open &= !closes;
                    let before = outer.clone();
                    let expected = staged.clone();
                    let was_open = before.open;
                    let closed = !staged.open;
                    let mark_model = staged.mark();
                    let frozen_model = staged.frozen();
                    let frozen = mark_model.as_ref() == Some(&frozen_model);
                    let diverged = frame_diverged_explicitly(mark_model.as_ref(), &frozen_model, was_open, closed);
                    assert_eq!(diverged, was_open && closed && frozen);
                    match finish_reduction_frame(staged, value, error, diverged) {
                        ReductionOutcome::Value(frame) => {
                            assert!(value && !error);
                            *outer = frame;
                            assert_eq!(*outer, expected);
                        }
                        ReductionOutcome::Diverged(frame) => {
                            // The mark may be inherited from an earlier authored exit in the
                            // same frame; publication only needs it frozen and the frontier
                            // closed. Production still refuses unless its outward CFG walk
                            // also finds the staged region complete.
                            assert!(!value && !error && was_open && closed && frozen);
                            *outer = frame;
                            assert_eq!(*outer, expected);
                        }
                        ReductionOutcome::Abort(frame) => {
                            assert!(
                                error || (!value && (!closed || !was_open || !frozen)),
                                "{value} {error} {authored} {drift} {was_open} {closed} {frozen}"
                            );
                            assert_eq!(frame, expected);
                            assert_eq!(*outer, before);
                        }
                    }
                    next.push(finished);
                }
            }
        }
        for mut successor in next {
            successor.steps += 1;
            if seen.insert(successor.clone()) {
                queue.push_back(successor);
            }
        }
    }
    assert!(seen.iter().any(|state| state.frames.len() == 3));
    assert!(seen.iter().any(|state| !state.frames[0].open));
    assert!(
        seen.iter()
            .any(|state| state.frames[0].cfg > state.frames[0].queue)
    );
    assert!(
        seen.iter()
            .any(|state| state.frames[0].queue > state.frames[0].cfg)
    );
    // The mark machine itself must be exercised: recorded exits, exits drifted past by later
    // allocation, and frozen marks that still match.
    assert!(
        seen.iter()
            .any(|state| state.frames.iter().any(|frame| frame.mark.is_some()))
    );
    assert!(seen.iter().any(|state| {
        state
            .frames
            .iter()
            .any(|frame| frame.mark.is_some_and(|mark| mark == frame.alloc))
    }));
    assert!(seen.iter().any(|state| {
        state
            .frames
            .iter()
            .any(|frame| frame.mark.is_some_and(|mark| mark != frame.alloc))
    }));
}
