//! Bounded exploration of nested reduction publication and divergence decisions.
use super::{ReductionOutcome, finish_reduction_frame};
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Frame {
    cfg: u8,
    queue: u8,
    open: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Model {
    frames: Vec<Frame>,
    steps: u8,
}

#[test]
fn nested_reduction_publication_bfs() {
    let initial = Model { frames: vec![Frame { cfg: 0, queue: 0, open: true }], steps: 0 };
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
            for (value, error, closes) in [
                (true, false, false),
                (true, true, false),
                (false, true, false),
                (false, false, false),
                (false, false, true),
            ] {
                // Independent CFG and queue mutations must select the same frame, even when
                // only one changes; equal counters would hide a torn publication.
                for (cfg_delta, queue_delta) in [(1, 0), (0, 1), (1, 1)] {
                    let mut finished = state.clone();
                    let mut staged = finished.frames.pop().unwrap();
                    let outer = finished.frames.last_mut().unwrap();
                    staged.cfg += cfg_delta;
                    staged.queue += queue_delta;
                    staged.open &= !closes;
                    let before = outer.clone();
                    let expected = staged.clone();
                    let is_open = staged.open;
                    match finish_reduction_frame(staged, value, error, before.open && !is_open) {
                        ReductionOutcome::Value(frame) => {
                            assert!(value && !error);
                            *outer = frame;
                            assert_eq!(*outer, expected);
                        }
                        ReductionOutcome::Diverged(frame) => {
                            assert!(!value && !error && before.open && !is_open);
                            *outer = frame;
                            assert_eq!(*outer, expected);
                        }
                        ReductionOutcome::Abort(frame) => {
                            assert!(error || (!value && (is_open || !before.open)));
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
}
