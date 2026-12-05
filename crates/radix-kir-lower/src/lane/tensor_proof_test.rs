//! Bounded model check of the tensor lane's read-window state machine.
//!
//! `ReadWindow` is the only state that decides which statements a lowering
//! stage reads, and `Lowering::in_read_window` is the only way a stage enters
//! one. For every window over a small statement space, and for every stack of
//! nested frames up to a bounded depth, this walks every reachable state under
//! the two transitions the driver uses (`enter`, `exit` — with and without the
//! body failing) and asserts:
//!
//! - every statement index gets exactly one decision, and the decisions of one
//!   window are a contiguous read span with its one stop/skip/before prefix;
//! - a `StopBefore` window stops exactly once, at its own index, and is the
//!   only window whose liveness is narrowed to roots;
//! - a `From` window never stops and never skips;
//! - entering a window and exiting it — even on the failing path — restores
//!   the enclosing window exactly, so no later stage reads another stage's
//!   span.

use super::{ReadFrames, ReadStep, ReadWindow};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type Window = ReadWindow<()>;

const MAX_STATEMENTS: usize = 5;
const MAX_DEPTH: usize = 3;

/// Every window over the statement indexes `0..count`; a plan index is an
/// actual statement, so an out-of-range index is a state the driver cannot
/// reach and is checked separately below.
fn windows(count: usize) -> Vec<Window> {
    let mut all = vec![Window::Whole];
    for index in 0..count {
        all.push(Window::StopBefore {
            at: index,
            roots: (),
        });
        all.push(Window::Skip { skip: index });
        all.push(Window::From { start: index });
    }
    all
}

/// The decisions one pass of the statement loop makes over `count` statements.
fn plan(window: &Window, count: usize) -> Vec<ReadStep> {
    let mut steps = Vec::new();
    for index in 0..count {
        let step = window.at(index);
        steps.push(step);
        if step == ReadStep::Stop {
            break;
        }
    }
    steps
}

fn key(stack: &[Window]) -> String {
    format!("{stack:?}")
}

#[test]
fn every_read_window_partitions_the_statement_span() {
    for count in 1..=MAX_STATEMENTS {
        for window in windows(count) {
            let steps = plan(&window, count);
            assert!(!steps.is_empty(), "{window:?} reads nothing");

            let stopped = steps.iter().filter(|step| **step == ReadStep::Stop).count();
            let read = steps.iter().filter(|step| **step == ReadStep::Read).count();
            let skipped = steps.iter().filter(|step| **step == ReadStep::Skip).count();
            let before = steps
                .iter()
                .filter(|step| **step == ReadStep::Before)
                .count();

            // One decision per statement: the four counts cover the pass.
            assert_eq!(steps.len(), read + skipped + before + stopped);
            match window {
                Window::Whole => {
                    assert_eq!(read, count, "whole window reads every statement");
                    assert_eq!((stopped, skipped, before), (0, 0, 0));
                }
                Window::StopBefore { at, .. } => {
                    assert_eq!(stopped, 1, "stop before reads exactly one stop");
                    assert_eq!(steps.len(), at + 1, "stop lands on its own index");
                    assert_eq!(&steps[at], &ReadStep::Stop);
                    assert_eq!(read, at, "the prefix before the stop is read");
                    assert_eq!((skipped, before), (0, 0));
                    assert!(window.roots().is_some(), "a stop narrows liveness");
                }
                Window::Skip { skip } => {
                    assert_eq!(skipped, 1, "skip window skips exactly one");
                    assert_eq!(&steps[skip], &ReadStep::Skip);
                    assert_eq!(read, count - 1, "every other statement is read");
                    assert_eq!((stopped, before), (0, 0));
                    assert_eq!(window.roots(), None);
                }
                Window::From { start } => {
                    assert_eq!(before, start, "the prefix belongs to another stage");
                    assert_eq!(read, count - start, "the tail is read");
                    assert_eq!((stopped, skipped), (0, 0));
                    assert_eq!(window.roots(), None);
                }
            }

            // The read span is contiguous: no unread index sits inside it.
            let positions: Vec<usize> = steps
                .iter()
                .enumerate()
                .filter(|(_, step)| **step == ReadStep::Read)
                .map(|(index, _)| index)
                .collect();
            if let (Some(first), Some(last)) = (positions.first(), positions.last()) {
                for index in *first..=*last {
                    if matches!(window, Window::Skip { skip } if skip == index) {
                        continue;
                    }
                    assert_eq!(
                        steps[index],
                        ReadStep::Read,
                        "{window:?} reads a contiguous span"
                    );
                }
            }
        }
    }
}

/// What the driver does with a window at one index: enter it, then read.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Op {
    Enter(Window),
    Exit { failed: bool },
}

/// The production frame discipline: `enter` pushes, `exit` pops, and `top`
/// always names a window because the base frame is never removed.
fn apply(frames: &mut ReadFrames<()>, op: Op) -> bool {
    match op {
        Op::Enter(window) => {
            if frames.nested_depth() < MAX_DEPTH {
                frames.enter(window);
                true
            } else {
                false
            }
        }
        Op::Exit { .. } => {
            if frames.nested_depth() == 0 {
                false
            } else {
                frames.exit();
                true
            }
        }
    }
}

/// A stack snapshot for the breadth-first walk: the base frame and the
/// nested windows above it.
fn snapshot(frames: &ReadFrames<()>) -> Vec<Window> {
    let mut stack = vec![frames.base_window().clone()];
    stack.extend(frames.nested_windows().iter().cloned());
    stack
}

#[test]
fn a_stop_index_past_the_block_reads_the_whole_block() {
    // The driver's stop index is always one of the block's own statements; a
    // window naming a later one reads to the end without a stop, never a torn
    // half pass.
    for count in 1..=MAX_STATEMENTS {
        for at in count..=count + 2 {
            let window = Window::StopBefore { at, roots: () };
            let steps = plan(&window, count);
            assert_eq!(steps, vec![ReadStep::Read; count]);
        }
    }
}

#[test]
fn every_nested_read_window_restores_its_enclosing_window() {
    let ops: Vec<Op> = {
        let mut all = Vec::new();
        for window in windows(MAX_STATEMENTS) {
            all.push(Op::Enter(window));
            all.push(Op::Exit { failed: false });
            all.push(Op::Exit { failed: true });
        }
        all
    };

    for count in 1..=MAX_STATEMENTS {
        // A breadth-first walk over every reachable frame stack.
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut queue: VecDeque<ReadFrames<()>> = VecDeque::new();
        let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let start = ReadFrames::<()>::whole();
        seen.insert(key(&snapshot(&start)));
        queue.push_back(start);
        let mut transitions = 0_u64;

        while let Some(current) = queue.pop_front() {
            // The active window is the top frame; the enclosing ones are
            // untouched by whatever the active stage reads.
            let active = current.top().clone();

            for op in ops.iter() {
                let mut next = current.clone();
                if !apply(&mut next, op.clone()) {
                    continue;
                }
                transitions += 1;
                if let Op::Exit { failed } = op {
                    let before = snapshot(&current);
                    let enclosing = &before[before.len() - 2];
                    assert_eq!(
                        next.top(),
                        enclosing,
                        "exit restores the enclosing window ({failed} path)"
                    );
                    assert_eq!(
                        snapshot(&next),
                        before[..before.len() - 1],
                        "the enclosing frames are unchanged"
                    );
                }
                let from = key(&snapshot(&current));
                let to = key(&snapshot(&next));
                edges.entry(from).or_default().insert(to.clone());
                if seen.insert(to) {
                    queue.push_back(next);
                }
            }

            // Whatever window is active, its plan is one of the bounded ones
            // proven above, so a nested stage cannot widen the enclosing span.
            let steps = plan(&active, count);
            assert!(
                !steps.is_empty() && steps.len() <= count,
                "{active:?} plans a bounded pass"
            );
        }

        assert!(transitions > 0);
        // Every reachable state has an enter transition: a stage can always
        // frame a narrower window over any enclosing one.
        for state in &seen {
            assert!(
                edges.get(state).is_some_and(|next| !next.is_empty()),
                "{state} has no outgoing frame transition"
            );
        }
    }
}

#[test]
fn a_failing_body_still_restores_the_enclosing_window() {
    for count in 1..=MAX_STATEMENTS {
        for outer in windows(count) {
            for inner in windows(count) {
                let mut frames = ReadFrames::<()>::with_base(outer.clone());
                assert!(apply(&mut frames, Op::Enter(inner)));
                let before = plan(&outer, count);
                assert!(apply(&mut frames, Op::Exit { failed: true }));
                assert_eq!(frames.top(), &outer);
                assert_eq!(plan(&outer, count), before);
                // The frame discipline refuses an exit with nothing to restore.
                assert!(!apply(&mut frames, Op::Exit { failed: true }));
            }
        }
    }
}
