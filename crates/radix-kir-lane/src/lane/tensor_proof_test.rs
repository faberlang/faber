//! Bounded model checks of the tensor lane's pure lowering transitions.
//!
//! The walks below cover binding allocation, live projections, reduction
//! provenance, stage resources and resets, and transpose-tail entry.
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

use super::fixture_tests::elementwise_neg_fixture;
use super::{
    CollectionKernelPlan, LaneKernel, Lowering, MirOperand, MirTempId, ReadFrames, ReadStep,
    ReadWindow, Target, internal,
};
use radix_mir::MirValidationContext;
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

/// The production wrapper `Lowering::in_read_window` restores the enclosing
/// window on the body's success and on its failure, including when a failing
/// stage is nested inside a live one.
#[test]
fn the_production_read_window_wrapper_restores_on_ok_and_err() {
    let (function, signature, types) = elementwise_neg_fixture(4);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "production_read_window",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let mut lowering = Lowering::new(&kernel, &target, &CollectionKernelPlan::Elementwise).unwrap();
    assert_eq!(lowering.state.window.nested_depth(), 0);
    let restored = window_stack(&lowering.state.window);

    // A body that returns `Ok` leaves its window when it returns.
    let value = lowering.in_read_window(ReadWindow::From { start: 1 }, |this| {
        assert_eq!(this.state.window.top(), &ReadWindow::From { start: 1 });
        assert_eq!(this.state.window.nested_depth(), 1);
        Ok::<u32, crate::LowerError>(7)
    });
    assert_eq!(value.unwrap(), 7);
    assert_eq!(window_stack(&lowering.state.window), restored);

    // A body that returns `Err` leaves its window too.
    let error = lowering.in_read_window(ReadWindow::Skip { skip: 0 }, |this| {
        assert_eq!(this.state.window.top(), &ReadWindow::Skip { skip: 0 });
        Err::<u32, crate::LowerError>(internal("a refused statement"))
    });
    assert!(error.is_err());
    assert_eq!(window_stack(&lowering.state.window), restored);

    // Nesting: a refused inner stage leaves the enclosing stage's window
    // active, and both paths restore the frame stack the outer stage entered.
    lowering.in_read_window(ReadWindow::Whole, |this| {
        let outer = window_stack(&this.state.window);
        assert_eq!(this.state.window.nested_depth(), 1);

        let ok = this.in_read_window(ReadWindow::From { start: 2 }, |inner| {
            assert_eq!(inner.state.window.top(), &ReadWindow::From { start: 2 });
            Ok::<u32, crate::LowerError>(11)
        });
        assert_eq!(ok.unwrap(), 11);
        assert_eq!(window_stack(&this.state.window), outer);

        let failed = this.in_read_window(
            ReadWindow::StopBefore {
                at: 1,
                roots: MirOperand::Temp(MirTempId(0)),
            },
            |inner| {
                assert_eq!(inner.state.window.nested_depth(), 2);
                Err::<u32, crate::LowerError>(internal("a refused nested statement"))
            },
        );
        assert!(failed.is_err());
        assert_eq!(window_stack(&this.state.window), outer);
    });
    assert_eq!(window_stack(&lowering.state.window), restored);
    assert_eq!(lowering.state.window.nested_depth(), 0);
}

/// The base frame and the nested windows above it.
fn window_stack(frames: &ReadFrames<MirOperand>) -> Vec<ReadWindow<MirOperand>> {
    let mut stack = vec![frames.base_window().clone()];
    stack.extend(frames.nested_windows().iter().cloned());
    stack
}

/// Group entry resets both caches; lane changes preserve them, and leaving a
/// group (including a failed body) discards them before the next entry.
#[test]
fn elementwise_group_transitions_reset_caches_and_preserve_lanes() {
    use super::ElementwiseGroup;
    let initial = ElementwiseGroup::<u8>::Scalar;
    let mut queue = VecDeque::from([(initial.clone(), 0usize)]);
    let mut seen = BTreeSet::new();
    while let Some((state, depth)) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) || depth == 5 {
            continue;
        }
        for base in 0..2 {
            let entered = ElementwiseGroup::wide(base);
            assert_eq!(
                entered,
                ElementwiseGroup::Wide {
                    base,
                    lane: 0,
                    reads: BTreeMap::new(),
                    scalar_reads: BTreeSet::new(),
                }
            );
            queue.push_back((entered, depth + 1));
        }
        for lane in 0..4 {
            let mut next = state.clone();
            next.set_lane(lane);
            match (&state, &next) {
                (ElementwiseGroup::Scalar, ElementwiseGroup::Scalar) => {}
                (
                    ElementwiseGroup::Wide {
                        base,
                        reads,
                        scalar_reads,
                        ..
                    },
                    ElementwiseGroup::Wide {
                        base: b,
                        lane: l,
                        reads: r,
                        scalar_reads: s,
                    },
                ) => {
                    assert_eq!((base, reads, scalar_reads), (b, r, s));
                    assert_eq!(*l, lane);
                }
                (ElementwiseGroup::Scalar, ElementwiseGroup::Wide { .. })
                | (ElementwiseGroup::Wide { .. }, ElementwiseGroup::Scalar) => {
                    panic!("lane transition changed group mode")
                }
            }
            queue.push_back((next, depth + 1));
        }
        if let ElementwiseGroup::Wide { .. } = state {
            let mut cached = state.clone();
            cached.remember_wide("x".into(), 1);
            cached.remember_scalar("y".into());
            assert_eq!(cached.cached("x"), Some(&1));
            queue.push_back((cached, depth + 1));
        }
        let mut exited = state;
        exited.finish();
        assert_eq!(exited, initial);
        queue.push_back((exited, depth + 1));
    }
    assert!(seen.len() > 8);
}

/// Explore the production allocation and liveness transitions together.  Each
/// edge has an independent expected effect, including effect-only statements.
#[test]
fn binding_and_live_projection_bfs() {
    use super::LiveProjection;
    use super::state::allocate_bindings;
    let mut queue = VecDeque::from([(0u32, LiveProjection::<u8, u8>::new(), 0usize)]);
    let mut seen = BTreeSet::new();
    while let Some((next, live, depth)) = queue.pop_front() {
        if !seen.insert(format!("{next:?}:{live:?}")) || depth == 4 {
            continue;
        }
        assert!(live.used(None, None));
        for id in 0..2 {
            assert_eq!(live.used(Some(&id), None), live.keys.contains(&id));
            assert_eq!(
                live.used(Some(&id), Some(&id)),
                live.keys.contains(&id) || live.values.contains(&id)
            );
            let mut by_key = live.clone();
            by_key.read_key(id);
            assert!(by_key.used(Some(&id), None));
            queue.push_back((next, by_key, depth + 1));
            let mut by_value = live.clone();
            by_value.read_value(id);
            assert!(by_value.used(Some(&(1 - id)), Some(&id)));
            queue.push_back((next, by_value, depth + 1));
        }
        for count in 1..=2 {
            let (first, after) = allocate_bindings(next, count);
            assert_eq!(first, next);
            assert_eq!(after - first, count);
            queue.push_back((after, live.clone(), depth + 1));
        }
    }
    assert!(seen.len() > 20);
}

/// Stage commits are paired with the scratch they use, and preserve earlier
/// stages. Explore operand/tail ordering as well as repeated commits.
#[test]
fn reduction_stage_resources_bfs() {
    use super::state::ReductionStages;
    let start = ReductionStages::<u8, u8>::new();
    let mut queue = VecDeque::from([(start, 0usize)]);
    let mut seen = BTreeSet::new();
    while let Some((state, depth)) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) || depth == 4 {
            continue;
        }
        for id in 0..2 {
            let mut operand = state.clone();
            operand.add_operand(id, id);
            assert_eq!(operand.scratch.last(), Some(&id));
            assert_eq!(operand.prologue.last(), Some(&id));
            assert_eq!(&operand.prologue[..state.prologue.len()], &state.prologue);
            assert_eq!(operand.tail, state.tail);
            queue.push_back((operand, depth + 1));
            let mut tail = state.clone();
            tail.set_tail(id, id);
            assert_eq!(tail.scratch.last(), Some(&id));
            assert_eq!(tail.tail, Some(id));
            assert_eq!(tail.prologue, state.prologue);
            assert_eq!(&tail.scratch[..state.scratch.len()], &state.scratch);
            queue.push_back((tail, depth + 1));
        }
    }
    assert!(seen.len() > 20);
}

#[test]
fn reduction_and_transpose_plan_boundaries() {
    use super::{reduction_runtime, transpose_elements};
    for length in 0..=3 {
        for partials in 0..=3 {
            assert_eq!(
                reduction_runtime(length, partials, 3),
                if (length == 3) == (partials == 3) {
                    Some(length == 3)
                } else {
                    None
                }
            );
            for batch in 0..=3 {
                assert_eq!(
                    transpose_elements(length, partials, batch),
                    Some(length * partials * batch)
                );
            }
        }
    }
    assert_eq!(transpose_elements(u64::MAX, 2, 1), None);
    assert_eq!(transpose_elements(u64::MAX, 2, 0), Some(0));
}

#[test]
fn transpose_tail_transition_bfs() {
    use super::state::enter_transpose_tail;
    let mut queue = VecDeque::from([(
        BTreeMap::<u8, u8>::new(),
        0u8,
        ReadFrames::<()>::whole(),
        0usize,
    )]);
    let mut seen = BTreeSet::new();
    while let Some((slots, lane, window, depth)) = queue.pop_front() {
        if !seen.insert(format!("{slots:?}:{lane}:{:?}", snapshot(&window))) || depth == 3 {
            continue;
        }
        for dest in 0..2 {
            for value in 0..2 {
                let mut next_slots = slots.clone();
                let mut next_lane = lane;
                let mut next_window = window.clone();
                enter_transpose_tail(
                    &mut next_slots,
                    &mut next_lane,
                    &mut next_window,
                    dest,
                    value,
                    value,
                );
                assert_eq!(next_slots.get(&dest), Some(&value));
                for (key, old) in &slots {
                    if *key != dest {
                        assert_eq!(next_slots.get(key), Some(old));
                    }
                }
                assert_eq!(next_lane, value);
                assert_eq!(next_window.top(), &Window::Skip { skip: 0 });
                queue.push_back((next_slots, next_lane, next_window, depth + 1));
            }
        }
    }
    assert!(seen.len() > 5);
}

/// Copies through arbitrary aliases must neither invent provenance nor retain
/// a destination's old origin when the source is unknown.
#[test]
fn reduction_provenance_copy_bfs() {
    use super::{Key, SlotOrigin, copy_origin};
    let keys = [Key::Local(0), Key::Temp(0), Key::Temp(1)];
    let mut initial = BTreeMap::new();
    initial.insert(keys[0], SlotOrigin::Parameter(keys[0]));
    initial.insert(keys[1], SlotOrigin::OperationResult);
    let mut queue = VecDeque::from([(initial, 0usize)]);
    let mut seen = BTreeSet::new();
    while let Some((origins, depth)) = queue.pop_front() {
        if !seen.insert(format!("{origins:?}")) || depth == 4 {
            continue;
        }
        for source in keys {
            for destination in keys {
                let mut next = origins.clone();
                let expected = origins.get(&source).copied();
                copy_origin(&mut next, &source, destination);
                assert_eq!(next.get(&destination).copied(), expected);
                for key in keys {
                    if key != destination {
                        assert_eq!(next.get(&key), origins.get(&key));
                    }
                }
                queue.push_back((next, depth + 1));
            }
        }
    }
    assert!(seen.len() >= 10);
}

#[test]
fn reduction_scan_phase_bfs() {
    use super::ReductionProgress;
    let mut queue = VecDeque::from([(ReductionProgress::<u8, u8>::Before, 0usize)]);
    let mut seen = BTreeSet::new();
    while let Some((phase, depth)) = queue.pop_front() {
        if !seen.insert(format!("{phase:?}")) || depth == 4 {
            continue;
        }
        let tail = phase.clone().mark_tail();
        match phase.clone().finish() {
            None => {
                assert!(!phase.has_fold());
                assert_eq!(tail, phase);
                for index in 0..2 {
                    queue.push_back((ReductionProgress::begin(index, 1, 2), depth + 1));
                }
            }
            Some((index, operand, destination, _)) => {
                assert!(phase.has_fold());
                assert_eq!(
                    tail.clone().finish(),
                    Some((index, operand, destination, true))
                );
            }
        }
        queue.push_back((tail, depth + 1));
    }
    assert_eq!(seen.len(), 5);
}

#[test]
fn reduction_stage_reset_bfs() {
    use super::state::clear_reduction_stage;
    let initial = (
        BTreeMap::<u8, u8>::new(),
        BTreeMap::<u8, u8>::new(),
        Vec::<u8>::new(),
    );
    let mut queue = VecDeque::from([(initial.clone(), 0usize)]);
    let mut seen = BTreeSet::new();
    while let Some((state, depth)) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) || depth == 4 {
            continue;
        }
        let mut reset = state.clone();
        clear_reduction_stage(&mut reset.0, &mut reset.1, &mut reset.2);
        assert_eq!(reset, initial);
        queue.push_back((reset, depth + 1));
        for id in 0..2 {
            let mut slot = state.clone();
            slot.0.insert(id, id);
            queue.push_back((slot, depth + 1));
            let mut value = state.clone();
            value.1.insert(id, id);
            queue.push_back((value, depth + 1));
            let mut stmt = state.clone();
            stmt.2.push(id);
            queue.push_back((stmt, depth + 1));
        }
    }
    assert!(seen.len() > 20);
}

#[test]
fn projected_operand_marks_base_and_place_index_live() {
    use super::{
        Key, LiveProjection, MirLocalId, MirOperand, MirPlace, MirProjection, read_live_operand,
    };
    for proven in [false, true] {
        let mut place = MirPlace::local(MirLocalId(0));
        let index = MirOperand::Place(MirPlace::local(MirLocalId(1)));
        place.projections.push(if proven {
            MirProjection::ProvenIndex(index)
        } else {
            MirProjection::Index(index)
        });
        let mut live = LiveProjection::new();
        read_live_operand(&MirOperand::Place(place), &mut live);
        assert!(live.used(Some(&Key::Local(0)), None));
        assert!(live.used(Some(&Key::Local(1)), None));
        assert!(!live.used(Some(&Key::Local(2)), None));
    }
}

/// The same frame and commit boundary used by the lowering drivers, with
/// finite handles in place of KIR expressions. Failed edges inject failure at
/// each point after a mutation, including after an inner commit.
#[test]
fn coupled_tensor_frame_bfs() {
    use super::state::{
        TensorState, read_live_operand, read_window_root, reduction_runtime, transaction,
        transpose_elements,
    };
    use super::{Key, LiveProjection, MirLocalId, MirOperand, MirPlace, MirValueId};
    type Frame = TensorState<Key, MirValueId, u32, u32, u32, MirOperand, u32, u32>;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Action {
        Operand,
        ReductionTail,
        Transpose,
        ReadWindow,
        AxisFold,
    }
    let initial = Frame::new(0);
    let mut queue = VecDeque::from([(initial, 0usize)]);
    let mut seen = BTreeSet::new();
    let mut failures = 0;
    let mut successes = 0;
    while let Some((state, depth)) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) || depth == 4 {
            continue;
        }
        // Stages have an associated scratch, even after a tail replacement.
        assert!(
            state.stages.scratch.len()
                >= state.stages.prologue.len() + usize::from(state.stages.tail.is_some())
        );
        for stage in &state.stages.prologue {
            assert!(state.stages.scratch.contains(stage));
        }
        if let Some(tail) = state.stages.tail {
            assert!(state.stages.scratch.contains(&tail));
        }
        for operation in [
            Action::Operand,
            Action::ReductionTail,
            Action::Transpose,
            Action::ReadWindow,
            Action::AxisFold,
        ] {
            for fail_at in 0..=4 {
                let before = state.clone();
                let mut next = before.clone();
                let result = transaction(&mut next, |frame| -> Result<(), u8> {
                    if fail_at == 0 {
                        return Err(0);
                    }
                    let count = if operation == Action::AxisFold { 2 } else { 1 };
                    let first = frame.allocate(count);
                    frame.stmts.push(first);
                    if fail_at == 1 {
                        return Err(1);
                    }
                    match operation {
                        Action::Operand => {
                            // The nested operand stage is a real transaction: its
                            // commit must still be undone if the enclosing fold fails.
                            transaction(frame, |inner| -> Result<(), u8> {
                                inner.finish_operand(first, first);
                                Ok(())
                            })?;
                        }
                        Action::ReductionTail => {
                            assert_eq!(reduction_runtime(2, 2, 3), Some(false));
                            frame.finish_tail(first, first);
                        }
                        Action::Transpose => {
                            assert_eq!(transpose_elements(2, 2, 1), Some(4));
                            frame.transpose_tail(Key::Local(0), first, first);
                        }
                        Action::AxisFold => {
                            // Axis folds reserve adjacent input and result bindings.
                            assert_eq!(frame.next_var, first + 2);
                        }
                        Action::ReadWindow => {
                            let root = MirOperand::Place(MirPlace::local(MirLocalId(1)));
                            frame
                                .window
                                .set_base(super::ReadWindow::StopBefore { at: 1, roots: root });
                        }
                    }
                    if fail_at == 2 {
                        return Err(2);
                    }
                    // Liveness is derived from a production operand reader, not
                    // retained between stages. A transposed destination is live.
                    let mut live = LiveProjection::new();
                    let default_root = MirOperand::Place(MirPlace::local(MirLocalId(0)));
                    let narrowed = read_window_root(&frame.window, &mut live);
                    if !narrowed {
                        read_live_operand(&default_root, &mut live);
                    }
                    let expected = if narrowed { 1 } else { 0 };
                    assert!(live.used(Some(&Key::Local(expected)), None));
                    assert!(!live.used(Some(&Key::Local(1 - expected)), None));
                    if operation == Action::Transpose {
                        assert!(frame.slots.contains_key(&Key::Local(0)));
                        assert_eq!(frame.window.top(), &super::ReadWindow::Skip { skip: 0 });
                        assert_eq!(frame.lane, first);
                    }
                    if fail_at == 3 {
                        return Err(3);
                    }
                    Ok(())
                });
                if fail_at < 4 {
                    assert_eq!(result, Err(fail_at));
                    assert_eq!(next, before, "failed edge leaked coupled state");
                    failures += 1;
                } else {
                    assert_eq!(result, Ok(()));
                    assert_eq!(
                        next.next_var,
                        before.next_var + if operation == Action::AxisFold { 2 } else { 1 }
                    );
                    successes += 1;
                    queue.push_back((next, depth + 1));
                }
            }
        }
        // A handled inner failure rolls back only its own frame; the outer
        // transaction can still commit its prior allocation.
        let mut nested = state.clone();
        transaction(&mut nested, |outer| -> Result<(), ()> {
            let first = outer.allocate(1);
            let inner_result = transaction(outer, |inner| -> Result<(), ()> {
                inner.clear_stage();
                inner.finish_tail(first, first);
                inner.transpose_tail(Key::Local(0), first, first);
                Err(())
            });
            assert_eq!(inner_result, Err(()));
            Ok(())
        })
        .unwrap();
        let mut expected = state.clone();
        expected.allocate(1);
        assert_eq!(nested, expected);

        // Real geometry and reduction-marker validation failures after a
        // coupled mutation must not publish scratch, slots or the cursor.
        for transpose in [false, true] {
            let mut rejected = state.clone();
            let result = transaction(&mut rejected, |frame| {
                let binding = frame.allocate(1);
                frame.finish_tail(binding, binding);
                frame.transpose_tail(Key::Local(0), binding, binding);
                if transpose {
                    transpose_elements(u64::MAX, 2, 1).ok_or(())?;
                } else {
                    reduction_runtime(2, 3, 3).ok_or(())?;
                }
                Ok(())
            });
            assert_eq!(result, Err(()));
            assert_eq!(rejected, state);
        }
    }
    assert!(seen.len() > 20 && failures > 100 && successes > 30);
}
