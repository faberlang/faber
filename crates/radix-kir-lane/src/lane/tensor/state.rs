//! Pure state transitions used by tensor lane lowering.

use super::{Key, MirOperand, MirProjection, MirValueId, key_of};
use std::collections::BTreeMap;

/// What the statement loop does at one index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReadStep {
    /// The stage's own statement: stop before it.
    Stop,
    /// A statement another stage already lowered.
    Skip,
    /// A statement before this stage's first own one.
    Before,
    /// A statement this stage reads.
    Read,
}

/// Which statements of the block a stage reads.
///
/// The variants name the combinations the lowering actually uses, so a stop
/// index and a skip index cannot disagree and "from here on" cannot also
/// "stop before there": the illegal states have no representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ReadWindow<R> {
    /// Every live statement of the block.
    Whole,
    /// Stop before the reduction's own statement, whose result `roots` names.
    StopBefore { at: usize, roots: R },
    /// Skip the one statement a stage already lowered, then read the rest.
    Skip { skip: usize },
    /// A tail stage: read only the statements from `start` on.
    From { start: usize },
}

/// The frames enclosing the current statement pass.
///
/// The active window is the top of the stack: a stage enters its own window
/// and leaves it on exit, so the enclosing window is never saved in a local
/// and no early return can lose it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReadFrames<R> {
    base: ReadWindow<R>,
    nested: Vec<ReadWindow<R>>,
}

impl<R> ReadFrames<R> {
    pub(super) fn whole() -> Self {
        Self {
            base: ReadWindow::Whole,
            nested: Vec::new(),
        }
    }

    /// The window the statement loop reads.
    pub(super) fn top(&self) -> &ReadWindow<R> {
        self.nested.last().unwrap_or(&self.base)
    }

    pub(super) fn enter(&mut self, window: ReadWindow<R>) {
        self.nested.push(window);
    }

    pub(super) fn exit(&mut self) {
        self.nested.pop();
    }

    /// A stage that reads the whole block after one statement it lowered.
    pub(super) fn set_base(&mut self, window: ReadWindow<R>) {
        self.base = window;
    }

    /// Forget every frame: a restart reads the body afresh.
    pub(super) fn reset(&mut self) {
        self.base = ReadWindow::Whole;
        self.nested.clear();
    }
}

#[cfg(test)]
impl<R> ReadFrames<R> {
    pub(super) fn with_base(base: ReadWindow<R>) -> Self {
        Self {
            base,
            nested: Vec::new(),
        }
    }

    pub(super) fn nested_depth(&self) -> usize {
        self.nested.len()
    }

    pub(super) fn base_window(&self) -> &ReadWindow<R> {
        &self.base
    }

    pub(super) fn nested_windows(&self) -> &[ReadWindow<R>] {
        &self.nested
    }
}

impl<R> ReadWindow<R> {
    /// What the loop does at `index`: at most one of stop, skip, before, read.
    pub(super) fn at(&self, index: usize) -> ReadStep {
        match self {
            ReadWindow::Whole => ReadStep::Read,
            ReadWindow::StopBefore { at, .. } => {
                if index == *at {
                    ReadStep::Stop
                } else {
                    ReadStep::Read
                }
            }
            ReadWindow::Skip { skip } => {
                if index == *skip {
                    ReadStep::Skip
                } else {
                    ReadStep::Read
                }
            }
            ReadWindow::From { start } => {
                if index < *start {
                    ReadStep::Before
                } else {
                    ReadStep::Read
                }
            }
        }
    }

    /// The operand liveness is read from, when the window narrows it.
    pub(super) fn roots(&self) -> Option<&R> {
        match self {
            ReadWindow::StopBefore { roots, .. } => Some(roots),
            ReadWindow::Whole | ReadWindow::Skip { .. } | ReadWindow::From { .. } => None,
        }
    }
}

/// Run a fallible lowering transition on an inherited frame. Only a successful
/// transition publishes its coupled changes; nested transitions obey the same rule.
pub(super) fn transaction<S: Clone, T, E>(
    state: &mut S,
    transition: impl FnOnce(&mut S) -> Result<T, E>,
) -> Result<T, E> {
    let mut next = state.clone();
    let result = transition(&mut next)?;
    *state = next;
    Ok(result)
}

/// Coupled mutable resources of one tensor lowering pass. A transaction inherits
/// the entire frame, including its cursor and enclosing read window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TensorState<K: Ord, V: Ord, I, St, L, R, S, T> {
    pub(super) next_var: u32,
    pub(super) slots: BTreeMap<K, I>,
    pub(super) values: BTreeMap<V, I>,
    pub(super) stmts: Vec<St>,
    pub(super) lane: L,
    pub(super) window: ReadFrames<R>,
    pub(super) stages: ReductionStages<S, T>,
}

impl<K: Ord, V: Ord, I, St, L, R, S, T> TensorState<K, V, I, St, L, R, S, T> {
    pub(super) fn new(lane: L) -> Self {
        Self {
            next_var: 0,
            slots: BTreeMap::new(),
            values: BTreeMap::new(),
            stmts: Vec::new(),
            lane,
            window: ReadFrames::whole(),
            stages: ReductionStages::new(),
        }
    }

    pub(super) fn allocate(&mut self, count: u32) -> u32 {
        let (first, next) = allocate_bindings(self.next_var, count);
        self.next_var = next;
        first
    }

    pub(super) fn clear_stage(&mut self) {
        clear_reduction_stage(&mut self.slots, &mut self.values, &mut self.stmts);
    }

    /// Publish the operand stage and start the fold with empty per-stage tables.
    pub(super) fn finish_operand(&mut self, scratch: S, stage: T) {
        self.stages.add_operand(scratch, stage);
        self.clear_stage();
    }

    pub(super) fn finish_tail(&mut self, scratch: S, stage: T) {
        self.stages.set_tail(scratch, stage);
    }

    pub(super) fn transpose_tail(&mut self, destination: K, value: I, position: L) {
        enter_transpose_tail(
            &mut self.slots,
            &mut self.lane,
            &mut self.window,
            destination,
            value,
            position,
        );
    }
}

/// Allocate a contiguous range of KIR bindings without touching emitted statements.
pub(super) fn allocate_bindings(next: u32, count: u32) -> (u32, u32) {
    (next, next + count)
}

/// Pure operations shared by the stage driver and its bounded model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LiveProjection<K: Ord, V: Ord> {
    pub(super) keys: std::collections::BTreeSet<K>,
    pub(super) values: std::collections::BTreeSet<V>,
}

impl<K: Ord, V: Ord> LiveProjection<K, V> {
    pub(super) fn new() -> Self {
        Self {
            keys: std::collections::BTreeSet::new(),
            values: std::collections::BTreeSet::new(),
        }
    }

    pub(super) fn read_key(&mut self, key: K) {
        self.keys.insert(key);
    }
    pub(super) fn read_value(&mut self, value: V) {
        self.values.insert(value);
    }
    pub(super) fn used(&self, destination: Option<&K>, value: Option<&V>) -> bool {
        destination.is_none_or(|key| self.keys.contains(key))
            || value.is_some_and(|id| self.values.contains(id))
    }
}

/// A narrowed read window selects its own liveness root; otherwise the caller
/// seeds the returned result and output resources.
pub(super) fn read_window_root(
    window: &ReadFrames<MirOperand>,
    live: &mut LiveProjection<Key, MirValueId>,
) -> bool {
    if let Some(root) = window.top().roots() {
        read_live_operand(root, live);
        true
    } else {
        false
    }
}

/// Mark the base and dynamic place indices read by an operand.
pub(super) fn read_live_operand(operand: &MirOperand, live: &mut LiveProjection<Key, MirValueId>) {
    match operand {
        MirOperand::Place(place) => {
            live.read_key(key_of(&place.base));
            for projection in &place.projections {
                if let MirProjection::Index(inner) | MirProjection::ProvenIndex(inner) = projection
                    && let MirOperand::Place(inner) = inner
                {
                    live.read_key(key_of(&inner.base));
                }
            }
        }
        MirOperand::Temp(temp) => live.read_key(Key::Temp(temp.0)),
        MirOperand::Value(id) => live.read_value(*id),
        MirOperand::Constant(_) => {}
    }
}

/// A whole-slot copy propagates provenance, including an unknown source which
/// kills any old destination provenance. Self-copies preserve their origin.
pub(super) fn copy_origin<K: Ord, O: Copy>(
    origins: &mut BTreeMap<K, O>,
    source: &K,
    destination: K,
) {
    match origins.get(source).copied() {
        Some(origin) => {
            origins.insert(destination, origin);
        }
        None => {
            origins.remove(&destination);
        }
    }
}

/// Provenance scan phase: a tail cannot exist before the fold it follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ReductionProgress<O, K> {
    Before,
    Fold(ReductionFold<O, K>),
    Tail(ReductionFold<O, K>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReductionFold<O, K> {
    index: usize,
    operand: O,
    destination: K,
}

impl<O, K> ReductionProgress<O, K> {
    pub(super) fn has_fold(&self) -> bool {
        match self {
            Self::Before => false,
            Self::Fold(_) | Self::Tail(_) => true,
        }
    }
    pub(super) fn begin(index: usize, operand: O, destination: K) -> Self {
        Self::Fold(ReductionFold {
            index,
            operand,
            destination,
        })
    }
    pub(super) fn mark_tail(self) -> Self {
        match self {
            Self::Before => Self::Before,
            Self::Fold(fold) | Self::Tail(fold) => Self::Tail(fold),
        }
    }
    pub(super) fn finish(self) -> Option<(usize, O, K, bool)> {
        match self {
            Self::Before => None,
            Self::Fold(fold) => Some((fold.index, fold.operand, fold.destination, false)),
            Self::Tail(fold) => Some((fold.index, fold.operand, fold.destination, true)),
        }
    }
}

/// Resources committed together when a reduction stage has been lowered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReductionStages<S, T> {
    pub(super) scratch: Vec<S>,
    pub(super) prologue: Vec<T>,
    pub(super) tail: Option<T>,
}

impl<S, T> ReductionStages<S, T> {
    pub(super) fn new() -> Self {
        Self {
            scratch: Vec::new(),
            prologue: Vec::new(),
            tail: None,
        }
    }

    pub(super) fn add_operand(&mut self, scratch: S, stage: T) {
        self.scratch.push(scratch);
        self.prologue.push(stage);
    }

    pub(super) fn set_tail(&mut self, scratch: S, stage: T) {
        self.scratch.push(scratch);
        self.tail = Some(stage);
    }
}

/// A new reduction stage cannot reuse bindings or statements from the previous stage.
pub(super) fn clear_reduction_stage<K, V, I, S>(
    slots: &mut BTreeMap<K, I>,
    values: &mut BTreeMap<V, I>,
    stmts: &mut Vec<S>,
) {
    slots.clear();
    values.clear();
    stmts.clear();
}

pub(super) fn reduction_runtime(length: u64, partials: u64, marker: u64) -> Option<bool> {
    let runtime = length == marker;
    (runtime == (partials == marker)).then_some(runtime)
}

pub(super) fn transpose_elements(m: u64, n: u64, batch: u64) -> Option<u64> {
    batch.checked_mul(m)?.checked_mul(n)
}

/// Enter the pointwise tail with the transposed value bound at its destination.
pub(super) fn enter_transpose_tail<K: Ord, V, L, R>(
    slots: &mut BTreeMap<K, V>,
    lane: &mut L,
    window: &mut ReadFrames<R>,
    destination: K,
    value: V,
    position: L,
) {
    slots.insert(destination, value);
    *lane = position;
    window.set_base(ReadWindow::Skip { skip: 0 });
}
