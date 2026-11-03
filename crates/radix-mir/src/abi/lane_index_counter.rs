//! Must-dataflow bounds for sequential counter coordinates used by `lane_index.rs`.
//!
//! Reads that module's function and single-definition symbolic evaluator; returns a map from
//! function-local storage keys to bounds shared by all reachable, non-bookkeeping reads. It does
//! not change MIR, validate source loops, emit diagnostics, or perform I/O. The parent uses these
//! facts to suppress a coordinate guard only when the requested tensor extent is in the map.
//!
//! Candidates are non-parameter locals with at least one nonnegative literal write and no writes
//! except such literals or recognized `c + 1` steps, including a step copied through a single-write
//! temporary. This recognizes lowered sequential iteration, not arbitrary induction arithmetic.
//! Initialization and integer execution semantics remain upstream obligations; the write scan is
//! not a definite-assignment or overflow proof.
//!
//! A same-block `c < bound` comparison adds a fact only on its branch's true edge. Counter writes
//! kill prior bounds and pending comparisons, joins intersect facts, and the first MIR block is the
//! entry. Comparison and increment statements are excluded from the final read intersection: the
//! loop must be allowed to test its terminating value without that value being in the body. Block
//! positions index the result vector; branch targets are resolved by block ID, not position. An
//! unresolved target disables counter facts entirely. Empty output also covers unsupported
//! candidates, absent bounds, and counters with no relevant reachable reads; it is not an error.
//! The result is a function-wide summary, not a per-instruction fact table: one unbounded relevant
//! read discards that bound for the counter everywhere. No loop IDs or source-level loop metadata
//! are required, so the same analysis applies to sequential helpers and single-lane kernels.

use std::collections::{BTreeMap, BTreeSet};

use crate::visit::MirVisitor;
use crate::{
    MirBinOp, MirConstant, MirFunction, MirOperand, MirPlace, MirPlaceBase, MirStatement,
    MirStatementKind, MirTerminatorKind, MirValueKind,
};

use super::{BaseKey, LaneIndexProof, Sym, operand_key};

/// The known `(counter, bound)` facts at a point; `None` is "not reached yet" (the top of the must
/// lattice). `Some(empty)` is reachable with no established strict upper bounds.
///
/// A bound is a `Sym` in the parent's validation arena, not necessarily a numeric constant. Facts
/// record only `counter < bound`; nonnegativity depends on candidate writes and upstream execution
/// semantics, not a second inequality in this set.
type Facts = Option<BTreeSet<(BaseKey, Sym)>>;

/// A statement position `(block index, statement index)`, valid only for the borrowed function's
/// current block/statement order. These are vector positions, never `MirBlockId` values.
type Position = (usize, usize);

/// Every key a statement reads (operands, place bases and index operands; the projection-free
/// destination of an assignment is not a read).
#[derive(Default)]
struct Reads(BTreeSet<BaseKey>);

impl MirVisitor for Reads {
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        if let MirStatementKind::Assign { place, value } = &stmt.kind {
            if !place.projections.is_empty() {
                self.visit_place(place);
            }
            self.visit_value(value);
        } else {
            crate::visit::walk_stmt(self, stmt);
        }
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if let Some(key) = operand_key(operand) {
            self.0.insert(key);
        }
        crate::visit::walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        self.0.insert(BaseKey::of(&place.base));
        crate::visit::walk_place(self, place);
    }
}

/// Deduplicate storage reads before intersecting bounds, independent of operand occurrence count.
fn statement_reads(statement: &MirStatement) -> BTreeSet<BaseKey> {
    let mut reads = Reads::default();
    reads.visit_stmt(statement);
    reads.0
}

/// Written storage base, including projected destinations; `None` for a call without a result.
///
/// Treating a projected write as a base write prevents it from preserving a counter candidate.
fn statement_write(statement: &MirStatement) -> Option<BaseKey> {
    match &statement.kind {
        MirStatementKind::Assign { place, .. } => Some(BaseKey::of(&place.base)),
        MirStatementKind::Call { destination, .. }
        | MirStatementKind::RuntimeCall { destination, .. } => {
            destination.as_ref().map(|place| BaseKey::of(&place.base))
        }
        MirStatementKind::Construct { destination, .. } => Some(BaseKey::of(&destination.base)),
    }
}

/// Whether `operand` names `counter` with no projection.
fn names(operand: &MirOperand, counter: BaseKey) -> bool {
    operand_key(operand) == Some(counter)
}

/// Whether `kind` is `counter + 1` (either operand order).
fn is_step(kind: &MirValueKind, counter: BaseKey) -> bool {
    let one = |operand: &MirOperand| matches!(operand, MirOperand::Constant(MirConstant::Int(1)));
    matches!(kind, MirValueKind::Binary { op: MirBinOp::Add, lhs, rhs }
        if (names(lhs, counter) && one(rhs)) || (one(lhs) && names(rhs, counter)))
}

/// Intersect the bounds present at every reachable read other than recognized tests and steps.
///
/// The parent supplies coherent MIR and symbolic definitions. Each returned key has at least one
/// relevant read and at least one common bound. Unsupported candidates and invalid CFG targets
/// produce no entries, leaving the parent to request runtime guards instead. Unreachable blocks
/// do not contribute reads; recognized comparison and increment positions exclude their entire
/// statements. A counter's result applies to all of its remaining reads, not just tensor indexes.
pub(super) fn bounded_counters(proof: &LaneIndexProof<'_>) -> BTreeMap<BaseKey, BTreeSet<Sym>> {
    let function = proof.function;
    let Some(counters) = counters(proof) else {
        return BTreeMap::new();
    };
    if counters.is_empty() {
        return BTreeMap::new();
    }
    let compares = compares(proof, &counters);
    // Tests and increments are loop mechanics, not coordinates consumed by the body. Including the
    // final failed test would erase the bound that holds on every body iteration.
    let mut excluded: BTreeSet<Position> = counters.values().flatten().copied().collect();
    excluded.extend(compares.values().map(|(_, _, position)| *position));
    let entries = fixpoint(function, &counters, &compares);

    // None here means no relevant read has been seen, unlike Some(empty), which has lost every
    // common bound. Counters that are never consumed must not acquire a vacuous proof.
    let mut bounds: BTreeMap<BaseKey, Option<BTreeSet<Sym>>> =
        counters.keys().map(|key| (*key, None)).collect();
    let mut note = |key: &BaseKey, facts: &BTreeSet<(BaseKey, Sym)>| {
        if let Some(slot) = bounds.get_mut(key) {
            let here: BTreeSet<Sym> = facts
                .iter()
                .filter(|(counter, _)| counter == key)
                .map(|(_, bound)| bound.clone())
                .collect();
            *slot = Some(match slot.take() {
                None => here,
                Some(known) => known.intersection(&here).cloned().collect(),
            });
        }
    };
    for (index, block) in function.blocks.iter().enumerate() {
        let Some(mut facts) = entries[index].clone() else {
            continue;
        };
        let mut pending = BTreeMap::new();
        for (position, statement) in block.statements.iter().enumerate() {
            if !excluded.contains(&(index, position)) {
                for key in statement_reads(statement) {
                    note(&key, &facts);
                }
            }
            // Observe reads before applying the write kill: c = f(c) consumes the old value.
            step(
                statement,
                (index, position),
                &counters,
                &compares,
                &mut facts,
                &mut pending,
            );
        }
        let mut reads = Reads::default();
        reads.visit_terminator(&block.terminator);
        for key in reads.0 {
            note(&key, &facts);
        }
    }
    bounds
        .into_iter()
        .filter_map(|(key, set)| set.filter(|set| !set.is_empty()).map(|set| (key, set)))
        .collect()
}

/// The counter candidates: projection-free non-parameter locals whose every write is a non-negative
/// literal or a `+ 1` step, with at least one literal. Each maps to the positions of its step
/// statements (reads of the counter there are the step itself, not a use). An empty step list is
/// valid: a nonnegative literal-only local can also acquire a bound on a comparison's true edge.
/// Returns `None` when a CFG target ID does not resolve; candidate disqualification alone removes
/// only that candidate.
fn counters(proof: &LaneIndexProof<'_>) -> Option<BTreeMap<BaseKey, Vec<Position>>> {
    let function = proof.function;
    let params: BTreeSet<u32> = function.params.iter().map(|param| param.local.0).collect();
    let mut steps: BTreeMap<BaseKey, Vec<Position>> = BTreeMap::new();
    let mut inits: BTreeSet<BaseKey> = BTreeSet::new();
    let mut disqualified: BTreeSet<BaseKey> = BTreeSet::new();
    // Lowering may materialize c + 1 in a temp before assigning c. Record that expression's
    // position so its counter read, not the later copy, is excluded from body-use checks.
    let mut step_temps: BTreeMap<BaseKey, (BaseKey, Position)> = BTreeMap::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for (position, statement) in block.statements.iter().enumerate() {
            if let MirStatementKind::Assign { place, value } = &statement.kind
                && place.projections.is_empty()
                && let MirPlaceBase::Temp(_) = place.base
                && let MirValueKind::Binary { lhs, rhs, .. } = &value.kind
            {
                for operand in [lhs, rhs] {
                    if let Some(counter) = operand_key(operand)
                        && is_step(&value.kind, counter)
                    {
                        step_temps.insert(BaseKey::of(&place.base), (counter, (index, position)));
                    }
                }
            }
        }
    }
    for (index, block) in function.blocks.iter().enumerate() {
        for (position, statement) in block.statements.iter().enumerate() {
            let Some(key) = statement_write(statement) else {
                continue;
            };
            let BaseKey::Local(local) = key else {
                continue;
            };
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                disqualified.insert(key);
                continue;
            };
            if params.contains(&local) || !place.projections.is_empty() {
                disqualified.insert(key);
                continue;
            }
            match &value.kind {
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(n))) if *n >= 0 => {
                    inits.insert(key);
                }
                kind if is_step(kind, key) => {
                    steps.entry(key).or_default().push((index, position));
                }
                MirValueKind::Operand(operand) => match operand_key(operand)
                    .filter(|temp| !proof.defs.multi.contains(temp))
                    .and_then(|temp| step_temps.get(&temp))
                {
                    Some((counter, step)) if *counter == key => {
                        steps.entry(key).or_default().push(*step);
                    }
                    _ => {
                        disqualified.insert(key);
                    }
                },
                _ => {
                    disqualified.insert(key);
                }
            }
        }
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &block.terminator.kind
        {
            disqualified.extend(destination.iter().map(|place| BaseKey::of(&place.base)));
            disqualified.insert(BaseKey::of(&error_place.base));
        }
    }
    // A missing edge must not make a reachable use look unreachable in the fixed point.
    for block in &function.blocks {
        for target in successors(&block.terminator.kind) {
            function.block_by_id(target)?;
        }
    }
    Some(
        inits
            .into_iter()
            .filter(|key| !disqualified.contains(key))
            .map(|key| (key, steps.remove(&key).unwrap_or_default()))
            .collect(),
    )
}

/// Recognize single-definition `c < bound` assignments keyed by their result storage.
///
/// Each entry retains the counter, symbolic bound, and statement position. The parent's evaluator
/// must resolve the bound to a non-opaque expression; it need not be a literal. A later branch can
/// consume this fact only if the comparison remains pending in that same block. The counter must
/// be the direct left operand: reversed tests, copy chains, and non-strict comparisons do not
/// establish facts in this domain.
fn compares(
    proof: &LaneIndexProof<'_>,
    counters: &BTreeMap<BaseKey, Vec<Position>>,
) -> BTreeMap<BaseKey, (BaseKey, Sym, Position)> {
    let mut found = BTreeMap::new();
    for (index, block) in proof.function.blocks.iter().enumerate() {
        for (position, statement) in block.statements.iter().enumerate() {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                continue;
            };
            let MirValueKind::Binary {
                op: MirBinOp::Lt,
                lhs,
                rhs,
            } = &value.kind
            else {
                continue;
            };
            let key = BaseKey::of(&place.base);
            let Some(counter) = operand_key(lhs).filter(|counter| counters.contains_key(counter))
            else {
                continue;
            };
            if !place.projections.is_empty() || proof.defs.multi.contains(&key) {
                continue;
            }
            let bound = proof.eval_operand(rhs, 0);
            if bound != Sym::Opaque {
                found.insert(key, (counter, bound, (index, position)));
            }
        }
    }
    found
}

/// One statement's effect on the facts: a write of a counter drops its bounds (and its pending
/// compares); a compare becomes pending for the block's branch.
///
/// Even a recognized increment invalidates the old bound: `c < bound` before `c + 1` does not
/// establish that inequality for the new value. Statement positions ensure a comparison fact is
/// generated at its own definition rather than at any later write to the same base.
fn step(
    statement: &MirStatement,
    position: Position,
    counters: &BTreeMap<BaseKey, Vec<Position>>,
    compares: &BTreeMap<BaseKey, (BaseKey, Sym, Position)>,
    facts: &mut BTreeSet<(BaseKey, Sym)>,
    pending: &mut BTreeMap<BaseKey, (BaseKey, Sym)>,
) {
    let Some(written) = statement_write(statement) else {
        return;
    };
    if counters.contains_key(&written) {
        facts.retain(|(counter, _)| *counter != written);
        pending.retain(|_, (counter, _)| *counter != written);
    }
    if let Some((counter, bound, at)) = compares.get(&written)
        && *at == position
    {
        pending.insert(written, (*counter, bound.clone()));
    }
}

/// Enumerate explicit CFG targets; return-like and unreachable terminators have no successors.
fn successors(kind: &MirTerminatorKind) -> Vec<crate::MirBlockId> {
    match kind {
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::TryCall {
            ok_block,
            error_block,
            ..
        } => vec![*ok_block, *error_block],
        MirTerminatorKind::Switch { cases, default, .. } => cases
            .iter()
            .map(|case| case.target)
            .chain(std::iter::once(*default))
            .collect(),
        MirTerminatorKind::Return(_)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::ReturnError(_)
        | MirTerminatorKind::Unreachable => Vec::new(),
    }
}

/// Compute entry facts to a fixed point, with `None` for blocks not reached from the first block.
///
/// This is a must analysis: a fact survives a join only when every propagated predecessor has it.
/// Candidates have already checked that target IDs resolve. Comparisons are block-local pending
/// values, so an unrelated boolean or a comparison from another block cannot add a bound.
fn fixpoint(
    function: &MirFunction,
    counters: &BTreeMap<BaseKey, Vec<Position>>,
    compares: &BTreeMap<BaseKey, (BaseKey, Sym, Position)>,
) -> Vec<Facts> {
    let index_of: BTreeMap<u32, usize> = function
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.id.0, index))
        .collect();
    let mut entries: Vec<Facts> = vec![None; function.blocks.len()];
    if entries.is_empty() {
        return entries;
    }
    // Entry has no incoming proof, even if a back edge later targets it. Unreached blocks remain
    // None so their first propagated predecessor seeds facts instead of intersecting with empty.
    entries[0] = Some(BTreeSet::new());
    let mut changed = true;
    while changed {
        changed = false;
        for (index, block) in function.blocks.iter().enumerate() {
            let Some(mut facts) = entries[index].clone() else {
                continue;
            };
            let mut pending = BTreeMap::new();
            for (position, statement) in block.statements.iter().enumerate() {
                step(
                    statement,
                    (index, position),
                    counters,
                    compares,
                    &mut facts,
                    &mut pending,
                );
            }
            let mut edges = Vec::new();
            if let MirTerminatorKind::Branch {
                condition,
                then_block,
                else_block,
            } = &block.terminator.kind
            {
                // Only the true edge establishes a strict upper bound; the false edge says nothing
                // useful to this analysis's positive-fact domain.
                let mut then_facts = facts.clone();
                if let Some(fact) = operand_key(condition).and_then(|key| pending.get(&key)) {
                    then_facts.insert(fact.clone());
                }
                edges.push((*then_block, then_facts));
                edges.push((*else_block, facts));
            } else {
                for target in successors(&block.terminator.kind) {
                    edges.push((target, facts.clone()));
                }
            }
            for (target, incoming) in edges {
                let Some(&target) = index_of.get(&target.0) else {
                    continue;
                };
                // Facts can only be lost after a block is reached. Revisiting successors is
                // necessary when a later predecessor removes a bound propagated on an earlier pass.
                let merged = match &entries[target] {
                    None => incoming,
                    Some(known) => known.intersection(&incoming).cloned().collect(),
                };
                if entries[target].as_ref() != Some(&merged) {
                    entries[target] = Some(merged);
                    changed = true;
                }
            }
        }
    }
    entries
}
