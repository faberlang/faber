//! Restricted control-flow shape recognition for device lowering.
//!
//! Reads a borrowed MIR function and returns block/local IDs describing a supported branch, switch,
//! join, or loop. These are shape descriptors, not validation tokens: callers must establish MIR
//! well-formedness and separately check types, expressions, effects, and the target ABI. No type or
//! role side tables are read here. The shared lowerability gate in `device::safe` uses the boolean
//! wrappers; consumers that reconstruct structured control flow use the descriptors.
//!
//! The first block in vector order is treated as entry; callers must place `bb0` first. IDs in a
//! result belong to that same function, not to vector positions. Recompute a descriptor after
//! changing the function. Indexed forms require at least three parameters and interpret the last
//! two locals as output and index; their types and access modes are not checked here. An output
//! write must use exactly one `Index` or `ProvenIndex` projection with the whole index local as its
//! operand. Recognizing either spelling does not establish an index-bounds proof.
//!
//! The recognizers distinguish arms that return, arms that write output directly, and arms that
//! assign a local consumed at a common join. Loop forms track one mutable local, not an induction
//! variable proved to make progress. The `nested` forms contain another conditional inside the
//! loop body, not a second loop. Most forms resolve edges by ID; the fixed nested forms instead
//! require the exact block-vector order documented on their entry points.
//!
//! Assignment restrictions describe destinations and ordering, not expression semantics. In
//! particular, a state update need not read the previous state, and a loop test need not refer to
//! that local. Branch/switch entry statements and some join statements are deliberately unchecked;
//! callers must still inspect them. A name containing `scalar` does not certify scalar types.
//!
//! An unsupported shape, missing target, or cycle in a forwarded path returns `None` (or `false`),
//! without diagnostics or mutation. Matchers account for all blocks, allowing empty `Unreachable`
//! remnants only in the forms documented below. A refusal is not proof that MIR is invalid or that
//! another lowering route cannot handle it. These recognizers neither rewrite MIR nor perform I/O;
//! general CFG structuring lives in `crate::structurize`, and structural validation in
//! `crate::validate`.

use super::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirProjection, MirStatementKind, MirSwitchCase, MirTerminatorKind, MirValueKind,
};
use std::collections::BTreeSet;

/// A loop with one mutable state local, shared by scalar and indexed-write forms.
///
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredScalarLoop {
    /// Function-local mutable state initialized in entry and updated by the body.
    pub local: MirLocalId,
    /// Condition block whose true edge enters the body and false edge exits.
    pub condition_block: super::MirBlockId,
    /// Body block that performs the state update and jumps back to the condition.
    pub body_block: super::MirBlockId,
    /// Exit returning the state local, or returning no value for an indexed writer.
    pub exit_block: super::MirBlockId,
}

/// An entry branch whose forwarded arms each return a value.
///
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredReturnBranch {
    /// Resolved value-returning block on the true edge, after empty forwarding blocks.
    pub then_block: super::MirBlockId,
    /// Resolved value-returning block on the false edge; may equal `then_block`.
    pub else_block: super::MirBlockId,
}

/// An entry branch whose arms write the output element before a shared return.
///
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredIndexedWriteBranch {
    /// Resolved output-writing block on the true edge, before the common join.
    pub then_block: super::MirBlockId,
    /// Resolved output-writing block on the false edge; may equal `then_block`.
    pub else_block: super::MirBlockId,
}

/// A branch that selects a local value, then writes it to the indexed output at the join.
///
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredIndexedValueJoinBranch {
    /// True-arm block assigning the join local exactly once.
    pub then_block: super::MirBlockId,
    /// False-arm block assigning the same join local exactly once.
    pub else_block: super::MirBlockId,
    /// Common block containing only the output write and a valueless return.
    pub join_block: super::MirBlockId,
    /// Unprojected local whose selected value is copied into the output element.
    pub join_local: MirLocalId,
}

/// A single-parameter branch whose arms assign a local returned by a common join.
///
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredValueJoinBranch {
    /// True-arm block assigning the join local exactly once.
    pub then_block: super::MirBlockId,
    /// False-arm block assigning the same join local exactly once.
    pub else_block: super::MirBlockId,
    /// Common block returning the join local; its statements are not checked by this matcher.
    pub join_block: super::MirBlockId,
    /// Unprojected local selected by the arms and read by the return terminator.
    pub join_local: MirLocalId,
}

/// A nonempty scalar switch with value-returning arms resolved through empty gotos.
///
/// Cases and default may share a target. Labels are preserved, not checked for uniqueness or
/// compatibility with the switch operand. MIR validation rejects duplicate labels; this descriptor
/// does not establish operand/label compatibility.
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuredScalarSwitch {
    /// Cases in original MIR order, with cloned constants and resolved return-block targets.
    pub cases: Vec<MirSwitchCase>,
    /// Resolved value-returning default block; may also be a case target.
    pub default: super::MirBlockId,
}

/// A nonempty switch whose resolved arms write the output element and share a return.
///
/// Cases and default may share a writing arm. Case order and label values are retained, not sorted
/// or deduplicated. All IDs refer to the recognized function. Constructing this descriptor directly
/// proves nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuredIndexedWriteSwitch {
    /// Cases in original MIR order, with cloned constants and resolved output-writing targets.
    pub cases: Vec<MirSwitchCase>,
    /// Resolved output-writing default block; may also be a case target.
    pub default: super::MirBlockId,
}

/// A loop whose body branches to an empty break/continue block or a state-updating tail.
///
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredLoopControl {
    /// Function-local mutable state initialized in entry and updated in the continuation.
    pub local: MirLocalId,
    /// Loop test: true enters the body, false enters the exit.
    pub condition_block: super::MirBlockId,
    /// Temp-assignment-only block branching to control on true and continuation on false.
    pub body_block: super::MirBlockId,
    /// Empty return block: state-valued for scalar forms, valueless for indexed writers.
    pub exit_block: super::MirBlockId,
    /// Empty block jumping to exit for break, or directly to condition for continue.
    pub control_block: super::MirBlockId,
    /// State-updating tail, also writing output for indexed forms, then retesting.
    pub continuation_block: super::MirBlockId,
}

/// An indexed-write loop with a second body branch selecting break or continue.
///
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredNestedLoopControl {
    /// Function-local mutable state, initialized once in entry.
    pub local: MirLocalId,
    /// Loop test branching to body on true and exit on false.
    pub condition_block: super::MirBlockId,
    /// Outer body branch: true enters the nested branch, false enters the continuation.
    pub body_block: super::MirBlockId,
    /// Empty block returning no value.
    pub exit_block: super::MirBlockId,
    /// Inner branch: true selects control, false selects the nested state update.
    pub nested_branch_block: super::MirBlockId,
    /// Empty break-to-exit or continue-to-condition block.
    pub control_block: super::MirBlockId,
    /// State-update block that joins the common continuation.
    pub nested_update_block: super::MirBlockId,
    /// Tail writing output before updating state, then jumping to the loop condition.
    pub continuation_block: super::MirBlockId,
}

/// A loop with an optional inner state update before an unconditional updating tail.
///
/// Temps may surround a local initialization or update; they are not included in this descriptor.
/// All IDs refer to the recognized function. Constructing this descriptor directly proves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredNestedScalarLoop {
    /// Function-local mutable state initialized in entry.
    pub local: MirLocalId,
    /// Loop test branching to body on true and exit on false.
    pub condition_block: super::MirBlockId,
    /// Temp-assignment-only branch selecting the optional update on true.
    pub body_block: super::MirBlockId,
    /// Empty return of state for scalar forms, or valueless return for indexed forms.
    pub exit_block: super::MirBlockId,
    /// Optional state-update block that jumps to the continuation.
    pub then_block: super::MirBlockId,
    /// Unconditional update and back edge; indexed forms write output before updating.
    pub continuation_block: super::MirBlockId,
}

/// Which edge an empty control block must take; this is not inferred from source spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopControlKind {
    Break,
    Continue,
}

/// Parameter-local identities under the positional indexed-kernel convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IndexedKernelTerminals {
    output: MirLocalId,
    index: MirLocalId,
}

/// Read output and index from the last two parameters; reject fewer than three, without ABI checks.
fn indexed_kernel_terminals(function: &MirFunction) -> Option<IndexedKernelTerminals> {
    let params = function.params.as_slice();
    if params.len() < 3 {
        return None;
    }
    let [.., output, index] = params else {
        return None;
    };
    Some(IndexedKernelTerminals {
        output: output.local,
        index: index.local,
    })
}

mod branch;
mod join;
mod loops;
mod nested_loops;
mod switch;

pub use branch::*;
pub use join::*;
pub use loops::*;
pub use nested_loops::*;
pub use switch::*;

/// Follow an all-block empty-goto chain; reject cycles so recognition always terminates.
fn straight_through_goto_target(function: &MirFunction) -> Option<&MirBlock> {
    let mut block = function.blocks.first()?;
    if !matches!(block.terminator.kind, MirTerminatorKind::Goto(_)) {
        return None;
    }
    let mut visited = BTreeSet::new();
    loop {
        if !visited.insert(block.id) {
            return None;
        }
        let MirTerminatorKind::Goto(target_id) = block.terminator.kind else {
            if visited.len() != function.blocks.len() {
                return None;
            }
            return Some(block);
        };
        if !block.statements.is_empty() {
            return None;
        }
        block = function
            .blocks
            .iter()
            .find(|candidate| candidate.id == target_id)?;
    }
}

/// Resolve a return arm, recording forwarding blocks for the caller's all-block coverage check.
fn scalar_return_target<'a>(
    function: &'a MirFunction,
    block_id: super::MirBlockId,
    branch_blocks: &mut BTreeSet<super::MirBlockId>,
) -> Option<&'a MirBlock> {
    let mut block = function.blocks.iter().find(|block| block.id == block_id)?;
    // Coverage is shared across arms, but cycle detection must be local to this path: two arms
    // may legitimately converge on the same forwarding chain or return block.
    let mut visited = BTreeSet::new();
    loop {
        if !visited.insert(block.id) {
            return None;
        }
        branch_blocks.insert(block.id);
        match block.terminator.kind {
            MirTerminatorKind::Goto(target) => {
                if !block.statements.is_empty() {
                    return None;
                }
                block = function
                    .blocks
                    .iter()
                    .find(|candidate| candidate.id == target)?;
            }
            MirTerminatorKind::Return(Some(_)) => {
                if block.statements.iter().all(is_temp_assignment) {
                    return Some(block);
                }
                return None;
            }
            _ => return None,
        }
    }
}

/// Stop at the first nonempty goto block; the caller checks its assignment and join discipline.
fn value_join_assignment_target<'a>(
    function: &'a MirFunction,
    block_id: super::MirBlockId,
    branch_blocks: &mut BTreeSet<super::MirBlockId>,
) -> Option<&'a MirBlock> {
    let mut block = function.blocks.iter().find(|block| block.id == block_id)?;
    let mut visited = BTreeSet::new();
    loop {
        if !visited.insert(block.id) {
            return None;
        }
        branch_blocks.insert(block.id);
        match block.terminator.kind {
            MirTerminatorKind::Goto(target) if block.statements.is_empty() => {
                block = function
                    .blocks
                    .iter()
                    .find(|candidate| candidate.id == target)?;
            }
            MirTerminatorKind::Goto(_) => return Some(block),
            _ => return None,
        }
    }
}

/// Skip empty entry-forwarding blocks, recording them for coverage and refusing forwarding cycles.
fn loop_entry_condition_target<'a>(
    function: &'a MirFunction,
    entry: &MirBlock,
    loop_blocks: &mut BTreeSet<super::MirBlockId>,
) -> Option<&'a MirBlock> {
    loop_blocks.insert(entry.id);
    let MirTerminatorKind::Goto(mut target_id) = entry.terminator.kind else {
        return None;
    };
    let mut visited = BTreeSet::new();
    loop {
        if !visited.insert(target_id) {
            return None;
        }
        let target = function.block_by_id(target_id)?;
        loop_blocks.insert(target.id);
        match target.terminator.kind {
            MirTerminatorKind::Goto(next) if target.statements.is_empty() => target_id = next,
            _ => return Some(target),
        }
    }
}

/// Identify detached lowering remnants that selected recognizers may safely ignore.
fn is_empty_unreachable_block(block: &MirBlock) -> bool {
    block.statements.is_empty() && matches!(block.terminator.kind, MirTerminatorKind::Unreachable)
}

/// Follow empty arm forwarding, then require one output-writing goto block; reject cycles.
fn indexed_output_write_target<'a>(
    function: &'a MirFunction,
    block_id: super::MirBlockId,
    output: MirLocalId,
    index: MirLocalId,
    switch_blocks: &mut BTreeSet<super::MirBlockId>,
) -> Option<&'a MirBlock> {
    let mut block = function.block_by_id(block_id)?;
    let mut visited = BTreeSet::new();
    loop {
        if !visited.insert(block.id) {
            return None;
        }
        switch_blocks.insert(block.id);
        match block.terminator.kind {
            MirTerminatorKind::Goto(target) if block.statements.is_empty() => {
                block = function.block_by_id(target)?;
            }
            MirTerminatorKind::Goto(_) if block_writes_output(block, output, index) => {
                return Some(block);
            }
            _ => return None,
        }
    }
}

/// Require exactly one output write, preceded only by temp assignments and followed by no
/// statements.
fn block_writes_output(block: &MirBlock, output: MirLocalId, index: MirLocalId) -> bool {
    let mut wrote_output = false;
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, .. } if !wrote_output && is_temp_place(place) => {}
            MirStatementKind::Assign { place, .. }
                if !wrote_output && is_output_index_place(place, output, index) =>
            {
                wrote_output = true;
            }
            _ => return false,
        }
    }
    wrote_output
}

/// Find a common immediate goto successor for all targets; an empty target set has no join.
///
/// Unlike arm resolution, this does not skip forwarding blocks. Each caller inspects this exact
/// successor for the return or output-copy contract, so a later return is not interchangeable.
fn shared_output_join<'a>(
    function: &'a MirFunction,
    targets: &[super::MirBlockId],
) -> Option<&'a MirBlock> {
    let mut join = None;
    for target in targets {
        let block = function.block_by_id(*target)?;
        let MirTerminatorKind::Goto(target_join) = block.terminator.kind else {
            return None;
        };
        match join {
            Some(existing) if existing != target_join => return None,
            Some(_) => {}
            None => join = Some(target_join),
        }
    }
    let join = join?;
    function.block_by_id(join)
}

/// Allow temp setup before exactly one join-local assignment, with no statements after it.
fn branch_arm_assigns_local(block: &MirBlock, local: MirLocalId, join: super::MirBlockId) -> bool {
    if !matches!(&block.terminator.kind, MirTerminatorKind::Goto(target) if *target == join) {
        return false;
    }

    let mut assigned_join_local = false;
    for statement in &block.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, .. } if local_place_id(place) == Some(local) => {
                if assigned_join_local {
                    return false;
                }
                assigned_join_local = true;
            }
            MirStatementKind::Assign { place, .. }
                if !assigned_join_local
                    && matches!(place.base, MirPlaceBase::Temp(_))
                    && place.projections.is_empty() => {}
            _ => return false,
        }
    }

    assigned_join_local
}

/// Extract the local copied by a one-statement indexed-write join ending in a valueless return.
fn join_writes_output_from_local(
    block: &MirBlock,
    output: MirLocalId,
    index: MirLocalId,
) -> Option<MirLocalId> {
    if !matches!(block.terminator.kind, MirTerminatorKind::Return(None)) {
        return None;
    }
    let [statement] = block.statements.as_slice() else {
        return None;
    };
    let MirStatementKind::Assign { place, value } = &statement.kind else {
        return None;
    };
    if !is_output_index_place(place, output, index) {
        return None;
    }
    let MirValueKind::Operand(MirOperand::Place(value_place)) = &value.kind else {
        return None;
    };
    local_place_id(value_place)
}

/// Find exactly one unprojected local initialization distinct from the supplied parameter.
///
/// Temp assignments may surround it. The right-hand side is not inspected here; callers check the
/// selected local's mutability. The supplied parameter is excluded so the shape has separate state
/// storage rather than treating the scalar input or invocation index as its mutable loop local.
fn entry_loop_local(entry: &MirBlock, param: MirLocalId) -> Option<MirLocalId> {
    let mut assigned_local = None;
    for statement in &entry.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, .. } if is_temp_place(place) => {}
            MirStatementKind::Assign { place, .. } => {
                let MirPlaceBase::Local(local) = place.base else {
                    return None;
                };
                if local == param || !place.projections.is_empty() {
                    return None;
                }
                if assigned_local.is_some() {
                    return None;
                }
                assigned_local = Some(local);
            }
            _ => return None,
        }
    }
    assigned_local
}

/// Require one whole-local state write, permitting temp assignments on either side of it.
fn body_updates_loop_local(body: &MirBlock, loop_local: MirLocalId) -> bool {
    let mut updates_loop_local = false;
    for statement in &body.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, .. } if is_temp_place(place) => {}
            MirStatementKind::Assign { place, .. }
                if !updates_loop_local && is_local_place(place, loop_local) =>
            {
                updates_loop_local = true;
            }
            _ => return false,
        }
    }
    updates_loop_local
}

/// Keep condition setup effect shape restricted to temp destinations before the exact two edges.
fn body_branches_to_loop_control(
    body: &MirBlock,
    control_block: super::MirBlockId,
    continuation: super::MirBlockId,
) -> bool {
    body.statements.iter().all(is_temp_assignment)
        && matches!(
            body.terminator.kind,
            MirTerminatorKind::Branch { then_block, else_block, .. }
                if then_block == control_block && else_block == continuation
        )
}

/// Require one output write and one state update, in either order, with arbitrary temp setup.
fn body_writes_output_and_updates_loop_local(
    body: &MirBlock,
    output: MirLocalId,
    index: MirLocalId,
    loop_local: MirLocalId,
) -> bool {
    let mut wrote_output = false;
    let mut updated_loop_local = false;
    for statement in &body.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, .. } if is_temp_place(place) => {}
            MirStatementKind::Assign { place, .. }
                if !wrote_output && is_output_index_place(place, output, index) =>
            {
                wrote_output = true;
            }
            MirStatementKind::Assign { place, .. }
                if !updated_loop_local && is_local_place(place, loop_local) =>
            {
                updated_loop_local = true;
            }
            _ => return false,
        }
    }
    wrote_output && updated_loop_local
}

/// Require the output write before the state update to preserve the expected store/update order.
///
/// Unlike the simpler indexed-loop matcher, nested forms admit only this ordering. Temps may still
/// occur before, between, or after the two writes; their value computations are not reordered here.
fn body_writes_output_then_updates_loop_local(
    body: &MirBlock,
    output: MirLocalId,
    index: MirLocalId,
    loop_local: MirLocalId,
) -> bool {
    let mut wrote_output = false;
    let mut updated_loop_local = false;
    for statement in &body.statements {
        match &statement.kind {
            MirStatementKind::Assign { place, .. } if is_temp_place(place) => {}
            MirStatementKind::Assign { place, .. }
                if !wrote_output && is_output_index_place(place, output, index) =>
            {
                wrote_output = true;
            }
            MirStatementKind::Assign { place, .. }
                if wrote_output && !updated_loop_local && is_local_place(place, loop_local) =>
            {
                updated_loop_local = true;
            }
            _ => return false,
        }
    }
    wrote_output && updated_loop_local
}

/// Accept only writes to whole temps; projections would introduce additional storage effects.
fn is_temp_assignment(statement: &super::MirStatement) -> bool {
    matches!(&statement.kind, MirStatementKind::Assign { place, .. } if is_temp_place(place))
}

/// A whole temporary slot, not a projected field or element.
fn is_temp_place(place: &MirPlace) -> bool {
    matches!(place.base, MirPlaceBase::Temp(_)) && place.projections.is_empty()
}

/// A particular whole local slot, not any projected part of it.
fn is_local_place(place: &MirPlace, local: MirLocalId) -> bool {
    place.base == MirPlaceBase::Local(local) && place.projections.is_empty()
}

/// Match exactly output[index] using a whole index local; checked and proven indices both qualify.
fn is_output_index_place(place: &MirPlace, output: MirLocalId, index: MirLocalId) -> bool {
    place.base == MirPlaceBase::Local(output)
        && matches!(
            place.projections.as_slice(),
            [MirProjection::Index(MirOperand::Place(index_place)) | MirProjection::ProvenIndex(MirOperand::Place(index_place))]
                if index_place.base == MirPlaceBase::Local(index) && index_place.projections.is_empty()
        )
}

/// Extract a whole local identity; temps and projected places are not join locals.
fn local_place_id(place: &MirPlace) -> Option<MirLocalId> {
    match place.base {
        MirPlaceBase::Local(local) if place.projections.is_empty() => Some(local),
        _ => None,
    }
}

/// Restrict switch labels to boolean and 64-bit integer carriers.
///
/// `MirConstant::Magnus` represents integers beyond those carriers and is not supported by these
/// device switch forms; accepting it here would overstate what the device path can emit.
fn is_switch_case_constant(constant: &MirConstant) -> bool {
    matches!(
        constant,
        MirConstant::Bool(_) | MirConstant::Int(_) | MirConstant::UInt(_)
    )
}
