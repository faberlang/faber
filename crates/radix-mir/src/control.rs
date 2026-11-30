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
    MirBlock, MirConstant, MirFunction, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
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

/// Whether [`structured_return_branch`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_return_branch(function: &MirFunction) -> bool {
    structured_return_branch(function).is_some()
}

/// Recognize an entry branch to value-returning arms, following empty goto chains.
///
/// Return blocks may contain only assignments to unprojected temps. Every block must belong to
/// entry or an arm path; even detached empty unreachable blocks cause `None`. Entry statements and
/// returned operand types are left to the caller. Arms may converge on the same return block.
#[must_use]
pub fn structured_return_branch(function: &MirFunction) -> Option<StructuredReturnBranch> {
    let entry = function.blocks.first()?;
    let MirTerminatorKind::Branch {
        then_block,
        else_block,
        ..
    } = &entry.terminator.kind
    else {
        return None;
    };
    let mut branch_blocks = BTreeSet::new();
    branch_blocks.insert(entry.id);
    let then_block = scalar_return_target(function, *then_block, &mut branch_blocks)?.id;
    let else_block = scalar_return_target(function, *else_block, &mut branch_blocks)?.id;
    if function
        .blocks
        .iter()
        .any(|block| !branch_blocks.contains(&block.id))
    {
        return None;
    }
    Some(StructuredReturnBranch {
        then_block,
        else_block,
    })
}

/// Resolve a nonempty chain of empty goto blocks ending in an empty value-return block.
///
/// Every block must be on the acyclic chain, including entry and the terminal block. Returns its
/// function-local block ID, or `None` for a missing edge, extra block, cycle, or other terminal.
#[must_use]
pub fn structured_scalar_return_goto(function: &MirFunction) -> Option<super::MirBlockId> {
    let target = straight_through_goto_target(function)?;
    if !target.statements.is_empty()
        || !matches!(target.terminator.kind, MirTerminatorKind::Return(Some(_)))
    {
        return None;
    }
    Some(target.id)
}

/// Whether [`structured_scalar_return_goto`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_scalar_return_goto(function: &MirFunction) -> bool {
    structured_scalar_return_goto(function).is_some()
}

/// Resolve an empty goto chain ending in one indexed output write and a valueless return.
///
/// Requires the indexed parameter convention described at module level. The final block may compute
/// temps before its one output write, but nothing may follow that write. At least one goto is
/// required: a write/return block alone is not this shape. Every block must lie on the acyclic
/// chain; any mismatch returns `None`.
#[must_use]
pub fn structured_indexed_write_goto(function: &MirFunction) -> Option<super::MirBlockId> {
    let terminals = indexed_kernel_terminals(function)?;
    let target = straight_through_goto_target(function)?;
    if !matches!(target.terminator.kind, MirTerminatorKind::Return(None)) {
        return None;
    }
    if !block_writes_output(target, terminals.output, terminals.index) {
        return None;
    }
    Some(target.id)
}

/// Whether [`structured_indexed_write_goto`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_indexed_write_goto(function: &MirFunction) -> bool {
    structured_indexed_write_goto(function).is_some()
}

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

/// Whether [`structured_indexed_write_branch`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_indexed_write_branch(function: &MirFunction) -> bool {
    structured_indexed_write_branch(function).is_some()
}

/// Recognize an entry branch whose arms each write one output element and goto a common join.
///
/// Empty forwarding blocks are skipped. Each write arm permits temp assignments only before the
/// write. The join must return no value, but its statements are not inspected here. Neither are
/// entry statements. The returned arm IDs omit the join and any forwarding blocks, so consumers
/// needing those statements must consult the function. Empty unreachable remnants are allowed;
/// other unaccounted blocks or mismatches return `None`. Uses the indexed parameter convention
/// described at module level.
#[must_use]
pub fn structured_indexed_write_branch(
    function: &MirFunction,
) -> Option<StructuredIndexedWriteBranch> {
    let entry = function.blocks.first()?;
    let terminals = indexed_kernel_terminals(function)?;
    let MirTerminatorKind::Branch {
        then_block,
        else_block,
        ..
    } = &entry.terminator.kind
    else {
        return None;
    };

    let mut branch_blocks = BTreeSet::new();
    branch_blocks.insert(entry.id);
    let then_block = indexed_output_write_target(
        function,
        *then_block,
        terminals.output,
        terminals.index,
        &mut branch_blocks,
    )?
    .id;
    let else_block = indexed_output_write_target(
        function,
        *else_block,
        terminals.output,
        terminals.index,
        &mut branch_blocks,
    )?
    .id;
    let join = shared_output_join(function, &[then_block, else_block])?;
    if !matches!(join.terminator.kind, MirTerminatorKind::Return(None)) {
        return None;
    }
    if !function.blocks.iter().all(|block| {
        branch_blocks.contains(&block.id)
            || block.id == join.id
            || (block.statements.is_empty()
                && matches!(block.terminator.kind, MirTerminatorKind::Unreachable))
    }) {
        return None;
    }

    Some(StructuredIndexedWriteBranch {
        then_block,
        else_block,
    })
}

/// Whether [`structured_indexed_write_switch`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_indexed_write_switch(function: &MirFunction) -> bool {
    structured_indexed_write_switch(function).is_some()
}

/// Recognize a switch whose arms each write one output element before a shared return.
///
/// Requires nonempty boolean, signed-integer, or unsigned-integer cases and the indexed parameter
/// convention described at module level. Empty forwarding blocks are skipped; resolved case order
/// is preserved. Arm temps must precede the one output write. The common join must return no value;
/// its statements and entry statements are not inspected. Different cases may resolve to the same
/// arm, including the default. Empty unreachable remnants are allowed. Any other shape returns
/// `None`.
#[must_use]
pub fn structured_indexed_write_switch(
    function: &MirFunction,
) -> Option<StructuredIndexedWriteSwitch> {
    let entry = function.blocks.first()?;
    let terminals = indexed_kernel_terminals(function)?;
    let MirTerminatorKind::Switch { cases, default, .. } = &entry.terminator.kind else {
        return None;
    };
    if cases.is_empty()
        || !cases
            .iter()
            .all(|case| is_switch_case_constant(&case.value))
    {
        return None;
    }

    let mut switch_blocks = BTreeSet::new();
    switch_blocks.insert(entry.id);
    let mut targets = Vec::with_capacity(cases.len() + 1);
    let mut resolved_cases = Vec::with_capacity(cases.len());
    for case in cases {
        let target = indexed_output_write_target(
            function,
            case.target,
            terminals.output,
            terminals.index,
            &mut switch_blocks,
        )?
        .id;
        targets.push(target);
        resolved_cases.push(MirSwitchCase {
            value: case.value.clone(),
            target,
        });
    }
    let default = indexed_output_write_target(
        function,
        *default,
        terminals.output,
        terminals.index,
        &mut switch_blocks,
    )?
    .id;
    targets.push(default);
    let join = shared_output_join(function, &targets)?;
    if !matches!(join.terminator.kind, MirTerminatorKind::Return(None)) {
        return None;
    }

    if !function.blocks.iter().all(|block| {
        switch_blocks.contains(&block.id)
            || block.id == join.id
            || (block.statements.is_empty()
                && matches!(block.terminator.kind, MirTerminatorKind::Unreachable))
    }) {
        return None;
    }

    Some(StructuredIndexedWriteSwitch {
        cases: resolved_cases,
        default,
    })
}

/// Whether [`structured_indexed_value_join_branch`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_indexed_value_join_branch(function: &MirFunction) -> bool {
    structured_indexed_value_join_branch(function).is_some()
}

/// Recognize branch arms that select a local, then copy it to the indexed output in a join.
///
/// Each resolved arm assigns the selected local once, with optional temp assignments before it, and
/// jumps to the common join. The join must contain exactly the output write from that local and
/// return no value. Requires the indexed parameter convention described at module level. Empty
/// forwarding chains are allowed; any extra block or mismatch returns `None`. Entry statements
/// are not inspected, and both branch edges may resolve to the same assigning arm.
#[must_use]
pub fn structured_indexed_value_join_branch(
    function: &MirFunction,
) -> Option<StructuredIndexedValueJoinBranch> {
    let entry = function.blocks.first()?;
    let terminals = indexed_kernel_terminals(function)?;
    let MirTerminatorKind::Branch {
        then_block,
        else_block,
        ..
    } = &entry.terminator.kind
    else {
        return None;
    };

    let mut branch_blocks = BTreeSet::new();
    branch_blocks.insert(entry.id);
    let then_block = value_join_assignment_target(function, *then_block, &mut branch_blocks)?;
    let else_block = value_join_assignment_target(function, *else_block, &mut branch_blocks)?;
    let join = shared_output_join(function, &[then_block.id, else_block.id])?;
    let join_local = join_writes_output_from_local(join, terminals.output, terminals.index)?;
    if !branch_arm_assigns_local(then_block, join_local, join.id)
        || !branch_arm_assigns_local(else_block, join_local, join.id)
    {
        return None;
    }
    if !function
        .blocks
        .iter()
        .all(|block| branch_blocks.contains(&block.id) || block.id == join.id)
    {
        return None;
    }

    Some(StructuredIndexedValueJoinBranch {
        then_block: then_block.id,
        else_block: else_block.id,
        join_block: join.id,
        join_local,
    })
}

/// Whether [`structured_value_join_branch`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_value_join_branch(function: &MirFunction) -> bool {
    structured_value_join_branch(function).is_some()
}

/// Recognize a single-parameter branch whose arms assign a common returned local.
///
/// Arms may have empty forwarding chains and temp assignments before their single local write. The
/// join must return that unprojected local; its statements are not inspected. Entry statements are
/// also unrestricted here. Every block must belong to the shape; otherwise returns `None`.
#[must_use]
pub fn structured_value_join_branch(function: &MirFunction) -> Option<StructuredValueJoinBranch> {
    let entry = function.blocks.first()?;
    let [_] = function.params.as_slice() else {
        return None;
    };
    let MirTerminatorKind::Branch {
        then_block,
        else_block,
        ..
    } = &entry.terminator.kind
    else {
        return None;
    };

    let mut branch_blocks = BTreeSet::new();
    branch_blocks.insert(entry.id);
    let then_block = value_join_assignment_target(function, *then_block, &mut branch_blocks)?;
    let else_block = value_join_assignment_target(function, *else_block, &mut branch_blocks)?;
    let join = shared_output_join(function, &[then_block.id, else_block.id])?;
    let MirTerminatorKind::Return(Some(MirOperand::Place(join_place))) = &join.terminator.kind
    else {
        return None;
    };
    let join_local = local_place_id(join_place)?;
    if !branch_arm_assigns_local(then_block, join_local, join.id)
        || !branch_arm_assigns_local(else_block, join_local, join.id)
    {
        return None;
    }
    if !function
        .blocks
        .iter()
        .all(|block| branch_blocks.contains(&block.id) || block.id == join.id)
    {
        return None;
    }

    Some(StructuredValueJoinBranch {
        then_block: then_block.id,
        else_block: else_block.id,
        join_block: join.id,
        join_local,
    })
}

/// Whether [`structured_scalar_switch`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_scalar_switch(function: &MirFunction) -> bool {
    structured_scalar_switch(function).is_some()
}

/// Recognize a single-parameter switch with nonempty scalar cases and value-returning arms.
///
/// Cases must be boolean, signed-integer, or unsigned-integer constants. Resolves empty goto
/// chains, permits temp assignments in return blocks, and preserves case order. Empty unreachable
/// remnants are allowed. Entry statements and return types are not checked; any other shape
/// mismatch returns `None`.
#[must_use]
pub fn structured_scalar_switch(function: &MirFunction) -> Option<StructuredScalarSwitch> {
    let entry = function.blocks.first()?;
    let [_] = function.params.as_slice() else {
        return None;
    };
    let MirTerminatorKind::Switch { cases, default, .. } = &entry.terminator.kind else {
        return None;
    };
    if cases.is_empty()
        || !cases
            .iter()
            .all(|case| is_switch_case_constant(&case.value))
    {
        return None;
    }

    let mut switch_blocks = BTreeSet::new();
    switch_blocks.insert(entry.id);
    let mut resolved_cases = Vec::with_capacity(cases.len());
    for case in cases {
        let target = scalar_return_target(function, case.target, &mut switch_blocks)?.id;
        resolved_cases.push(MirSwitchCase {
            value: case.value.clone(),
            target,
        });
    }
    let default = scalar_return_target(function, *default, &mut switch_blocks)?.id;

    if !function.blocks.iter().all(|block| {
        switch_blocks.contains(&block.id)
            || (block.statements.is_empty()
                && matches!(block.terminator.kind, MirTerminatorKind::Unreachable))
    }) {
        return None;
    }

    Some(StructuredScalarSwitch {
        cases: resolved_cases,
        default,
    })
}

/// Whether [`structured_scalar_loop`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_scalar_loop(function: &MirFunction) -> bool {
    structured_scalar_loop(function).is_some()
}

/// Whether [`structured_scalar_loop_break`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_scalar_loop_break(function: &MirFunction) -> bool {
    structured_scalar_loop_break(function).is_some()
}

/// Whether [`structured_scalar_loop_continue`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_scalar_loop_continue(function: &MirFunction) -> bool {
    structured_scalar_loop_continue(function).is_some()
}

/// Whether [`structured_nested_scalar_loop_branch`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_nested_scalar_loop_branch(function: &MirFunction) -> bool {
    structured_nested_scalar_loop_branch(function).is_some()
}

/// Whether [`structured_nested_indexed_write_loop_branch`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_nested_indexed_write_loop_branch(function: &MirFunction) -> bool {
    structured_nested_indexed_write_loop_branch(function).is_some()
}

/// Whether [`structured_nested_indexed_write_loop_break`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_nested_indexed_write_loop_break(function: &MirFunction) -> bool {
    structured_nested_indexed_write_loop_break(function).is_some()
}

/// Whether [`structured_nested_indexed_write_loop_continue`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_nested_indexed_write_loop_continue(function: &MirFunction) -> bool {
    structured_nested_indexed_write_loop_continue(function).is_some()
}

/// Whether [`structured_indexed_write_loop`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_indexed_write_loop(function: &MirFunction) -> bool {
    structured_indexed_write_loop(function).is_some()
}

/// Whether [`structured_indexed_write_loop_break`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_indexed_write_loop_break(function: &MirFunction) -> bool {
    structured_indexed_write_loop_break(function).is_some()
}

/// Whether [`structured_indexed_write_loop_continue`] recognizes this function.
///
/// Returns `false` for every shape rejected by that recognizer; emits no diagnostic.
#[must_use]
pub fn is_structured_indexed_write_loop_continue(function: &MirFunction) -> bool {
    structured_indexed_write_loop_continue(function).is_some()
}

/// Recognize a single-parameter scalar loop whose body can break directly to its return.
///
/// Uses the entry initialization, mutable-state update, and empty exit rules of
/// [`structured_scalar_loop`]. The body contains only temp assignments and branches on true to an
/// empty break block, otherwise to an updating continuation. Returns `None` on mismatch.
#[must_use]
pub fn structured_scalar_loop_break(function: &MirFunction) -> Option<StructuredLoopControl> {
    structured_scalar_loop_control(function, LoopControlKind::Break)
}

/// Recognize a single-parameter scalar loop whose body can skip its updating continuation.
///
/// As in [`structured_scalar_loop_break`], except the empty true-arm control block jumps to the
/// condition, not the exit. This continue path does not itself update state. Returns `None` on
/// mismatch; the matcher does not prove termination.
#[must_use]
pub fn structured_scalar_loop_continue(function: &MirFunction) -> Option<StructuredLoopControl> {
    structured_scalar_loop_control(function, LoopControlKind::Continue)
}

/// Recognize an indexed-write loop with a true-arm break and a common writing/updating tail.
///
/// Uses the indexed convention and entry/exit rules of [`structured_indexed_write_loop`]. The body
/// permits only temp assignments before branching to an empty break-to-exit block or the
/// continuation. The continuation writes output once and updates state once, in either order, then
/// retests. Returns `None` on mismatch; empty unreachable remnants are allowed.
#[must_use]
pub fn structured_indexed_write_loop_break(
    function: &MirFunction,
) -> Option<StructuredLoopControl> {
    structured_indexed_write_loop_control(function, LoopControlKind::Break)
}

/// Recognize an indexed-write loop with a true-arm continue that skips writing and updating.
///
/// Like [`structured_indexed_write_loop_break`], but the empty control block jumps directly to the
/// condition. Returns `None` on mismatch; termination is not established.
#[must_use]
pub fn structured_indexed_write_loop_continue(
    function: &MirFunction,
) -> Option<StructuredLoopControl> {
    structured_indexed_write_loop_control(function, LoopControlKind::Continue)
}

/// Recognize the fixed eight-block indexed loop with a nested break branch.
///
/// Requires vector order: entry, condition, body, exit, nested branch, continuation, control,
/// nested update. The outer true edge selects the nested branch; its true edge breaks to exit, its
/// false edge updates state before joining the continuation. The continuation writes output before
/// updating state and retesting. Uses the indexed parameter convention and a mutable
/// entry-initialized local. Exit is an empty valueless return; any mismatch returns `None`.
#[must_use]
pub fn structured_nested_indexed_write_loop_break(
    function: &MirFunction,
) -> Option<StructuredNestedLoopControl> {
    structured_nested_indexed_write_loop_control(function, LoopControlKind::Break)
}

/// Recognize the fixed eight-block indexed loop with a nested continue branch.
///
/// Uses the ordering and update rules of [`structured_nested_indexed_write_loop_break`], except the
/// empty control block jumps to the condition. That path skips both the nested update and the
/// output-writing continuation. Returns `None` on mismatch, without proving termination.
#[must_use]
pub fn structured_nested_indexed_write_loop_continue(
    function: &MirFunction,
) -> Option<StructuredNestedLoopControl> {
    structured_nested_indexed_write_loop_control(function, LoopControlKind::Continue)
}

/// Recognize a scalar loop with an optional state update before its unconditional update.
///
/// Requires one parameter and exactly six blocks in vector order: entry, condition, body, exit,
/// then, continuation. Entry initializes one mutable non-parameter local; condition and body allow
/// only temp assignments. The body true arm updates state and joins continuation; false skips that
/// update. Continuation updates state and retests; exit is empty and returns the local. No
/// forwarding or detached blocks are allowed. Any mismatch returns `None`.
pub fn structured_nested_scalar_loop_branch(
    function: &MirFunction,
) -> Option<StructuredNestedScalarLoop> {
    // These positions are part of this restricted shape, unlike the ID-based lookup used by
    // the non-nested loop matchers. Do not infer support for arbitrary reordered CFGs here.
    let [entry, condition, body, exit, then_block, continuation] = function.blocks.as_slice()
    else {
        return None;
    };
    let [param] = function.params.as_slice() else {
        return None;
    };
    let loop_local = entry_loop_local(entry, param.local)?;
    if !function
        .locals
        .iter()
        .any(|local| local.id == loop_local && local.mutable)
    {
        return None;
    }
    let MirTerminatorKind::Goto(condition_target) = entry.terminator.kind else {
        return None;
    };
    if condition_target != condition.id || !condition.statements.iter().all(is_temp_assignment) {
        return None;
    }
    let MirTerminatorKind::Branch {
        then_block: loop_body,
        else_block,
        ..
    } = condition.terminator.kind
    else {
        return None;
    };
    if loop_body != body.id || else_block != exit.id {
        return None;
    }
    if !body_branches_to_loop_control(body, then_block.id, continuation.id) {
        return None;
    }
    if !body_updates_loop_local(then_block, loop_local)
        || !matches!(then_block.terminator.kind, MirTerminatorKind::Goto(target) if target == continuation.id)
    {
        return None;
    }
    if !body_updates_loop_local(continuation, loop_local)
        || !matches!(continuation.terminator.kind, MirTerminatorKind::Goto(target) if target == condition.id)
    {
        return None;
    }
    if !exit.statements.is_empty()
        || !matches!(
            &exit.terminator.kind,
            MirTerminatorKind::Return(Some(MirOperand::Place(place)))
                if is_local_place(place, loop_local)
        )
    {
        return None;
    }

    Some(StructuredNestedScalarLoop {
        local: loop_local,
        condition_block: condition.id,
        body_block: body.id,
        exit_block: exit.id,
        then_block: then_block.id,
        continuation_block: continuation.id,
    })
}

/// Recognize the fixed six-block indexed loop with an optional extra state update.
///
/// Uses the block ordering and edges of [`structured_nested_scalar_loop_branch`], with the indexed
/// parameter convention described at module level. The continuation writes output before updating
/// state; the empty exit returns no value. Any mismatch returns `None`.
pub fn structured_nested_indexed_write_loop_branch(
    function: &MirFunction,
) -> Option<StructuredNestedScalarLoop> {
    let [entry, condition, body, exit, then_block, continuation] = function.blocks.as_slice()
    else {
        return None;
    };
    let terminals = indexed_kernel_terminals(function)?;
    let loop_local = entry_loop_local(entry, terminals.index)?;
    if !function
        .locals
        .iter()
        .any(|local| local.id == loop_local && local.mutable)
    {
        return None;
    }
    let MirTerminatorKind::Goto(condition_target) = entry.terminator.kind else {
        return None;
    };
    if condition_target != condition.id || !condition.statements.iter().all(is_temp_assignment) {
        return None;
    }
    let MirTerminatorKind::Branch {
        then_block: loop_body,
        else_block,
        ..
    } = condition.terminator.kind
    else {
        return None;
    };
    if loop_body != body.id || else_block != exit.id {
        return None;
    }
    if !body_branches_to_loop_control(body, then_block.id, continuation.id) {
        return None;
    }
    if !body_updates_loop_local(then_block, loop_local)
        || !matches!(then_block.terminator.kind, MirTerminatorKind::Goto(target) if target == continuation.id)
    {
        return None;
    }
    if !body_writes_output_then_updates_loop_local(
        continuation,
        terminals.output,
        terminals.index,
        loop_local,
    ) || !matches!(continuation.terminator.kind, MirTerminatorKind::Goto(target) if target == condition.id)
    {
        return None;
    }
    if !exit.statements.is_empty()
        || !matches!(exit.terminator.kind, MirTerminatorKind::Return(None))
    {
        return None;
    }

    Some(StructuredNestedScalarLoop {
        local: loop_local,
        condition_block: condition.id,
        body_block: body.id,
        exit_block: exit.id,
        then_block: then_block.id,
        continuation_block: continuation.id,
    })
}

/// Share the fixed nested-loop topology; only the empty control block's target differs.
fn structured_nested_indexed_write_loop_control(
    function: &MirFunction,
    control_kind: LoopControlKind,
) -> Option<StructuredNestedLoopControl> {
    let [
        entry,
        condition,
        body,
        exit,
        nested_branch,
        continuation,
        control_block,
        nested_update,
    ] = function.blocks.as_slice()
    else {
        return None;
    };
    let terminals = indexed_kernel_terminals(function)?;
    let loop_local = entry_loop_local(entry, terminals.index)?;
    if !function
        .locals
        .iter()
        .any(|local| local.id == loop_local && local.mutable)
    {
        return None;
    }
    let MirTerminatorKind::Goto(condition_target) = entry.terminator.kind else {
        return None;
    };
    if condition_target != condition.id || !condition.statements.iter().all(is_temp_assignment) {
        return None;
    }
    let MirTerminatorKind::Branch {
        then_block: loop_body,
        else_block,
        ..
    } = condition.terminator.kind
    else {
        return None;
    };
    if loop_body != body.id || else_block != exit.id {
        return None;
    }
    if !body_branches_to_loop_control(body, nested_branch.id, continuation.id) {
        return None;
    }
    if !body_branches_to_loop_control(nested_branch, control_block.id, nested_update.id) {
        return None;
    }
    let control_target = match control_kind {
        LoopControlKind::Break => exit.id,
        LoopControlKind::Continue => condition.id,
    };
    if !control_block.statements.is_empty()
        || !matches!(control_block.terminator.kind, MirTerminatorKind::Goto(target) if target == control_target)
    {
        return None;
    }
    if !body_updates_loop_local(nested_update, loop_local)
        || !matches!(nested_update.terminator.kind, MirTerminatorKind::Goto(target) if target == continuation.id)
    {
        return None;
    }
    if !body_writes_output_then_updates_loop_local(
        continuation,
        terminals.output,
        terminals.index,
        loop_local,
    ) || !matches!(continuation.terminator.kind, MirTerminatorKind::Goto(target) if target == condition.id)
    {
        return None;
    }
    if !exit.statements.is_empty()
        || !matches!(exit.terminator.kind, MirTerminatorKind::Return(None))
    {
        return None;
    }

    Some(StructuredNestedLoopControl {
        local: loop_local,
        condition_block: condition.id,
        body_block: body.id,
        exit_block: exit.id,
        nested_branch_block: nested_branch.id,
        control_block: control_block.id,
        nested_update_block: nested_update.id,
        continuation_block: continuation.id,
    })
}

/// Recognize scalar break/continue with one shared topology and exhaustive block accounting.
fn structured_scalar_loop_control(
    function: &MirFunction,
    control_kind: LoopControlKind,
) -> Option<StructuredLoopControl> {
    let entry = function.blocks.first()?;
    let [param] = function.params.as_slice() else {
        return None;
    };
    let mut loop_blocks = BTreeSet::new();
    let loop_local = entry_loop_local(entry, param.local)?;
    if !function
        .locals
        .iter()
        .any(|local| local.id == loop_local && local.mutable)
    {
        return None;
    }
    let condition = loop_entry_condition_target(function, entry, &mut loop_blocks)?;
    if !condition.statements.iter().all(is_temp_assignment) {
        return None;
    }
    let MirTerminatorKind::Branch {
        then_block,
        else_block,
        ..
    } = condition.terminator.kind
    else {
        return None;
    };
    let body = function.block_by_id(then_block)?;
    let exit = function.block_by_id(else_block)?;
    loop_blocks.insert(body.id);
    loop_blocks.insert(exit.id);
    let MirTerminatorKind::Branch {
        then_block: control_block_id,
        else_block: continuation_id,
        ..
    } = body.terminator.kind
    else {
        return None;
    };
    let control_block = function.block_by_id(control_block_id)?;
    let continuation = function.block_by_id(continuation_id)?;
    loop_blocks.insert(control_block.id);
    loop_blocks.insert(continuation.id);
    if !body_branches_to_loop_control(body, control_block.id, continuation.id) {
        return None;
    }
    let control_target = match control_kind {
        LoopControlKind::Break => exit.id,
        LoopControlKind::Continue => condition.id,
    };
    if !control_block.statements.is_empty()
        || !matches!(control_block.terminator.kind, MirTerminatorKind::Goto(target) if target == control_target)
    {
        return None;
    }
    if !body_updates_loop_local(continuation, loop_local)
        || !matches!(continuation.terminator.kind, MirTerminatorKind::Goto(target) if target == condition.id)
    {
        return None;
    }
    if !exit.statements.is_empty()
        || !matches!(
            &exit.terminator.kind,
            MirTerminatorKind::Return(Some(MirOperand::Place(place)))
                if is_local_place(place, loop_local)
        )
    {
        return None;
    }
    if !function
        .blocks
        .iter()
        .all(|block| loop_blocks.contains(&block.id) || is_empty_unreachable_block(block))
    {
        return None;
    }

    Some(StructuredLoopControl {
        local: loop_local,
        condition_block: condition.id,
        body_block: body.id,
        exit_block: exit.id,
        control_block: control_block.id,
        continuation_block: continuation.id,
    })
}

/// Apply break/continue topology to an indexed writer; the non-control tail writes and updates.
fn structured_indexed_write_loop_control(
    function: &MirFunction,
    control_kind: LoopControlKind,
) -> Option<StructuredLoopControl> {
    let entry = function.blocks.first()?;
    let terminals = indexed_kernel_terminals(function)?;
    let mut loop_blocks = BTreeSet::new();
    let loop_local = entry_loop_local(entry, terminals.index)?;
    if !function
        .locals
        .iter()
        .any(|local| local.id == loop_local && local.mutable)
    {
        return None;
    }
    let condition = loop_entry_condition_target(function, entry, &mut loop_blocks)?;
    if !condition.statements.iter().all(is_temp_assignment) {
        return None;
    }
    let MirTerminatorKind::Branch {
        then_block,
        else_block,
        ..
    } = condition.terminator.kind
    else {
        return None;
    };
    let body = function.block_by_id(then_block)?;
    let exit = function.block_by_id(else_block)?;
    loop_blocks.insert(body.id);
    loop_blocks.insert(exit.id);
    let MirTerminatorKind::Branch {
        then_block: control_block_id,
        else_block: continuation_id,
        ..
    } = body.terminator.kind
    else {
        return None;
    };
    let control_block = function.block_by_id(control_block_id)?;
    let continuation = function.block_by_id(continuation_id)?;
    loop_blocks.insert(control_block.id);
    loop_blocks.insert(continuation.id);
    if !body_branches_to_loop_control(body, control_block.id, continuation.id) {
        return None;
    }
    let control_target = match control_kind {
        LoopControlKind::Break => exit.id,
        LoopControlKind::Continue => condition.id,
    };
    if !control_block.statements.is_empty()
        || !matches!(control_block.terminator.kind, MirTerminatorKind::Goto(target) if target == control_target)
    {
        return None;
    }
    if !body_writes_output_and_updates_loop_local(
        continuation,
        terminals.output,
        terminals.index,
        loop_local,
    ) || !matches!(continuation.terminator.kind, MirTerminatorKind::Goto(target) if target == condition.id)
    {
        return None;
    }
    if !exit.statements.is_empty()
        || !matches!(exit.terminator.kind, MirTerminatorKind::Return(None))
    {
        return None;
    }
    if !function
        .blocks
        .iter()
        .all(|block| loop_blocks.contains(&block.id) || is_empty_unreachable_block(block))
    {
        return None;
    }

    Some(StructuredLoopControl {
        local: loop_local,
        condition_block: condition.id,
        body_block: body.id,
        exit_block: exit.id,
        control_block: control_block.id,
        continuation_block: continuation.id,
    })
}

/// Recognize a loop that writes output once and updates one mutable state local per iteration.
///
/// Uses the indexed parameter convention described at module level. Entry assigns one non-index
/// local, which must appear as mutable in the local table, plus optional temp assignments. Empty
/// entry forwarding blocks are skipped. Condition permits only temp assignments, then branches to
/// body on true or exit on false. Body writes output and updates state in either order, with temps
/// interspersed, and jumps to condition. Exit is an empty valueless return. Extra blocks must be
/// empty and unreachable; other mismatches return `None`. No progress is proved.
pub fn structured_indexed_write_loop(function: &MirFunction) -> Option<StructuredScalarLoop> {
    let entry = function.blocks.first()?;
    let terminals = indexed_kernel_terminals(function)?;
    let mut loop_blocks = BTreeSet::new();
    let loop_local = entry_loop_local(entry, terminals.index)?;
    if !function
        .locals
        .iter()
        .any(|local| local.id == loop_local && local.mutable)
    {
        return None;
    }
    let condition = loop_entry_condition_target(function, entry, &mut loop_blocks)?;
    if !condition.statements.iter().all(is_temp_assignment) {
        return None;
    }
    let MirTerminatorKind::Branch {
        then_block,
        else_block,
        ..
    } = condition.terminator.kind
    else {
        return None;
    };
    let body = function.block_by_id(then_block)?;
    let exit = function.block_by_id(else_block)?;
    loop_blocks.insert(body.id);
    loop_blocks.insert(exit.id);
    if !body_writes_output_and_updates_loop_local(
        body,
        terminals.output,
        terminals.index,
        loop_local,
    ) || !matches!(body.terminator.kind, MirTerminatorKind::Goto(target) if target == condition.id)
    {
        return None;
    }
    if !exit.statements.is_empty()
        || !matches!(exit.terminator.kind, MirTerminatorKind::Return(None))
    {
        return None;
    }
    if !function
        .blocks
        .iter()
        .all(|block| loop_blocks.contains(&block.id) || is_empty_unreachable_block(block))
    {
        return None;
    }

    Some(StructuredScalarLoop {
        local: loop_local,
        condition_block: condition.id,
        body_block: body.id,
        exit_block: exit.id,
    })
}

/// Recognize a single-parameter loop updating one mutable local and returning it on exit.
///
/// Entry assigns one non-parameter local, which must appear as mutable in the local table, plus
/// optional temp assignments. Empty entry forwarding blocks are skipped. Condition permits only
/// temp assignments and branches to body on true or exit on false. Body updates the local once,
/// with optional temps, then jumps back. Exit is empty and returns the unprojected local. Extra
/// blocks must be empty and unreachable; any mismatch returns `None`. Update arithmetic and
/// termination are not checked.
pub fn structured_scalar_loop(function: &MirFunction) -> Option<StructuredScalarLoop> {
    let entry = function.blocks.first()?;
    let [param] = function.params.as_slice() else {
        return None;
    };
    let mut loop_blocks = BTreeSet::new();
    let loop_local = entry_loop_local(entry, param.local)?;
    if !function
        .locals
        .iter()
        .any(|local| local.id == loop_local && local.mutable)
    {
        return None;
    }
    let condition = loop_entry_condition_target(function, entry, &mut loop_blocks)?;
    if !condition.statements.iter().all(is_temp_assignment) {
        return None;
    }
    let MirTerminatorKind::Branch {
        then_block,
        else_block,
        ..
    } = condition.terminator.kind
    else {
        return None;
    };
    let body = function.block_by_id(then_block)?;
    let exit = function.block_by_id(else_block)?;
    loop_blocks.insert(body.id);
    loop_blocks.insert(exit.id);
    if !body_updates_loop_local(body, loop_local)
        || !matches!(body.terminator.kind, MirTerminatorKind::Goto(target) if target == condition.id)
    {
        return None;
    }
    if !exit.statements.is_empty()
        || !matches!(
            &exit.terminator.kind,
            MirTerminatorKind::Return(Some(MirOperand::Place(place)))
                if is_local_place(place, loop_local)
        )
    {
        return None;
    }
    if !function
        .blocks
        .iter()
        .all(|block| loop_blocks.contains(&block.id) || is_empty_unreachable_block(block))
    {
        return None;
    }

    Some(StructuredScalarLoop {
        local: loop_local,
        condition_block: condition.id,
        body_block: body.id,
        exit_block: exit.id,
    })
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
