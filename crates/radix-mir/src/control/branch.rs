//! Structured branch shape recognizers.

use super::*;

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
