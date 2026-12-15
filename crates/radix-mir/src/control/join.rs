//! Structured join shape recognizers.

use super::*;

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
