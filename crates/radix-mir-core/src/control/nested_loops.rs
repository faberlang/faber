//! Structured nested-loop shape recognizers.

use super::*;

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
