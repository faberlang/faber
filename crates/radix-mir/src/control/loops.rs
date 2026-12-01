//! Structured loops shape recognizers.

use super::*;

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
