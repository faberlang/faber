//! Structured switch shape recognizers.

use super::*;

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
