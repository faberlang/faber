//! Entry and directed iterator emission for stepped reduction ranges.
use super::ExprEmitter;
use super::trap_form::{self, TrapKind};
use crate::runtime_spelling::runtime_helper;
use crate::scratch::Scratch;
use radix_codegen_shared::{CodegenError, runtime_api::TRAP_RAISE};
use radix_hir::{HirExpression, HirRangeKind, HirRangeStepFact};

/// Emits the entry contract and iterator of a stepped reduction range.
///
/// Direction comes from the written head, so an inverted
/// explicit tail (`10 ‥ 0`) admits nothing and never walks backwards.
pub(super) fn emit_stepped_range_entry(
    emitter: &mut ExprEmitter<'_, '_>,
    entry: (
        &HirExpression,
        &HirExpression,
        &HirExpression,
        HirRangeStepFact,
        HirRangeKind,
        bool,
        String,
    ),
    element_rust: &str,
) -> Result<Option<String>, CodegenError> {
    let (start, end, step, fact, kind, descending, step_rust) = entry;
    // Entry contract (range ruling): the written operands bind once, in
    // source order, and the step traps `RangeStep` before any interval
    // value exists — a folded nonpositive step replaces the (possibly
    // unsigned) constructor with the diverging trap, and an unknown one
    // is tested for positivity in its own resolved type before any
    // conversion, construction, emptiness shortcut or fold.
    let bound_start = emitter.codegen.scratch(Scratch::ReduceRangeStart);
    let bound_end = emitter.codegen.scratch(Scratch::ReduceRangeEnd);
    let bound_step = emitter.codegen.scratch(Scratch::ReduceRangeStep);
    emitter
        .writer
        .write(&format!("let {bound_start}: {element_rust} = "));
    emitter.expr_unwrapped(start)?;
    emitter
        .writer
        .write(&format!("; let {bound_end}: {element_rust} = "));
    emitter.expr_unwrapped(end)?;
    emitter
        .writer
        .write(&format!("; let {bound_step}: {step_rust} = "));
    emitter.expr_unwrapped(step)?;
    emitter.writer.write("; ");
    if fact == HirRangeStepFact::KnownNonpositive {
        // Known nonpositive: the operands have run once in source order;
        // the diverging trap is the whole reduction value.
        emitter.writer.write(&format!(
            "{}({}) }})",
            runtime_helper(&TRAP_RAISE),
            trap_form::kind(TrapKind::RangeStep),
        ));
        return Ok(None);
    }
    if fact == HirRangeStepFact::Unknown {
        emitter.writer.write(&trap_form::require(
            &format!("{bound_step} > 0"),
            TrapKind::RangeStep,
        ));
        emitter.writer.write("; ");
    }
    // Bias signed coordinates into unsigned order before stepping. Checked
    // arithmetic handles the entire u128 stride without wrapping at i128's
    // endpoints, including strides greater than i128::MAX.
    let cursor = emitter.codegen.scratch(Scratch::ReduceRangeCursor);
    let successor = emitter.codegen.scratch(Scratch::ReduceRangeSuccessor);
    let visited = emitter.codegen.scratch(Scratch::ReduceRangeVisit);
    let (first, advance, admission, limit) = match (descending, kind) {
        (true, HirRangeKind::Exclusive) => (
            format!("{bound_end}.checked_sub(1)"),
            "checked_sub",
            ">=",
            bound_start,
        ),
        (true, HirRangeKind::Inclusive) => (
            format!("Some({bound_end})"),
            "checked_sub",
            ">=",
            bound_start,
        ),
        (false, HirRangeKind::Exclusive) => (
            format!("Some({bound_start})"),
            "checked_add",
            "<",
            bound_end,
        ),
        (false, HirRangeKind::Inclusive) => (
            format!("Some({bound_start})"),
            "checked_add",
            "<=",
            bound_end,
        ),
    };
    let magnitude = if step_rust == "u128" {
        bound_step.clone()
    } else {
        format!("{bound_step} as u128")
    };
    if element_rust.starts_with('u') {
        return Ok(Some(format!(
            concat!(
                "std::iter::successors({first}.map(|v| v as u128), |&{cursor}| {{ ",
                "{cursor}.{advance}({magnitude}) }})",
                ".take_while(|&{visited}| {visited} {admission} {bound_end} as u128)"
            ),
            first = first,
            advance = advance,
            cursor = cursor,
            magnitude = magnitude,
            visited = visited,
            bound_end = limit,
            admission = admission
        )));
    }
    Ok(Some(format!(
        concat!(
            "std::iter::successors({first}.map(|v| v as i128), |&{cursor}| {{ ",
            "let {successor} = ({cursor} as u128) ^ (1_u128 << 127); ",
            "{successor}.{advance}({magnitude})",
            ".map(|__next| (__next ^ (1_u128 << 127)) as i128) }})",
            ".take_while(|&{visited}| {visited} {admission} {bound_end} as i128)"
        ),
        first = first,
        advance = advance,
        cursor = cursor,
        successor = successor,
        magnitude = magnitude,
        visited = visited,
        admission = admission,
        bound_end = limit
    )))
}
