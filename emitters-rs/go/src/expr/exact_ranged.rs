//! Ranged integer stores for the Go backend (`policy<W, lo ‥ hi>`).
//!
//! A ranged cell rides its width's Go carrier; a read is the plain width. The
//! range applies once, when an exact value leaves the carrier into the cell:
//! `rt.ExactRanged[W]` intersects the inclusive ends with the carrier width
//! (a run-time size end past the width cannot enlarge the cell), traps on an
//! empty intersection under every policy, and then traps, wraps or clamps by
//! the policy. The ends are static literals or run-time size witnesses.

use super::convert::RangeExit;
use super::exact::{Policy, generate_exact_operand, go_string, store_text, wide_origin_tree};
use super::{CodegenError, GoCodegen, HirExpression, types};
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::runtime_api::{
    EXACT_ADD, EXACT_I, EXACT_RANGED, EXACT_RANGED_BIG, EXACT_SUB, EXACT_U,
};
use radix_diagnostics::DiagnosticArg;
use radix_hir::HirStoreSite;
use radix_types::{
    IndexExpr, IndexId, IntPolicy, NumericWidth, RuntimeExtentId, TypeId, TypeTable,
};

/// The inclusive ends of a ranged cell.
#[derive(Debug, Clone, Copy)]
pub(in crate::expr) enum SlotRange {
    /// Compile-time bounds; the checker keeps them inside the width.
    Static(i128, i128),
    /// Run-time size witnesses the store reads as values.
    Witness(IndexId, IndexId),
}

/// Whether an index term names a value a Go store can read.
fn readable(index: &IndexExpr) -> bool {
    matches!(
        index,
        IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::Affine { .. }
            | IndexExpr::Add { .. }
            | IndexExpr::Subtract { .. }
            | IndexExpr::Divide { .. }
    )
}

/// The policy, width and ends of a ranged cell type, through aliases; `None`
/// for a plain width or word, and for a wide width that has no Go carrier.
pub(in crate::expr) fn slot_range(
    types: &TypeTable,
    ty: TypeId,
) -> Option<(IntPolicy, NumericWidth, SlotRange)> {
    if let Some((policy, width, lo, hi)) = types.witness_ranged_parts(ty) {
        return (!width.is_wide_int()
            && width.integer_range().is_some()
            && readable(types.get_index(lo))
            && readable(types.get_index(hi)))
        .then_some((policy, width, SlotRange::Witness(lo, hi)));
    }
    if let Some((policy, width, lo, hi)) = types.ranged_int_parts(ty) {
        return (!width.is_wide_int()
            && width.integer_range().is_some()
            && lo >= i128::from(i64::MIN)
            && hi <= i128::from(u64::MAX))
        .then_some((policy, width, SlotRange::Static(lo, hi)));
    }
    None
}

/// The overflow policy of a ranged cell as the exact emitter spells it.
pub(in crate::expr) fn go_policy(policy: IntPolicy) -> Policy {
    match policy {
        IntPolicy::Trapping => Policy::Trapping,
        IntPolicy::Wrapping => Policy::Wrapping,
        IntPolicy::Saturating => Policy::Saturating,
    }
}

/// The `rt.Exact*` value of a static end.
fn static_bound(value: i128) -> String {
    if value < 0 {
        format!("rt.ExactI({value})")
    } else {
        format!("rt.ExactU({value})")
    }
}

/// One witness end as a Go `int64` expression: a literal, a size parameter, a
/// scalar `let size N ← …` binding, or an affine, sum, difference or exact
/// divide over those. `None` when the end has no Go value.
///
/// While a call's witness-ended parameter store is emitted, a size parameter
/// the call's resolved row binds reads as the call's size argument: a callee
/// `size N` is the sibling tensor argument's extent, never a same-named size
/// binding of the enclosing function. That argument is already a term of the
/// caller's scope, so it is read without the row.
fn witness_term(codegen: &GoCodegen<'_>, index: IndexId, depth: usize) -> Option<String> {
    read_term(codegen, index, depth, true)
}

/// [`witness_term`] with `callee_row` saying whether a size parameter the
/// active call's row binds still reads as the call's size argument; the
/// substituted argument itself is a term of the caller's scope, so its own
/// size parameters keep the caller's bindings.
fn read_term(
    codegen: &GoCodegen<'_>,
    index: IndexId,
    depth: usize,
    callee_row: bool,
) -> Option<String> {
    if depth > 64 {
        return None;
    }
    if callee_row
        && let IndexExpr::Param(param) = codegen.types.get_index(index)
        && let Some(witness) = codegen.call_size_binding(*param)
    {
        return read_term(codegen, witness, 0, false);
    }
    let term = |index: IndexId| read_term(codegen, index, depth + 1, callee_row);
    Some(match codegen.types.get_index(index) {
        IndexExpr::Literal(value) => format!("int64({})", i64::try_from(*value).ok()?),
        IndexExpr::Param(param) => {
            let binding = codegen.size_bindings.borrow().get(param).cloned();
            let name = binding
                .filter(|(_, whole)| !whole)
                .map(|(name, _)| name)
                .or_else(|| codegen.size_witness_local_named(codegen.resolve_symbol(*param)))?;
            format!("int64({name})")
        }
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(def)) => {
            format!("int64({})", codegen.resolve_def(*def))
        }
        IndexExpr::Affine { base, offset } => match *offset {
            0 => term(*base)?,
            offset => format!("({} + {offset})", term(*base)?),
        },
        IndexExpr::Add { lhs, rhs } => format!("({} + {})", term(*lhs)?, term(*rhs)?),
        IndexExpr::Subtract { lhs, rhs } => format!("({} - {})", term(*lhs)?, term(*rhs)?),
        IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            format!("({} / {divisor})", term(*numerator)?)
        }
        _ => return None,
    })
}

/// Emit `source` as the value entering a ranged cell. Bounds of this cell were
/// already read, including a callee parameter's substituted sizes. The source
/// is a caller expression: a nested conversion must see the caller's size
/// bindings, not the active call's row.
fn emit_ranged_source(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    big: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let previous = codegen.replace_call_size_row(None);
    let emitted = if big {
        super::inf::write_operand(codegen, source, writer)
    } else {
        generate_exact_operand(codegen, source, writer)
    };
    codegen.replace_call_size_row(previous);
    emitted
}

/// The ends of a ranged cell as `rt.ExactX` values; the error names an end
/// that has no Go value, so the store refuses rather than skip its check.
fn bound_texts(
    codegen: &GoCodegen<'_>,
    range: SlotRange,
) -> Result<(String, String), CodegenError> {
    let missing = || {
        CodegenError::not_yet(
            "a range ended by a size witness has no Go value for one of its ends",
            vec![DiagnosticArg::new("issue", "go_ranged_witness_end_not_yet")],
        )
    };
    Ok(match range {
        SlotRange::Static(lo, hi) => (static_bound(lo), static_bound(hi)),
        SlotRange::Witness(lo, hi) => (
            format!(
                "rt.ExactI({})",
                witness_term(codegen, lo, 0).ok_or_else(missing)?
            ),
            format!(
                "rt.ExactI({})",
                witness_term(codegen, hi, 0).ok_or_else(missing)?
            ),
        ),
    })
}

/// The cell name a trap spells: the width marker when a static range is the
/// whole width, `trapping<W, lo‥hi>` for a static part of it, and
/// `policy<W, witness range>` when a size witness ends the range.
fn trap_name(policy: IntPolicy, width: NumericWidth, range: SlotRange) -> String {
    match range {
        SlotRange::Static(lo, hi) if width.integer_range() == Some((lo, hi)) => {
            width.faber_marker().into_owned()
        }
        SlotRange::Static(lo, hi) => format!("trapping<{}, {lo}‥{}>", width.faber_marker(), hi + 1),
        SlotRange::Witness(..) => {
            format!("{}<{}, witness range>", policy.word(), width.faber_marker())
        }
    }
}

/// The arguments of `rt.ExactRanged[W]` after the value: the ends `lo` and
/// `hi`, the policy code (`0` traps, `1` wraps, `2` clamps), the trap name,
/// the position phrase and the inferred-slot note.
fn ranged_arguments(
    policy: IntPolicy,
    width: NumericWidth,
    range: SlotRange,
    lo: &str,
    hi: &str,
    position: &str,
    extra: &str,
) -> Result<String, CodegenError> {
    let code = match policy {
        IntPolicy::Trapping => 0,
        IntPolicy::Wrapping => 1,
        IntPolicy::Saturating => 2,
    };
    let name = trap_name(policy, width, range);
    let mut out = format!(
        "{lo}, {hi}, {code}, {}, {}",
        go_string(&name),
        go_string(position)
    );
    if !extra.is_empty() {
        out.push_str(&format!(", {}", go_string(extra)));
    }
    Ok(out)
}

/// Whether a conversion source can use the exact carrier: big integers and
/// wide trapping trees still need a ranged conversion path.
fn admit_source(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    policy: IntPolicy,
) -> Result<(), CodegenError> {
    if super::inf::uses_big_int(codegen, source)
        || (policy == IntPolicy::Trapping && wide_origin_tree(codegen, source))
    {
        return Err(CodegenError::not_yet(
            "a big-integer or wide-intermediate value has no ranged-cell store on the Go target yet",
            vec![DiagnosticArg::new(
                "issue",
                "go_ranged_exact_source_not_yet",
            )],
        ));
    }
    Ok(())
}

/// Store the exact `source` into the ranged cell `policy<W, range>` typed
/// `target` at `site`: `rt.ExactRanged[W](v, lo, hi, policy, name, position)`.
pub(in crate::expr) fn generate_ranged_store(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    policy: IntPolicy,
    width: NumericWidth,
    range: SlotRange,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let big = super::inf::uses_big_int(codegen, source) || wide_origin_tree(codegen, source);
    let (position, extra) = store_text(codegen, site, width.rust_type());
    let (lo, hi) = bound_texts(codegen, range)?;
    let arguments = ranged_arguments(policy, width, range, &lo, &hi, &position, &extra)?;
    let go_ty = types::type_to_go(codegen, target)?;
    let helper = if big {
        &EXACT_RANGED_BIG
    } else {
        &EXACT_RANGED
    };
    writer.write(&format!("{}[{go_ty}](", codegen.rt_helper(helper)?));
    // The ends above are the cell being stored into. A source that is itself
    // a ranged conversion names the caller's sizes, so it is emitted with the
    // call-size row suspended.
    emit_ranged_source(codegen, source, big, writer)?;
    writer.write(&format!(", {arguments})"));
    Ok(())
}

/// `source ↦ policy<W, range>`: the exact value enters the cell through its
/// range. A trapping cell fails through `exit` (a trap naming the cell, a
/// returned `error`, or the `⊥` recovery); a wrapping or saturating cell never
/// fails, so its exit only shapes the result.
pub(in crate::expr) fn generate_ranged_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    policy: IntPolicy,
    width: NumericWidth,
    range: SlotRange,
    exit: RangeExit<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    admit_source(codegen, source, policy)?;
    let go_ty = types::type_to_go(codegen, target)?;
    let helper = codegen.rt_helper(&EXACT_RANGED)?;
    let (lo, hi) = bound_texts(codegen, range)?;
    if policy != IntPolicy::Trapping {
        let arguments = ranged_arguments(policy, width, range, &lo, &hi, "conversion", "")?;
        if let RangeExit::Error = exit {
            writer.write(&format!("func() ({go_ty}, error) {{ return "));
        }
        writer.write(&format!("{helper}[{go_ty}]("));
        emit_ranged_source(codegen, source, false, writer)?;
        writer.write(&format!(", {arguments})"));
        if let RangeExit::Error = exit {
            writer.write(", nil }()");
        }
        return Ok(());
    }
    // The value is evaluated once; an outside value leaves through the exit,
    // so the store itself cannot trap. WHY: the check reads the ends after the
    // width intersection `rt.ExactRanged` applies, and the store receives those
    // same ends, so a value inside the raw witness bounds but past the width
    // leaves through the exit instead of trapping in the store.
    let clamps = width_clamps(range, width)?;
    let arguments = ranged_arguments(policy, width, range, "__lo", "__hi", "conversion", "")?;
    exit.write_open(&go_ty, writer);
    writer.write(" __v := ");
    emit_ranged_source(codegen, source, false, writer)?;
    writer.write(&format!(
        "; __lo, __hi := {lo}, {hi}; {clamps}if rt.ExactCmp(__hi, __lo) < 0 "
    ));
    writer.write("|| rt.ExactCmp(__v, __lo) < 0 || rt.ExactCmp(__v, __hi) > 0 { ");
    exit.write_failure(
        codegen,
        target,
        &format!(
            "integer conversion value is outside `{}` range",
            trap_name(policy, width, range)
        ),
        writer,
    )?;
    writer.write(&format!(" }}; return {helper}[{go_ty}](__v, {arguments})"));
    exit.write_close(writer);
    Ok(())
}

/// The statements that clamp the local ends `__lo` and `__hi` to the carrier
/// width, the intersection `rt.ExactRanged` applies before its policy: an end
/// below the width's floor or above its ceiling becomes that floor or ceiling.
/// A static range already inside the width needs none; a witness end is a
/// run-time value, so it always takes both.
fn width_clamps(range: SlotRange, width: NumericWidth) -> Result<String, CodegenError> {
    let (wlo, whi) = width.integer_range().ok_or_else(|| CodegenError {
        message: "ranged cell width has no integer range".to_owned(),
        args: Vec::new(),
    })?;
    let (below_floor, above_ceiling) = match range {
        SlotRange::Static(lo, hi) => (lo < wlo, hi > whi),
        SlotRange::Witness(..) => (true, true),
    };
    let mut out = String::new();
    if below_floor {
        out.push_str(&format!(
            "if rt.ExactCmp(__lo, {wlo}) < 0 {{ __lo = {wlo} }}; ",
            wlo = static_bound(wlo)
        ));
    }
    if above_ceiling {
        out.push_str(&format!(
            "if rt.ExactCmp(__hi, {whi}) > 0 {{ __hi = {whi} }}; ",
            whi = static_bound(whi)
        ));
    }
    Ok(out)
}

/// `place ↑` / `place ↓` on a ranged cell: the lifted place plus or minus one,
/// exactly, stored back under the cell's range and policy.
pub(in crate::expr) fn generate_ranged_inc_dec(
    codegen: &GoCodegen<'_>,
    place: &str,
    width: NumericWidth,
    increment: bool,
    policy: IntPolicy,
    range: SlotRange,
    position: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (lo, hi) = bound_texts(codegen, range)?;
    let arguments = ranged_arguments(policy, width, range, &lo, &hi, position, "")?;
    let step = codegen.rt_helper(if increment { &EXACT_ADD } else { &EXACT_SUB })?;
    let one = format!("{}(1)", codegen.rt_helper(&EXACT_I)?);
    let (lift, cast) = if width.is_signed_int() {
        (&EXACT_I, "int64")
    } else {
        (&EXACT_U, "uint64")
    };
    let go_ty = types::type_to_go(
        codegen,
        codegen
            .types
            .find_sized_numeric(radix_types::Primitive::Int, width)
            .ok_or_else(|| CodegenError {
                message: "ranged cell width has no integer type".to_owned(),
                args: Vec::new(),
            })?,
    )?;
    writer.write(place);
    writer.write(&format!(
        " = {helper}[{go_ty}]({step}({lift}({cast}({place})), {one}), {arguments})",
        helper = codegen.rt_helper(&EXACT_RANGED)?,
        lift = codegen.rt_helper(lift)?
    ));
    Ok(())
}
