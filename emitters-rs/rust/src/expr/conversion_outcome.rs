//! Shared conversion failure outcome helpers for the Rust backend.
//!
//! Inline `⊥` default, abort (`unwrap`/`expect`), and `?` propagation share one
//! policy gate keyed off the active [`ExprEmitPolicy`] and optional recovery expr.
//!
//! INVARIANTS
//! ==========
//! - Inline `⊥` default always lowers to `unwrap_or` / value recovery at the site.
//! - Propagation is allowed only when recovery is absent and
//!   [`ExprEmitPolicy::permits_question_mark`] is true.
//! - v1 propagation payloads stringify into a `textus` alternate-exit channel.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Uniform result channel for caller symmetry.
#![allow(clippy::unnecessary_wraps)]
use super::ExprEmitter;
use super::literal::write_rust_string_literal;
use super::trap_wrap::{ReceiverMark, wrap_ok, wrap_ok_static, wrap_some};
use crate::types::throw_payload_stringifies;
use radix_codegen_shared::CodegenError;
use radix_hir::{HirExpression, HirExpressionKind, HirUnOp};
use radix_types::TypeId;

/// Host-call / conversion failures are `String`. A declared enum channel
/// (`⇥ GgufError`) cannot take that payload via `?` or `break 'fac Err(String)`.
fn enclosing_channel_accepts_string_err(emitter: &ExprEmitter<'_, '_>) -> bool {
    let err_ty = emitter
        .policy
        .conversion_err_ty(emitter.codegen.current_err_ty());
    throw_payload_stringifies(err_ty, emitter.types)
}

/// How a conversion failure constructs and delivers a `ConversioFault` payload
/// when the active error channel is `ConversioFault` directly or a nominal
/// union containing it.
struct ConversioFaultTarget {
    enum_path: String,
    delivery: crate::error_delivery::ErrorDelivery,
}

fn resolved_type(types: &radix_types::TypeTable, ty: TypeId) -> TypeId {
    match types.get(ty) {
        radix_types::Type::Alias(_, underlying) => resolved_type(types, *underlying),
        _ => ty,
    }
}

fn has_from_to_string_fields(
    codegen: &crate::module::RustCodegen<'_>,
    variant: &crate::module::VariantInfo,
    types: &radix_types::TypeTable,
) -> bool {
    if variant.fields.len() != 2 || variant.field_types.len() != 2 {
        return false;
    }
    let mut has_from = false;
    let mut has_to = false;
    for (&field, &ty) in variant.fields.iter().zip(&variant.field_types) {
        if !matches!(
            types.get(resolved_type(types, ty)),
            radix_types::Type::Primitive(radix_types::Primitive::String)
        ) {
            return false;
        }
        match codegen.resolve_symbol(field) {
            "from" => has_from = true,
            "to" => has_to = true,
            _ => return false,
        }
    }
    has_from && has_to
}

fn conversio_fault_enum_path(
    codegen: &crate::module::RustCodegen<'_>,
    ty: TypeId,
    types: &radix_types::TypeTable,
) -> Option<String> {
    let resolved = resolved_type(types, ty);
    let radix_types::Type::Enum(def_id) = types.get(resolved) else {
        return None;
    };
    if !codegen.can_resolve_def(*def_id) || codegen.resolve_def(*def_id) != "ConversioFault" {
        return None;
    }
    let variants = codegen.enum_variant_infos(*def_id);
    let mut has_failed = false;
    let mut has_out_of_range = false;
    for variant in variants {
        if !codegen.can_resolve_def(variant.variant_def)
            || !has_from_to_string_fields(codegen, variant, types)
        {
            continue;
        }
        match codegen.resolve_def(variant.variant_def) {
            "Failed" => has_failed = true,
            "OutOfRange" => has_out_of_range = true,
            _ => {}
        }
    }
    if !has_failed || !has_out_of_range {
        return None;
    }
    Some(codegen.rust_type_path_for_def(*def_id))
}

fn enclosing_conversio_fault_target(emitter: &ExprEmitter<'_, '_>) -> Option<ConversioFaultTarget> {
    let err_ty = emitter
        .policy
        .conversion_err_ty(emitter.codegen.current_err_ty())?;
    let resolved = resolved_type(emitter.types, err_ty);
    if let Some(enum_path) = conversio_fault_enum_path(emitter.codegen, resolved, emitter.types) {
        return Some(ConversioFaultTarget {
            enum_path,
            delivery: crate::error_delivery::ErrorDelivery::PassThrough,
        });
    }
    if let radix_types::Type::Union(members) = emitter.types.get(resolved)
        && crate::heritage::union_is_nominal(members, emitter.types)
    {
        for &member in members {
            if let Some(enum_path) =
                conversio_fault_enum_path(emitter.codegen, member, emitter.types)
            {
                let delivery = crate::error_delivery::error_delivery(
                    emitter.codegen,
                    Some(member),
                    Some(resolved),
                    emitter.types,
                )
                .ok()?;
                if matches!(
                    delivery,
                    crate::error_delivery::ErrorDelivery::Member { .. }
                ) {
                    return Some(ConversioFaultTarget {
                        enum_path,
                        delivery,
                    });
                }
            }
        }
    }
    None
}

fn enclosing_channel_accepts_conversion_err(emitter: &ExprEmitter<'_, '_>) -> bool {
    enclosing_channel_accepts_string_err(emitter)
        || enclosing_conversio_fault_target(emitter).is_some()
}

fn fault_info_from_message(message: &str) -> (&'static str, &str, &str) {
    let variant = if message.contains("out of range") {
        "OutOfRange"
    } else {
        "Failed"
    };
    if let Some((from, rest)) = message.split_once(" to ")
        && let Some(to) = rest.split_whitespace().next()
        && !from.is_empty()
        && !from.contains(' ')
        && !to.is_empty()
    {
        return (variant, from, to);
    }
    if message.contains("words byte list") || message.contains("words list") {
        return (variant, "list", "words");
    }
    if message.contains("words hex") {
        return (variant, "text", "words");
    }
    if message.contains("pages ") {
        return (variant, "list", "pages");
    }
    if message.contains("enum member") {
        return (variant, "integer", "enum");
    }
    if message.contains("bits list") {
        return (variant, "list", "list");
    }
    (variant, "value", "target")
}

fn write_conversio_fault_err(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &ConversioFaultTarget,
    variant: &str,
    from: &str,
    to: &str,
) {
    let (prefix, suffix) = target.delivery.wrap();
    emitter.writer.write(&prefix);
    emitter.writer.write(&target.enum_path);
    emitter.writer.write("::");
    emitter.writer.write(variant);
    emitter.writer.write(" { from: String::from(");
    write_rust_string_literal(from, emitter.writer);
    emitter.writer.write("), to: String::from(");
    write_rust_string_literal(to, emitter.writer);
    emitter.writer.write(") }");
    emitter.writer.write(&suffix);
}

fn write_result_or_option_conversio_fault(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &ConversioFaultTarget,
    abort: ResultAbort,
    failure_message: &str,
) {
    let (variant, from, to) = fault_info_from_message(failure_message);
    match abort {
        ResultAbort::Some => emitter.writer.write(".ok_or_else(|| "),
        ResultAbort::Frame | ResultAbort::OkStatic | ResultAbort::Ok => {
            emitter.writer.write(".map_err(|_| ");
        }
    }
    write_conversio_fault_err(emitter, target, variant, from, to);
    emitter.writer.write(")");
}

fn write_parse_conversio_fault(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &ConversioFaultTarget,
    to_name: &str,
) {
    emitter.writer.write(
        ".map_err(|__e| { let __t = __e.to_string(); \
         if __t.contains(\"too large\") || __t.contains(\"too small\") || __t.contains(\"out of range\") { ",
    );
    write_conversio_fault_err(emitter, target, "OutOfRange", "text", to_name);
    emitter.writer.write(" } else { ");
    write_conversio_fault_err(emitter, target, "Failed", "text", to_name);
    emitter.writer.write(" } })");
}

/// Refuse a handled parse when its handled channel cannot carry its payload.
pub(super) fn refuse_unsupported_handled_parse(
    emitter: &ExprEmitter<'_, '_>,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    handled_parse_channel(
        recovery.is_some(),
        emitter.policy.handled_result_label.is_some(),
        enclosing_channel_accepts_conversion_err(emitter),
    )
}

/// Refuse failable conversion routes whose failure cannot enter the handler.
pub(super) fn refuse_unsupported_handled_conversion(
    emitter: &ExprEmitter<'_, '_>,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    handled_conversion_channel(
        recovery.is_some(),
        emitter.policy.handled_result_label.is_some(),
        enclosing_channel_accepts_conversion_err(emitter),
    )
}

fn handled_conversion_channel(
    has_recovery: bool,
    is_handled: bool,
    accepts_string: bool,
) -> Result<(), CodegenError> {
    if !has_recovery && is_handled && !accepts_string {
        return Err(CodegenError::not_yet(
            "typed handled conversion is not lowered for the rust target",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_typed_handled_conversion",
            )],
        ));
    }
    Ok(())
}

fn handled_parse_channel(
    has_recovery: bool,
    is_handled: bool,
    accepts_string: bool,
) -> Result<(), CodegenError> {
    if !has_recovery && is_handled && !accepts_string {
        return Err(CodegenError::not_yet(
            "typed handled parse conversion is not lowered for the rust target",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                // Freeze the externally reported diagnostic identity.
                "rust_typed_handled_parse_conversion_not_yet",
            )],
        ));
    }
    Ok(())
}

pub(super) fn conversion_propagates(
    emitter: &ExprEmitter<'_, '_>,
    recovery: Option<&HirExpression>,
) -> bool {
    recovery.is_none() && emitter.policy.permits_question_mark()
}

/// True when a parse conversion with this recovery ends in the abort form
/// (`.unwrap()`): no inline `⊥` default, and neither a handled result nor a
/// `?` propagation accepts the `String` failure payload. A failing parse of a
/// literal then traps at the site, so a literal that parses is replaced by its
/// value.
pub(super) fn conversion_aborts(
    emitter: &ExprEmitter<'_, '_>,
    recovery: Option<&HirExpression>,
) -> bool {
    let routes_failure =
        emitter.policy.handled_result_label.is_some() || conversion_propagates(emitter, recovery);
    recovery.is_none() && (!routes_failure || !enclosing_channel_accepts_conversion_err(emitter))
}

/// Open a handled-result `match` when the site needs one and return where the
/// receiver starts, so an aborting outcome can wrap it in a trap call. The mark
/// records the `match ` prefix, so `wrap_*` drops it on the aborting path while
/// the routing path keeps it and closes it with [`write_handled_match_suffix`].
pub(super) fn begin_handled_conversion_match(
    emitter: &mut ExprEmitter<'_, '_>,
    recovery: Option<&HirExpression>,
) -> ReceiverMark {
    if recovery.is_none() && emitter.policy.handled_result_label.is_some() {
        let prefix = emitter.writer.mark();
        emitter.writer.write("match ");
        return ReceiverMark::after_match_prefix(emitter.writer, prefix);
    }
    ReceiverMark::here(emitter.writer)
}

pub(super) fn write_parse_conversion_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    recovery: Option<&HirExpression>,
    close: &str,
    unwrap_close: &str,
    integer_target: Option<&str>,
    fault_target: &str,
) -> Result<(), CodegenError> {
    if let Some(recovery) = recovery {
        emitter.writer.write(close);
        return write_unwrap_or_recovery(emitter, FailureCarrier::Result, recovery);
    }
    if let Some(label) = emitter.policy.handled_result_label {
        if enclosing_channel_accepts_string_err(emitter) {
            emitter.writer.write(close);
            emitter.writer.write(".map_err(|e| e.to_string())");
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        if let Some(cf) = enclosing_conversio_fault_target(emitter) {
            emitter.writer.write(close);
            write_parse_conversio_fault(emitter, &cf, fault_target);
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        emitter.writer.write(unwrap_close);
        return Ok(());
    }
    if conversion_propagates(emitter, recovery) {
        if enclosing_channel_accepts_string_err(emitter) {
            emitter.writer.write(close);
            emitter.writer.write(".map_err(|e| e.to_string())?");
            return Ok(());
        }
        if let Some(cf) = enclosing_conversio_fault_target(emitter) {
            emitter.writer.write(close);
            write_parse_conversio_fault(emitter, &cf, fault_target);
            emitter.writer.write("?");
            return Ok(());
        }
        emitter.writer.write(unwrap_close);
        return Ok(());
    }
    // Uncaught integer parses abort with the conversion's own trap texts —
    // an out-of-range value reads as the range failure (the parse error's
    // display names the overflow), every other kind as the failed
    // conversion — not a bare Rust panic.
    if let Some(to_name) = integer_target {
        emitter.writer.write(close);
        emitter.writer.write(&format!(
            ".unwrap_or_else(|__e| {{ let __t = __e.to_string(); \
             if __t.contains(\"too large\") || __t.contains(\"too small\") {{ \
             faber::trap::fail(faber::Trap::OutOfRange(\"text\", \"{to_name}\")) \
             }} else {{ \
             faber::trap::fail(faber::Trap::Conversion(\"text\", \"{to_name}\")) \
             }} }})"
        ));
        return Ok(());
    }
    emitter.writer.write(unwrap_close);
    Ok(())
}

/// Emit an inline `⊥` default value.
///
/// Routes through the typed emission path (`expr_as_type`) when the recovery
/// expression carries a resolved type so a `textus`-typed string literal lowers
/// to owned `String`, matching every other `Textus` literal site (local init,
/// `vel` coalescing, return). The untyped `expr()` path emits a bare `&str`,
/// which fails Rust typecheck at `unwrap_or(&str)` on an `Option<String>`
/// conversion result — the regression that left the two toml exempla baselined
/// in `RUST_EXPECTED_FAILURES` since RC-001. Falls back to `expr()` only when
/// the recovery lacks a resolved type.
pub(super) fn write_recovery_value(
    emitter: &mut ExprEmitter<'_, '_>,
    recovery: &HirExpression,
) -> Result<(), CodegenError> {
    write_recovery_value_as(emitter, recovery, recovery.ty)
}

/// [`write_recovery_value`] against an explicit carrier type (the conversion
/// target) instead of the recovery's own type.
pub(super) fn write_recovery_value_as(
    emitter: &mut ExprEmitter<'_, '_>,
    recovery: &HirExpression,
    ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    match ty {
        Some(ty) => emitter.expr_as_type(recovery, ty)?,
        None => emitter.expr(recovery)?,
    }
    // The recovery names a place the program keeps using (`⊥ fallback` at two
    // sites): read it, never move it out. The use-site plan does not cover
    // conversion recoveries, so an unplanned owned place clones.
    if recovery_reads_owned_place(emitter, recovery)? {
        emitter.writer.write(".clone()");
    }
    Ok(())
}

fn recovery_reads_owned_place(
    emitter: &ExprEmitter<'_, '_>,
    recovery: &HirExpression,
) -> Result<bool, CodegenError> {
    let ty = match &recovery.kind {
        // A variant, constant or function path names an item, not a binding.
        HirExpressionKind::Path(def_id) => match emitter.codegen.binding_type(*def_id) {
            Some(ty) => Some(ty),
            None => return Ok(false),
        },
        HirExpressionKind::Field(_, _) | HirExpressionKind::Index(_, _) => recovery.ty,
        _ => return Ok(false),
    };
    if ty.is_some_and(|ty| crate::stmt::type_is_trivially_copy(ty, emitter.types)) {
        return Ok(false);
    }
    Ok(super::planned_clone_at(emitter.codegen, recovery.id)?.unwrap_or(true))
}

/// Which carrier the failed conversion leaves in hand: `Option::unwrap_or_else`
/// takes a thunk, `Result::unwrap_or_else` takes the error.
#[derive(Clone, Copy)]
pub(super) enum FailureCarrier {
    Option,
    Result,
}

/// A recovery whose evaluation has no effect and costs nothing: a literal, a
/// stored place, or a negated number. An owned place still goes in a thunk,
/// because reading it clones. Anything else (a call, a block, an
/// operator over a call) runs only when the conversion fails.
fn recovery_is_inert(recovery: &HirExpression) -> bool {
    match &recovery.kind {
        HirExpressionKind::Literal(_) | HirExpressionKind::Path(_) | HirExpressionKind::Empty => {
            true
        }
        HirExpressionKind::Field(object, _) => recovery_is_inert(object),
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => recovery_is_inert(operand),
        _ => false,
    }
}

/// Write `.unwrap_or(<recovery>)` for an inert recovery and the lazy
/// `.unwrap_or_else(<thunk>)` otherwise, so a recovery with effects runs only
/// when the conversion fails. A recovery that suspends cannot move into a
/// thunk and stays eager.
pub(super) fn write_recovery_fallback(
    emitter: &mut ExprEmitter<'_, '_>,
    carrier: FailureCarrier,
    recovery: &HirExpression,
    write_value: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let eager = crate::prelude::expr_contains_await(recovery, emitter.types)
        || (recovery_is_inert(recovery) && !recovery_reads_owned_place(emitter, recovery)?);
    if eager {
        emitter.writer.write(".unwrap_or(");
    } else {
        emitter.writer.write(match carrier {
            FailureCarrier::Option => ".unwrap_or_else(|| ",
            FailureCarrier::Result => ".unwrap_or_else(|_| ",
        });
    }
    write_value(emitter)?;
    emitter.writer.write(")");
    Ok(())
}

/// Append the recovery fallback to a just-opened conversion receiver.
fn write_unwrap_or_recovery(
    emitter: &mut ExprEmitter<'_, '_>,
    carrier: FailureCarrier,
    recovery: &HirExpression,
) -> Result<(), CodegenError> {
    write_recovery_fallback(emitter, carrier, recovery, |emitter| {
        write_recovery_value(emitter, recovery)
    })
}

fn write_conversion_string_err_literal(emitter: &mut ExprEmitter<'_, '_>, message: &str) {
    emitter.writer.write("String::from(");
    write_rust_string_literal(message, emitter.writer);
    emitter.writer.write(")");
}

/// How an aborting outcome traps: `Ok` prints a `Result` error with `{:?}`
/// after the fixed message; `OkStatic` prints the `&'static str` error the
/// runtime constructor names itself; `Some` unwraps an `Option` receiver.
/// `Frame` traps like `Ok`, but the receiver is a `Result<_, FrameError>`
/// whose `message` is the leaf's own failure text, so a propagated failure
/// carries that text instead of a fixed literal.
#[derive(Clone, Copy)]
pub(super) enum ResultAbort {
    Ok,
    Frame,
    OkStatic,
    Some,
}

fn wrap_result_abort(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    abort: ResultAbort,
    failure_message: &str,
) {
    match abort {
        ResultAbort::Ok | ResultAbort::Frame => wrap_ok(emitter.writer, mark, failure_message),
        ResultAbort::OkStatic => wrap_ok_static(emitter.writer, mark),
        ResultAbort::Some => wrap_some(emitter.writer, mark, failure_message),
    }
}

fn write_result_propagate_at(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    abort: ResultAbort,
    failure_message: &str,
) {
    if enclosing_channel_accepts_string_err(emitter) {
        write_result_or_option_err(emitter, abort, failure_message);
        emitter.writer.write("?");
        return;
    }
    if let Some(cf) = enclosing_conversio_fault_target(emitter) {
        write_result_or_option_conversio_fault(emitter, &cf, abort, failure_message);
        emitter.writer.write("?");
        return;
    }
    wrap_result_abort(emitter, mark, abort, failure_message);
}

fn write_result_or_option_err(
    emitter: &mut ExprEmitter<'_, '_>,
    abort: ResultAbort,
    failure_message: &str,
) {
    match abort {
        ResultAbort::Some => {
            emitter.writer.write(".ok_or_else(|| ");
            write_conversion_string_err_literal(emitter, failure_message);
            emitter.writer.write(")");
        }
        ResultAbort::Frame => emitter.writer.write(".map_err(|e| e.message)"),
        // The runtime names its own failure text; carry that, not a fixed one.
        ResultAbort::OkStatic => emitter.writer.write(".map_err(|e| e.to_string())"),
        ResultAbort::Ok => {
            emitter.writer.write(".map_err(|_| ");
            write_conversion_string_err_literal(emitter, failure_message);
            emitter.writer.write(")");
        }
    }
}

fn write_option_propagate(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    failure_message: &str,
) {
    if enclosing_channel_accepts_string_err(emitter) {
        emitter.writer.write(".ok_or_else(|| ");
        write_conversion_string_err_literal(emitter, failure_message);
        emitter.writer.write(")?");
        return;
    }
    if let Some(cf) = enclosing_conversio_fault_target(emitter) {
        write_result_or_option_conversio_fault(emitter, &cf, ResultAbort::Some, failure_message);
        emitter.writer.write("?");
        return;
    }
    wrap_some(emitter.writer, mark, failure_message);
}

/// Finish an `Option`-producing conversion call site (`from_valor`, `try_from_valor`, …).
pub(super) fn write_option_conversion_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    recovery: Option<&HirExpression>,
    failure_message: &str,
) -> Result<(), CodegenError> {
    if let Some(recovery) = recovery {
        return write_unwrap_or_recovery(emitter, FailureCarrier::Option, recovery);
    }
    if let Some(label) = emitter.policy.handled_result_label {
        if enclosing_channel_accepts_string_err(emitter) {
            emitter.writer.write(".ok_or_else(|| ");
            write_conversion_string_err_literal(emitter, failure_message);
            emitter.writer.write(")");
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        if let Some(cf) = enclosing_conversio_fault_target(emitter) {
            write_result_or_option_conversio_fault(
                emitter,
                &cf,
                ResultAbort::Some,
                failure_message,
            );
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        wrap_some(emitter.writer, mark, failure_message);
        return Ok(());
    }
    if conversion_propagates(emitter, recovery) {
        write_option_propagate(emitter, mark, failure_message);
        return Ok(());
    }
    wrap_some(emitter.writer, mark, failure_message);
    Ok(())
}

/// Finish a postfix `Result`-producing call (`receiver.forma(...)`, `Tensor::structa(...)`).
///
/// Mirrors `write_option_conversio_outcome` but uses `Result::map_err` for
/// propagation. Used by tensor shape ops whose runtime already models the
/// failure as `Result<_, &'static str>`; the ladder (recovery → propagate →
/// trap) keeps shape mismatch a recoverable Faber error rather than a bare
/// `unwrap()` abort. `abort` picks the trap spelling for a failure that
/// nothing recovers or propagates.
pub(super) fn write_result_conversion_outcome_at(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    recovery: Option<&HirExpression>,
    failure_message: &str,
    abort: ResultAbort,
) -> Result<(), CodegenError> {
    if let Some(recovery) = recovery {
        return write_unwrap_or_recovery(emitter, FailureCarrier::Result, recovery);
    }
    if let Some(label) = emitter.policy.handled_result_label {
        if enclosing_channel_accepts_string_err(emitter) {
            write_result_or_option_err(emitter, abort, failure_message);
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        if let Some(cf) = enclosing_conversio_fault_target(emitter) {
            write_result_or_option_conversio_fault(emitter, &cf, abort, failure_message);
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        wrap_result_abort(emitter, mark, abort, failure_message);
        return Ok(());
    }
    if conversion_propagates(emitter, recovery) {
        write_result_propagate_at(emitter, mark, abort, failure_message);
        return Ok(());
    }
    wrap_result_abort(emitter, mark, abort, failure_message);
    Ok(())
}

/// Finish a postfix `Result<_, &'static str>` call that already reports the
/// exact stable failure family member; an unrecovered failure is
/// `faber::trap::ok_static(recv)`, printing that member's own text.
pub(super) fn write_result_exact_err_outcome_at(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if let Some(recovery) = recovery {
        return write_unwrap_or_recovery(emitter, FailureCarrier::Result, recovery);
    }
    if let Some(label) = emitter.policy.handled_result_label {
        if enclosing_channel_accepts_string_err(emitter) {
            emitter.writer.write(".map_err(|err| err.to_owned())");
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        if let Some(cf) = enclosing_conversio_fault_target(emitter) {
            emitter
                .writer
                .write(".map_err(|__err| if __err.contains(\"out of range\") { ");
            write_conversio_fault_err(emitter, &cf, "OutOfRange", "value", "target");
            emitter.writer.write(" } else { ");
            write_conversio_fault_err(emitter, &cf, "Failed", "value", "target");
            emitter.writer.write(" })");
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        wrap_ok_static(emitter.writer, mark);
        return Ok(());
    }
    if conversion_propagates(emitter, recovery) {
        if enclosing_channel_accepts_string_err(emitter) {
            emitter.writer.write(".map_err(|err| err.to_owned())?");
            return Ok(());
        }
        if let Some(cf) = enclosing_conversio_fault_target(emitter) {
            emitter
                .writer
                .write(".map_err(|__err| if __err.contains(\"out of range\") { ");
            write_conversio_fault_err(emitter, &cf, "OutOfRange", "value", "target");
            emitter.writer.write(" } else { ");
            write_conversio_fault_err(emitter, &cf, "Failed", "value", "target");
            emitter.writer.write(" })?");
            return Ok(());
        }
        wrap_ok_static(emitter.writer, mark);
        return Ok(());
    }
    wrap_ok_static(emitter.writer, mark);
    Ok(())
}

/// Finish a parenthesized `Result`-producing conversion call (`try_from_*(&…)`, …).
pub(super) fn write_closed_result_conversion_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    recovery: Option<&HirExpression>,
    failure_message: &str,
    abort: ResultAbort,
) -> Result<(), CodegenError> {
    if let Some(recovery) = recovery {
        emitter.writer.write(")");
        return write_unwrap_or_recovery(emitter, FailureCarrier::Result, recovery);
    }
    if let Some(label) = emitter.policy.handled_result_label {
        if enclosing_channel_accepts_string_err(emitter) {
            emitter.writer.write(")");
            write_result_or_option_err(emitter, abort, failure_message);
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        if let Some(cf) = enclosing_conversio_fault_target(emitter) {
            emitter.writer.write(")");
            write_result_or_option_conversio_fault(emitter, &cf, abort, failure_message);
            write_handled_match_suffix(emitter, label)?;
            return Ok(());
        }
        emitter.writer.write(")");
        wrap_result_abort(emitter, mark, abort, failure_message);
        return Ok(());
    }
    if conversion_propagates(emitter, recovery) {
        emitter.writer.write(")");
        write_result_propagate_at(emitter, mark, abort, failure_message);
        return Ok(());
    }
    emitter.writer.write(")");
    wrap_result_abort(emitter, mark, abort, failure_message);
    Ok(())
}

pub(super) fn write_handled_match_suffix(
    emitter: &mut ExprEmitter<'_, '_>,
    label: &str,
) -> Result<(), CodegenError> {
    emitter
        .writer
        .write(" { Ok(fac_value) => fac_value, Err(fac_err) => break '");
    emitter.writer.write(label);
    emitter.writer.write(" Err(fac_err) }");
    Ok(())
}

#[cfg(test)]
#[path = "conversion_outcome_test.rs"]
mod tests;
