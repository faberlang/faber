//! Optional-chain lowering for the Swift backend.
//!
//! Maps Faber optional chaining (`expr?.member`) to Swift access syntax.
//! The `?` prefix is emitted only when the receiver type is nullable
//! (`Option<T>` or `Promissum<T>`). Non-null assertions (`expr!.member`)
//! map 1:1 to Swift's postfix `!` (operator ruling 2026-10-02): the codegen
//! never synthesises a force-unwrap of its own, but an explicit Faber source
//! assertion is emitted as written.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    HirCallArg, HirExpression, HirExpressionKind, HirNonNullKind, HirOptionalChainKind,
};
use radix_lexer::Symbol;
use radix_types::{Primitive, SemanticParamMode, Type, TypeId};

use super::call_args::{
    write_positional_call_arguments_with_modes, write_typed_call_arguments_with_modes,
};
use super::generate_expr;

/// Compiler-inserted bindings inside the nil-safe subscript IIFE closure.
///
/// The receiver and index are each evaluated once; the nil-check and the
/// subscript both reference these bindings. The leading underscore keeps
/// collisions with user identifiers unlikely (same convention as
/// `control.rs::CONVERSIO_TEMP`), and the closure body is its own scope,
/// so no outer binding can be shadowed.
const NIL_SAFE_RECEIVER_TEMP: &str = "_fabrecv";
const NIL_SAFE_INDEX_TEMP: &str = "_fabidx";

enum ArrayReceiverKind {
    Plain,
    Optional,
}

fn array_receiver_kind(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
) -> Option<ArrayReceiverKind> {
    let mut ty = object.ty?;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Array(_) | Type::BoundedArray { .. } => {
                return Some(if super::expr_is_swift_optional(codegen, object) {
                    ArrayReceiverKind::Optional
                } else {
                    ArrayReceiverKind::Plain
                });
            }
            Type::Option(inner) | Type::Promise(inner) => {
                let mut inner_ty = *inner;
                loop {
                    match codegen.types.get(inner_ty) {
                        Type::Alias(_, next) | Type::Ref(_, next) => inner_ty = *next,
                        Type::Array(_) | Type::BoundedArray { .. } => {
                            return Some(ArrayReceiverKind::Optional);
                        }
                        _ => return None,
                    }
                }
            }
            _ => return None,
        }
    }
}

pub(super) fn write_effectful_iife(body: &str, writer: &mut CodeWriter) {
    write_effectful_iife_in(false, body, writer);
}

fn write_effectful_iife_in(in_call_default: bool, body: &str, writer: &mut CodeWriter) {
    let (has_try, has_await) = super::collection::swift_expr_escaping_effects(body);
    match (has_try && !in_call_default, has_await) {
        (true, true) => writer.write("try await "),
        (true, false) => writer.write("try "),
        (false, true) => writer.write("await "),
        (false, false) => {}
    }
    writer.write("({ ");
    if has_try || has_await {
        writer.write("()");
        if has_await {
            writer.write(" async");
        }
        if has_try {
            writer.write(" throws");
        }
        writer.write(" in ");
    }
    writer.write(body);
    writer.write(" })()");
}

/// Emit an optional chain expression.
///
/// Emits `?.` only when the receiver type is nullable (`Option`/`Promissum`);
/// non-optional receivers use plain `.` access. This prevents invalid Swift
/// code such as `nonOptional?.field` which the compiler would reject.
///
/// Subscript and call chains bind the receiver into `_fabrecv` before
/// evaluating operands so effectful indices/arguments cannot violate Swift
/// exclusivity or observe a later mutation of the receiver binding.
pub(super) fn generate_optional_chain_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    chain: &HirOptionalChainKind,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_nihil_receiver(codegen, object) {
        let swift_opt_ty = match result_ty {
            Some(ty) => {
                let rendered = crate::types::type_to_swift(codegen, ty)?;
                if super::is_swift_optional_type(codegen, ty) {
                    rendered
                } else {
                    format!("{rendered}?")
                }
            }
            None => "Never?".to_owned(),
        };
        let mut obj_writer = CodeWriter::new();
        codegen.within_throwing_closure(|| generate_expr(codegen, object, &mut obj_writer))?;
        let obj_src = obj_writer.finish();
        let (has_try, has_await) = super::collection::swift_expr_escaping_effects(&obj_src);
        match (has_try && !codegen.in_call_default.get(), has_await) {
            (true, true) => writer.write("try await "),
            (true, false) => writer.write("try "),
            (false, true) => writer.write("await "),
            (false, false) => {}
        }
        if has_try || has_await {
            let async_kw = if has_await { " async" } else { "" };
            let throws_kw = if has_try { " throws" } else { "" };
            writer.write(&format!(
                "({{ (){async_kw}{throws_kw} -> {swift_opt_ty} in _ = {obj_src}; return (nil as {swift_opt_ty}) }})()"
            ));
        } else {
            writer.write(&format!(
                "({{ _ = {obj_src}; return (nil as {swift_opt_ty}) }}())"
            ));
        }
        return Ok(());
    }

    match chain {
        HirOptionalChainKind::Index(index) => {
            if let Some(kind) = array_receiver_kind(codegen, object) {
                // Plain `[T]` subscript traps on an out-of-range index; Faber `?[i]`
                // must yield `nihil`. Bind receiver and index once, then range-check.
                // A bounded list shares the carrier, so it chains the same way.
                let mut body = CodeWriter::new();
                codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
                    match kind {
                        ArrayReceiverKind::Plain => {
                            body.write("let ");
                            body.write(NIL_SAFE_RECEIVER_TEMP);
                            body.write(" = ");
                            generate_expr(codegen, object, &mut body)?;
                            body.write("; let ");
                            body.write(NIL_SAFE_INDEX_TEMP);
                            body.write(" = ");
                            super::exact::generate_index_operand(
                                codegen, object, index, &mut body,
                            )?;
                            body.write("; return ");
                            body.write(NIL_SAFE_RECEIVER_TEMP);
                            body.write(".indices.contains(");
                            body.write(NIL_SAFE_INDEX_TEMP);
                            body.write(") ? ");
                            body.write(NIL_SAFE_RECEIVER_TEMP);
                            body.write("[");
                            body.write(NIL_SAFE_INDEX_TEMP);
                            body.write("] : nil");
                        }
                        ArrayReceiverKind::Optional => {
                            body.write("let ");
                            body.write(NIL_SAFE_RECEIVER_TEMP);
                            body.write(" = ");
                            generate_expr(codegen, object, &mut body)?;
                            body.write("; return ");
                            body.write(NIL_SAFE_RECEIVER_TEMP);
                            body.write(" == nil ? nil : ");
                            let mut inner = CodeWriter::new();
                            inner.write("let ");
                            inner.write(NIL_SAFE_INDEX_TEMP);
                            inner.write(" = ");
                            super::exact::generate_index_operand(
                                codegen, object, index, &mut inner,
                            )?;
                            inner.write("; return ");
                            inner.write(NIL_SAFE_RECEIVER_TEMP);
                            inner.write("!.indices.contains(");
                            inner.write(NIL_SAFE_INDEX_TEMP);
                            inner.write(") ? ");
                            inner.write(NIL_SAFE_RECEIVER_TEMP);
                            inner.write("![");
                            inner.write(NIL_SAFE_INDEX_TEMP);
                            inner.write("] : nil");
                            write_effectful_iife(&inner.finish(), &mut body);
                        }
                    }
                    Ok(())
                })?;
                write_effectful_iife_in(codegen.in_call_default.get(), &body.finish(), writer);
                return Ok(());
            }
            let mut body = CodeWriter::new();
            codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
                body.write("let ");
                body.write(NIL_SAFE_RECEIVER_TEMP);
                body.write(" = ");
                generate_expr(codegen, object, &mut body)?;
                body.write("; return ");
                body.write(NIL_SAFE_RECEIVER_TEMP);
                if type_is_nullable(object.ty, codegen)
                    || super::expr_is_swift_optional(codegen, object)
                {
                    body.write("?");
                }
                write_index_access(codegen, object, index, &mut body)
            })?;
            write_effectful_iife_in(codegen.in_call_default.get(), &body.finish(), writer);
            Ok(())
        }
        HirOptionalChainKind::Call(args) => {
            let direct_declared_fn = matches!(
                &object.kind,
                HirExpressionKind::Path(def_id) if codegen.callable_labels(*def_id).is_some()
            ) && !type_is_nullable(object.ty, codegen)
                && !super::expr_is_swift_optional(codegen, object);
            if direct_declared_fn {
                generate_expr(codegen, object, writer)?;
                return write_chain_call(codegen, object, args, true, writer);
            }
            let mut body = CodeWriter::new();
            codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
                body.write("let ");
                body.write(NIL_SAFE_RECEIVER_TEMP);
                body.write(" = ");
                generate_expr(codegen, object, &mut body)?;
                body.write("; return ");
                body.write(NIL_SAFE_RECEIVER_TEMP);
                if type_is_nullable(object.ty, codegen)
                    || super::expr_is_swift_optional(codegen, object)
                {
                    body.write("?");
                }
                write_chain_call(codegen, object, args, false, &mut body)
            })?;
            write_effectful_iife_in(codegen.in_call_default.get(), &body.finish(), writer);
            Ok(())
        }
        HirOptionalChainKind::Member(field) => {
            generate_expr(codegen, object, writer)?;
            if type_is_nullable(object.ty, codegen)
                && !continues_non_optional_member(codegen, object)
            {
                writer.write("?");
            }
            write_member_access(codegen, *field, writer);
            Ok(())
        }
    }
}

/// Whether `object` is a member read, off an optional-chain link, whose
/// declared type is not optional.
///
/// WHY: Swift types `a?.b` inside a longer chain as the declared type of `b`,
/// so when `b` is a non-optional member the next link is plain `.`; writing
/// `?.` there is rejected ("optional chaining on non-optional value").
fn continues_non_optional_member(codegen: &SwiftCodegen<'_>, object: &HirExpression) -> bool {
    let HirExpressionKind::OptionalChain(inner, chain) = &object.kind else {
        return false;
    };
    let HirOptionalChainKind::Member(field) = chain else {
        return false;
    };
    let Some(mut ty) = inner.ty else {
        return false;
    };
    let def_id = loop {
        match codegen.types.get(ty) {
            Type::Ref(_, next) | Type::Alias(_, next) | Type::Option(next) => ty = *next,
            Type::Struct(def_id) => break *def_id,
            _ => return false,
        }
    };
    codegen
        .struct_instance_fields(def_id)
        .and_then(|fields| fields.iter().find(|(name, _, _)| name == field))
        .is_some_and(|(_, field_ty, sponte)| {
            !*sponte && !super::is_swift_optional_type(codegen, *field_ty)
        })
}

/// Emit a member access after a chain operator (`?` or `!`).
fn write_member_access(codegen: &SwiftCodegen<'_>, field: Symbol, writer: &mut CodeWriter) {
    writer.write(".");
    writer.write(&codegen.resolve_ident(field));
}

/// Emit an index access after a chain operator.
fn write_index_access(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("[");
    if array_receiver_kind(codegen, object).is_some() {
        codegen.uses_trap_helpers.set(true);
        writer.write("faberChecked: ");
    }
    super::exact::generate_index_operand(codegen, object, index, writer)?;
    writer.write("]");
    Ok(())
}

fn chain_call_signature(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
) -> (Option<Vec<TypeId>>, Option<Vec<SemanticParamMode>>) {
    let mut ty = object.ty;
    while let Some(id) = ty {
        match codegen.ty(id) {
            Type::Alias(_, inner)
            | Type::Ref(_, inner)
            | Type::Option(inner)
            | Type::Promise(inner) => ty = Some(*inner),
            Type::Func(sig) => {
                let tys = sig.params.iter().map(|param| param.ty).collect();
                let modes = sig.params.iter().map(|param| param.mode).collect();
                return (Some(tys), Some(modes));
            }
            _ => break,
        }
    }
    if let HirExpressionKind::Path(def_id) = &object.kind
        && let Some(param_tys) = codegen.callable_param_tys(*def_id)
    {
        return (Some(param_tys.to_vec()), None);
    }
    (None, None)
}

/// Emit a call after a chain operator. Labels are resolved from the callee's
/// parameter list when `preserve_labels` is `true` and the receiver is a direct
/// callable path; captured function values (`_fabrecv`) and unknown callees
/// emit positionally in source order because Swift rejects argument labels on
/// function values.
fn write_chain_call(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    args: &[HirCallArg],
    preserve_labels: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (param_tys, param_modes) = chain_call_signature(codegen, object);
    let callee_def = match &object.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        _ => None,
    };
    if !preserve_labels {
        return write_positional_call_arguments_with_modes(
            codegen,
            callee_def,
            args,
            param_tys.as_deref(),
            param_modes.as_deref(),
            writer,
        );
    }
    let labels = if let HirExpressionKind::Path(def_id) = &object.kind {
        codegen.callable_labels(*def_id)
    } else {
        None
    };
    write_typed_call_arguments_with_modes(
        codegen,
        callee_def,
        args,
        labels,
        param_tys.as_deref(),
        param_modes.as_deref(),
        writer,
    )
}

/// Emit an explicit non-null assertion (`base!`, `base!.m`, `base![i]`,
/// `base!(..)`) as Swift's postfix `!`.
///
/// WHY: Swift's `!` asserts non-nil and traps otherwise, the same meaning as
/// the Faber assertion, and it keeps the place semantics a mutating receiver
/// needs (`xs!.append(3)` mutates in place). Only a base that is already a
/// postfix-safe expression is written bare; anything else (operators,
/// conditionals, casts, optional chains) is parenthesised so `!` binds to the
/// whole base.
pub(super) fn generate_non_null_expr(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    chain: &HirNonNullKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bare = matches!(
        object.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(..)
            | HirExpressionKind::Index(..)
            | HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..)
            | HirExpressionKind::NonNull(_, _)
    );
    // A value or member access of an absent optional aborts with the runner's
    // `unwrap of none` line (the trap contract); Swift's postfix `!` would
    // trap with its own wording. The wording comes from the `faberUnwrapped`
    // property, whose `_modify` accessor yields the stored payload, so a
    // mutating receiver (`xs!.append(3)`) still mutates in place; a function
    // returning the payload would hand `append` an immutable copy. The index
    // and call chains keep `!` (`xs![i] = v`). An assertion over a value that
    // cannot be absent is vacuous: no unwrap suffix at all, or a plain `[T]`
    // list carrier (never optional) would fail to compile. Without a resolved
    // type the unwrap stays, the spelling every known-optional site needs.
    let nullable = match object.ty {
        None => true,
        Some(ty) => type_is_nullable(Some(ty), codegen),
    };
    let postfix = matches!(chain, HirNonNullKind::Value | HirNonNullKind::Member(_));
    if bare {
        generate_expr(codegen, object, writer)?;
    } else {
        writer.write("(");
        generate_expr(codegen, object, writer)?;
        writer.write(")");
    }
    if postfix {
        if nullable {
            codegen.uses_trap_helpers.set(true);
            writer.write(".faberUnwrapped");
        }
    } else if nullable {
        writer.write("!");
    }
    match chain {
        HirNonNullKind::Value => {}
        HirNonNullKind::Member(field) => write_member_access(codegen, *field, writer),
        HirNonNullKind::Index(index) => write_index_access(codegen, object, index, writer)?,
        HirNonNullKind::Call(args) => write_chain_call(codegen, object, args, true, writer)?,
    }
    Ok(())
}

/// Returns `true` when the type is nullable (`Option<T>` or `Promissum<T>`).
fn type_is_nullable(ty: Option<TypeId>, codegen: &SwiftCodegen<'_>) -> bool {
    ty.is_some_and(|id| matches!(codegen.types.get(id), Type::Option(_) | Type::Promise(_)))
}

/// Whether `object` has `Nihil` (`none`) as its underlying type, so optional
/// chaining short-circuits to `nil` without emitting a member/index/call on `Void`.
fn is_nihil_receiver(codegen: &SwiftCodegen<'_>, object: &HirExpression) -> bool {
    let Some(mut ty) = object.ty else {
        return false;
    };
    loop {
        match codegen.types.get(ty) {
            Type::Ref(_, next) | Type::Alias(_, next) | Type::Option(next) => ty = *next,
            Type::Primitive(Primitive::None) => return true,
            _ => return false,
        }
    }
}

/// Whether an `OptionalChain` expression actually has a Swift `Optional`
/// (`T?`) result type as emitted, rather than a plain non-optional `T` when
/// every link in the chain is non-optional.
pub(super) fn optional_chain_produces_swift_optional(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    chain: &HirOptionalChainKind,
) -> bool {
    if is_nihil_receiver(codegen, object) {
        return true;
    }
    if matches!(chain, HirOptionalChainKind::Index(_))
        && object.ty.is_some_and(|ty| {
            let mut peeled = ty;
            loop {
                match codegen.types.get(peeled) {
                    Type::Ref(_, next) | Type::Alias(_, next) | Type::Option(next) => {
                        peeled = *next;
                    }
                    Type::Array(_) | Type::BoundedArray { .. } | Type::Map(..) => return true,
                    _ => return false,
                }
            }
        })
    {
        return true;
    }
    if super::expr_is_swift_optional(codegen, object) {
        return true;
    }
    if let HirOptionalChainKind::Member(field) = chain
        && let Some(mut ty) = object.ty
    {
        let def_id = loop {
            match codegen.types.get(ty) {
                Type::Ref(_, next) | Type::Alias(_, next) | Type::Option(next) => ty = *next,
                Type::Struct(def_id) => break Some(*def_id),
                _ => break None,
            }
        };
        if let Some(def_id) = def_id {
            return codegen
                .struct_instance_fields(def_id)
                .and_then(|fields| fields.iter().find(|(name, _, _)| name == field))
                .is_some_and(|(_, field_ty, sponte)| {
                    *sponte || super::is_swift_optional_type(codegen, *field_ty)
                });
        }
    }
    false
}

#[cfg(test)]
#[path = "option_test.rs"]
mod tests;
