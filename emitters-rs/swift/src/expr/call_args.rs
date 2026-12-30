//! Shared call-argument label resolution (S7-U2b).
//!
//! Faber source calls are positional: `fn adde(int a, int b)` is called as
//! `adde(10, 20)`, and HIR lowering leaves [`HirCallArg`]`.name` `None` for
//! those arguments (only named construction forms such as `finge` populate
//! it). Swift requires labels at call sites for labeled parameters, so the
//! emitted call must be `adde(a: 10, b: 20)`. This module owns the ONE
//! label-resolution path in this crate:
//!
//! - `arg.name` present → that name is the label (source-specified);
//! - otherwise the callee's source-order parameter list supplies the label
//!   by position;
//! - a genuinely unnamed parameter (`None` in the label list) emits no label
//!   at the call site, and its declaration emits `_` (see `decl.rs`);
//! - a call whose callee parameter list is unknown emits positionally.
//!
//! Every call-emitting surface routes through [`write_typed_call_arguments`]
//! (or [`write_typed_call_arguments_with_modes`]): free function calls
//! (`expr/call.rs`), method calls (`expr/access.rs`), and optional-chain calls
//! (`expr/option.rs`).
//!
//! # Spread calls
//!
//! A call whose only argument is one array spread (`adde(spread xs)`) feeding
//! a callee with more than one parameter expands to indexed arguments
//! (`adde(a: xs[0], b: xs[1])`), the same law as the Go backend
//! (`radix-hir-go/src/expr/call.rs`, `try_generate_spread_call_recovery`):
//! one array argument, a multi-parameter callee, an array-typed operand. The
//! array is read once: a plain path is indexed directly, any other operand is
//! bound to a closure parameter. Length mismatch matches Go: a shorter array
//! traps at the out-of-range index at run time, a longer array's extra
//! elements are ignored, and neither is a compile-time error.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    DefId, HirBinOp, HirCallArg, HirExpression, HirExpressionKind, HirLiteral, HirOptionalChainKind,
};
use radix_lexer::Symbol;
use radix_types::{Primitive, SemanticParamMode, Type, TypeId};

use super::generate_expr;

/// Emit a parenthesized call-argument list with labels resolved per the
/// S7-U2b contract and the callee's parameter types, so an ascii argument
/// bound to a `string` parameter is widened to `String`.
///
/// `labels` is the callee's source-order external labels; `None` at a
/// position marks a genuinely unnamed parameter. Pass `None` (the slice) when
/// the callee's parameter list is unknown — arguments then emit positionally
/// without labels.
pub(super) fn write_typed_call_arguments(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
    labels: Option<&[Option<Symbol>]>,
    param_tys: Option<&[TypeId]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_typed_call_arguments_with_modes(
        codegen, callee_def, args, labels, param_tys, None, writer,
    )
}

/// [`write_typed_call_arguments`] with explicit function-type modes where the
/// signature carries `mut` separately from its parameter's `TypeId`.
pub(super) fn write_typed_call_arguments_with_modes(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
    labels: Option<&[Option<Symbol>]>,
    param_tys: Option<&[TypeId]>,
    param_modes: Option<&[SemanticParamMode]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_typed_call_arguments_with_trailing(
        codegen,
        callee_def,
        args,
        labels,
        param_tys,
        param_modes,
        &[],
        writer,
    )
}

/// [`write_typed_call_arguments_with_modes`] plus unlabeled trailing values.
///
/// A free function's return-only size parameters sit after every declared
/// argument, so their rendered values are appended at the end of the same
/// parenthesized argument list.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_typed_call_arguments_with_trailing(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
    labels: Option<&[Option<Symbol>]>,
    param_tys: Option<&[TypeId]>,
    param_modes: Option<&[SemanticParamMode]>,
    trailing: &[String],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_call_arguments_inner(
        codegen,
        callee_def,
        args,
        labels,
        param_tys,
        param_modes,
        true,
        trailing,
        writer,
    )
}

/// [`write_typed_call_arguments_with_modes`] for captured Swift function
/// values, where Swift rejects both declaration and explicit argument labels.
pub(super) fn write_positional_call_arguments_with_modes(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
    param_tys: Option<&[TypeId]>,
    param_modes: Option<&[SemanticParamMode]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_positional_call_arguments_with_trailing(
        codegen,
        callee_def,
        args,
        param_tys,
        param_modes,
        &[],
        writer,
    )
}

/// [`write_positional_call_arguments_with_modes`] plus trailing values.
pub(super) fn write_positional_call_arguments_with_trailing(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
    param_tys: Option<&[TypeId]>,
    param_modes: Option<&[SemanticParamMode]>,
    trailing: &[String],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_call_arguments_inner(
        codegen,
        callee_def,
        args,
        None,
        param_tys,
        param_modes,
        false,
        trailing,
        writer,
    )
}

fn peel_marked_path(mut expr: &HirExpression) -> Option<DefId> {
    while let HirExpressionKind::Marked { expr: inner, .. } = &expr.kind {
        expr = inner;
    }
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        _ => None,
    }
}

fn peel_marked_field<'a>(
    codegen: &SwiftCodegen<'_>,
    mut expr: &'a HirExpression,
) -> Option<(&'a HirExpression, Symbol)> {
    while let HirExpressionKind::Marked { expr: inner, .. } = &expr.kind {
        expr = inner;
    }
    match &expr.kind {
        HirExpressionKind::Field(object, field_name)
            if codegen
                .struct_def_of_expr(object)
                .is_some_and(|sd| codegen.is_boxed_field(sd, *field_name)) =>
        {
            Some((object.as_ref(), *field_name))
        }
        _ => None,
    }
}

fn boxed_inout_arg_is_direct(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if let Some(arg_def) = peel_marked_path(expr)
        && (codegen.boxed_collection_locals.contains(&arg_def)
            || codegen.boxed_value_params.contains(&arg_def))
    {
        return true;
    }
    peel_marked_field(codegen, expr).is_some()
}

fn resolve_arg_target_idx(
    arg: &HirCallArg,
    arg_idx: usize,
    labels: Option<&[Option<Symbol>]>,
) -> Option<usize> {
    match arg.name {
        Some(label) => labels
            .and_then(|ls| ls.iter().position(|l| *l == Some(label)))
            .or(labels.is_none().then_some(arg_idx)),
        None => Some(arg_idx),
    }
}

/// Whether calling `callee_def` with `args` should target the internal
/// `_fabboxfn_` twin of a `public_boxed_rebind_shims` function.
pub(super) fn call_uses_boxed_rebind_shim(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
    labels: Option<&[Option<Symbol>]>,
) -> bool {
    let Some(def_id) = callee_def else {
        return false;
    };
    if !codegen.public_boxed_rebind_shims.contains(&def_id) {
        return false;
    }
    args.iter().enumerate().any(|(arg_idx, arg)| {
        resolve_arg_target_idx(arg, arg_idx, labels).is_some_and(|idx| {
            codegen.is_boxed_inout_rebind_param_at(callee_def, idx)
                && boxed_inout_arg_is_direct(codegen, &arg.expr)
        })
    })
}

/// Collect `(arg_idx, arg_expr)` pairs for arguments targeting a
/// `boxed_inout_rebind_positions` parameter that are not already backed by a
/// `FaberRef<T>` box (e.g., array elements `grid[i]`, unboxed fields, or
/// place-rooted forwarding locals).
pub(super) fn collect_unboxed_inout_rebind_args<'a>(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &'a [HirCallArg],
    labels: Option<&[Option<Symbol>]>,
    use_boxed_shim: bool,
) -> Vec<(usize, &'a HirExpression)> {
    let Some(def_id) = callee_def else {
        return Vec::new();
    };
    if codegen.public_boxed_rebind_shims.contains(&def_id) && !use_boxed_shim {
        return Vec::new();
    }
    args.iter()
        .enumerate()
        .filter_map(|(arg_idx, arg)| {
            let target_idx = resolve_arg_target_idx(arg, arg_idx, labels)?;
            if codegen.is_boxed_inout_rebind_param_at(callee_def, target_idx)
                && !boxed_inout_arg_is_direct(codegen, &arg.expr)
            {
                Some((arg_idx, &arg.expr))
            } else {
                None
            }
        })
        .collect()
}

/// Build an eval-once Swift place expression for an unboxed `inout FaberRef`
/// argument, binding any effectful index expressions (at any nesting depth)
/// and class receivers once into `preamble`.
fn build_boxed_inout_place(
    codegen: &SwiftCodegen<'_>,
    raw_expr: &HirExpression,
    counter: &mut usize,
    preamble: &mut Vec<String>,
) -> Result<String, CodegenError> {
    let expr = peel_mut_marks(raw_expr);
    match &expr.kind {
        HirExpressionKind::Path(_) => {
            let mut w = CodeWriter::new();
            super::generate_place_expr(codegen, expr, &mut w)?;
            Ok(w.finish())
        }
        HirExpressionKind::Index(object, index) => {
            let obj_place = build_boxed_inout_place(codegen, object, counter, preamble)?;
            let idx_place = if super::is_effectful(index) {
                let idx_temp = format!("_fabarg_idx_{}_{}", expr.id.0, *counter);
                *counter += 1;
                let mut w = CodeWriter::new();
                super::exact::generate_index_operand(codegen, object, index, &mut w)?;
                preamble.push(format!("let {idx_temp} = {}; ", w.finish()));
                idx_temp
            } else {
                let mut w = CodeWriter::new();
                super::exact::generate_index_operand(codegen, object, index, &mut w)?;
                w.finish()
            };
            Ok(format!("{obj_place}[{idx_place}]"))
        }
        HirExpressionKind::Field(object, field_name) => {
            let field = codegen.resolve_ident(*field_name);
            if !super::is_effectful(object) {
                let mut w = CodeWriter::new();
                super::generate_place_expr(codegen, object, &mut w)?;
                return Ok(format!("{}.{field}", w.finish()));
            }
            // An index chain rooted at a plain place (e.g. `holders[next()].items`)
            // binds each effectful index once and writes through the original place
            // for both reference types and value types.
            let mut sub_preamble = Vec::new();
            let mut sub_counter = *counter;
            if matches!(
                peel_mut_marks(object).kind,
                HirExpressionKind::Index(..) | HirExpressionKind::Field(..)
            ) && let Ok(obj_place) =
                build_boxed_inout_place(codegen, object, &mut sub_counter, &mut sub_preamble)
            {
                *counter = sub_counter;
                preamble.extend(sub_preamble);
                return Ok(format!("{obj_place}.{field}"));
            }
            // An arbitrary effectful receiver can only be `let`-bound once when
            // it is a Swift class (reference type); a value-type copy would lose
            // the `defer` writeback.
            if codegen.struct_def_of_expr(object).is_some() {
                let recv_temp = format!("_fabarg_recv_{}_{}", expr.id.0, *counter);
                *counter += 1;
                let mut w = CodeWriter::new();
                generate_expr(codegen, object, &mut w)?;
                preamble.push(format!("let {recv_temp} = {}; ", w.finish()));
                return Ok(format!("{recv_temp}.{field}"));
            }
            Err(CodegenError::not_yet(
                "passing a field of an effectful value expression to a mut parameter that may rebind it is not supported in Swift"
                    .to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_collection_aliased_mut_arg_rebind_unsupported",
                )],
            ))
        }
        _ => {
            if super::is_effectful(expr) {
                return Err(CodegenError::not_yet(
                    "passing an effectful expression to a mut parameter that may rebind it is not supported in Swift"
                        .to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "swift_collection_aliased_mut_arg_rebind_unsupported",
                    )],
                ));
            }
            let mut w = CodeWriter::new();
            super::generate_place_expr(codegen, expr, &mut w)?;
            Ok(w.finish())
        }
    }
}

fn peel_mut_marks(mut expr: &HirExpression) -> &HirExpression {
    while let HirExpressionKind::Marked { expr: inner, .. } = &expr.kind {
        expr = inner;
    }
    expr
}

/// Wrap a call expression in an IIFE that boxes any unboxed non-local places
/// targeting `inout FaberRef<T>` parameters and writes them back via `defer`.
///
/// `emit_prefix` writes the receiver/callee before the argument temp map is
/// installed, so nested calls inside a receiver or callee cannot steal this
/// call's active temp bindings.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_with_boxed_inout_temps<P, A>(
    codegen: &SwiftCodegen<'_>,
    temp_args: &[(usize, &HirExpression)],
    needs_try: bool,
    is_async: bool,
    try_prefix: &str,
    emit_prefix: P,
    emit_args: A,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError>
where
    P: FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    A: FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
{
    if temp_args.is_empty() {
        writer.write(try_prefix);
        emit_prefix(writer)?;
        return emit_args(writer);
    }
    if is_async {
        return Err(CodegenError::not_yet(
            "passing an unboxed non-local place to an async mut parameter that may rebind it is not supported in Swift"
                .to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_async_unboxed_mut_rebind_arg_unsupported",
            )],
        ));
    }
    // Pre-build all places so any unsupported effectful place fails cleanly
    // before emitting partial wrapper syntax.
    let mut preamble = Vec::new();
    let mut bindings = Vec::with_capacity(temp_args.len());
    let mut counter = 0usize;
    for &(arg_idx, raw_expr) in temp_args {
        let place = build_boxed_inout_place(codegen, raw_expr, &mut counter, &mut preamble)?;
        let temp_name = format!("_fabarg_{}_{arg_idx}", raw_expr.id.0);
        bindings.push((raw_expr.id, temp_name, place));
    }
    codegen.uses_ref_box.set(true);
    let inner_throws = needs_try;
    writer.write(try_prefix);
    writer.write(if inner_throws {
        "({ () throws in "
    } else {
        "({ "
    });
    for line in &preamble {
        writer.write(line);
    }
    let mut temp_map = handroll::FxHashMap::default();
    let mut defer_writes = Vec::with_capacity(bindings.len());
    for (expr_id, temp_name, place) in bindings {
        writer.write(&format!("var {temp_name} = FaberRef({place}); "));
        defer_writes.push(format!("defer {{ {place} = {temp_name}.value }}; "));
        temp_map.insert(expr_id, temp_name);
    }
    for d in &defer_writes {
        writer.write(d);
    }
    writer.write(if inner_throws {
        "return try "
    } else {
        "return "
    });
    let emit = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
        emit_prefix(writer)?;
        let prev = codegen.active_boxed_inout_temp_args.replace(temp_map);
        let res = emit_args(writer);
        codegen.active_boxed_inout_temp_args.replace(prev);
        res
    };
    let result = if inner_throws {
        codegen.within_throwing_closure(|| emit(writer))
    } else {
        emit(writer)
    };
    result?;
    writer.write(" })()");
    Ok(())
}

/// The declared type of an operand's Swift storage, looking through the
/// argument-coercion retype.
///
/// WHY: the typecheck types an argument at its destination, so an
/// `ascii ∪ none` call result entering a `string ∪ none` parameter is typed
/// `string ∪ none` even though the call still returns the `[UInt8]?`
/// carrier. The widening decisions above need the operand's own carrier,
/// which for a call result is the callee's declared return type, for a field
/// / index / optional-chain the member's declared type, for a coalesce the
/// operands' declared carriers, and for an `ascii` or integer literal its
/// carrier kind.
fn declared_operand_ty(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    match &expr.kind {
        HirExpressionKind::Marked { expr: inner, .. }
        | HirExpressionKind::Widen { operand: inner, .. } => declared_operand_ty(codegen, inner),
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id).or(expr.ty),
        HirExpressionKind::Call(callee, ..) => match &callee.kind {
            HirExpressionKind::Path(def_id) => codegen.callable_ret_ty(*def_id),
            // `h?pick()` lowers as Call(OptionalChain(h, Member(pick)), args):
            // the callee is the chained member, and the call's return is that
            // method's declared return type.
            HirExpressionKind::Field(receiver, name)
            | HirExpressionKind::OptionalChain(receiver, HirOptionalChainKind::Member(name)) => {
                method_declared_ret_ty(codegen, receiver, *name)
            }
            _ => None,
        },
        HirExpressionKind::MethodCall(receiver, name, ..) => {
            method_declared_ret_ty(codegen, receiver, *name)
        }
        HirExpressionKind::Field(object, field) => {
            field_declared_ty(codegen, object, *field).or(expr.ty)
        }
        HirExpressionKind::Index(object, _) => {
            index_element_declared_ty(codegen, object).or(expr.ty)
        }
        HirExpressionKind::OptionalChain(object, chain) => {
            optional_chain_declared_ty(codegen, object, chain).or(expr.ty)
        }
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => {
            coalesce_declared_ty(codegen, lhs, rhs).or(expr.ty)
        }
        HirExpressionKind::Literal(HirLiteral::Ascii(_)) => {
            Some(codegen.types.primitive(Primitive::Ascii))
        }
        HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => {
            Some(codegen.types.primitive(Primitive::Int))
        }
        _ => expr.ty,
    }
}

/// Declared return type of a method on a struct/interface-typed receiver.
fn method_declared_ret_ty(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    name: Symbol,
) -> Option<TypeId> {
    codegen
        .receiver_struct_def(receiver)
        // A contract-typed receiver resolves through the interface the
        // same way the sibling method-call sites do.
        .or_else(|| codegen.receiver_interface_def(receiver))
        .and_then(|struct_def| codegen.method_def_id(struct_def, name))
        .and_then(|def_id| codegen.callable_ret_ty(def_id))
}

/// Declared type of a genus/class instance field, read from the object's
/// nominal definition rather than the use-site (destination-retyped) type.
fn field_declared_ty(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    field: Symbol,
) -> Option<TypeId> {
    let mut ty = declared_operand_ty(codegen, object).or(object.ty)?;
    loop {
        match codegen.types.get(ty) {
            Type::Ref(_, next) | Type::Alias(_, next) | Type::Option(next) => ty = *next,
            Type::Applied(base, _) => ty = *base,
            Type::Struct(def_id) => {
                return codegen
                    .struct_instance_fields(*def_id)
                    .and_then(|fields| fields.iter().find(|(name, _, _)| *name == field))
                    .map(|(_, field_ty, _)| *field_ty);
            }
            _ => return None,
        }
    }
}

/// Whether a genus/class instance field is `sponte` (Swift optional storage
/// even when the field's declared type is a plain payload).
fn field_is_sponte(codegen: &SwiftCodegen<'_>, object: &HirExpression, field: Symbol) -> bool {
    let mut ty = declared_operand_ty(codegen, object).or(object.ty);
    while let Some(id) = ty {
        match codegen.types.get(id) {
            Type::Ref(_, next) | Type::Alias(_, next) | Type::Option(next) => ty = Some(*next),
            Type::Applied(base, _) => ty = Some(*base),
            Type::Struct(def_id) => {
                return codegen
                    .struct_instance_fields(*def_id)
                    .and_then(|fields| fields.iter().find(|(name, _, _)| *name == field))
                    .is_some_and(|(_, _, sponte)| *sponte);
            }
            _ => return false,
        }
    }
    false
}

/// Declared element/value type of an index expression's receiver collection.
fn index_element_declared_ty(codegen: &SwiftCodegen<'_>, object: &HirExpression) -> Option<TypeId> {
    let mut ty = declared_operand_ty(codegen, object).or(object.ty)?;
    loop {
        match codegen.types.get(ty) {
            Type::Ref(_, next) | Type::Alias(_, next) | Type::Option(next) => ty = *next,
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. }
            | Type::Queue(elem)
            | Type::BoundedQueue { element: elem, .. }
            | Type::Stack(elem)
            | Type::BoundedStack { element: elem, .. } => return Some(*elem),
            Type::Map(_, value) | Type::Ledger(_, value) => return Some(*value),
            _ => return None,
        }
    }
}

/// Declared type of an optional-chain result: the member/index/call's own
/// carrier, not the destination-retyped use-site type.
fn optional_chain_declared_ty(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    chain: &HirOptionalChainKind,
) -> Option<TypeId> {
    match chain {
        HirOptionalChainKind::Member(field) => field_declared_ty(codegen, object, *field),
        HirOptionalChainKind::Index(_) => index_element_declared_ty(codegen, object),
        HirOptionalChainKind::Call(_) => {
            // A chained call keeps the callee's declared return. Faber may
            // nest `h?pick` as OptionalChain(h, Member(pick)) under an
            // OptionalChain(_, Call(args)) link; resolve that shape too.
            match &object.kind {
                HirExpressionKind::Path(def_id) => codegen.callable_ret_ty(*def_id),
                HirExpressionKind::Field(receiver, name)
                | HirExpressionKind::OptionalChain(receiver, HirOptionalChainKind::Member(name)) => {
                    method_declared_ret_ty(codegen, receiver, *name)
                }
                _ => None,
            }
        }
    }
}

/// Declared payload carrier of a coalesce, taken from the operands rather
/// than the destination retype. Optionality of the Swift value is separate:
/// a chained plain field is declared `T` but emits `T?` when the receiver is
/// nullable ([`coalesce_forwards_optional_storage`]).
fn coalesce_declared_ty(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<TypeId> {
    let left = declared_operand_ty(codegen, lhs)?;
    let right = declared_operand_ty(codegen, rhs)?;
    let left_payload = super::optional_payload(codegen, left);
    let right_payload = super::optional_payload(codegen, right);
    match (left_payload, right_payload) {
        // `T ∪ none coalesce T` → plain `T` storage.
        (Some(_), None) => Some(right),
        // Both optional → optional storage (still `T ∪ none`).
        (Some(_), Some(_)) => Some(left),
        // Plain coalesce of non-optionals keeps the left carrier.
        (None, None) => Some(left),
        // Unusual `T coalesce T ∪ none` keeps the left (plain) carrier.
        // A chain whose declaration is plain but whose emission is `T?`
        // is still reported as plain here so widening keeps the payload
        // (`ascii` → `String`); storage optionality is decided below.
        (None, Some(_)) => Some(left),
    }
}

/// Whether `??` emits optional Swift storage.
///
/// `T? ?? T` is plain `T` and decodes directly. `T? ?? T?` stays `T?`, so the
/// whole parenthesized result is mapped once. Swift evaluates the right
/// operand only when the left is nil, and mapping the result (not each side)
/// keeps that laziness. A chained plain member counts as `T?` when the chain
/// itself emits an optional, even though the member's declaration is plain.
fn coalesce_forwards_optional_storage(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    operand_emits_swift_optional(codegen, lhs) && operand_emits_swift_optional(codegen, rhs)
}

/// Whether `expr` as emitted is Swift optional storage, including an optional
/// chain over a plain member and a coalesce of two such operands.
fn operand_emits_swift_optional(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Marked { expr: inner, .. }
        | HirExpressionKind::Widen { operand: inner, .. } => {
            operand_emits_swift_optional(codegen, inner)
        }
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => {
            coalesce_forwards_optional_storage(codegen, lhs, rhs)
        }
        HirExpressionKind::Field(object, field) => {
            field_declared_ty(codegen, object, *field)
                .is_some_and(|ty| super::optional_payload(codegen, ty).is_some())
                || field_is_sponte(codegen, object, *field)
        }
        HirExpressionKind::OptionalChain(..) => super::expr_is_swift_optional(codegen, expr),
        HirExpressionKind::Call(callee, ..)
            if matches!(callee.kind, HirExpressionKind::OptionalChain(..)) =>
        {
            super::expr_is_swift_optional(codegen, expr)
        }
        _ => declared_operand_ty(codegen, expr)
            .is_some_and(|ty| super::optional_payload(codegen, ty).is_some()),
    }
}

/// Whether appending `.map` to the emitted form of `expr` needs parentheses.
///
/// Postfix forms (`path`, field, index, call, method call) bind `.map`
/// correctly. An optional chain must not absorb `.map` into the chain
/// (`a?.b.map` maps the member, not the optional result), and a coalesce
/// must not parse as `a ?? b.map`.
fn map_forward_needs_parens(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Marked { expr: inner, .. }
        | HirExpressionKind::Widen { operand: inner, .. } => map_forward_needs_parens(inner),
        HirExpressionKind::Path(_)
        | HirExpressionKind::Field(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::MethodCall(..)
        | HirExpressionKind::Literal(_) => false,
        // `h?pick()` lowers as Call(OptionalChain(h, Member(pick)), …) and
        // emits `l_h?.pick()`; without parens `.map` joins the optional chain.
        HirExpressionKind::Call(callee, ..) => {
            matches!(&callee.kind, HirExpressionKind::OptionalChain(..))
        }
        HirExpressionKind::OptionalChain(..)
        | HirExpressionKind::Binary(HirBinOp::Coalesce, ..) => true,
        _ => true,
    }
}

fn write_call_arguments_inner(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
    labels: Option<&[Option<Symbol>]>,
    param_tys: Option<&[TypeId]>,
    param_modes: Option<&[SemanticParamMode]>,
    emit_labels: bool,
    trailing: &[String],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Even a call without shape obligations is an enclosing argument scope;
    // it cannot supply a reusable argument-axis carrier.
    codegen
        .enclosing_shape_calls
        .borrow_mut()
        .push(crate::shape_boundary::EnclosingCall {
            witnesses: Vec::new(),
            arguments: Vec::new(),
        });
    let result = write_call_arguments_inner_scoped(
        codegen,
        callee_def,
        args,
        labels,
        param_tys,
        param_modes,
        emit_labels,
        trailing,
        writer,
    );
    codegen.enclosing_shape_calls.borrow_mut().pop();
    result
}

fn write_call_arguments_inner_scoped(
    codegen: &SwiftCodegen<'_>,
    callee_def: Option<DefId>,
    args: &[HirCallArg],
    labels: Option<&[Option<Symbol>]>,
    param_tys: Option<&[TypeId]>,
    param_modes: Option<&[SemanticParamMode]>,
    emit_labels: bool,
    trailing: &[String],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let active_boxed_temps = codegen.active_boxed_inout_temp_args.take();
    writer.write("(");
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            writer.write(", ");
        }
        if emit_labels {
            if let Some(label) = arg.name {
                writer.write(&codegen.resolve_ident(label));
                writer.write(": ");
            } else if let Some(labels) = labels
                && let Some(Some(param_label)) = labels.get(i)
            {
                writer.write(&codegen.resolve_ident(*param_label));
                writer.write(": ");
            }
        }
        let dest_ty = param_tys.and_then(|tys| tys.get(i)).copied();
        // A nullable destination (`T ∪ none`) is Swift `T?`: payload widening
        // and union-case selection apply to its non-`none` member.
        let dest_payload = dest_ty
            .and_then(|ty| super::optional_payload(codegen, ty))
            .or(dest_ty);
        let widen = dest_payload.is_some_and(|ty| super::is_text_dest(codegen, ty))
            && (super::is_ascii_carrier(codegen, &arg.expr)
                || super::optional_payload_of_expr(codegen, &arg.expr)
                    .is_some_and(|ty| super::is_ascii_type(codegen, ty))
                || declared_operand_ty(codegen, &arg.expr)
                    .and_then(|ty| super::optional_payload(codegen, ty).or(Some(ty)))
                    .is_some_and(|ty| super::is_ascii_type(codegen, ty)));
        let inf_widen = dest_payload.is_some_and(|ty| super::inf::is_inf_type(codegen, ty))
            && !super::inf::is_inf_expr(codegen, &arg.expr)
            && !super::is_nil_literal_expr(&arg.expr)
            // An operand whose declared carrier is already the `Magnus`
            // payload forwards unchanged; wrapping it again would widen a
            // `Magnus?` through the integer constructors.
            && !declared_operand_ty(codegen, &arg.expr)
                .and_then(|ty| super::optional_payload(codegen, ty).or(Some(ty)))
                .is_some_and(|ty| super::inf::is_inf_type(codegen, ty));
        let mutable = (param_modes
            .and_then(|modes| modes.get(i))
            .is_some_and(|mode| *mode == SemanticParamMode::MutRef)
            || param_tys.and_then(|tys| tys.get(i)).is_some_and(|ty| {
                codegen.types.peel_access_marker(*ty).0 == Some(radix_types::AccessMarker::Mut)
            })
            || matches!(arg.marker, Some(radix_hir::HirArgMarker::Mut)))
            && param_tys
                .and_then(|tys| tys.get(i))
                .is_none_or(|ty| crate::types::payload_needs_inout(codegen, *ty));
        // Forwarding a nullable binding (`T ∪ none` storage, or a legacy defaultless
        // `sponte` slot) into a nullable parameter passes the optional storage
        // (`T?`), never the narrowed payload unwrap: an omitted argument stays
        // nil instead of trapping.
        let forward_expr = match &arg.expr.kind {
            HirExpressionKind::Widen { operand, .. }
                if dest_payload.is_some_and(|ty| super::inf::is_inf_type(codegen, ty)) =>
            {
                operand.as_ref()
            }
            _ => &arg.expr,
        };
        let arg_optional = super::optional_payload_of_expr(codegen, forward_expr).is_some();
        // The operand's declared storage, read through the coercion retype.
        let declared_ty = declared_operand_ty(codegen, forward_expr);
        let declared_payload =
            declared_ty.and_then(|ty| super::optional_payload(codegen, ty).or(Some(ty)));
        let forward_optional = !mutable
            && (dest_ty.is_some_and(|ty| super::is_swift_optional_type(codegen, ty))
                || callee_def.is_some_and(|def| codegen.callable_optional_param(def, i)))
            && (arg_optional
                || matches!(
                    &forward_expr.kind,
                    HirExpressionKind::Path(def_id) if codegen.is_optional_binding(*def_id)
                ));
        // Whether the operand's Swift value is the optional storage itself
        // (forward it through `.map`) or a plain payload value the optional
        // parameter accepts by Swift's implicit promotion (wrap the payload).
        let forward_storage_optional = match &forward_expr.kind {
            HirExpressionKind::Path(def_id) => codegen.is_optional_binding(*def_id) || arg_optional,
            // A call/method/field/index result keeps its declared carrier as
            // Swift storage even when the argument was retyped to the
            // destination. A call whose callee is an optional chain
            // (`h?pick()`) emits `T?` when the receiver chain is nullable,
            // even if the method's declared result is plain `T`.
            HirExpressionKind::Call(callee, ..) => {
                let payload_optional = declared_ty
                    .and_then(|ty| super::optional_payload(codegen, ty))
                    .is_some();
                let receiver_chain_optional = match &callee.kind {
                    HirExpressionKind::OptionalChain(object, chain) => {
                        super::option::optional_chain_produces_swift_optional(
                            codegen, object, chain,
                        )
                    }
                    _ => false,
                };
                payload_optional || receiver_chain_optional
            }
            HirExpressionKind::MethodCall(..) | HirExpressionKind::Index(..) => declared_ty
                .and_then(|ty| super::optional_payload(codegen, ty))
                .is_some(),
            HirExpressionKind::Field(object, field) => {
                declared_ty
                    .and_then(|ty| super::optional_payload(codegen, ty))
                    .is_some()
                    || field_is_sponte(codegen, object, *field)
            }
            HirExpressionKind::OptionalChain(..) => {
                // A chain on a non-optional link emits plain `T`, not `T?`
                // (`expr_is_swift_optional`, `optional_chain_produces_swift_optional`),
                // so `.map` on its emission would bind to the payload
                // (`[UInt8].map` → `[String]`). Delegate to the same contract
                // the chain emitter itself uses.
                super::expr_is_swift_optional(codegen, forward_expr)
            }
            HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => {
                coalesce_forwards_optional_storage(codegen, lhs, rhs)
            }
            // A literal never carries optional storage.
            HirExpressionKind::Literal(_) => false,
            _ => arg_optional,
        };
        if let Some(temp_name) = active_boxed_temps.get(&arg.expr.id) {
            writer.write("&");
            writer.write(temp_name);
            continue;
        }
        let use_boxed_inout = match callee_def {
            Some(def_id) if codegen.public_boxed_rebind_shims.contains(&def_id) => {
                codegen.in_boxed_rebind_shim_call.get()
            }
            _ => true,
        };
        let target_idx = resolve_arg_target_idx(arg, i, labels).unwrap_or(i);
        if use_boxed_inout && codegen.is_boxed_inout_rebind_param_at(callee_def, target_idx) {
            writer.write("&");
            if let Some(arg_def) = peel_marked_path(&arg.expr)
                && (codegen.boxed_collection_locals.contains(&arg_def)
                    || codegen.boxed_value_params.contains(&arg_def))
            {
                writer.write(&crate::stmt::shared_collection_box_name(
                    &codegen.resolve_def(arg_def),
                ));
                continue;
            }
            if let Some((object, field_name)) = peel_marked_field(codegen, &arg.expr) {
                super::write_boxed_field_place(codegen, object, field_name, writer)?;
                continue;
            }
            return Err(CodegenError::not_yet(
                "passing an unboxed place to a mut parameter that may rebind it is not supported in Swift"
                    .to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_collection_aliased_mut_arg_rebind_unsupported",
                )],
            ));
        }
        if codegen.is_boxed_param_at(callee_def, i) {
            if mutable
                && let Some(arg_def) = peel_marked_path(&arg.expr)
                && codegen.boxed_collection_locals.contains(&arg_def)
            {
                let callee_rebinds_param = match callee_def {
                    Some(def_id) if codegen.known_local_callees.contains(&def_id) => codegen
                        .reassigned_in_param_positions
                        .get(&def_id)
                        .is_some_and(|positions| positions.contains(&i)),
                    _ => true,
                };
                if callee_rebinds_param {
                    return Err(CodegenError::not_yet(
                        "passing an aliased collection to a mut parameter that may rebind it is not supported in Swift"
                            .to_owned(),
                        vec![DiagnosticArg::new(
                            "issue",
                            "swift_collection_aliased_mut_arg_rebind_unsupported",
                        )],
                    ));
                }
            }
            let dest_ty = param_tys
                .and_then(|tys| tys.get(i))
                .map(|ty| codegen.types.peel_access_marker(*ty).1);
            if matches!(
                arg.marker,
                Some(radix_hir::HirArgMarker::Copy | radix_hir::HirArgMarker::Own)
            ) {
                codegen.uses_ref_box.set(true);
                writer.write("FaberRef(");
                if arg.marker == Some(radix_hir::HirArgMarker::Copy)
                    && dest_ty.or(arg.expr.ty).is_some_and(|ty| {
                        super::collection::type_holds_class_instance(codegen, ty, 0)
                    })
                {
                    let mut inner_expr = arg.expr.clone();
                    if inner_expr.ty.is_none() {
                        inner_expr.ty = dest_ty;
                    }
                    let copy_expr = radix_hir::HirExpression {
                        id: arg.expr.id,
                        kind: HirExpressionKind::Marked {
                            marker: radix_hir::HirArgMarker::Copy,
                            expr: Box::new(inner_expr),
                        },
                        ty: arg.expr.ty.or(dest_ty),
                        span: arg.expr.span,
                    };
                    crate::stmt::write_local_init(codegen, &copy_expr, dest_ty, writer)?;
                } else {
                    crate::stmt::write_local_init(codegen, &arg.expr, dest_ty, writer)?;
                }
                writer.write(")");
            } else {
                super::write_collection_box_expr(codegen, &arg.expr, dest_ty, writer)?;
            }
            continue;
        }
        if mutable {
            if let Some(arg_def) = peel_marked_path(&arg.expr)
                && codegen.boxed_collection_locals.contains(&arg_def)
            {
                let callee_rebinds_param = match callee_def {
                    Some(def_id) if codegen.known_local_callees.contains(&def_id) => codegen
                        .reassigned_in_param_positions
                        .get(&def_id)
                        .is_some_and(|positions| positions.contains(&i)),
                    _ => true,
                };
                if callee_rebinds_param {
                    return Err(CodegenError::not_yet(
                        "passing an aliased collection to a mut parameter that may rebind it is not supported in Swift"
                            .to_owned(),
                        vec![DiagnosticArg::new(
                            "issue",
                            "swift_collection_aliased_mut_arg_rebind_unsupported",
                        )],
                    ));
                }
            }
            writer.write("&");
        }
        let forward_inf_widen = dest_payload.is_some_and(|ty| super::inf::is_inf_type(codegen, ty))
            && !super::inf::is_inf_expr(codegen, forward_expr)
            && !super::is_nil_literal_expr(forward_expr)
            && !declared_payload.is_some_and(|ty| super::inf::is_inf_type(codegen, ty));
        // A class or class-holding container passed by `copy` must be
        // snapshotted here, before Swift evaluates later arguments. Copying
        // only in the callee is too late (and unmarked params don't copy at all).
        let can_copy_forward_optional = !forward_optional
            || (!widen
                && !forward_inf_widen
                && !dest_payload.is_some_and(|ty| super::is_value_union_type(codegen, ty)));
        let copy_type = if arg.marker == Some(radix_hir::HirArgMarker::Copy)
            && !mutable
            && can_copy_forward_optional
        {
            let mut ty = arg.expr.ty;
            while let Some(id) = ty {
                match codegen.types.get(id) {
                    Type::Alias(_, next) | Type::Ref(_, next) => ty = Some(*next),
                    _ => break,
                }
            }
            ty.filter(|id| super::collection::type_holds_class_instance(codegen, *id, 0))
        } else {
            None
        };
        if let Some(ty) = copy_type {
            let union_case = param_tys
                .and_then(|tys| tys.get(i))
                .and_then(|dest| super::union_case_for_expression(codegen, *dest, &arg.expr));
            if let Some((carrier, case_name)) = &union_case {
                writer.write(&format!(
                    "{}.{}(",
                    carrier,
                    crate::ident::swift_ident(case_name)
                ));
            }
            if let Type::Struct(def) = codegen.types.get(ty) {
                super::collection::write_struct_duplicate(codegen, *def, &arg.expr, writer)?;
            } else if let Type::Applied(base, _) = codegen.types.get(ty)
                && let Type::Struct(def) = codegen.types.get(*base)
            {
                super::collection::write_applied_struct_duplicate(
                    codegen, *def, ty, &arg.expr, writer,
                )?;
            } else {
                super::collection::write_value_duplicate(codegen, ty, &arg.expr, writer)?;
            }
            if union_case.is_some() {
                writer.write(")");
            }
        } else if forward_optional
            && (widen
                || forward_inf_widen
                || dest_payload.is_some_and(|ty| super::is_value_union_type(codegen, ty)))
        {
            let union_case = dest_payload
                .and_then(|ty| {
                    declared_payload.and_then(|source| codegen.union_case_for_types(ty, source))
                })
                .or_else(|| {
                    dest_payload
                        .and_then(|ty| super::union_case_for_expression(codegen, ty, forward_expr))
                })
                .or_else(|| {
                    dest_ty
                        .and_then(|ty| super::union_case_for_expression(codegen, ty, forward_expr))
                });
            if !forward_storage_optional {
                // The operand's Swift value is the payload itself (a literal,
                // or a call result whose declared return is not nullable);
                // Swift promotes it into the optional parameter, so the
                // payload adaptation applies without `.map`.
                if widen {
                    writer.write("String(decoding: ");
                    generate_expr(codegen, forward_expr, writer)?;
                    writer.write(", as: UTF8.self)");
                } else if forward_inf_widen {
                    super::inf::write_inf_operand(codegen, forward_expr, writer)?;
                } else if let Some((carrier, case_name)) = &union_case {
                    writer.write(&carrier);
                    writer.write(".");
                    writer.write(&crate::ident::swift_ident(&case_name));
                    writer.write("(");
                    generate_expr(codegen, forward_expr, writer)?;
                    writer.write(")");
                } else {
                    generate_expr(codegen, forward_expr, writer)?;
                }
            } else {
                // Any nullable operand shape forwards its optional storage
                // through `.map` exactly like a binding: the call evaluates
                // once, the payload adaptation sees the non-`none` member,
                // and an absent value stays nil. Non-postfix forms
                // (optional chain, coalesce) are parenthesized so `.map`
                // applies to the optional result, not an inner member.
                let map_parens = map_forward_needs_parens(forward_expr);
                if let HirExpressionKind::Path(def_id) = &forward_expr.kind {
                    // A narrowed optional binding unwraps at the Path read
                    // itself; forward the raw optional storage instead.
                    writer.write(&codegen.resolve_def(*def_id));
                } else {
                    if map_parens {
                        writer.write("(");
                    }
                    generate_expr(codegen, forward_expr, writer)?;
                    if map_parens {
                        writer.write(")");
                    }
                }
                writer.write(".map { ");
                if widen {
                    writer.write("String(decoding: $0, as: UTF8.self)");
                } else if forward_inf_widen {
                    writer.write(
                        if declared_payload
                            .is_none_or(|ty| super::inf::signed_integer_ty(codegen, ty))
                        {
                            "Magnus(Int64($0))"
                        } else {
                            "Magnus(UInt64($0))"
                        },
                    );
                } else if let Some((carrier, case_name)) = &union_case {
                    writer.write(&carrier);
                    writer.write(".");
                    writer.write(&crate::ident::swift_ident(&case_name));
                    writer.write("($0)");
                } else {
                    writer.write("$0");
                }
                writer.write(" }");
            }
        } else if let Some(destination) = param_tys.and_then(|tys| tys.get(i)).copied()
            && !mutable
            && !forward_optional
            && super::bounded_string::is_bounded(codegen, destination)
        {
            super::generate_expr_for_dest(codegen, &arg.expr, Some(destination), writer)?;
        } else if widen && !mutable {
            // An `ascii` / `ascii<N>` argument is the `[UInt8]` carrier; a
            // `string` parameter is a Swift `String`.
            writer.write("String(decoding: ");
            generate_expr(codegen, &arg.expr, writer)?;
            writer.write(", as: UTF8.self)");
        } else if inf_widen && !mutable {
            super::generate_expr_for_dest(codegen, &arg.expr, dest_payload, writer)?;
        } else if !mutable
            && param_tys
                .and_then(|tys| tys.get(i))
                .is_some_and(|ty| super::is_value_union_type(codegen, *ty))
        {
            let destination = param_tys.and_then(|tys| tys.get(i)).copied();
            super::generate_expr_for_dest(codegen, &arg.expr, destination, writer)?;
        } else if forward_optional {
            if let HirExpressionKind::Path(def_id) = &forward_expr.kind {
                // A narrowed optional binding unwraps at the Path read itself;
                // forward the raw optional storage instead.
                writer.write(&codegen.resolve_def(*def_id));
            } else {
                // A nullable non-Path operand whose Swift carrier already
                // matches the optional parameter forwards unchanged.
                generate_expr(codegen, forward_expr, writer)?;
            }
        } else if mutable && super::bounded_string::is_bounded_expr(codegen, &arg.expr) {
            super::generate_place_expr(codegen, &arg.expr, writer)?;
        } else {
            generate_expr(codegen, &arg.expr, writer)?;
        }
    }
    for (index, value) in trailing.iter().enumerate() {
        if index > 0 || !args.is_empty() {
            writer.write(", ");
        }
        writer.write(value);
    }
    writer.write(")");
    Ok(())
}

/// Parameter count and element-widening facts for one spread call.
pub(super) struct SpreadShape {
    /// The spread operand's array type, used to type the closure parameter.
    array_ty: TypeId,
    /// The array's element type.
    elem_ty: TypeId,
    /// One entry per callee parameter; `None` when the parameter type is unknown.
    param_tys: Vec<Option<TypeId>>,
}

/// Recognize a single array spread argument feeding a multi-parameter callee.
///
/// The callee's type supplies the parameter types; otherwise a direct path's
/// label list supplies only the count.
pub(super) fn spread_call_shape(
    codegen: &SwiftCodegen<'_>,
    callee: &HirExpression,
    args: &[HirCallArg],
    labels: Option<&[Option<Symbol>]>,
) -> Option<SpreadShape> {
    let [arg] = args else {
        return None;
    };
    if !arg.spread {
        return None;
    }
    let param_tys: Vec<Option<TypeId>> = match callee.ty.map(|ty| codegen.ty(ty)) {
        Some(Type::Func(sig)) => sig.params.iter().map(|param| Some(param.ty)).collect(),
        _ => labels?.iter().map(|_| None).collect(),
    };
    if param_tys.len() <= 1 {
        return None;
    }
    let array_ty = arg.expr.ty?;
    let Type::Array(elem_ty) = codegen.ty(array_ty) else {
        return None;
    };
    Some(SpreadShape {
        array_ty,
        elem_ty: *elem_ty,
        param_tys,
    })
}

/// Emit `callee(label: xs[0], ...)` for a spread call, binding a non-path
/// operand once through a closure parameter.
///
/// `needs_try` marks a failable callee: when the spread wraps a closure,
/// `try ` is required inside the closure body, while `outer_try` prefixes the
/// outer expression (empty inside `call ⊥ default`, where the enclosing `try?`
/// covers the closure invocation).
#[allow(clippy::too_many_arguments)]
pub(super) fn write_spread_call(
    codegen: &SwiftCodegen<'_>,
    callee: &HirExpression,
    array: &HirExpression,
    shape: &SpreadShape,
    labels: Option<&[Option<Symbol>]>,
    needs_try: bool,
    outer_try: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let direct = matches!(array.kind, HirExpressionKind::Path(_));
    if !direct {
        writer.write(outer_try);
        writer.write(&format!(
            "({{ ({SPREAD_PARAM}: {}) in ",
            crate::types::type_to_swift(codegen, shape.array_ty)?
        ));
        if needs_try {
            writer.write("try ");
        }
        codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
            if let HirExpressionKind::Path(def_id) = &callee.kind {
                writer.write(&codegen.resolve_def(*def_id));
            } else {
                generate_expr(codegen, callee, writer)?;
            }
            Ok(())
        })?;
    } else {
        writer.write(outer_try);
        if let HirExpressionKind::Path(def_id) = &callee.kind {
            writer.write(&codegen.resolve_def(*def_id));
        } else {
            generate_expr(codegen, callee, writer)?;
        }
    }
    writer.write("(");
    for (idx, param_ty) in shape.param_tys.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        if let Some(Some(label)) = labels.and_then(|labels| labels.get(idx)) {
            writer.write(&codegen.resolve_ident(*label));
            writer.write(": ");
        }
        let widen = param_ty.is_some_and(|param_ty| {
            matches!(
                (codegen.ty(shape.elem_ty), codegen.ty(param_ty)),
                (
                    Type::Primitive(Primitive::Int),
                    Type::Primitive(Primitive::Float)
                )
            )
        });
        if widen {
            writer.write("Double(");
        }
        if direct {
            generate_expr(codegen, array, writer)?;
        } else {
            writer.write(SPREAD_PARAM);
        }
        writer.write(&format!("[{idx}]"));
        if widen {
            writer.write(")");
        }
    }
    writer.write(")");
    if !direct {
        writer.write(" })(");
        codegen
            .enclosing_shape_calls
            .borrow_mut()
            .push(crate::shape_boundary::EnclosingCall {
                witnesses: Vec::new(),
                arguments: Vec::new(),
            });
        let result = generate_expr(codegen, array, writer);
        codegen.enclosing_shape_calls.borrow_mut().pop();
        result?;
        writer.write(")");
    }
    Ok(())
}

/// Closure parameter that holds a non-path spread operand.
const SPREAD_PARAM: &str = "faberSpread";
