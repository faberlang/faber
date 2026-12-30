//! Function and method call lowering for the Swift backend.
//!
//! Handles direct function calls, method calls on instances, and
//! `self`-qualified method calls inside class bodies. Default
//! parameter values are resolved from the callee's HIR signature
//! and inserted when the caller omits trailing arguments.
//!
//! INVARIANTS
//! ==========
//! - Path-to-struct-def in receiver position → `self`.
//! - Default values fill trailing omitted arguments at the call site.
//! - Variant constructors (`finge`) are deferred to SC-005.
//! - A single array spread argument feeding a multi-parameter callee expands
//!   to indexed arguments (see `call_args`), mirroring the Go backend.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind};

use super::call_args::{
    call_uses_boxed_rebind_shim, collect_unboxed_inout_rebind_args, spread_call_shape,
    write_positional_call_arguments_with_trailing, write_spread_call,
    write_typed_call_arguments_with_trailing, write_with_boxed_inout_temps,
};
use super::generate_expr;

/// E3 lane inventory: unsupported-with-diagnostic. Swift's `throws` surface
/// has no typed enum error carrier for a declaration-owned conversion arm.
pub(super) fn unsupported_error_conversion() -> CodegenError {
    CodegenError::not_yet(
        "declared error conversion propagation is unsupported on the Swift target".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "swift_error_conversion_unsupported",
        )],
    )
}

/// Emit a plain function or method call.
pub(super) fn generate_call_expr(
    codegen: &SwiftCodegen<'_>,
    call_id: radix_hir::HirId,
    callee: &HirExpression,
    args: &[HirCallArg],
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A free function whose declared return shape mentions a size parameter
    // that no parameter type carries needs that size as a trailing argument.
    // Only a direct path to a declared callable can supply it; a callable value
    // has no declaration-owned witness, so it refuses.
    let shape_checked = !codegen.shape_call_relations(call_id).is_empty()
        || !codegen.shape_call_size_bindings(call_id).is_empty();
    // The argument tuple is bound by the shape-checked call form, so only that
    // form can carry an argument-axis witness without re-evaluating an argument.
    let tuple = format!(
        "__fabshape_args_{}",
        radix_codegen_shared::hygiene::temp(call_id.0)
    );
    let trailing = trailing_size_arguments(
        codegen,
        call_id,
        callee,
        result_ty,
        shape_checked.then_some((tuple.as_str(), args)),
    )?;
    // For calls to failable functions, emit `try` prefix (SC-006).
    let needs_try = match &callee.kind {
        HirExpressionKind::Path(def_id) => {
            codegen.is_failable_def(*def_id)
                || callee_has_error_channel(codegen, callee)
                || matches!(
                    codegen.selective_binding(*def_id),
                    Some(crate::SelectiveBinding::NamespaceMember { namespace, member })
                        if codegen.is_failable_namespace_method(namespace, member)
                )
        }
        _ => callee_has_error_channel(codegen, callee),
    };

    // D17.8: directly in `main` with no handler the failure aborts. Inside a
    // `call ⊥ default` body an enclosing `((try? ` covers the expression, so
    // the inner call emits no redundant `try` / `try?` or `faberTryBang`.
    let unhandled = needs_try && !codegen.in_call_default.get() && codegen.unhandled_call_aborts();
    let try_prefix = if !needs_try || codegen.in_call_default.get() {
        ""
    } else {
        "try "
    };
    let optional_method = match &callee.kind {
        HirExpressionKind::OptionalChain(
            receiver,
            radix_hir::HirOptionalChainKind::Member(method),
        ) => Some((receiver.as_ref(), *method)),
        _ => None,
    };
    let method_receiver_def = optional_method.and_then(|(receiver, _)| {
        codegen
            .receiver_struct_def(receiver)
            .or_else(|| codegen.receiver_interface_def(receiver))
    });
    let positional_package_call =
        codegen.is_package_member_mode() && matches!(callee.kind, HirExpressionKind::Path(_));
    let labels = optional_method
        .and_then(|(receiver, method)| {
            method_receiver_def
                .and_then(|def_id| codegen.method_labels(def_id, method))
                .or_else(|| codegen.bound_method_labels(receiver, method))
        })
        .or_else(|| {
            // A package member's free functions declare no external labels:
            // sibling calls reach them through their namespace enum, which
            // carries no callee signature metadata.
            if positional_package_call {
                return None;
            }
            if let HirExpressionKind::Path(def_id) = &callee.kind {
                codegen.callable_labels(*def_id)
            } else {
                None
            }
        });
    if shape_checked {
        return write_shape_checked_call(
            codegen,
            call_id,
            callee,
            args,
            labels,
            positional_package_call,
            &tuple,
            &trailing,
            writer,
        );
    }
    if let Some(shape) = spread_call_shape(codegen, callee, args, labels) {
        if !trailing.is_empty() {
            // A spread argument expands to exactly the declared parameters, so
            // there is no position left for the trailing size values.
            return Err(CodegenError::not_yet(
                "Swift spread call cannot append a return-only size argument".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_return_only_size_callee_unsupported",
                )],
            ));
        }
        if unhandled {
            codegen.uses_try_bang.set(true);
            codegen.uses_trap_helpers.set(true);
            writer.write("faberTryBang { ");
        }
        write_spread_call(
            codegen,
            callee,
            &args[0].expr,
            &shape,
            labels,
            needs_try,
            try_prefix,
            writer,
        )?;
        if unhandled {
            writer.write(" }");
        }
        return Ok(());
    }
    if unhandled {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { ");
    }
    let callee_def = optional_method
        .and_then(|(_, method)| {
            method_receiver_def.and_then(|def_id| codegen.method_def_id(def_id, method))
        })
        .or(match &callee.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            _ => None,
        });
    let use_boxed_shim = call_uses_boxed_rebind_shim(codegen, callee_def, args, labels);
    let temp_args =
        collect_unboxed_inout_rebind_args(codegen, callee_def, args, labels, use_boxed_shim);
    // S7-U2b: resolve labels from the callee's parameter list so positional
    // source calls emit labeled Swift calls (`adde(10, 20)` → `adde(a: 10,
    // b: 20)`); unknown callees emit positionally.
    let mut param_modes: Option<Vec<radix_types::SemanticParamMode>> = None;
    let optional_method_param_tys = optional_method.and_then(|(receiver, method)| {
        method_receiver_def
            .and_then(|def_id| codegen.method_param_tys(def_id, method))
            .or_else(|| codegen.bound_method_param_tys(receiver, method))
    });
    let param_tys: Option<Vec<radix_types::TypeId>> = optional_method_param_tys
        .map(<[_]>::to_vec)
        .or_else(|| match (&callee.kind, callee.ty) {
            (HirExpressionKind::Path(def_id), _)
                if codegen.callable_param_tys(*def_id).is_some() =>
            {
                codegen.callable_param_tys(*def_id).map(<[_]>::to_vec)
            }
            (_, Some(ty)) => match codegen.ty(ty) {
                radix_types::Type::Func(sig) => {
                    param_modes = Some(sig.params.iter().map(|param| param.mode).collect());
                    Some(sig.params.iter().map(|param| param.ty).collect())
                }
                _ => None,
            },
            _ => None,
        });
    let is_async_call = callee_def.is_some_and(|def| codegen.async_functions.contains(&def))
        || callee.ty.is_some_and(
            |ty| matches!(codegen.ty(ty), radix_types::Type::Func(sig) if sig.is_async),
        );
    write_with_boxed_inout_temps(
        codegen,
        &temp_args,
        needs_try,
        is_async_call,
        try_prefix,
        |writer| {
            // A narrowed union still has union storage; extract its callable payload
            // once before applying it. Optional callable paths unwrap below.
            let narrowed_union = match (&callee.kind, callee.ty) {
                (HirExpressionKind::Path(def_id), Some(member)) => codegen
                    .binding_type(*def_id)
                    .and_then(|union| codegen.union_case_for_types(union, member))
                    .map(|(_, case)| (*def_id, member, case)),
                _ => None,
            };
            if let Some((def_id, member, case)) = narrowed_union {
                writer.write("({ () -> ");
                writer.write(&crate::types::type_to_swift(codegen, member)?);
                writer.write(" in if case let .");
                writer.write(&crate::ident::swift_ident(&case));
                writer.write("(__faber_callee) = ");
                writer.write(&codegen.resolve_def(def_id));
                writer.write(
                    " { return __faber_callee }; fatalError(\"invalid narrowed union\") })()",
                );
            } else if let HirExpressionKind::Path(def_id) = &callee.kind {
                if use_boxed_shim {
                    writer.write(&codegen.boxed_inout_rebind_helper_name(*def_id));
                } else {
                    writer.write(&codegen.resolve_def(*def_id));
                }
                if super::narrowed_use_requires_unwrap(codegen, callee) {
                    writer.write("!");
                }
            } else {
                generate_expr(codegen, callee, writer)?;
            }
            Ok(())
        },
        |writer| {
            let prev_shim = codegen.in_boxed_rebind_shim_call.replace(use_boxed_shim);
            let res = if positional_package_call {
                write_positional_call_arguments_with_trailing(
                    codegen,
                    callee_def,
                    args,
                    param_tys.as_deref(),
                    param_modes.as_deref(),
                    &trailing,
                    writer,
                )
            } else {
                write_typed_call_arguments_with_trailing(
                    codegen,
                    callee_def,
                    args,
                    labels,
                    param_tys.as_deref(),
                    param_modes.as_deref(),
                    &trailing,
                    writer,
                )
            };
            codegen.in_boxed_rebind_shim_call.set(prev_shim);
            res
        },
        writer,
    )?;
    if unhandled {
        writer.write(" }");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_shape_checked_call(
    codegen: &SwiftCodegen<'_>,
    call_id: radix_hir::HirId,
    callee: &HirExpression,
    args: &[HirCallArg],
    labels: Option<&[Option<radix_lexer::Symbol>]>,
    positional: bool,
    tuple: &str,
    trailing: &[String],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Path(def_id) = callee.kind else {
        return Err(CodegenError::not_yet(
            "Swift runtime shape obligations require a direct function call".to_owned(),
            Vec::new(),
        ));
    };
    if args.iter().any(|arg| arg.spread) {
        return Err(CodegenError::not_yet(
            "Swift runtime shape obligations on spread calls are unsupported".to_owned(),
            Vec::new(),
        ));
    }
    let guard_throws = codegen.in_call_default.get() || codegen.can_throw();
    let needs_try = codegen.is_failable_def(def_id) || callee_has_error_channel(codegen, callee);
    let any_throws = needs_try || guard_throws;
    let unhandled = any_throws && !codegen.in_call_default.get() && codegen.unhandled_call_aborts();
    let try_prefix = if !any_throws || codegen.in_call_default.get() {
        ""
    } else {
        "try "
    };
    if unhandled {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { ");
        if any_throws {
            writer.write("try ");
        }
    } else {
        writer.write(try_prefix);
    }
    let param_tys = codegen.callable_param_tys(def_id);
    let param_modes: Option<Vec<radix_types::SemanticParamMode>> = callee.ty.and_then(|ty| {
        if let radix_types::Type::Func(sig) = codegen.ty(ty) {
            Some(sig.params.iter().map(|param| param.mode).collect())
        } else {
            None
        }
    });
    let is_mutable = |index: usize| -> bool {
        (param_modes
            .as_deref()
            .and_then(|modes| modes.get(index))
            .is_some_and(|mode| *mode == radix_types::SemanticParamMode::MutRef)
            || param_tys.and_then(|tys| tys.get(index)).is_some_and(|ty| {
                codegen.types.peel_access_marker(*ty).0 == Some(radix_types::AccessMarker::Mut)
            }))
            && param_tys
                .and_then(|tys| tys.get(index))
                .is_none_or(|ty| crate::types::payload_needs_inout(codegen, *ty))
    };
    let temp_suffix = radix_codegen_shared::hygiene::temp(call_id.0);
    let any_mutable = (0..args.len()).any(&is_mutable);
    if any_mutable {
        // Bind all arguments as closure parameters (with `inout` for mutable
        // places) so every argument—including computed subscripts—is evaluated
        // once in source order while mutations write back to the caller's place.
        writer.write("({ (");
        for index in 0..args.len() {
            if index > 0 {
                writer.write(", ");
            }
            writer.write(&format!("__fabshape_p_{temp_suffix}_{index}: "));
            if is_mutable(index) {
                writer.write("inout ");
            }
            let formal = param_tys
                .and_then(|tys| tys.get(index).copied())
                .map(|ty| codegen.types.peel_access_marker(ty).1);
            let actual = args[index].expr.ty;
            // A class with size guards may also have Swift type parameters.
            // This closure lives at the call site, where the callee's `T`
            // is not in scope; use the checked application's carrier there.
            let nominal = formal
                .and_then(|ty| crate::nominal_size::application(codegen.types, ty))
                .filter(|(def, _)| !codegen.nominal_size_fields(*def).is_empty())
                .and_then(|(def, _)| {
                    actual.filter(|ty| {
                        crate::nominal_size::application(codegen.types, *ty)
                            .is_some_and(|(actual_def, _)| actual_def == def)
                    })
                })
                .map(|ty| codegen.types.peel_access_marker(ty).1);
            let arg_ty = nominal.or(formal).or(actual).ok_or_else(|| {
                CodegenError::not_yet(
                    "Swift shape-checked mutable call requires known argument type".to_owned(),
                    Vec::new(),
                )
            })?;
            writer.write(&crate::types::type_to_swift(codegen, arg_ty)?);
        }
        writer.write(") in let ");
        writer.write(&tuple);
        writer.write(" = (");
        for index in 0..args.len() {
            if index > 0 {
                writer.write(", ");
            }
            writer.write(&format!("__fabshape_p_{temp_suffix}_{index}"));
        }
        if args.len() == 1 {
            // Swift collapses a trailing-comma singleton to its element.
            // A unit second field keeps .0 valid without re-evaluating it.
            writer.write(", ()");
        }
        writer.write("); ");
    } else {
        // A nested return-only call may use an earlier argument as its size
        // witness. Bind those arguments in order before rendering later ones.
        let split = args.len() > 1
            && codegen
                .shape_call_size_bindings(call_id)
                .iter()
                .any(|binding| {
                    matches!(
                        codegen.types.get_index(binding.witness),
                        radix_types::IndexExpr::Runtime(
                            radix_types::RuntimeExtentId::CallArgumentAxis { .. }
                        )
                    )
                });
        writer.write("({ ");
        codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
            if split {
                for index in 0..args.len() {
                    writer.write(&format!("let __fabshape_arg_{temp_suffix}_{index} = "));
                    generate_shape_argument(
                        codegen,
                        call_id,
                        def_id,
                        args,
                        index,
                        Some(&temp_suffix),
                        true,
                        writer,
                    )?;
                    writer.write("; ");
                }
            }
            writer.write("let ");
            writer.write(tuple);
            writer.write(" = (");
            for index in 0..args.len() {
                if index > 0 {
                    writer.write(", ");
                }
                if split {
                    writer.write(&format!("__fabshape_arg_{temp_suffix}_{index}"));
                } else {
                    generate_shape_argument(
                        codegen, call_id, def_id, args, index, None, true, writer,
                    )?;
                }
            }
            Ok(())
        })?;
        if args.len() == 1 {
            // Swift collapses a trailing-comma singleton to its element.
            // A unit second field keeps .0 valid without re-evaluating it.
            writer.write(", ()");
        }
        writer.write("); ");
    }
    codegen.uses_trap_helpers.set(true);
    super::super::shape_boundary::write_call_guards(
        codegen,
        codegen.types,
        call_id,
        def_id,
        &tuple,
        args,
        guard_throws,
        writer,
    )?;
    writer.write("return ");
    if needs_try {
        writer.write("try ");
    }
    writer.write(&codegen.resolve_def(def_id));
    writer.write("(");
    for index in 0..args.len() {
        if index > 0 {
            writer.write(", ");
        }
        if !positional
            && let Some(label) = args[index]
                .name
                .or_else(|| labels.and_then(|labels| labels.get(index).copied().flatten()))
        {
            writer.write(&codegen.resolve_ident(label));
            writer.write(": ");
        }
        if is_mutable(index) {
            writer.write(&format!("&__fabshape_p_{temp_suffix}_{index}"));
        } else {
            writer.write(&format!("{tuple}.{index}"));
        }
    }
    for (index, value) in trailing.iter().enumerate() {
        if index > 0 || !args.is_empty() {
            writer.write(", ");
        }
        writer.write(value);
    }
    if any_mutable {
        writer.write(") }(");
        for index in 0..args.len() {
            if index > 0 {
                writer.write(", ");
            }
            if is_mutable(index) {
                writer.write("&");
            }
            generate_shape_argument(
                codegen,
                call_id,
                def_id,
                args,
                index,
                None,
                !is_mutable(index),
                writer,
            )?;
        }
        writer.write("))");
    } else {
        writer.write(") })()");
    }
    if unhandled {
        writer.write(" }");
    }
    Ok(())
}

fn generate_shape_argument(
    codegen: &SwiftCodegen<'_>,
    call: radix_hir::HirId,
    callee: radix_hir::DefId,
    args: &[HirCallArg],
    index: usize,
    temp_suffix: Option<&str>,
    wrap_optional: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bindings = codegen.shape_call_size_bindings(call);
    let return_only_ordinals: Vec<_> = codegen
        .return_only_size_params(callee)
        .into_iter()
        .filter_map(|name| codegen.function_size_parameter_ordinal(callee, name))
        .collect();
    // Return-only witnesses are supplied by this call's context, not by its
    // arguments. Even an equal unqualified index is not proof of local ownership.
    let scope = super::super::shape_boundary::EnclosingCall {
        witnesses: bindings
            .iter()
            .filter(|binding| {
                !bindings.iter().any(|other| {
                    other.witness == binding.witness
                        && return_only_ordinals.contains(&other.parameter)
                })
            })
            .map(|binding| binding.witness)
            .collect(),
        arguments: args
            .iter()
            .enumerate()
            .map(|(i, arg)| {
                temp_suffix.filter(|_| i < index).and_then(|suffix| {
                    arg.expr
                        .ty
                        .map(|ty| (format!("__fabshape_arg_{suffix}_{i}"), ty))
                })
            })
            .collect(),
    };
    codegen.enclosing_shape_calls.borrow_mut().push(scope);
    let optional_swift_ty = wrap_optional
        .then(|| args[index].expr.ty)
        .flatten()
        .filter(|ty| super::is_swift_optional_type(codegen, *ty))
        .and_then(|ty| crate::types::type_to_swift(codegen, ty).ok());
    let result = if let Some(swift_ty) = optional_swift_ty {
        writer.write("(");
        let res = generate_expr(codegen, &args[index].expr, writer);
        writer.write(" as ");
        writer.write(&swift_ty);
        writer.write(")");
        res
    } else {
        generate_expr(codegen, &args[index].expr, writer)
    };
    codegen.enclosing_shape_calls.borrow_mut().pop();
    result
}

/// The trailing `Int` values a direct call must pass for the callee's
/// return-only size parameters.
///
/// A direct path to a declared callable resolves them from the call's
/// instantiated result shape (or its recorded call witness). Every other
/// callee shape refuses when its signature carries a return-only size.
fn trailing_size_arguments(
    codegen: &SwiftCodegen<'_>,
    call_id: radix_hir::HirId,
    callee: &HirExpression,
    result_ty: Option<radix_types::TypeId>,
    evaluated: Option<(&str, &[radix_hir::HirCallArg])>,
) -> Result<Vec<String>, CodegenError> {
    if let HirExpressionKind::Path(def_id) = &callee.kind
        && codegen.callable_param_tys(*def_id).is_some()
    {
        return crate::shape_boundary::return_only_call_args(
            codegen, call_id, *def_id, result_ty, evaluated,
        );
    }
    if crate::shape_boundary::func_type_return_only_size(codegen, callee.ty).is_some() {
        return Err(CodegenError::not_yet(
            "a Swift callable value cannot carry a return-only size argument".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_return_only_size_callee_unsupported",
            )],
        ));
    }
    Ok(Vec::new())
}

/// Whether a callable value's type declares a Faber error channel.
fn callee_has_error_channel(codegen: &SwiftCodegen<'_>, callee: &HirExpression) -> bool {
    callee.ty.is_some_and(
        |ty| matches!(codegen.ty(ty), radix_types::Type::Func(sig) if sig.err.is_some()),
    )
}

/// A failable generator consumed anywhere but the source of `itera ex`.
/// `FaberSyncThrowingGenerator` carries a throwing pull, not `Sequence`, so
/// only the `while let … = try next()` loop can consume it.
pub(super) fn unsupported_failable_generator_consumer() -> CodegenError {
    CodegenError::not_yet(
        "a Swift failable generator can only be consumed by an `itera ex` loop".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "swift_failable_generator_consumer_unsupported",
        )],
    )
}

/// The yield type when `expr` is a direct call to a failable generator. Its
/// Swift carrier is the throwing `FaberSyncThrowingGenerator`, whose pull
/// rethrows the producer's error into the consuming frame.
pub(super) fn failable_generator_call(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
) -> Option<radix_types::TypeId> {
    let def_id = match &expr.kind {
        HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
            HirExpressionKind::Path(def_id) => *def_id,
            _ => return None,
        },
        HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
            codegen.failable_method_def(receiver, *method)?
        }
        _ => return None,
    };
    if !codegen.is_failable_def(def_id) {
        return None;
    }
    match expr.ty.map(|ty| codegen.ty(ty)) {
        Some(radix_types::Type::Cursor(item)) => Some(*item),
        _ => None,
    }
}
