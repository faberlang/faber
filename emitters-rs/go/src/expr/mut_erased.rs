//! Mutable arguments whose callee slot is an erased carrier (`any`, a union
//! alias, or a named interface).
//!
//! A `mut` parameter of a concrete genus is emitted as a pointer to the
//! caller's storage, so the callee's writes reach the caller's place. An
//! erased parameter is emitted as `*any` or `*Iface`; a concrete caller place
//! cannot be passed as that pointer. The call is therefore wrapped in a local
//! closure: the caller's place address is captured once, a carrier-typed
//! temporary is seeded from it, the call borrows the temporary, and the
//! (possibly rebound) value is stored back through the captured address before
//! the wrapper returns.
//!
//! The wrapper also snapshots the arguments before the last erased one, so the
//! Go call keeps source evaluation order, and it returns the same shape the
//! ordinary call emits: a value, `(value, error)`, `error`, or nothing. The
//! write-back happens before an error return, so a callee that mutates the slot
//! and then fails still leaves its write in the caller.

use radix_hir::{HirArgMarker, HirCallArg, HirExpression, HirExpressionKind};
use radix_types::TypeId;

use super::call::{MethodCall, generate_call_expr, generate_method_call_expr};
use super::*;
use crate::types::type_to_go;

struct ErasedCapture {
    address: String,
    carrier: String,
    value_ty: TypeId,
    payload: TypeId,
}

/// Emit `expr` with a write-back wrapper when it passes a concrete place to a
/// mutable erased parameter. Returns `false` when no such argument exists and
/// the ordinary call emitter should run.
pub(super) fn try_generate_mut_erased_call(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let args = call_args(expr);
    let Some(params) = call_param_types(codegen, expr) else {
        return Ok(false);
    };
    // A spread may shift the parameter positions of subsequent arguments.
    // Refuse the ambiguous combination before indexing arguments by position.
    if args.iter().any(|arg| arg.spread)
        && args.iter().any(|arg| arg.marker == Some(HirArgMarker::Mut))
        && params
            .iter()
            .flatten()
            .any(|ty| is_erased_carrier(codegen, *ty))
    {
        return Err(CodegenError::not_yet(
            "spread call with mutable erased argument".to_owned(),
            Vec::new(),
        ));
    }
    let erased: Vec<usize> = args
        .iter()
        .enumerate()
        .filter(|(idx, arg)| {
            arg.marker == Some(HirArgMarker::Mut)
                && params
                    .get(*idx)
                    .and_then(|ty| *ty)
                    .is_some_and(|ty| is_erased_carrier(codegen, ty))
        })
        .map(|(idx, _)| idx)
        .collect();
    let Some(&last_erased) = erased.last() else {
        return Ok(false);
    };

    let result_go = match expr.ty {
        Some(ty) => type_to_go(codegen, ty)?,
        None => String::new(),
    };
    let failable =
        crate::stmt::is_failable_call_expr(codegen, expr) && !codegen.unhandled_call_panics();

    writer.write("func() ");
    match (failable, result_go.is_empty()) {
        (false, true) => {}
        (false, false) => {
            writer.write(&result_go);
            writer.write(" ");
        }
        (true, true) => writer.write("error "),
        (true, false) => {
            writer.write("(");
            writer.write(&result_go);
            writer.write(", error) ");
        }
    }
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_wrapper_body(
            codegen,
            expr,
            args,
            &params,
            last_erased,
            failable,
            result_go.is_empty(),
            writer,
        );
    });
    result?;
    writer.write("}()");
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn write_wrapper_body(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    args: &[HirCallArg],
    params: &[Option<TypeId>],
    last_erased: usize,
    failable: bool,
    void: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut field_callable = None;
    // The receiver or a non-path callee is evaluated before any argument, as
    // Go does; a later write-back must not change what is called.
    match &expr.kind {
        HirExpressionKind::Call(callee, ..) => {
            let static_callee = match &callee.kind {
                HirExpressionKind::Path(def_id) => {
                    codegen.function_params(*def_id).is_some()
                        || codegen.imported_selective_function_sig(*def_id).is_some()
                }
                HirExpressionKind::Field(object, member) => {
                    matches!(object.kind, HirExpressionKind::Path(module) if codegen.imported_function_sig(module, *member).is_some())
                }
                _ => false,
            };
            if !static_callee {
                capture_value(codegen, callee, writer)?;
            }
        }
        HirExpressionKind::MethodCall(receiver, method, ..) => {
            if let Some(ty) = callable_field_type(codegen, receiver, *method) {
                if let Some((name, crate::failable_hoist::SnapshotKind::CallableField(field))) =
                    codegen.hoisted_snapshot(receiver)
                    && field == *method
                {
                    field_callable = Some((name, ty));
                } else {
                    let name = codegen.temp_name('m', codegen.next_site_key());
                    writer.write("var ");
                    writer.write(&name);
                    writer.write(" = ");
                    super::access::generate_field_expr(codegen, expr, receiver, *method, writer)?;
                    writer.newline();
                    field_callable = Some((name, ty));
                }
            } else {
                let static_struct_receiver = matches!(
                    receiver.kind,
                    HirExpressionKind::Path(def_id) if codegen.is_struct_def(def_id)
                );
                if !static_struct_receiver {
                    capture_value(codegen, receiver, writer)?;
                }
            }
        }
        _ => {}
    }

    let mut captures = Vec::new();
    for (idx, arg) in args.iter().enumerate().take(last_erased + 1) {
        let erased_slot = arg.marker == Some(HirArgMarker::Mut)
            && params
                .get(idx)
                .and_then(|ty| *ty)
                .is_some_and(|ty| is_erased_carrier(codegen, ty));
        if erased_slot {
            let Some(payload) = params.get(idx).and_then(|ty| *ty) else {
                continue;
            };
            captures.push(capture_erased_place(codegen, arg, payload, writer)?);
        } else if idx < last_erased {
            if arg.marker == Some(HirArgMarker::Mut) {
                capture_place_address(codegen, &arg.expr, writer)?;
            } else {
                capture_value(codegen, &arg.expr, writer)?;
            }
        }
    }

    if failable {
        let err = codegen.temp_name('e', codegen.next_site_key());
        if void {
            writer.write(&err);
            writer.write(" := ");
            write_inner_call(codegen, expr, field_callable.as_ref(), writer)?;
            writer.newline();
            write_erased_writebacks(codegen, &captures, writer)?;
            writer.write("return ");
            writer.write(&err);
        } else {
            let value = codegen.temp_name('m', codegen.next_site_key());
            writer.write(&value);
            writer.write(", ");
            writer.write(&err);
            writer.write(" := ");
            write_inner_call(codegen, expr, field_callable.as_ref(), writer)?;
            writer.newline();
            write_erased_writebacks(codegen, &captures, writer)?;
            writer.write("return ");
            writer.write(&value);
            writer.write(", ");
            writer.write(&err);
        }
    } else if void {
        write_inner_call(codegen, expr, field_callable.as_ref(), writer)?;
        writer.newline();
        write_erased_writebacks(codegen, &captures, writer)?;
    } else {
        let value = codegen.temp_name('m', codegen.next_site_key());
        writer.write(&value);
        writer.write(" := ");
        write_inner_call(codegen, expr, field_callable.as_ref(), writer)?;
        writer.newline();
        write_erased_writebacks(codegen, &captures, writer)?;
        writer.write("return ");
        writer.write(&value);
    }
    Ok(())
}

fn write_inner_call(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    field_callable: Option<&(String, TypeId)>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((name, ty)) = field_callable
        && let HirExpressionKind::MethodCall(_, _, _, args, _) = &expr.kind
        && let Type::Func(sig) = normalize_receiver_type(codegen.types.get(*ty), codegen.types)
    {
        writer.write(name);
        writer.write("(");
        super::call::generate_indirect_call_args(codegen, &sig.params, args, writer)?;
        writer.write(")");
        return Ok(());
    }
    match &expr.kind {
        HirExpressionKind::Call(callee, type_args, args, _) => {
            generate_call_expr(codegen, callee, type_args, args, expr.id, writer)
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
            let call = MethodCall {
                method: *method,
                type_args,
                args,
                result_ty: expr.ty,
            };
            generate_method_call_expr(codegen, receiver, &call, writer)
        }
        _ => Err(CodegenError::not_yet(
            "mutable erased argument on a non-call expression".to_owned(),
            Vec::new(),
        )),
    }
}

/// Emit a place as a Go addressable expression. List and map elements are
/// plain `object[index]` places, not the checked-read closure a value position
/// uses; a field keeps its ordinary field emission (its base is a place).
pub(crate) fn write_place_value(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Index(object, index)
            if matches!(
                object
                    .ty
                    .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
                Some(Type::Map(_, _) | Type::Array(_) | Type::BoundedArray { .. })
            ) =>
        {
            write_place_value(codegen, object, writer)?;
            writer.write("[");
            super::ops::write_assign_index(codegen, object, index, writer)?;
            writer.write("]");
            Ok(())
        }
        HirExpressionKind::Field(object, field) => {
            super::access::generate_field_expr(codegen, expr, object, *field, writer)
        }
        _ => generate_narrowed_use_expr(codegen, expr, writer),
    }
}

fn capture_value(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if codegen.hoisted_snapshot(expr).is_some() {
        return Ok(());
    }
    let Some(ty) = expr.ty else {
        return Ok(());
    };
    let go_ty = type_to_go(codegen, ty)?;
    if go_ty.is_empty() {
        return Ok(());
    }
    let name = codegen.temp_name('m', codegen.next_site_key());
    writer.write("var ");
    writer.write(&name);
    writer.write(" ");
    writer.write(&go_ty);
    writer.write(" = ");
    generate_narrowed_use_expr(codegen, expr, writer)?;
    writer.newline();
    codegen.record_hoisted_snapshot(expr, name, crate::failable_hoist::SnapshotKind::Plain);
    Ok(())
}

fn capture_place_address(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    if let Some((temp, crate::failable_hoist::SnapshotKind::Place)) = codegen.hoisted_snapshot(expr)
    {
        return Ok(temp);
    }
    let name = codegen.temp_name('m', codegen.next_site_key());
    writer.write("var ");
    writer.write(&name);
    writer.write(" = &(");
    write_place_value(codegen, expr, writer)?;
    writer.writeln(")");
    codegen.record_hoisted_snapshot(
        expr,
        name.clone(),
        crate::failable_hoist::SnapshotKind::Place,
    );
    Ok(name)
}

fn capture_erased_place(
    codegen: &GoCodegen<'_>,
    arg: &HirCallArg,
    payload: TypeId,
    writer: &mut CodeWriter,
) -> Result<ErasedCapture, CodegenError> {
    let value_ty = argument_value_type(codegen, &arg.expr).ok_or_else(|| {
        CodegenError::not_yet(
            "mutable erased argument storage type unavailable".to_owned(),
            Vec::new(),
        )
    })?;
    let address = capture_place_address(codegen, &arg.expr, writer)?;
    let carrier_go = type_to_go(codegen, payload)?;
    let carrier = codegen.temp_name('m', codegen.next_site_key());
    writer.write("var ");
    writer.write(&carrier);
    writer.write(" ");
    writer.write(&carrier_go);
    writer.write(" = *(");
    writer.write(&address);
    writer.writeln(")");
    codegen.record_hoisted_snapshot(
        &arg.expr,
        carrier.clone(),
        crate::failable_hoist::SnapshotKind::Plain,
    );
    Ok(ErasedCapture {
        address,
        carrier,
        value_ty,
        payload,
    })
}

fn write_erased_writebacks(
    codegen: &GoCodegen<'_>,
    captures: &[ErasedCapture],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for capture in captures {
        let value_go = type_to_go(codegen, capture.value_ty)?;
        let carrier_go = type_to_go(codegen, capture.payload)?;
        if value_go == carrier_go {
            writer.write("*(");
            writer.write(&capture.address);
            writer.write(") = ");
            writer.write(&capture.carrier);
            writer.newline();
        } else {
            let converted = codegen.temp_name('m', codegen.next_site_key());
            writer.write("if ");
            writer.write(&converted);
            writer.write(", ok := ");
            writer.write(&capture.carrier);
            writer.write(".(");
            writer.write(&value_go);
            writer.write("); ok {");
            writer.newline();
            writer.indented(|writer| {
                writer.write("*(");
                writer.write(&capture.address);
                writer.write(") = ");
                writer.write(&converted);
                writer.newline();
            });
            writer.write("} else {");
            writer.newline();
            writer.indented(|writer| {
                writer.writeln(&crate::trap_form::fail(
                    codegen,
                    "mutable union parameter changed its concrete member",
                ));
            });
            writer.writeln("}");
        }
    }
    Ok(())
}

fn call_args(expr: &HirExpression) -> &[HirCallArg] {
    match &expr.kind {
        HirExpressionKind::Call(_, _, args, _)
        | HirExpressionKind::MethodCall(_, _, _, args, _) => args,
        _ => &[],
    }
}

fn call_param_types(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<Vec<Option<TypeId>>> {
    match &expr.kind {
        HirExpressionKind::Call(callee, ..) => {
            if let HirExpressionKind::Path(def_id) = callee.kind
                && let Some(params) = codegen.function_params(def_id)
            {
                return Some({
                    params
                        .iter()
                        .map(|param| payload_ty(codegen, param.ty))
                        .collect()
                });
            }
            if let HirExpressionKind::Path(def_id) = &callee.kind
                && let Some(sig) = codegen.imported_selective_function_sig(*def_id)
            {
                return Some(
                    sig.params
                        .iter()
                        .map(|param| payload_ty(codegen, param.ty))
                        .collect(),
                );
            }
            if let HirExpressionKind::Field(object, member) = &callee.kind
                && let HirExpressionKind::Path(module) = object.kind
                && let Some(sig) = codegen.imported_function_sig(module, *member)
            {
                return Some(
                    sig.params
                        .iter()
                        .map(|param| payload_ty(codegen, param.ty))
                        .collect(),
                );
            }
            let sig = match callee.ty {
                Some(ty) => match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                    Type::Func(sig) => Some(sig),
                    _ => None,
                },
                None => None,
            }?;
            Some(
                sig.params
                    .iter()
                    .map(|param| payload_ty(codegen, param.ty))
                    .collect(),
            )
        }
        HirExpressionKind::MethodCall(receiver, method, ..) => {
            let genus = receiver.ty.and_then(|ty| {
                match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                    Type::Struct(def_id) | Type::Interface(def_id) => Some(*def_id),
                    _ => None,
                }
            });
            if let Some(params) =
                genus.and_then(|def_id| codegen.genus_method_params(def_id, *method))
            {
                return Some(
                    params
                        .iter()
                        .map(|param| payload_ty(codegen, param.ty))
                        .collect(),
                );
            }
            if let Some(ty) = callable_field_type(codegen, receiver, *method)
                && let Type::Func(sig) =
                    normalize_receiver_type(codegen.types.get(ty), codegen.types)
            {
                return Some(
                    sig.params
                        .iter()
                        .map(|param| payload_ty(codegen, param.ty))
                        .collect(),
                );
            }
            if let HirExpressionKind::Path(module) = &receiver.kind
                && let Some(sig) = codegen.imported_function_sig(*module, *method)
            {
                return Some(
                    sig.params
                        .iter()
                        .map(|param| payload_ty(codegen, param.ty))
                        .collect(),
                );
            }
            None
        }
        _ => None,
    }
}

pub(crate) fn callable_field_type(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    field: radix_lexer::Symbol,
) -> Option<TypeId> {
    let ty = receiver.ty?;
    let Type::Struct(def) = normalize_receiver_type(codegen.types.get(ty), codegen.types) else {
        return None;
    };
    if codegen.genus_method_params(*def, field).is_some() {
        return None;
    }
    let field_ty = codegen.struct_field_type(*def, field)?;
    matches!(
        normalize_receiver_type(codegen.types.get(field_ty), codegen.types),
        Type::Func(_)
    )
    .then_some(field_ty)
}

pub(crate) fn needs_callable_field_snapshot(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    field: radix_lexer::Symbol,
    args: &[HirCallArg],
) -> bool {
    let Some(ty) = callable_field_type(codegen, receiver, field) else {
        return false;
    };
    let Type::Func(sig) = normalize_receiver_type(codegen.types.get(ty), codegen.types) else {
        return false;
    };
    args.iter().zip(&sig.params).any(|(arg, param)| {
        arg.marker == Some(HirArgMarker::Mut)
            && is_erased_carrier(codegen, codegen.types.peel_access_marker(param.ty).1)
    })
}

fn payload_ty(codegen: &GoCodegen<'_>, ty: TypeId) -> Option<TypeId> {
    Some(codegen.types.peel_access_marker(ty).1)
}

fn argument_value_type(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    if let HirExpressionKind::Path(def_id) = expr.kind
        && (codegen.is_mut_pointer_param(def_id)
            || codegen.is_shared_list(def_id)
            || codegen.is_deref_path(def_id))
        && let Some(storage) = codegen.binding_type(def_id)
    {
        return Some(codegen.types.peel_access_marker(storage).1);
    }
    expr.ty
}

fn is_erased_carrier(codegen: &GoCodegen<'_>, ty: TypeId) -> bool {
    match codegen.types.get(ty) {
        Type::Interface(_)
        | Type::Union(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. } => true,
        // An unknown/value parameter (`ignotum` / `quidlibet`) is `any`; use
        // the type spelling so this file adds no raw canonical-name literals.
        Type::Param(_) => type_to_go(codegen, ty).is_ok_and(|go| go == "any"),
        Type::Primitive(Primitive::Value) => true,
        Type::Alias(_, inner) | Type::Ref(_, inner) => is_erased_carrier(codegen, *inner),
        _ => false,
    }
}
