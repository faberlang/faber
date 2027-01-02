//! Go expression dispatcher for lowered HIR.
//!
//! This module is the routing boundary between semantic HIR and the Go backend's
//! expression emitters. It keeps the broad expression taxonomy visible in one
//! place while delegating target-specific compromises to focused submodules:
//! access, calls, control forms, collection literals, conversions, options, and
//! variants.
//!
//! INVARIANTS
//! ==========
//! - Every emitted expression must be syntactically valid Go at the call site.
//!   When Faber needs statement-only Go forms, helper modules wrap them in
//!   immediately invoked functions.
//! - Unsupported or poisoned HIR should fail closed with a codegen diagnostic
//!   instead of fabricating target code with unclear semantics; forms with no
//!   Go lowering (for example expression-position `discerne`) reject by name.
//! - Missing type information should be handled by earlier phases; this layer
//!   only uses conservative fallbacks where Go requires a concrete expression
//!   shape.

use crate::GoCodegen;
pub(super) use crate::decl::capitalize;
use crate::types;
use radix_codegen_shared::conversio_arm::conversio_arm_begin;
use radix_codegen_shared::runtime_api::{
    SERMO_DISPATCH, SERMO_OPEN, SERMO_SERMO, SERMO_SET_OPENER, SPARSA_NEW, TENSOR_TENSOR,
    TUPLE_GENUS_KEY, TUPLE_KEY, VECTOR_FROM_LIST,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirArrayElement, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral,
};
use radix_types::{BitsWidth, Primitive, Type, TypeId, TypeTable};

pub(crate) mod access;
#[cfg(test)]
mod bits_display_test;
#[cfg(test)]
mod bytes_endian_emit_test;
#[cfg(test)]
mod bytes_tensor_emit_test;
mod call;
pub(crate) use call::{is_statement_form_mutator, method_intrinsic};
mod character_conversion;
#[cfg(test)]
mod closure_capture_emit_test;
mod collection;
mod control;
mod conversion_route;
mod convert;
pub(crate) use convert::aggregate::has_dynamic_collection_members as go_dynamic_collection_members;
pub(crate) use convert::bytes_endian::{
    bits_list_element_layout as go_bits_layout, wide_bits_text_pair as go_wide_text_pair,
};
pub(crate) mod decimal;
#[cfg(test)]
mod edge_shift_emit_test;
pub(crate) mod exact;
pub(crate) mod exact_acc;
mod exact_ranged;
mod field_map;
mod format_value;
#[cfg(test)]
mod gather_emit_test;
pub(crate) mod inf;
pub(super) mod literal;
mod map_size_guard;
#[cfg(test)]
mod marked_copy_emit_test;
pub(crate) mod mut_erased;
mod ops;
mod option;
mod ranged_list;
pub(crate) mod reduction;
mod scan;
#[cfg(test)]
mod scan_test;
mod shape_hole_arg;
#[cfg(test)]
mod shape_hole_arg_test;
mod show;
#[cfg(test)]
mod show_test;
mod sort;
mod union_dispatch;
#[cfg(test)]
mod variant_type_test;
mod variants;

#[allow(clippy::wildcard_imports)]
use access::*;
#[allow(clippy::wildcard_imports)]
pub(crate) use call::MethodCall;
pub(crate) use call::try_generate_list_method_statement;
pub(crate) use call::write_method_receiver;
#[allow(clippy::wildcard_imports)]
use call::*;
pub(crate) use collection::try_generate_array_spread_statement;
#[allow(clippy::wildcard_imports)]
use collection::*;
pub(crate) use collection::{BOUNDED_PUSH_AT_CAPACITY, literal_list_capacity};
#[allow(clippy::wildcard_imports)]
use control::*;
pub(crate) use exact::{generate_inc_dec, inc_dec_applies};
pub(crate) use inf::{
    is_inf_expr, key_result_type, less_than, mentions_inf, not_yet as inf_not_yet,
};
pub(crate) use map_size_guard::MapSizeGuard;
pub(crate) use ops::{float_lista_remainder_type, float_remainder_type, write_assign_value};
pub(crate) use scan::{is_supported_scan, scan_refusal};

/// Whether an HIR expression is a text-like literal (text or ascii), i.e. a
/// constant the Go emitter renders as a plain Go string token.
///
/// Guards literal folds (`panic("lit")` instead of `panic(fmt.Sprint("lit"))`,
/// `errors.New("lit")`, constant conversions) and the corresponding import
/// requirements.
#[must_use]
pub(crate) fn expr_is_string_literal(expr: &HirExpression) -> bool {
    matches!(
        expr.kind,
        HirExpressionKind::Literal(HirLiteral::String(_) | HirLiteral::Ascii(_))
    )
}

/// D10.5: a one-letter literal the checker typed `littera` is a Go `rune`.
pub(crate) fn littera_literal_rune(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> Option<String> {
    let HirExpressionKind::Literal(HirLiteral::Ascii(sym)) = &expr.kind else {
        return None;
    };
    if !is_littera_expr(codegen, expr) {
        return None;
    }
    let decoded =
        radix_lexer::ascii_literal::decode_ascii_literal(codegen.resolve_symbol(*sym)).ok()?;
    let mut chars = decoded.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    Some(if ch.is_ascii_graphic() && ch != '\'' && ch != '\\' {
        format!("'{ch}'")
    } else {
        format!("rune({:#x})", u32::from(ch))
    })
}

/// Whether a normalized type is a single-scalar bounded text type (`text<1>` or `ascii<1>`).
pub(crate) fn is_single_scalar_text_type(ty: &Type, types: &radix_types::TypeTable) -> bool {
    matches!(
        ty,
        Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
            if matches!(types.get_index(*capacity), radix_types::IndexExpr::Literal(1))
    )
}

/// Whether an expression is typed as a single-scalar bounded text type.
pub(crate) fn is_littera_expr(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let _ = (codegen, expr);
    false
}

/// The rendered Go string token for a text-like literal, if the expression is
/// one. Enables `panic("lit")` / direct-literal emission instead of
/// `panic(fmt.Sprint("lit"))` round-trips.
pub(crate) fn string_literal_text(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<String> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::String(sym)) => {
            Some(go_source_text_literal(codegen.resolve_symbol(*sym)))
        }
        HirExpressionKind::Literal(HirLiteral::Ascii(sym)) => {
            let raw = codegen.resolve_symbol(*sym);
            radix_lexer::ascii_literal::decode_ascii_literal(raw)
                .ok()
                .map(|decoded| format!("{decoded:?}"))
        }
        _ => None,
    }
}
#[allow(clippy::wildcard_imports)]
use convert::*;
#[allow(clippy::wildcard_imports)]
use literal::*;
#[allow(clippy::wildcard_imports)]
use ops::*;
#[allow(clippy::wildcard_imports)]
pub(crate) use option::generate_list_ref_expr;
use option::*;
#[allow(clippy::wildcard_imports)]
use variants::*;

pub use show::collect_show_defs;
pub(crate) use show::render_show_helpers;

pub(crate) use control::{
    CountedRangeLoop, generate_counted_range_loop, generate_itera_source,
    generate_range_product_walk, generate_statement_lockstep_walk, is_stored_intervallum_iter,
    live_range_binder, write_apud_range_header, write_intervallum_cursor_header,
    write_range_binders,
};
pub(crate) use convert::{
    bare_parse_conversio_target, bits_float_reinterpret, decimal_target_width,
    float_integer_conversio, generate_bare_parse_conversio_assignment, generate_conversio_expr,
    generate_loud_parse_conversio_result, generate_parse_binding,
    generate_range_checked_conversio_result, generate_sermo_failure_conversio_result,
    generate_sermo_unit_failure_drain, is_decimal_store_conversio, is_float_source,
    is_loud_parse_conversio, is_range_checked_conversio, is_sermo_failure_conversio,
    is_sermo_unit_failure_conversio, parse_backed_conversio, source_is_sermo,
    tensor_conversio_emits_loud_error, widened_f32_literal,
};

/// The decode layout of one tensor element: byte width, Go element type, and
/// the `encoding/binary` reader (the unsigned carrier method), or `None` when
/// the element reads byte for byte.
pub(crate) struct TensorElementLayout {
    pub(crate) width: usize,
    pub(crate) go: &'static str,
    pub(crate) reader: Option<&'static str>,
    pub(crate) float_from_bits: Option<&'static str>,
}

/// The decode layout of a supported tensor element of the bytes-to-tensor
/// reinterpretation, matching the checker's element rows.
pub(crate) fn tensor_element_layout(
    codegen: &GoCodegen<'_>,
    element: radix_types::TypeId,
) -> Option<TensorElementLayout> {
    use radix_types::NumericWidth;

    match normalize_receiver_type(codegen.types.get(element), codegen.types) {
        Type::SizedNumeric(Primitive::Int, width) => match width {
            NumericWidth::I8 => Some(TensorElementLayout {
                width: 1,
                go: "int8",
                reader: None,
                float_from_bits: None,
            }),
            NumericWidth::U8 => Some(TensorElementLayout {
                width: 1,
                go: "uint8",
                reader: None,
                float_from_bits: None,
            }),
            _ => {
                let (go, method, width, _) = convert::endian_width_go(*width)?;
                Some(TensorElementLayout {
                    width,
                    go,
                    reader: Some(method),
                    float_from_bits: None,
                })
            }
        },
        Type::SizedNumeric(Primitive::Float, width) => {
            let (go, method, width) = convert::endian_width_go_float(*width)?;
            let reader = if width == 4 { "Uint32" } else { "Uint64" };
            Some(TensorElementLayout {
                width,
                go,
                reader: Some(reader),
                float_from_bits: Some(method),
            })
        }
        _ => None,
    }
}

/// Yield type of `expr` when it is a direct call of a lazy generator function
/// or a lazy generator method.
pub(crate) fn lazy_generator_call(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> Option<radix_types::TypeId> {
    let def_id = match &expr.kind {
        HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
            HirExpressionKind::Path(def_id) => *def_id,
            HirExpressionKind::Field(object, member) => {
                let HirExpressionKind::Path(module) = &object.kind else {
                    return None;
                };
                return codegen.imported_generator(*module, *member);
            }
            _ => return None,
        },
        HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
            let genus = receiver.ty.and_then(|ty| {
                match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                    Type::Struct(def_id) | Type::Interface(def_id) => Some(*def_id),
                    _ => None,
                }
            })?;
            codegen.genus_method_def_id(genus, *method)?
        }
        _ => return None,
    };
    if !codegen.is_lazy_generator(def_id) {
        return None;
    }
    codegen.generator_yield_ty(def_id)
}

/// Yield type of a direct call to a failable generator. Unlike a Go
/// range-over-func iterator, its callback returns an `error`, so consumers
/// explicitly drain it and propagate that result through their failure frame.
pub(crate) fn failable_generator_call(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> Option<radix_types::TypeId> {
    let def_id = match &expr.kind {
        HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
            HirExpressionKind::Path(def_id) => *def_id,
            _ => return None,
        },
        HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
            let genus = receiver.ty.and_then(|ty| {
                match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                    Type::Struct(def_id) | Type::Interface(def_id) => Some(*def_id),
                    _ => None,
                }
            })?;
            codegen.genus_method_def_id(genus, *method)?
        }
        _ => return None,
    };
    codegen
        .is_failable_generator(def_id)
        .then(|| codegen.generator_yield_ty(def_id))
        .flatten()
}

/// D17.8: an unhandled failable call directly in `main` panics on the error,
/// exactly as a failed bare conversion does
/// (`func() T { v, err := call; if err != nil { panic(err) }; return v }()`).
fn write_unhandled_call_panic(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
    call: impl FnOnce(&GoCodegen<'_>, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let result_ty = expr.ty.map(|ty| match codegen.types.get(ty) {
        // Go materializes futures synchronously. The emitted function already
        // returns the awaited payload (and optional error), not a channel.
        Type::Promise(inner) | Type::PromiseFailable(inner, _) => *inner,
        _ => ty,
    });
    let result_ty = match result_ty {
        Some(ty) => types::type_to_go(codegen, ty)?,
        None => String::new(),
    };
    if result_ty.is_empty() {
        writer.write("func() { err := ");
        call(codegen, writer)?;
        writer.write("; if err != nil { ");
        writer.write(&crate::trap_form::fail_unhandled_raw(
            codegen,
            "err.Error()",
        ));
        writer.write(" } }()");
    } else {
        writer.write("func() ");
        writer.write(&result_ty);
        writer.write(" { v, err := ");
        call(codegen, writer)?;
        writer.write("; if err != nil { ");
        writer.write(&crate::trap_form::fail_unhandled_raw(
            codegen,
            "err.Error()",
        ));
        writer.write(" }; return v }()");
    }
    Ok(())
}

/// Drain a lazy generator call into a Go slice:
/// `func() []T { var out []T; gen(..)(func(v T) bool { out = append(out, v); return true }); return out }()`.
fn write_generator_collect(
    codegen: &GoCodegen<'_>,
    yield_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
    emit_call: impl FnOnce(&GoCodegen<'_>, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let elem = types::type_to_go(codegen, yield_ty)?;
    let elem = if elem.is_empty() {
        "struct{}".to_owned()
    } else {
        elem
    };
    writer.write(&format!("func() []{elem} {{ out0 := []{elem}{{}}; "));
    emit_call(codegen, writer)?;
    writer.write(&format!(
        "(func(v0 {elem}) bool {{ out0 = append(out0, v0); return true }}); return out0 }}()"
    ));
    Ok(())
}

/// Drain an error-returning failable generator into a list while preserving
/// its streaming execution: its error is returned beside the materialized
/// values so the enclosing hoist can route it through the active cape.
pub(crate) fn write_failable_generator_collect(
    codegen: &GoCodegen<'_>,
    yield_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
    emit_call: impl FnOnce(&GoCodegen<'_>, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let elem = types::type_to_go(codegen, yield_ty)?;
    let elem = if elem.is_empty() {
        "struct{}".to_owned()
    } else {
        elem
    };
    writer.write("func() ([]");
    writer.write(&elem);
    writer.write(", error) { out0 := []");
    writer.write(&elem);
    writer.write("{}; err0 := ");
    emit_call(codegen, writer)?;
    writer.write(&format!(
        "(func(v0 {elem}) bool {{ out0 = append(out0, v0); return true }}); if err0 != nil {{ return nil, err0 }}; return out0, nil }}()"
    ));
    Ok(())
}

/// Emits a closure's return type and body in its own failure frame (the
/// caller has entered it).
fn generate_closure_body(
    codegen: &GoCodegen<'_>,
    ret_ty: Option<radix_types::TypeId>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let closure_ret = ret_ty.or(body.ty);
    let ret = match closure_ret {
        Some(ty) => types::type_to_go(codegen, ty)?,
        None => String::new(),
    };
    if ret.is_empty() {
        // A void closure has no value to return: its body is a
        // statement sequence, not a `return` operand.
        writer.writeln(" {");
        let saved = codegen.replace_current_return_ty(closure_ret);
        let saved_shared = codegen.replace_current_shared_list_return(false);
        let was_main = codegen.replace_in_main_frame(false);
        let mut result = Ok(());
        writer.indented(|writer| {
            result = crate::stmt::write_expr_stmt(codegen, body, writer, closure_ret);
        });
        codegen.replace_in_main_frame(was_main);
        codegen.replace_current_shared_list_return(saved_shared);
        codegen.replace_current_return_ty(saved);
        result?;
        writer.write("}");
    } else {
        writer.write(" ");
        writer.write(&ret);
        writer.write(" { return ");
        if let Some(ret_ty) = closure_ret {
            let saved_shared = codegen.replace_current_shared_list_return(false);
            let was_main = codegen.replace_in_main_frame(false);
            let result = generate_expr_for_go_type(codegen, body, ret_ty, writer);
            codegen.replace_in_main_frame(was_main);
            codegen.replace_current_shared_list_return(saved_shared);
            result?;
        }
        writer.write(" }");
    }
    Ok(())
}

/// Emit `b ← copy c`: the value is an independent duplicate. The spelling
/// follows the static type (lists, sets, maps and the storage inside a genus
/// are rebuilt); a type with no shared storage is already copied by Go
/// assignment.
fn write_marked_copy_expr(
    codegen: &GoCodegen<'_>,
    inner: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let copied = match inner.ty {
        Some(ty) => {
            let mut src = CodeWriter::new();
            generate_narrowed_use_expr(codegen, inner, &mut src)?;
            let src = src.finish();
            crate::copy_value::copy_expr(codegen, ty, &src)?
        }
        None => None,
    };
    match copied {
        Some(text) => writer.write(&text),
        None => generate_expr(codegen, inner, writer)?,
    }
    Ok(())
}

/// Snapshot mutable loop binders captured by a closure so a later binder
/// store in the loop body does not change the value the closure saw at
/// creation.
///
/// Go closures capture the variable, not its value: a closure over a `for …
/// let mut x` binder would read whatever the body stored after the closure
/// was made. Passing the binder through a wrapper parameter at creation
/// gives the closure its own per-iteration copy, the value capture the
/// language specifies.
fn captured_mutable_loop_binders(
    codegen: &GoCodegen<'_>,
    params: &[radix_hir::HirParam],
    body: &HirExpression,
) -> Vec<(radix_hir::DefId, radix_types::TypeId)> {
    struct Captures<'a, 'b> {
        codegen: &'b GoCodegen<'a>,
        declared: handroll::FxHashSet<radix_hir::DefId>,
        captured: Vec<(radix_hir::DefId, radix_types::TypeId)>,
    }

    impl radix_hir::visit::HirVisitor for Captures<'_, '_> {
        fn visit_param(&mut self, param: &radix_hir::HirParam) {
            self.declared.insert(param.def_id);
        }

        fn visit_def(&mut self, def_id: radix_hir::DefId, _name: radix_lexer::Symbol) {
            self.declared.insert(def_id);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = &expr.kind
                && !self.declared.contains(def_id)
                && self.codegen.is_mutable_loop_binder(*def_id)
                && !self.captured.iter().any(|(id, _)| id == def_id)
                && let Some(ty) = expr.ty
            {
                self.captured.push((*def_id, ty));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut visitor = Captures {
        codegen,
        declared: params.iter().map(|param| param.def_id).collect(),
        captured: Vec::new(),
    };
    radix_hir::visit::HirVisitor::visit_expr(&mut visitor, body);
    visitor.captured
}

/// The Go function type of a closure literal, spelled exactly as
/// [`write_closure_expr`] writes its parameter list and result.
fn closure_go_type(
    codegen: &GoCodegen<'_>,
    params: &[radix_hir::HirParam],
    ret_ty: Option<radix_types::TypeId>,
    err_ty: Option<radix_types::TypeId>,
    body: &HirExpression,
) -> Result<String, CodegenError> {
    let mut param_types = Vec::with_capacity(params.len());
    for param in params {
        param_types.push(crate::decl::param_type_to_go(codegen, param)?);
    }
    let params = param_types.join(", ");
    let ret = match ret_ty.or(body.ty) {
        Some(ret_ty) => types::type_to_go(codegen, ret_ty)?,
        None => String::new(),
    };
    if let Some(err_ty) = err_ty {
        let err = types::failable_error_type_to_go(codegen, Some(err_ty))?;
        return Ok(if ret.is_empty() {
            format!("func({params}) {err}")
        } else {
            format!("func({params}) ({ret}, {err})")
        });
    }
    Ok(if ret.is_empty() {
        format!("func({params})")
    } else {
        format!("func({params}) {ret}")
    })
}

/// Emit a closure literal: the parameter list, then the body in a fresh
/// failure frame. A closure over a mutable loop binder is wrapped so it
/// receives a copy of the binder at creation.
fn write_closure_expr(
    codegen: &GoCodegen<'_>,
    params: &[radix_hir::HirParam],
    ret_ty: Option<radix_types::TypeId>,
    err_ty: Option<radix_types::TypeId>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let captured = captured_mutable_loop_binders(codegen, params, body);
    let snapshots: Vec<(String, String)> = captured
        .iter()
        .map(|(def_id, _)| {
            (
                codegen.temp_name('y', def_id.0),
                codegen.resolve_def(*def_id).to_owned(),
            )
        })
        .collect();
    if !snapshots.is_empty() {
        writer.write("func(");
        for (idx, ((_, ty), (temp, _))) in captured.iter().zip(&snapshots).enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            writer.write(temp);
            writer.write(" ");
            writer.write(&types::type_to_go(codegen, *ty)?);
        }
        writer.write(") ");
        writer.write(&closure_go_type(codegen, params, ret_ty, err_ty, body)?);
        writer.write(" { ");
        for (temp, name) in &snapshots {
            writer.write(name);
            writer.write(" := ");
            writer.write(temp);
            writer.write("; ");
        }
        writer.write("return ");
    }
    writer.write("func(");
    for (idx, param) in params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_def(param.def_id));
        writer.write(" ");
        writer.write(&crate::decl::param_type_to_go(codegen, param)?);
    }
    writer.write(")");
    let frame = codegen.enter_closure_frame();
    let result = match err_ty {
        Some(err_ty) => crate::stmt::write_failable_closure_body(
            codegen,
            ret_ty.or(body.ty),
            err_ty,
            body,
            writer,
        ),
        None => generate_closure_body(codegen, ret_ty, body, writer),
    };
    codegen.leave_closure_frame(&frame);
    result?;
    if !snapshots.is_empty() {
        writer.write(" }(");
        for (idx, (_, name)) in snapshots.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            writer.write(name);
        }
        writer.write(")");
    }
    Ok(())
}

/// Emit `expr` as an exact `rt.DecCarrier` for the statement writer's `discerne` and
/// block tails (n5c).
pub(super) fn write_exact_decimal(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    decimal::write_dec(codegen, expr, writer)
}

pub(crate) fn threaded_lockstep_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "Go lockstep iteration cannot carry a thread lane",
        vec![DiagnosticArg::new("issue", "go_lockstep_thread_lane")],
    )
}

/// Lower `expr` to Go, dispatching on its HIR kind.
///
/// # Errors
///
/// Returns an error when the expression cannot be lowered: an unsupported
/// expression kind or operator, a missing runtime helper, or a sub-expression
/// that itself fails to lower.
pub fn generate_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let half = |expr: &HirExpression| {
        normalized_source_type(expr, codegen.types)
            .and_then(types::half_bits_field)
            .is_some()
    };
    if match &expr.kind {
        HirExpressionKind::Literal(_) => half(expr),
        HirExpressionKind::Binary(_, lhs, rhs) => half(lhs) || half(rhs),
        HirExpressionKind::Unary(_, operand) => half(operand),
        HirExpressionKind::Ascribe { source, .. } => half(expr) != half(source),
        _ => false,
    } {
        return Err(types::unsupported_half_operation());
    }
    if let Some((temp, kind)) = codegen.hoisted_snapshot(expr) {
        match kind {
            // A failable call its statement already ran (`faberValN, faberErrN :=`).
            crate::failable_hoist::SnapshotKind::Plain => {
                writer.write(&temp);
                return Ok(());
            }
            // A `mut` place whose address was captured before a later hoisted
            // call: read through the address, keeping the place assignable.
            crate::failable_hoist::SnapshotKind::Place => {
                writer.write("(*");
                writer.write(&temp);
                writer.write(")");
                return Ok(());
            }
            crate::failable_hoist::SnapshotKind::ExactInt
                if matches!(expr.kind, HirExpressionKind::Reduction { .. }) =>
            {
                return reduction::write_exact_snapshot(codegen, expr, &temp, writer);
            }
            crate::failable_hoist::SnapshotKind::Copy
            | crate::failable_hoist::SnapshotKind::ExactInt
            | crate::failable_hoist::SnapshotKind::WideInt
            | crate::failable_hoist::SnapshotKind::ExactDec
            | crate::failable_hoist::SnapshotKind::CallableField(_) => {}
        }
    }
    match &expr.kind {
        // inf-wn: the bounded operand keeps its own type; lift it into `*big.Int`.
        HirExpressionKind::Widen { operand, .. } => inf::write_operand(codegen, operand, writer)?,
        HirExpressionKind::Path(def_id) => {
            if let Some(import) = codegen.target_import(*def_id) {
                // A target-native binding is the Go import alias, verbatim:
                // it names no Go binding this file declares.
                writer.write(&import.alias);
            } else if codegen.is_variant_def(*def_id) {
                writer.write(codegen.resolve_def(*def_id));
                writer.write("{}");
            } else if codegen.is_struct_def(*def_id) {
                // The receiver is `self *T`; a genus value is the pointer.
                writer.write("self");
            } else if codegen.is_mut_pointer_param(*def_id) {
                // `mut` genus param: the binding is `*T`; its uses are the
                // caller's value, addressable for field writes and methods.
                writer.write("(*");
                writer.write(codegen.resolve_def(*def_id));
                writer.write(")");
            } else if codegen.is_shared_list(*def_id) {
                // Shared list carrier: the Go storage is `*[]T`, so a value
                // read is the slice behind the shared header.
                writer.write("(*");
                writer.write(codegen.resolve_def(*def_id));
                writer.write(")");
            } else if codegen.is_deref_path(*def_id) {
                writer.write("(*");
                writer.write(codegen.resolve_def(*def_id));
                writer.write(")");
            } else if codegen.is_error_text_binding(*def_id) {
                // A `text` catch binding is Go's `error`: its text is `.Error()`.
                writer.write(codegen.resolve_def(*def_id));
                writer.write(".Error()");
            } else if let Some(payload_ty) = codegen.error_nominal_binding_ty(*def_id) {
                // Recover the payload, not the error interface, so class
                // fields and methods remain available inside the handler.
                writer.write(codegen.resolve_def(*def_id));
                let go_ty = types::type_to_go(codegen, payload_ty)?;
                if types::wraps_error_payload(codegen.types, payload_ty) {
                    writer.write(&format!(".(faberPayloadError[{go_ty}]).value"));
                } else {
                    writer.write(&format!(".({go_ty})"));
                }
            } else {
                writer.write(codegen.resolve_def(*def_id));
            }
            // A narrowed union use keeps its `any` storage in Go. Recover
            // its checked member on reads; assignment places remain intact.
            if let Some(value_ty) = narrowed_union_path_type(codegen, expr) {
                writer.write(".(");
                writer.write(&types::type_to_go(codegen, value_ty)?);
                writer.write(")");
            }
        }
        HirExpressionKind::Literal(lit) => {
            // decimal-widths D5: a decimal-typed literal emits the scaled
            // carrier constant.
            if inf::try_generate_literal(codegen, expr, writer)? {
                // An `inf` literal is a `*big.Int` constructor call.
            } else if let Some((text, width)) = decimal_literal_payload(expr, codegen) {
                generate_decimal_literal_go(codegen, text, width, writer)?;
            } else if let Some((value, width)) = decimal_int_literal_payload(expr, codegen) {
                generate_decimal_int_literal_go(value, width, writer)?;
            } else if let Some(rune) = littera_literal_rune(codegen, expr) {
                writer.write(&rune);
            } else {
                generate_literal(codegen, lit, writer)?;
            }
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            generate_binary_expr(codegen, expr, *op, lhs, rhs, writer)?;
        }
        HirExpressionKind::Unary(op, operand) => {
            if inf::try_generate_unary(codegen, expr, *op, operand, writer)? {
                // `-x` / `∼x` over an `inf`.
            } else if exact::is_exact_unary(codegen, expr, *op, operand) {
                exact::generate_exact_root(codegen, expr, writer)?;
            } else {
                generate_unary_expr(codegen, *op, operand, writer)?;
            }
        }
        HirExpressionKind::Field(object, field) => {
            generate_field_expr(codegen, expr, object, *field, writer)?;
        }
        HirExpressionKind::Index(object, index) => {
            generate_index_expr(codegen, expr, object, index, writer)?;
        }
        HirExpressionKind::OptionalChain(object, chain) => {
            generate_optional_chain_expr(codegen, object, chain, expr, writer)?;
        }
        HirExpressionKind::NonNull(object, chain) => {
            generate_non_null_expr(codegen, object, chain, writer)?;
        }
        HirExpressionKind::Assign(lhs, rhs) => {
            generate_assign_expr(codegen, lhs, rhs, writer)?;
        }
        HirExpressionKind::Array(elements) => {
            generate_array_expr(codegen, expr, elements, writer)?;
        }
        HirExpressionKind::Empty => generate_vacua_expr(codegen, expr, writer)?,
        HirExpressionKind::Struct(def_id, fields) => {
            generate_struct_expr(codegen, *def_id, expr.ty, fields, writer)?;
        }
        HirExpressionKind::Tuple(elements, _) => {
            generate_tuple_expr(codegen, expr, elements, writer)?;
        }
        HirExpressionKind::FormatCall(template, args) => {
            generate_scriptum_expr(codegen, *template, args, writer)?;
        }
        HirExpressionKind::Route { route, opener } => {
            generate_ad_expr(codegen, expr, *route, opener.as_deref(), writer)?;
        }
        HirExpressionKind::TypeCheck {
            positive, expr, ty, ..
        } => {
            generate_type_check_expr(codegen, *positive, expr, *ty, writer)?;
        }
        HirExpressionKind::Format { value, spec } => {
            format_value::generate_format_expr(codegen, value, *spec, writer)?;
        }
        _ => return generate_call_kind(codegen, expr, writer),
    }
    Ok(())
}

/// Dispatch direct and method calls, retaining their failure and lazy-generator gates.
fn generate_call_kind(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Call(callee, type_args, args, conversion) => {
            if conversion.is_some() && !codegen.is_raw_failable_call(expr) {
                return Err(unsupported_error_conversion());
            }
            if try_generate_optional_method_call(codegen, callee, args, expr, writer)? {
                return Ok(());
            }
            if let Some(yield_ty) = failable_generator_call(codegen, expr) {
                if codegen.take_raw_generator_call() {
                    if matches!(
                        &callee.kind,
                        HirExpressionKind::Path(def_id) if codegen.is_shared_list_return_fn(*def_id)
                    ) {
                        writer.write("(*");
                        generate_call_expr(codegen, callee, type_args, args, expr.id, writer)?;
                        writer.write(")");
                        return Ok(());
                    }
                    generate_call_expr(codegen, callee, type_args, args, expr.id, writer)?;
                    return Ok(());
                }
                if codegen.unhandled_call_panics() {
                    return write_unhandled_call_panic(codegen, expr, writer, |codegen, writer| {
                        write_failable_generator_collect(
                            codegen,
                            yield_ty,
                            writer,
                            |codegen, writer| {
                                codegen.set_raw_generator_call();
                                generate_call_expr(
                                    codegen, callee, type_args, args, expr.id, writer,
                                )
                            },
                        )
                    });
                }
                codegen.require_unpacked_failable_call(expr)?;
                return Err(CodegenError {
                    message: "a failable generator value must be drained in a statement frame"
                        .to_owned(),
                    args: Vec::new(),
                });
            }
            if let Some(yield_ty) = lazy_generator_call(codegen, expr)
                && !codegen.take_raw_generator_call()
            {
                // Outside an `itera ex` source the value is a list: drain the
                // lazy iterator into a slice.
                return write_generator_collect(codegen, yield_ty, writer, |codegen, writer| {
                    generate_call_expr(codegen, callee, type_args, args, expr.id, writer)
                });
            }
            if codegen.unhandled_call_panics() && crate::stmt::is_failable_call_expr(codegen, expr)
            {
                return write_unhandled_call_panic(codegen, expr, writer, |codegen, writer| {
                    // D17.8: the panic wrapper unpacks the raw `(T, error)`
                    // pair, which is exactly the bridge lowering's channel, so
                    // the tensor constructor closes through it here too.
                    if let HirExpressionKind::Field(object, member) = &callee.kind
                        && convert::try_generate_tensor_construct_bridge(
                            codegen, expr, object, *member, args, writer,
                        )?
                    {
                        return Ok(());
                    }
                    generate_call_expr(codegen, callee, type_args, args, expr.id, writer)
                });
            }
            if crate::stmt::is_failable_call_expr(codegen, expr) {
                codegen.require_unpacked_failable_call(expr)?;
            }
            if mut_erased::try_generate_mut_erased_call(codegen, expr, writer)? {
                return Ok(());
            }
            if let HirExpressionKind::Field(object, member) = &callee.kind
                && convert::try_generate_tensor_construct_bridge(
                    codegen, expr, object, *member, args, writer,
                )?
            {
                return Ok(());
            }
            if let HirExpressionKind::Field(object, member) = &callee.kind
                && convert::try_generate_tensor_value_bridge(
                    codegen, object, *member, args, writer,
                )?
            {
                return Ok(());
            }
            if matches!(
                &callee.kind,
                HirExpressionKind::Path(def_id) if codegen.is_shared_list_return_fn(*def_id)
            ) {
                writer.write("(*");
                generate_call_expr(codegen, callee, type_args, args, expr.id, writer)?;
                writer.write(")");
                return Ok(());
            }
            generate_call_expr(codegen, callee, type_args, args, expr.id, writer)?;
        }
        HirExpressionKind::MethodCall(..) if inf::is_method(codegen, expr) => {
            inf::generate_method(codegen, expr, writer)?;
        }
        HirExpressionKind::MethodCall(..) if exact::is_exact_method(codegen, expr) => {
            exact::generate_exact_root(codegen, expr, writer)?;
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, conversion) => {
            if conversion.is_some() && !codegen.is_raw_failable_call(expr) {
                return Err(unsupported_error_conversion());
            }
            let call = MethodCall {
                method: *method,
                type_args,
                args,
                result_ty: expr.ty,
            };
            if let Some(yield_ty) = failable_generator_call(codegen, expr) {
                if codegen.take_raw_generator_call() {
                    generate_method_call_expr(codegen, receiver, &call, writer)?;
                    return Ok(());
                }
                if codegen.unhandled_call_panics() {
                    return write_unhandled_call_panic(codegen, expr, writer, |codegen, writer| {
                        write_failable_generator_collect(
                            codegen,
                            yield_ty,
                            writer,
                            |codegen, writer| {
                                codegen.set_raw_generator_call();
                                generate_method_call_expr(codegen, receiver, &call, writer)
                            },
                        )
                    });
                }
                codegen.require_unpacked_failable_call(expr)?;
                return Err(CodegenError {
                    message: "a failable generator value must be drained in a statement frame"
                        .to_owned(),
                    args: Vec::new(),
                });
            }
            if let Some(yield_ty) = lazy_generator_call(codegen, expr)
                && !codegen.take_raw_generator_call()
            {
                // Outside an `itera ex` source the value is a list: drain the
                // lazy iterator into a slice.
                return write_generator_collect(codegen, yield_ty, writer, |codegen, writer| {
                    generate_method_call_expr(codegen, receiver, &call, writer)
                });
            }
            let failable_tensor =
                crate::stmt::is_failable_tensor_method_call(codegen, receiver, *method)
                    || crate::stmt::is_failable_at_read_call(codegen, receiver, *method)
                    || crate::stmt::is_failable_list_window_call(
                        codegen,
                        receiver,
                        codegen.resolve_symbol(*method),
                    );
            let failable_method = failable_tensor
                || crate::stmt::imported_failable_member_err_ty(codegen, receiver, *method)
                    .is_some()
                || crate::stmt::is_failable_genus_method_call(codegen, receiver, *method)
                || crate::stmt::is_failable_float_round_call(
                    codegen,
                    receiver,
                    codegen.resolve_symbol(*method),
                );
            // A tensor `accipe` / `ponde` with no handler and no `⇥` channel is
            // statically in range (the analyzer rejects the rest): the checked
            // carrier call is unpacked at the spot and panics, which cannot fire.
            let unhandled = if failable_tensor {
                !codegen.in_failable_context()
            } else {
                codegen.unhandled_call_panics()
            };
            if unhandled && failable_method {
                return write_unhandled_call_panic(codegen, expr, writer, |codegen, writer| {
                    // D17.8: the panic wrapper unpacks the raw `(T, error)`
                    // pair, which is exactly the bridge lowering's channel, so
                    // the tensor constructor closes through it here too.
                    if convert::try_generate_tensor_construct_bridge(
                        codegen, expr, receiver, *method, args, writer,
                    )? {
                        return Ok(());
                    }
                    generate_method_call_expr(codegen, receiver, &call, writer)
                });
            }
            if failable_method {
                codegen.require_unpacked_failable_call(expr)?;
            }
            if mut_erased::try_generate_mut_erased_call(codegen, expr, writer)? {
                return Ok(());
            }
            if convert::try_generate_tensor_construct_bridge(
                codegen, expr, receiver, *method, args, writer,
            )? {
                return Ok(());
            }
            if convert::try_generate_tensor_value_bridge(codegen, receiver, *method, args, writer)?
            {
                return Ok(());
            }
            generate_method_call_expr(codegen, receiver, &call, writer)?;
        }
        _ => return generate_conversion_kind(codegen, expr, writer),
    }
    Ok(())
}

/// Dispatch stores, ascriptions, and conversions in their original policy order.
fn generate_conversion_kind(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        } => {
            // `target ↤ source` — the destination type is the place's resolved
            // type recorded by typecheck; the value rides the `↦` conversion
            // emission (see `generate_conversio_assign_expr`).
            let Some(target_ty) = expr.ty else {
                return Err(CodegenError {
                    message: "conversio-assign destination type unresolved".to_owned(),
                    args: Vec::new(),
                });
            };
            generate_conversio_assign_expr(
                codegen,
                target,
                source,
                target_ty,
                recovery.as_deref(),
                writer,
            )?;
        }
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => {
            write_verte_value(codegen, expr, source, *target, entries.as_deref(), writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::decimal_store_applies(codegen, source, *target) => {
            exact::generate_decimal_store(codegen, source, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } if inf::is_inf_type(codegen, *target) && inf::is_liftable(codegen, source) => {
            // A store into an `inf` slot is total: no check (ruling 38).
            inf::write_operand(codegen, source, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } if let Some(width) = inf::wide_width(codegen, *target)
            && inf::is_liftable(codegen, source) =>
        {
            inf::write_checked_width(codegen, width, writer, |writer| {
                inf::write_operand(codegen, source, writer)
            })?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::implicit_store_applies(codegen, source, *target) => {
            exact::generate_implicit_store(codegen, source, *target, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if codegen.types.ranged_float_parts(*target).is_some() => {
            let mut value = CodeWriter::new();
            generate_expr(codegen, source, &mut value)?;
            let (policy, width, lo, hi, inclusive) = codegen
                .types
                .ranged_float_parts(*target)
                .ok_or_else(|| CodegenError {
                    message: "missing ranged float target".to_owned(),
                    args: Vec::new(),
                })?;
            let display = radix_types::ranged_float_display(policy, width, lo, hi, inclusive);
            let (position, extra) = exact::store_text(codegen, site, &display);
            let tail = format!(" does not fit in `{display}` ({position}){extra}");
            let failure = exact::ranged_float_failure(codegen, width, &tail);
            let checked =
                exact::ranged_float_expr(codegen.types, *target, &value.finish(), &failure, false)
                    .ok_or_else(|| CodegenError {
                        message: "unsupported ranged float width".to_owned(),
                        args: Vec::new(),
                    })?;
            writer.write(&checked);
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::float_store_applies(codegen, source, *target) => {
            exact::generate_float_store(codegen, source, *target, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::saturating_float_store_applies(codegen, source, *target) => {
            exact::generate_saturating_float_store(codegen, source, *target, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: Some(route),
            source,
            recovery,
            ..
        } => {
            conversion_route::generate_conversion_route_expr(
                codegen,
                source,
                route,
                recovery.as_deref(),
                expr,
                writer,
            )?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target,
            params,
            recovery,
            ..
        } => {
            write_unrouted_conversion(
                codegen,
                source,
                target,
                params,
                recovery.as_deref(),
                writer,
            )?;
        }
        _ => return generate_control_kind(codegen, expr, writer),
    }
    Ok(())
}

/// Dispatch block, conditional, and loop expressions.
fn generate_control_kind(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Block(block) => {
            generate_block_expr(codegen, expr, block, writer)?;
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        } => {
            if !ops::try_generate_vector_select(
                codegen, expr, cond, then_block, else_block, writer,
            )? && !ops::try_generate_tensor_select(
                codegen, expr, cond, then_block, else_block, writer,
            )? {
                ops::reject_unlowered_shaped_select(codegen, cond)?;
                generate_if_expr(codegen, expr, cond, then_block, Some(else_block), writer)?;
            }
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block: None,
        } => {
            ops::reject_unlowered_shaped_select(codegen, cond)?;
            generate_if_expr(codegen, expr, cond, then_block, None, writer)?;
        }
        HirExpressionKind::If {
            then_catch: Some(_),
            ..
        }
        | HirExpressionKind::Handled { .. } => {
            return Err(CodegenError::not_yet(
                "structured cape handlers are not emitted by Go codegen in Phase 5C".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "go_structured_cape_handlers_unsupported",
                )],
            ));
        }
        HirExpressionKind::Match { .. } => {
            return Err(CodegenError::not_yet(
                "expression-position discerne is not emitted by Go codegen".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "go_expression_discerne_unsupported",
                )],
            ));
        }
        HirExpressionKind::For {
            mode,
            coordinates,
            binding: def_id,
            iter,
            guard_prelude_len,
            guard,
            filter,
            body: block,
            mutable,
            filum,
            ..
        } => {
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                block,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let block = materialized.as_ref();
            // WHY: a lane loop has exactly one lowering, the goroutine chunk
            // launch. A kernel lane loop that reaches here would be read by
            // the host as parallel while running on one thread.
            if filum.is_some() {
                return Err(crate::kernel::serial_lane_loop_refusal(codegen));
            }
            if !coordinates.is_empty()
                && control::try_generate_apud_for_expr(
                    codegen,
                    coordinates,
                    *def_id,
                    iter,
                    block,
                    writer,
                )?
            {
                return Ok(());
            }
            generate_for_expr(codegen, *mode, *def_id, iter, block, *mutable, writer)?;
        }
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } => {
            generate_range_expr(codegen, expr, start, end, step.as_deref(), *kind, writer)?;
        }
        HirExpressionKind::Assert(cond, message) => {
            generate_assert_expr(codegen, cond, message.as_deref(), writer)?;
        }
        _ => return generate_call_default_kind(codegen, expr, writer),
    }
    Ok(())
}

/// Dispatch call defaults, testing tensor, ordinary-call, then text-window forms.
fn generate_call_default_kind(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // UT: native-tier trap emission is U3's scope; fail closed here so the
    // check-green/emit-red boundary stays honest.
    // D17.7: `call ⊥ default` desugars through the trap machinery, so it
    // fails closed with the same issue until Go emits `capta`.
    match &expr.kind {
        HirExpressionKind::CallDefault { body, default, .. } => {
            if let Some((receiver, method, args)) = tensor_call_default_parts(codegen, body) {
                // `t.accipe(i) ⊥ d`: the checked carrier call, the default only on
                // its failure (a Go closure with an `err` check).
                let call = MethodCall {
                    method,
                    type_args: &[],
                    args,
                    result_ty: expr.ty,
                };
                let result_ty = match expr.ty {
                    Some(ty) => types::type_to_go(codegen, ty)?,
                    None => String::new(),
                };
                writer.write("func() ");
                writer.write(&result_ty);
                writer.write(" { v, err := ");
                generate_method_call_expr(codegen, receiver, &call, writer)?;
                writer.write("; if err != nil { return ");
                generate_expr(codegen, default, writer)?;
                writer.write(" }; return v }()");
            } else if let (Some(call), Some(result_ty)) =
                (call_default_call(codegen, body), expr.ty)
            {
                // `f(x) ⊥ d`: the failable call runs in a closure that takes its
                // `(value, error)` pair, and the default is evaluated only when the
                // call reports an error. A trap or a `mori` is not an error value
                // and passes through.
                let go_ty = types::type_to_go(codegen, result_ty)?;
                writer.write("func() ");
                writer.write(&go_ty);
                writer.write(" { v, err := ");
                codegen.mark_raw_failable_call(call);
                let previous = codegen.replace_current_failable(true);
                let emitted = generate_expr(codegen, call, writer);
                codegen.replace_current_failable(previous);
                emitted?;
                writer.write("; if err != nil { return ");
                generate_expr_for_go_type(codegen, default, result_ty, writer)?;
                writer.write(" }; return v }()");
            } else {
                return Err(CodegenError::not_yet(
                    "capta trap expressions are not emitted by Go codegen yet".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "go_trap_expression_unsupported",
                    )],
                ));
            }
        }
        HirExpressionKind::Trap(_) => {
            return Err(CodegenError::not_yet(
                "capta trap expressions are not emitted by Go codegen yet".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "go_trap_expression_unsupported",
                )],
            ));
        }
        _ => return generate_transfer_kind(codegen, expr, writer),
    }
    Ok(())
}

/// Dispatch marked values, closures, and transfers, and refuse unlowered build-time forms.
fn generate_transfer_kind(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Marked {
            marker: radix_hir::HirArgMarker::Copy,
            expr: inner,
        } => write_marked_copy_expr(codegen, inner, writer)?,
        HirExpressionKind::Marked { marker, .. } => {
            return Err(CodegenError::not_yet(
                format!(
                    "value-side `{marker:?}` marker is only supported as `copy` on an assignment"
                ),
                Vec::new(),
            ));
        }
        HirExpressionKind::ReadLine => generate_stdin_read_expr(codegen, writer)?,
        HirExpressionKind::Panic(value) | HirExpressionKind::Throw(value) => {
            generate_panic_expr(codegen, value, writer)?;
        }
        HirExpressionKind::Closure(params, ret_ty, err_ty, body) => {
            write_closure_expr(codegen, params, *ret_ty, *err_ty, body, writer)?;
        }
        HirExpressionKind::LegacySuspend(_) => {
            // Error, not a refusal: retired legacy cede HIR must never reach codegen.
            return Err(CodegenError {
                message: "legacy context-dependent cede HIR is unsupported; source cede must lower to Yield and await forms must lower to distinct await operations".to_owned(),
                args: Vec::new(),
            });
        }
        // Yield / async transfer / ref-deref: Go emits the inner expression only
        // (GC means ref/deref are no-ops).
        HirExpressionKind::Yield(inner)
        | HirExpressionKind::ReturnAwait(inner)
        | HirExpressionKind::Await(inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Deref(inner) => {
            generate_expr(codegen, inner, writer)?;
        }
        // `insere` folds to the file's literal right after typecheck; one
        // here means the embed pass was bypassed.
        HirExpressionKind::Embed(_) => {
            return Err(CodegenError {
                message: "insere embed reached codegen unfolded".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "insere_unfolded",
                )],
            });
        }
        // The driver replaces every `praefixum` initializer with its build-time
        // value (D8.5); one here means the build had no MIR runner.
        HirExpressionKind::PolicyDispatch { .. } | HirExpressionKind::PolicyTest { .. } => {
            return Err(CodegenError::not_yet(
                "compile-time policy dispatch reached codegen unspecialized",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "policy_dispatch_unspecialized",
                )],
            ));
        }
        HirExpressionKind::Comptime(_) => {
            return Err(CodegenError {
                message: "praefixum initializer reached codegen unevaluated".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "praefixum_unevaluated",
                )],
            });
        }
        HirExpressionKind::Gradient { .. } => {
            // Postfix gradient selection (`∇`) fails closed on the Go target
            // (tensor-glyphs Phase 2 target posture: AIR / host Rust positive,
            // TS/Go/Swift and plain MIR fail closed).
            return Err(CodegenError::not_yet(
                "gradient expressions (∇) are not supported on the Go target".to_owned(),
                Vec::new(),
            ));
        }
        _ => return generate_tensor_operation_kind(codegen, expr, writer),
    }
    Ok(())
}

/// Dispatch aggregate tensor operations and their named unsupported forms.
fn generate_tensor_operation_kind(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            walk_coordinates,
            coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
            ..
        } => reduction::generate_reduction_expr(
            codegen,
            expr,
            &reduction::ReductionParts {
                op: *op,
                source,
                lockstep,
                walk_coordinates,
                coordinates,
                group: group.as_deref(),
                filum: *filum,
                binding: binding.as_ref(),
                mutable: *mutable,
                prelude,
                raw_binding: raw_binding.as_ref(),
                filter: filter.as_deref(),
                body: body.as_ref(),
                identity: identity.as_deref(),
            },
            writer,
        ),
        HirExpressionKind::CarriedReduce { .. } => {
            reduction::generate_carried_reduce(codegen, expr, writer)
        }
        HirExpressionKind::ShapedConversion(cast) => {
            convert::generate_shaped_tensor_conversion(codegen, cast, writer)
        }
        HirExpressionKind::ShapedConversionAssign(_) => {
            Err(radix_codegen_shared::shaped_conversion_target_unsupported_named("go"))
        }
        HirExpressionKind::ShapedCompare(compare) => {
            ops::generate_shaped_compare_expr(codegen, compare, writer)
        }
        HirExpressionKind::Scan { .. } => scan::generate_scan_expr(codegen, expr, writer),
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len,
            guard,
            filter,
            body,
            thread,
            ..
        } => {
            if thread.is_some() {
                return Err(crate::expr::threaded_lockstep_unsupported());
            }
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                body,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let body = materialized.as_ref();
            // Go has no statement expressions: the walk runs inside an IIFE
            // whose block doubles as the walk's brace scope.
            writer.write("func() ");
            control::generate_lockstep_walk(
                codegen,
                sources,
                coordinates,
                bindings,
                writer,
                |writer, prelude| {
                    crate::stmt::generate_block(codegen, body, writer, |writer| {
                        writer.writeln(prelude);
                    })
                },
            )?;
            writer.write("()");
            Ok(())
        }
        // NR-5 (nary-range-walk): every axis's extents evaluate exactly once,
        // in source order, before the nest; the first range is the outermost
        // walk. Statement-position products reach this same emitter through
        // the fallback delegation in stmt.rs.
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            mutable,
            ..
        } => {
            writer.write("func() ");
            control::generate_range_product_walk(
                codegen,
                ranges,
                bindings,
                *mutable,
                writer,
                |writer| crate::stmt::generate_block(codegen, body, writer, |_| {}),
            )?;
            writer.write("()");
            Ok(())
        }
        HirExpressionKind::Sort {
            direction,
            source_mode,
            source,
            binding,
            body,
            ..
        } => sort::generate_sort_expr(
            codegen,
            expr,
            &sort::SortParts {
                direction: *direction,
                source_mode: *source_mode,
                source,
                binding: binding.as_ref(),
                body: body.as_ref(),
            },
            writer,
        ),
        // `target ⇇ value` fills the target's own storage: a tensor through
        // the carrier's `Impone`, a list through Go's `copy`. The write never
        // rebinds, so the target's storage identity survives.
        HirExpressionKind::CopyInto { target, value } => {
            generate_copy_into(codegen, target, value, writer)
        }
        // `sink ⇇ item`: a list appends (duplicates kept), a set inserts
        // (present stays a no-op), a bounded list guards its capacity first.
        HirExpressionKind::SinkInto { sink, item } => {
            generate_sink_into(codegen, sink, item, writer)
        }
        // Statement-position field walks are emitted by stmt; expression
        // position needs a control-flow-preserving lowering of its own.
        HirExpressionKind::ForFields { .. } => Err(CodegenError::not_yet(
            "concrete field walk (`itera` over a record or class subject) is not emitted"
                .to_owned(),
            vec![DiagnosticArg::new("issue", "go_itera_campi_unsupported")],
        )),
        HirExpressionKind::MapFields {
            space_map: true, ..
        } => Err(CodegenError::not_yet(
            "space maps are not emitted".to_owned(),
            vec![DiagnosticArg::new("issue", "go_space_map_unsupported")],
        )),
        HirExpressionKind::MapFields {
            source,
            binder,
            additional,
            name_binding,
            steps,
            ..
        } => field_map::generate(
            codegen,
            expr.ty,
            source,
            *binder,
            additional,
            *name_binding,
            steps,
            writer,
        ),
        _ => Err(CodegenError {
            message: "cannot emit Go for error expression".to_owned(),
            args: Vec::new(),
        }),
    }
}

/// Emit an ascription using the constructor's member type for union and contract slots.
fn write_verte_value(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    source: &HirExpression,
    target: radix_types::TypeId,
    entries: Option<&[radix_hir::HirObjectField]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // D9.2: a typed constructor in a union slot is painted with the
    // union; it still builds its own member (the `any` slot holds it).
    // A contract slot paints it the same way.
    let verte_target = match expr.ty {
        Some(ty) if !matches!(codegen.types.get(ty), Type::Union(_) | Type::Interface(_)) => ty,
        _ => target,
    };
    generate_verte_expr(codegen, source, verte_target, entries, writer)?;
    Ok(())
}

/// Emit an unrouted conversion, keeping the arm probe alive through all its emission.
fn write_unrouted_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: &HirConversionTarget,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Emit-arm detection probe: records which arm handles this
    // conversion for the conversion coverage matrix. Inert outside the
    // measurement path.
    let HirConversionTarget::Type(target_ty) = target;
    let _arm_frame = conversio_arm_begin(source.ty, Some(*target_ty));
    generate_conversio_expr(codegen, source, *target_ty, params, recovery, writer)?;
    Ok(())
}

fn generate_ad_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    route: radix_lexer::Symbol,
    opener: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = match expr.ty {
        Some(ty) => types::type_to_go(codegen, ty)?,
        None => codegen.rt_helper(&SERMO_SERMO)?,
    };
    writer.write("func() ");
    writer.write(&go_ty);
    writer.write(" { v := ");
    writer.write(&codegen.rt_helper(&SERMO_OPEN)?);
    writer.write("(");
    writer.write(&format!("{:?}", codegen.resolve_symbol(route)));
    writer.write("); ");
    if let Some(opener) = opener {
        writer.write(&codegen.rt_helper(&SERMO_SET_OPENER)?);
        writer.write("(&v, ");
        generate_expr(codegen, opener, writer)?;
        writer.write("); ");
    } else {
        writer.write(&codegen.rt_helper(&SERMO_DISPATCH)?);
        writer.write("(&v); ");
    }
    writer.write("return v }()");
    Ok(())
}

fn generate_stdin_read_expr(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // End of input is `nil` (Faber `none`), not the empty string: the result
    // type is `string ∪ none`, so the runtime returns the pointer optional.
    // The runtime shares one process-wide stdin reader; a reader per call
    // would drop the bytes it buffered ahead.
    let helper = &radix_codegen_shared::runtime_api::SERMO_READ_ALL;
    writer.write(&codegen.rt_helper(helper)?);
    writer.write("()");
    Ok(())
}

fn generate_type_check_expr(
    codegen: &GoCodegen<'_>,
    positive: bool,
    expr: &HirExpression,
    ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // The pointer form is already parenthesized: `!(x == nil)`.
    let wrap = !positive && !is_pointer_none_test(codegen, expr, ty);
    if !positive {
        writer.write(if wrap { "!(" } else { "!" });
    }
    generate_positive_type_check_expr(codegen, expr, ty, writer)?;
    if wrap {
        writer.write(")");
    }
    Ok(())
}

fn is_pointer_none_test(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    ty: radix_types::TypeId,
) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::None)
    ) && nil_test_form(codegen, expr) == NilTestForm::Pointer
}

fn generate_positive_type_check_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::None)
    ) {
        match nil_test_form(codegen, expr) {
            NilTestForm::Pointer => {
                writer.write("(");
                generate_expr(codegen, expr, writer)?;
                writer.write(" == nil)");
            }
            NilTestForm::BoxedAny => {
                writer.write(
                    "func(v any) bool { if v == nil { return true }; \
                     rv := reflect.ValueOf(v); return rv.Kind() == reflect.Ptr && rv.IsNil() }(",
                );
                generate_expr(codegen, expr, writer)?;
                writer.write(")");
            }
            NilTestForm::Plain => {
                writer.write("func(v any) bool { return v == nil }(");
                generate_expr(codegen, expr, writer)?;
                writer.write(")");
            }
        }
        return Ok(());
    }

    let stores_option = expr.ty.is_some_and(|source| {
        matches!(
            normalize_receiver_type(codegen.types.get(source), codegen.types),
            Type::Option(_)
        )
    }) || matches!(&expr.kind, HirExpressionKind::Path(def_id)
        if path_binding_stores_option(codegen, *def_id) && !codegen.is_deref_path(*def_id));
    if stores_option {
        let accepts_none = go_type_check_includes_none(codegen, ty);
        // The optional pointer is storage, not the value's runtime tag. Capture
        // once, handle absence per whether the target includes `none`, then
        // keep the existing payload carrier rules.
        writer.write("func() bool { v := ");
        generate_expr(codegen, expr, writer)?;
        writer.write(if accepts_none {
            "; if v == nil { return true }; return "
        } else {
            "; if v == nil { return false }; return "
        });
        generate_type_predicate(codegen, ty, writer, &mut |writer| {
            // An optional genus is already its payload pointer, not **T.
            let is_genus = expr
                .ty
                .is_some_and(|source| types::is_genus_pointer(codegen, source));
            writer.write(if is_genus { "v" } else { "*v" });
            Ok(())
        })?;
        writer.write(" }()");
        return Ok(());
    }
    generate_type_predicate(codegen, ty, writer, &mut |writer| {
        generate_expr(codegen, expr, writer)
    })
}

fn go_type_check_includes_none(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Primitive(Primitive::None) | Type::Option(_) => true,
        Type::Union(members) => members
            .iter()
            .any(|member| go_type_check_includes_none(codegen, *member)),
        _ => false,
    }
}

fn generate_type_predicate(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
    writer: &mut CodeWriter,
    operand: &mut dyn FnMut(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let target = normalize_receiver_type(codegen.types.get(ty), codegen.types);
    let is_known_class =
        |ty: &Type| matches!(ty, Type::Struct(def) if codegen.known_def_name(*def).is_some());
    match target {
        Type::Union(members) => {
            writer.write("func(v any) bool { return ");
            for (index, member) in members.iter().enumerate() {
                if index > 0 {
                    writer.write(" || ");
                }
                generate_type_predicate(codegen, *member, writer, &mut |w| {
                    w.write("v");
                    Ok(())
                })?;
            }
            writer.write(" }(");
            operand(writer)?;
            writer.write(")");
        }
        Type::Option(inner) => {
            writer.write("func(v any) bool { if v == nil { return true }; return ");
            generate_type_predicate(codegen, *inner, writer, &mut |w| {
                w.write("v");
                Ok(())
            })?;
            writer.write(" }(");
            operand(writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::None) => {
            writer.write(
                "func(v any) bool { if v == nil { return true }; \
                 rv := reflect.ValueOf(v); return rv.Kind() == reflect.Ptr && rv.IsNil() }(",
            );
            operand(writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::Bool) => {
            generate_go_type_assert_check(operand, "bool", writer)?;
        }
        Type::Primitive(Primitive::Int) => {
            generate_value_integer_check(operand, ValorIntegerTest::FitsInt, writer)?;
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            generate_value_integer_check(operand, ValorIntegerTest::Inf, writer)?;
        }
        Type::SizedNumeric(Primitive::Int, width) if width.integer_range().is_some() => {
            generate_value_integer_check(operand, ValorIntegerTest::FitsInt, writer)?;
        }
        Type::Primitive(Primitive::Float) => {
            generate_go_type_assert_check(operand, "float64", writer)?;
        }
        Type::Primitive(Primitive::String) => {
            generate_go_type_assert_check(operand, "string", writer)?;
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            generate_go_type_assert_check(operand, "time.Time", writer)?;
        }
        Type::Struct(def_id) if codegen.is_variant_def(*def_id) => {
            // Variants are concrete struct values, not genus pointers. Resolve
            // their identity through the same qualified name as constructors.
            generate_go_type_assert_check(operand, codegen.resolve_def(*def_id), writer)?;
        }
        Type::Struct(_) | Type::Applied(_, _)
            if types::is_genus_pointer(codegen, ty)
                && match target {
                    Type::Applied(base, _) => is_known_class(codegen.types.get(*base)),
                    _ => is_known_class(target),
                } =>
        {
            let go_ty = types::type_to_go(codegen, ty)?;
            writer.write(&format!(
                "func(v any) bool {{ p, ok := v.({go_ty}); return ok && p != nil }}("
            ));
            operand(writer)?;
            writer.write(")");
        }
        // A tensor has no matchable tag in a dynamic value. Its operand still
        // evaluates once, even when the predicate cannot succeed.
        Type::Tensor(_, _) => {
            writer.write("func(any) bool { return false }(");
            operand(writer)?;
            writer.write(")");
        }
        Type::Array(_) | Type::BoundedArray { .. } => {
            generate_reflect_kind_check(
                operand,
                "kind == reflect.Slice || kind == reflect.Array",
                writer,
            )?;
        }
        Type::Map(_, _) => {
            generate_reflect_kind_check(operand, "kind == reflect.Map", writer)?;
        }
        _ => {
            return Err(CodegenError::not_yet(
                "`est` target type does not correspond to a Go runtime carrier".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "go_type_check_carrier_unsupported",
                )],
            ));
        }
    }
    Ok(())
}

/// How `x is none` reads its operand on Go.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum NilTestForm {
    /// The operand is a Go pointer (an optional): compare it with `nil`.
    Pointer,
    /// The operand is an `any` carrier (`value`, a union, ...) that may hold a
    /// typed nil pointer: a boxed typed nil is also absent.
    BoxedAny,
    /// Any other carrier: the `any` nil test (never a nil pointer).
    Plain,
}

/// Picks the `is none` test from the operand's static type.
///
/// WHY: an optional is a Go pointer. Passing a nil `*T` to an `any` parameter
/// makes a non-nil interface, so an `any`-wrapped test is false for exactly the
/// value it exists to find. A static pointer is compared directly; only an
/// `any`-typed operand needs the reflect form.
pub(crate) fn nil_test_form(codegen: &GoCodegen<'_>, expr: &HirExpression) -> NilTestForm {
    // A binding can store `*T` while its HIR type is the narrowed core `T`
    // (an `optional` parameter, a null-check refined local).
    if let HirExpressionKind::Path(def_id) = &expr.kind
        && path_binding_stores_option(codegen, *def_id)
    {
        return NilTestForm::Pointer;
    }
    let Some(ty) = expr.ty else {
        return NilTestForm::Plain;
    };
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Option(_) => NilTestForm::Pointer,
        Type::Primitive(Primitive::Value | Primitive::Json | Primitive::Unknown)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Tuple(_)
        | Type::Union(_) => NilTestForm::BoxedAny,
        _ => NilTestForm::Plain,
    }
}

/// The `value` integer tests: `inf` (every integer) and the bounded family
/// (`int`, `int<w>`, `u64`, ... — only an integer inside `i64`).
#[derive(Clone, Copy)]
enum ValorIntegerTest {
    Inf,
    FitsInt,
}

/// Emits the carrier-law test over a Go `value` (`any`).
///
/// WHY: a Go value holds an integer as any Go integer kind or a `*big.Int`
/// (the `inf` carrier; `rt.InfFromValor` accepts exactly these). `is inf`
/// holds for each of them; `is int` only when the value fits `i64`, so a
/// `uint64` above `i64::MAX` or a `*big.Int` past `i64` is `inf` but not
/// `int`, agreeing with whether `value ↦ int` succeeds. Floats, text and
/// booleans are neither.
fn generate_value_integer_check(
    operand: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    test: ValorIntegerTest,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func(v any) bool { switch n := v.(type) { ");
    writer.write("case int, int8, int16, int32, int64, uint8, uint16, uint32: return true; ");
    match test {
        ValorIntegerTest::Inf => {
            writer.write("case uint, uint64: return true; case *big.Int: return n != nil; ");
        }
        ValorIntegerTest::FitsInt => {
            writer.write(
                "case uint: return uint64(n) <= 9223372036854775807; \
                 case uint64: return n <= 9223372036854775807; \
                 case *big.Int: return n != nil && n.IsInt64(); ",
            );
        }
    }
    writer.write("}; return false }(");
    operand(writer)?;
    writer.write(")");
    Ok(())
}

fn generate_go_type_assert_check(
    operand: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    go_ty: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func(v any) bool { _, ok := v.(");
    writer.write(go_ty);
    writer.write("); return ok }(");
    operand(writer)?;
    writer.write(")");
    Ok(())
}

fn generate_reflect_kind_check(
    operand: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    kind_check: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func(v any) bool { if v == nil { return false }; kind := reflect.TypeOf(v).Kind(); return ");
    writer.write(kind_check);
    writer.write(" }(");
    operand(writer)?;
    writer.write(")");
    Ok(())
}

fn generate_vacua_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match expr.ty.map(|ty| codegen.types.get(ty)) {
        Some(Type::Map(key, value)) => {
            writer.write("make(map[");
            writer.write(&types::map_key_type_to_go(codegen, *key)?);
            writer.write("]");
            writer.write(&types::type_to_go(codegen, *value)?);
            writer.write(")");
        }
        Some(
            Type::Array(elem)
            | Type::Queue(elem)
            | Type::Stack(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::BoundedQueue { element: elem, .. }
            | Type::BoundedStack { element: elem, .. },
        ) => {
            writer.write("make([]");
            writer.write(&types::type_to_go(codegen, *elem)?);
            writer.write(", 0)");
        }
        Some(Type::Set(elem)) => {
            writer.write("make(map[");
            writer.write(&types::map_key_type_to_go(codegen, *elem)?);
            writer.write("]struct{})");
        }
        Some(Type::Tensor(elem, shape)) => {
            writer.write(&codegen.rt_helper(&TENSOR_TENSOR)?);
            writer.write("[");
            let elem_go = types::type_to_go(codegen, *elem)?;
            writer.write(&elem_go);
            writer.write("]{}.Crea(");
            generate_zero_value(codegen, *elem, writer)?;
            writer.write(", ");
            generate_shape_literal(*shape, codegen, writer)?;
            writer.write(")");
        }
        Some(Type::Vector(..)) => {
            if let Some(ty) = expr.ty {
                generate_zero_value(codegen, ty, writer)?;
            }
        }
        Some(Type::Sparse(elem, shape)) => {
            // Sparse symbolic vacua remain unsupported by the other backends.
            if shape_mentions_size_param(*shape, codegen) {
                return Err(CodegenError {
                    message: "Go tensor/sparsa vacua requires a literal Figura shape".to_owned(),
                    args: vec![DiagnosticArg::new(
                        "issue",
                        "go_vacua_shape_unsupported_not_yet",
                    )],
                });
            }
            writer.write(&codegen.rt_helper(&SPARSA_NEW)?);
            writer.write("[");
            writer.write(&types::type_to_go(codegen, *elem)?);
            writer.write("](");
            generate_shape_literal(*shape, codegen, writer)?;
            writer.write(")");
        }
        _ => writer.write("nil"),
    }
    Ok(())
}

fn shape_mentions_size_param(shape: radix_types::IndexId, codegen: &GoCodegen<'_>) -> bool {
    use radix_types::IndexExpr;
    match codegen.types.get_index(shape) {
        IndexExpr::Param(_) => true,
        IndexExpr::Tuple(dims) => dims
            .iter()
            .any(|dim| shape_mentions_size_param(*dim, codegen)),
        IndexExpr::Affine { base, .. } => shape_mentions_size_param(*base, codegen),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            shape_mentions_size_param(*lhs, codegen) || shape_mentions_size_param(*rhs, codegen)
        }
        IndexExpr::Divide { numerator, .. } => shape_mentions_size_param(*numerator, codegen),
        _ => false,
    }
}

/// The zero of a cell type: Go's zero value, except a vector, whose carrier
/// holds a width-length slice and so needs a built zero.
fn generate_zero_value(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Type::Vector(elem, width) = codegen.types.get(ty) {
        let Some(width) = types::literal_vector_width(codegen, *width) else {
            return Err(CodegenError {
                message: "Go vector zero requires a literal width".to_owned(),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "go_vector_zero_width_unsupported_not_yet",
                )],
            });
        };
        let elem_go = types::type_to_go(codegen, *elem)?;
        writer.write(&codegen.rt_helper(&VECTOR_FROM_LIST)?);
        writer.write("(make([]");
        writer.write(&elem_go);
        writer.write(&format!(", {width}), {width})"));
        return Ok(());
    }
    writer.write("*new(");
    writer.write(&types::type_to_go(codegen, ty)?);
    writer.write(")");
    Ok(())
}

pub(super) fn generate_shape_literal(
    shape: radix_types::IndexId,
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_shape_for_data(shape, codegen, None, writer)
}

/// One axis of a Go tensor shape: a Go `int` expression, or an inference hole
/// that the flat data length solves.
enum ShapeDim {
    Source(String),
    Hole,
}

/// Whether the target shape has an inference hole, so the shape expression
/// needs the flat data in scope (`len(data) / known`).
pub(super) fn shape_needs_data(shape: radix_types::IndexId, codegen: &GoCodegen<'_>) -> bool {
    i64s_from_literal_index(shape, codegen).is_none()
        && shape_dims(shape, codegen)
            .is_some_and(|dims| dims.iter().any(|dim| matches!(dim, ShapeDim::Hole)))
}

/// Render a tensor shape as a Go `[]int{...}`. A literal shape prints its
/// numbers. A runtime-origin axis prints as an expression over the emitted
/// scalar binding (`n`, `(n - 1)`, the floored `((n) - (((n) % 2) + 2) % 2) / 2`).
/// One inference hole (`_`, or a
/// whole-shape hole read as rank 1) is the flat length divided by the other
/// axes, read from the Go variable `data` — the caller passes the name when
/// the flat data is in scope.
fn generate_shape_for_data(
    shape: radix_types::IndexId,
    codegen: &GoCodegen<'_>,
    data: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(dims) = i64s_from_literal_index(shape, codegen) {
        writer.write("[]int{");
        for (idx, dim) in dims.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            writer.write(&dim.to_string());
        }
        writer.write("}");
        return Ok(());
    }
    let unrenderable = || CodegenError {
        message: "Go tensor/sparsa vacua requires a literal Figura shape".to_owned(),
        args: vec![DiagnosticArg::new(
            "issue",
            "go_vacua_shape_unsupported_not_yet",
        )],
    };
    if let radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(binding)) =
        codegen.types.get_index(shape)
        && let Some(ty) = codegen.binding_type(*binding)
        && types::type_to_go(codegen, ty).is_ok_and(|go| go == "[]int")
        && let Some(name) = codegen.known_def_name(*binding)
    {
        // A whole shape given as a `list<int>` binding is that list.
        writer.write(&name);
        return Ok(());
    }
    if let radix_types::IndexExpr::Param(name) = codegen.types.get_index(shape)
        && let Some((local, whole)) = codegen.size_bindings.borrow().get(name)
    {
        if *whole {
            writer.write(local);
        } else {
            writer.write(&format!("[]int{{{local}}}"));
        }
        return Ok(());
    }
    let dims = shape_dims(shape, codegen).ok_or_else(unrenderable)?;
    let known: Vec<&str> = dims
        .iter()
        .filter_map(|dim| match dim {
            ShapeDim::Source(source) => Some(source.as_str()),
            ShapeDim::Hole => None,
        })
        .collect();
    let holes = dims.len() - known.len();
    if holes > 1 || (holes == 1 && data.is_none()) {
        return Err(unrenderable());
    }
    writer.write("[]int{");
    for (idx, dim) in dims.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        match dim {
            ShapeDim::Source(source) => writer.write(source),
            ShapeDim::Hole => {
                writer.write(&format!("len({})", data.unwrap_or("data")));
                if !known.is_empty() {
                    writer.write(&format!(" / ({})", known.join(" * ")));
                }
            }
        }
    }
    writer.write("}");
    Ok(())
}

fn shape_dims(shape: radix_types::IndexId, codegen: &GoCodegen<'_>) -> Option<Vec<ShapeDim>> {
    match codegen.types.get_index(shape) {
        radix_types::IndexExpr::Tuple(dims) => {
            dims.iter().map(|dim| shape_dim(*dim, codegen, 0)).collect()
        }
        _ => Some(vec![shape_dim(shape, codegen, 0)?]),
    }
}

fn shape_dim(dim: radix_types::IndexId, codegen: &GoCodegen<'_>, depth: usize) -> Option<ShapeDim> {
    match codegen.types.get_index(dim) {
        radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => {
            Some(ShapeDim::Hole)
        }
        _ => dim_source(dim, codegen, depth).map(ShapeDim::Source),
    }
}

/// The Go source for `floor(numerator / divisor)` with a positive `divisor`:
/// Go's `/` truncates toward zero, so subtract the non-negative remainder
/// `((n % d) + d) % d` before the exact division.
pub(super) fn floor_div_source(numerator: &str, divisor: u64) -> String {
    format!("(({numerator}) - ((({numerator}) % {divisor}) + {divisor}) % {divisor}) / {divisor}")
}

/// A Go `int` expression for one extent: a literal, a scalar binding read by
/// its emitted name, or an affine / floored-divide expression over those.
fn dim_source(dim: radix_types::IndexId, codegen: &GoCodegen<'_>, depth: usize) -> Option<String> {
    use radix_types::{IndexExpr, RuntimeExtentId};

    if depth > codegen.types.index_count() {
        return None;
    }
    match codegen.types.get_index(dim) {
        IndexExpr::Literal(value) => Some(value.to_string()),
        IndexExpr::Param(name) => codegen
            .size_bindings
            .borrow()
            .get(name)
            .and_then(|(local, whole)| (!whole).then(|| local.clone())),
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => {
            let name = codegen.known_def_name(*binding)?;
            let go = types::type_to_go(codegen, codegen.binding_type(*binding)?).ok()?;
            match go.as_str() {
                "int" => Some(name),
                "int8" | "int16" | "int32" | "int64" | "uint" | "uint8" | "uint16" | "uint32"
                | "uint64" => Some(format!("int({name})")),
                _ => None,
            }
        }
        IndexExpr::Affine { base, offset } => {
            let base = dim_source(*base, codegen, depth + 1)?;
            Some(match *offset {
                0 => base,
                offset if offset < 0 => format!("({base} - {})", offset.unsigned_abs()),
                offset => format!("({base} + {offset})"),
            })
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = dim_source(*lhs, codegen, depth + 1)?;
            let rhs = dim_source(*rhs, codegen, depth + 1)?;
            Some(format!("({lhs} + {rhs})"))
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = dim_source(*lhs, codegen, depth + 1)?;
            let rhs = dim_source(*rhs, codegen, depth + 1)?;
            Some(format!("({lhs} - {rhs})"))
        }
        IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            let numerator = dim_source(*numerator, codegen, depth + 1)?;
            Some(floor_div_source(&numerator, *divisor))
        }
        _ => None,
    }
}

/// Whether a map key type is an `iuncta` (composite key, D3.2).
pub(crate) fn is_tuple_map_key(codegen: &GoCodegen<'_>, key_ty: radix_types::TypeId) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(key_ty), codegen.types),
        Type::Tuple(_)
    )
}

/// Emit a key for a `tabula<K, V>` read or write. A composite `iuncta` key
/// converts its `[]any` carrier to the comparable `[N]any` form the map
/// stores (`rt.TupleKey`); every other key keeps the typed emission.
pub(crate) fn generate_map_key_expr(
    codegen: &GoCodegen<'_>,
    key: &HirExpression,
    key_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_tuple_map_key(codegen, key_ty) {
        writer.write(&codegen.rt_helper(&TUPLE_KEY)?);
        writer.write("(");
        generate_expr(codegen, key, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_set_key_expr(codegen, key, key_ty, writer)
}

/// Whether a map key or set element type is the unbounded integer `inf`,
/// which keys a Go map by its canonical decimal string (`rt.InfKey`).
pub(crate) fn is_inf_key(codegen: &GoCodegen<'_>, key_ty: radix_types::TypeId) -> bool {
    inf::is_inf_type(codegen, key_ty)
}

/// The scalar `T` of a map key or set element of type `T ∪ none` (need
/// 9bc339e6). Its Go carrier is `*T`, which Go compares by pointer identity, so
/// the key rides a comparable value form (`struct{ V T; Ok bool }`, the zero
/// value is `none`) and equal values dedupe whatever their allocation. Genus
/// pointers, `inf` and composite elements keep their own carriers.
pub(crate) fn optional_key_inner(
    codegen: &GoCodegen<'_>,
    key_ty: radix_types::TypeId,
) -> Option<radix_types::TypeId> {
    let Type::Option(inner) = normalize_receiver_type(codegen.types.get(key_ty), codegen.types)
    else {
        return None;
    };
    if types::is_genus_pointer(codegen, *inner) || inf::is_inf_type(codegen, *inner) {
        return None;
    }
    match normalize_receiver_type(codegen.types.get(*inner), codegen.types) {
        Type::Primitive(
            Primitive::Ascii
            | Primitive::String
            | Primitive::Int
            | Primitive::Float
            | Primitive::Bool,
        )
        | Type::SizedNumeric(..)
        | Type::Bits(_) => Some(*inner),
        _ => None,
    }
}

/// The Go value-key type of an optional element, e.g. `struct{ V int; Ok bool }`.
pub(crate) fn optional_key_go(
    codegen: &GoCodegen<'_>,
    key_ty: radix_types::TypeId,
) -> Result<Option<String>, CodegenError> {
    let Some(inner) = optional_key_inner(codegen, key_ty) else {
        return Ok(None);
    };
    Ok(Some(format!(
        "struct{{ V {}; Ok bool }}",
        types::type_to_go(codegen, inner)?
    )))
}

/// Go text turning the `*T` expression `ptr` into its value key.
pub(crate) fn optional_key_wrap(key_go: &str, ptr_go: &str, ptr: &str) -> String {
    format!(
        "func() {key_go} {{ var p {ptr_go} = {ptr}; if p == nil {{ return {key_go}{{}} }}; return {key_go}{{*p, true}} }}()"
    )
}

/// Go func-literal text turning a value key back into its `*T` (`ptr_go`).
pub(crate) fn optional_key_unwrap_func(key_go: &str, ptr_go: &str) -> String {
    format!("func(k {key_go}) {ptr_go} {{ if !k.Ok {{ return nil }}; v := k.V; return &v }}")
}

/// Emit a `copia<T>` element used as a Go map key: an `inf` element converts
/// to its canonical decimal string; every other element keeps the typed
/// emission.
/// `target ⇇ value` over a path target: the storage fill of the copy-into
/// row. A tensor target calls the carrier's `Impone`; a list target copies
/// through Go's `copy`. Both keep the target's storage identity.
fn generate_copy_into(
    codegen: &GoCodegen<'_>,
    target: &HirExpression,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(target_ty) = target.ty else {
        return Err(CodegenError {
            message: "Go copy-into target was missing type information".to_owned(),
            args: vec![
                DiagnosticArg::new("issue", "go_copy_into_target_type_missing"),
                DiagnosticArg::new("construct", "copy_into"),
            ],
        });
    };
    match crate::expr::declared_receiver_type(codegen.types.get(target_ty), codegen.types) {
        Type::Tensor(..) => {
            generate_expr(codegen, target, writer)?;
            writer.write(".Impone(");
            generate_expr(codegen, value, writer)?;
            writer.write(")");
            Ok(())
        }
        Type::Array(_) | Type::BoundedArray { .. } => {
            writer.write("func() { copy(");
            generate_expr(codegen, target, writer)?;
            writer.write(", ");
            generate_expr(codegen, value, writer)?;
            writer.write(") }()");
            Ok(())
        }
        _ => Err(CodegenError::not_yet(
            "Go copy-into target was not a tensor or a list".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "go_copy_into_target_unsupported",
            )],
        )),
    }
}

/// `sink ⇇ item` over a path sink: the list appends in place (duplicates
/// kept), the set stores into its map carrier (present stays a no-op), and a
/// bounded list takes the capacity guard first. The Go statement form is an
/// IIFE, so the sink works in expression position too.
fn generate_sink_into(
    codegen: &GoCodegen<'_>,
    sink: &HirExpression,
    item: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Path(def_id) = sink.kind else {
        return Err(CodegenError::not_yet(
            "Go sink-into receiver was not a path".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "go_sink_into_mutating_receiver_unsupported",
            )],
        ));
    };
    let Some(sink_ty) = sink.ty else {
        return Err(CodegenError {
            message: "Go sink-into receiver was missing type information".to_owned(),
            args: Vec::new(),
        });
    };
    let name = codegen.place_name(def_id);
    let byte_elem_ty = || {
        codegen
            .types
            .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::U8)
            .ok_or_else(|| CodegenError {
                message: "Go byte-list sink requires interned u8 type".to_owned(),
                args: Vec::new(),
            })
    };
    match crate::expr::declared_receiver_type(codegen.types.get(sink_ty), codegen.types) {
        Type::Array(elem_ty) => {
            writer.write("func() { ");
            writer.write(&name);
            writer.write(" = append(");
            writer.write(&name);
            writer.write(", ");
            generate_expr_for_go_type(codegen, item, *elem_ty, writer)?;
            writer.write(") }()");
        }
        Type::Primitive(Primitive::Bytes) => {
            let elem_ty = byte_elem_ty()?;
            writer.write("func() { ");
            writer.write(&name);
            writer.write(" = append(");
            writer.write(&name);
            writer.write(", ");
            generate_expr_for_go_type(codegen, item, elem_ty, writer)?;
            writer.write(") }()");
        }
        Type::BoundedArray {
            element: elem_ty,
            capacity,
        } => {
            let bound = collection::literal_list_capacity(codegen, *capacity)?;
            let trap = crate::trap_form::fail(codegen, BOUNDED_PUSH_AT_CAPACITY);
            writer.write("func() { if len(");
            writer.write(&name);
            writer.write(&format!(") >= {bound} {{ {trap} }}; "));
            writer.write(&name);
            writer.write(" = append(");
            writer.write(&name);
            writer.write(", ");
            generate_expr_for_go_type(codegen, item, *elem_ty, writer)?;
            writer.write(") }()");
        }
        Type::BoundedBytes { capacity } => {
            let elem_ty = byte_elem_ty()?;
            let bound = collection::literal_list_capacity(codegen, *capacity)?;
            let trap = crate::trap_form::fail(codegen, BOUNDED_PUSH_AT_CAPACITY);
            writer.write("func() { if len(");
            writer.write(&name);
            writer.write(&format!(") >= {bound} {{ {trap} }}; "));
            writer.write(&name);
            writer.write(" = append(");
            writer.write(&name);
            writer.write(", ");
            generate_expr_for_go_type(codegen, item, elem_ty, writer)?;
            writer.write(") }()");
        }
        Type::Set(elem_ty) => {
            writer.write("func() { ");
            writer.write(&name);
            writer.write("[");
            generate_set_key_expr(codegen, item, *elem_ty, writer)?;
            writer.write("] = struct{}{} }()");
        }
        _ => {
            return Err(CodegenError::not_yet(
                "Go sink-into receiver was not a supported mutable collection".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "go_sink_into_receiver_unsupported",
                )],
            ));
        }
    }
    Ok(())
}

pub(super) fn is_non_empty_record(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Record(fields) if !fields.is_empty()
    )
}

pub(super) fn write_record_key_clear(record_go: &str, expr_code: &str, writer: &mut CodeWriter) {
    writer.write(&format!(
        "func(v {record_go}) {record_go} {{ v.{} = \"\"; return v }}({expr_code})",
        types::RECORD_ORDER_FIELD,
    ));
}

pub(crate) fn generate_set_key_expr(
    codegen: &GoCodegen<'_>,
    key: &HirExpression,
    key_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_inf_key(codegen, key_ty) {
        writer.write(&format!(
            "{}(",
            codegen.rt_helper(&radix_codegen_shared::runtime_api::INF_KEY)?
        ));
        inf::write_operand(codegen, key, writer)?;
        writer.write(")");
        return Ok(());
    }
    if types::is_genus_pointer(codegen, key_ty) {
        writer.write(&codegen.rt_helper(&TUPLE_GENUS_KEY)?);
        writer.write("(");
        generate_expr(codegen, key, writer)?;
        writer.write(")");
        return Ok(());
    }
    if let Some(key_go) = optional_key_go(codegen, key_ty)? {
        let mut ptr = CodeWriter::new();
        generate_expr_for_go_type(codegen, key, key_ty, &mut ptr)?;
        let ptr_go = types::type_to_go(codegen, key_ty)?;
        writer.write(&optional_key_wrap(&key_go, &ptr_go, &ptr.finish()));
        return Ok(());
    }
    // An anonymous record keys by its fields alone: its construction order
    // is display metadata and is cleared on the stored key (label order).
    if is_non_empty_record(codegen, key_ty) {
        let record_go = types::type_to_go(codegen, key_ty)?;
        let mut record = CodeWriter::new();
        generate_expr_for_go_type(codegen, key, key_ty, &mut record)?;
        write_record_key_clear(&record_go, &record.finish(), writer);
        return Ok(());
    }
    generate_short_decl_initializer(codegen, key, key_ty, writer)
}

/// Whether `expr` is an integer literal (optionally negated), which Go would
/// otherwise default to `int` in a short declaration.
fn is_int_literal_initializer(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::IntText { .. }) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => matches!(
            operand.kind,
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::IntText { .. })
        ),
        _ => false,
    }
}

/// Whether `expr` carries a Go integer type that differs from `int64` while
/// fitting in `int64`, so a `signed` short declaration needs `int64(...)`.
fn expr_needs_signed_64_cast(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    if is_int_literal_initializer(expr) {
        return true;
    }
    if explicit_sized_numeric_target_matches_kind(expr, codegen, |ty| {
        matches!(
            ty,
            Type::Primitive(Primitive::Signed)
                | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64)
        )
    }) {
        return false;
    }
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Primitive(Primitive::Int)) => match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                codegen.binding_type(*def_id).is_none_or(|storage| {
                    !matches!(
                        normalize_receiver_type(codegen.types.get(storage), codegen.types),
                        Type::Primitive(Primitive::Signed)
                            | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I64)
                    )
                })
            }
            _ => true,
        },
        Some(Type::SizedNumeric(Primitive::Int, width)) => {
            *width != radix_types::NumericWidth::I64 && width_fits_go_int(*width)
        }
        Some(Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. }) => {
            *width != radix_types::NumericWidth::I64 && width_fits_go_int(*width)
        }
        Some(Type::ModularWord(width) | Type::SaturatingWord(width)) => {
            *width != radix_types::NumericWidth::I64 && width_fits_go_int(*width)
        }
        _ => false,
    }
}

/// Whether `expr` carries a Go integer type that differs from `uint64` while
/// fitting in `uint64`, so an `unsigned` short declaration needs `uint64(...)`.
fn expr_needs_unsigned_64_cast(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    if is_int_literal_initializer(expr) {
        return true;
    }
    if explicit_sized_numeric_target_matches_kind(expr, codegen, |ty| {
        matches!(
            ty,
            Type::Primitive(Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U64)
        )
    }) {
        return false;
    }
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Primitive(Primitive::Int | Primitive::Signed)) => true,
        Some(
            Type::SizedNumeric(Primitive::Int, width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. }
            | Type::ModularWord(width)
            | Type::SaturatingWord(width),
        ) => {
            *width != radix_types::NumericWidth::U64
                && !width.is_wide_int()
                && *width != radix_types::NumericWidth::Inf
                && width.integer_range().is_some()
        }
        _ => false,
    }
}

fn explicit_sized_numeric_target_matches_kind(
    expr: &HirExpression,
    codegen: &GoCodegen<'_>,
    pred: impl FnOnce(&Type) -> bool,
) -> bool {
    let target = match &expr.kind {
        HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target),
            ..
        }
        | HirExpressionKind::Ascribe { target, .. } => *target,
        _ => return false,
    };
    pred(normalize_receiver_type(
        codegen.types.get(target),
        codegen.types,
    ))
}

/// A short declaration has no separate Go type annotation. Spell the
/// destination carrier for bare decimals, signed/unsigned integer values, and
/// sized exact roots here, without introducing a conversion when the same
/// store is used as an operand or assignment.
pub(super) fn generate_short_decl_initializer(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::Decimal)
    ) {
        writer.write("int64(");
        generate_expr_for_go_type(codegen, expr, ty, writer)?;
        writer.write(")");
        return Ok(());
    }
    if let Some(shape) = exact::shape_of_type_id(codegen, ty)
        && !shape.bare
        && shape.policy == exact::Policy::Trapping
        && exact::is_exact_root(codegen, expr)
    {
        writer.write(shape.go_type());
        writer.write("(");
        generate_expr_for_go_type(codegen, expr, ty, writer)?;
        writer.write(")");
        return Ok(());
    }
    if matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::Signed)
    ) && expr_needs_signed_64_cast(codegen, expr)
    {
        writer.write("int64(");
        generate_expr_for_go_type(codegen, expr, ty, writer)?;
        writer.write(")");
        return Ok(());
    }
    if matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::Unsigned)
    ) && expr_needs_unsigned_64_cast(codegen, expr)
    {
        writer.write("uint64(");
        generate_expr_for_go_type(codegen, expr, ty, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_expr_for_go_type(codegen, expr, ty, writer)
}

pub(super) fn generate_expr_for_go_type(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    expected_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !matches!(&expr.kind, HirExpressionKind::Conversion { target: HirConversionTarget::Type(ty), .. } if *ty == expected_ty)
        && ranged_list::write_checked(codegen, expr, expected_ty, None, false, writer)?
    {
        return Ok(());
    }
    if let Some(field) = types::half_bits_field(normalize_receiver_type(
        codegen.types.get(expected_ty),
        codegen.types,
    )) {
        if normalized_source_type(expr, codegen.types).and_then(types::half_bits_field)
            != Some(field)
        {
            return Err(types::unsupported_half_operation());
        }
        return generate_narrowed_use_expr(codegen, expr, writer);
    }
    // A literal or plain integer initializer lands in a ranged cell through
    // its range (the checker leaves a fitting literal unwrapped); an implicit
    // store node already carries the range.
    if !matches!(
        &expr.kind,
        HirExpressionKind::Conversion {
            implicit: Some(_),
            ..
        }
    ) && let Some((policy, width, range)) = exact_ranged::slot_range(codegen.types, expected_ty)
        && (exact::is_int_operand(codegen, expr) || exact::is_exact_root(codegen, expr))
    {
        return exact_ranged::generate_ranged_store(
            codegen,
            expr,
            expected_ty,
            policy,
            width,
            range,
            &exact::carrier_exit_site(),
            writer,
        );
    }
    if inf::try_generate_big_int_slot(codegen, expr, expected_ty, writer)? {
        return Ok(());
    }
    if exact::try_generate_exact_root_for_type(codegen, expr, expected_ty, writer)? {
        return Ok(());
    }
    if matches!(
        normalize_receiver_type(codegen.types.get(expected_ty), codegen.types),
        Type::Matrix(..)
    ) && crate::copy_value::register_class_store_copies(codegen, expr)
    {
        generate_expr(codegen, expr, writer)?;
        writer.write(".Duplicata()");
        return Ok(());
    }
    if matches!(codegen.types.get(expected_ty), Type::Option(_)) {
        return generate_option_target_expr(codegen, expr, expected_ty, writer);
    }
    match (&expr.kind, codegen.types.get(expected_ty)) {
        (HirExpressionKind::Path(def_id), _)
            if path_binding_stores_option(codegen, *def_id)
                && !types::is_genus_pointer(codegen, expected_ty) =>
        {
            // Null-check narrowing: a binding whose storage is Option-shaped
            // but whose HIR type is its non-null core must be dereferenced
            // when it flows into a non-option Go target — the refinement
            // narrowed the HIR type, not the pointer storage.
            writer.write("*");
            generate_expr(codegen, expr, writer)
        }
        (_, Type::Primitive(Primitive::Float))
            if matches!(
                expr.ty
                    .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
                Some(Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _))
            ) =>
        {
            writer.write("float64(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
            Ok(())
        }
        // D11.1: a `saturatus<W>` binding fixes its Go carrier explicitly so a
        // literal initializer (`level := 200`) does not default to `int`.
        (_, Type::SaturatingWord(_) | Type::ModularWord(_)) => {
            writer.write(&types::type_to_go(codegen, expected_ty)?);
            writer.write("(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
            Ok(())
        }
        (
            _,
            Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. },
        ) if !explicit_sized_numeric_target_matches(expr, expected_ty, codegen)
            && expr.ty.is_some_and(|ty| {
                is_numeric_type(normalize_receiver_type(
                    codegen.types.get(ty),
                    codegen.types,
                ))
            }) =>
        {
            writer.write(&types::type_to_go(codegen, expected_ty)?);
            writer.write("(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
            Ok(())
        }
        // An integer whose value fits plain `int` but whose Go carrier differs
        // flows into a plain `int` slot through an explicit conversion: the
        // transitional `Int == Signed == i64` equality makes the worded signed
        // type (`int64`) equal, and a bounded width (`trapping<u8>` parameter,
        // an `i32` result) widens losslessly, but `uint8`/`int64` do not
        // convert implicitly, so the use site coerces instead of assuming one
        // carrier.
        (_, Type::Primitive(Primitive::Int))
            if !plain_int_target_matches(expr, codegen)
                && expr_carries_int_fitting_go_int(codegen, expr) =>
        {
            writer.write("int(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
            Ok(())
        }
        (HirExpressionKind::Binary(op, lhs, rhs), Type::Primitive(Primitive::Float))
            if matches!(
                op,
                radix_hir::HirBinOp::Add
                    | radix_hir::HirBinOp::Sub
                    | radix_hir::HirBinOp::Mul
                    | radix_hir::HirBinOp::Div
            ) =>
        {
            generate_binary_expr_for_go_type(codegen, expected_ty, *op, lhs, rhs, writer)
        }
        _ => {
            if generate_collection_target_expr(codegen, expr, expected_ty, writer)? {
                Ok(())
            } else {
                generate_expr(codegen, expr, writer)
            }
        }
    }
}

fn generate_collection_target_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    expected_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match (&expr.kind, codegen.types.get(expected_ty)) {
        (HirExpressionKind::Array(elements), Type::Array(elem_ty)) => {
            generate_typed_array_expr(codegen, *elem_ty, None, elements, writer)?;
            Ok(true)
        }
        (HirExpressionKind::Array(elements), Type::BoundedArray { element, capacity }) => {
            let bound = collection::literal_list_capacity(codegen, *capacity)?;
            generate_typed_array_expr(codegen, *element, Some(bound), elements, writer)?;
            Ok(true)
        }
        (
            HirExpressionKind::Literal(HirLiteral::JsonValue(value)),
            Type::Map(_, _) | Type::Array(_),
        ) => {
            generate_json_valor_for_go_type(codegen, value, expected_ty, writer)?;
            Ok(true)
        }
        (
            HirExpressionKind::Ascribe {
                entries: Some(entries),
                ..
            },
            Type::Map(key_ty, value_ty),
        ) => {
            generate_map_literal(codegen, *key_ty, *value_ty, Some(entries), writer)?;
            Ok(true)
        }
        // A generic genus literal whose type arguments stayed unresolved
        // (`Node { value = v }` as an argument) is built at the instantiation
        // the receiving slot expects, not at `any`.
        (
            HirExpressionKind::Ascribe {
                source,
                target,
                entries: Some(entries),
                ..
            },
            Type::Applied(_, _),
        ) if expected_instantiates_literal(codegen, *target, expected_ty) => {
            generate_verte_expr(codegen, source, expected_ty, Some(entries), writer)?;
            Ok(true)
        }
        (HirExpressionKind::Block(block), _) => {
            generate_block_expr_for_go_type(codegen, block, expected_ty, writer)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn generate_option_target_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    expected_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Type::Option(inner) = codegen.types.get(expected_ty) else {
        return Ok(());
    };
    // Go materializes futures synchronously: an await initializer's expression
    // already produces its awaited payload. When that payload is itself an
    // optional, it is the destination's pointer carrier, so wrapping it again
    // would emit `**T`.
    if expr.ty.is_some_and(|ty| match codegen.types.get(ty) {
        Type::Promise(awaited) | Type::PromiseFailable(awaited, _) => matches!(
            normalize_receiver_type(codegen.types.get(*awaited), codegen.types),
            Type::Option(_)
        ),
        _ => false,
    }) {
        return generate_expr(codegen, expr, writer);
    }
    match &expr.kind {
        // A shared list carrier or promoted forwarding call already carries
        // `*[]T`; keep the pointer instead of copying its slice header.
        HirExpressionKind::Path(def_id) if codegen.is_shared_list(*def_id) => {
            writer.write(codegen.resolve_def(*def_id));
            Ok(())
        }
        HirExpressionKind::Call(callee, type_args, args, None)
            if matches!(
                &callee.kind,
                HirExpressionKind::Path(def_id) if codegen.is_shared_list_return_fn(*def_id)
            ) =>
        {
            generate_call_expr(codegen, callee, type_args, args, expr.id, writer)
        }
        // An optional genus is the genus pointer itself: no extra layer, so the
        // generic wrapper below passes the value through.
        HirExpressionKind::Path(def_id)
            if !path_binding_stores_option(codegen, *def_id)
                && !types::is_genus_pointer(codegen, *inner) =>
        {
            let inner_go_ty = types::type_to_go(codegen, *inner)?;
            writer.write("func() *");
            writer.write(&inner_go_ty);
            writer.write(" { var v ");
            writer.write(&inner_go_ty);
            writer.write(" = ");
            generate_expr(codegen, expr, writer)?;
            writer.write("; return &v }()");
            Ok(())
        }
        HirExpressionKind::Ascribe {
            target,
            entries: Some(entries),
            ..
        } => generate_option_wrapped_verte_expr(codegen, *target, entries, *inner, writer),
        _ => generate_option_wrapped_expr(codegen, expr, *inner, writer),
    }
}

/// Whether `expected` is an instantiation of the generic genus a literal of
/// type `target` builds, where the literal's own type arguments are unresolved
/// (the bare generic genus, or an application holding an inference variable).
fn expected_instantiates_literal(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    expected: radix_types::TypeId,
) -> bool {
    let Type::Applied(expected_base, _) =
        normalize_receiver_type(codegen.types.get(expected), codegen.types)
    else {
        return false;
    };
    let unresolved = |id: &radix_types::AppliedArg| {
        matches!(id, radix_types::AppliedArg::Type(id)
            if matches!(codegen.types.get(*id), Type::Infer(_) | Type::Error))
    };
    match normalize_receiver_type(codegen.types.get(target), codegen.types) {
        Type::Struct(def) => {
            codegen.is_generic_struct(*def)
                && matches!(
                    codegen.types.get(*expected_base),
                    Type::Struct(base) if base == def
                )
        }
        Type::Applied(target_base, target_args) => {
            target_base == expected_base && target_args.iter().any(unresolved)
        }
        _ => false,
    }
}

fn explicit_sized_numeric_target_matches(
    expr: &HirExpression,
    expected_ty: radix_types::TypeId,
    codegen: &GoCodegen<'_>,
) -> bool {
    let Some(expected) = sized_numeric_shape(expected_ty, codegen) else {
        return false;
    };
    let target = match &expr.kind {
        HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target),
            ..
        }
        | HirExpressionKind::Ascribe { target, .. } => *target,
        _ => return false,
    };
    sized_numeric_shape(target, codegen) == Some(expected)
}

fn sized_numeric_shape(
    ty: radix_types::TypeId,
    codegen: &GoCodegen<'_>,
) -> Option<(Primitive, radix_types::NumericWidth)> {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::SizedNumeric(prim @ (Primitive::Int | Primitive::Float), width) => {
            Some((*prim, *width))
        }
        _ => None,
    }
}

/// Whether `expr` is already spelled at the plain `int` carrier (`int(..)`, an
/// ascription/conversion whose target carrier matches), so the plain-`int`
/// coercion skips a redundant wrapper.
fn plain_int_target_matches(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    let target = match &expr.kind {
        HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target),
            ..
        }
        | HirExpressionKind::Ascribe { target, .. } => *target,
        _ => return false,
    };
    matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::Primitive(Primitive::Int)
    )
}

/// Whether a bounded integer width widens losslessly into Go `int` (its whole
/// range stays inside `i64`): `i8`–`i64`, `u8`–`u32` and the bit widths below
/// 64; never `u64`, decimal or float widths.
fn width_fits_go_int(width: radix_types::NumericWidth) -> bool {
    width
        .integer_range()
        .is_some_and(|(lo, hi)| lo >= i128::from(i64::MIN) && hi <= i128::from(i64::MAX))
}

/// Whether `expr`'s own Go carrier differs from plain `int` while its whole
/// value range fits one exactly, so the use site coerces instead of assuming
/// a carrier: the transitional `Int == Signed == i64` equality makes the
/// worded signed type (`int64`) equal, and a bounded width (`trapping<u8>`
/// parameter, an `i32` result) widens losslessly into Go `int`. A join types
/// the read of a bounded-width binding at plain `int`, so a `Path` falls back
/// to its binding's declared storage width. Decimal (`d64`), `u64` (its range
/// exceeds Go `int`), unsigned and `inf` shapes are different types and never
/// coerce here.
fn expr_carries_int_fitting_go_int(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Primitive(Primitive::Signed)) => true,
        Some(Type::SizedNumeric(Primitive::Int, width)) => width_fits_go_int(*width),
        // A ranged cell reads as its width carrier.
        Some(Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. }) => {
            width_fits_go_int(*width)
        }
        // A join types the read of a bounded-width binding at plain `int`
        // while its Go storage keeps the width (`p_given uint8`): coerce from
        // the declared binding type, not the joined use-site type.
        Some(Type::Primitive(Primitive::Int)) => match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                codegen.binding_type(*def_id).is_some_and(|storage| {
                    match normalize_receiver_type(codegen.types.get(storage), codegen.types) {
                        Type::SizedNumeric(Primitive::Int, width) => width_fits_go_int(*width),
                        // A ranged cell's storage is its width carrier.
                        Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } => {
                            width_fits_go_int(*width)
                        }
                        _ => false,
                    }
                })
            }
            _ => false,
        },
        _ => false,
    }
}

fn is_numeric_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Int | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    )
}

fn generate_option_wrapped_verte_expr(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    entries: &[radix_hir::HirObjectField],
    inner_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A genus is already the nilable `*T`: an optional genus is the built
    // pointer itself, with no box around it.
    if types::is_genus_pointer(codegen, inner_ty) {
        return generate_verte_expr(
            codegen,
            &synthetic_empty_tuple_expr(),
            target,
            Some(entries),
            writer,
        );
    }
    let inner_go_ty = types::type_to_go(codegen, inner_ty)?;
    writer.write("func() *");
    writer.write(&inner_go_ty);
    writer.write(" { v := ");
    generate_verte_expr(
        codegen,
        &synthetic_empty_tuple_expr(),
        target,
        Some(entries),
        writer,
    )?;
    writer.write("; return &v }()");
    Ok(())
}

fn synthetic_empty_tuple_expr() -> HirExpression {
    HirExpression {
        id: radix_hir::HirId(0),
        kind: HirExpressionKind::Tuple(Vec::new(), None),
        ty: None,
        span: radix_lexer::Span::new(0, 0),
    }
}

pub(super) fn path_binding_stores_option(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
) -> bool {
    codegen.binding_stores_option(def_id)
        || codegen.binding_type(def_id).is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Option(_)
            )
        })
}

/// Emit an expression used as a method-call receiver, field object, or index
/// object. Null-check narrowing refines a binding's HIR type to its
/// non-null core `T` without changing the Go storage (`*T`), so a narrowed
/// binding used as a receiver/object must be dereferenced before the
/// member/index access. Fires only for a `Path` binding whose storage is
/// Option-shaped and whose use-site type is non-option — the narrowed-use
/// mismatch is the only reachable case (typecheck rejects nullable receivers
/// outside a narrowed block). The deref is parenthesized so the following
/// `.member` binds to the dereferenced value (`(*p).Nomen`, not `*(p.Nomen)`);
/// Go pointer derefs are addressable, so in-place mutations work unchanged.
pub(crate) fn generate_narrowed_use_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(temp) = codegen.hoisted_failable_call(expr) {
        writer.write(&temp);
        return Ok(());
    }
    // `object!.method(..)`: the receiver is the asserted payload. Go has no
    // assertion operator; the dereference is guarded so a nil payload aborts
    // with the shared `unwrap of none` wording, not a native Go panic.
    if let HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value) = &expr.kind {
        let stores_option = object.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Option(_)
            ) && !types::is_genus_pointer(codegen, ty)
        });
        if stores_option {
            option::write_guarded_optional_deref(codegen, object, writer)?;
            return Ok(());
        }
        return generate_narrowed_use_expr(codegen, object, writer);
    }
    if narrowed_use_requires_unwrap(codegen, expr) {
        writer.write("(*");
        generate_expr(codegen, expr, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_expr(codegen, expr, writer)
}

/// A checked union member stored in an `any` local, rather than a typed local.
pub(crate) fn narrowed_union_path_type(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> Option<radix_types::TypeId> {
    let HirExpressionKind::Path(def_id) = expr.kind else {
        return None;
    };
    if codegen.is_shared_list(def_id)
        || codegen.is_error_text_binding(def_id)
        || codegen.error_nominal_binding_ty(def_id).is_some()
    {
        return None;
    }
    let storage = codegen.binding_type(def_id)?;
    let value_ty = expr.ty?;
    if matches!(normalize_receiver_type(codegen.types.get(storage), codegen.types), Type::Union(members) if members.iter().any(|member| codegen.types.equals(*member, value_ty)))
        && !matches!(
            normalize_receiver_type(codegen.types.get(value_ty), codegen.types),
            Type::Primitive(
                Primitive::None | Primitive::Value | Primitive::Unknown | Primitive::Never
            )
        )
    {
        Some(value_ty)
    } else {
        None
    }
}

/// A member inside a union slot cannot be assigned through a Go assertion.
pub(crate) fn reject_narrowed_union_subplace(
    codegen: &GoCodegen<'_>,
    target: &HirExpression,
) -> Result<(), CodegenError> {
    let object = match &target.kind {
        HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => object,
        _ => return Ok(()),
    };
    if narrowed_union_path_type(codegen, object).is_some() {
        return Err(CodegenError::not_yet(
            "mutation through a narrowed Go union member",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_narrowed_union_mutation_unsupported",
            )],
        ));
    }
    reject_narrowed_union_subplace(codegen, object)
}

/// A mutating method call on a narrowed union subject. The Go storage is the
/// `any` slot, so the checked member is a type assertion: a pointer-receiver
/// write (`Reple`, in-place sort/reverse, `append` rebinding) has no
/// addressable place. Refuse with the identity [`reject_narrowed_union_subplace`]
/// uses for a member write.
pub(crate) fn reject_narrowed_union_receiver_mutation(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    if narrowed_union_path_type(codegen, receiver).is_some() {
        return Err(CodegenError::not_yet(
            "mutation through a narrowed Go union member",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_narrowed_union_mutation_unsupported",
            )],
        ));
    }
    Ok(())
}

/// True when `expr` is a `Path` binding whose Go storage is Option-shaped
/// (`*T`) and whose use site is still the optional (not narrowed): a value
/// position must read the payload behind a nil guard — the runner matches
/// literal arms against the payload and never matches one on null.
pub(super) fn optional_subject_needs_guard(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return false;
    };
    if codegen.is_deref_path(*def_id) {
        return false;
    }
    let use_site_is_option = expr.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Option(_)
        )
    });
    use_site_is_option && path_binding_stores_option(codegen, *def_id)
}

/// True when `expr` is a `Path` binding whose Go storage is Option-shaped
/// (`*T`) but whose use-site HIR type is its non-null core — the codegen
/// signature of a null-check-narrowed use.
pub(super) fn narrowed_use_requires_unwrap(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return false;
    };
    if codegen.is_deref_path(*def_id) {
        return false;
    }
    // A genus is the same `*T` narrowed or not: there is nothing to unwrap.
    let use_site_is_non_option = expr.ty.is_some_and(|ty| {
        !matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Option(_)
        ) && !types::is_genus_pointer(codegen, ty)
    });
    use_site_is_non_option && path_binding_stores_option(codegen, *def_id)
}

/// Whether `ty` is a genus (or pactum) value, bare or instantiated.
pub(crate) fn is_genus_value_type(ty: &Type, types: &TypeTable) -> bool {
    match ty {
        Type::Struct(_) | Type::Interface(_) => true,
        // An instantiated generic genus (`Box<int>`) is a genus value too.
        Type::Applied(base, _) => matches!(
            normalize_receiver_type(types.get(*base), types),
            Type::Struct(_) | Type::Interface(_)
        ),
        _ => false,
    }
}

pub(crate) fn normalize_receiver_type<'a>(ty: &'a Type, types: &'a TypeTable) -> &'a Type {
    byte_list_view(strip_display_wrappers(ty, types), types)
}

/// The scalar door a target-native value uses to land in `target`: the helper
/// name and the Go type the helper returns (a sized target converts from the
/// f64 or i64 door at its store). Decimal-width slots keep their own D5
/// rescale route; `None` leaves every non-scalar target to its own arm.
pub(crate) fn target_scalar_door(
    types: &TypeTable,
    target: TypeId,
) -> Option<(&'static str, &'static str)> {
    match normalize_receiver_type(types.get(target), types) {
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            Some(("faberDoorFloat64", "float64"))
        }
        Type::Primitive(Primitive::Int) => Some(("faberDoorInt", "int64")),
        Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => {
            Some(("faberDoorInt", "int64"))
        }
        Type::Primitive(Primitive::String) => Some(("faberDoorString", "string")),
        Type::Primitive(Primitive::Bool) => Some(("faberDoorBool", "bool")),
        _ => None,
    }
}

/// The scalar door one element of a target-native `list<T>` takes: the bare
/// scalar families whose Go carrier the door returns directly. A sized
/// numeric carries a width constraint the door cannot enforce, and an
/// aggregate has no door at all, so those families stay fail-closed, as the
/// TypeScript target's element coercion does.
pub(crate) fn target_list_element_door(
    types: &TypeTable,
    element: TypeId,
) -> Option<(&'static str, &'static str)> {
    match normalize_receiver_type(types.get(element), types) {
        Type::Primitive(Primitive::Float) => Some(("faberDoorFloat64", "float64")),
        Type::Primitive(Primitive::Int) => Some(("faberDoorInt", "int")),
        Type::Primitive(Primitive::String) => Some(("faberDoorString", "string")),
        Type::Primitive(Primitive::Bool) => Some(("faberDoorBool", "bool")),
        _ => None,
    }
}

/// Strip transparent receiver wrappers without folding `list<b8>` into its
/// bytes compatibility view. Element-sensitive list operations must retain
/// their declared element type (including aliases) when selecting a Go type.
pub(crate) fn declared_receiver_type<'a>(ty: &'a Type, types: &'a TypeTable) -> &'a Type {
    strip_display_wrappers(ty, types)
}

/// The type of a display: references and aliases stripped and float cells read
/// as their bare float, but `list<b8>` stays a list of bits, so it prints
/// element by element in hex like every `list<bN>`, not as a byte string.
pub(crate) fn display_receiver_type<'a>(ty: &'a Type, types: &'a TypeTable) -> &'a Type {
    strip_display_wrappers(ty, types)
}

fn strip_display_wrappers<'a>(mut ty: &'a Type, types: &'a TypeTable) -> &'a Type {
    loop {
        match ty {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = types.get(*inner),
            // N7e: a float cell is the bare float of its width in every
            // type-driven lookup; only the store node tells them apart.
            Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => {
                return bare_float_type(*width);
            }
            _ => return ty,
        }
    }
}

/// `ty`, with `list<b8>` read as the byte list the retired `bytes` word
/// named (need 6a13d711); every other type is returned as is.
pub(crate) fn byte_list_view<'a>(ty: &'a Type, types: &TypeTable) -> &'a Type {
    match ty {
        Type::Array(element) if matches!(types.get(*element), Type::Bits(BitsWidth::B8)) => {
            &OCTETI_LIST
        }
        other => other,
    }
}

/// The byte-list view of `list<b8>` in type-driven lookups.
pub(crate) static OCTETI_LIST: Type = Type::Primitive(Primitive::Bytes);

/// Whether `ty` names the byte stream the retired `bytes` word carried:
/// the primitive, its bounded carrier `bytes<N>`, or the byte-list
/// successor `list<b8>` / bounded form (need 6a13d711). Conversio rows read
/// all of these the same way; method dispatch keeps the list rows for the
/// list forms ([`declared_receiver_type`]), so this test belongs at
/// conversion sites only.
pub(crate) fn is_byte_stream_type(ty: &Type, types: &TypeTable) -> bool {
    match ty {
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
        Type::Array(element) | Type::BoundedArray { element, .. } => {
            matches!(
                strip_display_wrappers(types.get(*element), types),
                Type::Bits(BitsWidth::B8)
            )
        }
        _ => false,
    }
}

/// The bare float type of `width`, which a float cell reads as.
fn bare_float_type(width: radix_types::NumericWidth) -> &'static Type {
    use radix_types::NumericWidth;
    static F16: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F16);
    static BF16: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::BF16);
    static F32: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F32);
    static F64: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F64);
    match width {
        NumericWidth::F16 => &F16,
        NumericWidth::BF16 => &BF16,
        NumericWidth::F32 => &F32,
        _ => &F64,
    }
}

pub(super) fn expr_return_type(
    expr: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> Result<String, CodegenError> {
    match expr.ty {
        Some(ty) => {
            let ty = types::type_to_go(codegen, ty)?;
            if ty.is_empty() {
                Ok("any".to_owned())
            } else {
                Ok(ty)
            }
        }
        None => Ok("any".to_owned()),
    }
}

/// Copy of `crate::semantic::shape::i64s_from_literal_index` so the leaf crate
/// does not depend on monolith internals.
fn i64s_from_literal_index(
    index_id: radix_types::IndexId,
    codegen: &GoCodegen<'_>,
) -> Option<Vec<i64>> {
    match codegen.types.get_index(index_id) {
        radix_types::IndexExpr::Literal(_)
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Scale { .. }
        | radix_types::IndexExpr::Add { .. }
        | radix_types::IndexExpr::Subtract { .. }
        | radix_types::IndexExpr::Divide { .. } => Some(vec![
            i64::try_from(radix_types::evaluate_index_dimension(index_id, codegen.types).ok()??)
                .ok()?,
        ]),
        radix_types::IndexExpr::Tuple(dims) => {
            let mut out = Vec::with_capacity(dims.len());
            for dim in dims {
                out.push(
                    i64::try_from(
                        radix_types::evaluate_index_dimension(*dim, codegen.types).ok()??,
                    )
                    .ok()?,
                );
            }
            Some(out)
        }
        radix_types::IndexExpr::Param(_)
        | radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::LengthRange { .. }
        | radix_types::IndexExpr::Infer(_)
        | radix_types::IndexExpr::Unspecified => None,
    }
}

#[cfg(test)]
#[path = "copy_into_emit_test.rs"]
mod copy_into_emit_test;

#[cfg(test)]
#[path = "exact_test.rs"]
mod exact_test;

#[cfg(test)]
#[path = "policy_float_test.rs"]
mod policy_float_test;

#[cfg(test)]
#[path = "inf_test.rs"]
mod inf_test;

#[cfg(test)]
#[path = "value_integer_tag_test.rs"]
mod value_integer_tag_test;

#[cfg(test)]
#[path = "nil_test_form_test.rs"]
mod nil_test_form_test;

#[cfg(test)]
#[path = "decimal_method_test.rs"]
mod decimal_method_test;

#[cfg(test)]
#[path = "structural_equality_test.rs"]
mod structural_equality_test;

#[cfg(test)]
#[path = "tensor_math_emit_test.rs"]
mod tensor_math_emit_test;

/// The `(receiver, method, args)` of a `call ⊥ default` body that is exactly one
/// tensor `accipe` method call, the only failable call Go emits a default for.
/// The failable call a `⊥` default wraps: the tail of a trap body with no
/// statements, when it is a plain call whose function has a `⇥` channel.
fn call_default_call<'a>(
    codegen: &GoCodegen<'_>,
    body: &'a radix_hir::HirBlock,
) -> Option<&'a HirExpression> {
    if !body.statements.is_empty() {
        return None;
    }
    let mut tail = body.expr.as_deref()?;
    if let HirExpressionKind::Block(inner) = &tail.kind
        && inner.statements.is_empty()
    {
        tail = inner.expr.as_deref()?;
    }
    (matches!(
        tail.kind,
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
    ) && crate::stmt::is_failable_call_expr(codegen, tail))
    .then_some(tail)
}

fn tensor_call_default_parts<'a>(
    codegen: &GoCodegen<'_>,
    body: &'a radix_hir::HirBlock,
) -> Option<(
    &'a HirExpression,
    radix_lexer::Symbol,
    &'a [radix_hir::HirCallArg],
)> {
    if !body.statements.is_empty() {
        return None;
    }
    let mut tail = body.expr.as_deref()?;
    if let HirExpressionKind::Block(inner) = &tail.kind
        && inner.statements.is_empty()
    {
        tail = inner.expr.as_deref()?;
    }
    let HirExpressionKind::MethodCall(receiver, method, _, args, None) = &tail.kind else {
        return None;
    };
    ((call::method_intrinsic(codegen.resolve_symbol(*method))
        == Some(radix_intrinsics::IntrinsicId::Get)
        && crate::stmt::is_failable_tensor_method_call(codegen, receiver, *method))
        || crate::stmt::is_failable_at_read_call(codegen, receiver, *method))
    .then_some((&**receiver, *method, args.as_slice()))
}
