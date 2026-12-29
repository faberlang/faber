//! `valor ↔ aggregate/genus` conversion lowering for the Rust backend.
//!
//! Scalar `valor ↦ T` lives in `convert.rs`. This module owns list/tabula/genus
//! extraction, genus boxing into `Valor::Tabula`, and `T ↦ valor` materialization.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
#![allow(clippy::match_same_arms)]
mod boxing;
mod extract;

pub(super) use boxing::generate_json_genus_to_value;
pub(super) use extract::{
    write_json_struct_extract_from_binding, write_value_struct_extract_from_binding,
};

use super::super::type_shape::{type_from_id, type_id_is_value};
use super::super::types::type_to_rust;
use super::conversion_outcome::ResultAbort;
use super::trap_wrap::{ReceiverMark, wrap_ok};
use super::{DefId, ExprEmitter, HirExpression, Primitive, RustCodegen, Type, TypeId, TypeTable};
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;

const VALUE_TO_LIST_FAILED: &str = "value to list conversion failed";
const VALUE_TO_TABULA_FAILED: &str = "value to map conversion failed";
const VALUE_TO_GENUS_FAILED: &str = "value to record conversion failed";

pub(super) fn try_emit_value_aggregate_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    target: TypeId,
    target_ty: &Type,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    if !matches!(source_ty, Type::Primitive(Primitive::Value)) {
        return Ok(false);
    }

    if matches!(target_ty, Type::Array(_) | Type::Map(_, _))
        && boxing::aggregate_holds_genus(target_ty, emitter)
        && !matches!(target_ty, Type::Map(key, _)
            if !matches!(type_from_id(*key, emitter.types), Type::Primitive(Primitive::String)))
    {
        let message = if matches!(target_ty, Type::Array(_)) {
            VALUE_TO_LIST_FAILED
        } else {
            VALUE_TO_TABULA_FAILED
        };
        extract::generate_value_to_aggregate(emitter, source, target, message, recovery)?;
        return Ok(true);
    }

    match target_ty {
        Type::Array(_) => {
            generate_from_value_call(emitter, source, target, VALUE_TO_LIST_FAILED, recovery)?;
            Ok(true)
        }
        Type::Map(key, _)
            if matches!(
                type_from_id(*key, emitter.types),
                Type::Primitive(Primitive::String)
            ) =>
        {
            generate_from_value_call(emitter, source, target, VALUE_TO_TABULA_FAILED, recovery)?;
            Ok(true)
        }
        // WHY: `FromValor` carries only text-keyed maps; falling through to the
        // generic cast emitted `v as HashMap<K, V>`, which does not compile.
        Type::Map(_, _) => Err(non_text_map_key_error()),
        Type::Struct(def_id) => {
            extract::generate_value_to_genus(emitter, source, *def_id, target, recovery)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Same message as the nested genus-field path in `extract.rs`; the issue arg
/// gives tests and tools the structured fact.
fn non_text_map_key_error() -> CodegenError {
    CodegenError::not_yet(
        "valor extraction only supports textus-keyed maps".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "rust_valor_map_key_unsupported",
        )],
    )
}

pub(super) fn try_emit_into_value_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    match source_ty {
        Type::Struct(def_id) => {
            boxing::generate_genus_to_value(emitter, source, *def_id)?;
            Ok(true)
        }
        Type::Array(_) | Type::Map(_, _) => {
            if boxing::aggregate_holds_genus(source_ty, emitter) {
                boxing::generate_aggregate_to_value(emitter, source, source_ty)?;
                return Ok(true);
            }
            generate_into_value_simple(emitter, source)?;
            Ok(true)
        }
        Type::Tensor(elem, _) => {
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            emitter.writer.write("faber::Valor::tensor_from_list(");
            let mark = ReceiverMark::here(emitter.writer);
            emitter.expr(source)?;
            super::conversion_outcome::begin_handled_conversion_match(emitter, recovery);
            emitter
                .writer
                .write(&crate::types::packed_planata(*elem, emitter.types));
            super::conversion_outcome::write_result_conversion_outcome_at(
                emitter,
                mark,
                recovery,
                crate::runtime_contract_tensor::ERR_TENSOR_EDGE_UNRESOLVED_READ,
                ResultAbort::OkStatic,
            )?;
            // A packed carrier's native word (`u8`/`i8`…`u64`/`i64`) has no
            // `Valor: From` impl; `valor` numeri are `i64`, and every carrier
            // fits it (the widest, `u64`, carries at most 63 bits).
            if crate::types::packed_tensor_element_width(*elem, emitter.types).is_some() {
                emitter
                    .writer
                    .write(".into_iter().map(|v| v as i64).collect::<Vec<i64>>()");
            }
            emitter.writer.write(")");
            Ok(true)
        }
        Type::Primitive(Primitive::Bytes) => {
            // Inline single-expression form: a `{ let __bytes = …; … }` block
            // would leak a second binding into declaration initializers (U7).
            emitter.writer.write("faber::Valor::from(");
            if super::postfix_receiver_needs_as_parens(emitter, source) {
                emitter.writer.write("(");
                emitter.expr_unwrapped(source)?;
                emitter.writer.write(")");
            } else {
                emitter.expr(source)?;
            }
            // Boxing reads each byte into a new value. Borrow the source so a
            // local remains usable after the conversion.
            emitter
                .writer
                .write(".iter().map(|&__b| __b as i64).collect::<Vec<i64>>())");
            Ok(true)
        }
        // `inf` boxes exactly: `Valor::Numerus` when it fits `i64`, else
        // `Valor::Magnus` (`From<Magnus> for Valor`).
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            emitter
                .writer
                .write("faber::Valor::from(faber::Magnus::clone(");
            super::big_integer_int::write_ref(emitter, source)?;
            emitter.writer.write("))");
            Ok(true)
        }
        Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U64) => {
            generate_into_value_simple(emitter, source)?;
            Ok(true)
        }
        Type::SizedNumeric(Primitive::Int, _) => {
            emitter.writer.write("faber::Valor::from(");
            let mark = ReceiverMark::here(emitter.writer);
            emitter.writer.write("i64::try_from(");
            emitter.expr(source)?;
            emitter.writer.write(")");
            wrap_ok(emitter.writer, mark, "integer to value conversion failed");
            emitter.writer.write(")");
            Ok(true)
        }
        Type::SizedNumeric(Primitive::Float, _) => {
            emitter.writer.write("faber::Valor::from((");
            emitter.expr(source)?;
            emitter.writer.write(") as f64)");
            Ok(true)
        }
        Type::Primitive(
            Primitive::None
            | Primitive::Bool
            | Primitive::Int
            | Primitive::Float
            | Primitive::String
            | Primitive::Ascii
            | Primitive::Instant,
        )
        | Type::SizedInstant(_) => {
            generate_into_value_simple(emitter, source)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(super) fn try_emit_dynamic_collection_element_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    target_ty: &Type,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    match (source_ty, target_ty) {
        (Type::Array(source_element), Type::Array(target_element))
            if type_id_is_value(*source_element, emitter.types)
                && is_numerus_type(*target_element, emitter.types)
                && !emitter.types.equals(*source_element, *target_element) =>
        {
            let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write("(");
            emitter.expr(source)?;
            emitter.writer.write(").iter().map(|__item| ");
            extract::write_dynamic_numerus_extract_option(emitter, *target_element, "__item")?;
            emitter.writer.write(").collect::<Option<Vec<_>>>()");
            write_from_value_outcome(emitter, mark, recovery, VALUE_TO_LIST_FAILED)?;
            Ok(true)
        }
        (Type::Map(source_key, source_value), Type::Map(target_key, target_value))
            if emitter.types.equals(*source_key, *target_key)
                && matches!(
                    type_from_id(*target_key, emitter.types),
                    Type::Primitive(Primitive::String)
                )
                && type_id_is_value(*source_value, emitter.types)
                && is_numerus_type(*target_value, emitter.types)
                && !emitter.types.equals(*source_value, *target_value) =>
        {
            let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write("(");
            emitter.generate_narrowed_use(source)?;
            emitter.writer.write(").iter().map(|(__key, __item)| ");
            extract::write_dynamic_numerus_extract_option(emitter, *target_value, "__item")?;
            emitter
                .writer
                .write(".map(|__value| (__key.clone(), __value))).collect::<Option<std::collections::HashMap<_, _>>>()");
            if emitter.codegen.uses_shared_collection_handles() {
                emitter
                    .writer
                    .write(".map(|__map| std::rc::Rc::new(std::cell::RefCell::new(__map)))");
            }
            write_from_value_outcome(emitter, mark, recovery, VALUE_TO_TABULA_FAILED)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The dynamic scalar `valor ↦ numerus` extraction route is strict and uses
/// `FromValor`; do not route unrelated dynamic element conversions through
/// the richer field-extraction rules used for genus values.
fn is_numerus_type(type_id: TypeId, types: &TypeTable) -> bool {
    matches!(
        type_from_id(type_id, types),
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
    )
}

/// Shared `from_valor` call site used by scalar and aggregate `valor ↦ T` arms.
pub(super) fn generate_from_value_extract(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    extract_ty: &str,
    expect_message: &str,
    recovery: Option<&HirExpression>,
    cast_suffix: Option<&str>,
) -> Result<(), CodegenError> {
    let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("<");
    emitter.writer.write(extract_ty);
    emitter.writer.write(" as faber::FromValor>::from_valor(");
    emitter.generate_narrowed_ref(source)?;
    emitter.writer.write(")");
    write_from_value_outcome(emitter, mark, recovery, expect_message)?;
    if let Some(cast) = cast_suffix {
        emitter.writer.write(cast);
    }
    Ok(())
}

fn generate_from_value_call(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    expect_message: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let rust_ty = type_to_rust(emitter.codegen, target, emitter.types);
    generate_from_value_extract(emitter, source, &rust_ty, expect_message, recovery, None)
}

pub(super) fn write_from_value_outcome(
    emitter: &mut ExprEmitter<'_, '_>,
    mark: ReceiverMark,
    recovery: Option<&HirExpression>,
    expect_message: &str,
) -> Result<(), CodegenError> {
    // A refusal discards the partially emitted expression.
    super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    super::conversion_outcome::write_option_conversion_outcome(
        emitter,
        mark,
        recovery,
        expect_message,
    )
}

/// Emit the source of a `T ↦ valor` boxing as an owned value that leaves the
/// source binding usable. Faber values have value semantics: a conversion
/// never consumes its source, so a path read that the plan marks as
/// duplicate-then-own gets `.clone()` (the same decision the other boxing
/// sites take). Without a plan row a bare local path clones, which is correct
/// for every owned carrier and a no-op cost for `Copy` ones.
pub(super) fn write_value_boxing_source(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    let planned = super::planned_clone_at(emitter.codegen, source.id)?;
    if write_bounded_text_for_value(emitter, source)? {
        return Ok(());
    }
    if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, source) {
        emitter.generate_narrowed_owned(source)?;
        return Ok(());
    }
    emitter.expr(source)?;
    let clones = match planned {
        Some(planned) => planned,
        None => {
            matches!(source.kind, super::HirExpressionKind::Path(_))
                && !source.ty.is_some_and(|ty| {
                    matches!(
                        type_from_id(ty, emitter.types),
                        Type::Primitive(
                            Primitive::None | Primitive::Bool | Primitive::Int | Primitive::Float
                        ) | Type::SizedNumeric(..)
                    )
                })
        }
    };
    if clones {
        emitter.writer.write(".clone()");
    }
    Ok(())
}

/// `Valor` accepts owned text, while bounded text has its own Rust carrier.
/// Widen only after constructing the bounded value so its capacity is checked.
pub(super) fn is_bounded_text_for_value(
    emitter: &ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> bool {
    let Some(mut ty) = super::source_expr_ty(emitter, source) else {
        return false;
    };
    loop {
        match emitter.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::BoundedString { .. } => return true,
            _ => return false,
        }
    }
}

pub(super) fn write_bounded_text_for_value(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<bool, CodegenError> {
    if !is_bounded_text_for_value(emitter, source) {
        return Ok(false);
    }
    emitter.writer.write("(");
    emitter.expr_unwrapped(source)?;
    // Some intrinsics return `String` even when the checked result is bounded.
    emitter.writer.write(").to_string()");
    Ok(true)
}

fn generate_into_value_simple(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    // Collections box through the runtime `From<Vec<T>>/From<BTreeMap<..>>`
    // blanket (element-wise `Into<Valor>`); the raw `as` cast the generic
    // target-typed path would produce is a non-primitive cast (E0605).
    emitter.writer.write("faber::Valor::from(");
    write_value_boxing_source(emitter, source)?;
    emitter.writer.write(")");
    Ok(())
}
