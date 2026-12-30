//! HIR → Rust instans and value scalar conversion emission.
//!
//! Owns `instans ↔ instans` precision adjustment, `valor ↦ instans`,
//! `textus ↦ instans`, and scalar `valor ↦ T` extraction for primitives and
//! sized numerics.

use super::{
    CodegenError, ExprEmitter, HirExpression, Primitive, Type, TypeId,
    begin_handled_conversion_match, generate_from_value_extract, helper, runtime_instant_precision,
    write_option_conversion_outcome,
};
use crate::expr::big_integer_int::write_ref;
use crate::type_shape::type_from_id;
use radix_codegen_shared::runtime_api::INF_NARROW;
use radix_types::NumericWidth;

/// The runner's failure text for an epoch count outside `i64`.
const EPOCH_OUT_OF_RANGE: &str = "integer to instant conversion out of range";

fn is_instant_target(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
    )
}

/// An integer epoch count: `numerus` or a sized integer (not a decimal, whose
/// scale makes it a fractional quantity rather than an epoch count).
fn is_epoch_integer_source(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Int) => true,
        Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
        _ => false,
    }
}

/// Whether `target_ty` carries opaque bytes: the `octeti` primitive or the
/// `list<b8>` shape `bytes` lowers to since ruling d477c76d.
fn is_bytes_target(target_ty: &Type, emitter: &ExprEmitter<'_, '_>) -> bool {
    if matches!(target_ty, Type::Primitive(Primitive::Bytes)) {
        return true;
    }
    matches!(
        target_ty,
        Type::Array(elem)
            if matches!(
                type_from_id(*elem, emitter.types),
                Type::Bits(radix_types::BitsWidth::B8)
            )
    )
}

fn is_instant_source(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Instant | Primitive::Value | Primitive::String)
            | Type::SizedInstant(_)
    )
}

/// Emit `instans ↔ instans` and `valor ↦ instans` lowerings.
pub(super) fn try_emit_instant_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    target_ty: &Type,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    if !is_instant_target(target_ty) {
        return Ok(false);
    }
    let epoch_integer = is_epoch_integer_source(source_ty);
    if !epoch_integer && !is_instant_source(source_ty) {
        return Ok(false);
    }

    let Some(precision) = runtime_instant_precision(target_ty) else {
        return Err(CodegenError {
            message: "instans target missing runtime precision".to_owned(),
            args: Vec::new(),
        });
    };

    // The integer counts epoch units of the target's own precision (seconds
    // for a bare `instans`).
    if epoch_integer {
        generate_epoch_integer_to_instant(emitter, source, source_ty, precision, recovery)?;
        return Ok(true);
    }

    if matches!(source_ty, Type::Primitive(Primitive::Value)) {
        generate_value_to_instant(emitter, source, precision, recovery)?;
        return Ok(true);
    }

    if matches!(source_ty, Type::Primitive(Primitive::String)) {
        generate_text_to_instant(emitter, source, precision, recovery)?;
        return Ok(true);
    }

    generate_instant_with_precision(emitter, source, precision)?;
    Ok(true)
}

/// `numerus ↦ instans`. A source that fits `i64` is infallible. A `u64` above
/// `i64::MAX` and an `inf` outside `i64` are the one failure, recoverable with
/// `⊥` and carrying the runner's message; a wrapping `as i64` would land on a
/// negative instant, and a `faber::Magnus` has no `as` cast at all.
fn generate_epoch_integer_to_instant(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    precision: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let wide = match source_ty {
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64) => Some(false),
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => Some(true),
        _ => None,
    };
    let Some(unbounded) = wide else {
        emitter.writer.write("faber::Instans::from_epoch_integer((");
        emitter.expr(source)?;
        emitter.writer.write(") as i64, ");
        emitter.writer.write(precision);
        emitter.writer.write(")");
        return Ok(());
    };
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    if unbounded {
        emitter
            .writer
            .write(&format!("{}::<i64>(", helper(&INF_NARROW)?));
        write_ref(emitter, source)?;
        emitter.writer.write(")");
    } else {
        emitter.writer.write("i64::try_from(");
        emitter.expr(source)?;
        emitter.writer.write(").ok()");
    }
    emitter
        .writer
        .write(".map(|__epoch| faber::Instans::from_epoch_integer(__epoch, ");
    emitter.writer.write(precision);
    emitter.writer.write("))");
    write_option_conversion_outcome(emitter, mark, recovery, EPOCH_OUT_OF_RANGE)
}

fn generate_instant_with_precision(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    precision: &str,
) -> Result<(), CodegenError> {
    emitter.expr(source)?;
    emitter.writer.write(".ad_praecisionem(");
    emitter.writer.write(precision);
    emitter.writer.write(")");
    Ok(())
}

fn generate_value_to_instant(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    precision: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("faber::Instans::try_from_valor(");
    emitter.generate_narrowed_ref(source)?;
    emitter.writer.write(", ");
    emitter.writer.write(precision);
    emitter.writer.write(")");
    write_option_conversion_outcome(
        emitter,
        mark,
        recovery,
        "value to instant conversion failed",
    )
}

fn generate_text_to_instant(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    precision: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter
        .writer
        .write("faber::Instans::try_from_valor(&faber::Valor::Instans(");
    if matches!(
        source.kind,
        radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::String(_))
    ) {
        emitter.writer.write("String::from(");
        emitter.expr(source)?;
        emitter.writer.write(")");
    } else {
        emitter.writer.write("(");
        emitter.expr(source)?;
        emitter.writer.write(").clone()");
    }
    emitter.writer.write("), ");
    emitter.writer.write(precision);
    emitter.writer.write(")");
    write_option_conversion_outcome(emitter, mark, recovery, "text to instant conversion failed")
}

/// Emit scalar `valor ↦ T` lowerings backed by `faber::FromValor`.
pub(super) fn try_emit_value_scalar_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    _target: TypeId,
    target_ty: &Type,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    if !matches!(source_ty, Type::Primitive(Primitive::Value)) {
        return Ok(false);
    }

    if let Type::SizedNumeric(Primitive::Int, width) = target_ty {
        generate_checked_sized_number_from_value(emitter, source, width.rust_type(), recovery)?;
        return Ok(true);
    }

    if is_bytes_target(target_ty, emitter) {
        generate_value_to_bytes(emitter, source, recovery)?;
        return Ok(true);
    }

    let Some((extract_ty, expect_message, cast_suffix)) = value_scalar_extract_plan(target_ty)
    else {
        return Ok(false);
    };

    generate_from_value_extract(
        emitter,
        source,
        extract_ty,
        expect_message,
        recovery,
        cast_suffix.as_deref(),
    )?;
    Ok(true)
}

/// `valor ↦ octeti` extracts opaque host bytes or authored boxed byte lists.
///
/// The generic `FromValor for Vec<u8>` atomically checks numeric list items;
/// the explicit bytes arm also accepts the native HTTP body carrier.
fn generate_value_to_bytes(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter.writer.write("(match ");
    emitter.generate_narrowed_ref(source)?;
    emitter
        .writer
        .write(" { faber::Valor::Octeti(__bytes) => Some(__bytes.clone()), __value => <Vec<u8> as faber::FromValor>::from_valor(__value) })");
    write_option_conversion_outcome(
        emitter,
        mark,
        recovery,
        "value to list<b8> conversion failed",
    )
}

fn generate_checked_sized_number_from_value(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target_rust: &str,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
    let mark = begin_handled_conversion_match(emitter, recovery);
    emitter
        .writer
        .write("<i64 as faber::FromValor>::from_valor(");
    emitter.generate_narrowed_ref(source)?;
    emitter.writer.write(").and_then(|__v| ");
    emitter.writer.write(target_rust);
    emitter.writer.write("::try_from(__v).ok())");
    write_option_conversion_outcome(
        emitter,
        mark,
        recovery,
        "value to integer conversion failed",
    )
}

fn value_scalar_extract_plan(
    target_ty: &Type,
) -> Option<(&'static str, &'static str, Option<String>)> {
    match target_ty {
        Type::Primitive(Primitive::None) => Some(("()", "value to none conversion failed", None)),
        Type::Primitive(Primitive::Bool) => Some(("bool", "value to bool conversion failed", None)),
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Some(("i64", "value to integer conversion failed", None))
        }
        Type::Primitive(Primitive::Unsigned) => {
            Some(("u64", "value to integer conversion failed", None))
        }
        Type::Primitive(Primitive::Float) => {
            Some(("f64", "value to float conversion failed", None))
        }
        Type::Primitive(Primitive::String) => {
            Some(("String", "value to text conversion failed", None))
        }
        Type::Primitive(Primitive::Ascii) => {
            Some(("faber::Ascii", "value to ascii conversion failed", None))
        }
        Type::SizedNumeric(Primitive::Float, width) => {
            let target_rust = width.rust_type();
            Some((
                "f64",
                "value to float conversion failed",
                Some(format!(" as {target_rust}")),
            ))
        }
        _ => None,
    }
}
