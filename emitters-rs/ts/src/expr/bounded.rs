//! Conversions into fixed-capacity buffers (`text<N>`, `ascii<N>`,
//! `bytes<N>`) for the TypeScript backend.
//!
//! A bounded buffer is the native carrier of its unbounded counterpart (a
//! `string`, or an array of bytes); its capacity is checked once, where a value
//! is stored into the cell. A value that does not fit is the conversion's
//! failure: the `⊥` default when one is given, else a throw.
//!
//! Three forms land here: the capacity-checked copy from text or bytes, the
//! zero-padded `n ↦ ascii<N> via hex|bin|oct` digit pack, and the fixed-width
//! `W ↦ bytes<N> via le|be` write.

use super::{
    EndianHint, dim_source, endian_dataview_getter, generate_expr, normalize_receiver_type,
};
use crate::module::TsCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirConversionTarget, HirExpression};
use radix_lexer::Symbol;
use radix_runtime_contract::trap::text::{ASCII_PACK_NEGATIVE_SOURCE, ASCII_PACK_WIDTH_OVERFLOW};
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId};

/// The conversion target with an inferred buffer capacity (`ascii<size _>`) read
/// from the expression's own resolved type; any other target is returned as is.
pub(super) fn resolved_target(
    codegen: &TsCodegen<'_>,
    target: &HirConversionTarget,
    result: Option<TypeId>,
) -> HirConversionTarget {
    let HirConversionTarget::Type(declared) = target;
    // A tensor target whose authored shape carries an inference hole takes the
    // resolved result shape when the expression's own type filled it. The
    // runner types the expression with the solved shape; only the authored
    // target keeps the hole, so the emitter reads the witness from `result`.
    if let Some(result_ty) = result
        && let Type::Tensor(declared_elem, declared_shape) = codegen.types.get(*declared)
        && super::shape_mentions_inference_hole(*declared_shape, codegen)
        && let Type::Tensor(result_elem, result_shape) = codegen.types.get(result_ty)
        && declared_elem == result_elem
        && !super::shape_mentions_inference_hole(*result_shape, codegen)
    {
        return HirConversionTarget::Type(result_ty);
    }
    let literal =
        |capacity: IndexId| matches!(codegen.types.get_index(capacity), IndexExpr::Literal(_));
    let capacity_of = |ty: TypeId| match codegen.types.get(codegen.types.peel_access_marker(ty).1) {
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity } => Some(*capacity),
        _ => None,
    };
    match (
        capacity_of(*declared),
        result.and_then(|ty| capacity_of(ty).map(|c| (ty, c))),
    ) {
        (Some(declared_capacity), Some((resolved, resolved_capacity)))
            if !literal(declared_capacity) && literal(resolved_capacity) =>
        {
            HirConversionTarget::Type(resolved)
        }
        _ => target.clone(),
    }
}

/// The failure of a bounded conversion: the `⊥` default, else a throw.
fn write_failure(
    codegen: &TsCodegen<'_>,
    recovery: Option<&HirExpression>,
    message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(fallback) = recovery {
        writer.write("return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write(";");
    } else {
        writer.write(&format!("throw __faberRaise(\"{message}\",70,false);"));
    }
    Ok(())
}

fn capacity_source(codegen: &TsCodegen<'_>, capacity: IndexId) -> Result<String, CodegenError> {
    dim_source(capacity, codegen, 0).ok_or_else(|| CodegenError {
        message: "a bounded buffer capacity must be a literal or a runtime extent on the ts target"
            .to_owned(),
        args: vec![DiagnosticArg::new(
            "issue",
            "ts_bounded_capacity_unresolved",
        )],
    })
}

/// The digit base a conversion's `via` names (`hex`, `bin`, `oct`).
fn radix_of(codegen: &TsCodegen<'_>, params: &[Symbol]) -> Option<u32> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "hex" => Some(16),
            "bin" => Some(2),
            "oct" => Some(8),
            _ => None,
        })
}

/// Emits `source ↦ <bounded buffer>` when `target` is one and the pair is a
/// capacity-checked copy, a digit pack or a scalar write; `false` (nothing
/// written) otherwise.
pub(super) fn try_generate(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &Type,
    params: &[Symbol],
    endian: Option<EndianHint>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let source_ty = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    match (source_ty, target) {
        (
            Some(
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _),
            ),
            Type::BoundedAscii { capacity },
        ) if radix_of(codegen, params).is_some() => {
            let radix = radix_of(codegen, params).unwrap_or(16);
            write_digit_pack(codegen, source, *capacity, radix, recovery, writer)?;
            Ok(true)
        }
        (
            Some(Type::SizedNumeric(Primitive::Int | Primitive::Float, width)),
            Type::BoundedBytes { .. },
        ) if endian.is_some() => {
            write_scalar_bytes(codegen, source, *width, endian, writer)?;
            Ok(true)
        }
        (Some(Type::Primitive(Primitive::String)), Type::BoundedString { capacity })
            if !matches!(codegen.types.get_index(*capacity), IndexExpr::Literal(1)) =>
        {
            write_checked_text(codegen, source, *capacity, true, recovery, writer)?;
            Ok(true)
        }
        (Some(Type::Primitive(Primitive::Ascii)), Type::BoundedAscii { capacity }) => {
            write_checked_text(codegen, source, *capacity, false, recovery, writer)?;
            Ok(true)
        }
        (
            Some(Type::Primitive(Primitive::Bytes) | Type::Array(_) | Type::BoundedArray { .. }),
            Type::BoundedBytes { capacity },
        ) => {
            write_checked_bytes(codegen, source, *capacity, recovery, writer)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// `text ↦ text<N>` and `ascii ↦ ascii<N>`: the value when it fits.
fn write_checked_text(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    capacity: IndexId,
    by_scalar: bool,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let capacity = capacity_source(codegen, capacity)?;
    let count = if by_scalar {
        "Array.from(v).length"
    } else {
        "v.length"
    };
    writer.write(&format!(
        "((v: string): string => {{ if ({count} > {capacity}) {{ "
    ));
    write_failure(
        codegen,
        recovery,
        if by_scalar {
            radix_runtime_contract::trap::text::TEXTUS_TO_BOUNDED_TEXTUS_FAILED
        } else {
            "ascii to bounded ascii conversion failed"
        },
        writer,
    )?;
    writer.write(" } return v; })(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `bytes ↦ octeti<N>`: a copy of the bytes when they fit.
fn write_checked_bytes(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    capacity: IndexId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let capacity = capacity_source(codegen, capacity)?;
    writer.write(&format!(
        "((v: number[]): number[] => {{ if (v.length > {capacity}) {{ "
    ));
    write_failure(
        codegen,
        recovery,
        radix_runtime_contract::trap::text::BYTES_TO_BOUNDED_FAILED,
        writer,
    )?;
    writer.write(" } return v.slice(); })(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `n ↦ ascii<N> via hex|bin|oct`: the digits, zero-padded to the capacity; a
/// negative value or one wider than the capacity fails.
fn write_digit_pack(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    capacity: IndexId,
    radix: u32,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let capacity = capacity_source(codegen, capacity)?;
    writer.write("((n: number | bigint): string => { if (n < 0) { ");
    write_failure(codegen, recovery, ASCII_PACK_NEGATIVE_SOURCE, writer)?;
    writer.write(&format!(
        " }} const s = n.toString({radix}); if (s.length > {capacity}) {{ "
    ));
    write_failure(codegen, recovery, ASCII_PACK_WIDTH_OVERFLOW, writer)?;
    writer.write(&format!(" }} return s.padStart({capacity}, \"0\"); }})("));
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `W ↦ octeti<N> via le|be`: the value's own bytes, `N` being its width.
fn write_scalar_bytes(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    width: NumericWidth,
    endian: Option<EndianHint>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(hint) = endian else {
        return Err(unsupported_width());
    };
    let Some((getter, little, bytes)) = endian_dataview_getter(width, hint) else {
        return Err(unsupported_width());
    };
    let setter = getter.replacen("get", "set", 1);
    writer.write(&format!(
        "((x: number): number[] => {{ const v = new DataView(new ArrayBuffer({bytes})); v.{setter}(0, x, {little}); return Array.from(new Uint8Array(v.buffer)); }})("
    ));
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

fn unsupported_width() -> CodegenError {
    CodegenError::not_yet(
        "list<b8> endian conversio requires i16/i32/u16/u32/f32/f64".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "bytes_endian_width_unsupported",
        )],
    )
}
