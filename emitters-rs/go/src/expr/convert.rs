//! `↦` conversion and `∷` verte lowering for the Go backend.
//!
//! Faber exposes explicit conversion forms, target-directed `verte` lowering,
//! and a few backend escape hatches for values that are already target-shaped.
//! This module keeps those policies in one place so other expression emitters
//! can ask for "this value as this Go type" without duplicating parse, pointer,
//! and assertion rules.
//!
//! TARGET CONTRACTS
//! ================
//! - Text conversion uses `fmt.Sprint`, matching Go's broad display conversion,
//!   except `instans` values format through their declared precision contract.
//! - Numeric and `instans` conversions use direct typed routes when available
//!   and parse display forms with `strconv`/`time` otherwise; parse failure
//!   recovers inline, propagates through an active failable boundary, or panics
//!   in non-failable expression contexts.
//! - Boolean conversion parses the code locale's true/false words for text/ascii,
//!   uses type-directed Faber truthiness for known numeric shapes, and extracts
//!   only bool carriers from dynamic values.
//! - Option targets wrap concrete values with the Go pointer option convention.
//! - Interface, enum, and unknown target conversions use Go type assertions as
//!   an explicit target escape hatch rather than inventing structural coercion.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::conversio_arm::conversio_arm_mark_fallback;
use radix_codegen_shared::hints::{self, EndianHint};
use radix_codegen_shared::hygiene;
use radix_codegen_shared::runtime_api::{
    DEC_F64, DEC_PARSE, DEC_TO_INT, DEC_TRY_PARSE, DEC_TRY_STORE, INF_FROM_KEY, INF_FROM_VALOR,
    INF_I, INF_KEY, INF_STR, INF_TO_DEC, INF_U, INSTANS_PARSE, MATRIX_ELEMENT_COUNT,
    MATRIX_FROM_LIST, MATRIX_MATRIX, REGEX_NEW, RuntimeItem, SERMO_DRAIN, SERMO_DRAIN_RESULT,
    SERMO_READ_AS, SERMO_READ_AS_RESULT, SERMO_READ_BOOL, SERMO_READ_BOOL_RESULT, SERMO_READ_BYTES,
    SERMO_READ_BYTES_RESULT, SERMO_READ_FLOAT, SERMO_READ_FLOAT_RESULT, SERMO_READ_NUMERUS,
    SERMO_READ_STRINGS, SERMO_READ_STRINGS_RESULT, SERMO_READ_TEXT, SERMO_READ_TEXT_RESULT,
    SERMO_READ_VALUE, SERMO_READ_VALUE_RESULT, TENSOR_ELEMENT_COUNT,
    TENSOR_SHAPE_MATCHES_BYTE_COUNT, TENSOR_TO_SPARSA, TEXT_FLOAT, TEXT_PARSE_FLOAT, VALOR_NUMERUS,
    VALOR_STRUCT, VECTOR_FROM_LIST,
};
use radix_hir::HirObjectKey;
use radix_types::numeric_width::checked_integer_conversio;

#[path = "convert/aggregate.rs"]
pub(super) mod aggregate;
#[path = "convert/bytes_endian.rs"]
pub(super) mod bytes_endian;
#[path = "convert/copy_fields.rs"]
mod copy_fields;
#[path = "convert/dynamic_numeric.rs"]
mod dynamic_numeric;
#[path = "convert/recursive_decode_graph.rs"]
mod recursive_decode_graph;
#[path = "convert/routes_ranges.rs"]
mod routes_ranges;
#[path = "convert/sermo_verte.rs"]
mod sermo_verte;

pub(super) use aggregate::*;
pub(super) use bytes_endian::*;
pub(super) use copy_fields::*;
pub(crate) use dynamic_numeric::*;
pub(crate) use routes_ranges::*;
pub(crate) use sermo_verte::*;

pub(super) fn generate_shaped_tensor_conversion(
    codegen: &GoCodegen<'_>,
    cast: &radix_hir::HirShapedConversion,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsupported = || radix_codegen_shared::shaped_conversion_target_unsupported_named("go");
    let Some(Type::Tensor(from, _)) = normalized_source_type(&cast.source, codegen.types) else {
        return Err(unsupported());
    };
    let to = cast.target_element;
    let native_int = |ty| match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Primitive(Primitive::Int) => true,
        Type::SizedNumeric(Primitive::Int, w) => {
            w.is_fixed_int() && !w.is_wide_int() && !w.is_non_native_int()
        }
        _ => false,
    };
    let native_float = |ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(
                    Primitive::Float,
                    radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                )
        )
    };
    if !cast.params.is_empty()
        || cast.recovery.is_some()
        || !(native_int(*from) || native_float(*from))
        || !(native_int(to) || native_float(to))
        || (native_float(*from) && native_int(to))
        || radix_types::numeric_width::checked_integer_conversio(codegen.types, *from, to).is_some()
    {
        return Err(unsupported());
    }
    let target_go = types::type_to_go(codegen, to)?;
    let tensor_go = format!("{}[{target_go}]", codegen.rt_helper(&TENSOR_TENSOR)?);
    // Evaluate the operand once and carry its runtime shape through the map.
    writer.write(&format!("func() {tensor_go} {{ src := "));
    generate_expr(codegen, &cast.source, writer)?;
    writer.write(&format!("; data := src.Planata(); out := make([]{target_go}, len(data)); for i, v := range data {{ out[i] = "));
    generate_typed_value_conversion(codegen, "v", *from, to, writer)?;
    writer.write(&format!(
        " }}; return {tensor_go}{{}}.Strue(out, src.Magnitudines()) }}()"
    ));
    Ok(())
}

pub(crate) fn tensor_conversio_emits_loud_error(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> bool {
    let Some(source_ty) = normalized_source_type(source, codegen.types) else {
        return false;
    };
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);
    match (source_ty, target_ty) {
        (
            Type::BoundedArray {
                element: source_elem,
                ..
            },
            Type::Tensor(target_elem, _),
        ) if codegen.types.equals(*source_elem, *target_elem)
            && is_numeric_type(normalize_receiver_type(
                codegen.types.get(*source_elem),
                codegen.types,
            )) =>
        {
            false
        }
        (
            Type::Matrix(..)
            | Type::Array(..)
            | Type::BoundedArray { .. }
            | Type::Tensor(..)
            | Type::Primitive(Primitive::Bytes)
            | Type::BoundedBytes { .. },
            Type::Tensor(..),
        ) => true,
        _ => false,
    }
}
