//! Bridge storage-kind and dense backing-kind classification for tensor elements.

use super::{abi, bare_integer, resolve};
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Lane element kind code and lane count for a vector tensor element whose every lane is one
/// dense scalar, or `None` for any other element. The lane count must be a literal index
/// expression; a vector of vectors or a runtime width has no bridge carrier. The kind names the
/// lane scalar only — the tensor's storage keeps boxed vector values, so host element reads of
/// vector cells stay declined while creation and kernel binding work.
pub(crate) fn dense_vector_lanes(table: &TypeTable, element: TypeId) -> Option<(i64, u32)> {
    match table.get(element) {
        Type::Alias(_, inner) => dense_vector_lanes(table, *inner),
        Type::Vector(lane, width) => {
            let code = dense_kind_code(table, *lane)?;
            match table.get_index(*width) {
                radix_types::IndexExpr::Literal(count) => {
                    let lanes = u32::try_from(*count).ok()?;
                    Some((code, lanes))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// The exact signed intermediate used by host integer tensor arithmetic.
/// This is not a general tensor storage kind; only the guarded lift-to-store path uses it.
pub(crate) fn is_wide_tensor_element(table: &TypeTable, element: TypeId) -> bool {
    matches!(
        resolve(table, element),
        Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(128))
    )
}

/// Bridge storage code for a scalar tensor element. F16 and BF16 have no typed dense backing:
/// their already-rounded float cells stay boxed and the device codec supplies two-byte cells.
/// Text cells also stay boxed, preserving their owned strings across the bridge.
/// Keep this separate from `dense_kind_code`, particularly for byte decoding, where pretending
/// F16 or BF16 is F32 or F64 would silently consume the wrong number of bytes.
pub(crate) fn tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve(table, element) {
        // Float-backed complex cells stay boxed, as the runner's complex value; the code names
        // the component width rather than a dense backing.
        Type::Complex(_) => match table.complex_float_format(element)? {
            radix_types::FloatFormat::F32 => Some(abi::device::TENSOR_KIND_CF32),
            radix_types::FloatFormat::F64 => Some(abi::device::TENSOR_KIND_CF64),
            _ => None,
        },
        Type::Primitive(Primitive::String) => Some(abi::device::TENSOR_KIND_TEXT),
        // Signed narrow cells are range-checked at MIR stores; keep the sign-extended
        // integer carrier so reductions can widen every term before accumulating.
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::I16)
        | Type::ModularWord(NumericWidth::I8 | NumericWidth::I16)
        | Type::SaturatingWord(NumericWidth::I8 | NumericWidth::I16) => {
            Some(abi::device::DENSE_KIND_I64)
        }
        Type::SizedNumeric(Primitive::Int, NumericWidth::U16)
        | Type::ModularWord(NumericWidth::U16)
        | Type::SaturatingWord(NumericWidth::U16)
        | Type::Bits(BitsWidth::B16) => Some(abi::device::TENSOR_KIND_U16),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16) => {
            Some(abi::device::TENSOR_KIND_F16)
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16) => {
            Some(abi::device::TENSOR_KIND_BF16)
        }
        Type::PolicyFloat(radix_types::FloatPolicy::Trapping, NumericWidth::F32) => {
            Some(abi::device::DENSE_KIND_F32)
        }
        _ => dense_kind_code(table, element),
    }
}

/// The flat-cell kind a complex tensor's cells cross under: `CF32`/`CF64` name their
/// component width, and every other byte-aligned format keeps the boxed `CF64` marker —
/// the boxed cell carries its own rounded components, and the declared format rides the
/// codec call (`COMPLEX_LIST_REFORMAT`, `COMPLEX_LIST_FROM_BYTES`) instead of the kind.
pub(crate) fn complex_tensor_flat_kind(table: &TypeTable, element: TypeId) -> i64 {
    tensor_kind_code(table, element).unwrap_or(abi::device::TENSOR_KIND_CF64)
}

pub(crate) fn record_tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    matches!(resolve(table, element), Type::Struct(_)).then_some(abi::device::TENSOR_KIND_RECORD)
}

/// Packed element-kind code for a bare non-native bit-packed integer tensor element
/// (`tensor<uK|iK, …>`), or `None` for any other element. The code carries the K-bit width
/// and signedness (`abi::device::packed_kind_code`) outside the sparse kind space, so the
/// wire stays collision-free without adding sparse members; host storage is the runner's
/// packed word backing, and the widened `i64` carrier crosses the bridge as a `TAG_INT` cell.
pub(crate) fn packed_tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match table.get(element) {
        Type::Alias(_, inner) => packed_tensor_kind_code(table, *inner),
        Type::SizedNumeric(Primitive::Int, width) => {
            let (bits, signed) = radix_mir_core::non_native_int_width(*width)?;
            abi::device::packed_kind_code(bits, signed)
        }
        Type::Bits(BitsWidth::Width(bits)) if (1..=63).contains(bits) =>
        {
            #[expect(clippy::cast_possible_truncation, reason = "guarded by (1..=63)")]
            abi::device::packed_kind_code(*bits as u8, false)
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::FloatBits(format)) => {
            abi::device::packed_float_kind_code(
                format.sign_bits(),
                format.exp_bits(),
                format.mant_bits(),
            )
        }
        _ => None,
    }
}

/// Bridge storage code for an optional tensor element (`T ∪ none` whose inner carrier
/// is dense): boxed cells under the optional kind. An absent element crosses as the
/// none optional and a present one as its inner carrier, so cell-exchange sites that
/// cannot encode an optional keep refusing by name.
pub(crate) fn optional_tensor_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    match resolve(table, element) {
        Type::Option(inner)
            if (dense_kind_code(table, *inner).is_some()
                || matches!(resolve(table, *inner), Type::Primitive(Primitive::String)))
                && !matches!(
                    resolve(table, *inner),
                    Type::SizedNumeric(Primitive::Int, NumericWidth::DecimalBits(_))
                ) =>
        {
            Some(abi::device::TENSOR_KIND_OPT)
        }
        _ => None,
    }
}

/// Dense backing-kind code for a tensor element, or `None` when the element has no dense
/// carrier. Mirrors the runner's dense-kind derivation (aliases peel; booleans, floats by
/// width, and the integer widths with a dense cell participate; everything else does not)
/// over the wire codes documented in [`crate::abi::device`], with one deliberate
/// divergence: a `d64` element participates under the signed-64 kind, because a stored
/// decimal cell is its `i64` mantissa (the same identification the device transport
/// makes) and the element read/write sites apply the decimal store policy and rebuild
/// the decimal handle around the raw carrier.
pub(crate) fn dense_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    use crate::abi::device as device_abi;
    match table.get(element) {
        Type::Alias(_, inner) => dense_kind_code(table, *inner),
        Type::Primitive(Primitive::Bool) => Some(device_abi::DENSE_KIND_BOOL),
        Type::Primitive(Primitive::Float) => Some(device_abi::DENSE_KIND_F64),
        Type::Primitive(primitive) if bare_integer(*primitive).is_some() => {
            match bare_integer(*primitive) {
                Some((_, NumericWidth::U64)) => Some(device_abi::DENSE_KIND_U64),
                _ => Some(device_abi::DENSE_KIND_I64),
            }
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some(device_abi::DENSE_KIND_F32),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some(device_abi::DENSE_KIND_F64),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32) => Some(device_abi::DENSE_KIND_I32),
        // A stored decimal cell is its signed `i64` carrier at the declared `(W, S)`:
        // the decimal store policy and scaled handle rebuild live at the cell sites.
        Type::Primitive(Primitive::Decimal)
        | Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::I64 | NumericWidth::D64 | NumericWidth::DecimalBits(_),
        ) => Some(device_abi::DENSE_KIND_I64),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
        | Type::Bits(radix_types::BitsWidth::B8) => Some(device_abi::DENSE_KIND_U8),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U32)
        | Type::Bits(radix_types::BitsWidth::B32) => Some(device_abi::DENSE_KIND_U32),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
        | Type::Bits(radix_types::BitsWidth::B64) => Some(device_abi::DENSE_KIND_U64),
        // A wrapping cell carries its own bits: the host value rep is already
        // the signed/unsigned integer carrier, so no conversion wraps the cell.
        Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => match width {
            NumericWidth::I32 => Some(device_abi::DENSE_KIND_I32),
            NumericWidth::I64 => Some(device_abi::DENSE_KIND_I64),
            NumericWidth::U8 => Some(device_abi::DENSE_KIND_U8),
            NumericWidth::U32 => Some(device_abi::DENSE_KIND_U32),
            NumericWidth::U64 => Some(device_abi::DENSE_KIND_U64),
            _ => None,
        },
        _ => None,
    }
}
