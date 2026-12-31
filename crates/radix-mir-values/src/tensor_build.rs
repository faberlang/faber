//! Host tensor construction and dense byte decoding shared by the interpreter and the device
//! bridge, so both routes build tensors with the same stride and extent checks.

use crate::RunnerError;
use crate::dense::{DenseKind, DenseStorage, packed_int_width_is_valid};
use crate::value::{TensorValue, Value};
use radix_codegen_shared::hints::EndianHint;
use radix_lexer::{Span, Symbol};
use radix_mir_core::MirShapeExpr;
use std::cell::RefCell;
use std::rc::Rc;

/// Construct contiguous storage with a dense hint preserving carriers and finite values; NaN
/// payloads may change. `None` keeps boxed cells. Rejects negative dimensions/stride overflow,
/// not shape/backing mismatch. Nested values remain shared.
/// Build one contiguous tensor value from element values, an optional dense backing
/// kind and a shape, validating exactly as the interpreter's tensor construction does.
///
/// Public for the clif device bridge, which must construct host tensors with the
/// oracle's own stride and dimension checks rather than a parallel implementation.
///
/// # Errors
///
/// Rejects negative dimensions or unrepresentable contiguous strides, exactly as
/// the interpreter's tensor construction does.
pub fn tensor_value_kind(
    data: Vec<Value>,
    kind: Option<DenseKind>,
    shape: Vec<i64>,
    span: Span,
) -> Result<Value, RunnerError> {
    let tensor =
        TensorValue::try_contiguous_typed(DenseStorage::from_values_exact(data, kind), shape)
            .ok_or_else(|| {
                RunnerError::internal(span, "tensor shape has unrepresentable strides")
            })?;
    Ok(Value::Tensor(Rc::new(RefCell::new(tensor))))
}

/// [`tensor_value_kind`] over `count` copies of `fill`, without building the boxed vector when
/// `fill` reads back exactly as `kind`: the typed backing is filled in bulk. Otherwise the boxed
/// route runs unchanged. Shape validation is the same either way.
///
/// # Errors
///
/// As [`tensor_value_kind`].
#[allow(clippy::needless_pass_by_value)] // WHY: the owned fill mirrors `tensor_value_kind`'s
// owned element vector and lets callers pass a temporary into the boxed fallback.
pub fn tensor_value_filled(
    fill: Value,
    kind: Option<DenseKind>,
    count: usize,
    shape: Vec<i64>,
    span: Span,
) -> Result<Value, RunnerError> {
    let Some(storage) = kind.and_then(|kind| DenseStorage::filled_exact(&fill, kind, count)) else {
        return tensor_value_kind(fill.repeated_stores(count), kind, shape, span);
    };
    let tensor = TensorValue::try_contiguous_typed(storage, shape)
        .ok_or_else(|| RunnerError::internal(span, "tensor shape has unrepresentable strides"))?;
    Ok(Value::Tensor(Rc::new(RefCell::new(tensor))))
}

/// Evaluate shape expressions against zero-based runtime arguments. Extents are u64; affine steps
/// must remain non-negative, divisions exact and nonzero, and products representable. Bad field
/// paths, argument/axis indices, or carriers return internal errors.
///
/// # Errors
///
/// Returns an internal error when an extent, step, argument, axis, or carrier is invalid.
pub fn shape_expression_value(
    expression: &MirShapeExpr,
    arguments: &[Value],
    span: Span,
) -> Result<u64, RunnerError> {
    match expression {
        MirShapeExpr::Literal(value) => Ok(*value),
        MirShapeExpr::ScalarArgument { argument } => {
            shape_extent(shape_argument(arguments, *argument, span)?, span)
        }
        MirShapeExpr::TensorAxis { argument, axis } => {
            shape_axis(shape_argument(arguments, *argument, span)?, *axis, span)
        }
        MirShapeExpr::TensorFieldAxis {
            argument,
            fields,
            axis,
        } => {
            let mut value = shape_argument(arguments, *argument, span)?.clone();
            for field in fields {
                value = shape_field_value(&value, *field, span)?;
            }
            shape_axis(&value, *axis, span)
        }
        MirShapeExpr::Affine { base, offset } => {
            let base = i128::from(shape_expression_value(base, arguments, span)?);
            let affine = base.checked_add(*offset).ok_or_else(|| {
                RunnerError::internal(span, "tensor shape affine expression overflow")
            })?;
            u64::try_from(affine).map_err(|_| {
                RunnerError::internal(span, "tensor shape affine expression is negative")
            })
        }
        MirShapeExpr::Divide { numerator, divisor } => {
            if *divisor == 0 {
                return Err(RunnerError::internal(
                    span,
                    "tensor shape expression divisor is zero",
                ));
            }
            let numerator = shape_expression_value(numerator, arguments, span)?;
            if numerator % divisor != 0 {
                return Err(RunnerError::internal(
                    span,
                    "tensor shape expression division must be exact",
                ));
            }
            Ok(numerator / divisor)
        }
        MirShapeExpr::Product(factors) => factors.iter().try_fold(1_u64, |product, factor| {
            product
                .checked_mul(shape_expression_value(factor, arguments, span)?)
                .ok_or_else(|| RunnerError::internal(span, "tensor shape product overflow"))
        }),
    }
}

/// Reclassify extent errors with the recoverable shape issue, retaining messages.
/// Evaluate one shape expression against call arguments, mapping evaluation failures
/// to the interpreter's recoverable shape error.
///
/// Public for the clif device bridge, which evaluates serialized shape checks with
/// the oracle's own semantics instead of a parallel implementation.
///
/// # Errors
///
/// Maps an inevaluable expression (bad argument index, negative witness, nonintegral
/// division, overflow) to the interpreter's recoverable shape error.
pub fn recoverable_shape_expression_value(
    expression: &MirShapeExpr,
    arguments: &[Value],
    span: Span,
) -> Result<u64, RunnerError> {
    shape_expression_value(expression, arguments, span).map_err(|error| {
        RunnerError::internal_with_issue(span, error.message, "runner_tensor_shape_invalid_extent")
    })
}

/// Whether evaluating `expression` reads an absent (`Nil`) optional tensor or vector carrier.
///
/// Used by `TensorShapeCheck` relations so an optional tensor field or parameter that is `none`
/// at runtime does not fail a shape equality check.
#[must_use]
pub fn shape_expr_uses_nil_carrier(expression: &MirShapeExpr, arguments: &[Value]) -> bool {
    match expression {
        MirShapeExpr::Literal(_) | MirShapeExpr::ScalarArgument { .. } => false,
        MirShapeExpr::TensorAxis { argument, .. } => usize::try_from(*argument)
            .ok()
            .and_then(|index| arguments.get(index))
            .is_some_and(|value| matches!(value, Value::Nil)),
        MirShapeExpr::TensorFieldAxis {
            argument, fields, ..
        } => {
            let Some(mut value) = usize::try_from(*argument)
                .ok()
                .and_then(|index| arguments.get(index))
                .cloned()
            else {
                return false;
            };
            for field in fields {
                if matches!(value, Value::Nil) {
                    return true;
                }
                let Ok(next) = shape_field_value(&value, *field, Span::default()) else {
                    return false;
                };
                value = next;
            }
            matches!(value, Value::Nil)
        }
        MirShapeExpr::Affine { base, .. } => shape_expr_uses_nil_carrier(base, arguments),
        MirShapeExpr::Divide { numerator, .. } => shape_expr_uses_nil_carrier(numerator, arguments),
        MirShapeExpr::Product(factors) => factors
            .iter()
            .any(|factor| shape_expr_uses_nil_carrier(factor, arguments)),
    }
}

/// Resolve a zero-based argument with conversion/bounds checks.
///
/// # Errors
///
/// Returns an internal error when `argument` overflows `usize` or is out of range.
pub fn shape_argument(
    arguments: &[Value],
    argument: u32,
    span: Span,
) -> Result<&Value, RunnerError> {
    let index = usize::try_from(argument)
        .map_err(|_| RunnerError::internal(span, "tensor shape argument index overflow"))?;
    arguments.get(index).ok_or_else(|| {
        RunnerError::internal(span, "tensor shape expression argument is out of range")
    })
}

/// Read tensor extents or Vector axis-zero length; invalid axes/carriers fail.
///
/// # Errors
///
/// Returns an internal error for an out-of-range axis or a non-tensor, non-vector carrier.
pub fn shape_axis(value: &Value, axis: u32, span: Span) -> Result<u64, RunnerError> {
    let axis = usize::try_from(axis)
        .map_err(|_| RunnerError::internal(span, "tensor shape axis index overflow"))?;
    match value {
        Value::Tensor(tensor) => {
            let dimension =
                tensor.borrow().shape.get(axis).copied().ok_or_else(|| {
                    RunnerError::internal(span, "tensor shape axis is out of range")
                })?;
            u64::try_from(dimension)
                .map_err(|_| RunnerError::internal(span, "tensor shape extent is negative"))
        }
        Value::Vector(values) if axis == 0 => u64::try_from(values.borrow().len())
            .map_err(|_| RunnerError::internal(span, "tensor shape extent exceeds u64")),
        Value::Vector(_) => Err(RunnerError::internal(
            span,
            "tensor shape axis is out of range",
        )),
        _ => Err(RunnerError::internal(
            span,
            "tensor shape axis argument is not a tensor or vector",
        )),
    }
}

/// Read non-negative Int/UInt extents as u64.
///
/// # Errors
///
/// Returns an internal error for a negative Int or a non-integer carrier.
pub fn shape_extent(value: &Value, span: Span) -> Result<u64, RunnerError> {
    match value {
        Value::Int(value) => u64::try_from(*value).map_err(|_| {
            RunnerError::internal(
                span,
                radix_runtime_contract::trap::text::TENSOR_SHAPE_SCALAR_NEGATIVE,
            )
        }),
        Value::UInt(value) => Ok(*value),
        _ => Err(RunnerError::internal(
            span,
            "tensor shape scalar argument is not an integer",
        )),
    }
}

/// Follow fields through shared cells; missing fields/non-record paths fail.
///
/// # Errors
///
/// Returns an internal error for a missing field or a non-record path component.
pub fn shape_field_value(value: &Value, field: Symbol, span: Span) -> Result<Value, RunnerError> {
    let fields = match value {
        Value::Record(fields, _) | Value::Struct(_, fields) | Value::EnumVariant(_, fields) => {
            fields
                .borrow()
                .get(&field)
                .cloned()
                .ok_or_else(|| RunnerError::internal(span, "tensor shape field is missing"))?
        }
        Value::SharedCell(cell) => return shape_field_value(&cell.borrow(), field, span),
        _ => {
            return Err(RunnerError::internal(
                span,
                "tensor shape field path crosses a non-record value",
            ));
        }
    };
    Ok(fields)
}

/// Why a byte image did not decode into a dense tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseDecodeError {
    /// The byte count is not the shape's element count times the element width, or a count or
    /// extent overflows. This is the recoverable length mismatch.
    Length,
    /// The shape's row-major strides are not representable.
    Strides,
}

/// One bulk pass over `$bytes` into a `Vec<$ty>`, byte order chosen once
/// outside the loop so the inner loop stays branch-free.
///
/// The caller must already have checked that the byte count is a multiple of the element width;
/// `as_chunks` discards a remainder rather than diagnosing it.
#[macro_export]
#[doc(hidden)]
macro_rules! decode_vec {
    ($ty:ty, $bytes:expr, $endian:expr) => {{
        const WIDTH: usize = std::mem::size_of::<$ty>();
        let chunks = $bytes.as_chunks::<WIDTH>().0;
        match $endian {
            $crate::EndianHint::Le => chunks
                .iter()
                .map(|chunk| <$ty>::from_le_bytes(*chunk))
                .collect::<Vec<$ty>>(),
            $crate::EndianHint::Be => chunks
                .iter()
                .map(|chunk| <$ty>::from_be_bytes(*chunk))
                .collect::<Vec<$ty>>(),
        }
    }};
}

/// Decode a byte image into a contiguous row-major dense tensor of `kind` elements.
///
/// This is the one dense decoder: the interpreter's `octeti ↦ tensor` conversion and the device
/// bridge both call it, so the two routes read the same bytes the same way. `big_endian` selects
/// the byte order of wide elements (a one-byte element has none). The shape is taken as given: a
/// negative extent counts as a length mismatch, and a zero extent requires an empty image. The
/// result owns new storage with zero offset and no residency; a `u8` tensor takes the allocation
/// itself. Floats are decoded without rejecting NaN or infinity.
///
/// # Errors
///
/// [`DenseDecodeError::Length`] when `bytes` is not exactly `shape` product times the element
/// width long, [`DenseDecodeError::Strides`] when the shape has unrepresentable strides.
/// Validate that `bytes_len` is `shape` product times `kind.width()`.
fn checked_dense_len(
    bytes_len: usize,
    kind: DenseKind,
    shape: &[i64],
) -> Result<(), DenseDecodeError> {
    // The byte count also establishes the backing-length invariant that the tensor constructor
    // does not check. Decode only after this proof, since chunk readers ignore an incomplete
    // trailing element rather than returning an error.
    shape
        .iter()
        .try_fold(kind.width(), |acc, dim| {
            usize::try_from(*dim).ok().and_then(|d| acc.checked_mul(d))
        })
        .filter(|expected| *expected == bytes_len)
        .map(|_| ())
        .ok_or(DenseDecodeError::Length)
}

pub fn decode_dense_tensor(
    bytes: Vec<u8>,
    kind: DenseKind,
    big_endian: bool,
    shape: Vec<i64>,
) -> Result<TensorValue, DenseDecodeError> {
    checked_dense_len(bytes.len(), kind, &shape)?;
    let endian = if big_endian {
        EndianHint::Be
    } else {
        EndianHint::Le
    };
    TensorValue::try_contiguous_typed(decode_dense(kind, bytes, endian), shape)
        .ok_or(DenseDecodeError::Strides)
}

/// Borrowed-slice twin of [`decode_dense_tensor`]: decodes directly from `&[u8]` without copying
/// into an intermediate `Vec<u8>` (only `U8` clones the byte buffer for owned storage).
///
/// # Errors
///
/// As [`decode_dense_tensor`].
pub fn decode_dense_tensor_slice(
    bytes: &[u8],
    kind: DenseKind,
    big_endian: bool,
    shape: Vec<i64>,
) -> Result<TensorValue, DenseDecodeError> {
    checked_dense_len(bytes.len(), kind, &shape)?;
    let endian = if big_endian {
        EndianHint::Be
    } else {
        EndianHint::Le
    };
    TensorValue::try_contiguous_typed(decode_dense_slice(kind, bytes, endian), shape)
        .ok_or(DenseDecodeError::Strides)
}

/// `bytes.len()` is already proven `n * kind.width()`; the input is consumed
/// (a `u8` tensor takes the allocation itself).
pub fn decode_dense(kind: DenseKind, bytes: Vec<u8>, endian: EndianHint) -> DenseStorage {
    match kind {
        DenseKind::U8 => DenseStorage::U8(bytes),
        // Never reached: `octeti_tensor_element` refuses a bool element.
        DenseKind::Bool => DenseStorage::Bool(bytes.into_iter().map(|byte| byte != 0).collect()),
        DenseKind::F16 => DenseStorage::F16(decode_vec!(u16, bytes, endian)),
        DenseKind::BF16 => DenseStorage::BF16(decode_vec!(u16, bytes, endian)),
        DenseKind::F32 => DenseStorage::F32(decode_vec!(f32, bytes, endian)),
        DenseKind::F64 => DenseStorage::F64(decode_vec!(f64, bytes, endian)),
        DenseKind::I32 => DenseStorage::I32(decode_vec!(i32, bytes, endian)),
        DenseKind::I64 => DenseStorage::I64(decode_vec!(i64, bytes, endian)),
        DenseKind::U32 => DenseStorage::U32(decode_vec!(u32, bytes, endian)),
        DenseKind::U64 => DenseStorage::U64(decode_vec!(u64, bytes, endian)),
    }
}

/// Borrowed-slice twin of [`decode_dense`]: `bytes.len()` is already proven `n * kind.width()`.
#[must_use]
pub fn decode_dense_slice(kind: DenseKind, bytes: &[u8], endian: EndianHint) -> DenseStorage {
    match kind {
        DenseKind::U8 => DenseStorage::U8(bytes.to_vec()),
        DenseKind::Bool => DenseStorage::Bool(bytes.iter().map(|&byte| byte != 0).collect()),
        DenseKind::F16 => DenseStorage::F16(decode_vec!(u16, bytes, endian)),
        DenseKind::BF16 => DenseStorage::BF16(decode_vec!(u16, bytes, endian)),
        DenseKind::F32 => DenseStorage::F32(decode_vec!(f32, bytes, endian)),
        DenseKind::F64 => DenseStorage::F64(decode_vec!(f64, bytes, endian)),
        DenseKind::I32 => DenseStorage::I32(decode_vec!(i32, bytes, endian)),
        DenseKind::I64 => DenseStorage::I64(decode_vec!(i64, bytes, endian)),
        DenseKind::U32 => DenseStorage::U32(decode_vec!(u32, bytes, endian)),
        DenseKind::U64 => DenseStorage::U64(decode_vec!(u64, bytes, endian)),
    }
}

/// Decode a byte image into a packed row-major `tensor<uK|iK, shape>` value
/// (prior work Phase 2 wave 1), the packed counterpart of [`decode_dense_tensor`].
///
/// The image is whole 32-bit words — `bytes.len()` must be exactly
/// `4 * radix_types::packed_tensor_word_count(shape, bits)` — each four-byte
/// group one word, little- or big-endian per `big_endian`. Trailing row
/// padding normalizes to zero. A negative extent counts as a length mismatch
/// and a zero extent requires an empty image.
///
/// # Errors
///
/// [`DenseDecodeError::Length`] when the byte count is not the row-padded
/// word image of `shape` at `bits` bits, [`DenseDecodeError::Strides`] when
/// the shape has unrepresentable strides.
pub fn decode_packed_tensor(
    bytes: Vec<u8>,
    bits: u8,
    signed: bool,
    big_endian: bool,
    shape: Vec<i64>,
) -> Result<TensorValue, DenseDecodeError> {
    decode_packed_tensor_slice(&bytes, bits, signed, big_endian, shape)
}

/// Borrowed-slice twin of [`decode_packed_tensor`]: decodes directly from `&[u8]` without an
/// intermediate `Vec<u8>` copy.
///
/// # Errors
///
/// As [`decode_packed_tensor`].
pub fn decode_packed_tensor_slice(
    bytes: &[u8],
    bits: u8,
    signed: bool,
    big_endian: bool,
    shape: Vec<i64>,
) -> Result<TensorValue, DenseDecodeError> {
    if !packed_int_width_is_valid(bits, signed) {
        return Err(DenseDecodeError::Length);
    }
    let dims = shape
        .iter()
        .map(|dim| u64::try_from(*dim).map_err(|_| DenseDecodeError::Length))
        .collect::<Result<Vec<_>, _>>()?;
    let words =
        radix_types::packed_tensor_word_count(&dims, bits).ok_or(DenseDecodeError::Length)?;
    let expected = usize::try_from(words)
        .ok()
        .and_then(|words| words.checked_mul(4))
        .ok_or(DenseDecodeError::Length)?;
    if bytes.len() != expected {
        return Err(DenseDecodeError::Length);
    }
    TensorValue::packed_from_bytes(bits, signed, &dims, bytes, big_endian)
        .ok_or(DenseDecodeError::Strides)
}

#[cfg(test)]
#[path = "tensor_build_test.rs"]
mod tensor_build_test;
