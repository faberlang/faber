//! Half-precision (`f16` and `bf16`) dense tensor storage helpers and scalar kind mappings.
//!
//! `DenseStorage::F16(Vec<u16>)` and `DenseStorage::BF16(Vec<u16>)` store raw IEEE binary16 and
//! bfloat16 bit patterns at 2 bytes/element instead of boxed `Value::Float` cells. Conversions go
//! through [`radix_types::FloatFormat`] in a single rounding step directly against `f64`, and
//! byte transport borrows the initialized `u16` buffer directly on little-endian hosts.
//!
//! `reads_back_exactly`, `float_kind`, and `zero_value` live alongside the half-precision codec
//! so `dense.rs` stays within its file-size ceiling.

use crate::dense::DenseKind;
use crate::value::Value;
use radix_types::{FloatFormat, NumericWidth};
use std::borrow::Cow;
use std::ops::Range;

/// Encode a host `f64` into an `f16` or `bf16` bit pattern in one ties-to-even step.
#[must_use]
pub(crate) fn encode_half(format: FloatFormat, value: f64) -> u16 {
    u16::try_from(format.encode_f64(value)).unwrap_or_default()
}

/// Decode an `f16` or `bf16` bit pattern to its exact widened `f64`.
#[must_use]
pub(crate) fn decode_half(format: FloatFormat, bits: u16) -> f64 {
    format.decode_to_f64(u64::from(bits))
}

/// Store a `Value::Float` into a half-precision `u16` slot, rejecting non-float carriers and
/// out-of-bounds indices without mutating the backing.
pub(crate) fn set_half(
    items: &mut [u16],
    index: usize,
    value: &Value,
    format: FloatFormat,
) -> Option<()> {
    let Value::Float(v) = value else {
        return None;
    };
    *items.get_mut(index)? = encode_half(format, *v);
    Some(())
}

/// Whether storing `value` into a `format` half-precision array and reading it back preserves
/// the exact bit pattern (accepting NaN payload changes).
fn reads_back_exactly_half(format: FloatFormat, value: f64) -> bool {
    let rounded = format.decode_to_f64(format.encode_f64(value));
    value.to_bits() == rounded.to_bits() || (value.is_nan() && rounded.is_nan())
}

/// Whether storing `value` in a `kind` array and reading it back returns the
/// same value (same carrier, bit-identical for floats up to NaN payload).
pub(crate) fn reads_back_exactly(kind: DenseKind, value: &Value) -> bool {
    match (kind, value) {
        (DenseKind::F16, Value::Float(v)) => reads_back_exactly_half(FloatFormat::F16, *v),
        (DenseKind::BF16, Value::Float(v)) => reads_back_exactly_half(FloatFormat::BF16, *v),
        (DenseKind::F32, Value::Float(v)) => {
            // This round trip measures the required binary32 storage rounding.
            let rounded = f64::from(crate::round_f64_to_f32(*v));
            v.to_bits() == rounded.to_bits() || (v.is_nan() && rounded.is_nan())
        }
        (DenseKind::F64, Value::Float(_))
        | (DenseKind::I64, Value::Int(_))
        | (DenseKind::U64, Value::UInt(_))
        | (DenseKind::Bool, Value::Bool(_)) => true,
        (DenseKind::I32, Value::Int(v)) => i32::try_from(*v).is_ok(),
        (DenseKind::U8, Value::Int(v)) => u8::try_from(*v).is_ok(),
        (DenseKind::U32, Value::Int(v)) => u32::try_from(*v).is_ok(),
        _ => false,
    }
}

/// Float widths with a native dense scalar backing (`f16`, `bf16`, `f32`, `f64`).
pub(crate) fn float_kind(width: NumericWidth) -> Option<DenseKind> {
    match width {
        NumericWidth::F16 => Some(DenseKind::F16),
        NumericWidth::BF16 => Some(DenseKind::BF16),
        NumericWidth::F32 => Some(DenseKind::F32),
        NumericWidth::F64 => Some(DenseKind::F64),
        _ => None,
    }
}

/// The zero element of a dense kind, as `DenseStorage::get` reads it: the
/// carrier and value a fresh zeros cell synthesizes.
pub(crate) fn zero_value(kind: DenseKind) -> Value {
    match kind {
        DenseKind::F16 | DenseKind::BF16 | DenseKind::F32 | DenseKind::F64 => Value::Float(0.0),
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => Value::Int(0),
        DenseKind::U64 => Value::UInt(0),
        DenseKind::Bool => Value::Bool(false),
    }
}

/// Borrow initialized `u16` half-precision bytes on little-endian hosts; encode a copy elsewhere.
pub(crate) fn le_bytes_u16<R>(
    items: &[u16],
    range: Range<usize>,
    f: impl FnOnce(Cow<'_, [u8]>) -> R,
) -> Option<R> {
    let part = items.get(range)?;
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u16` is padding-free with every byte initialized, so the `size_of_val` bytes
        // starting at `part.as_ptr()` are valid `u8`s (alignment 1). The returned borrow is tied
        // to `part`, which outlives `f`.
        let bytes = unsafe {
            std::slice::from_raw_parts(part.as_ptr().cast::<u8>(), std::mem::size_of_val(part))
        };
        Some(f(Cow::Borrowed(bytes)))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(std::mem::size_of_val(part));
        for item in part {
            out.extend_from_slice(&item.to_le_bytes());
        }
        Some(f(Cow::Owned(out)))
    }
}

/// Validate byte length and copy little-endian `u16` bit patterns into `range`.
pub(crate) fn write_le_u16(items: &mut [u16], range: Range<usize>, bytes: &[u8]) -> bool {
    let Some(part) = items.get_mut(range) else {
        return false;
    };
    if bytes.len() != part.len().saturating_mul(2) {
        return false;
    }
    let (chunks, remainder) = bytes.as_chunks::<2>();
    if !remainder.is_empty() {
        return false;
    }
    for (slot, chunk) in part.iter_mut().zip(chunks) {
        *slot = u16::from_le_bytes(*chunk);
    }
    true
}

#[cfg(test)]
#[path = "dense_half_test.rs"]
mod dense_half_test;
