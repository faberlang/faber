//! Encode a numeric scalar into a bounded byte buffer in explicit byte order.
//!
//! The conversion dispatcher supplies a value, its semantic type, a literal capacity, and hints
//! belonging to the runner's type table and interner. Only 16-, 32-, and 64-bit integers and
//! `f32`/`f64` are supported; the result is an owned `Value::Octeti` of exactly the scalar's byte
//! width. Integers contribute their low-width two's-complement bits, and floats contribute IEEE
//! bits at the declared width. This is encoding, not numeric range conversion.
//!
//! Typechecking checks width, hint, and capacity; this boundary rechecks them as internal errors,
//! without recovery or host effects. Scalar byte decoding lives in `scalar.rs`; bulk tensor
//! decoding and encoding live in `octeti_tensor.rs`.

use crate::value::Value;
use crate::{Host, Runner, RunnerError};
use radix_codegen_shared::hints::{self, EndianHint};
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, NumericWidth, TypeId, effective_width};

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Encode one scalar in the `Le` or `Be` order named by `params`.
    ///
    /// `source_ty` and `capacity` must refer to this runner's type table. The caller must supply a
    /// carrier consistent with that type and already valid for its width: integer values are not
    /// range-checked here. The output owns its bytes and has no spare logical capacity or padding.
    ///
    /// # Errors
    /// Returns an internal `RunnerError` for absent or unsupported widths, a missing endian hint,
    /// nonnumeric carriers, a float paired with a non-float width, a nonliteral capacity, or a
    /// capacity unequal to the encoded length. No recovery operand is evaluated.
    pub(crate) fn convert_scalar_to_bounded_octeti(
        &self,
        value: Value,
        source_ty: TypeId,
        capacity: radix_types::IndexId,
        params: &[Symbol],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(width) = effective_width(self.types, source_ty) else {
            return Err(RunnerError::internal(
                span,
                "scalar bounded list<b8> conversio source has no width",
            ));
        };
        let Some(width_bytes) = scalar_octeti_width_bytes(width) else {
            return Err(RunnerError::internal(
                span,
                "scalar bounded list<b8> conversio source width is not an endian width",
            ));
        };
        let Some(endian) = hints::endian_hint(params, |param| {
            hints::classify(self.interner.resolve(*param))
        }) else {
            return Err(RunnerError::internal(
                span,
                "scalar bounded list<b8> conversio needs a Be or Le hint",
            ));
        };
        let bits = match value {
            Value::Int(v) => v.cast_unsigned(),
            Value::UInt(v) => v,
            Value::Float(v) => match width {
                NumericWidth::F32 => {
                    // The scalar f32 encoding uses the IEEE binary32 rounded pattern.
                    u64::from(crate::round_f64_to_f32(v).to_bits())
                }
                NumericWidth::F64 => v.to_bits(),
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        "scalar bounded list<b8> conversio float width is not F32 or F64",
                    ));
                }
            },
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("scalar bounded list<b8> conversio met a non-numeric value: {other:?}"),
                ));
            }
        };
        // Taking opposite ends of the eight-byte image selects the same low-width bit pattern
        // in either order, including the sign bits of a negative narrow integer.
        let bytes = match endian {
            EndianHint::Le => bits.to_le_bytes()[..width_bytes].to_vec(),
            EndianHint::Be => bits.to_be_bytes()[8 - width_bytes..].to_vec(),
        };
        let IndexExpr::Literal(literal) = self.types.get_index(capacity) else {
            return Err(RunnerError::internal(
                span,
                "bounded list<b8> requires a literal capacity",
            ));
        };
        if usize::try_from(*literal) != Ok(bytes.len()) {
            return Err(RunnerError::internal(
                span,
                "scalar bounded list<b8> conversio length is not the literal capacity",
            ));
        }
        Ok(Value::Octeti(bytes))
    }
}

/// Byte width of a supported scalar encoding; `None` excludes all other numeric families.
///
/// One-byte integers, half floats, decimals, and unbounded integers do not use this path.
fn scalar_octeti_width_bytes(width: NumericWidth) -> Option<usize> {
    match width {
        NumericWidth::I16 | NumericWidth::U16 => Some(2),
        NumericWidth::I32 | NumericWidth::U32 | NumericWidth::F32 => Some(4),
        NumericWidth::I64 | NumericWidth::U64 | NumericWidth::F64 => Some(8),
        _ => None,
    }
}
