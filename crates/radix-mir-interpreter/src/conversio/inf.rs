//! Input conversion to unbounded integers and endian-aware conversion back to bytes.
//!
//! `conversio::scalar` selects these rows for an `inf` target. Inputs carry semantic source types
//! and hint symbols from the runner's type table and interner. Exact integer results use the
//! canonical `Int`/`UInt`/`Magnus` carriers supplied by `crate::inf`; callers must preserve that
//! convention because existing integer values pass through without normalization. Narrowing and
//! formatting out of `inf` remain beside the bounded scalar rows in `scalar.rs`. No semantic type
//! or symbol entries are created here.
//!
//! Finite floats and decimals obey the selected rounding mode before becoming exact integers.
//! Text parsing is bounded by `RUNNER_INF_PARSE_DIGIT_CEILING`: the token's byte length, excluding
//! one leading sign, is checked before parsing in any radix. A resource refusal returns
//! `runner_inf_size_exhausted` directly, not an inline fallback. Ordinary parse/nonfinite failures
//! may recover; malformed carrier/type combinations return internal errors. The parse-length
//! ceiling is specific to text: these conversion rows do not apply the arithmetic bit-size or
//! multiplication-work ceilings from `crate::inf` to other inputs.
//!
//! Byte encoding is minimal two's complement in the requested endianness; decoding accepts
//! nonminimal encodings and treats empty bytes as zero. Tensor byte conversion is delegated to
//! `octeti_tensor`; other byte rows are in `scalar`. Conversation sources are consumed through
//! `sermo.rs`, and fallbacks may execute MIR, so these calls are not necessarily effect-free.
//! Errors are returned with the caller's span rather than emitted as diagnostics here.

use super::rounding::RoundingMode;
use super::{Runner, RunnerError, Value};
use crate::inf::{
    RUNNER_INF_PARSE_DIGIT_CEILING, RUNNER_ISSUE_INF_SIZE_EXHAUSTED, from_magnus, to_magnus,
};
use handroll::{Magnus, Radix};
use radix_codegen_shared::hints::{self, EndianHint};
use radix_lexer::{Span, Symbol};
use radix_mir::MirOperand;
use radix_runtime_contract::trap::ConversionTrap;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{NumericWidth, Primitive, Type, TypeId, effective_width};

/// Construct the nonrecoverable parse-resource error with its stable issue and operation argument.
///
/// The caller checks token byte length against [`RUNNER_INF_PARSE_DIGIT_CEILING`] first.
fn parse_digits_exhausted(span: Span) -> RunnerError {
    let mut error = RunnerError::internal_with_issue(
        span,
        trap_text::inf_digit_ceiling_exceeded(RUNNER_INF_PARSE_DIGIT_CEILING),
        RUNNER_ISSUE_INF_SIZE_EXHAUSTED,
    );
    error
        .args
        .push(("operation".to_owned(), "text to inf".to_owned()));
    error
}

impl<H: super::super::Host + ?Sized> Runner<'_, H> {
    /// Convert a supported source to an exact unbounded-integer carrier.
    ///
    /// Existing integer carriers pass through; the caller must already use `Magnus` only outside
    /// both machine-carrier ranges. Booleans become zero or one. Floats default to truncation and
    /// decimals to half-even rounding, with explicit rounding hints overriding those defaults.
    /// Text accepts signed ASCII digits in decimal or the hinted hex/bin/oct radix, without
    /// whitespace, radix prefixes, or separators, subject to the parse ceiling. Byte sources
    /// require be/le and decode signed two's complement, not an unsigned magnitude. Empty bytes
    /// yield zero; redundant sign-extension bytes are accepted.
    /// A nullable dynamic source accepts only integer carriers, not numeric coercions. Type IDs
    /// and hint symbols must belong to this runner's tables; recovery is returned without a
    /// second conversion.
    ///
    /// # Errors
    ///
    /// Malformed text and nonfinite floats take `recovery` if present, otherwise a conversion
    /// error. Oversized text returns a resource error without recovery. Missing byte endianness,
    /// unsupported carriers, decimal conversion, and conversation consumption can return errors
    /// directly. Conversation sources drain their reply before selecting its first content item;
    /// an empty reply supplies `Nil`, which is not an admitted integer source.
    pub(super) fn convert_to_inf(
        &mut self,
        value: Value,
        source_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // A nullable `valor ∪ none` carries a dynamic payload, exactly as the
        // non-nullable `valor` does; the union/option source type is not the
        // `Primitive::Valor` that routes `convert_to_target` through the
        // dynamic extraction. Read only the integer carriers here, so a float
        // fails with the non-nullable path's text instead of truncating on the
        // payload's own shape.
        if let Some(inner) = self.types.nullable_inner(source_ty)
            && matches!(
                self.types.get(inner),
                Type::Primitive(Primitive::Value | Primitive::Unknown)
            )
        {
            return match to_magnus(&value) {
                Some(_) => Ok(value),
                None => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_failed("valor", "numerus"),
                ),
            };
        }
        if let Some(source_width) =
            effective_width(self.types, source_ty).filter(|width| width.is_decimal())
        {
            let mode = self.rounding_hint(params).unwrap_or(RoundingMode::HalfEven);
            let rounded = self.decimal_integer_value(value, source_width, mode, span)?;
            return Ok(from_magnus(Magnus::from_i128(rounded)));
        }
        match value {
            Value::Int(_) | Value::UInt(_) | Value::BigInt(_) => Ok(value),
            Value::Bool(v) => Ok(Value::Int(i64::from(v))),
            Value::Float(v) => match Magnus::from_f64(
                self.rounding_hint(params)
                    .unwrap_or(RoundingMode::Trunc)
                    .round_float(v),
            ) {
                Ok(exact) => Ok(from_magnus(exact)),
                Err(_) => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_out_of_range("fractus", "numerus"),
                ),
            },
            Value::Str(text) => {
                // Refuse oversized tokens before magnitude construction, bounding parser work
                // even for malformed text or a nondecimal radix. The sign is not a digit.
                let digits = text.strip_prefix(['-', '+']).unwrap_or(&text);
                if digits.len() > RUNNER_INF_PARSE_DIGIT_CEILING {
                    return Err(parse_digits_exhausted(span));
                }
                let radix = match self.numerus_radix(params) {
                    Some(16) => Radix::Hex,
                    Some(2) => Radix::Bin,
                    Some(8) => Radix::Oct,
                    _ => Radix::Dec,
                };
                match Magnus::parse_radix(&text, radix) {
                    Ok(exact) => Ok(from_magnus(exact)),
                    Err(_) => self.recover_or_fail_conversion(
                        recovery,
                        span,
                        &ConversionTrap::failed("textus", "numerus"),
                    ),
                }
            }
            Value::Bytes(bytes) => match self.inf_endian(params) {
                Some(EndianHint::Be) => Ok(from_magnus(Magnus::from_bytes_be(&bytes))),
                Some(EndianHint::Le) => Ok(from_magnus(Magnus::from_bytes_le(&bytes))),
                None => Err(super::internal_with_legacy_issue(
                    span,
                    "unsupported conversion to integer from list<b8>",
                    "runner_unsupported_conversio_to_numerus_from_list_b8".to_owned(),
                )),
            },
            Value::Conversation(sermo) => {
                let first = self.sermo_first_item(&sermo, span)?;
                self.convert_to_inf(first, source_ty, params, recovery, span)
            }
            other => Err(super::internal_with_legacy_issue(
                span,
                format!("unsupported conversion to integer from {other:?}"),
                radix_mir_values::runner_issue(&format!(
                    "unsupported_conversio_to_numerus_from_{other:?}"
                )),
            )),
        }
    }

    /// Produce opaque bytes, using the semantic source type to select integer or tensor codecs.
    ///
    /// `inf` with be/le yields minimal two's-complement bytes: zero is one zero byte, and a
    /// positive high-bit value gains a sign byte. For example, big-endian 128 is `00 80`, not `80`
    /// (which decodes as -128). Other cases fall through to tensor or ordinary scalar byte
    /// conversion; an `inf` value without a hint reaches the ordinary converter and is refused.
    /// This function does not itself require a hint for every source.
    /// Conversation replies are drained and their first item is converted recursively. The
    /// parent dispatcher can later expose the bytes as a `lista<b8>` array.
    ///
    /// # Errors
    ///
    /// Returns an internal error if an endian-encoded inf source has a noninteger carrier, and
    /// propagates conversation, tensor-codec, and scalar-byte failures. There is no recovery
    /// operand on this API.
    pub(crate) fn convert_to_octeti_from(
        &mut self,
        value: Value,
        source_ty: TypeId,
        params: &[Symbol],
        span: Span,
    ) -> Result<Value, RunnerError> {
        // Consume the reply through its terminal before selecting content: reading only one
        // item would hide later producer failures and effects.
        if let Value::Conversation(sermo) = value {
            let item = self.sermo_first_item(&sermo, span)?;
            return self.convert_to_octeti_from(item, source_ty, params, span);
        }
        let inf_source = effective_width(self.types, source_ty) == Some(NumericWidth::Inf);
        if inf_source && let Some(endian) = self.inf_endian(params) {
            let Some(exact) = to_magnus(&value) else {
                return Err(super::internal_with_legacy_issue(
                    span,
                    "inf to list<b8> conversion carried a non-integer value",
                    "runner_inf_to_list_b8_conversio_carried_a_non_integer_value".to_owned(),
                ));
            };
            return Ok(Value::Bytes(
                match endian {
                    EndianHint::Be => exact.to_bytes_be(),
                    EndianHint::Le => exact.to_bytes_le(),
                }
                .into(),
            ));
        }
        // Tensor encoding must use its element width and layout, not scalar byte conversion.
        if let Value::Tensor(tensor) = &value {
            return self.convert_tensor_to_octeti(&tensor.borrow(), source_ty, params, span);
        }
        self.convert_to_octeti(value, span)
    }

    /// Resolve the first `be`/`Be` or `le`/`Le` hint; `None` means no explicit byte order.
    /// Conflicting hints are not diagnosed here; their validation belongs upstream.
    fn inf_endian(&self, params: &[Symbol]) -> Option<EndianHint> {
        hints::endian_hint(params, |param| {
            hints::classify(self.interner.resolve(*param))
        })
    }
}

#[cfg(test)]
#[path = "inf_english_error_test.rs"]
mod english_error_tests;
