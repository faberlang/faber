//! Scalar, textual, and JSON conversion execution for the MIR interpreter.
//!
//! `conversio.rs` dispatches checked MIR conversions here with an evaluated `Value`, semantic
//! source type, destination width or capacity, parameter symbols, recovery operand, and span.
//! Type/index IDs and symbols must belong to this runner's type table and interner; the runtime
//! carrier alone cannot distinguish an ordinary integer from a scale-eight decimal. Results are
//! owned `Value` carriers, not new semantic types or entries in the type table. Existing integer
//! inputs must use the canonical carrier convention from `crate::inf`: `Magnus` is reserved for
//! values outside both 64-bit carriers. Several rejection and truthiness paths rely on that fact.
//! Exact decimal arithmetic lives in `decimal.rs`; aggregate/dynamic extraction, bit
//! reinterpretation, and unbounded-integer conversion belong to neighbouring conversion modules.
//!
//! Parsing, range, encoding, and capacity failures generally evaluate an optional recovery operand
//! or return a conversion `RunnerError`. Unsupported carrier/type combinations are internal errors
//! and do not generally use recovery; individual rows document exceptions. Recovery values are
//! returned directly, relying on MIR typing rather than re-running the failed conversion. A
//! recovery operand must be usable in the active frame, including any deferred recovery region.
//! Helpers allocate strings/collections and compile regex patterns. Conversation reads, custom
//! tensor-edge callbacks, and recovery can execute MIR and host effects; tensor reads may also
//! materialize host storage. This file performs no direct file or process I/O and returns errors
//! rather than emitting diagnostics. JSON traversal requires acyclic collections and has no
//! recursion-depth guard. `store.rs` owns subsequent slot-policy enforcement.

#![allow(
    clippy::bool_to_int_with_if,
    clippy::cast_lossless,
    clippy::format_push_string,
    clippy::match_same_arms,
    clippy::needless_pass_by_value,
    clippy::only_used_in_recursion,
    clippy::map_unwrap_or,
    clippy::unused_self,
    clippy::wildcard_imports
)]
// Casts below implement explicit conversion rules, not implicit host coercions: destination
// checks precede bounded integer casts, and float casts deliberately apply binary rounding.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "semantic numeric conversions between host value kinds in conversio lowering"
)]

use super::*;
use crate::value::round_float_at_slot;
use handroll::Magnus;
use radix_codegen_shared::hints::{self, EndianHint};
use radix_runtime_contract::trap::ConversionTrap;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::IndexExpr;
use radix_types::exact_rational::ExactRational;

use super::rounding::RoundingMode;

/// Copy an already length-checked scalar byte image into an array for native decoding.
///
/// Panics if `bytes.len() != N`; endian readers must check their width before calling.
fn octeti_array<const N: usize>(bytes: &[u8]) -> [u8; N] {
    let mut arr = [0_u8; N];
    arr.copy_from_slice(bytes);
    arr
}

/// Round an exact integer directly to binary16 or bfloat16, then widen its carrier to `f64`.
///
/// Avoids a preliminary `f64` rounding that could change the final tie. Other widths return an
/// internal error; magnitude overflow produces infinity rather than a conversion error.
fn exact_integer_to_narrow_float(
    value: Magnus,
    width: NumericWidth,
    span: Span,
) -> Result<f64, RunnerError> {
    let exact = ExactRational::from_integer(value);
    exact.round_to_width(width).ok_or_else(|| {
        RunnerError::internal(span, "narrow integer conversion requires a float width")
    })
}

/// Convert a dynamic `Float` or signed `Int` payload to a width-specific float carrier.
///
/// Floats round at the requested slot width; `f32`, `f16`, and `bf16` integer targets round
/// directly from the integer to avoid double rounding. All other widths use an `f64` integer
/// cast; callers must select a supported binary float width, since this helper does not validate
/// the family. The result remains `Value::Float` with the rounded value widened to `f64`.
///
/// # Errors
/// Returns a conversion error for any payload other than `Float` or `Int`, including `UInt`.
pub(super) fn extract_float_at_width(
    value: Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    match value {
        Value::Float(v) => Ok(Value::Float(round_float_at_slot(v, width))),
        Value::Int(v) => match width {
            // WHY: one rounding, nearest-even, straight from the integer;
            // going through f64 first would round twice.
            NumericWidth::F32 => Ok(Value::Float(f64::from(v as f32))),
            NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::FloatBits(_) => {
                Ok(Value::Float(exact_integer_to_narrow_float(
                    Magnus::from_i64(v),
                    width,
                    span,
                )?))
            }
            _ => Ok(Value::Float(v as f64)),
        },
        _ => Err(RunnerError::conversion(
            span,
            trap_text::conversion_failed("valor", "fractus"),
        )),
    }
}

/// Format unsigned magnitude digits in base 2, 8, or 16 and zero-pad to exactly `width` bytes.
///
/// Returns `None` for another radix or when the digits exceed the width; zero needs one digit,
/// so width zero never succeeds. Hexadecimal output is lower case and has no prefix.
fn pack_ascii_digits(value: u128, width: usize, radix: u32) -> Option<String> {
    let unpadded = match radix {
        16 => format!("{value:x}"),
        2 => format!("{value:b}"),
        8 => format!("{value:o}"),
        _ => return None,
    };
    if unpadded.len() > width {
        return None;
    }
    Some(format!("{unpadded:0>width$}"))
}

impl<H: super::super::Host + ?Sized> Runner<'_, H> {
    /// Render an admitted scalar, decode UTF-8 bytes, or materialize conversation text.
    ///
    /// `source_ty` determines decimal scaling, declared float display width, and JSON wire output.
    /// JSON requires an object root and uses sorted keys; ordinary booleans use Rust's `true` and
    /// `false` spellings. Byte-valued arrays normalize to bytes before decoding. Conversation text
    /// concatenates every inbound content item, not just the first; an empty successful reply
    /// becomes an empty string. The JSON branch recognizes a direct `Primitive::Json` source;
    /// it does not peel source aliases here. Struct wire keys come from the runner's field-name
    /// metadata, whereas anonymous-record keys use their interned names.
    ///
    /// # Errors
    /// Invalid UTF-8, non-byte array entries, and non-text conversation content use recovery when
    /// supplied. Conversation terminal failures propagate. Invalid decimal carriers, unsupported
    /// values, and JSON validation/rendering errors propagate without using this row's recovery.
    pub(crate) fn convert_to_textus(
        &mut self,
        value: Value,
        source_ty: TypeId,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let Some(width) = decimal_source_width(self.types, source_ty) {
            if let Value::Dec(carrier, scale) = value {
                return Ok(Value::Str(crate::decimal::format(carrier, scale).into()));
            }
            if let Value::DecWide(carrier, scale) = value {
                return Ok(Value::Str(
                    crate::decimal::format_wide(&carrier, scale).into(),
                ));
            }
            return match value {
                Value::Int(value) => Ok(Value::Str(
                    crate::decimal::format(i128::from(value), crate::decimal::STORED_SCALE).into(),
                )),
                Value::Float(value) => {
                    let carrier = decimal_float_carrier(value, width, span)?;
                    Ok(Value::Str(format_decimal_carrier(carrier, width).into()))
                }
                other => Err(super::internal_with_legacy_issue(
                    span,
                    format!("unsupported decimal value for text: {other:?}"),
                    radix_mir_values::runner_issue(&format!(
                        "unsupported_decimal_value_for_textus_{other:?}"
                    )),
                )),
            };
        }
        if matches!(self.types.get(source_ty), Type::Primitive(Primitive::Json)) {
            let value = self.prepare_tensor_escape(value, span)?;
            // JSON text needs the wire renderer, not ordinary display: keys must be quoted
            // and sorted, booleans fixed to JSON spellings, and string leaves escaped.
            if !self.check_json_document(&value, span)? {
                return Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("json", "textus"),
                ));
            }
            return Ok(Value::Str(self.value_to_json_wire(&value, span)?.into()));
        }
        Ok(Value::Str(match value {
            Value::Str(text) => text,
            Value::Ascii(b) => char::from(b).to_string().into(),
            Value::Char(ch) => ch.to_string().into(),
            Value::Int(v) => v.to_string().into(),
            Value::UInt(v) => v.to_string().into(),
            // Preserve exact decimal digits and the sign without an intermediate float conversion.
            Value::BigInt(v) => v.to_string().into(),
            Value::Float(v) => match Self::element_display_width(source_ty, self.types, 0) {
                // Declared narrower float: same repr as `print`/interpolation.
                Some(width) if width != NumericWidth::F64 => {
                    crate::value::display_float_at_width(v, Some(width)).into()
                }
                _ => v.to_string().into(),
            },
            Value::Bool(v) => v.to_string().into(),
            Value::Instant(v) => v.to_rfc3339().into(),
            Value::Conversation(sermo) => {
                return self.materialize_sermo_textus(sermo, recovery, span);
            }
            Value::Bytes(bytes) => {
                return self.decode_textus_octeti(Rc::unwrap_or_clone(bytes), recovery, span);
            }
            Value::Array(items) => {
                // `octeti` is semantically bidirectionally assignable with
                // `lista<numerus<u8>>`. The runner keeps those carriers
                // distinct, so a list assigned into a byte slot must be
                // normalized at this conversion boundary before UTF-8
                // decoding. Backends with a shared byte-vector carrier do
                // not need this representation repair.
                let bytes = items
                    .borrow()
                    .iter()
                    .map(|item| match item {
                        Value::Int(value) => u8::try_from(*value).ok(),
                        Value::UInt(value) => u8::try_from(*value).ok(),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>();
                let Some(bytes) = bytes else {
                    return self.recover_or_fail(recovery, span, trap_text::BYTES_TO_TEXT_FAILED);
                };
                return self.decode_textus_octeti(bytes, recovery, span);
            }
            other => {
                return Err(super::internal_with_legacy_issue(
                    span,
                    format!("unsupported conversion to text from {other:?}"),
                    radix_mir_values::runner_issue(&format!(
                        "unsupported_conversio_to_textus_from_{other:?}"
                    )),
                ));
            }
        }))
    }

    /// Decode the whole byte image as UTF-8, with no lossy replacement or prefix acceptance.
    /// Invalid encoding evaluates recovery if supplied, otherwise returns a conversion error.
    fn decode_textus_octeti(
        &mut self,
        bytes: Vec<u8>,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match String::from_utf8(bytes) {
            Ok(text) => Ok(Value::Str(text.into())),
            Err(_) => self.recover_or_fail(recovery, span, trap_text::BYTES_TO_TEXT_FAILED),
        }
    }

    /// Convert to a numeric width using the semantic source type and explicit conversion hints.
    ///
    /// Unbounded and decimal destinations delegate before ordinary integer handling. Decimal
    /// sources round half-even by default; binary floats truncate by default. A recognized rounding
    /// hint overrides that default before range checking. Text parses exactly through `i128`, with
    /// optional radix hints, so all `u64` magnitudes can be checked without an `f64` bridge.
    /// Successful bounded conversions return `Int` or `UInt` without wrapping or clamping. The
    /// carrier is not uniformly signed or unsigned: a parsed value fitting `i64` uses `Int` even
    /// for an unsigned destination, whereas an unsigned source may retain `UInt`. The semantic
    /// destination type, not the carrier variant, determines the stored width.
    ///
    /// # Errors
    /// Malformed text, non-finite/oversized rounded floats, and integer narrowing failures use
    /// recovery or return a conversion error. Byte sources require a supported endian width and
    /// exact length. Unsupported carriers or missing endian hints are internal errors. Decimal
    /// reduction errors propagate before the destination's range-recovery check. Conversation
    /// reads may execute the producer; a failed first-item read is replaced by recovery if present.
    pub(crate) fn convert_to_numerus_from(
        &mut self,
        value: Value,
        source_ty: TypeId,
        params: &[Symbol],
        width: NumericWidth,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // Unbounded targets must bypass fixed-carrier range checks; their source rules live in
        // `conversio/inf.rs`.
        if width.is_unbounded() {
            return self.convert_to_inf(value, source_ty, params, recovery, span);
        }
        if width.is_decimal() {
            return self.convert_to_decimal(value, source_ty, width, recovery, span);
        }
        if let Some(source_width) = decimal_source_width(self.types, source_ty) {
            return self.convert_decimal_to_integer(
                value,
                source_width,
                width,
                self.rounding_hint(params),
                recovery,
                span,
            );
        }
        match value {
            // Canonical `Magnus` values are outside both 64-bit carriers: wide widths (`> 64`)
            // admit those inside their range, while <=64-bit widths fail closed.
            Value::BigInt(big) => {
                if width.contains_magnus(&big) {
                    Ok(crate::inf::from_magnus((*big).clone()))
                } else {
                    self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_out_of_range("numerus", "numerus"),
                    )
                }
            }
            Value::Str(text) if width.is_wide_int() => {
                let radix = match self.numerus_radix(params) {
                    Some(2) => handroll::Radix::Bin,
                    Some(8) => handroll::Radix::Oct,
                    Some(16) => handroll::Radix::Hex,
                    _ => handroll::Radix::Dec,
                };
                match handroll::Magnus::parse_radix(&text, radix) {
                    Ok(parsed) if width.contains_magnus(&parsed) => {
                        Ok(crate::inf::from_magnus(parsed))
                    }
                    Ok(_) => self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE,
                    ),
                    Err(_) => self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::TEXTUS_TO_NUMERUS_CONVERSION_FAILED,
                    ),
                }
            }
            Value::Str(text) => match self.parse_textus_numerus(&text, params) {
                // Parsing into the wider carrier must not admit text outside the destination
                // width, but must preserve the unsigned upper half through `u64::MAX`.
                Ok(v) if exact_fits_width(v, width) => Ok(exact_numerus_value(v)),
                Ok(_) => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE,
                ),
                Err(_) => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::TEXTUS_TO_NUMERUS_CONVERSION_FAILED,
                ),
            },
            // Check after rounding: a fraction outside a bound can round into range, while
            // non-finite values must never reach Rust's saturating float-to-integer cast.
            Value::Float(v) => {
                let rounded = self.float_rounding(params, v);
                if float_truncation_fits_width(rounded, width) {
                    Ok(float_to_numerus_width(rounded, width))
                } else {
                    self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_out_of_range("fractus", "numerus"),
                    )
                }
            }
            Value::Bool(v) => Ok(Value::Int(if v { 1 } else { 0 })),
            Value::Int(v) => {
                // The runtime carrier is wider than many destination slots. Check magnitude
                // here rather than leaving an out-of-range value for a later store to repair.
                if !numerus_fits_width(v, width) {
                    return self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_out_of_range("numerus", "numerus"),
                    );
                }
                Ok(Value::Int(v))
            }
            Value::UInt(v) if width.is_wide_int() => Ok(Value::UInt(v)),
            Value::UInt(v) if width.is_unsigned_int() => {
                let (_, hi) = int_width_range(width);
                if v as u128 <= hi as u128 {
                    Ok(Value::UInt(v))
                } else {
                    self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_out_of_range("numerus", "numerus"),
                    )
                }
            }
            Value::UInt(v) => match i64::try_from(v) {
                Ok(v) if numerus_fits_width(v, width) => Ok(Value::Int(v)),
                _ => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_out_of_range("numerus", "numerus"),
                ),
            },
            Value::Conversation(sermo) => match self.sermo_first_item(&sermo, span) {
                Ok(value) => {
                    self.convert_to_numerus_from(value, source_ty, params, width, recovery, span)
                }
                Err(_) if recovery.is_some() => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_failed("sermo", "numerus"),
                ),
                Err(error) => Err(error),
            },
            Value::Bytes(bytes) => {
                self.convert_octeti_endian_numerus(&bytes, params, width, recovery, span)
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

    /// Produce the stored scale-eight decimal carrier, rounding half-even at this boundary.
    ///
    /// Source type distinguishes an existing decimal carrier from an integer needing scaling.
    /// Text and float display text share the decimal parser; exact `Dec` intermediates use the
    /// decimal store helper. Parse/range errors use recovery, but unsupported carriers and errors
    /// while obtaining a conversation's first item propagate directly.
    fn convert_to_decimal(
        &mut self,
        value: Value,
        source_ty: TypeId,
        target_width: NumericWidth,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let source_width = decimal_source_width(self.types, source_ty);
        let result = match value {
            Value::Int(value) => match source_width {
                Some(_) => crate::decimal::store_carrier_for_width(
                    i128::from(value),
                    crate::decimal::STORED_SCALE,
                    target_width,
                )
                .ok_or(DecimalTextError::OutOfRange),
                None => decimal_integer_to_carrier(i128::from(value), target_width),
            },
            Value::UInt(value) => decimal_integer_to_carrier(i128::from(value), target_width),
            // A canonical bignum exceeds even the unscaled 64-bit carriers, hence also the
            // smaller numeric range of any stored decimal.
            Value::BigInt(_) => Err(DecimalTextError::OutOfRange),
            // An exact intermediate or parameterized decimal lands at `target_width`: half-even, range-checked.
            Value::Dec(..) | Value::DecWide(..) => {
                crate::decimal::store_value_for_width(&value, target_width)
                    .ok_or(DecimalTextError::OutOfRange)
            }
            Value::Float(value) => decimal_text_to_carrier(&value.to_string(), target_width),
            Value::Str(text) => decimal_text_to_carrier(&text, target_width),
            Value::Conversation(sermo) => {
                let value = self.sermo_first_item(&sermo, span)?;
                return self.convert_to_decimal(value, source_ty, target_width, recovery, span);
            }
            other => {
                return Err(super::internal_with_legacy_issue(
                    span,
                    format!("unsupported conversion to decimal from {other:?}"),
                    radix_mir_values::runner_issue(&format!(
                        "unsupported_conversio_to_decimal_from_{other:?}"
                    )),
                ));
            }
        };
        match result {
            Ok(value) => Ok(crate::decimal::stored_value(value, target_width)),
            Err(DecimalTextError::Invalid) => self.recover_or_fail(
                recovery,
                span,
                trap_text::TEXTUS_TO_NUMERUS_CONVERSION_FAILED,
            ),
            Err(DecimalTextError::OutOfRange) => self.recover_or_fail(
                recovery,
                span,
                trap_text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE,
            ),
        }
    }

    /// Reduce a decimal value to an `i128` integer under the supplied rounding mode.
    ///
    /// `source_width` must be decimal for stored `Int` or legacy `Float` carriers. A `Dec` uses
    /// its own scale; a conversation supplies its first item. No destination policy is applied.
    ///
    /// # Errors
    /// Returns conversion errors for failed parsing, scale factors, or quotient rounding, and
    /// internal errors for invalid widths/carriers. Conversation failures propagate unchanged.
    pub(super) fn decimal_integer_value(
        &mut self,
        value: Value,
        source_width: NumericWidth,
        mode: RoundingMode,
        span: Span,
    ) -> Result<i128, RunnerError> {
        let rounding_code = match mode {
            RoundingMode::Floor => 0,
            RoundingMode::Ceil => 1,
            RoundingMode::HalfEven => 2,
            RoundingMode::Trunc => 3,
        };
        let rounded_decimal = match &value {
            Value::Dec(carrier, scale) => {
                Some(if let Some(factor) = crate::decimal::pow10(*scale) {
                    mode.round_quotient(*carrier, factor)
                } else {
                    crate::decimal::round_wide_to_i128(
                        &handroll::Magnus::from_i128(*carrier),
                        *scale,
                        rounding_code,
                    )
                })
            }
            Value::DecWide(carrier, scale) => Some(crate::decimal::round_wide_to_i128(
                carrier,
                *scale,
                rounding_code,
            )),
            _ => None,
        };
        if let Some(rounded) = rounded_decimal {
            return rounded.ok_or_else(|| {
                RunnerError::conversion(span, trap_text::conversion_failed("decimal", "numerus"))
            });
        }
        let (raw, scale) = match value {
            Value::Int(value) => (
                i128::from(value),
                crate::decimal::pow10(crate::decimal::STORED_SCALE).ok_or_else(|| {
                    RunnerError::internal(span, "decimal conversion requires decimal width")
                })?,
            ),
            Value::Float(value) => {
                let scale = decimal_scale_factor(source_width).ok_or_else(|| {
                    RunnerError::internal(span, "decimal conversion requires decimal width")
                })?;
                (
                    i128::from(decimal_float_carrier(value, source_width, span)?),
                    scale,
                )
            }
            Value::Conversation(sermo) => {
                let value = self.sermo_first_item(&sermo, span)?;
                return self.decimal_integer_value(value, source_width, mode, span);
            }
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("unsupported decimal conversion from {other:?}"),
                ));
            }
        };
        mode.round_quotient(raw, scale).ok_or_else(|| {
            RunnerError::conversion(span, trap_text::conversion_failed("decimal", "numerus"))
        })
    }

    /// Apply optional rounding (half-even by default), then check the destination integer range.
    /// Range failures use recovery; errors reducing the decimal are propagated before that check.
    fn convert_decimal_to_integer(
        &mut self,
        value: Value,
        source_width: NumericWidth,
        target_width: NumericWidth,
        mode: Option<RoundingMode>,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // A decimal with no `via` rounding keeps the half-even default.
        let mode = mode.unwrap_or(RoundingMode::HalfEven);
        let rounded = self.decimal_integer_value(value, source_width, mode, span)?;
        let (lo, hi) = int_width_range(target_width);
        if !(lo..=hi).contains(&rounded) {
            return self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_out_of_range("decimal", "numerus"),
            );
        }
        if target_width.is_unsigned_int() {
            return u64::try_from(rounded).map(Value::UInt).map_err(|_| {
                RunnerError::conversion(
                    span,
                    trap_text::conversion_out_of_range("decimal", "numerus"),
                )
            });
        }
        i64::try_from(rounded).map(Value::Int).map_err(|_| {
            RunnerError::conversion(
                span,
                trap_text::conversion_out_of_range("decimal", "numerus"),
            )
        })
    }

    /// Decode exactly one 16-, 32-, or 64-bit signed/unsigned integer in explicit byte order.
    /// Missing hints are internal errors; unsupported widths and length mismatches use recovery.
    fn convert_octeti_endian_numerus(
        &mut self,
        bytes: &[u8],
        params: &[Symbol],
        width: NumericWidth,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(endian) = self.endian_hint(params) else {
            return Err(super::internal_with_legacy_issue(
                span,
                "unsupported conversion to integer from list<b8>",
                "runner_unsupported_conversio_to_numerus_from_list_b8".to_owned(),
            ));
        };
        let need = match width {
            NumericWidth::I16 | NumericWidth::U16 => 2,
            NumericWidth::I32 | NumericWidth::U32 => 4,
            NumericWidth::I64 | NumericWidth::U64 => 8,
            _ => {
                return self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::BYTES_ENDIAN_WIDTH_UNSUPPORTED,
                );
            }
        };
        if bytes.len() != need {
            return self.recover_or_fail(recovery, span, trap_text::BYTES_ENDIAN_WIDTH_MISMATCH);
        }
        match (width, endian) {
            (NumericWidth::I16, EndianHint::Be) => Ok(Value::Int(i64::from(i16::from_be_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::I16, EndianHint::Le) => Ok(Value::Int(i64::from(i16::from_le_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::I32, EndianHint::Be) => Ok(Value::Int(i64::from(i32::from_be_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::I32, EndianHint::Le) => Ok(Value::Int(i64::from(i32::from_le_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::I64, EndianHint::Be) => {
                Ok(Value::Int(i64::from_be_bytes(octeti_array(bytes))))
            }
            (NumericWidth::I64, EndianHint::Le) => {
                Ok(Value::Int(i64::from_le_bytes(octeti_array(bytes))))
            }
            (NumericWidth::U16, EndianHint::Be) => Ok(Value::UInt(u64::from(u16::from_be_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::U16, EndianHint::Le) => Ok(Value::UInt(u64::from(u16::from_le_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::U32, EndianHint::Be) => Ok(Value::UInt(u64::from(u32::from_be_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::U32, EndianHint::Le) => Ok(Value::UInt(u64::from(u32::from_le_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::U64, EndianHint::Be) => {
                Ok(Value::UInt(u64::from_be_bytes(octeti_array(bytes))))
            }
            (NumericWidth::U64, EndianHint::Le) => {
                Ok(Value::UInt(u64::from_le_bytes(octeti_array(bytes))))
            }
            _ => self.recover_or_fail(recovery, span, trap_text::BYTES_ENDIAN_WIDTH_UNSUPPORTED),
        }
    }

    /// Resolve an endian hint through the shared hint classifier and this runner's interner.
    /// `None` means no recognized endian hint, not an implicit native byte order.
    fn endian_hint(&self, params: &[Symbol]) -> Option<EndianHint> {
        hints::endian_hint(params, |param| {
            hints::classify(self.interner.resolve(*param))
        })
    }

    /// A float rounded by the `via` clause (`trunc` when none is named).
    fn float_rounding(&self, params: &[Symbol], value: f64) -> f64 {
        self.rounding_hint(params)
            .unwrap_or(RoundingMode::Trunc)
            .round_float(value)
    }

    /// A float source whose rounded value is NaN or infinite has no integer.
    fn float_fails_rounding(&self, value: &Value, params: &[Symbol]) -> bool {
        matches!(value, Value::Float(v) if !self.float_rounding(params, *v).is_finite())
    }

    /// Obtain the bounded integer carrier used by wrapping, saturating, and ranged policies.
    ///
    /// Decimal sources round with their decimal default or hint; binary floats round and cast to
    /// `i128`, saturating at its bounds. Callers must reject non-finite floats first. The modular
    /// float path bypasses this helper to retain exact low bits of very large finite floats.
    /// Unsupported carriers are internal errors; decimal reduction failures propagate.
    fn policy_word_source_value(
        &mut self,
        value: Value,
        source_ty: TypeId,
        params: &[Symbol],
        span: Span,
    ) -> Result<i128, RunnerError> {
        if let Some(source_width) = decimal_source_width(self.types, source_ty) {
            let mode = self.rounding_hint(params).unwrap_or(RoundingMode::HalfEven);
            return self.decimal_integer_value(value, source_width, mode, span);
        }
        match value {
            Value::Int(value) => Ok(i128::from(value)),
            Value::UInt(value) => Ok(i128::from(value)),
            // `fractus ↦ wrapping<W>` / `saturating<W>`: the `via` rounding
            // makes the integer (the callers fail NaN and infinity first); a
            // magnitude beyond i128 saturates there and the policy word then
            // clamps or reduces it like any large integer.
            Value::Float(value) => Ok(self.float_rounding(params, value) as i128),
            _ => Err(RunnerError::internal(
                span,
                "wrapping/saturating conversion requires an integer value",
            )),
        }
    }

    /// Reduce an integer or rounded finite float modulo the destination width's power of two.
    ///
    /// `width` must be an admitted modular-word width. Bignums and large floats retain their exact
    /// low bits instead of first saturating through `i128`. Binary floats default to truncation;
    /// decimals default to half-even. A `Float` carrier takes the binary-float path before
    /// source-type reduction; other admitted carriers use `policy_word_source_value`. Integer
    /// magnitude alone does not cause failure.
    ///
    /// # Errors
    /// Non-finite floats use recovery or return a conversion error. Decimal reduction failures
    /// propagate; unsupported source carriers are internal errors.
    pub(crate) fn convert_to_modular_word(
        &mut self,
        value: Value,
        source_ty: TypeId,
        width: NumericWidth,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // Reduce the bignum before any bounded-carrier extraction could saturate its magnitude.
        if let Value::BigInt(big) = &value {
            return Ok(crate::inf::wrap_to_width(big, width));
        }
        if self.float_fails_rounding(&value, params) {
            return self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_out_of_range("fractus", "numerus"),
            );
        }
        // A float source reduces by its exact integer value: narrowing it
        // through `i128` first would saturate a huge magnitude before the ring.
        if let Value::Float(float) = value {
            return Ok(modular_word_float_result(
                self.float_rounding(params, float),
                width,
            ));
        }
        let exact = self.policy_word_source_value(value, source_ty, params, span)?;
        Ok(modular_word_result(exact, width))
    }

    /// Clamp an integer or rounded finite float to the destination word's bounds.
    ///
    /// `width` must be an admitted saturating-word width. A bignum is clamped without truncating
    /// its magnitude; other carriers use `policy_word_source_value` before clamping.
    ///
    /// # Errors
    /// Non-finite floats use recovery or return a conversion error. Decimal reduction failures
    /// propagate; unsupported carriers are internal errors. Integer magnitude alone cannot fail.
    pub(crate) fn convert_to_saturating_word(
        &mut self,
        value: Value,
        source_ty: TypeId,
        width: NumericWidth,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // Compare the whole bignum before choosing a bound, not a truncated machine word.
        if let Value::BigInt(big) = &value {
            return Ok(crate::inf::clamp_to_width(big, width));
        }
        if self.float_fails_rounding(&value, params) {
            return self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_out_of_range("fractus", "numerus"),
            );
        }
        let exact = self.policy_word_source_value(value, source_ty, params, span)?;
        Ok(saturating_word_result(exact, width))
    }

    /// Convert into the inclusive integer range from `lo` through `hi` under the declared policy.
    ///
    /// The caller must supply an ordered range fitting `width`. Trapping first checks the bare
    /// numeric width, then the range. Wrapping and saturating use whole bignums directly; other
    /// sources use the bounded `i128` policy carrier before reduction or clamping. Unlike a bare
    /// modular word, a ranged wrapping destination therefore reduces very large float sources
    /// only after the float-to-`i128` cast has saturated.
    ///
    /// # Errors
    /// Trapping conversion/range failures and non-finite policy inputs use recovery when supplied.
    /// Decimal reduction errors and unsupported carriers propagate without range recovery. The
    /// wrapping/saturating policies do not make an unsupported or non-finite source infallible.
    ///
    /// # Panics
    /// With arithmetic overflow checks enabled, ranged wrapping can panic if subtracting `lo`
    /// from the `i128` policy carrier overflows; the delegated range helper uses unchecked
    /// subtraction. An invalid range can also panic during clamping or modular reduction.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_to_ranged_int(
        &mut self,
        value: Value,
        source_ty: TypeId,
        policy: radix_types::IntPolicy,
        width: NumericWidth,
        range: (i128, i128),
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        use radix_types::IntPolicy;
        let (lo, hi) = range;
        if policy == IntPolicy::Trapping {
            let converted =
                match self.convert_to_numerus_from(value, source_ty, params, width, None, span) {
                    Ok(converted) => converted,
                    Err(error) if error.is_conversion_failure() => {
                        return self.recover_or_fail(recovery, span, error.message);
                    }
                    Err(error) => return Err(error),
                };
            return match crate::exact_int::int_value(&converted) {
                Some(exact) if (lo..=hi).contains(&exact) => Ok(converted),
                _ => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_out_of_range("numerus", "numerus"),
                ),
            };
        }
        if let Value::BigInt(big) = &value {
            return Ok(match policy {
                IntPolicy::Wrapping => crate::store::ranged_big_wrap(big, width, lo, hi),
                _ => crate::store::ranged_big_clamp(big, width, lo, hi),
            });
        }
        if self.float_fails_rounding(&value, params) {
            return self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_out_of_range("fractus", "numerus"),
            );
        }
        let exact = self.policy_word_source_value(value, source_ty, params, span)?;
        Ok(crate::store::ranged_carrier(
            match policy {
                IntPolicy::Wrapping => crate::store::ranged_wrap(exact, lo, hi),
                _ => exact.clamp(lo, hi),
            },
            width,
        ))
    }

    /// Convert to the bare float width and apply the destination float policy.
    ///
    /// Saturating float cells clamp to `[min_finite, max_finite]` and reject NaN, matching
    /// `saturating<W, W.min_finite … W.max_finite>`. The numeric value saturates before the
    /// destination width rounds it, so a finite value the bare format cannot encode clamps
    /// instead of becoming NaN. Trapping cells reject NaN and values that are infinite after
    /// slot-width rounding. `width` must be a supported binary float width.
    ///
    /// # Errors
    /// Propagates bare conversion failures. If the final trapping policy rejects a result, it
    /// evaluates recovery when supplied; without recovery it returns the internal numeric-overflow
    /// trap, not a conversion error. Recovery produced by the bare conversion is subject to this
    /// final policy check too; recovery returned by the final check is not checked again.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_to_policy_float(
        &mut self,
        value: Value,
        source_ty: TypeId,
        policy: FloatPolicy,
        width: NumericWidth,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if policy == FloatPolicy::Saturating {
            // Saturate the numeric value before the destination width rounds it: a bare
            // width rounds a finite value the format cannot encode (a negative on S = 0,
            // zero/underflow on M = 0) to NaN, which the policy would then trap instead of
            // clamping.
            return match value {
                Value::Float(float) => self.saturating_policy_float(float, width, recovery, span),
                // A byte image is decoded at the destination width (four or eight bytes)
                // and is already a bare float value.
                Value::Bytes(_) => {
                    let converted = self
                        .convert_to_fractus_from(value, source_ty, params, width, recovery, span)?;
                    match converted {
                        Value::Float(float) => {
                            self.saturating_policy_float(float, width, recovery, span)
                        }
                        other => Ok(other),
                    }
                }
                // Integer carriers of integer sources (decimal sources share the `Int`
                // carrier but hold a scaled coefficient, so they take the generic path).
                Value::Int(v) if decimal_source_width(self.types, source_ty).is_none() => self
                    .saturating_policy_integer(Magnus::from_i64(v), v < 0, width, span)
                    .map(Value::Float),
                Value::UInt(v) if decimal_source_width(self.types, source_ty).is_none() => self
                    .saturating_policy_integer(Magnus::from_u64(v), false, width, span)
                    .map(Value::Float),
                // Text, decimal, boolean and unbounded-integer sources parse to an
                // `f64` carrier, then the saturating rounding narrows it once.
                other => {
                    let converted = self.convert_to_fractus_from(
                        other,
                        source_ty,
                        params,
                        NumericWidth::F64,
                        recovery,
                        span,
                    )?;
                    match converted {
                        Value::Float(float) => {
                            self.saturating_policy_float(float, width, recovery, span)
                        }
                        converted => Ok(converted),
                    }
                }
            };
        }
        if policy == FloatPolicy::Trapping
            && let Value::Float(float) = value
            && trapping_float_store_fails(float, width)
        {
            return match recovery {
                Some(recovery) => self.eval_recovery(recovery, span),
                None => Err(RunnerError::internal(span, trap_text::NUMERUS_OVERFLOW)),
            };
        }
        let converted =
            self.convert_to_fractus_from(value, source_ty, params, width, recovery, span)?;
        if policy == FloatPolicy::Trapping
            && let Value::Float(float) = converted
            && trapping_float_store_fails(float, width)
        {
            return match recovery {
                Some(recovery) => self.eval_recovery(recovery, span),
                None => Err(RunnerError::internal(span, trap_text::NUMERUS_OVERFLOW)),
            };
        }
        Ok(converted)
    }

    /// Saturate an exact integer into `width` without a lossy `f64` pre-check.
    ///
    /// Exact rounding (one nearest-even step straight from the integer) yields a value outside
    /// the finite range, or NaN when the format cannot encode the result (overflow on an
    /// exponent-only or unsigned format, a negative on `S = 0`, zero on `M = 0`); every such
    /// case clamps toward the integer's sign, exactly as `saturating<W, min_finite … max_finite>`.
    fn saturating_policy_integer(
        &self,
        value: Magnus,
        negative: bool,
        width: NumericWidth,
        span: Span,
    ) -> Result<f64, RunnerError> {
        let format = width
            .float_format()
            .ok_or_else(|| RunnerError::internal(span, "float policy requires a float width"))?;
        if !format.is_signed() && negative {
            return Ok(format.min_finite());
        }
        if format.is_exponent_only() && value.is_zero() {
            return Ok(format.min_positive());
        }
        let rounded = exact_integer_to_narrow_float(value, width, span)?;
        if rounded.is_nan() || rounded.is_infinite() {
            return Ok(if negative {
                format.min_finite()
            } else {
                format.max_finite()
            });
        }
        Ok(format.finite_saturating_round_f64(rounded))
    }

    /// Apply the unranged `saturating<width>` policy to an already-converted numeric value:
    /// NaN has no ordered position and traps; every other value clamps to the finite range.
    fn saturating_policy_float(
        &mut self,
        float: f64,
        width: NumericWidth,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if float.is_nan() {
            return match recovery {
                Some(recovery) => self.eval_recovery(recovery, span),
                None => Err(RunnerError::internal_with_issue(
                    span,
                    format!(
                        "NaN does not fit in `saturating<{}>`",
                        width.faber_spelling("float")
                    ),
                    "runner_float_store_policy",
                )),
            };
        }
        Ok(Value::Float(crate::value::saturating_float_at_slot(
            float, width,
        )))
    }

    /// Drain a conversation's inbound items and return `Value::Unit`.
    ///
    /// # Errors
    /// Non-conversation sources are internal errors. Conversation execution or terminal failures
    /// propagate without recovery; successful conversion may have executed the whole producer.
    pub(crate) fn convert_to_vacuum(
        &mut self,
        value: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Value::Conversation(sermo) = value else {
            return Err(super::internal_with_legacy_issue(
                span,
                "unsupported conversion to void",
                "runner_unsupported_conversio_to_vacuum".to_owned(),
            ));
        };
        self.sermo_items(&sermo, span)?;
        Ok(Value::Unit)
    }

    /// Parse signed integer text exactly in the first hinted radix, or decimal by default.
    /// Parsing errors include malformed digits and values beyond the temporary `i128` carrier;
    /// destination-width checking is the caller's responsibility.
    fn parse_textus_numerus(
        &self,
        text: &str,
        params: &[Symbol],
    ) -> Result<i128, std::num::ParseIntError> {
        match self.numerus_radix(params) {
            Some(radix) => i128::from_str_radix(text, radix),
            None => text.parse::<i128>(),
        }
    }

    /// Return base 16, 2, or 8 for the first recognized radix hint in parameter order.
    ///
    /// Accepts `hex`, `bin`, and `oct`. Symbols use this runner's interner;
    /// an empty list or unrelated hints return `None`, allowing the caller's decimal default.
    pub(super) fn numerus_radix(&self, params: &[Symbol]) -> Option<u32> {
        params
            .iter()
            .find_map(|param| match self.interner.resolve(*param) {
                "hex" => Some(16),
                "bin" => Some(2),
                "oct" => Some(8),
                _ => None,
            })
    }

    /// Compatibility entry point forwarding to `convert_to_fractus_from` with `TypeId(0)`.
    ///
    /// The source metadata at that ID is not verified by this wrapper. Callers needing decimal or
    /// unbounded-source behavior must provide the actual semantic source type through the typed
    /// entry point. Effects are those of `convert_to_fractus_from`.
    ///
    /// # Errors
    /// Propagates the typed entry point's conversion and internal errors without translation;
    /// this wrapper does not add a recovery boundary.
    #[allow(dead_code)]
    pub(crate) fn convert_to_fractus(
        &mut self,
        value: Value,
        params: &[Symbol],
        width: NumericWidth,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        self.convert_to_fractus_from(value, TypeId(0), params, width, recovery, span)
    }

    /// Convert an admitted source to a float carried in `f64`, with width-specific handling.
    ///
    /// Integer-to-`f32` and integer-to-half conversions round directly from the integer. Text
    /// parses through `f64`, then narrows; existing floats round at slot width. Decimal sources
    /// divide the scaled carrier in `f64` and use an `f32` round trip for every non-`f64` width;
    /// this branch does not round decimals to `f16` or `bf16` itself. Unbounded integer sources
    /// delegate to `inf::to_float`. Overflow may produce infinity; a trapping destination's policy
    /// check belongs to `convert_to_policy_float`. Rounding hints for float-to-integer conversion
    /// do not affect these float results; byte sources use the endian hint instead.
    ///
    /// # Errors
    /// Text parse failures and endian byte-width/length failures use recovery when supplied.
    /// Unsupported carriers, absent byte hints, bad decimal scales, and conversation read failures
    /// propagate without that recovery. Byte decoding supports `f32` and `f64` only.
    pub(crate) fn convert_to_fractus_from(
        &mut self,
        value: Value,
        source_ty: TypeId,
        params: &[Symbol],
        width: NumericWidth,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let Value::Conversation(sermo) = value {
            let value = self.sermo_first_item(&sermo, span)?;
            return self.convert_to_fractus_from(value, source_ty, params, width, recovery, span);
        }
        if let Some(source_width) = decimal_source_width(self.types, source_ty) {
            if matches!(value, Value::DecWide(..))
                || matches!(value, Value::Dec(_, scale) if scale > 38)
            {
                let rendered = crate::decimal::format_value(&value).ok_or_else(|| {
                    RunnerError::internal(
                        span,
                        format!("unsupported decimal conversion from {value:?}"),
                    )
                })?;
                let parsed = rendered.parse::<f64>().map_err(|_| {
                    RunnerError::internal(span, "decimal to float conversion failed")
                })?;
                let value = if matches!(width, NumericWidth::F64) {
                    parsed
                } else {
                    parsed as f32 as f64
                };
                return Ok(Value::Float(value));
            }
            let (carrier, scale) = match value {
                Value::Int(value) => {
                    let scale =
                        crate::decimal::pow10(crate::decimal::STORED_SCALE).ok_or_else(|| {
                            RunnerError::internal(span, "decimal conversion requires decimal width")
                        })?;
                    (i128::from(value), scale)
                }
                Value::Dec(carrier, scale) => (
                    carrier,
                    crate::decimal::pow10(scale).ok_or_else(|| {
                        RunnerError::internal(span, "decimal conversion scale out of range")
                    })?,
                ),
                Value::Float(value) => {
                    let scale = decimal_scale_factor(source_width).ok_or_else(|| {
                        RunnerError::internal(span, "decimal conversion requires decimal width")
                    })?;
                    (
                        i128::from(decimal_float_carrier(value, source_width, span)?),
                        scale,
                    )
                }
                other => {
                    return Err(RunnerError::internal(
                        span,
                        format!("unsupported decimal conversion from {other:?}"),
                    ));
                }
            };
            let value = (carrier as f64) / (scale as f64);
            let value = if matches!(width, NumericWidth::F64) {
                value
            } else {
                value as f32 as f64
            };
            return Ok(Value::Float(value));
        }
        // The semantic unbounded type matters even when the value fits a machine carrier:
        // it must use the same width-specific exact rounding as the bignum representation.
        let inf_source = matches!(value, Value::BigInt(_))
            || (matches!(value, Value::Int(_) | Value::UInt(_))
                && self.prepared.width_facts.effective(self.types, source_ty)
                    == Some(NumericWidth::Inf));
        if inf_source && let Some(big) = crate::inf::to_magnus(&value) {
            return Ok(Value::Float(crate::inf::to_float(&big, width)));
        }
        let value = match value {
            Value::Bytes(bytes) => {
                if self.endian_hint(params).is_some() {
                    return self
                        .convert_octeti_endian_fractus(&bytes, params, width, recovery, span);
                }
                return Err(super::internal_with_legacy_issue(
                    span,
                    "unsupported conversion to float from list<b8>",
                    "runner_unsupported_conversio_to_fractus_from_list_b8".to_owned(),
                ));
            }
            other => other,
        };
        match value {
            // Text parses as `f64` then narrows: double rounding for `f16`,
            // `bf16` and `f32` is accepted for text sources.
            Value::Str(text) => match text.parse::<f64>() {
                Ok(v)
                    if matches!(
                        width,
                        NumericWidth::F16
                            | NumericWidth::BF16
                            | NumericWidth::F32
                            | NumericWidth::FloatBits(_)
                    ) =>
                {
                    Ok(Value::Float(round_float_at_slot(v, width)))
                }
                Ok(v) => Ok(Value::Float(v)),
                Err(_) => self.recover_or_fail_conversion(
                    recovery,
                    span,
                    &ConversionTrap::failed("textus", "fractus"),
                ),
            },
            // `int ↦ f32` rounds once, nearest-even, straight from the
            // integer: going through `f64` first would round twice and can
            // land on a tie that the exact value is not on.
            Value::Int(v) if matches!(width, NumericWidth::F32) => {
                Ok(Value::Float(f64::from(v as f32)))
            }
            Value::UInt(v) if matches!(width, NumericWidth::F32) => {
                Ok(Value::Float(f64::from(v as f32)))
            }
            Value::Int(v)
                if matches!(
                    width,
                    NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::FloatBits(_)
                ) =>
            {
                Ok(Value::Float(exact_integer_to_narrow_float(
                    Magnus::from_i64(v),
                    width,
                    span,
                )?))
            }
            Value::UInt(v)
                if matches!(
                    width,
                    NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::FloatBits(_)
                ) =>
            {
                Ok(Value::Float(exact_integer_to_narrow_float(
                    Magnus::from_u64(v),
                    width,
                    span,
                )?))
            }
            Value::Int(v) => Ok(Value::Float(v as f64)),
            Value::UInt(v) => Ok(Value::Float(v as f64)),
            Value::Bool(v) => Ok(Value::Float(if v { 1.0 } else { 0.0 })),
            // Float sources round directly to the requested binary format;
            // overflow is ±inf (IEEE), nothing clamps.
            Value::Float(v)
                if matches!(
                    width,
                    NumericWidth::F16
                        | NumericWidth::BF16
                        | NumericWidth::F32
                        | NumericWidth::FloatBits(_)
                ) =>
            {
                Ok(Value::Float(round_float_at_slot(v, width)))
            }
            Value::Float(v) => Ok(Value::Float(v)),
            other => Err(super::internal_with_legacy_issue(
                span,
                format!("unsupported conversion to float from {other:?}"),
                radix_mir_values::runner_issue(&format!(
                    "unsupported_conversio_to_fractus_from_{other:?}"
                )),
            )),
        }
    }

    /// Interpret a four- or eight-byte IEEE image in the explicit byte order, without parsing.
    /// Missing hints are internal errors; unsupported widths and wrong lengths use recovery.
    /// NaN and infinity bit patterns are accepted as bare float results.
    fn convert_octeti_endian_fractus(
        &mut self,
        bytes: &[u8],
        params: &[Symbol],
        width: NumericWidth,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(endian) = self.endian_hint(params) else {
            return Err(super::internal_with_legacy_issue(
                span,
                "unsupported conversion to float from list<b8>",
                "runner_unsupported_conversio_to_fractus_from_list_b8".to_owned(),
            ));
        };
        let need = match width {
            NumericWidth::F32 => 4,
            NumericWidth::F64 => 8,
            _ => {
                return self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::BYTES_ENDIAN_WIDTH_UNSUPPORTED,
                );
            }
        };
        if bytes.len() != need {
            return self.recover_or_fail(recovery, span, trap_text::BYTES_ENDIAN_WIDTH_MISMATCH);
        }
        match (width, endian) {
            (NumericWidth::F32, EndianHint::Be) => Ok(Value::Float(f64::from(f32::from_be_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::F32, EndianHint::Le) => Ok(Value::Float(f64::from(f32::from_le_bytes(
                octeti_array(bytes),
            )))),
            (NumericWidth::F64, EndianHint::Be) => {
                Ok(Value::Float(f64::from_be_bytes(octeti_array(bytes))))
            }
            (NumericWidth::F64, EndianHint::Le) => {
                Ok(Value::Float(f64::from_le_bytes(octeti_array(bytes))))
            }
            _ => self.recover_or_fail(recovery, span, trap_text::BYTES_ENDIAN_WIDTH_UNSUPPORTED),
        }
    }

    /// Parse an exact display-token boolean word or compute numeric truthiness.
    ///
    /// Text matches this runner's `true_`/`false_` display tokens without whitespace or case
    /// folding. Numeric zero (including either float zero) is false; other numeric values are true,
    /// including NaN. Canonical bignums are nonzero. False numeric values evaluate recovery when
    /// supplied, but a parsed false word or an existing `Bool(false)` returns false directly.
    ///
    /// # Errors
    /// Unrecognized text uses recovery or returns a conversion error. Unsupported carriers are
    /// internal errors. Conversation first-item failures use recovery if present, else propagate.
    pub(crate) fn convert_to_bivalens(
        &mut self,
        value: Value,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match value {
            Value::Str(text) => {
                // Text is parsed, not treated as nonempty-string truthiness. Clone the tokens
                // before a failure path needs a mutable borrow of the runner for recovery.
                let (true_word, false_word) = {
                    let tokens = self.display_tokens();
                    (tokens.true_.clone(), tokens.false_.clone())
                };
                if text.as_str() == true_word {
                    Ok(Value::Bool(true))
                } else if text.as_str() == false_word {
                    Ok(Value::Bool(false))
                } else {
                    self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_failed("text", "bivalens"),
                    )
                }
            }
            Value::Int(v) => self.bivalens_from_scalar_truthiness(v != 0, recovery, span),
            Value::UInt(v) => self.bivalens_from_scalar_truthiness(v != 0, recovery, span),
            // Canonical `Magnus` is never zero.
            Value::BigInt(_) => self.bivalens_from_scalar_truthiness(true, recovery, span),
            Value::Float(v) => self.bivalens_from_scalar_truthiness(v != 0.0, recovery, span),
            Value::Bool(v) => Ok(Value::Bool(v)),
            Value::Conversation(sermo) => match self.sermo_first_item(&sermo, span) {
                Ok(value) => self.convert_to_bivalens(value, recovery, span),
                Err(_) if recovery.is_some() => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_failed("sermo", "bivalens"),
                ),
                Err(error) => Err(error),
            },
            other => Err(super::internal_with_legacy_issue(
                span,
                format!("unsupported conversion to bool from {other:?}"),
                radix_mir_values::runner_issue(&format!(
                    "unsupported_conversio_to_bivalens_from_{other:?}"
                )),
            )),
        }
    }

    /// Map scalar truthiness to `bivalens`, honoring `⊥` default on falsy inputs.
    fn bivalens_from_scalar_truthiness(
        &mut self,
        truthy: bool,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if truthy {
            return Ok(Value::Bool(true));
        }
        if let Some(recovery) = recovery {
            return self.eval_recovery(recovery, span);
        }
        Ok(Value::Bool(false))
    }

    /// Encode text as UTF-8, preserve byte backing, or gather byte-valued array elements.
    ///
    /// Array entries must be signed/unsigned integers in `0..=255`; their patterns are not masked.
    /// An empty input produces empty bytes. The source array is borrowed but not mutated.
    ///
    /// # Errors
    /// Invalid array entries and other source carriers return internal errors without recovery.
    /// Unbounded integer and tensor byte encodings are routed by `convert_to_octeti_from` instead.
    pub(crate) fn convert_to_octeti(&self, value: Value, span: Span) -> Result<Value, RunnerError> {
        Ok(match value {
            Value::Str(text) => Value::Bytes(text.as_bytes().to_vec().into()),
            Value::Bytes(bytes) => Value::Bytes(bytes),
            Value::Array(items) => {
                let bytes = items
                    .borrow()
                    .iter()
                    .map(|item| match item {
                        Value::Int(value) => u8::try_from(*value).ok(),
                        Value::UInt(value) => u8::try_from(*value).ok(),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        RunnerError::internal(
                            span,
                            "list to list<b8> conversion requires byte-valued integer elements",
                        )
                    })?;
                Value::Bytes(bytes.into())
            }
            other => {
                return Err(super::internal_with_legacy_issue(
                    span,
                    format!("unsupported conversion to list<b8> from {other:?}"),
                    radix_mir_values::runner_issue(&format!(
                        "unsupported_conversio_to_list_b8_from_{other:?}"
                    )),
                ));
            }
        })
    }

    /// Expose a conversation's first item or normalize a semantic byte source as a dynamic array.
    ///
    /// A direct `Primitive::Octeti` source requires an `Octeti` carrier and becomes a new array of
    /// nonnegative `Int` byte values. Other values pass through unchanged, retaining any shared
    /// collection identity; this is not a general deep copy or recursive validation. An empty
    /// conversation reply returns `Nil`, not an empty byte array; conversation results bypass the
    /// semantic-byte-source normalization.
    ///
    /// # Errors
    /// Propagates conversation read failures; a declared byte source with another carrier is an
    /// internal error. No recovery operand is accepted.
    pub(crate) fn convert_to_valor(
        &mut self,
        value: Value,
        source_ty: TypeId,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let Value::Conversation(sermo) = value {
            return self.sermo_first_item(&sermo, span);
        }
        if matches!(self.types.get(source_ty), Type::Primitive(Primitive::Bytes)) {
            let Value::Bytes(bytes) = value else {
                return Err(super::internal_with_legacy_issue(
                    span,
                    "list<b8> conversion carried a non-list<b8> value",
                    "runner_list_b8_conversio_carried_a_non_list_b8_value".to_owned(),
                ));
            };
            return Ok(Value::Array(Rc::new(RefCell::new(
                bytes
                    .iter()
                    .copied()
                    .map(|byte| Value::Int(i64::from(byte)))
                    .collect(),
            ))));
        }
        Ok(value)
    }

    /// Validate an object-rooted JSON value and materialize its wire-facing carrier tree.
    ///
    /// Tensor escape preparation precedes validation. Arrays/maps are rebuilt recursively,
    /// records/structs become text-keyed maps, readable tensors become logical arrays, and instants
    /// become RFC3339 strings. Scalar leaves otherwise keep their current carriers. In particular,
    /// nested opaque bytes stay `Octeti`; only wire rendering later turns them into numeric arrays.
    /// The input graph must be acyclic, including through shared collection cells.
    ///
    /// # Errors
    /// A non-object root or non-finite number uses recovery or returns a conversion error.
    /// Unsupported carriers, non-text map keys, tensor-read failures, and unresolved shifted
    /// tensors are hard errors propagated without conversion recovery.
    pub(crate) fn convert_to_json(
        &mut self,
        value: Value,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let value = self.prepare_tensor_escape(value, span)?;
        if self.check_json_document(&value, span)? {
            self.materialize_json_value(value, span)
        } else {
            self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_failed("valor", "json"),
            )
        }
    }

    /// Check that a recursively supported, finite tree has a map, record, or struct root.
    ///
    /// `Ok(false)` denotes a non-object root or a non-finite number. Unsupported visited carriers,
    /// non-text map keys, and tensor read/shift failures are errors. Traversal can short-circuit
    /// after a non-finite child, so `false` is not proof that all remaining descendants are sound.
    fn check_json_document(&mut self, value: &Value, span: Span) -> Result<bool, RunnerError> {
        let safe = self.json_node_is_safe(value, span)?;
        Ok(safe && self.is_json_object_root(value))
    }

    /// Whether the carrier can supply the object root required by a JSON document.
    /// This predicate alone does not validate keys or descendants.
    fn is_json_object_root(&self, value: &Value) -> bool {
        matches!(value, Value::Map(_) | Value::Record(..) | Value::Struct(..))
    }

    /// Rebuild an accepted JSON tree, normalizing aggregate keys, tensors, and instant leaves.
    ///
    /// The caller must first validate supported carriers with `check_json_document`; unhandled
    /// leaves pass through rather than being rejected here. Collections are newly allocated, but
    /// unchanged shared leaves retain their identity. Tensor and invalid-map-key errors propagate.
    fn materialize_json_value(&mut self, value: Value, span: Span) -> Result<Value, RunnerError> {
        Ok(match value {
            Value::Array(items) => {
                let items = items
                    .borrow()
                    .iter()
                    .cloned()
                    .map(|item| self.materialize_json_value(item, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Value::Array(Rc::new(RefCell::new(items)))
            }
            Value::Tensor(tensor) => {
                if tensor.borrow().has_unresolved_edge_shift() {
                    return Err(RunnerError::internal(
                        span,
                        "unresolved shifted tensor cannot be converted to json",
                    ));
                }
                let items = self
                    .tensor_logical_values(&tensor, span)?
                    .into_iter()
                    .map(|item| self.materialize_json_value(item, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Value::Array(Rc::new(RefCell::new(items)))
            }
            Value::Map(items) => {
                let items = items.borrow();
                let mut out = FxHashMap::default();
                for (key, item) in items.iter() {
                    let MapKey::Str(text) = key else {
                        return Err(RunnerError::internal(span, "map key is not text value"));
                    };
                    out.insert(
                        MapKey::Str(text.clone()),
                        self.materialize_json_value(item.clone(), span)?,
                    );
                }
                Value::Map(Rc::new(RefCell::new(out)))
            }
            Value::Record(fields, _) => {
                let fields = fields.borrow();
                let mut out = FxHashMap::default();
                for (field, item) in fields.iter() {
                    out.insert(
                        MapKey::Str(self.interner.resolve(*field).to_owned()),
                        self.materialize_json_value(item.clone(), span)?,
                    );
                }
                Value::Map(Rc::new(RefCell::new(out)))
            }
            Value::Struct(def_id, fields) => {
                let fields = fields.borrow();
                let mut out = FxHashMap::default();
                for (field, item) in fields.iter() {
                    out.insert(
                        MapKey::Str(self.struct_wire_field_key(def_id, *field)),
                        self.materialize_json_value(item.clone(), span)?,
                    );
                }
                Value::Map(Rc::new(RefCell::new(out)))
            }
            // Normalize instants to wire strings before Faber-side serializers inspect the
            // carrier; an instant object is not itself a JSON string node.
            Value::Instant(value) => Value::Str(value.to_rfc3339().into()),
            other => other,
        })
    }

    /// Check supported JSON descendants and finite floats, but impose no root-shape requirement.
    ///
    /// Unsupported visited carriers or non-text map keys are hard errors. Recursive child checks
    /// stop once a prior child made the accumulated result false. Shared collections must form a
    /// finite acyclic tree: this walk has no cycle detector or recursion-depth guard.
    #[allow(clippy::self_only_used_in_recursion)]
    fn json_node_is_safe(&mut self, value: &Value, span: Span) -> Result<bool, RunnerError> {
        match value {
            Value::Nil
            | Value::Unit
            | Value::Bool(_)
            | Value::Int(_)
            | Value::UInt(_)
            | Value::BigInt(_)
            | Value::Dec(..)
            | Value::DecWide(..)
            | Value::Str(_)
            | Value::Ascii(_)
            | Value::Char(_)
            | Value::Instant(_)
            | Value::Bytes(_) => Ok(true),
            Value::Float(n) => Ok(n.is_finite()),
            Value::Array(items) => items.borrow().iter().try_fold(true, |acc, item| {
                Ok(acc && self.json_node_is_safe(item, span)?)
            }),
            Value::Tensor(tensor) => {
                if tensor.borrow().has_unresolved_edge_shift() {
                    return Err(RunnerError::internal(
                        span,
                        "unresolved shifted tensor cannot be converted to json",
                    ));
                }
                let values = self.tensor_logical_values(tensor, span)?;
                values.iter().try_fold(true, |acc, item| {
                    Ok(acc && self.json_node_is_safe(item, span)?)
                })
            }
            Value::Map(items) => items.borrow().iter().try_fold(true, |acc, (key, item)| {
                if !matches!(key, MapKey::Str(_)) {
                    return Err(RunnerError::internal(span, "map key is not text value"));
                }
                Ok(acc && self.json_node_is_safe(item, span)?)
            }),
            Value::Record(fields, _) => fields.borrow().iter().try_fold(true, |acc, (_, item)| {
                Ok(acc && self.json_node_is_safe(item, span)?)
            }),
            Value::Struct(_, fields) => fields.borrow().iter().try_fold(true, |acc, (_, item)| {
                Ok(acc && self.json_node_is_safe(item, span)?)
            }),
            Value::ComplexList(cell) => cell
                .borrow()
                .to_values()
                .iter()
                .try_fold(true, |acc, item| {
                    Ok(acc && self.json_node_is_safe(item, span)?)
                }),
            Value::Function(_)
            | Value::Closure(_, _, _)
            | Value::ClosureEnvironment(_, _)
            | Value::SharedCell(_)
            | Value::Regex(_)
            | Value::Match(_)
            | Value::Conversation(_)
            | Value::Set(_)
            | Value::Ledger(_)
            | Value::EnumVariant(_, _)
            | Value::Tuple(_)
            | Value::Complex(_, _)
            | Value::Vector(_)
            | Value::Matrix(_)
            | Value::GradientHandle(_)
            | Value::Cursor(_) => Err(RunnerError::internal(
                span,
                "value variant is outside kernel value bridge",
            )),
        }
    }

    /// Render a previously accepted JSON tree without a separate serialized-value representation.
    ///
    /// The caller must first establish `check_json_document` success, including finite floats.
    /// Map, record, and struct keys are sorted lexicographically to make output independent of
    /// hash iteration order. Struct keys use wire-name metadata; record keys use interned field
    /// names. Tensors use logical order, decimals retain exact digits, and instants render as
    /// quoted RFC3339 strings. Unsupported carriers and tensor/key failures still return internal
    /// errors defensively; cycles are not detected.
    fn value_to_json_wire(&mut self, value: &Value, span: Span) -> Result<String, RunnerError> {
        Ok(match value {
            Value::Nil | Value::Unit => "null".to_owned(),
            Value::Bool(v) => if *v { "true" } else { "false" }.to_owned(),
            Value::Int(v) => v.to_string(),
            Value::UInt(v) => v.to_string(),
            // Preserve the exact integer token instead of losing large magnitudes through f64.
            Value::BigInt(v) => v.to_string(),
            Value::Dec(carrier, scale) => crate::decimal::format(*carrier, *scale),
            Value::DecWide(carrier, scale) => crate::decimal::format_wide(carrier, *scale),
            Value::Float(v) => render_json_fractus(*v),
            Value::Str(v) => render_json_string(v),
            Value::Ascii(b) => {
                let ch = char::from(*b);
                let mut buf = [0u8; 4];
                render_json_string(ch.encode_utf8(&mut buf))
            }
            Value::Char(ch) => {
                let mut buf = [0u8; 4];
                render_json_string(ch.encode_utf8(&mut buf))
            }
            Value::Instant(v) => render_json_string(&v.to_rfc3339()),
            Value::Bytes(bytes) => {
                let body = bytes
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                format!("[{body}]")
            }
            Value::Array(items) => {
                let body = items
                    .borrow()
                    .iter()
                    .map(|item| self.value_to_json_wire(item, span))
                    .collect::<Result<Vec<_>, _>>()?
                    .join(",");
                format!("[{body}]")
            }
            Value::Tensor(tensor) => {
                if tensor.borrow().has_unresolved_edge_shift() {
                    return Err(RunnerError::internal(
                        span,
                        "unresolved shifted tensor cannot be converted to json",
                    ));
                }
                let values = self.tensor_logical_values(tensor, span)?;
                let body = values
                    .iter()
                    .map(|item| self.value_to_json_wire(item, span))
                    .collect::<Result<Vec<_>, _>>()?
                    .join(",");
                format!("[{body}]")
            }
            Value::Map(items) => {
                let items = items.borrow();
                let mut entries: Vec<(String, String)> = Vec::with_capacity(items.len());
                for (key, item) in items.iter() {
                    let MapKey::Str(text) = key else {
                        return Err(RunnerError::internal(span, "map key is not text value"));
                    };
                    entries.push((text.clone(), self.value_to_json_wire(item, span)?));
                }
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                let body = entries
                    .iter()
                    .map(|(key, value)| format!("{}:{}", render_json_string(key), value))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{{{body}}}")
            }
            Value::Record(fields, _) => {
                let fields = fields.borrow();
                let mut entries: Vec<(String, String)> = Vec::with_capacity(fields.len());
                for (field, item) in fields.iter() {
                    let key = self.interner.resolve(*field).to_owned();
                    entries.push((key, self.value_to_json_wire(item, span)?));
                }
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                let body = entries
                    .iter()
                    .map(|(key, value)| format!("{}:{}", render_json_string(key), value))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{{{body}}}")
            }
            Value::Struct(def_id, fields) => {
                let fields = fields.borrow();
                let mut entries: Vec<(String, String)> = Vec::with_capacity(fields.len());
                for (field, item) in fields.iter() {
                    let key = self.struct_wire_field_key(*def_id, *field);
                    entries.push((key, self.value_to_json_wire(item, span)?));
                }
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                let body = entries
                    .iter()
                    .map(|(key, value)| format!("{}:{}", render_json_string(key), value))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{{{body}}}")
            }
            Value::ComplexList(cell) => {
                let body = cell
                    .borrow()
                    .to_values()
                    .iter()
                    .map(|item| self.value_to_json_wire(item, span))
                    .collect::<Result<Vec<_>, _>>()?
                    .join(",");
                format!("[{body}]")
            }
            // check_json_document rejects these before rendering; defensive guard.
            Value::Function(_)
            | Value::Closure(_, _, _)
            | Value::ClosureEnvironment(_, _)
            | Value::SharedCell(_)
            | Value::Regex(_)
            | Value::Match(_)
            | Value::Conversation(_)
            | Value::Set(_)
            | Value::Ledger(_)
            | Value::EnumVariant(_, _)
            | Value::Tuple(_)
            | Value::Complex(_, _)
            | Value::Vector(_)
            | Value::Matrix(_)
            | Value::GradientHandle(_)
            | Value::Cursor(_) => {
                return Err(RunnerError::internal(
                    span,
                    "value variant is outside kernel value bridge",
                ));
            }
        })
    }

    /// Require that tensor-escape preparation and JSON document validation accept `value`.
    ///
    /// The caller's carrier is not replaced with the prepared clone or a normalized JSON tree.
    /// Preparation can still execute custom-edge callbacks and synchronize shared tensor storage.
    /// Success certifies the prepared value's object root, supported descendants, and finite
    /// floats, not a serialized wire image.
    ///
    /// # Errors
    /// Returns a conversion error for a non-object root or non-finite number. Structural and tensor
    /// failures propagate directly. There is no recovery operand on this validation-only path.
    pub(crate) fn require_json_value(
        &mut self,
        value: &Value,
        span: Span,
    ) -> Result<(), RunnerError> {
        let value = self.prepare_tensor_escape(value.clone(), span)?;
        if self.check_json_document(&value, span)? {
            Ok(())
        } else {
            Err(RunnerError::conversion(
                span,
                trap_text::conversion_failed("valor", "json"),
            ))
        }
    }

    /// Drain inbound conversation content and concatenate only text items, in arrival order.
    /// Non-text content uses recovery; terminal/read failures propagate before that check.
    fn materialize_sermo_textus(
        &mut self,
        sermo: Rc<RefCell<SermoValue>>,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // Drain through the terminal first, so a failed producer cannot expose a partial string.
        let mut text = String::new();
        for item in self.sermo_items(&sermo, span)? {
            let Value::Str(part) = item else {
                return self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_failed("sermo", "textus"),
                );
            };
            text.push_str(&part);
        }
        Ok(Value::Str(text.into()))
    }

    /// Format a nonnegative integer as zero-padded digits at a literal ASCII capacity.
    ///
    /// The first radix hint selects lower-case hex, binary, or octal without a prefix. A capacity
    /// of one returns `Value::Ascii`; larger capacities return `Value::Str`. Width zero cannot hold
    /// even zero's single digit. Bignums are formatted without narrowing their magnitude.
    ///
    /// # Errors
    /// Negative sources and digit/host-size overflow use recovery or return a conversion error.
    /// Missing radix hints, nonliteral capacities, and noninteger carriers are internal errors.
    pub(crate) fn convert_to_ascii_format_pack(
        &mut self,
        value: Value,
        capacity: radix_types::IndexId,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(radix) = self.numerus_radix(params) else {
            return Err(RunnerError::internal(
                span,
                "ascii format pack requires Hex, Bin, or Oct",
            ));
        };
        let IndexExpr::Literal(width) = self.types.get_index(capacity) else {
            return Err(RunnerError::internal(
                span,
                "ascii format pack requires a literal capacity",
            ));
        };
        let Ok(width) = usize::try_from(*width) else {
            return self.recover_or_fail(
                recovery,
                span,
                "ascii packing exceeds the available width",
            );
        };
        let magnitude = match value {
            Value::Int(v) if v < 0 => {
                return self.recover_or_fail(
                    recovery,
                    span,
                    "ascii packing cannot use a negative source",
                );
            }
            Value::Int(v) => u128::try_from(v).map_err(|_| {
                RunnerError::internal(span, "ascii packing cannot use a negative source")
            })?,
            Value::UInt(v) => u128::from(v),
            // Check the exact digit count rather than first narrowing the bignum to u128.
            Value::BigInt(big) => {
                if big.is_negative() {
                    return self.recover_or_fail(
                        recovery,
                        span,
                        "ascii packing cannot use a negative source",
                    );
                }
                let digits = big.to_string_radix(match radix {
                    16 => handroll::Radix::Hex,
                    2 => handroll::Radix::Bin,
                    _ => handroll::Radix::Oct,
                });
                return if digits.len() > width {
                    self.recover_or_fail(
                        recovery,
                        span,
                        "ascii packing exceeds the available width",
                    )
                } else if width == 1 {
                    Ok(Value::Ascii(digits.as_bytes()[0]))
                } else {
                    Ok(Value::Str(format!("{digits:0>width$}").into()))
                };
            }
            other => {
                return Err(super::internal_with_legacy_issue(
                    span,
                    format!("ascii format pack requires a integer source, got {other:?}"),
                    radix_mir_values::runner_issue(&format!(
                        "ascii_format_pack_requires_a_numerus_source_got_{other:?}"
                    )),
                ));
            }
        };
        match pack_ascii_digits(magnitude, width, radix) {
            Some(digits) if width == 1 => {
                let byte = digits.as_bytes()[0];
                Ok(Value::Ascii(byte))
            }
            Some(digits) => Ok(Value::Str(digits.into())),
            None => {
                self.recover_or_fail(recovery, span, "ascii packing exceeds the available width")
            }
        }
    }

    /// Check text capacity in Unicode scalar values without changing the string carrier.
    ///
    /// `capacity` must name a literal index in this runner's type table. A literal too large for
    /// `usize` is treated as `usize::MAX`. Empty text fits capacity zero; no truncation occurs.
    ///
    /// # Errors
    /// Excess length uses recovery or returns a conversion error. A nonliteral capacity or
    /// non-string carrier is an internal error.
    pub(crate) fn convert_to_bounded_textus(
        &mut self,
        value: Value,
        capacity: radix_types::IndexId,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let IndexExpr::Literal(capacity) = self.types.get_index(capacity) else {
            return Err(super::internal_with_legacy_issue(
                span,
                "bounded text requires a literal capacity",
                "runner_bounded_textus_requires_a_literal_capacity".to_owned(),
            ));
        };
        let capacity = usize::try_from(*capacity).unwrap_or(usize::MAX);
        match value {
            Value::Str(text) => {
                if text.chars().count() > capacity {
                    self.recover_or_fail(
                        recovery,
                        span,
                        radix_runtime_contract::trap::text::TEXTUS_TO_BOUNDED_TEXTUS_FAILED,
                    )
                } else {
                    Ok(Value::Str(text))
                }
            }
            other => Err(super::internal_with_legacy_issue(
                span,
                format!("bounded text conversion requires a text source, got {other:?}"),
                radix_mir_values::runner_issue(&format!(
                    "bounded_textus_conversio_requires_a_textus_source_got_{other:?}"
                )),
            )),
        }
    }

    /// Resize a bounded ASCII string's capacity without padding or truncating its content.
    ///
    /// The source must already be validated as ASCII; this row checks only `chars().count()`.
    /// Literal capacity lookup and host-size saturation match `convert_to_bounded_textus`.
    /// Growing and identity conversions preserve the initialized prefix, not capacity-sized bytes.
    ///
    /// # Errors
    /// Excess length uses recovery or returns a conversion error. A nonliteral capacity or
    /// non-string carrier is an internal error; this path does not accept `Value::Ascii`.
    pub(crate) fn convert_ascii_to_bounded_ascii(
        &mut self,
        value: Value,
        capacity: radix_types::IndexId,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let IndexExpr::Literal(capacity) = self.types.get_index(capacity) else {
            return Err(RunnerError::internal(
                span,
                "bounded ascii requires a literal capacity",
            ));
        };
        let capacity = usize::try_from(*capacity).unwrap_or(usize::MAX);
        match value {
            Value::Str(text) => {
                if text.chars().count() > capacity {
                    self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_failed("ascii", "bounded ascii"),
                    )
                } else {
                    Ok(Value::Str(text))
                }
            }
            other => Err(RunnerError::internal(
                span,
                format!("bounded ascii resize requires a text source, got {other:?}"),
            )),
        }
    }

    /// Check byte-buffer capacity, gathering byte patterns from an array when necessary.
    ///
    /// `capacity` must name a literal index; host-size overflow is treated as `usize::MAX`.
    /// Success keeps the initialized byte length without padding or reserving capacity. Empty
    /// bytes fit capacity zero. Scalar endian encoding uses `scalar_octeti.rs` instead.
    ///
    /// # Errors
    /// Excess byte length uses recovery or returns a conversion error. Nonliteral capacities,
    /// unsupported carriers, and invalid array byte patterns are internal errors without recovery.
    pub(crate) fn convert_to_bounded_octeti(
        &mut self,
        value: Value,
        capacity: radix_types::IndexId,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let IndexExpr::Literal(capacity) = self.types.get_index(capacity) else {
            return Err(RunnerError::internal(
                span,
                "bounded list<b8> requires a literal capacity",
            ));
        };
        let capacity = usize::try_from(*capacity).unwrap_or(usize::MAX);
        let bytes = match value {
            Value::Bytes(bytes) => bytes,
            Value::Array(items) => bytes_of_list(&items.borrow(), span)?.into(),
            other => {
                return Err(super::internal_with_legacy_issue(
                    span,
                    format!(
                        "bounded list<b8> conversion requires a list<b8> source, got {other:?}"
                    ),
                    radix_mir_values::runner_issue(&format!(
                        "bounded_list_b8_conversio_requires_a_list_b8_source_got_{other:?}"
                    )),
                ));
            }
        };
        if bytes.len() > capacity {
            self.recover_or_fail(recovery, span, trap_text::BYTES_TO_BOUNDED_FAILED)
        } else {
            Ok(Value::Bytes(bytes))
        }
    }

    /// Preserve an ASCII byte, render integer digits, or validate ASCII text/bytes.
    ///
    /// Integer output is a string, including any minus sign; this is digit formatting, not code
    /// point conversion. Existing `Value::Ascii` bytes are trusted without revalidation. Successful
    /// string and byte inputs become `Value::Str` with unchanged ASCII content.
    ///
    /// # Errors
    /// Non-ASCII text/bytes use recovery or return a conversion error. Other source kinds are
    /// internal errors. The post-ASCII-check UTF-8 decode has a defensive internal-error path.
    pub(crate) fn convert_to_ascii(
        &mut self,
        value: Value,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match value {
            Value::Ascii(b) => Ok(Value::Ascii(b)),
            // Numeric conversion spells decimal digits, not a character with that numeric code.
            Value::Int(n) => Ok(Value::Str(n.to_string().into())),
            Value::UInt(n) => Ok(Value::Str(n.to_string().into())),
            Value::BigInt(n) => Ok(Value::Str(n.to_string().into())),
            Value::Str(text) => {
                if text.is_ascii() {
                    Ok(Value::Str(text))
                } else {
                    self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_failed("textus", "ascii"),
                    )
                }
            }
            Value::Bytes(bytes) => {
                if bytes.is_ascii() {
                    String::from_utf8(Rc::unwrap_or_clone(bytes))
                        .map(|text| Value::Str(text.into()))
                        .map_err(|_| RunnerError::internal(span, "ascii bytes failed UTF-8 decode"))
                } else {
                    self.recover_or_fail(recovery, span, trap_text::BYTES_TO_ASCII_FAILED)
                }
            }
            _ => Err(RunnerError::internal(
                span,
                "ascii conversion requires text or list<b8> source",
            )),
        }
    }

    /// Compile a text pattern once into a shared regex program, or preserve an existing program.
    ///
    /// # Errors
    /// Compilation failure uses its returned payload for conversion recovery/error reporting.
    /// Non-string, non-regex carriers are internal errors. This compiles a pattern only; it does
    /// not execute a match or read any external input.
    pub(crate) fn convert_to_regex(
        &mut self,
        value: Value,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match value {
            Value::Regex(program) => Ok(Value::Regex(program)),
            Value::Str(pattern) => match RegexProgram::compile(&pattern) {
                Ok(program) => Ok(Value::Regex(Rc::new(program))),
                Err(payload) => self.recover_or_fail(recovery, span, payload),
            },
            other => Err(super::internal_with_legacy_issue(
                span,
                format!("unsupported conversion to regex from {other:?}"),
                radix_mir_values::runner_issue(&format!(
                    "unsupported_conversio_to_regex_from_{other:?}"
                )),
            )),
        }
    }

    /// Convert an instant, RFC3339 string, integer epoch count, or first conversation item.
    ///
    /// `target` selects seconds, milliseconds, microseconds, or nanoseconds; other target shapes
    /// default to seconds in `instans_precision`. Existing instants are adjusted to that precision.
    /// Signed integers denote epoch units at the target precision, not always seconds.
    ///
    /// # Errors
    /// Invalid RFC3339 text or an unsigned count beyond `i64` uses recovery or returns a conversion
    /// error. Conversation failures and unsupported carrier errors propagate without recovery.
    pub(crate) fn convert_to_instans(
        &mut self,
        value: Value,
        target: &Type,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let precision = instans_precision(target);
        match value {
            Value::Conversation(sermo) => {
                let value = self.sermo_first_item(&sermo, span)?;
                self.convert_to_instans(value, target, recovery, span)
            }
            Value::Instant(value) => Ok(Value::Instant(value.ad_praecisionem(precision))),
            // String sources parse as RFC3339 wire text; recovery honors `⊥`.
            Value::Str(text) => match Instans::from_rfc3339(&text, precision) {
                Some(value) => Ok(Value::Instant(value)),
                None => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::TEXTUS_TO_INSTANS_CONVERSION_FAILED,
                ),
            },
            // Integer sources are interpreted as epoch units at the target precision.
            Value::Int(epoch) => Ok(Value::Instant(Instans::from_epoch_integer(
                epoch, precision,
            ))),
            Value::UInt(epoch) => match i64::try_from(epoch) {
                Ok(epoch) => Ok(Value::Instant(Instans::from_epoch_integer(
                    epoch, precision,
                ))),
                Err(_) => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_out_of_range("numerus", "instans"),
                ),
            },
            other => Err(super::internal_with_legacy_issue(
                span,
                format!("unsupported conversion to instant from {other:?}"),
                radix_mir_values::runner_issue(&format!(
                    "unsupported_conversio_to_instans_from_{other:?}"
                )),
            )),
        }
    }
}

/// Distinguish malformed decimal text from a valid spelling that cannot fit the carrier.
#[derive(Clone, Copy)]
enum DecimalTextError {
    /// The shared decimal parser did not recognize the digit/exponent spelling.
    Invalid,
    /// Scaling, rounding, or carrier bounds prevented representation at the requested width.
    OutOfRange,
}

/// Resolve effective numeric width and retain only decimal widths; `None` is not a decimal source.
fn decimal_source_width(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    radix_types::effective_width(types, ty).filter(|width| width.is_decimal())
}

/// Preserve the parse-versus-range distinction in recoverable runner conversion messages.
fn decimal_text_error(error: DecimalTextError, span: Span) -> RunnerError {
    match error {
        DecimalTextError::Invalid => {
            RunnerError::conversion(span, trap_text::TEXTUS_TO_NUMERUS_CONVERSION_FAILED)
        }
        DecimalTextError::OutOfRange => {
            RunnerError::conversion(span, trap_text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE)
        }
    }
}

/// Check declared carrier bounds and `i64` storage without applying any decimal scaling.
fn decimal_carrier_from_raw(value: i128, width: NumericWidth) -> Result<i64, DecimalTextError> {
    let (lo, hi) = int_width_range(width);
    if !(lo..=hi).contains(&value) {
        return Err(DecimalTextError::OutOfRange);
    }
    i64::try_from(value).map_err(|_| DecimalTextError::OutOfRange)
}

/// Scale an integer into a stored decimal, failing if the factor, product, or carrier cannot fit.
fn decimal_integer_to_carrier(value: i128, width: NumericWidth) -> Result<i64, DecimalTextError> {
    let scale = decimal_scale_factor(width).ok_or(DecimalTextError::OutOfRange)?;
    let value = value
        .checked_mul(scale)
        .ok_or(DecimalTextError::OutOfRange)?;
    decimal_carrier_from_raw(value, width)
}

/// Parse and half-even rescale through the shared decimal helper, preserving error categories.
fn decimal_text_to_carrier(text: &str, width: NumericWidth) -> Result<i64, DecimalTextError> {
    // The shared helper owns carrier arithmetic but reports only `None`. Ask the syntax parser
    // whether the spelling is valid to distinguish malformed text from a representation failure,
    // without duplicating scaling or rounding math here.
    if let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(text, width) {
        return Ok(carrier);
    }
    let digits = match text.strip_prefix('-') {
        Some(digits) => digits,
        None => text.strip_prefix('+').unwrap_or(text),
    };
    if radix_types::numeric_width::decimal_text_to_scaled(digits).is_some() {
        Err(DecimalTextError::OutOfRange)
    } else {
        Err(DecimalTextError::Invalid)
    }
}

/// The carrier of an `f64` source at a decimal width, parsed through the
/// shared decimal oracle and mapped to the recoverable conversion error.
fn decimal_float_carrier(value: f64, width: NumericWidth, span: Span) -> Result<i64, RunnerError> {
    decimal_text_to_carrier(&value.to_string(), width)
        .map_err(|error| decimal_text_error(error, span))
}

/// Render a stored decimal carrier: `d64` is the only decimal width, so its
/// scale is 8 and the stored-carrier renderer applies unchanged.
fn format_decimal_carrier(value: i64, width: NumericWidth) -> String {
    crate::decimal::format(i128::from(value), width.decimal_scale().unwrap_or(0))
}

/// Whether a signed runtime carrier lies within the destination width's declared integer bounds.
///
/// Unsigned widths reject negative inputs. This does not reinterpret bits or enforce a policy;
/// callers must supply a width supported by `int_width_range`.
pub(super) fn numerus_fits_width(v: i64, width: NumericWidth) -> bool {
    exact_fits_width(i128::from(v), width)
}

/// Whether an exact integer lies in the declared width's range.
fn exact_fits_width(v: i128, width: NumericWidth) -> bool {
    if width.is_wide_int() {
        return width.contains_magnus(&handroll::Magnus::from_i128(v));
    }
    let (lo, hi) = int_width_range(width);
    (lo..=hi).contains(&v)
}

/// The carrier of an exact integer already range-checked against its width:
/// `Int` while it fits `i64`, `UInt` for the upper half of `u64`.
///
/// Callers must exclude values below `i64::MIN` or above `u64::MAX`. The defensive unsigned
/// fallback is `u64::MAX`, not an error, so this helper cannot substitute for the range check.
fn exact_numerus_value(v: i128) -> Value {
    match i64::try_from(v) {
        Ok(v) => Value::Int(v),
        Err(_) => Value::UInt(u64::try_from(v).unwrap_or(u64::MAX)),
    }
}

/// Render an f64 as JSON number wire text, ensuring a decimal point
/// (`5` -> `5.0`). The caller must ensure finiteness; this helper does not reject NaN or infinity.
fn render_json_fractus(value: f64) -> String {
    let rendered = value.to_string();
    if rendered.contains('.') || rendered.contains('e') || rendered.contains('E') {
        rendered
    } else {
        format!("{rendered}.0")
    }
}

/// Render a string as a JSON string literal (quoted, with JSON escapes).
/// Quotes, backslashes, and control characters are escaped; other Unicode scalars are preserved.
fn render_json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}
