//! Bit-list width regrouping and UTF code-unit codecs for runtime conversion.
//!
//! The parent dispatcher supplies array or primitive-bytes carriers with source/target types
//! from the runner's matching type table. Alias chains must be acyclic and cells must be available
//! for immutable borrowing; a conflicting mutable borrow panics through `RefCell`. Width regrouping
//! requires different widths, at least one bits list or primitive byte buffer, and an interned
//! le/be hint. Numeric-only and equal-width pairs remain with ordinary conversion. Supported cells
//! are raw bits and bounded 8/16/32/64-bit integers or binary floats.
//!
//! Regrouping writes each source pattern as bytes, then reads complete target-width groups in
//! the same byte order. It does not convert numeric magnitudes. Text conversion instead reads
//! or writes UTF-8/16/32 code units and has no endian parameter. Results use fresh array cells or
//! owned strings; source cells are not mutated. Empty lists and text are valid empty results.
//!
//! Nondivisible byte counts and invalid Unicode recover through the parent runner or return
//! conversion errors. Once a row is selected, element carriers incompatible with its codec return
//! internal errors directly. An incompatible source carrier leaves the width row unselected. `None`
//! from that dispatcher means the row does not apply, not that conversion succeeded. The codecs do
//! not perform I/O; invoking a recovery operand may execute MIR with host effects. Scalar bit
//! reinterpretation and half/bfloat pattern helpers live in the parent `conversio` module.

use super::{bits_pattern, float_from_pattern, pattern_from_float};
use crate::value::Value;
use crate::{Host, Runner, RunnerError};
use radix_codegen_shared::hints::{self, EndianHint};
use radix_lexer::{Span, Symbol};
use radix_mir::MirOperand;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeId};
use std::cell::RefCell;
use std::rc::Rc;

/// Interpretation of a cell's pattern, with widths measured in bits rather than bytes.
#[derive(Clone, Copy)]
enum Cell {
    /// An uninterpreted b8/b16/b32/b64 pattern, decoded into an unsigned integer carrier.
    Raw(u32),
    /// A bounded unsigned magnitude, decoded as `UInt` at 64 bits and `Int` at narrower widths.
    /// Encoding accepts either integer carrier and masks to the declared width.
    Unsigned(u32),
    /// A bounded signed integer, sign-extended into `Int` when decoded.
    Signed(u32),
    /// A binary float's semantic width and pattern bit count, stored in an f64 carrier.
    Float(NumericWidth, u32),
}

impl Cell {
    /// Return the encoded pattern width, including the distinct 16-bit half/bfloat formats.
    const fn bits(self) -> u32 {
        match self {
            Self::Raw(bits) | Self::Unsigned(bits) | Self::Signed(bits) | Self::Float(_, bits) => {
                bits
            }
        }
    }
}

/// Map codec-supported bit counts to semantic widths; other counts have no pattern codec.
fn bits_width(bits: u32) -> Option<BitsWidth> {
    match bits {
        8 => Some(BitsWidth::B8),
        16 => Some(BitsWidth::B16),
        32 => Some(BitsWidth::B32),
        64 => Some(BitsWidth::B64),
        _ => None,
    }
}

/// Low-bit mask for an admitted width; special-case 64 to avoid an invalid full-word shift.
/// The caller must pass one of 8, 16, 32, or 64.
fn mask(bits: u32) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Resolve element aliases and classify fixed-width pattern codecs.
    ///
    /// `None` excludes unsized numerics, decimal/inf widths, policy wrappers, and nonnumeric
    /// elements. This describes representation only; it does not inspect a runtime list.
    fn bits_list_cell(&self, mut ty: TypeId) -> Option<Cell> {
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        Some(match self.types.get(ty) {
            Type::Bits(width) if width.is_byte_aligned() => Cell::Raw(width.bits()),
            Type::SizedNumeric(Primitive::Int, width) => match width {
                NumericWidth::U8 => Cell::Unsigned(8),
                NumericWidth::U16 => Cell::Unsigned(16),
                NumericWidth::U32 => Cell::Unsigned(32),
                NumericWidth::U64 => Cell::Unsigned(64),
                NumericWidth::I8 => Cell::Signed(8),
                NumericWidth::I16 => Cell::Signed(16),
                NumericWidth::I32 => Cell::Signed(32),
                NumericWidth::I64 => Cell::Signed(64),
                _ => return None,
            },
            Type::SizedNumeric(Primitive::Float, width) => match width {
                NumericWidth::F16 | NumericWidth::BF16 => Cell::Float(*width, 16),
                NumericWidth::F32 => Cell::Float(*width, 32),
                NumericWidth::F64 => Cell::Float(*width, 64),
                _ => return None,
            },
            _ => return None,
        })
    }

    /// Regroup bits/numeric lists or primitive byte buffers when widths differ and le/be is supplied.
    ///
    /// `target` must already be the resolved target type; source and element aliases are peeled
    /// here. At least one side must contain raw bits or be primitive `octeti`. `None` leaves
    /// ordinary dispatch in charge for all other type/carrier/hint combinations. `Some(Ok(_))`
    /// owns a new array or byte buffer, including an empty result for empty input; it never changes
    /// the source cell. The first recognized
    /// `Le`/`le` or `Be`/`be` parameter wins; absent hints leave the row unselected. Conflicting
    /// later hints are not diagnosed here.
    ///
    /// For example, raw b8 cells `[0x12, 0x34]` become one b16 pattern `0x1234` with `be`, or
    /// `0x3412` with `le`. Output length is source count times source byte width divided by target
    /// byte width; incomplete groups fail rather than being padded or truncated.
    ///
    /// # Errors
    ///
    /// Within `Some`, a byte count not divisible by target width takes `recovery` or returns a
    /// conversion error. An element inconsistent with its codec returns an internal error and
    /// does not recover. Recovery operands must be usable in the runner's current frame.
    pub(super) fn convert_bits_list_width(
        &mut self,
        value: &Value,
        source_ty: TypeId,
        target: &Type,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Option<Result<Value, RunnerError>> {
        let to = match target {
            Type::Array(element) => self.bits_list_cell(*element)?,
            Type::Primitive(Primitive::Bytes) => Cell::Raw(8),
            _ => return None,
        };
        let source = self.types.get(self.resolve_conversion_target(source_ty));
        let from = match source {
            Type::Array(element) => self.bits_list_cell(*element)?,
            Type::Primitive(Primitive::Bytes) => Cell::Raw(8),
            _ => return None,
        };
        let raw = |cell: Cell| matches!(cell, Cell::Raw(_));
        if from.bits() == to.bits() || !(raw(from) || raw(to)) {
            return None;
        }
        let endian = hints::endian_hint(params, |param| {
            hints::classify(self.interner.resolve(*param))
        })?;
        // Flatten once so a target group may straddle source cells without losing byte order.
        let (from_bytes, to_bytes) = ((from.bits() / 8) as usize, (to.bits() / 8) as usize);
        let bytes = match value {
            Value::Bytes(bytes) if matches!(source, Type::Primitive(Primitive::Bytes)) => {
                bytes.to_vec()
            }
            Value::Array(cell) => {
                let mut bytes = Vec::with_capacity(cell.borrow().len() * from_bytes);
                for item in cell.borrow().iter() {
                    let Some(pattern) = encode_pattern(item, from) else {
                        return Some(Err(super::internal_with_legacy_issue(
                            span,
                            "bits list conversion met an element that is not a bit pattern",
                            "runner_bits_list_conversio_met_an_element_that_is_not_a_bit_pattern"
                                .to_owned(),
                        )));
                    };
                    match endian {
                        EndianHint::Le => {
                            bytes.extend_from_slice(&pattern.to_le_bytes()[..from_bytes]);
                        }
                        EndianHint::Be => {
                            bytes.extend_from_slice(&pattern.to_be_bytes()[8 - from_bytes..]);
                        }
                    }
                }
                bytes
            }
            _ => return None,
        };
        if matches!(target, Type::Primitive(Primitive::Bytes)) {
            return Some(Ok(Value::Bytes(bytes.into())));
        }
        // Require whole groups before decoding: otherwise chunks_exact would silently discard
        // a trailing partial element, violating the pattern-preserving conversion contract.
        if bytes.len() % to_bytes != 0 {
            return Some(self.recover_or_fail(
                recovery,
                span,
                trap_text::BITS_LIST_LENGTH_MISMATCH,
            ));
        }
        let mut items = Vec::with_capacity(bytes.len() / to_bytes);
        for chunk in bytes.chunks_exact(to_bytes) {
            let mut pattern = 0_u64;
            match endian {
                EndianHint::Le => {
                    for (index, byte) in chunk.iter().enumerate() {
                        pattern |= u64::from(*byte) << (8 * index);
                    }
                }
                EndianHint::Be => {
                    for byte in chunk {
                        pattern = (pattern << 8) | u64::from(*byte);
                    }
                }
            }
            let Some(item) = decode_pattern(pattern, to) else {
                return Some(Err(super::internal_with_legacy_issue(
                    span,
                    "bits list conversion target element is unsupported",
                    "runner_bits_list_conversio_target_element_is_unsupported".to_owned(),
                )));
            };
            items.push(item);
        }
        Some(Ok(Value::Array(Rc::new(RefCell::new(items)))))
    }
}

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Return the raw code-unit width (8/16/32) of an array after resolving its aliases.
    ///
    /// Element aliases are also resolved. `None` means a nonarray, b64, or non-bits element;
    /// numeric u8/u16/u32 lists do not select this text codec merely because their widths match.
    pub(super) fn bits_text_width(&self, ty: TypeId) -> Option<u32> {
        let mut ty = ty;
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        let Type::Array(elem) = self.types.get(ty) else {
            return None;
        };
        self.bits_text_element_width(*elem)
    }

    /// Return 8, 16, or 32 for an alias-resolved bits element usable as a UTF code unit.
    ///
    /// `None` excludes b64 and numeric element types, even when their bit count would match.
    pub(super) fn bits_text_element_width(&self, elem: TypeId) -> Option<u32> {
        match self.bits_list_cell(elem)? {
            Cell::Raw(bits @ (8 | 16 | 32)) => Some(bits),
            _ => None,
        }
    }

    /// Decode a bit-list array as UTF-8, UTF-16, or UTF-32 code units without byte ordering.
    ///
    /// Callers select `width` through `bits_text_width` (8/16/32). Patterns are masked to that
    /// width before decoding. Empty input becomes an empty string; malformed sequences are not
    /// replaced with replacement characters. UTF-16 accepts surrogate pairs but rejects unpaired
    /// surrogates; UTF-32 rejects surrogate code points and values beyond the Unicode range.
    /// A b16 element is already a code unit, not two bytes needing an endian hint. The source
    /// is borrowed immutably and left intact.
    ///
    /// # Errors
    ///
    /// Invalid Unicode evaluates recovery or returns a conversion error. Nonarray values and
    /// noninteger elements are internal errors without recovery. Recovery errors propagate.
    pub(super) fn convert_bits_list_to_textus(
        &mut self,
        value: &Value,
        width: u32,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Value::Array(cell) = value else {
            return Err(super::internal_with_legacy_issue(
                span,
                "bits list to text conversion met a value that is not a list",
                "runner_bits_list_to_textus_conversio_met_a_value_that_is_not_a_list".to_owned(),
            ));
        };
        let mut units = Vec::with_capacity(cell.borrow().len());
        for item in cell.borrow().iter() {
            let Some(pattern) = bits_pattern(item) else {
                return Err(super::internal_with_legacy_issue(
                    span,
                    "bits list to text conversion met an element that is not a bit pattern",
                    "runner_bits_list_to_textus_conversio_met_an_element_that_is_not_a_bit_pattern"
                        .to_owned(),
                ));
            };
            units.push(pattern & mask(width));
        }
        let decoded = match width {
            8 => units
                .iter()
                .map(|unit| u8::try_from(*unit).ok())
                .collect::<Option<Vec<_>>>()
                .and_then(|bytes| String::from_utf8(bytes).ok()),
            16 => units
                .iter()
                .map(|unit| u16::try_from(*unit).ok())
                .collect::<Option<Vec<_>>>()
                .and_then(|words| String::from_utf16(&words).ok()),
            _ => units
                .iter()
                .map(|unit| u32::try_from(*unit).ok().and_then(char::from_u32))
                .collect::<Option<String>>(),
        };
        match decoded {
            Some(text) => Ok(Value::Str(text.into())),
            None => self.recover_or_fail(
                recovery,
                span,
                if width == 8 {
                    trap_text::BYTES_TO_TEXT_FAILED.to_owned()
                } else {
                    trap_text::conversion_failed("bits list", "textus")
                },
            ),
        }
    }

    /// Encode valid Rust text as UTF-8/16/32 unsigned code units in a fresh array cell.
    ///
    /// Callers must select 8, 16, or 32 through `bits_text_element_width`; the implementation's
    /// default arm uses UTF-32. Empty text produces an empty array. No fallback or I/O is needed.
    pub(super) fn convert_textus_to_bits_list(text: &str, width: u32) -> Value {
        let items: Vec<Value> = match width {
            8 => text
                .bytes()
                .map(|unit| Value::UInt(u64::from(unit)))
                .collect(),
            16 => text
                .encode_utf16()
                .map(|unit| Value::UInt(u64::from(unit)))
                .collect(),
            _ => text
                .chars()
                .map(|ch| Value::UInt(u64::from(u32::from(ch))))
                .collect(),
        };
        Value::Array(Rc::new(RefCell::new(items)))
    }
}

/// An `f32` pattern as the `f64` a list cell holds. The hardware widen quiets
/// a signaling NaN, which would break the bit-for-bit round trip, so a NaN
/// moves its payload by shifting: the quiet bit lands on the `f64` quiet bit.
fn widen_f32_pattern(bits: u32) -> f64 {
    let value = f32::from_bits(bits);
    if !value.is_nan() {
        return f64::from(value);
    }
    let sign = u64::from(bits >> 31) << 63;
    let payload = u64::from(bits & 0x007f_ffff) << 29;
    f64::from_bits(sign | 0x7ff0_0000_0000_0000 | payload)
}

/// Inverse of `widen_f32_pattern`. A NaN whose payload shifts to nothing
/// keeps a quiet bit, as the hardware narrow does, and never reads as infinity.
fn narrow_f32_pattern(value: f64) -> u32 {
    if !value.is_nan() {
        // The binary32 conversion recovers the stored IEEE pattern using round-to-nearest.
        return crate::round_f64_to_f32(value).to_bits();
    }
    let bits = value.to_bits();
    let sign = ((bits >> 63) as u32) << 31;
    let payload = ((bits >> 29) & 0x007f_ffff) as u32;
    sign | 0x7f80_0000 | if payload == 0 { 0x0040_0000 } else { payload }
}

/// Encode an element to its low-width pattern; `None` means a carrier/codec mismatch.
///
/// Integer cells mask rather than range-check because typing/storage already establish width;
/// either `Int` or `UInt` is accepted even for signed and unsigned codecs. The f32-specific path
/// avoids hardware NaN payload changes during narrowing; other float widths use the parent codec.
fn encode_pattern(value: &Value, cell: Cell) -> Option<u64> {
    match cell {
        Cell::Raw(bits) | Cell::Unsigned(bits) | Cell::Signed(bits) => {
            Some(bits_pattern(value)? & mask(bits))
        }
        Cell::Float(NumericWidth::F32, _) => match value {
            Value::Float(v) => Some(u64::from(narrow_f32_pattern(*v))),
            _ => None,
        },
        Cell::Float(width, bits) => match pattern_from_float(value, width, bits_width(bits)?)? {
            Value::UInt(pattern) => Some(pattern),
            _ => None,
        },
    }
}

/// Decode a target-width group into its numeric carrier, sign-extending signed integers.
///
/// Callers provide only the declared number of pattern bits. Raw bits and u64 use `UInt`;
/// smaller unsigned integers fit `Int`. `None` means the float width/pattern is unsupported.
fn decode_pattern(pattern: u64, cell: Cell) -> Option<Value> {
    Some(match cell {
        Cell::Raw(_) | Cell::Unsigned(64) => Value::UInt(pattern),
        Cell::Unsigned(_) => Value::Int(i64::from_le_bytes(pattern.to_le_bytes())),
        Cell::Signed(bits) => {
            let shift = 64 - bits;
            Value::Int(i64::from_le_bytes((pattern << shift).to_le_bytes()) >> shift)
        }
        Cell::Float(NumericWidth::F32, _) => {
            Value::Float(widen_f32_pattern(u32::try_from(pattern).ok()?))
        }
        Cell::Float(width, bits) => float_from_pattern(pattern, bits_width(bits)?, width)?,
    })
}

#[cfg(test)]
#[path = "bits_list_test.rs"]
mod bits_list_test;
