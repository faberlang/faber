//! Numeric and raw-bits marker recognition, width relations, and shared type queries.
//!
//! Semantic resolution/lowering supplies canonical marker strings or syntax arguments and
//! interns the resulting types in its `TypeTable`. Typechecking and lowering consumers use
//! the same width/assignability/conversion predicates so policy families do not accidentally
//! cross implicit boundaries. Interval endpoint arithmetic lives in `crate::numeric_range`;
//! runtime arithmetic, diagnostics rendering, and target layout are not implemented here.
//!
//! Marker matching is exact and locale-neutral. Type queries require IDs from the supplied
//! arena, coherent primitive/width combinations, and terminating alias chains; most peel only
//! aliases, not access wrappers. `inf` has no finite range, and `None` from a width/range query
//! is not a missing inference result unless that query explicitly says so.
//!
//! Lowering routines mutate only the supplied arena and call `report` for structured failures,
//! returning an interned `Type::Error` for recovery. Unrecognized standalone syntax instead
//! returns `None` without reporting. Callers attach spans, own diagnostic policy, and must not
//! treat recovery IDs as successful typing. Other queries are read-only except for type-table
//! memoization; there is no file or process I/O here. Invalid arena/interner IDs can panic,
//! callback panics propagate, and recursive alias queries have no depth guard.

use crate::decimal_format::DecimalFormat;
use crate::float_format::FloatFormat;
use crate::index::{IndexExpr, IndexId};
use crate::{FloatPolicy, InferVar, IntPolicy, MarkerFamily, Primitive, Type, TypeId, TypeTable};
use handroll::{Magnus, wide_limbs};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Maximum static bit width admitted for parameterized `signed[W]`, `unsigned[W]`, and `bits[W]`.
pub const MAX_STATIC_BIT_WIDTH: u16 = u16::MAX;

/// Locale-neutral marker for a fixed-width number or the unbounded integer.
///
/// The marker describes a carrier, not its overflow policy or a target's support for it.
/// Family compatibility is checked by `from_marker`; constructing a variant alone does not
/// validate its use with a `Primitive`. Serialized enum order is part of existing data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NumericWidth {
    /// Signed 8-bit integer.
    I8,
    /// Signed 16-bit integer.
    I16,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer; effective width of bare `numerus`.
    I64,
    /// Non-standard signed integer width (`2..=65535` excluding `8`, `16`, `32`, `64`).
    SignedBits(u16),
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer.
    U64,
    /// Non-standard unsigned integer width (`1..=65535` excluding `8`, `16`, `32`, `64`).
    UnsignedBits(u16),
    /// Binary16 float with 11 significand bits and maximum finite exponent 15.
    F16,
    /// Bfloat16 float with 8 significand bits and maximum finite exponent 127.
    BF16,
    /// Binary32 float with 24 significand bits.
    F32,
    /// Binary64 float with 53 significand bits; effective width of bare `fractus`.
    F64,
    /// Decimal `numerus` carrier: an `i64` scaled by `10^-8`, not a binary float.
    D64,
    /// Unbounded integer `inf`: finite integer values without fixed magnitude limits.
    /// There is no infinity value and `integer_range()` returns `None`. Kept before
    /// later extensions to preserve serialized indices of earlier variants.
    Inf,
    /// Parameterized binary float `float[E, M]` or `float[S, E, M]` for formats other
    /// than the canonical aliases `f16` (`float[5, 10]`), `bf16` (`float[8, 7]`),
    /// `f32` (`float[8, 23]`), and `f64` (`float[11, 52]`). Kept at the end to
    /// preserve existing serialized indices.
    FloatBits(FloatFormat),
    /// Parameterized fixed-point decimal `decimal[W, S]` or `decimal[S]` for formats
    /// other than the canonical alias `d64` (`decimal[64, 8]` / `decimal[8]`). Appended
    /// at the end to preserve existing serialized indices.
    DecimalBits(DecimalFormat),
}

/// A computed numeric width constant, represented without losing integer precision or NaN bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WidthConstant {
    /// A signed or unsigned integer endpoint fitting `i128` (including `u64::MAX` and `i128::MIN/MAX`).
    Integer(i128),
    /// A signed or unsigned integer endpoint beyond `i128` (e.g. `u128::MAX`, `i256::MIN/MAX`).
    BigInteger(Magnus),
    /// An IEEE binary64 carrier encoding of a float endpoint or canonical quiet NaN.
    FloatBits(u64),
}

/// Compute a ruled numeric width constant. Unsupported widths and members return `None`.
///
/// Parameterized float formats are intentionally excluded; this helper covers only the
/// primitive float widths. Invalid manually constructed integer widths are also rejected.
#[must_use]
pub fn width_constant(width: NumericWidth, member: &str) -> Option<WidthConstant> {
    if let Some((min, max)) = width.integer_range() {
        return match member {
            "MIN" => Some(WidthConstant::Integer(min)),
            "MAX" => Some(WidthConstant::Integer(max)),
            _ => None,
        };
    }
    if let Some((min, max)) = width.integer_bounds_magnus() {
        return match member {
            "MIN" => Some(
                min.to_i128()
                    .map_or(WidthConstant::BigInteger(min), WidthConstant::Integer),
            ),
            "MAX" => Some(
                max.to_i128()
                    .map_or(WidthConstant::BigInteger(max), WidthConstant::Integer),
            ),
            _ => None,
        };
    }
    let format = match width {
        NumericWidth::F16 => FloatFormat::F16,
        NumericWidth::BF16 => FloatFormat::BF16,
        NumericWidth::F32 => FloatFormat::F32,
        NumericWidth::F64 => FloatFormat::F64,
        _ => return None,
    };
    let bits = match member {
        "MIN" => format.min_finite().to_bits(),
        "MAX" => format.max_finite().to_bits(),
        "NAN" => 0x7ff8_0000_0000_0000,
        _ => return None,
    };
    Some(WidthConstant::FloatBits(bits))
}

/// Raw-bits width marker (`b8`, `b16`, `b32`, `b64`, `b128`, `b256`, `b512`, or `bits[1..=65535]`).
///
/// Bits are not numbers: a `bits[W]` is exactly `W` bits with no arithmetic and no
/// numeric widening. The power-of-two shorthands (`b8`, `b16`, `b32`, `b64`, `b128`,
/// `b256`, `b512`) are canonical aliases for `bits[8]` .. `bits[512]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BitsWidth {
    /// Raw 8-bit container with no signed interpretation.
    B8,
    /// Raw 16-bit container with no signed interpretation.
    B16,
    /// Raw 32-bit container with no signed interpretation.
    B32,
    /// Raw 64-bit container with no signed interpretation.
    B64,
    /// Parameterized raw-bits width (`bits[1]`–`bits[65535]` excluding `8`, `16`, `32`, `64`).
    /// Appended to preserve earlier serialized discriminants; construct via [`Self::from_bits`].
    Width(u16),
}

/// Canonical marker table for raw-bits widths `0..=64` (`b8`/`b16`/`b32`/`b64` for byte-aligned
/// widths, `bits[W]` for all other widths).
const BITS_WIDTH_MARKERS: [&str; 65] = [
    "bits[0]", "bits[1]", "bits[2]", "bits[3]", "bits[4]", "bits[5]", "bits[6]", "bits[7]", "b8",
    "bits[9]", "bits[10]", "bits[11]", "bits[12]", "bits[13]", "bits[14]", "bits[15]", "b16",
    "bits[17]", "bits[18]", "bits[19]", "bits[20]", "bits[21]", "bits[22]", "bits[23]", "bits[24]",
    "bits[25]", "bits[26]", "bits[27]", "bits[28]", "bits[29]", "bits[30]", "bits[31]", "b32",
    "bits[33]", "bits[34]", "bits[35]", "bits[36]", "bits[37]", "bits[38]", "bits[39]", "bits[40]",
    "bits[41]", "bits[42]", "bits[43]", "bits[44]", "bits[45]", "bits[46]", "bits[47]", "bits[48]",
    "bits[49]", "bits[50]", "bits[51]", "bits[52]", "bits[53]", "bits[54]", "bits[55]", "bits[56]",
    "bits[57]", "bits[58]", "bits[59]", "bits[60]", "bits[61]", "bits[62]", "bits[63]", "b64",
];

impl PartialOrd for BitsWidth {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BitsWidth {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.bits().cmp(&other.bits())
    }
}

impl BitsWidth {
    /// Parse power-of-two raw-bits shorthands (`b8`, `b16`, `b32`, `b64`, `b128`, `b256`, `b512`)
    /// with no whitespace or case folding. Other widths use `bits[W]`.
    #[must_use]
    pub fn from_marker(marker: &str) -> Option<Self> {
        match marker {
            "b8" => Some(Self::B8),
            "b16" => Some(Self::B16),
            "b32" => Some(Self::B32),
            "b64" => Some(Self::B64),
            "b128" => Some(Self::Width(128)),
            "b256" => Some(Self::Width(256)),
            "b512" => Some(Self::Width(512)),
            _ => None,
        }
    }

    /// Construct the canonical raw-bits width for `bits` in `1..=65535`, normalizing
    /// `{8, 16, 32, 64}` to `B8`/`B16`/`B32`/`B64`.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Option<Self> {
        match bits {
            0 => None,
            8 => Some(Self::B8),
            16 => Some(Self::B16),
            32 => Some(Self::B32),
            64 => Some(Self::B64),
            _ => Some(Self::Width(bits)),
        }
    }

    /// Validate a concrete parameterized raw-bits width (`1..=65535`).
    pub fn parameterized_bits(bits: u64) -> Result<Self, WidthLowerIssue> {
        let bits = u16::try_from(bits).map_err(|_| WidthLowerIssue::ParamBitsInvalidWidth)?;
        Self::from_bits(bits).ok_or(WidthLowerIssue::ParamBitsInvalidWidth)
    }

    /// Validate a raw-bits extent index (`bits[W]`). Returns `Ok(None)` for static
    /// symbolic extents, `Ok(Some(width))` for concrete `1..=65535`, or a structured error.
    pub fn parameterized_bits_index(
        index: IndexId,
        types: &TypeTable,
    ) -> Result<Option<Self>, WidthLowerIssue> {
        fn is_static(index: IndexId, types: &TypeTable) -> bool {
            match types.get_index(index) {
                IndexExpr::Literal(_) | IndexExpr::Param(_) => true,
                IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                    is_static(*base, types)
                }
                IndexExpr::Divide { numerator, .. } => is_static(*numerator, types),
                IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                    is_static(*lhs, types) && is_static(*rhs, types)
                }
                IndexExpr::Runtime(_)
                | IndexExpr::Tuple(_)
                | IndexExpr::LengthRange { .. }
                | IndexExpr::Infer(_)
                | IndexExpr::Unspecified => false,
            }
        }
        if !is_static(index, types) {
            return Err(WidthLowerIssue::ParamBitsExtentNotStatic);
        }
        match crate::evaluate_index_dimension(index, types) {
            Ok(Some(bits)) => Self::parameterized_bits(bits).map(Some),
            Ok(None) => Ok(None),
            Err(_) => Err(WidthLowerIssue::ParamBitsInvalidWidth),
        }
    }

    /// Number of bits in the container (`1..=65535`).
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.bits_u16() as u32
    }

    /// Number of bits in the container as `u16` (`1..=65535`).
    #[must_use]
    pub const fn bits_u16(self) -> u16 {
        match self {
            Self::B8 => 8,
            Self::B16 => 16,
            Self::B32 => 32,
            Self::B64 => 64,
            Self::Width(n) => n,
        }
    }

    /// Number of bits in the container as `u8` when `<= 64` (saturates to `u8::MAX` above 255).
    #[must_use]
    pub const fn bits_u8(self) -> u8 {
        let bits = self.bits_u16();
        if bits <= u8::MAX as u16 {
            bits as u8
        } else {
            u8::MAX
        }
    }

    /// Number of 64-bit limbs needed to store this raw-bits value (`ceil(W / 64)`).
    #[must_use]
    pub const fn limb_count(self) -> usize {
        wide_limbs::limb_count(self.bits_u16())
    }

    /// Whether this width is a positive multiple of 32 bits (`W >= 32 && W % 32 == 0`).
    #[must_use]
    pub const fn is_word_aligned(self) -> bool {
        let bits = self.bits_u16();
        bits >= 32 && bits % 32 == 0
    }

    /// Number of 32-bit words when this width is a positive multiple of 32 bits (`W / 32`).
    #[must_use]
    pub const fn word_count(self) -> Option<u16> {
        if self.is_word_aligned() {
            Some(self.bits_u16() / 32)
        } else {
            None
        }
    }

    /// Construct the canonical raw-bits width for `words` 32-bit words (`1..=2047`).
    #[must_use]
    pub const fn from_word_count(words: u64) -> Option<Self> {
        if words == 0 || words > MAX_WORDS_COUNT {
            return None;
        }
        Self::from_bits((words as u16) * 32)
    }

    /// Whether this width is one of the four 64-bit-and-under byte-aligned widths (`8`, `16`, `32`, `64`).
    #[must_use]
    pub const fn is_byte_aligned(self) -> bool {
        matches!(self, Self::B8 | Self::B16 | Self::B32 | Self::B64)
    }

    /// Whether this width is outside `{b8, b16, b32, b64}` (either non-byte-aligned or wide `> 64`).
    #[must_use]
    pub const fn is_non_byte(self) -> bool {
        matches!(self, Self::Width(_))
    }

    /// Whether this width exceeds 64 bits (`65..=65535`).
    #[must_use]
    pub const fn is_wide(self) -> bool {
        self.bits_u16() > 64
    }

    /// Whether this width exceeds 128 bits (`129..=65535`), requiring fixed-limb carriers.
    #[must_use]
    pub const fn is_over_128(self) -> bool {
        self.bits_u16() > 128
    }

    /// Unsigned bitmask covering the low `self.bits()` bits (`u64::MAX` for `>= 64`).
    #[must_use]
    pub const fn mask_u64(self) -> u64 {
        let bits = self.bits();
        if bits >= 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        }
    }

    /// Unsigned bitmask covering the low `self.bits()` bits (`u128::MAX` for `>= 128`).
    #[must_use]
    pub const fn mask_u128(self) -> u128 {
        let bits = self.bits();
        if bits >= 128 {
            u128::MAX
        } else {
            (1_u128 << bits) - 1
        }
    }

    /// Signed-carrier bitmask covering the low `self.bits()` bits (overflow-safe for `63` and `64`).
    #[must_use]
    pub const fn mask_i64(self) -> i64 {
        self.mask_u64().cast_signed()
    }

    /// Canonical bare shorthand (`b8`, `b16`, `b32`, `b64`, `b128`, `b256`, `b512`), if one exists.
    #[must_use]
    pub const fn shorthand_marker(self) -> Option<&'static str> {
        match self {
            Self::B8 => Some("b8"),
            Self::B16 => Some("b16"),
            Self::B32 => Some("b32"),
            Self::B64 => Some("b64"),
            Self::Width(128) => Some("b128"),
            Self::Width(256) => Some("b256"),
            Self::Width(512) => Some("b512"),
            Self::Width(_) => None,
        }
    }

    /// Source marker spelling (`b8`..`b512` for power-of-two shorthands, `bits[W]` otherwise).
    #[must_use]
    pub fn faber_marker(self) -> Cow<'static, str> {
        if let Some(short) = self.shorthand_marker() {
            return Cow::Borrowed(short);
        }
        let bits = self.bits_u16();
        if let Some(&static_marker) = BITS_WIDTH_MARKERS.get(usize::from(bits)) {
            return Cow::Borrowed(static_marker);
        }
        Cow::Owned(format!("bits[{bits}]"))
    }
}

/// Maximum shorthand word count (`w1`..`w32`).
pub const MAX_WORDS_SHORTHAND: u64 = 32;

/// Maximum static word count for `words[N]` (`32 * 2047 = 65504 <= 65535`).
pub const MAX_WORDS_COUNT: u64 = (MAX_STATIC_BIT_WIDTH as u64) / 32;

/// Maximum shorthand page count (`p1`..`p32`).
pub const MAX_PAGES_SHORTHAND: u64 = 32;

/// Maximum static page count for `pages[N]` (`1..=65535`).
pub const MAX_PAGES_COUNT: u64 = MAX_STATIC_BIT_WIDTH as u64;

/// Whether `index` is built solely from static extent leaves (`Literal`, `Param`, and arithmetic).
#[must_use]
pub fn is_static_extent_index(index: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index) {
        IndexExpr::Literal(_) | IndexExpr::Param(_) => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            is_static_extent_index(*base, types)
        }
        IndexExpr::Divide { numerator, .. } => is_static_extent_index(*numerator, types),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            is_static_extent_index(*lhs, types) && is_static_extent_index(*rhs, types)
        }
        IndexExpr::Runtime(_)
        | IndexExpr::Tuple(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}

/// Whether a symbolic or concrete bit-width index is statically known to be a
/// positive multiple of 32 bits (`32 * N`, e.g. `words[N]`, `words[A + B]`, `bits[64]`).
#[must_use]
pub fn is_index_multiple_of_32(index: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index) {
        IndexExpr::Literal(n) => *n >= 32 && *n % 32 == 0,
        IndexExpr::Scale { factor, .. } => *factor >= 32 && *factor % 32 == 0,
        IndexExpr::Affine { base, offset } => {
            offset % 32 == 0 && is_index_multiple_of_32(*base, types)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            is_index_multiple_of_32(*lhs, types) && is_index_multiple_of_32(*rhs, types)
        }
        _ => false,
    }
}

fn parse_prefixed_sugar_count(name: &str, prefix: char) -> Option<u64> {
    let digits = name.strip_prefix(prefix)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if digits.len() > 1 && digits.starts_with('0') {
        return None;
    }
    digits.parse::<u64>().ok()
}

/// Parse a `wN` type-position word-count marker (`w0`, `w1`..`w32`, `w33`, ...).
///
/// Requires `w` followed by canonical decimal digits with no leading zeros
/// (except `w0`). Returns `None` for non-digit suffixes or leading-zero
/// spellings like `w01`.
#[must_use]
pub fn parse_words_sugar_count(name: &str) -> Option<u64> {
    parse_prefixed_sugar_count(name, 'w')
}

/// Whether `name` is a valid short-sugar multi-word type marker (`w1`..`w32`).
#[must_use]
pub fn is_words_sugar_name(name: &str) -> bool {
    matches!(parse_words_sugar_count(name), Some(1..=MAX_WORDS_SHORTHAND))
}

/// Parse a `pN` type-position page-count marker (`p0`, `p1`..`p32`, `p33`, ...).
///
/// Requires `p` followed by canonical decimal digits with no leading zeros
/// (except `p0`). Returns `None` for non-digit suffixes or leading-zero
/// spellings like `p01`.
#[must_use]
pub fn parse_pages_sugar_count(name: &str) -> Option<u64> {
    parse_prefixed_sugar_count(name, 'p')
}

/// Whether `name` is a valid short-sugar page-buffer type marker (`p1`..`p32`).
#[must_use]
pub fn is_pages_sugar_name(name: &str) -> bool {
    matches!(parse_pages_sugar_count(name), Some(1..=MAX_PAGES_SHORTHAND))
}

/// Static marker table for signed integer bit widths `0..=63` (`i0`..`i63`).
const SIGNED_BIT_MARKERS: [&str; 64] = [
    "i0", "i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8", "i9", "i10", "i11", "i12", "i13", "i14",
    "i15", "i16", "i17", "i18", "i19", "i20", "i21", "i22", "i23", "i24", "i25", "i26", "i27",
    "i28", "i29", "i30", "i31", "i32", "i33", "i34", "i35", "i36", "i37", "i38", "i39", "i40",
    "i41", "i42", "i43", "i44", "i45", "i46", "i47", "i48", "i49", "i50", "i51", "i52", "i53",
    "i54", "i55", "i56", "i57", "i58", "i59", "i60", "i61", "i62", "i63",
];

/// Static marker table for unsigned integer bit widths `0..=63` (`u0`..`u63`).
const UNSIGNED_BIT_MARKERS: [&str; 64] = [
    "u0", "u1", "u2", "u3", "u4", "u5", "u6", "u7", "u8", "u9", "u10", "u11", "u12", "u13", "u14",
    "u15", "u16", "u17", "u18", "u19", "u20", "u21", "u22", "u23", "u24", "u25", "u26", "u27",
    "u28", "u29", "u30", "u31", "u32", "u33", "u34", "u35", "u36", "u37", "u38", "u39", "u40",
    "u41", "u42", "u43", "u44", "u45", "u46", "u47", "u48", "u49", "u50", "u51", "u52", "u53",
    "u54", "u55", "u56", "u57", "u58", "u59", "u60", "u61", "u62", "u63",
];

/// Parse a canonical `i<N>` or `u<N>` marker (no leading zeros except `0`).
fn parse_prefixed_int_width(name: &str) -> Option<(bool, u64)> {
    if let Some(count) = parse_prefixed_sugar_count(name, 'i') {
        return Some((true, count));
    }
    parse_prefixed_sugar_count(name, 'u').map(|count| (false, count))
}

/// Return `Some((signed, count))` when `name` is an integer-width-shaped spelling (`i0`, `i1`,
/// `u0`, `i65`, `u65`, …) outside the admitted bare shorthand set (`i2..=i64`, `u1..=u64`,
/// plus power-of-two wide shorthands `i128`/`u128`, `i256`/`u256`, `i512`/`u512`).
#[must_use]
pub fn parse_out_of_range_int_width(name: &str) -> Option<(bool, u64)> {
    let (signed, count) = parse_prefixed_int_width(name)?;
    let valid = if signed {
        (2..=64).contains(&count) || matches!(count, 128 | 256 | 512)
    } else {
        (1..=64).contains(&count) || matches!(count, 128 | 256 | 512)
    };
    (!valid).then_some((signed, count))
}

/// Row-padded 32-bit word count for a packed `tensor<uK|iK, dims>` (inner row padded to a
/// whole number of 32-bit words, LSB-first, matching MLX `group_affine`).
///
/// Returns `None` on empty dimensions or arithmetic overflow.
#[must_use]
pub fn packed_tensor_word_count(dims: &[u64], bits: u8) -> Option<u64> {
    let (&inner, outer) = dims.split_last()?;
    let inner_bits = u128::from(inner).checked_mul(u128::from(bits))?;
    let row_words = inner_bits.checked_add(31)? / 32;
    let total_words = outer
        .iter()
        .try_fold(row_words, |acc, &dim| acc.checked_mul(u128::from(dim)))?;
    u64::try_from(total_words).ok()
}

/// Reserved former decimal marker, retained only to select the removal diagnostic.
/// It is recognized in type positions but never produces a valid numeric width.
pub const REMOVED_D32_MARKER: &str = "d32";

/// Family mismatch or unknown width marker for a primitive family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidthError {
    /// Unknown spelling or a marker/family combination without a more specific failure.
    UnrecognizedMarker,
    /// `d32` in the `numerus` family; `d64` is the only admitted decimal marker.
    RemovedDecimal,
    /// A binary-float marker was supplied for `numerus`.
    FloatOnInt,
    /// An integer marker, including `inf`, was supplied for `fractus`.
    IntOnFloat,
}

/// Typed failure identity for width-family type lowering.
///
/// Producers report this value instead of prose so callers attach the
/// diagnostic issue directly; locale packs own the user-facing sentences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidthLowerIssue {
    /// Width sugar (`f32`, `tf32`, …) cannot accept type parameters.
    Params,
    /// The reserved former `d32` marker was used; only `d64` remains a decimal width.
    RemovedDecimalWidth,
    /// `modulus` requires exactly one width marker.
    ModularWordRequired,
    /// `modulus` argument is not a bare width marker.
    ModularWordShape,
    /// `modulus` marker is not a supported signed/unsigned width or `inf`.
    /// Float markers use `ModularWordUnsignedRequired` instead.
    ModularWordUnsupported,
    /// `modulus` marker is a binary-float spelling; the name is historical.
    /// Signed integer widths are admitted despite the diagnostic identity's wording.
    ModularWordUnsignedRequired,
    /// `saturatus` requires exactly one width marker.
    SaturatingWordRequired,
    /// `saturatus` argument is not a bare width marker.
    SaturatingWordShape,
    /// `saturatus` marker is not a supported integer, binary float, or `inf` marker.
    SaturatingWordUnsupported,
    /// `exactus` (en `trapping`) requires exactly one width marker.
    TrappingWordRequired,
    /// `exactus` argument is not a bare width marker.
    TrappingWordShape,
    /// `exactus` marker is not a supported integer, binary float, decimal, or `inf` marker.
    TrappingWordUnsupported,
    /// A range after a store policy's width has an end that is a name (a size
    /// or a constant); only integer literals and `∞` fold at compile time.
    RangedBoundNotConstant,
    /// A range end names an ordinary run-time value rather than a size
    /// witness; the value needs a `let size N ← n` declaration to name it.
    RangedBoundValueName,
    /// A range follows a bare width marker (`u8<0‥8>`): the policy word is
    /// mandatory, so the edge behaviour is always visible.
    RangedPolicyWordRequired,
    /// The ranged path requires exactly two arguments: a width followed by one range.
    RangedArity,
    /// The range holds no value (`5‥5`, `5…3`).
    RangedEmpty,
    /// A bound lies outside the width the range refines (including `∞` as a
    /// lower bound or `-∞` as an upper bound).
    RangedOutsideWidth,
    /// An unsigned width with a negative lower bound.
    RangedUnsignedNegative,
    /// The ranged policy cannot refine this width; only binary f32/f64 ranges are supported.
    /// `inf` also rejects finite refinements; the full `-∞…∞` spelling is admitted by
    /// `lower_ranged_word` as bare `inf`.
    RangedWidthUnsupported,
    /// A bound is a float literal but the refined width is an integer.
    RangedFloatBoundOnInteger,
    /// A list length range (`list<T, size lo‥hi>`) has an end that is a name or a
    /// size; only integer literals and `∞` fold at compile time.
    RangedListBoundNotConstant,
    /// A list length range is empty, starts at `∞`, or exceeds `u64` representation.
    /// Examples of empty ranges include `4‥4` and `5…3`.
    RangedListEmpty,
    /// A list length endpoint is negative, including `-∞` on the upper side.
    RangedListBoundNegative,
    /// A store policy word with a range around a list
    /// (`saturating<list<T>, 0‥3>`, `wrapping<list<T>, 0‥3>`,
    /// `trapping<list<T>, 1…3>`): a list length range is spelled
    /// `list<T, size lo‥hi>` and always traps, so no policy word wraps a list. The
    /// one-argument shapes (`wrapping<list<T>>`) keep their own width-shape
    /// issues.
    RangedListPolicyWord,
    /// Parameterized float `float[E, M]` / `float[S, E, M]` extent is not a static size.
    ParamFloatExtentNotStatic,
    /// Parameterized float `float[E, M]` / `float[S, E, M]` violates `S in 0..=1`,
    /// `E in 1..=11` (`E >= 2` when `M >= 1`), `M in 0..=52`, or `S + E + M <= 64`.
    ParamFloatInvalidFormat,
    /// A parameterized integer extent is not static.
    ParamIntExtentNotStatic,
    /// A parameterized integer width is outside its allowed range.
    ParamIntInvalidWidth,
    /// A parameterized raw-bits extent is not static.
    ParamBitsExtentNotStatic,
    /// A parameterized raw-bits width is outside `1..=64`.
    ParamBitsInvalidWidth,
    /// Bare `bits` used as a concrete type without an explicit `[W]` width.
    BareBitsRequiresWidth,
    /// Parameterized decimal `decimal[S]` / `decimal[W, S]` extent is not a static size.
    ParamDecimalExtentNotStatic,
    /// Parameterized decimal `decimal[S]` / `decimal[W, S]` violates `W in 2..=64`,
    /// `S >= 0`, or `10^S <= 2^(W - 1) - 1`.
    ParamDecimalInvalidFormat,
    /// A parameterized multi-word extent (`words[N]`) is not static.
    ParamWordsExtentNotStatic,
    /// A parameterized page-buffer extent (`pages[N]`) is not static.
    ParamPagesExtentNotStatic,
}

impl WidthLowerIssue {
    /// Diagnostic key for arguments supplied to standalone width sugar.
    pub const WIDTH_MARKER_PARAMS: &str = "width_marker_params";
    /// Diagnostic key for the reserved former `d32` marker.
    pub const REMOVED_DECIMAL_WIDTH: &str = "removed_decimal_width_d32";
    /// Diagnostic key for incorrect `modulus` argument count.
    pub const MODULAR_WORD_WIDTH_REQUIRED: &str = "modular_word_width_required";
    /// Diagnostic key for a non-marker `modulus` argument.
    pub const MODULAR_WORD_WIDTH_SHAPE: &str = "modular_word_width_shape";
    /// Diagnostic key for an unsupported `modulus` marker.
    pub const UNSUPPORTED_MODULAR_WORD_WIDTH: &str = "unsupported_modular_word_width";
    /// Diagnostic key for a floating marker supplied to `modulus`.
    pub const MODULAR_WORD_UNSIGNED_WIDTH_REQUIRED: &str = "modular_word_unsigned_width_required";
    /// Diagnostic key for incorrect `saturatus` argument count.
    pub const SATURATING_WORD_WIDTH_REQUIRED: &str = "saturating_word_width_required";
    /// Diagnostic key for a non-marker `saturatus` argument.
    pub const SATURATING_WORD_WIDTH_SHAPE: &str = "saturating_word_width_shape";
    /// Diagnostic key for an unsupported `saturatus` marker.
    pub const UNSUPPORTED_SATURATING_WORD_WIDTH: &str = "unsupported_saturating_word_width";
    /// Diagnostic key for incorrect `exactus` argument count.
    pub const TRAPPING_WORD_WIDTH_REQUIRED: &str = "trapping_word_width_required";
    /// Diagnostic key for a non-marker `exactus` argument.
    pub const TRAPPING_WORD_WIDTH_SHAPE: &str = "trapping_word_width_shape";
    /// Diagnostic key for an unsupported `exactus` marker.
    pub const UNSUPPORTED_TRAPPING_WORD_WIDTH: &str = "unsupported_trapping_word_width";
    /// Diagnostic key for a nonliteral ranged-integer endpoint.
    pub const RANGED_BOUND_NOT_CONSTANT: &str = "ranged_policy_bound_not_constant";
    /// Diagnostic key for a value binding used as a ranged-integer endpoint.
    pub const RANGED_BOUND_VALUE_NAME: &str = "ranged_policy_bound_value_name";
    /// Diagnostic key for a value range written without its policy word.
    pub const RANGED_POLICY_WORD_REQUIRED: &str = "ranged_policy_word_required";
    /// Diagnostic key for a ranged-policy argument shape other than width then range.
    pub const RANGED_ARITY: &str = "ranged_policy_arity";
    /// Diagnostic key for an empty integer range.
    pub const RANGED_EMPTY: &str = "ranged_policy_range_empty";
    /// Diagnostic key for a range beyond its width or an infinity on the wrong side.
    pub const RANGED_OUTSIDE_WIDTH: &str = "ranged_policy_range_outside_width";
    /// Diagnostic key for a negative lower bound on an unsigned width.
    pub const RANGED_UNSIGNED_NEGATIVE: &str = "ranged_policy_unsigned_negative_bound";
    /// Diagnostic key for a width that cannot carry the requested value range.
    pub const RANGED_WIDTH_UNSUPPORTED: &str = "ranged_policy_width_unsupported";
    /// Diagnostic key for a float bound written on an integer width.
    pub const RANGED_FLOAT_BOUND_ON_INTEGER: &str = "ranged_policy_float_bound_integer_width";
    /// Diagnostic key for a nonliteral list-length endpoint.
    pub const RANGED_LIST_BOUND_NOT_CONSTANT: &str = "ranged_list_bound_not_constant";
    /// Diagnostic key for an empty or unrepresentable list-length range.
    pub const RANGED_LIST_EMPTY: &str = "ranged_list_range_empty";
    /// Diagnostic key for a negative list-length endpoint.
    pub const RANGED_LIST_BOUND_NEGATIVE: &str = "ranged_list_bound_negative";
    /// Diagnostic key for a list range wrapped in a numeric store-policy word.
    pub const RANGED_LIST_POLICY_WORD: &str = "ranged_list_policy_word";
    /// Diagnostic key for a non-static extent inside `float[E, M]` / `float[S, E, M]`.
    pub const PARAM_FLOAT_EXTENT_NOT_STATIC: &str = "param_float_extent_not_static";
    /// Diagnostic key for out-of-bounds `(S, E, M)` in `float[E, M]` / `float[S, E, M]`.
    pub const PARAM_FLOAT_INVALID_FORMAT: &str = "param_float_invalid_format";
    /// Diagnostic key for a non-static parameterized integer extent.
    pub const PARAM_INT_EXTENT_NOT_STATIC: &str = "param_int_extent_not_static";
    /// Diagnostic key for an out-of-bounds parameterized integer width.
    pub const PARAM_INT_INVALID_WIDTH: &str = "param_int_invalid_width";
    /// Diagnostic key for a non-static parameterized raw-bits extent.
    pub const PARAM_BITS_EXTENT_NOT_STATIC: &str = "param_bits_extent_not_static";
    /// Diagnostic key for an out-of-bounds parameterized raw-bits width.
    pub const PARAM_BITS_INVALID_WIDTH: &str = "param_bits_invalid_width";
    /// Diagnostic key for bare `bits` used as a type without `[W]`.
    pub const BARE_BITS_REQUIRES_WIDTH: &str = "bare_bits_requires_width";
    /// Diagnostic key for a non-static extent inside `decimal[S]` / `decimal[W, S]`.
    pub const PARAM_DECIMAL_EXTENT_NOT_STATIC: &str = "param_decimal_extent_not_static";
    /// Diagnostic key for out-of-bounds `(W, S)` in `decimal[S]` / `decimal[W, S]`.
    pub const PARAM_DECIMAL_INVALID_FORMAT: &str = "param_decimal_invalid_format";
    /// Diagnostic key for a non-static extent inside `words[N]`.
    pub const PARAM_WORDS_EXTENT_NOT_STATIC: &str = "param_words_extent_not_static";
    /// Diagnostic key for a non-static extent inside `pages[N]`.
    pub const PARAM_PAGES_EXTENT_NOT_STATIC: &str = "param_pages_extent_not_static";
    /// A list count written without the `size` marker: a bare number or name
    /// (`list<T, 4>`, retired) or a bare range (`list<T, 1…8>`, which would
    /// bound a value). The count is `list<T, size 4>` or `list<T, size 1…8>`.
    pub const LIST_COUNT_NEEDS_SIZE: &str = "list_count_needs_size";
    /// A capacity written without the `size` marker on a bounded head other
    /// than the list: `queue<T, 4>`, `stack<T, 4>`, `string<4>`, `ascii<4>`
    /// (not admitted). The capacity is `queue<T, size 4>` and so on.
    pub const CAPACITY_NEEDS_SIZE: &str = "capacity_needs_size";
    /// A vector lane count written without the `size` marker in the long form:
    /// a bare number, name or affine term (`vector<f32, 4>`, retired). The count
    /// is `vector<f32, size 4>`. The `vf32[4]` shorthand is unchanged: its
    /// brackets already mark an extent.
    pub const VECTOR_WIDTH_NEEDS_SIZE: &str = "vector_width_needs_size";

    /// Diagnostic issue identity for this failure.
    #[must_use]
    pub fn issue(self) -> &'static str {
        match self {
            Self::Params => Self::WIDTH_MARKER_PARAMS,
            Self::RemovedDecimalWidth => Self::REMOVED_DECIMAL_WIDTH,
            Self::ModularWordRequired => Self::MODULAR_WORD_WIDTH_REQUIRED,
            Self::ModularWordShape => Self::MODULAR_WORD_WIDTH_SHAPE,
            Self::ModularWordUnsupported => Self::UNSUPPORTED_MODULAR_WORD_WIDTH,
            Self::ModularWordUnsignedRequired => Self::MODULAR_WORD_UNSIGNED_WIDTH_REQUIRED,
            Self::SaturatingWordRequired => Self::SATURATING_WORD_WIDTH_REQUIRED,
            Self::SaturatingWordShape => Self::SATURATING_WORD_WIDTH_SHAPE,
            Self::SaturatingWordUnsupported => Self::UNSUPPORTED_SATURATING_WORD_WIDTH,
            Self::TrappingWordRequired => Self::TRAPPING_WORD_WIDTH_REQUIRED,
            Self::TrappingWordShape => Self::TRAPPING_WORD_WIDTH_SHAPE,
            Self::TrappingWordUnsupported => Self::UNSUPPORTED_TRAPPING_WORD_WIDTH,
            Self::RangedBoundNotConstant => Self::RANGED_BOUND_NOT_CONSTANT,
            Self::RangedBoundValueName => Self::RANGED_BOUND_VALUE_NAME,
            Self::RangedPolicyWordRequired => Self::RANGED_POLICY_WORD_REQUIRED,
            Self::RangedArity => Self::RANGED_ARITY,
            Self::RangedEmpty => Self::RANGED_EMPTY,
            Self::RangedOutsideWidth => Self::RANGED_OUTSIDE_WIDTH,
            Self::RangedUnsignedNegative => Self::RANGED_UNSIGNED_NEGATIVE,
            Self::RangedWidthUnsupported => Self::RANGED_WIDTH_UNSUPPORTED,
            Self::RangedFloatBoundOnInteger => Self::RANGED_FLOAT_BOUND_ON_INTEGER,
            Self::RangedListBoundNotConstant => Self::RANGED_LIST_BOUND_NOT_CONSTANT,
            Self::RangedListEmpty => Self::RANGED_LIST_EMPTY,
            Self::RangedListBoundNegative => Self::RANGED_LIST_BOUND_NEGATIVE,
            Self::RangedListPolicyWord => Self::RANGED_LIST_POLICY_WORD,
            Self::ParamFloatExtentNotStatic => Self::PARAM_FLOAT_EXTENT_NOT_STATIC,
            Self::ParamFloatInvalidFormat => Self::PARAM_FLOAT_INVALID_FORMAT,
            Self::ParamIntExtentNotStatic => Self::PARAM_INT_EXTENT_NOT_STATIC,
            Self::ParamIntInvalidWidth => Self::PARAM_INT_INVALID_WIDTH,
            Self::ParamBitsExtentNotStatic => Self::PARAM_BITS_EXTENT_NOT_STATIC,
            Self::ParamBitsInvalidWidth => Self::PARAM_BITS_INVALID_WIDTH,
            Self::BareBitsRequiresWidth => Self::BARE_BITS_REQUIRES_WIDTH,
            Self::ParamDecimalExtentNotStatic => Self::PARAM_DECIMAL_EXTENT_NOT_STATIC,
            Self::ParamDecimalInvalidFormat => Self::PARAM_DECIMAL_INVALID_FORMAT,
            Self::ParamWordsExtentNotStatic => Self::PARAM_WORDS_EXTENT_NOT_STATIC,
            Self::ParamPagesExtentNotStatic => Self::PARAM_PAGES_EXTENT_NOT_STATIC,
        }
    }
}

impl NumericWidth {
    /// Validate an integer extent index. `None` preserves a static symbolic term
    /// for later substitution; concrete expressions are checked against the width bounds.
    /// Index IDs must belong to `types` and their recursive terms must be acyclic.
    pub fn parameterized_integer_index(
        index: IndexId,
        signed: bool,
        types: &TypeTable,
    ) -> Result<Option<Self>, WidthLowerIssue> {
        fn is_static(index: IndexId, types: &TypeTable) -> bool {
            match types.get_index(index) {
                IndexExpr::Literal(_) | IndexExpr::Param(_) => true,
                IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                    is_static(*base, types)
                }
                IndexExpr::Divide { numerator, .. } => is_static(*numerator, types),
                IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                    is_static(*lhs, types) && is_static(*rhs, types)
                }
                IndexExpr::Runtime(_)
                | IndexExpr::Tuple(_)
                | IndexExpr::LengthRange { .. }
                | IndexExpr::Infer(_)
                | IndexExpr::Unspecified => false,
            }
        }
        if !is_static(index, types) {
            return Err(WidthLowerIssue::ParamIntExtentNotStatic);
        }
        match crate::evaluate_index_dimension(index, types) {
            Ok(Some(bits)) => Self::parameterized_integer(bits, signed).map(Some),
            Ok(None) => Ok(None),
            Err(_) => Err(WidthLowerIssue::ParamIntInvalidWidth),
        }
    }

    /// Validate a concrete parameterized integer extent (`2..=65535` signed, `1..=65535` unsigned).
    pub fn parameterized_integer(bits: u64, signed: bool) -> Result<Self, WidthLowerIssue> {
        let bits = u16::try_from(bits).map_err(|_| WidthLowerIssue::ParamIntInvalidWidth)?;
        let width = if signed {
            Self::signed_int(bits)
        } else {
            Self::unsigned_int(bits)
        };
        width.ok_or(WidthLowerIssue::ParamIntInvalidWidth)
    }

    /// Return the extent of a fixed integer width with the requested signedness.
    /// Invalid manually constructed widths and non-integer widths are rejected.
    #[must_use]
    pub fn parameterized_integer_extent(self, signed: bool) -> Option<u16> {
        if (signed && !self.is_signed_int()) || (!signed && !self.is_unsigned_int()) {
            return None;
        }
        let bits = self.int_bit_width()?;
        Self::parameterized_integer(u64::from(bits), signed).ok()?;
        Some(bits)
    }

    /// Construct the canonical signed integer width for `bits` in `2..=65535`, or `None`.
    #[must_use]
    pub const fn signed_int(bits: u16) -> Option<Self> {
        match bits {
            0 | 1 => None,
            8 => Some(Self::I8),
            16 => Some(Self::I16),
            32 => Some(Self::I32),
            64 => Some(Self::I64),
            _ => Some(Self::SignedBits(bits)),
        }
    }

    /// Construct the canonical unsigned integer width for `bits` in `1..=65535`, or `None`.
    #[must_use]
    pub const fn unsigned_int(bits: u16) -> Option<Self> {
        match bits {
            0 => None,
            8 => Some(Self::U8),
            16 => Some(Self::U16),
            32 => Some(Self::U32),
            64 => Some(Self::U64),
            _ => Some(Self::UnsignedBits(bits)),
        }
    }

    /// Construct the canonical binary-float width for `(signed, exp_bits, mant_bits)`, or `None`.
    ///
    /// Canonicalizes the four built-in aliases:
    /// - `(true, 5, 10)` -> `F16`
    /// - `(true, 8, 7)` -> `BF16`
    /// - `(true, 8, 23)` -> `F32`
    /// - `(true, 11, 52)` -> `F64`
    #[must_use]
    pub const fn float_bits(signed: bool, exp_bits: u8, mant_bits: u8) -> Option<Self> {
        let Some(format) = FloatFormat::new(signed, exp_bits, mant_bits) else {
            return None;
        };
        if signed {
            match (exp_bits, mant_bits) {
                (5, 10) => return Some(Self::F16),
                (8, 7) => return Some(Self::BF16),
                (8, 23) => return Some(Self::F32),
                (11, 52) => return Some(Self::F64),
                _ => {}
            }
        }
        Some(Self::FloatBits(format))
    }

    /// Parameterized binary-float descriptor for every binary float width (`f16`, `bf16`,
    /// `f32`, `f64`, and `FloatBits`); `None` for integer, decimal, and `inf` widths.
    #[must_use]
    pub const fn float_format(self) -> Option<FloatFormat> {
        match self {
            Self::F16 => Some(FloatFormat::F16),
            Self::BF16 => Some(FloatFormat::BF16),
            Self::F32 => Some(FloatFormat::F32),
            Self::F64 => Some(FloatFormat::F64),
            Self::FloatBits(format) => Some(format),
            _ => None,
        }
    }

    /// Whether this is a non-alias parameterized float width (`FloatBits`).
    #[must_use]
    pub const fn is_non_native_float(self) -> bool {
        matches!(self, Self::FloatBits(_))
    }

    /// Bit width of a binary float (`1..=64`); `None` for integer, decimal, and `inf` widths.
    #[must_use]
    pub const fn float_bit_width(self) -> Option<u8> {
        match self.float_format() {
            Some(format) => Some(format.total_bits()),
            None => None,
        }
    }

    /// Construct the canonical fixed-point decimal width for `(bits, scale)`, or `None`.
    ///
    /// Canonicalizes `(64, 8)` to `D64`. Admits `bits in 2..=64` and `10^scale <= 2^(bits - 1) - 1`.
    #[must_use]
    pub const fn decimal_bits(bits: u8, scale: u8) -> Option<Self> {
        let Some(format) = DecimalFormat::new(bits, scale) else {
            return None;
        };
        if bits == 64 && scale == 8 {
            return Some(Self::D64);
        }
        Some(Self::DecimalBits(format))
    }

    /// Validate parameterized decimal extent indices. `Ok(None)` preserves static symbolic terms
    /// for later substitution; concrete expressions are checked against the `(W, S)` bounds.
    pub fn parameterized_decimal_indices(
        width: IndexId,
        scale: IndexId,
        types: &TypeTable,
    ) -> Result<Option<Self>, WidthLowerIssue> {
        fn is_static(index: IndexId, types: &TypeTable) -> bool {
            match types.get_index(index) {
                IndexExpr::Literal(_) | IndexExpr::Param(_) => true,
                IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                    is_static(*base, types)
                }
                IndexExpr::Divide { numerator, .. } => is_static(*numerator, types),
                IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                    is_static(*lhs, types) && is_static(*rhs, types)
                }
                IndexExpr::Runtime(_)
                | IndexExpr::Tuple(_)
                | IndexExpr::LengthRange { .. }
                | IndexExpr::Infer(_)
                | IndexExpr::Unspecified => false,
            }
        }
        if !is_static(width, types) || !is_static(scale, types) {
            return Err(WidthLowerIssue::ParamDecimalExtentNotStatic);
        }
        let evaluated_width = crate::evaluate_index_dimension(width, types)
            .map_err(|_| WidthLowerIssue::ParamDecimalInvalidFormat)?;
        let evaluated_scale = crate::evaluate_index_dimension(scale, types)
            .map_err(|_| WidthLowerIssue::ParamDecimalInvalidFormat)?;
        match (evaluated_width, evaluated_scale) {
            (Some(w), Some(s)) => {
                let (Ok(bits), Ok(scale)) = (u8::try_from(w), u8::try_from(s)) else {
                    return Err(WidthLowerIssue::ParamDecimalInvalidFormat);
                };
                Self::decimal_bits(bits, scale)
                    .map(Some)
                    .ok_or(WidthLowerIssue::ParamDecimalInvalidFormat)
            }
            _ => Ok(None),
        }
    }

    /// Parameterized fixed-point decimal descriptor for every decimal width (`d64` and
    /// `DecimalBits`); `None` for integer, binary-float, and `inf` widths.
    #[must_use]
    pub const fn decimal_format(self) -> Option<DecimalFormat> {
        match self {
            Self::D64 => Some(DecimalFormat::D64),
            Self::DecimalBits(format) => Some(format),
            _ => None,
        }
    }

    /// Whether this is a non-alias parameterized decimal width (`DecimalBits`).
    #[must_use]
    pub const fn is_non_native_decimal(self) -> bool {
        matches!(self, Self::DecimalBits(_))
    }

    /// Carrier bit width of a fixed-point decimal (`2..=64`); `None` for non-decimal widths.
    #[must_use]
    pub const fn decimal_bit_width(self) -> Option<u8> {
        match self.decimal_format() {
            Some(format) => Some(format.bits()),
            None => None,
        }
    }

    /// Inclusive two's-complement carrier range `[-2^(W - 1), 2^(W - 1) - 1]` of a decimal width.
    #[must_use]
    pub const fn decimal_carrier_range(self) -> Option<(i128, i128)> {
        match self.decimal_format() {
            Some(format) => Some(format.carrier_range()),
            None => None,
        }
    }

    /// Whether this is a sub-64 non-native bit-packed integer width (`u1`–`u63`, `i2`–`i63`
    /// excluding `{8, 16, 32}`).
    #[must_use]
    pub const fn is_non_native_int(self) -> bool {
        matches!(self, Self::SignedBits(bits) | Self::UnsignedBits(bits) if bits < 64)
    }

    /// Whether this is a wide fixed integer width above 64 bits (`65..=65535`).
    #[must_use]
    pub const fn is_wide_int(self) -> bool {
        matches!(self, Self::SignedBits(bits) | Self::UnsignedBits(bits) if bits > 64)
    }

    /// Whether this is a wide fixed integer width above 128 bits (`129..=65535`),
    /// requiring fixed-count multi-limb carriers.
    #[must_use]
    pub const fn is_over_128_int(self) -> bool {
        matches!(self, Self::SignedBits(bits) | Self::UnsignedBits(bits) if bits > 128)
    }

    /// Whether this is any fixed signed or unsigned integer width (`1..=65535`), excluding
    /// `inf`, `d64`, and floats.
    #[must_use]
    pub const fn is_fixed_int(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::SignedBits(_)
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::UnsignedBits(_)
        )
    }

    /// Bit width of a fixed signed or unsigned integer (`1..=65535`); `None` for floats,
    /// decimal `d64`, and `inf`.
    #[must_use]
    pub const fn int_bit_width(self) -> Option<u16> {
        match self {
            Self::I8 | Self::U8 => Some(8),
            Self::I16 | Self::U16 => Some(16),
            Self::I32 | Self::U32 => Some(32),
            Self::I64 | Self::U64 => Some(64),
            Self::SignedBits(bits) | Self::UnsignedBits(bits) => Some(bits),
            Self::F16
            | Self::BF16
            | Self::F32
            | Self::F64
            | Self::FloatBits(_)
            | Self::D64
            | Self::DecimalBits(_)
            | Self::Inf => None,
        }
    }

    /// Number of 64-bit limbs required to hold this fixed integer width (`ceil(W / 64)`),
    /// or `None` for non-integer / unbounded widths.
    #[must_use]
    pub const fn int_limb_count(self) -> Option<usize> {
        let Some(bits) = self.int_bit_width() else {
            return None;
        };
        Some(wide_limbs::limb_count(bits))
    }

    /// Next native register width (`8`, `16`, `32`, `64`, or `128` bits) that holds a standalone
    /// scalar of this fixed integer width; `None` for non-integer widths and widths `> 128`.
    #[must_use]
    pub const fn native_carrier_bits(self) -> Option<u8> {
        let Some(bits) = self.int_bit_width() else {
            return None;
        };
        match bits {
            0..=8 => Some(8),
            9..=16 => Some(16),
            17..=32 => Some(32),
            33..=64 => Some(64),
            65..=128 => Some(128),
            _ => None,
        }
    }

    /// Recognize an exact primitive width marker that exposes numeric constants.
    ///
    /// This excludes decimal, unbounded, raw-bits and parameterized float widths.
    /// Locale-dependent bare primitive names are resolved separately.
    #[must_use]
    pub fn constant_marker(marker: &str) -> Option<Self> {
        let width = Self::from_marker(marker, Primitive::Int)
            .or_else(|_| Self::from_marker(marker, Primitive::Float))
            .ok()?;
        match width {
            Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::U8
            | Self::U16
            | Self::U32
            | Self::U64
            | Self::F16
            | Self::BF16
            | Self::F32
            | Self::F64 => Some(width),
            Self::SignedBits(bits) | Self::UnsignedBits(bits) if bits <= 64 => Some(width),
            Self::SignedBits(_)
            | Self::UnsignedBits(_)
            | Self::D64
            | Self::DecimalBits(_)
            | Self::Inf
            | Self::FloatBits(_) => None,
        }
    }

    /// Parse a width marker spelling for the given primitive family.
    ///
    /// # Errors
    ///
    /// Returns `RemovedDecimal` for `d32` on `numerus`, `FloatOnNumerus` for binary-float
    /// markers on `numerus`, and `IntOnFractus` for integer markers on `fractus`.
    /// Other unsupported spellings or primitive families return `UnrecognizedMarker`;
    /// notably `d64` on `fractus` has no dedicated mismatch error. Matching is exact.
    pub fn from_marker(marker: &str, prim: Primitive) -> Result<Self, WidthError> {
        match (marker, prim) {
            ("i8", Primitive::Int) => Ok(Self::I8),
            ("i16", Primitive::Int) => Ok(Self::I16),
            ("i32", Primitive::Int) => Ok(Self::I32),
            ("i64", Primitive::Int) => Ok(Self::I64),
            ("i128", Primitive::Int) => Ok(Self::SignedBits(128)),
            ("i256", Primitive::Int) => Ok(Self::SignedBits(256)),
            ("i512", Primitive::Int) => Ok(Self::SignedBits(512)),
            ("u8", Primitive::Int) => Ok(Self::U8),
            ("u16", Primitive::Int) => Ok(Self::U16),
            ("u32", Primitive::Int) => Ok(Self::U32),
            ("u64", Primitive::Int) => Ok(Self::U64),
            ("u128", Primitive::Int) => Ok(Self::UnsignedBits(128)),
            ("u256", Primitive::Int) => Ok(Self::UnsignedBits(256)),
            ("u512", Primitive::Int) => Ok(Self::UnsignedBits(512)),
            // Decimal carriers belong to integer despite their fractional scale;
            // binary-float markers still require the float family.
            ("d64", Primitive::Int) => Ok(Self::D64),
            // Marker spellings are locale-neutral and need no reader-pack lookup.
            ("inf", Primitive::Int) => Ok(Self::Inf),
            (REMOVED_D32_MARKER, Primitive::Int) => Err(WidthError::RemovedDecimal),
            ("f16" | "f32" | "f64" | "bf16", Primitive::Int) => Err(WidthError::FloatOnInt),
            ("f16", Primitive::Float) => Ok(Self::F16),
            ("bf16", Primitive::Float) => Ok(Self::BF16),
            ("f32", Primitive::Float) => Ok(Self::F32),
            ("f64", Primitive::Float) => Ok(Self::F64),
            (
                "i8" | "i16" | "i32" | "i64" | "i128" | "i256" | "i512" | "u8" | "u16" | "u32"
                | "u64" | "u128" | "u256" | "u512" | "inf",
                Primitive::Float,
            ) => Err(WidthError::IntOnFloat),
            _ => {
                if let Some((signed, count)) = parse_prefixed_int_width(marker)
                    && count <= 64
                    && let Ok(bits) = u16::try_from(count)
                {
                    let parsed = if signed {
                        Self::signed_int(bits)
                    } else {
                        Self::unsigned_int(bits)
                    };
                    if let Some(width) = parsed {
                        return match prim {
                            Primitive::Int => Ok(width),
                            Primitive::Float => Err(WidthError::IntOnFloat),
                            _ => Err(WidthError::UnrecognizedMarker),
                        };
                    }
                }
                Err(WidthError::UnrecognizedMarker)
            }
        }
    }

    /// Whether this is one of the fixed signed widths `signed[2..=65535]`; excludes `inf`.
    #[must_use]
    pub fn is_signed_int(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::SignedBits(_)
        )
    }

    /// Whether this is one of the fixed unsigned widths `unsigned[1..=65535]`.
    #[must_use]
    pub fn is_unsigned_int(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::UnsignedBits(_)
        )
    }

    /// Maximum of a fixed unsigned width (`<= 64` bits); `None` for wider, signed, float,
    /// decimal, and `inf` widths.
    #[must_use]
    pub fn unsigned_max(self) -> Option<u64> {
        match self {
            Self::U8 => Some(u64::from(u8::MAX)),
            Self::U16 => Some(u64::from(u16::MAX)),
            Self::U32 => Some(u64::from(u32::MAX)),
            Self::U64 => Some(u64::MAX),
            Self::UnsignedBits(bits) if (1..=63).contains(&bits) => Some((1u64 << bits) - 1),
            _ => None,
        }
    }

    /// Whether this is a binary float width, including `f16`, `bf16`, and parameterized
    /// `float[S, E, M]` widths; excludes `d64`.
    #[must_use]
    pub fn is_float(self) -> bool {
        matches!(
            self,
            Self::F16 | Self::BF16 | Self::F32 | Self::F64 | Self::FloatBits(_)
        )
    }

    /// Whether the width has no value bound (`inf`).
    #[must_use]
    pub fn is_unbounded(self) -> bool {
        self == Self::Inf
    }

    /// Canonical bare shorthand marker (`i2..=i64`, `i128`, `i256`, `i512`, `u1..=u64`,
    /// `u128`, `u256`, `u512`, `f16`, `bf16`, `f32`, `f64`, `d64`, `inf`), or `None` for
    /// parameterized widths without a bare shorthand (e.g. `signed[200]`, `float[4, 3]`).
    #[must_use]
    pub fn shorthand_marker(self) -> Option<&'static str> {
        match self {
            Self::I8 => Some("i8"),
            Self::I16 => Some("i16"),
            Self::I32 => Some("i32"),
            Self::I64 => Some("i64"),
            Self::SignedBits(128) => Some("i128"),
            Self::SignedBits(256) => Some("i256"),
            Self::SignedBits(512) => Some("i512"),
            Self::SignedBits(bits) => SIGNED_BIT_MARKERS.get(usize::from(bits)).copied(),
            Self::U8 => Some("u8"),
            Self::U16 => Some("u16"),
            Self::U32 => Some("u32"),
            Self::U64 => Some("u64"),
            Self::UnsignedBits(128) => Some("u128"),
            Self::UnsignedBits(256) => Some("u256"),
            Self::UnsignedBits(512) => Some("u512"),
            Self::UnsignedBits(bits) => UNSIGNED_BIT_MARKERS.get(usize::from(bits)).copied(),
            Self::F16 => Some("f16"),
            Self::BF16 => Some("bf16"),
            Self::F32 => Some("f32"),
            Self::F64 => Some("f64"),
            Self::FloatBits(_) | Self::DecimalBits(_) => None,
            Self::D64 => Some("d64"),
            Self::Inf => Some("inf"),
        }
    }

    /// Return the marker's Rust-like spelling, also used for diagnostics and source display.
    ///
    /// Despite the name, this is not a target-support or Rust primitive-type guarantee:
    /// `bf16`, `d64`, `inf`, non-native bit widths (`u6`, `i4`, …), and wide widths
    /// (`i256`, `signed[200]`, …) require consumer-specific carriers.
    #[must_use]
    pub fn rust_type(self) -> &'static str {
        if let Some(short) = self.shorthand_marker() {
            return short;
        }
        match self {
            Self::SignedBits(bits) if bits <= 128 => "i128",
            Self::UnsignedBits(bits) if bits <= 128 => "u128",
            Self::SignedBits(_) => "i64",
            Self::UnsignedBits(_) => "u64",
            Self::FloatBits(_) => "fractus",
            Self::DecimalBits(_) => Primitive::Decimal.canonical_name(),
            _ => "i64",
        }
    }

    /// Faber width marker spelling for pretty-print.
    #[must_use]
    pub fn faber_marker(self) -> Cow<'static, str> {
        if let Some(short) = self.shorthand_marker() {
            return Cow::Borrowed(short);
        }
        match self {
            Self::SignedBits(bits) => Cow::Owned(format!("signed[{bits}]")),
            Self::UnsignedBits(bits) => Cow::Owned(format!("unsigned[{bits}]")),
            _ => Cow::Borrowed(self.rust_type()),
        }
    }

    /// Locale-aware Faber type spelling for diagnostics and formatting (`"float"` / `"decimal"`
    /// for `en`, `"fractus"` / `"decimalis"` for `la`). Standard markers and shorthands return a
    /// borrowed static string; parameterized floats and decimals allocate their bracketed spelling.
    #[must_use]
    pub fn faber_spelling_with_heads(
        self,
        float_head: &str,
        decimal_head: &str,
    ) -> Cow<'static, str> {
        match self {
            Self::FloatBits(format) => Cow::Owned(format.format_spelling(float_head)),
            Self::DecimalBits(format) => Cow::Owned(format.format_spelling(decimal_head)),
            _ => self.faber_marker(),
        }
    }

    /// Locale-aware Faber integer/float spelling (`signed`/`unsigned`/`float` for `en`,
    /// `signatus`/`insignatus`/`fractus` for `la`).
    #[must_use]
    pub fn faber_spelling_localized(
        self,
        signed_head: &str,
        unsigned_head: &str,
        float_head: &str,
    ) -> Cow<'static, str> {
        if let Some(short) = self.shorthand_marker() {
            return Cow::Borrowed(short);
        }
        match self {
            Self::SignedBits(bits) => Cow::Owned(format!("{signed_head}[{bits}]")),
            Self::UnsignedBits(bits) => Cow::Owned(format!("{unsigned_head}[{bits}]")),
            Self::FloatBits(format) => Cow::Owned(format.format_spelling(float_head)),
            _ => self.faber_marker(),
        }
    }

    /// Locale-aware Faber type spelling for diagnostics and formatting (`"float"` for `en`,
    /// `"fractus"` for `la`). Standard markers return a borrowed static string; parameterized
    /// floats allocate `<float_head>[E, M]` or `<float_head>[0, E, M]` and parameterized
    /// decimals allocate `<decimal_head>[S]` or `<decimal_head>[W, S]`.
    #[must_use]
    pub fn faber_spelling(self, float_head: &str) -> Cow<'static, str> {
        let decimal_head = if float_head == "float" {
            "decimal"
        } else {
            Primitive::Decimal.canonical_name()
        };
        self.faber_spelling_with_heads(float_head, decimal_head)
    }

    /// Canonical Latin-canonicalized marker spelling for diagnostics and internal display.
    #[must_use]
    pub fn display_marker(self) -> Cow<'static, str> {
        self.faber_spelling_with_heads("fractus", Primitive::Decimal.canonical_name())
    }

    /// Family-local widening rank: a larger rank is strictly wider.
    fn signed_rank(self) -> Option<u16> {
        if self.is_signed_int() {
            self.int_bit_width()
        } else {
            None
        }
    }

    /// Family-local widening rank: a larger rank is strictly wider.
    fn unsigned_rank(self) -> Option<u16> {
        if self.is_unsigned_int() {
            self.int_bit_width()
        } else {
            None
        }
    }

    /// Family-local widening rank: a larger rank is strictly wider.
    ///
    /// `bf16` has no rank: its 8-bit significand is narrower than `f16`'s
    /// 11-bit one while its exponent range is wider, so neither contains the
    /// other and no widening edge exists between them.
    fn float_rank(self) -> Option<u8> {
        match self {
            Self::F16 => Some(0),
            Self::F32 => Some(1),
            Self::F64 => Some(2),
            _ => None,
        }
    }

    /// Decimal-digit scale exponent of the scaled-integer carrier.
    ///
    /// Returns `Some(8)` for `d64` and `Some(S)` for `decimal[W, S]`, whose value is a
    /// `W`-bit signed carrier times `10^-S`. Returns `None` for every non-decimal width.
    #[must_use]
    pub fn decimal_scale(self) -> Option<u32> {
        self.decimal_format().map(DecimalFormat::scale_u32)
    }

    /// Whether this is a scaled decimal width (`d64` or parameterized `decimal[W, S]`).
    #[must_use]
    pub fn is_decimal(self) -> bool {
        matches!(self, Self::D64 | Self::DecimalBits(_))
    }

    /// Whether `from` may flow into `to` implicitly (assignment, argument
    /// passing): lossless widening inside one number family only.
    ///
    /// Equality succeeds for every marker. Otherwise admits signed/unsigned family chains,
    /// unsigned to a strictly wider signed width, every fixed integer to `inf`, and
    /// `f16 → f32 → f64`. No implicit integer-to-float edge exists; `u64` has no bounded
    /// signed target. `bf16`, `d64`, and `inf` have no outgoing unequal widening edge.
    #[must_use]
    pub fn is_widening_assignable(from: Self, to: Self) -> bool {
        if from == to {
            return true;
        }
        // An unbounded integer contains every fixed integer range; no finite marker
        // can contain its full domain in the reverse direction.
        if to == Self::Inf {
            return from.is_signed_int() || from.is_unsigned_int();
        }
        if let (Some(a), Some(b)) = (from.signed_rank(), to.signed_rank()) {
            return a <= b;
        }
        if let (Some(a), Some(b)) = (from.unsigned_rank(), to.unsigned_rank()) {
            return a <= b;
        }
        // Unsigned -> strictly wider signed is lossless (u64 has none).
        if let (Some(a), Some(b)) = (from.unsigned_rank(), to.signed_rank()) {
            return a < b;
        }
        if let (Some(a), Some(b)) = (from.float_rank(), to.float_rank()) {
            return a <= b;
        }
        false
    }

    /// Whether an explicit `↦` from `from` to `to` is ordinary widening (not a
    /// narrowing): implicit width edges except unsigned-to-signed, plus signed integers
    /// into `f64`. The latter needs explicit conversion because values above `2^53` can
    /// round. This is a conversion category, not a proof of exact value preservation.
    #[must_use]
    pub fn is_conversio_widening(from: Self, to: Self) -> bool {
        // Unsigned -> signed is an implicit edge but not an ordinary tensor
        // element widening; that pair set is pinned by the tensor lattice.
        let unsigned_to_signed = from.unsigned_rank().is_some() && to.signed_rank().is_some();
        (Self::is_widening_assignable(from, to) && !unsigned_to_signed)
            || (from.is_signed_int() && to == Self::F64)
    }
}

/// Parse cleaned, unsigned decimal literal text as `(mantissa, exp10)`.
///
/// The value is `mantissa * 10^exp10`, with a nonnegative `i128` mantissa that retains
/// trailing fractional zeros. Accepts decimal digits, an optional point, and an optional
/// `e`/`E` exponent; at least one mantissa digit is required. Examples include `42`, `.5`,
/// `4.`, and `1e-3`. Leading signs on the mantissa, separators, whitespace, and nondecimal
/// bases must already have been handled by the caller; no binary float rounding occurs.
///
/// Returns `None` for an unconsumed suffix, missing digits, mantissa overflow, or failure
/// of the `i32` exponent parse/checked combination. The exponent tail is parsed with Rust's
/// signed integer parser after stripping one sign; this is not a full lexer validation.
/// It does not check whether the result fits `d64` or its eight-digit scale.
///
/// # Panics
///
/// With overflow checks enabled, decrementing the fractional exponent can panic for more
/// than `i32::MAX` fractional digits. Ordinary exponent-tail overflow returns `None`.
#[must_use]
pub fn decimal_text_to_scaled(text: &str) -> Option<(i128, i32)> {
    let mut mantissa: i128 = 0;
    let mut exp10: i32 = 0;
    let mut seen_digit = false;
    let mut rest = text;
    while let Some(digit) = rest.chars().next().filter(char::is_ascii_digit) {
        mantissa = mantissa
            .checked_mul(10)?
            .checked_add(i128::from(digit as u8 - b'0'))?;
        seen_digit = true;
        rest = &rest[1..];
    }
    if let Some(frac) = rest.strip_prefix('.') {
        rest = frac;
        while let Some(digit) = rest.chars().next().filter(char::is_ascii_digit) {
            mantissa = mantissa
                .checked_mul(10)?
                .checked_add(i128::from(digit as u8 - b'0'))?;
            exp10 -= 1;
            seen_digit = true;
            rest = &rest[1..];
        }
    }
    if let Some(exp) = rest.strip_prefix(['e', 'E']) {
        let (sign, exp) = match exp.strip_prefix('-') {
            Some(e) => (-1i32, e),
            None => (1i32, exp.strip_prefix('+').unwrap_or(exp)),
        };
        let e: i32 = exp.parse().ok()?;
        exp10 = exp10.checked_add(sign.checked_mul(e)?)?;
    } else if !rest.is_empty() {
        return None;
    }
    if seen_digit {
        Some((mantissa, exp10))
    } else {
        None
    }
}

/// Recognize the supported `via` conversion hints, not just numeric radices.
///
/// Accepts only lower-case `hex`, `bin`, `oct`, `be`, `le`, and `code`.
/// The first three select text bases; `be`/`le` describe byte-window endianness and `code`
/// selects code-point conversion. Other spellings, including title-case and all-uppercase forms,
/// return `false`. Recognition alone does not validate the source/target conversion pair.
#[must_use]
pub fn is_conversio_radix_hint(marker: &str) -> bool {
    matches!(marker, "hex" | "bin" | "oct" | "be" | "le") || is_code_point_hint(marker)
}

/// Recognize only lower-case `code` for character/code-point conversion.
/// Returns `false` for every other case or spelling; does not check operand types.
#[must_use]
pub fn is_code_point_hint(marker: &str) -> bool {
    marker == "code"
}

/// Recognize only lower-case `hex`, `bin`, and `oct` for ASCII digit formatting.
///
/// Unlike [`is_conversio_radix_hint`], excludes endianness and code-point hints. This only
/// classifies the spelling; bounded ASCII capacity and conversion types are checked elsewhere.
#[must_use]
pub fn is_ascii_format_hint(marker: &str) -> bool {
    matches!(marker, "hex" | "bin" | "oct")
}

/// Resolve bare numeric marker sugar to its primitive family and width.
///
/// For example, `f32` denotes `fractus<f32>` and `i64` denotes `numerus<i64>`.
/// Includes `d64` and `inf`; returns `None` for raw bits, removed `d32`, and unknown names.
/// No type is interned and no diagnostic is emitted.
#[must_use]
pub fn standalone_width_type(name: &str) -> Option<(Primitive, NumericWidth)> {
    NumericWidth::from_marker(name, Primitive::Int)
        .ok()
        .map(|width| (Primitive::Int, width))
        .or_else(|| {
            NumericWidth::from_marker(name, Primitive::Float)
                .ok()
                .map(|width| (Primitive::Float, width))
        })
}

/// Whether a bare name is reserved for numeric/bits width sugar or removed `d32`.
///
/// `d32` remains recognized so callers can issue its removal diagnostic rather than treat
/// it as an unknown identifier. A `true` result therefore does not promise a valid type.
#[must_use]
pub fn is_standalone_width_name(name: &str) -> bool {
    name == REMOVED_D32_MARKER
        || BitsWidth::from_marker(name).is_some()
        || standalone_width_type(name).is_some()
}

/// Recognize bare width names and tensor/vector/matrix/sparse/list prefixed sugar.
///
/// Includes bare bits markers and removed `d32` through [`is_standalone_width_name`].
/// Prefixed forms (`tf32`, `vf32`, `mf32`, `sf32`, `lf32`) require a live numeric marker
/// other than `inf`; list forms also accept raw-bits markers (`lb8` … `lb64`).
/// Removed markers are not accepted after any prefix.
/// This classifies names only, not shape arguments or target support.
#[must_use]
pub fn is_numeric_width_type_sugar(name: &str) -> bool {
    is_standalone_width_name(name)
        || width_prefixed_sugar_marker(name, 't').is_some()
        || width_prefixed_sugar_marker(name, 'v').is_some()
        || width_prefixed_sugar_marker(name, 'm').is_some()
        || width_prefixed_sugar_marker(name, 's').is_some()
        || lista_sugar_width_marker(name).is_some()
        || complex_sugar_width_marker(name).is_some()
}

/// Borrow the component float marker after `c` in complex width sugar (`cf32`, `cf64`).
///
/// Only `cf32` (`complex<f32>`) and `cf64` (`complex<f64>`) are ruled width sugars;
/// all other complex element widths use `complex<T>` (`la`: `complexus<T>`).
#[must_use]
pub fn complex_sugar_width_marker(name: &str) -> Option<&str> {
    match name {
        "cf32" => Some("f32"),
        "cf64" => Some("f64"),
        _ => None,
    }
}

/// Borrow the numeric marker after `t` in width sugar, such as `tf32`.
///
/// Returns `None` for a missing prefix, unknown or removed marker, raw-bits marker, or
/// `inf`. The returned slice belongs to `name`; no dimensions or other type arguments
/// are checked here. Decimal `d64` is recognized as well as integer and float markers.
#[must_use]
pub fn tensor_sugar_width_marker(name: &str) -> Option<&str> {
    width_prefixed_sugar_marker(name, 't')
}

/// Borrow the numeric marker after `v` in width sugar, such as `vf32`.
///
/// Returns `None` for a missing prefix, unknown or removed marker, raw-bits marker, or
/// `inf`. The returned slice belongs to `name`; no dimensions or other type arguments
/// are checked here. Decimal `d64` is recognized as well as integer and float markers.
#[must_use]
pub fn vector_sugar_width_marker(name: &str) -> Option<&str> {
    width_prefixed_sugar_marker(name, 'v')
}

/// Borrow the numeric marker after `m` in width sugar, such as `mf32`.
///
/// Returns `None` for a missing prefix, unknown or removed marker, raw-bits marker, or
/// `inf`. The returned slice belongs to `name`; no dimensions or other type arguments
/// are checked here. Decimal `d64` is recognized as well as integer and float markers.
#[must_use]
pub fn matrix_sugar_width_marker(name: &str) -> Option<&str> {
    width_prefixed_sugar_marker(name, 'm')
}

/// Borrow the numeric marker after `s` in width sugar, such as `sf32`.
///
/// Returns `None` for a missing prefix, unknown or removed marker, raw-bits marker, or
/// `inf`. The returned slice belongs to `name`; no dimensions or other type arguments
/// are checked here. Decimal `d64` is recognized as well as integer and float markers.
#[must_use]
pub fn sparsa_sugar_width_marker(name: &str) -> Option<&str> {
    width_prefixed_sugar_marker(name, 's')
}

/// Borrow the numeric or raw-bits marker after `l`, such as `lf32` or `lb8`.
///
/// Returns `None` for a missing prefix, unknown or removed marker, or `inf`.
/// The returned slice belongs to `name`; no other type arguments are checked here.
/// Decimal `d64` is recognized as well as integer, float, and raw-bits markers.
#[must_use]
pub fn lista_sugar_width_marker(name: &str) -> Option<&str> {
    let marker = name.strip_prefix('l')?;
    if BitsWidth::from_marker(marker).is_some() {
        return Some(marker);
    }
    width_prefixed_sugar_marker(name, 'l')
}

/// Recognize prefixed numeric sugar without reserving ordinary names ending in `inf`.
/// Unbounded integers have no device layout, and names such as `sinf` and `linf` remain
/// available as identifiers rather than becoming sparse/list type sugar.
fn width_prefixed_sugar_marker(name: &str, prefix: char) -> Option<&str> {
    let marker = name.strip_prefix(prefix)?;
    if marker == NumericWidth::Inf.faber_marker() {
        return None;
    }
    standalone_width_type(marker).map(|_| marker)
}

/// Lower reserved bare numeric/bits sugar into the supplied type arena.
///
/// Returns `None` only when `name` is not recognized, without inspecting `params` or
/// reporting. Recognized live markers require an empty parameter slice; a violation
/// reports `Params` and returns `Some` of a recovery `Type::Error` ID. Removed `d32` reports
/// `RemovedDecimalWidth` before checking parameters and also returns a recovery ID.
/// Success returns an ID interned in `types`; even bare `i64`/`f64` use the sized form.
///
/// The callback receives at most one issue and owns diagnostic rendering/spans. This
/// function allocates/interns types but performs no I/O; callback panics propagate.
pub fn lower_standalone_width_type(
    name: &str,
    params: &[radix_syntax::TypeExpr],
    types: &mut TypeTable,
    report: &mut dyn FnMut(WidthLowerIssue),
) -> Option<TypeId> {
    if name == REMOVED_D32_MARKER {
        report(WidthLowerIssue::RemovedDecimalWidth);
        return Some(types.intern(Type::Error));
    }
    if let Some(bits) = BitsWidth::from_marker(name) {
        if !params.is_empty() {
            report(WidthLowerIssue::Params);
            return Some(types.intern(Type::Error));
        }
        return Some(types.bits(bits));
    }
    let (prim, width) = standalone_width_type(name)?;
    if !params.is_empty() {
        report(WidthLowerIssue::Params);
        return Some(types.intern(Type::Error));
    }
    Some(types.sized_numeric(prim, width))
}

/// Lower the compiler-owned wrapping integer family into `types`.
///
/// Requires exactly one bare marker for `i8`..`i64` or `u8`..`u64`. `inf` becomes the
/// plain unbounded integer because there is no bound to wrap. A single inferred argument
/// creates a `MarkerHole` in the `Modulus` family using its source-span start as the
/// inference variable. Parameter names must belong to `interner`.
///
/// Invalid arity, non-bare syntax, float, decimal, removed, or unknown markers report
/// one `WidthLowerIssue` and return an interned `Type::Error`. Binary floats use the
/// historically named `ModularWordUnsignedRequired` issue; signed integer markers are
/// valid. No runtime arithmetic or overflow check is performed here.
///
/// # Panics
///
/// Panics if a visited syntax symbol is outside `interner`; callback panics propagate.
#[allow(clippy::match_same_arms)]
pub fn lower_modular_word(
    params: &[radix_syntax::TypeExpr],
    interner: &radix_lexer::Interner,
    types: &mut TypeTable,
    report: &mut dyn FnMut(WidthLowerIssue),
) -> TypeId {
    if params.len() != 1 {
        report(WidthLowerIssue::ModularWordRequired);
        return types.intern(Type::Error);
    }
    if matches!(params[0].kind, radix_syntax::TypeExprKind::Infer) {
        return types.intern(Type::MarkerHole {
            family: MarkerFamily::Wrapping,
            var: InferVar(params[0].span.start),
        });
    }
    match resolve_param_float_width(&params[0], &mut |_| None) {
        Ok(Some(_)) => {
            report(WidthLowerIssue::ModularWordUnsignedRequired);
            return types.intern(Type::Error);
        }
        Err(issue) => {
            report(issue);
            return types.intern(Type::Error);
        }
        Ok(None) => {}
    }
    match resolve_param_decimal_width(&params[0], &mut |_| None) {
        Ok(Some(_)) => {
            report(WidthLowerIssue::ModularWordUnsupported);
            return types.intern(Type::Error);
        }
        Err(issue) => {
            report(issue);
            return types.intern(Type::Error);
        }
        Ok(None) => {}
    }
    let Some(marker) = type_expr_width_marker(&params[0], interner) else {
        report(WidthLowerIssue::ModularWordShape);
        return types.intern(Type::Error);
    };
    match NumericWidth::from_marker(marker, Primitive::Int) {
        Ok(width) if width.is_unsigned_int() || width.is_signed_int() => {
            types.intern(Type::ModularWord(width))
        }
        // An unbounded integer has no modulus to wrap around, so the policy spelling
        // canonicalizes to bare `inf` rather than introducing a separate type.
        Ok(NumericWidth::Inf) => types.sized_numeric(Primitive::Int, NumericWidth::Inf),
        Ok(_) => {
            report(WidthLowerIssue::ModularWordUnsupported);
            types.intern(Type::Error)
        }
        Err(WidthError::FloatOnInt) => {
            report(WidthLowerIssue::ModularWordUnsignedRequired);
            types.intern(Type::Error)
        }
        Err(_) => {
            report(WidthLowerIssue::ModularWordUnsupported);
            types.intern(Type::Error)
        }
    }
}

/// Lower the compiler-owned saturating integer or policy-float family into `types`.
///
/// Requires one bare signed/unsigned integer or binary-float marker. Integer markers
/// produce `SaturatingWord`; binary floats produce a distinct `PolicyFloat` identity.
/// `inf` becomes the plain unbounded integer. A single inferred argument instead creates
/// a `Saturatus` marker hole keyed by its source-span start. Symbols must use `interner`.
///
/// Wrong arity, non-bare syntax, decimal, removed, or unknown markers report one issue
/// and return an interned `Type::Error`. This creates policy identity only; store and
/// arithmetic behavior are enforced by consumers, not executed here.
///
/// # Panics
///
/// Panics if a visited syntax symbol is outside `interner`; callback panics propagate.
pub fn lower_saturating_word(
    params: &[radix_syntax::TypeExpr],
    interner: &radix_lexer::Interner,
    types: &mut TypeTable,
    report: &mut dyn FnMut(WidthLowerIssue),
) -> TypeId {
    if params.len() != 1 {
        report(WidthLowerIssue::SaturatingWordRequired);
        return types.intern(Type::Error);
    }
    if matches!(params[0].kind, radix_syntax::TypeExprKind::Infer) {
        return types.intern(Type::MarkerHole {
            family: MarkerFamily::Saturating,
            var: InferVar(params[0].span.start),
        });
    }
    match resolve_param_float_width(&params[0], &mut |_| None) {
        Ok(Some(width)) => return types.intern(Type::PolicyFloat(FloatPolicy::Saturating, width)),
        Err(issue) => {
            report(issue);
            return types.intern(Type::Error);
        }
        Ok(None) => {}
    }
    match resolve_param_decimal_width(&params[0], &mut |_| None) {
        Ok(Some(_)) => {
            report(WidthLowerIssue::SaturatingWordUnsupported);
            return types.intern(Type::Error);
        }
        Err(issue) => {
            report(issue);
            return types.intern(Type::Error);
        }
        Ok(None) => {}
    }
    let Some(marker) = type_expr_width_marker(&params[0], interner) else {
        report(WidthLowerIssue::SaturatingWordShape);
        return types.intern(Type::Error);
    };
    match NumericWidth::from_marker(marker, Primitive::Int) {
        Ok(width) if width.is_signed_int() || width.is_unsigned_int() => {
            types.intern(Type::SaturatingWord(width))
        }
        // An unbounded integer has no endpoints to clamp at; retain the bare `inf` identity.
        Ok(NumericWidth::Inf) => types.sized_numeric(Primitive::Int, NumericWidth::Inf),
        Err(WidthError::FloatOnInt) => policy_float_cell(FloatPolicy::Saturating, marker, types)
            .unwrap_or_else(|| {
                report(WidthLowerIssue::SaturatingWordUnsupported);
                types.intern(Type::Error)
            }),
        _ => {
            report(WidthLowerIssue::SaturatingWordUnsupported);
            types.intern(Type::Error)
        }
    }
}

/// Literal endpoint accepted by integer-value and list-length range resolution.
/// Infinity variants mean an absent bound, not runtime numeric infinity values;
/// which side admits them is decided by the resolver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeEnd {
    /// Exact signed endpoint in the syntax range's `i128` carrier.
    Value(i128),
    /// `∞`: no bound on the upper side.
    PosInf,
    /// `-∞`: no bound on the lower side.
    NegInf,
}

/// Resolve a float-cell range into endpoints rounded to a supported binary width.
///
/// `lo` and `hi` may be finite values or the correctly-sided infinities denoting an open end.
/// Half-open ranges preserve their high endpoint and posture separately; equality after rounding
/// is empty only when the upper endpoint is excluded. Returned zero endpoints are positive zero.
///
/// # Errors
///
/// Returns `RangedOutsideWidth` for infinity on the wrong side, a finite bound that rounds
/// outside the width, or NaN; `RangedWidthUnsupported` for widths other than `f32` and `f64`;
/// and `RangedEmpty` for reversed or empty rounded bounds. Correctly-sided infinities remain
/// IEEE endpoints (`-∞` low, `+∞` high), including for half-open ranges.
pub fn resolve_ranged_float(
    width: NumericWidth,
    lo: f64,
    hi: f64,
    inclusive: bool,
) -> Result<(f64, f64), WidthLowerIssue> {
    let Some(format) = width.float_format() else {
        return Err(WidthLowerIssue::RangedWidthUnsupported);
    };
    let max = format.max_finite();
    if lo == f64::INFINITY || hi == f64::NEG_INFINITY {
        return Err(WidthLowerIssue::RangedOutsideWidth);
    }
    if !format.is_signed() && ((lo.is_finite() && lo < 0.0) || (hi.is_finite() && hi < 0.0)) {
        return Err(WidthLowerIssue::RangedOutsideWidth);
    }
    let round = |value: f64| {
        if !value.is_finite() {
            return value;
        }
        // Exponent-only formats (`M == 0`, e.g. `float[8, 0]`) have no `0.0` encoding,
        // but `0.0` is still a valid range boundary separating negative from positive
        // powers of two (`trapping<float[8, 0], 0…128>`).
        if format.is_exponent_only() {
            if value == 0.0 {
                return 0.0;
            }
            return value;
        }
        let rounded = format.round_f64(value);
        if rounded == 0.0 { 0.0 } else { rounded }
    };
    let rounded_lo = round(lo);
    let rounded_hi = round(hi);
    if rounded_lo.is_nan()
        || rounded_hi.is_nan()
        || (lo.is_finite() && !rounded_lo.is_finite())
        || (hi.is_finite() && !rounded_hi.is_finite())
        || (rounded_lo.is_finite() && rounded_lo.abs() > max)
        || (rounded_hi.is_finite() && rounded_hi.abs() > max)
    {
        return Err(WidthLowerIssue::RangedOutsideWidth);
    }
    let lo = rounded_lo;
    let hi = rounded_hi;
    if lo > hi || (!inclusive && lo == hi) {
        return Err(WidthLowerIssue::RangedEmpty);
    }
    Ok((lo, hi))
}

/// Resolve an integer-cell range into inclusive endpoints inside a fixed width.
///
/// `inclusive` keeps a literal high endpoint; otherwise that endpoint is reduced by one.
/// `NegInf` on the low side and `PosInf` on the high side select the width's own bound,
/// even for a half-open range. Returns ordered `(lo, hi)` suitable for `Type::RangedInt`;
/// full-width canonicalization is the arena constructor's responsibility.
///
/// # Errors
///
/// Returns `RangedOutsideWidth` for infinity on the wrong side or an endpoint beyond
/// the width; `RangedWidthUnsupported` for float, decimal, or `inf`; `RangedUnsignedNegative`
/// for a negative literal low endpoint on an unsigned width; and `RangedEmpty` for reversed
/// or empty resolved bounds. Checks occur in that order, with emptiness before the final
/// width-containment check. No diagnostic is emitted or type interned. A half-open high
/// endpoint of `i128::MIN` is empty without subtracting past the endpoint carrier.
pub fn resolve_ranged_int(
    width: NumericWidth,
    lo: RangeEnd,
    hi: RangeEnd,
    inclusive: bool,
) -> Result<(i128, i128), WidthLowerIssue> {
    if matches!(lo, RangeEnd::PosInf) || matches!(hi, RangeEnd::NegInf) {
        return Err(WidthLowerIssue::RangedOutsideWidth);
    }
    if width.is_unbounded() {
        return Err(WidthLowerIssue::RangedWidthUnsupported);
    }
    let Some((width_lo, width_hi)) = width.integer_range() else {
        return Err(WidthLowerIssue::RangedWidthUnsupported);
    };
    let lo_value = match lo {
        RangeEnd::Value(value) => value,
        _ => width_lo,
    };
    let hi_value = match hi {
        RangeEnd::Value(value) if inclusive => value,
        RangeEnd::Value(value) => value.checked_sub(1).ok_or(WidthLowerIssue::RangedEmpty)?,
        _ => width_hi,
    };
    if matches!(lo, RangeEnd::Value(_)) && width_lo == 0 && lo_value < 0 {
        return Err(WidthLowerIssue::RangedUnsignedNegative);
    }
    if lo_value > hi_value {
        return Err(WidthLowerIssue::RangedEmpty);
    }
    if lo_value < width_lo || hi_value > width_hi {
        return Err(WidthLowerIssue::RangedOutsideWidth);
    }
    Ok((lo_value, hi_value))
}

/// Whether any generic argument is syntactically a range.
/// Returns `false` for an empty slice; does not validate range position, count, or endpoints.
#[must_use]
pub fn has_range_arg(params: &[radix_syntax::GenericArgExpr]) -> bool {
    params
        .iter()
        .any(|param| matches!(param, radix_syntax::GenericArgExpr::Range(_)))
}

/// Lower a policy word's width-plus-range form, or decline the non-ranged path.
///
/// Returns `None` without effects if no range argument exists, allowing callers to try
/// the one-width policy form. Otherwise requires exactly `[width, range]`, where `width`
/// is a bare type name or name argument and range ends are numeric literals or infinities.
/// Names in endpoints are not folded. Syntax symbols must belong to `interner`.
///
/// Success returns `Some` of an ID in `types`. Full-width ranges canonicalize to their
/// plain policy form. For `inf`, only low `NegInf` plus high `PosInf` is admitted and becomes
/// plain `inf`, independent of range inclusivity or policy. Only binary f32/f64 float ranges
/// are supported; other float widths and decimal widths reject.
///
/// On invalid arity/shape, unsupported width, named endpoint, or invalid bounds, reports
/// one issue and returns `Some` of a recovery `Type::Error` ID. A list in the width position
/// gets its own policy-word issue. This is handled-but-invalid syntax, not a request to try
/// another path.
///
/// # Panics
///
/// Panics if a visited syntax symbol is outside `interner`; callback panics propagate.
pub fn lower_ranged_word(
    policy: IntPolicy,
    params: &[radix_syntax::GenericArgExpr],
    interner: &radix_lexer::Interner,
    types: &mut TypeTable,
    report: &mut dyn FnMut(WidthLowerIssue),
) -> Option<TypeId> {
    lower_ranged_word_with_sizes(
        policy,
        params,
        interner,
        types,
        &mut |_| None,
        &mut |_| None,
        report,
    )
}

/// Lower a ranged policy after size witnesses have concrete snapshots or symbolic
/// index terms.
///
/// This is the resolved-size counterpart of [`lower_ranged_word`]. `size_value` must
/// return a natural only for a resolved size witness, never for an ordinary value name,
/// and must return the same snapshot for repeated references. It is consulted first, so
/// a static snapshot always wins. `size_index` then supplies the symbolic index term for
/// a run-time size witness; a name neither callback resolves reports
/// `RangedBoundNotConstant`.
///
/// Literal and snapshotted ends enter the existing concrete [`Type::RangedInt`] path with
/// the same canonicalization and range checks as literal ranges. An end resolved through
/// `size_index` makes the result a [`Type::WitnessRangedInt`], whose ends are inclusive
/// natural terms (a half-open high end is stored as its `Affine { offset: -1 }`). The
/// literal parts of either end are still checked against the width at lowering time;
/// symbolic ends are not refused for exceeding the width at binding, and each store
/// intersects the witness range with the width under the 2026-11-02 ruling. Affine
/// endpoint overflow still reports `RangedOutsideWidth`.
///
/// Binary f32/f64 ranges accept integer or floating-point literal ends and store rounded f64 bits.
/// Other float widths and decimal widths remain unsupported. No names are accepted for float ends.
///
/// As with [`lower_ranged_word`], no range returns `None` without consulting callbacks.
/// Invalid ranged syntax reports one issue and returns an error type.
///
/// # Panics
///
/// Panics if a visited syntax symbol is outside `interner`; callback panics propagate.
pub fn lower_ranged_word_with_sizes(
    policy: IntPolicy,
    params: &[radix_syntax::GenericArgExpr],
    interner: &radix_lexer::Interner,
    types: &mut TypeTable,
    size_value: &mut dyn FnMut(&radix_syntax::Ident) -> Option<u64>,
    size_index: &mut dyn FnMut(&radix_syntax::Ident) -> Option<IndexId>,
    report: &mut dyn FnMut(WidthLowerIssue),
) -> Option<TypeId> {
    use radix_syntax::{GenericArgExpr, RangeBoundExpr, RangeKind};
    enum End {
        Literal(RangeEnd),
        Witness { base: IndexId, offset: i128 },
    }
    if !has_range_arg(params) {
        return None;
    }
    let mut fail = |issue: WidthLowerIssue, types: &mut TypeTable| {
        report(issue);
        types.intern(Type::Error)
    };
    let [width_arg, GenericArgExpr::Range(range)] = params else {
        return Some(fail(WidthLowerIssue::RangedArity, types));
    };
    let shape_issue = match policy {
        IntPolicy::Trapping => WidthLowerIssue::TrappingWordShape,
        IntPolicy::Wrapping => WidthLowerIssue::ModularWordShape,
        IntPolicy::Saturating => WidthLowerIssue::SaturatingWordShape,
    };
    if let GenericArgExpr::Type(ty) = width_arg {
        match resolve_param_float_width(ty, size_value) {
            Ok(Some(width)) => {
                if matches!(policy, IntPolicy::Wrapping) {
                    return Some(fail(WidthLowerIssue::ModularWordUnsignedRequired, types));
                }
                let float_end = |bound: &RangeBoundExpr| -> Result<f64, WidthLowerIssue> {
                    match bound {
                        RangeBoundExpr::Literal { value, .. } =>
                        {
                            #[allow(clippy::cast_precision_loss)]
                            Ok(*value as f64)
                        }
                        RangeBoundExpr::Float { value, .. } => Ok(*value),
                        RangeBoundExpr::Unbounded { negative: true, .. } => Ok(f64::NEG_INFINITY),
                        RangeBoundExpr::Unbounded {
                            negative: false, ..
                        } => Ok(f64::INFINITY),
                        RangeBoundExpr::Name { .. } | RangeBoundExpr::Affine { .. } => {
                            Err(WidthLowerIssue::RangedBoundNotConstant)
                        }
                    }
                };
                let (lo, hi) = match float_end(&range.lo)
                    .and_then(|lo| float_end(&range.hi).map(|hi| (lo, hi)))
                {
                    Ok(bounds) => bounds,
                    Err(issue) => return Some(fail(issue, types)),
                };
                return match resolve_ranged_float(
                    width,
                    lo,
                    hi,
                    matches!(range.kind, RangeKind::Inclusive),
                ) {
                    Ok((lo, hi)) => Some(types.ranged_float(
                        match policy {
                            IntPolicy::Trapping => FloatPolicy::Trapping,
                            IntPolicy::Saturating => FloatPolicy::Saturating,
                            IntPolicy::Wrapping => {
                                return Some(fail(
                                    WidthLowerIssue::ModularWordUnsignedRequired,
                                    types,
                                ));
                            }
                        },
                        width,
                        lo,
                        hi,
                        matches!(range.kind, RangeKind::Inclusive),
                    )),
                    Err(issue) => Some(fail(issue, types)),
                };
            }
            Err(issue) => return Some(fail(issue, types)),
            Ok(None) => {}
        }
        match resolve_param_decimal_width(ty, size_value) {
            Ok(Some(_)) => return Some(fail(WidthLowerIssue::RangedWidthUnsupported, types)),
            Err(issue) => return Some(fail(issue, types)),
            Ok(None) => {}
        }
    }
    let marker = match width_arg {
        GenericArgExpr::Type(ty) => type_expr_width_marker(ty, interner),
        GenericArgExpr::Name(ident) => Some(interner.resolve(ident.name)),
        _ => None,
    };
    let Some(marker) = marker else {
        let names_list =
            matches!(width_arg, GenericArgExpr::Type(ty) if type_expr_names_list(ty, interner));
        return Some(fail(
            if names_list {
                WidthLowerIssue::RangedListPolicyWord
            } else {
                shape_issue
            },
            types,
        ));
    };
    // Binary float ranges refine any binary float width (`f16`, `bf16`, `f32`, `f64`,
    // and parameterized `float[S, E, M]`).
    if let Ok(width) = NumericWidth::from_marker(marker, Primitive::Float) {
        if matches!(policy, IntPolicy::Wrapping) {
            return Some(fail(WidthLowerIssue::ModularWordUnsignedRequired, types));
        }
        let float_end = |bound: &RangeBoundExpr| -> Result<f64, WidthLowerIssue> {
            match bound {
                RangeBoundExpr::Literal { value, .. } =>
                {
                    #[allow(clippy::cast_precision_loss)]
                    Ok(*value as f64)
                }
                RangeBoundExpr::Float { value, .. } => Ok(*value),
                RangeBoundExpr::Unbounded { negative: true, .. } => Ok(f64::NEG_INFINITY),
                RangeBoundExpr::Unbounded {
                    negative: false, ..
                } => Ok(f64::INFINITY),
                RangeBoundExpr::Name { .. } | RangeBoundExpr::Affine { .. } => {
                    Err(WidthLowerIssue::RangedBoundNotConstant)
                }
            }
        };
        let (lo, hi) =
            match float_end(&range.lo).and_then(|lo| float_end(&range.hi).map(|hi| (lo, hi))) {
                Ok(bounds) => bounds,
                Err(issue) => return Some(fail(issue, types)),
            };
        return match resolve_ranged_float(width, lo, hi, matches!(range.kind, RangeKind::Inclusive))
        {
            Ok((lo, hi)) => Some(types.ranged_float(
                match policy {
                    IntPolicy::Trapping => FloatPolicy::Trapping,
                    IntPolicy::Saturating => FloatPolicy::Saturating,
                    IntPolicy::Wrapping => {
                        return Some(fail(WidthLowerIssue::ModularWordUnsignedRequired, types));
                    }
                },
                width,
                lo,
                hi,
                matches!(range.kind, RangeKind::Inclusive),
            )),
            Err(issue) => Some(fail(issue, types)),
        };
    }
    if marker == "tf32" {
        return Some(fail(WidthLowerIssue::RangedWidthUnsupported, types));
    }
    let width = if matches!(marker, "numerus" | "int") {
        // `int` / `numerus` is admitted as a range width for ranged policy types only
        // (mapping to its `i64` carrier); bare `trapping<int>` and standalone sugar stay rejected.
        NumericWidth::I64
    } else {
        match NumericWidth::from_marker(marker, Primitive::Int) {
            Ok(width) => width,
            Err(WidthError::FloatOnInt) => {
                return Some(fail(WidthLowerIssue::RangedWidthUnsupported, types));
            }
            Err(_) => return Some(fail(shape_issue, types)),
        }
    };
    let mut end = |bound: &RangeBoundExpr| -> Result<End, WidthLowerIssue> {
        match bound {
            RangeBoundExpr::Literal { value, .. } => Ok(End::Literal(RangeEnd::Value(*value))),
            RangeBoundExpr::Float { .. } => Err(WidthLowerIssue::RangedFloatBoundOnInteger),
            RangeBoundExpr::Unbounded { negative: true, .. } => Ok(End::Literal(RangeEnd::NegInf)),
            RangeBoundExpr::Unbounded {
                negative: false, ..
            } => Ok(End::Literal(RangeEnd::PosInf)),
            RangeBoundExpr::Name { name, .. } => {
                if let Some(value) = size_value(name) {
                    Ok(End::Literal(RangeEnd::Value(i128::from(value))))
                } else if let Some(base) = size_index(name) {
                    Ok(End::Witness { base, offset: 0 })
                } else {
                    Err(WidthLowerIssue::RangedBoundNotConstant)
                }
            }
            RangeBoundExpr::Affine { name, offset, .. } => {
                if let Some(value) = size_value(name) {
                    i128::from(value)
                        .checked_add(*offset)
                        .map(|value| End::Literal(RangeEnd::Value(value)))
                        .ok_or(WidthLowerIssue::RangedOutsideWidth)
                } else if let Some(base) = size_index(name) {
                    Ok(End::Witness {
                        base,
                        offset: *offset,
                    })
                } else {
                    Err(WidthLowerIssue::RangedBoundNotConstant)
                }
            }
        }
    };
    // A decimal width takes no range at all, so it is refused before the bound
    // kind is inspected.
    if width.is_decimal() {
        return Some(fail(WidthLowerIssue::RangedWidthUnsupported, types));
    }
    let (mut lo, mut hi) = match end(&range.lo).and_then(|lo| end(&range.hi).map(|hi| (lo, hi))) {
        Ok(ends) => ends,
        Err(issue) => return Some(fail(issue, types)),
    };
    // `inf` has no width to refine; `trapping<inf, -∞…∞>` is bare `inf`.
    if width.is_unbounded() {
        if matches!(lo, End::Literal(RangeEnd::NegInf))
            && matches!(hi, End::Literal(RangeEnd::PosInf))
        {
            return Some(types.sized_numeric(Primitive::Int, NumericWidth::Inf));
        }
        return Some(fail(WidthLowerIssue::RangedWidthUnsupported, types));
    }
    let Some((width_lo, width_hi)) = width.integer_range() else {
        return Some(fail(WidthLowerIssue::RangedWidthUnsupported, types));
    };
    // An absent bound takes the width's own end; the wrong side is outside it.
    match lo {
        End::Literal(RangeEnd::NegInf) => lo = End::Literal(RangeEnd::Value(width_lo)),
        End::Literal(RangeEnd::PosInf) => {
            return Some(fail(WidthLowerIssue::RangedOutsideWidth, types));
        }
        _ => {}
    }
    match hi {
        End::Literal(RangeEnd::PosInf) => hi = End::Literal(RangeEnd::Value(width_hi)),
        End::Literal(RangeEnd::NegInf) => {
            return Some(fail(WidthLowerIssue::RangedOutsideWidth, types));
        }
        End::Literal(RangeEnd::Value(value)) if !matches!(range.kind, RangeKind::Inclusive) => {
            hi = match value.checked_sub(1) {
                Some(value) => End::Literal(RangeEnd::Value(value)),
                None => return Some(fail(WidthLowerIssue::RangedEmpty, types)),
            };
        }
        End::Witness { base, offset } if !matches!(range.kind, RangeKind::Inclusive) => {
            hi = match offset.checked_sub(1) {
                Some(offset) => End::Witness { base, offset },
                None => return Some(fail(WidthLowerIssue::RangedEmpty, types)),
            };
        }
        _ => {}
    }
    let check_literal = |end: &End| -> Result<(), WidthLowerIssue> {
        let End::Literal(RangeEnd::Value(value)) = end else {
            return Ok(());
        };
        if width_lo == 0 && *value < 0 {
            return Err(WidthLowerIssue::RangedUnsignedNegative);
        }
        if *value < width_lo || *value > width_hi {
            return Err(WidthLowerIssue::RangedOutsideWidth);
        }
        Ok(())
    };
    if let Err(issue) = check_literal(&lo).and_then(|()| check_literal(&hi)) {
        return Some(fail(issue, types));
    }
    let to_index = |types: &mut TypeTable, value: i128| -> IndexId {
        if let Ok(value) = u64::try_from(value) {
            types.intern_index(IndexExpr::Literal(value))
        } else {
            let base = types.intern_index(IndexExpr::Literal(0));
            types.intern_index(IndexExpr::Affine {
                base,
                offset: value,
            })
        }
    };
    match (lo, hi) {
        (End::Literal(lo), End::Literal(hi)) => match resolve_ranged_int(width, lo, hi, true) {
            Ok((lo, hi)) => Some(types.ranged_int(policy, width, lo, hi)),
            Err(issue) => Some(fail(issue, types)),
        },
        (lo, hi) => {
            let lo = match lo {
                End::Literal(RangeEnd::Value(value)) => to_index(types, value),
                End::Witness { base, offset: 0 } => base,
                End::Witness { base, offset } => {
                    types.intern_index(IndexExpr::Affine { base, offset })
                }
                End::Literal(_) => types.intern_index(IndexExpr::Literal(0)),
            };
            let hi = match hi {
                End::Literal(RangeEnd::Value(value)) => to_index(types, value),
                End::Witness { base, offset: 0 } => base,
                End::Witness { base, offset } => {
                    types.intern_index(IndexExpr::Affine { base, offset })
                }
                End::Literal(_) => types.intern_index(IndexExpr::Literal(0)),
            };
            Some(types.witness_ranged_int(policy, width, lo, hi))
        }
    }
}

/// The policy-float cell of a float marker (`f16`, `bf16`, `f32`, `f64`);
/// `None` when the marker is not a float width.
fn policy_float_cell(policy: FloatPolicy, marker: &str, types: &mut TypeTable) -> Option<TypeId> {
    let width = NumericWidth::from_marker(marker, Primitive::Float).ok()?;
    Some(types.intern(Type::PolicyFloat(policy, width)))
}

/// Lower an explicit trapping-policy width into `types`.
///
/// One bare integer, decimal, or `inf` marker produces the same sized type ID as that
/// marker without a policy word. A binary-float marker produces a distinct trapping
/// `PolicyFloat` cell. Unlike wrapping/saturating lowering, an inferred argument is not
/// accepted as a marker hole. Symbols must belong to `interner`.
///
/// Wrong arity, non-bare syntax, removed, or unknown markers report one issue and return
/// an interned `Type::Error`. This creates types only; it does not emit store checks.
///
/// # Panics
///
/// Panics if a visited syntax symbol is outside `interner`; callback panics propagate.
pub fn lower_trapping_word(
    params: &[radix_syntax::TypeExpr],
    interner: &radix_lexer::Interner,
    types: &mut TypeTable,
    report: &mut dyn FnMut(WidthLowerIssue),
) -> TypeId {
    if params.len() != 1 {
        report(WidthLowerIssue::TrappingWordRequired);
        return types.intern(Type::Error);
    }
    match resolve_param_float_width(&params[0], &mut |_| None) {
        Ok(Some(width)) => return types.intern(Type::PolicyFloat(FloatPolicy::Trapping, width)),
        Err(issue) => {
            report(issue);
            return types.intern(Type::Error);
        }
        Ok(None) => {}
    }
    match resolve_param_decimal_width(&params[0], &mut |_| None) {
        Ok(Some(width)) => return types.sized_numeric(Primitive::Int, width),
        Err(issue) => {
            report(issue);
            return types.intern(Type::Error);
        }
        Ok(None) => {}
    }
    let Some(marker) = type_expr_width_marker(&params[0], interner) else {
        report(WidthLowerIssue::TrappingWordShape);
        return types.intern(Type::Error);
    };
    match NumericWidth::from_marker(marker, Primitive::Int) {
        Ok(width) => types.sized_numeric(Primitive::Int, width),
        Err(WidthError::FloatOnInt) => policy_float_cell(FloatPolicy::Trapping, marker, types)
            .unwrap_or_else(|| {
                report(WidthLowerIssue::TrappingWordUnsupported);
                types.intern(Type::Error)
            }),
        Err(_) => {
            report(WidthLowerIssue::TrappingWordUnsupported);
            types.intern(Type::Error)
        }
    }
}

/// Whether a type expression is a list application (`list<…>` / `lista<…>`): a
/// list takes the trapping length range only, never a store policy word around it.
///
/// The parser classifies the built-in head from the active reader pack, so an
/// authored spelling such as English `list` is matched through `builtin_head`;
/// the identifier check keeps the canonical Latin spelling recognized when no
/// head was classified.
fn type_expr_names_list(ty: &radix_syntax::TypeExpr, interner: &radix_lexer::Interner) -> bool {
    if ty.builtin_head == Some(radix_syntax::SyntaxBuiltinTypeHead::List) {
        return true;
    }
    matches!(
        &ty.kind,
        radix_syntax::TypeExprKind::Named(ident, _)
            if crate::CollectionKind::from_name(interner.resolve(ident.name))
                == Some(crate::CollectionKind::List)
    )
}

/// Resolve a list-length range into inclusive `(min, max)` counts.
///
/// Resolved inclusive counts must fit `u64`. A half-open literal high endpoint is reduced by one;
/// `PosInf` on the high side remains `None` (no upper bound), and `NegInf` on the low side
/// means zero. Success proves that the resulting interval contains at least one length.
/// This query is pure and does not intern a list type.
///
/// # Errors
///
/// Returns `RangedListBoundNegative` for a negative literal endpoint or high `NegInf`.
/// Returns `RangedListEmpty` for low `PosInf`, an empty/reversed interval, or a resolved
/// inclusive count beyond `u64`. A half-open high zero is empty rather than a negative-bound
/// error; the lower endpoint is checked before the upper endpoint.
pub fn resolve_ranged_list(
    lo: RangeEnd,
    hi: RangeEnd,
    inclusive: bool,
) -> Result<(u64, Option<u64>), WidthLowerIssue> {
    let min = match lo {
        RangeEnd::Value(value) if value < 0 => {
            return Err(WidthLowerIssue::RangedListBoundNegative);
        }
        RangeEnd::Value(value) => {
            u64::try_from(value).map_err(|_| WidthLowerIssue::RangedListEmpty)?
        }
        RangeEnd::NegInf => 0,
        RangeEnd::PosInf => return Err(WidthLowerIssue::RangedListEmpty),
    };
    let max = match hi {
        RangeEnd::Value(value) if value < 0 => {
            return Err(WidthLowerIssue::RangedListBoundNegative);
        }
        RangeEnd::Value(value) => {
            let top = if inclusive { value } else { value - 1 };
            if top < 0 {
                return Err(WidthLowerIssue::RangedListEmpty);
            }
            Some(u64::try_from(top).map_err(|_| WidthLowerIssue::RangedListEmpty)?)
        }
        RangeEnd::PosInf => None,
        RangeEnd::NegInf => return Err(WidthLowerIssue::RangedListBoundNegative),
    };
    if max.is_some_and(|max| min > max) {
        return Err(WidthLowerIssue::RangedListEmpty);
    }
    Ok((min, max))
}

/// Lower literal list-length bounds around an existing element type in `types`.
///
/// `element` must belong to `types`; named bounds are not evaluated. Literal/infinite
/// bounds pass through [`resolve_ranged_list`], then `TypeTable::ranged_array` canonicalizes
/// zero-minimum forms to ordinary or bounded collections. Positive minima retain a ranged
/// array identity. Length constraints are trapping constraints, not wrapping or saturation.
///
/// Named or invalid bounds report one issue and return an interned `Type::Error`. Otherwise
/// returns the resulting collection's ID in `types`. No runtime length check is emitted.
///
/// # Panics
///
/// Arena construction can panic if `element` is outside `types`; callback panics propagate.
pub fn lower_ranged_list(
    element: TypeId,
    range: &radix_syntax::RangeArgExpr,
    types: &mut TypeTable,
    report: &mut dyn FnMut(WidthLowerIssue),
) -> TypeId {
    use radix_syntax::{RangeBoundExpr, RangeKind};
    let end = |bound: &RangeBoundExpr| match bound {
        RangeBoundExpr::Literal { value, .. } => Some(RangeEnd::Value(*value)),
        RangeBoundExpr::Unbounded { negative: true, .. } => Some(RangeEnd::NegInf),
        RangeBoundExpr::Unbounded {
            negative: false, ..
        } => Some(RangeEnd::PosInf),
        RangeBoundExpr::Name { .. }
        | RangeBoundExpr::Affine { .. }
        | RangeBoundExpr::Float { .. } => None,
    };
    let (Some(lo), Some(hi)) = (end(&range.lo), end(&range.hi)) else {
        report(WidthLowerIssue::RangedListBoundNotConstant);
        return types.intern(Type::Error);
    };
    match resolve_ranged_list(lo, hi, matches!(range.kind, RangeKind::Inclusive)) {
        Ok((min, max)) => types.ranged_array(element, min, max),
        Err(issue) => {
            report(issue);
            types.intern(Type::Error)
        }
    }
}

/// Evaluate a static dimension expression inside `float[E, M]` / `float[S, E, M]`.
fn eval_param_float_dim(
    dim: &radix_syntax::ShapeExpr,
    size_value: &mut dyn FnMut(&radix_syntax::Ident) -> Option<u64>,
) -> Option<u64> {
    use radix_syntax::ShapeExpr;
    match dim {
        ShapeExpr::Literal(value) => Some(*value),
        ShapeExpr::Var(ident) => size_value(ident),
        ShapeExpr::Add(inner, rhs) => eval_param_float_dim(inner, size_value)?.checked_add(*rhs),
        ShapeExpr::Subtract(inner, rhs) => {
            eval_param_float_dim(inner, size_value)?.checked_sub(*rhs)
        }
        ShapeExpr::AddExpr(lhs, rhs) => {
            let l = eval_param_float_dim(lhs, size_value)?;
            let r = eval_param_float_dim(rhs, size_value)?;
            l.checked_add(r)
        }
        ShapeExpr::SubtractExpr(lhs, rhs) => {
            let l = eval_param_float_dim(lhs, size_value)?;
            let r = eval_param_float_dim(rhs, size_value)?;
            l.checked_sub(r)
        }
        ShapeExpr::Divide(inner, rhs) if *rhs > 0 => {
            let lhs = eval_param_float_dim(inner, size_value)?;
            (lhs % rhs == 0).then_some(lhs / rhs)
        }
        _ => None,
    }
}

/// Resolve a concrete `TypeExprKind::ParamFloat` into its canonical [`NumericWidth`].
///
/// Returns `Ok(None)` when `ty` is not a `ParamFloat` syntax node, `Ok(Some(width))`
/// when all extents resolve to a valid [`FloatFormat`], or `Err(WidthLowerIssue)` when
/// an extent is non-static or the resolved `(S, E, M)` tuple is out of bounds.
///
/// # Errors
///
/// Returns `ParamFloatExtentNotStatic` or `ParamFloatInvalidFormat`.
pub fn resolve_param_float_width(
    ty: &radix_syntax::TypeExpr,
    size_value: &mut dyn FnMut(&radix_syntax::Ident) -> Option<u64>,
) -> Result<Option<NumericWidth>, WidthLowerIssue> {
    let radix_syntax::TypeExprKind::ParamFloat { sign, exp, mant } = &ty.kind else {
        return Ok(None);
    };
    let s = match sign {
        Some(dim) => eval_param_float_dim(dim, size_value)
            .ok_or(WidthLowerIssue::ParamFloatExtentNotStatic)?,
        None => 1,
    };
    let e =
        eval_param_float_dim(exp, size_value).ok_or(WidthLowerIssue::ParamFloatExtentNotStatic)?;
    let m =
        eval_param_float_dim(mant, size_value).ok_or(WidthLowerIssue::ParamFloatExtentNotStatic)?;
    let signed = match s {
        0 => false,
        1 => true,
        _ => return Err(WidthLowerIssue::ParamFloatInvalidFormat),
    };
    let (Ok(exp_bits), Ok(mant_bits)) = (u8::try_from(e), u8::try_from(m)) else {
        return Err(WidthLowerIssue::ParamFloatInvalidFormat);
    };
    let width = NumericWidth::float_bits(signed, exp_bits, mant_bits)
        .ok_or(WidthLowerIssue::ParamFloatInvalidFormat)?;
    Ok(Some(width))
}

/// Resolve a concrete `TypeExprKind::ParamDecimal` into its canonical [`NumericWidth`].
///
/// Returns `Ok(None)` when `ty` is not a `ParamDecimal` syntax node, `Ok(Some(width))`
/// when all extents resolve to a valid [`DecimalFormat`], or `Err(WidthLowerIssue)` when
/// an extent is non-static or the resolved `(W, S)` pair is out of bounds.
///
/// # Errors
///
/// Returns `ParamDecimalExtentNotStatic` or `ParamDecimalInvalidFormat`.
pub fn resolve_param_decimal_width(
    ty: &radix_syntax::TypeExpr,
    size_value: &mut dyn FnMut(&radix_syntax::Ident) -> Option<u64>,
) -> Result<Option<NumericWidth>, WidthLowerIssue> {
    let radix_syntax::TypeExprKind::ParamDecimal { width, scale } = &ty.kind else {
        return Ok(None);
    };
    let w = match width {
        Some(dim) => eval_param_float_dim(dim, size_value)
            .ok_or(WidthLowerIssue::ParamDecimalExtentNotStatic)?,
        None => 64,
    };
    let s = eval_param_float_dim(scale, size_value)
        .ok_or(WidthLowerIssue::ParamDecimalExtentNotStatic)?;
    let (Ok(bits), Ok(scale_u8)) = (u8::try_from(w), u8::try_from(s)) else {
        return Err(WidthLowerIssue::ParamDecimalInvalidFormat);
    };
    let resolved = NumericWidth::decimal_bits(bits, scale_u8)
        .ok_or(WidthLowerIssue::ParamDecimalInvalidFormat)?;
    Ok(Some(resolved))
}

/// Borrow a bare, unapplied named type's spelling; do not resolve aliases or infer holes.
/// This shape check keeps policy-width arguments from accepting arbitrary type expressions.
fn type_expr_width_marker<'a>(
    ty: &'a radix_syntax::TypeExpr,
    interner: &'a radix_lexer::Interner,
) -> Option<&'a str> {
    match &ty.kind {
        radix_syntax::TypeExprKind::Named(ident, params) if params.is_empty() => {
            Some(interner.resolve(ident.name))
        }
        _ => None,
    }
}

/// Whether a finite `f64` magnitude would round to overflow in the requested float width.
///
/// Uses the round-to-nearest overflow threshold for any binary float width. Returns
/// `false` for nonfloat widths, `f64`, and already nonfinite input. In particular, this
/// is not a NaN/infinity validity check; callers requiring finite values must test them.
/// No conversion is performed and the sign is ignored.
#[must_use]
pub fn float_overflows(width: NumericWidth, value: f64) -> bool {
    let Some(format) = width.float_format() else {
        return false;
    };
    format.overflows_f64(value)
}

/// Whether an `i128` integer is exactly representable and finite in a binary-float width.
///
/// Discards trailing zero bits before testing significand precision, so large powers of
/// two can succeed even when neighboring integers cannot. Zero succeeds for every binary
/// float width with `M >= 1` (and fails for exponent-only `M == 0`); negative values fail
/// for unsigned (`S == 0`) float formats. Nonfloat widths return `false`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn float_holds_integer(width: NumericWidth, value: i128) -> bool {
    let Some(format) = width.float_format() else {
        return false;
    };
    if !format.is_signed() && value < 0 {
        return false;
    }
    let magnitude = value.unsigned_abs();
    if magnitude == 0 {
        return !format.is_exponent_only();
    }
    // Trailing zeros contribute only to the exponent, not the required precision.
    let significant = 128 - magnitude.leading_zeros() - magnitude.trailing_zeros();
    // The cast feeds only the range check after precision has passed; it cannot lose
    // significant integer bits on that path.
    significant <= format.precision_bits() && !format.overflows_f64(magnitude as f64)
}

/// Return the carrier width for supported numeric representations, peeling aliases.
///
/// Bare `numerus` and `fractus` default to `i64` and `f64`. Sized numbers, modular and
/// saturating words, and ranged integer cells return their stored width, ignoring any
/// range refinement. `None` means an unhandled carrier, including bits, policy-float cells,
/// and access wrappers; it does not mean that a numeric inference variable is unresolved.
/// The caller must supply coherent primitive/width pairings.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
#[allow(clippy::match_same_arms)]
pub fn effective_width(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    match types.get(ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(NumericWidth::I64),
        Type::Primitive(Primitive::Unsigned) => Some(NumericWidth::U64),
        Type::Primitive(Primitive::Float) => Some(NumericWidth::F64),
        Type::Primitive(Primitive::Decimal) => Some(NumericWidth::D64),
        Type::SizedNumeric(Primitive::Int | Primitive::Float, width) => Some(*width),
        Type::ModularWord(width) | Type::SaturatingWord(width) => Some(*width),
        Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } => Some(*width),
        Type::Alias(_, inner) => effective_width(types, *inner),
        _ => None,
    }
}

/// Return the width of a trapping integer representation, peeling aliases.
///
/// Admits bare `numerus` as `i64`, sized integer `numerus` including `inf`, and trapping
/// ranged integer cells. Returns `None` for float, decimal, modular/saturating words,
/// other policies, and nonnumeric carriers. `Some(Inf)` has no finite `integer_range()`;
/// callers needing bounds must handle that case separately.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn numerus_integer_width(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    match types.get(ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(NumericWidth::I64),
        Type::Primitive(Primitive::Unsigned) => Some(NumericWidth::U64),
        Type::SizedNumeric(Primitive::Int, width)
            if width.is_fixed_int() || width.is_unbounded() =>
        {
            Some(*width)
        }
        Type::RangedInt {
            policy: IntPolicy::Trapping,
            width,
            ..
        }
        | Type::WitnessRangedInt {
            policy: IntPolicy::Trapping,
            width,
            ..
        } => Some(*width),
        Type::Alias(_, inner) => numerus_integer_width(types, *inner),
        _ => None,
    }
}

/// Return `(source, target)` widths when trapping-integer conversion needs a finite range check.
///
/// Both sides must be accepted by [`numerus_integer_width`], and the target's finite range
/// must fail to contain the source's. `None` includes noninteger pairs, lossless pairs, and
/// pairs involving `inf` because they have no two finite ranges. It is therefore not a
/// complete conversion-admissibility or unbounded-integer conversion query. No guard is
/// emitted here; consumers can obtain bounds from `NumericWidth::checked_integer_guards`.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn checked_integer_conversio(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<(NumericWidth, NumericWidth)> {
    let from_width = numerus_integer_width(types, from)?;
    let to_width = numerus_integer_width(types, to)?;
    NumericWidth::is_checked_integer_conversio(from_width, to_width)
        .then_some((from_width, to_width))
}

/// Shared failure text available to consumers implementing checked float-to-integer conversion.
/// Declares wording only; this module neither performs the conversion nor reports a failure.
pub const FLOAT_INTEGER_CONVERSIO_MESSAGE: &str = "float to integer conversion out of range";

/// Classify an explicit float-to-trapping-integer conversion and return its target width.
///
/// Source must be bare or sized `fractus` (aliases peeled); target uses
/// [`numerus_integer_width`], including its `inf` case. Returns `None` for any other pair,
/// not for a particular value failing a check. This function does not inspect a value,
/// truncate it, or determine whether a consumer supports the returned width.
///
/// For finite targets, `NumericWidth::float_truncation_bounds` supplies bounds for a
/// truncation-toward-zero implementation. Value checks, rounding-mode selection, failure
/// handling, and unbounded-target support remain the consumer's responsibility.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn float_integer_conversio(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<NumericWidth> {
    // Only plain float carriers participate; policy-float stores have separate semantics.
    fn is_float(types: &TypeTable, ty: TypeId) -> bool {
        match types.get(ty) {
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => true,
            Type::Alias(_, inner) => is_float(types, *inner),
            _ => false,
        }
    }
    if !is_float(types, from) {
        return None;
    }
    numerus_integer_width(types, to)
}

/// Return integer conversion widths when at least one side has saturating policy.
///
/// Aliases are peeled. A plain `SaturatingWord` supplies its stored width; other carriers
/// must pass [`numerus_integer_width`]. Thus a genuinely ranged saturating cell is detected
/// as saturating but still returns `None` when extracting its width. Other `None` cases
/// include no saturating side, modular types, and float/decimal types. Trapping `inf` can
/// appear in a returned pair; finite-bound checks require a separate query.
///
/// This identifies a conversion path, not whether a check is necessary or a value fits.
/// Conversion consumers apply range checks rather than the destination's store-time
/// clamping policy; no runtime value is processed here.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn saturating_integer_conversio(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<(NumericWidth, NumericWidth)> {
    if !is_saturating_word(types, from) && !is_saturating_word(types, to) {
        return None;
    }
    // Width extraction handles plain saturating words only; a ranged saturating cell
    // falls through to the trapping-integer classifier and is currently declined.
    let integer_width = |ty: TypeId| match types.get(ty) {
        Type::SaturatingWord(width) => Some(*width),
        _ => numerus_integer_width(types, ty),
    };
    let unalias = |ty: TypeId| {
        let mut ty = ty;
        while let Type::Alias(_, inner) = types.get(ty) {
            ty = *inner;
        }
        ty
    };
    Some((integer_width(unalias(from))?, integer_width(unalias(to))?))
}

/// Shared rejection text for tensor arithmetic on a nonnumeric element type.
pub const TENSOR_ELEMENT_NUMERIC_MSG: &str = "tensor arithmetic requires numeric element type";

/// Shared rejection text for tensor index-vector arguments outside the integer-list boundary.
/// The boundary uses `i64` elements; accepting smaller widths is an index-argument rule,
/// not a new implicit conversion between arbitrary signed and unsigned collections.
pub const TENSOR_INDEX_VECTOR_MSG: &str = "tensor index vector requires lista of integer elements";

/// Shared rejection text for decimal scalars used as positions.
/// A scaled numeric value is not an integer storage index.
pub const DECIMAL_INDEX_SCALAR_MSG: &str = "decimal-width numerus cannot index; decimal widths are scaled values, not positions — use an integer width such as i32";

/// Shared rejection text for decimal-element tensor means.
/// No result carrier is selected for scaled decimal elements by `tensor_media_width`.
pub const DECIMAL_TENSOR_MEDIA_MSG: &str =
    "tensor media does not accept decimal-width elements; convert to f64 first";

/// Whether a list-shaped type has elements accepted by the `i64` tensor-index boundary.
///
/// Accepts ordinary, bounded, or ranged arrays, peeling aliases on the list and element.
/// The scalar gate accepts bare `numerus` and fixed integer widths other than `u64`;
/// rejects `inf`, decimal, raw bits, policy words, and non-list carriers. The query checks
/// types only, not actual element values or a vector's length/capacity.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn is_integer_index_vector(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. } => is_integer_index_scalar(types, *elem),
        Type::Alias(_, inner) => is_integer_index_vector(types, *inner),
        _ => false,
    }
}

/// Whether a scalar has a plain integer representation usable at an `i64` index boundary.
///
/// Accepts bare `numerus`, sized `numerus`, and ranged integer cells, except a `u64`,
/// `d64`, or `inf` carrier width; assumes primitive/width combinations were validated
/// at construction. A ranged cell keeps its plain width carrier and its declared range
/// bounds every value a store admits, so it is as usable at the `i64` boundary as that
/// width alone. Aliases are peeled, but policy words and access wrappers are not.
/// Returns `false` for other carriers without checking actual values; an in-range
/// `u64` value still fails this type gate.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn is_integer_index_scalar(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => true,
        // `u64`, wide integers (`> 64` bits), `d64`, and `inf` do not fit the `i64` index boundary.
        Type::SizedNumeric(Primitive::Int, width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => {
            *width != NumericWidth::U64
                && !width.is_wide_int()
                && !width.is_decimal()
                && !width.is_unbounded()
        }
        Type::Alias(_, inner) => is_integer_index_scalar(types, *inner),
        _ => false,
    }
}

/// Whether a scalar is sized decimal `numerus`, following aliases.
///
/// This rejection probe distinguishes scaled values from integer positions. Returns `false`
/// for policy/ranged/access wrappers and every other carrier; it does not inspect a value.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn is_decimal_index_scalar(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Primitive(Primitive::Decimal) => true,
        Type::SizedNumeric(Primitive::Int, width) => width.is_decimal(),
        Type::Alias(_, inner) => is_decimal_index_scalar(types, *inner),
        _ => false,
    }
}

/// Select the float result width for a tensor mean over element type `elem`.
///
/// Bare or sized nondecimal `numerus` maps to `f64` to avoid integer division; bare
/// `fractus` also maps to `f64`, while sized `fractus` retains its stored width. Aliases
/// are peeled. Returns `None` for decimal elements and unhandled carriers, including
/// policy words. This query does not perform tensor-element admission: even `inf` maps
/// to `f64` here and must be rejected by the separate numeric-element gate.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn tensor_media_width(types: &TypeTable, elem: TypeId) -> Option<NumericWidth> {
    match types.get(elem) {
        Type::Primitive(Primitive::Decimal) => None,
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => None,
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, _) => Some(NumericWidth::F64),
        Type::Primitive(Primitive::Float) => Some(NumericWidth::F64),
        Type::SizedNumeric(Primitive::Float, width) => Some(*width),
        Type::Alias(_, inner) => tensor_media_width(types, *inner),
        _ => None,
    }
}

/// Whether a type is numeric for tensor arithmetic and the element-width lattice.
///
/// Admits bare or sized `numerus`/`fractus` (including `d64`), as well as `Type::Complex(c)`
/// when `c` satisfies [`is_tensor_float_element`], while rejecting sized `inf` because it has
/// no device layout. Aliases are peeled; raw bits, policy/ranged cells, access wrappers, and
/// other types return `false`. This is not the construction gate for every tensor family and
/// does not establish a target's arithmetic support.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
#[allow(clippy::match_same_arms)]
pub fn is_tensor_numeric_element(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        // Unbounded magnitude has no fixed device element layout, even within a numeric family.
        Type::SizedNumeric(_, width) if width.is_unbounded() => false,
        Type::Primitive(
            Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Decimal,
        ) => true,
        Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => true,
        Type::Complex(component) => is_tensor_float_element(types, *component),
        Type::Alias(_, inner) => is_tensor_numeric_element(types, *inner),
        _ => false,
    }
}

/// Whether a tensor element has the plain `fractus` representation, following aliases.
///
/// Admits bare and sized `fractus`; assumes sized widths are valid for that family.
/// Rejects policy-float cells and access wrappers. Lifted transcendental operations use
/// this narrower gate rather than accepting every numeric element; integer elements
/// require an explicit conversion to the float family.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn is_tensor_float_element(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => true,
        Type::Alias(_, inner) => is_tensor_float_element(types, *inner),
        _ => false,
    }
}

/// Diagnostic issue identity for unbounded `inf` used as a tensor-family element.
/// A fixed device layout is required even though `inf` belongs to the numeric family.
pub const TENSOR_ELEMENT_UNBOUNDED_ISSUE: &str = "tensor_element_unbounded";

/// Whether `ty` is sized `numerus<inf>`, peeling aliases.
///
/// Used to distinguish the missing-device-layout case before a general numeric-element
/// rejection. Returns `false` for other carriers, including wrappers it does not peel.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn is_unbounded_integer_type(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::SizedNumeric(Primitive::Int, width) => width.is_unbounded(),
        Type::Alias(_, inner) => is_unbounded_integer_type(types, *inner),
        _ => false,
    }
}

/// Compatibility name for [`is_tensor_numeric_element`], with exactly the same contract.
///
/// It does not broaden arithmetic admission to every element type permitted at tensor
/// construction. `false` includes nonnumeric types and unbounded `inf`.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn is_tensor_element_type(types: &TypeTable, ty: TypeId) -> bool {
    is_tensor_numeric_element(types, ty)
}

/// Whether a canonical tensor method name uses the numeric-element arithmetic gate.
///
/// Recognizes the explicit method set below, including `absolutum`; lifted float-only
/// methods use a separate gate. `false` for an unknown name is not a promise that the
/// method exists or accepts arbitrary elements. No locale translation occurs here.
#[must_use]
pub fn tensor_method_requires_numeric_element(method_name: &str) -> bool {
    matches!(
        method_name,
        // Bias broadcasting changes shape rules, not the numeric requirement shared
        // with ordinary addition.
        "addita"
            | "addita_bias"
            | "subtracta"
            | "multiplicata"
            | "maximus"
            | "minimus"
            | "matmul"
            | "summa"
            | "mean"
            | "silu"
            // Absolute value works for integer and float elements; transcendental
            // members instead use `is_tensor_float_element`.
            | "abs"
    )
}

/// The effective widths of two numeric types that share one arithmetic policy
/// family; `None` on a policy mismatch or a non-numeric side.
///
/// Modular and saturating words share an integer carrier with `numerus`, but policy is
/// part of assignability. Check those two policy classifications before comparing effective
/// widths; width-level rules then determine which marker pairs can flow. Policy-float cells
/// are unhandled by `effective_width` and therefore return `None`.
fn same_family_widths(
    types: &TypeTable,
    from: TypeId,
    to: TypeId,
) -> Option<(NumericWidth, NumericWidth)> {
    if is_modular_word(types, from) != is_modular_word(types, to)
        || is_saturating_word(types, from) != is_saturating_word(types, to)
    {
        return None;
    }
    match (effective_width(types, from), effective_width(types, to)) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => None,
    }
}

/// Whether the supported numeric representations admit implicit equality or width widening.
///
/// A genuinely ranged destination requires a ranged source of the same policy and width
/// whose interval it contains; a plain source is not accepted merely because its runtime
/// value might fit. Other pairs must share modular/saturating policy classification and
/// pass `NumericWidth::is_widening_assignable` on their effective widths. Aliases are peeled.
///
/// Returns `false` for unhandled carriers, including equal policy-float or nonnumeric types;
/// this is a numeric helper, not a replacement for `TypeTable::is_assignable` or store-time
/// range enforcement. Full-width ranges already canonicalized to plain cells follow the
/// plain-cell path.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn is_numeric_assignable(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    // A witness destination is free only from the same witness: its symbolic
    // ends are not a static interval, so any other value lands through a store
    // that applies the range at run time.
    if let Some((policy, width, lo, hi)) = types.witness_ranged_parts(to) {
        return types.witness_ranged_parts(from).is_some_and(
            |(from_policy, from_width, from_lo, from_hi)| {
                from_policy == policy
                    && from_width == width
                    && types.index_equals(lo, from_lo)
                    && types.index_equals(hi, from_hi)
            },
        );
    }
    // A ranged destination takes a value without a check only from a ranged
    // cell of the same policy and width whose range it contains; every other
    // value lands through a store that applies the range. A witness source is
    // not a static range, so it falls through to the width rule below and is
    // free into a plain slot whose width covers it.
    if let Some((policy, width, lo, hi)) = types.ranged_int_parts(to) {
        return types.ranged_int_parts(from).is_some_and(
            |(from_policy, from_width, from_lo, from_hi)| {
                from_policy == policy && from_width == width && lo <= from_lo && from_hi <= hi
            },
        );
    }
    same_family_widths(types, from, to)
        .is_some_and(|(a, b)| NumericWidth::is_widening_assignable(a, b))
}

/// Whether `from` -> `to` is ordinary widening for an explicit `↦` (looser
/// than implicit assignability: signed integers may convert into `f64`).
fn is_numeric_conversio_widening(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    same_family_widths(types, from, to)
        .is_some_and(|(a, b)| NumericWidth::is_conversio_widening(a, b))
}

/// Recognize saturating policy through aliases, including genuinely ranged integer cells.
/// Kept separate from width extraction so policy mismatches cannot become implicit edges.
fn is_saturating_word(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::SaturatingWord(_)
        | Type::RangedInt {
            policy: IntPolicy::Saturating,
            ..
        }
        | Type::WitnessRangedInt {
            policy: IntPolicy::Saturating,
            ..
        } => true,
        Type::Alias(_, inner) => is_saturating_word(types, *inner),
        _ => false,
    }
}

/// Recognize wrapping policy through aliases, including genuinely ranged integer cells.
fn is_modular_word(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::ModularWord(_)
        | Type::RangedInt {
            policy: IntPolicy::Wrapping,
            ..
        }
        | Type::WitnessRangedInt {
            policy: IntPolicy::Wrapping,
            ..
        } => true,
        Type::Alias(_, inner) => is_modular_word(types, *inner),
        _ => false,
    }
}

/// Whether element types may use the tensor element-wise explicit-conversion path.
///
/// `from` and `to` are element IDs, not tensor IDs. Type equality succeeds first, even for
/// a nonnumeric element. Unequal pairs must both pass the numeric-element gate, then match
/// ordinary conversion widening, a direct float-to-integer carrier pair, or same-chain
/// explicit narrowing. No runtime conversion or shape check is performed.
///
/// Aliases are handled by the numeric/width predicates, but the direct float-to-integer
/// match inspects unpeeled carriers; aliases around that pair can therefore return `false`.
/// `bf16` has no unequal edge through the ranked float chains. Consumers remain responsible
/// for checked values and target support on an admitted path.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`. Alias chains must terminate.
#[must_use]
pub fn tensor_element_conversio_allowed(types: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if types.equals(from, to) {
        return true;
    }
    if !is_tensor_element_type(types, from) || !is_tensor_element_type(types, to) {
        return false;
    }
    if is_numeric_conversio_widening(types, from, to) {
        return true;
    }
    if let (
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, _),
    ) = (types.get(from), types.get(to))
    {
        true
    } else {
        let (Some(from_w), Some(to_w)) = (effective_width(types, from), effective_width(types, to))
        else {
            return false;
        };
        NumericWidth::is_explicit_narrowing_conversio(from_w, to_w)
    }
}

impl NumericWidth {
    /// Whether an unequal pair narrows within the signed, unsigned, or ranked-float chain.
    ///
    /// Rejects equality and ordinary conversion widening first. No cross-chain narrowing,
    /// `bf16`, decimal, or unbounded edge is admitted. `true` classifies an explicit conversion;
    /// it does not prove any particular value fits or supply runtime check bounds.
    #[must_use]
    pub fn is_explicit_narrowing_conversio(from: Self, to: Self) -> bool {
        if from == to || Self::is_conversio_widening(from, to) {
            return false;
        }
        if let (Some(a), Some(b)) = (from.signed_rank(), to.signed_rank()) {
            return a > b;
        }
        if let (Some(a), Some(b)) = (from.unsigned_rank(), to.unsigned_rank()) {
            return a > b;
        }
        if let (Some(a), Some(b)) = (from.float_rank(), to.float_rank()) {
            return a > b;
        }
        false
    }

    /// Return inclusive finite bounds for a fixed signed or unsigned integer width that fit `i128`.
    ///
    /// Covers `signed[2..=128]` and `unsigned[1..=127]`. Returns `None` for wider fixed integers
    /// (`unsigned[128]` and widths `> 128`), binary floats, scaled decimal, and `inf`; callers
    /// handling arbitrary fixed widths use [`Self::contains_magnus`] / [`Self::integer_bounds_magnus`].
    #[must_use]
    pub fn integer_range(self) -> Option<(i128, i128)> {
        let range = match self {
            Self::I8 => (i128::from(i8::MIN), i128::from(i8::MAX)),
            Self::I16 => (i128::from(i16::MIN), i128::from(i16::MAX)),
            Self::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
            Self::I64 => (i128::from(i64::MIN), i128::from(i64::MAX)),
            Self::SignedBits(128) => (i128::MIN, i128::MAX),
            Self::SignedBits(bits) if (2..=127).contains(&bits) && bits != 64 => {
                let half = 1i128 << (bits - 1);
                (-half, half - 1)
            }
            Self::U8 => (0, i128::from(u8::MAX)),
            Self::U16 => (0, i128::from(u16::MAX)),
            Self::U32 => (0, i128::from(u32::MAX)),
            Self::U64 => (0, i128::from(u64::MAX)),
            Self::UnsignedBits(bits) if (1..=127).contains(&bits) && bits != 64 => {
                (0, (1i128 << bits) - 1)
            }
            _ => return None,
        };
        Some(range)
    }

    /// Return exact arbitrary-precision inclusive `(min, max)` bounds for any fixed integer width
    /// (`signed[2..=65535]`, `unsigned[1..=65535]`), or `None` for floats, `d64`, and `inf`.
    #[must_use]
    pub fn integer_bounds_magnus(self) -> Option<(Magnus, Magnus)> {
        if let Some((lo, hi)) = self.integer_range() {
            return Some((Magnus::from_i128(lo), Magnus::from_i128(hi)));
        }
        let bits = self.int_bit_width()?;
        if matches!(self, Self::SignedBits(b) | Self::UnsignedBits(b) if matches!(b, 0 | 64)) {
            return None;
        }
        if self.is_signed_int() {
            if bits < 2 {
                return None;
            }
            let half = Magnus::one().shl(u64::from(bits - 1)).ok()?;
            Some((-half.clone(), half - Magnus::one()))
        } else if self.is_unsigned_int() {
            if bits < 1 {
                return None;
            }
            let bound = Magnus::one().shl(u64::from(bits)).ok()?;
            Some((Magnus::zero(), bound - Magnus::one()))
        } else {
            None
        }
    }

    /// Test in O(1) bit-length time whether an exact `Magnus` fits in this fixed integer width.
    /// Returns `false` for non-integer widths; returns `true` for `Inf`.
    #[must_use]
    pub fn contains_magnus(self, value: &Magnus) -> bool {
        if self == Self::Inf {
            return true;
        }
        let Some(bits) = self.int_bit_width() else {
            return false;
        };
        if self.is_signed_int() {
            wide_limbs::magnus_fits_signed(value, bits)
        } else if self.is_unsigned_int() {
            wide_limbs::magnus_fits_unsigned(value, bits)
        } else {
            false
        }
    }

    /// Clamp an exact `Magnus` to this fixed integer width, or return `None` for non-fixed widths.
    #[must_use]
    pub fn clamp_magnus(self, value: &Magnus) -> Option<Magnus> {
        let bits = self.int_bit_width()?;
        Some(wide_limbs::clamp_magnus_to_width(
            value,
            bits,
            self.is_signed_int(),
        ))
    }

    /// Wrap an exact `Magnus` modulo `2^W` for this fixed integer width, or return `None`.
    #[must_use]
    pub fn wrap_magnus(self, value: &Magnus) -> Option<Magnus> {
        let bits = self.int_bit_width()?;
        Some(wide_limbs::wrap_magnus_to_width(
            value,
            bits,
            self.is_signed_int(),
        ))
    }

    /// Return the intersection of this finite integer width and inclusive bounds.
    ///
    /// Returns `None` for floats, decimal, and `inf`; otherwise an empty intersection is
    /// returned as bounds with `lo > hi`. The 2026-11-02 ruling requires ranged stores to
    /// apply both width and range restrictions, with the tighter bound controlling.
    #[must_use]
    pub fn intersect_inclusive(self, lo: i128, hi: i128) -> Option<(i128, i128)> {
        let (width_lo, width_hi) = self.integer_range()?;
        Some((lo.max(width_lo), hi.min(width_hi)))
    }

    /// Whether two finite integer widths require a magnitude check on explicit conversion.
    ///
    /// Returns `true` when the target fails to contain the source's full range. Returns
    /// `false` if either width is not a fixed integer, including `inf`.
    #[must_use]
    pub fn is_checked_integer_conversio(from: Self, to: Self) -> bool {
        from.is_fixed_int() && to.is_fixed_int() && !Self::is_widening_assignable(from, to)
    }

    /// Return target `(lower, upper)` bounds that actually restrict the source integer range.
    ///
    /// Each `Some` is a guard constant representable in the source carrier. A `None` side
    /// needs no comparison because that target bound does not cut into the source range.
    /// Returns `(None, None)` both for lossless finite pairs and when either width has no
    /// finite integer bounds; callers must classify unbounded/noninteger pairs separately.
    #[must_use]
    pub fn checked_integer_guards(from: Self, to: Self) -> (Option<i128>, Option<i128>) {
        match (from.integer_range(), to.integer_range()) {
            (Some((from_lo, from_hi)), Some((to_lo, to_hi))) => (
                (to_lo > from_lo).then_some(to_lo),
                (to_hi < from_hi).then_some(to_hi),
            ),
            _ => (None, None),
        }
    }

    /// Return decimal strings for a finite integer width's `(minimum, maximum + 1)`.
    ///
    /// A truncated float fits when `minimum <= t && t < maximum_exclusive`; the exclusive
    /// upper bound is a power of two exactly representable in `f64`, unlike some inclusive
    /// maxima. Allocates two strings. Returns `None` for floats, decimal, and `inf`, not
    /// for failure to format a valid finite width.
    #[must_use]
    pub fn float_truncation_bounds(self) -> Option<(String, String)> {
        let (lo, hi) = self.integer_range()?;
        Some((lo.to_string(), (hi + 1).to_string()))
    }
}

#[cfg(test)]
#[path = "numeric_width_test.rs"]
mod tests;

#[cfg(test)]
#[path = "decimal_width_test.rs"]
mod decimal_width_test;

#[cfg(test)]
#[path = "inf_width_test.rs"]
mod inf_width_test;
