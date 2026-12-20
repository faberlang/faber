//! Explicit conversion planning and emission, runtime type tests, and scalar formatting.
//!
//! Pure classifiers inspect semantic type IDs in the input `TypeTable` and return scalar or
//! sequence plans. Both `capability.rs` and `lower.rs` reuse these classifiers so preflight and
//! emission agree on the type-pair subset. `lower.rs` selects plans for MIR conversions after its
//! representation special cases; general text rendering and implicit store conversions remain
//! there. Plans are not a second typechecker or proof that all hints are valid.
//!
//! Emission takes an already-lowered value, its `MirConversion`, and a destination variable of
//! the target representation. Function setup must have installed the arena, slots, and MIR-to-CLIF
//! block map; runtime-call helpers expect the arena to be present. Hints and format specs resolve
//! through the matching interner. Integer policies use a signed `i64` carrier, with some full-range
//! `u64` cases refused rather than approximated. Runtime handles carry text, collections, boxes,
//! and extended numeric values. Runtime type tests erase widths/element types and use tags or
//! carried definition names.
//!
//! A conversion produces both a payload and, when needed, a failure flag plus message source.
//! Recovery selects an available default or branches to lazy recovery blocks identified by
//! `lower.rs`. Failure flags keep even sentinel payloads from reaching the success path; map and
//! scalar unboxing use fallback payload bits for null sources so recovery needs no unwrap.
//! Without recovery, generated code returns a text alternate exit, traps when the function has no
//! alternate exit, or declines emission for an unsupported error-channel type.
//! `Decline` also reports unsupported shapes, missing runtime results, and Cranelift failures;
//! it is separate from a generated conversion failure. Partial CLIF emission is not rolled back.
//!
//! This module constructs code and constant data, not runtime values in the compiler process.
//! It returns refusals rather than printing diagnostics, and does not write files or launch tools.
//! `abi.rs` defines the imported signatures; `runtime/clif` implements parsing, encoding, boxing,
//! formatting, and traps. `jit.rs` packages the generated definitions into an object or JIT image.

#[path = "convert_bits_widening.rs"]
mod convert_bits_widening;
#[path = "convert_numeric_policy.rs"]
mod convert_numeric_policy;

use crate::lower::conversion_payload::label;
use convert_numeric_policy::{carrier_exact, pattern_word, signed_width};
use std::fmt::Write as _;

use radix_mir::MirPlace;
use radix_runtime_contract::trap::ConversionTrap;
use radix_types::FloatPolicy;

use super::{
    BitsWidth, Decline, FloatCC, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData,
    MirConversion, MirOperand, MirType, NumericWidth, Primitive, Rep, TrapCode, Type, TypeId,
    TypeTable, Value, Variable, abi, byte_view_size, rep_of, resolve, trap_text, types,
};

/// How an integer cell treats an out-of-range value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntPolicy {
    /// Keep the value and report failure when it falls outside the target interval.
    Trap,
    /// Retain low bits, sign-extending them again for a signed target.
    Wrap,
    /// Clamp to the target interval without a conversion failure.
    Saturate,
}

/// Integer target/source properties expressible within the backend's signed `i64` carrier.
///
/// `u64` retains its declared width but has a carrier-limited upper bound; callers needing its
/// full unsigned range must reject it explicitly rather than treating this interval as exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IntKind {
    /// Target behavior for values outside the representable interval.
    policy: IntPolicy,
    /// Declared integer width, preserved even when its full range exceeds the carrier.
    width: NumericWidth,
    /// Inclusive lower bound, required to fit `i64` when this descriptor is built.
    pub(super) low: i64,
    /// Inclusive upper bound, capped at `i64::MAX` for an unsigned 64-bit cell.
    pub(super) high: i64,
    /// Whether the interval is an explicit policy range rather than the width's full range.
    ranged: bool,
}

/// Scalar conversion categories, distinct from their shared CLIF carrier types.
///
/// Classification alone does not admit every pair: `numeric_conversion` applies the supported
/// pair and carrier-range restrictions before a `Plan` can be emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Num {
    /// A fixed-width integer with checked, wrapping, or saturating target policy (`<= 64` bits).
    Int(IntKind),
    /// A wide fixed-width integer (`65..=65535` bits) carried via fixed-limb handles.
    WideInt(IntPolicy, NumericWidth),
    /// A declared float width carried as `f64` by lowering.
    Float(NumericWidth),
    /// A declared float cell whose explicit conversion policy remains observable.
    PolicyFloat(FloatPolicy, NumericWidth),
    /// A ranged float cell whose explicit conversion checks or clamps into its bounds.
    RangedFloat(FloatPolicy, NumericWidth, u64, u64, bool),
    /// Boolean carried as an `i8` zero or one.
    Bool,
    /// Text or ASCII sharing the runtime text-handle representation.
    Text,
    /// A single-scalar text or ASCII value (`string[1]` or `ascii[1]`), carried as a text handle.
    ScalarText { ascii: bool },
    /// A `regex`: a compiled program behind a handle.
    Regex,
    /// A fixed-point decimal (`d64`, bare `decimal`, or `decimal[W, S]`): an exact decimal behind a handle.
    Dec(NumericWidth),
    /// Open data (`value`, `json`): a box of one tagged payload.
    Dyn,
    /// An unbounded integer behind a handle.
    Inf,
    /// An instant at a precision code (0 s, 1 ms, 2 us, 3 ns).
    Ins(i64),
    /// The absent value, admitted as a source for open-data conversion, not as a target.
    Nil,
    /// A zero-extended raw pattern; numeric reinterpretation requires a matching scalar width.
    Bits(BitsWidth),
}

impl Num {
    /// Remove only a target/source float policy for the shared arithmetic emitter; `Plan` keeps
    /// the original category so target policy can be enforced after width rounding.
    fn bare_float(self) -> Self {
        match self {
            Self::PolicyFloat(_, width) | Self::RangedFloat(_, width, ..) => Self::Float(width),
            other => other,
        }
    }
}

/// Resolve an integer policy/width and its carrier bounds, or return `None` for other types.
///
/// Widths without an integer interval or with a lower bound outside `i64` are not represented.
fn int_kind(table: &TypeTable, id: TypeId) -> Option<IntKind> {
    let (policy, width, range) = match resolve(table, id) {
        Type::Primitive(primitive) => {
            let (_, width) = super::bare_integer(*primitive)?;
            (IntPolicy::Trap, width, None)
        }
        Type::SizedNumeric(Primitive::Int, width) => (IntPolicy::Trap, *width, None),
        Type::ModularWord(width) => (IntPolicy::Wrap, *width, None),
        Type::SaturatingWord(width) => (IntPolicy::Saturate, *width, None),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => (
            match policy {
                radix_types::IntPolicy::Trapping => IntPolicy::Trap,
                radix_types::IntPolicy::Wrapping => IntPolicy::Wrap,
                radix_types::IntPolicy::Saturating => IntPolicy::Saturate,
            },
            *width,
            Some((*lo, *hi)),
        ),
        _ => return None,
    };
    let (low, high) = if let Some((low, high)) = range {
        (i64::try_from(low).ok()?, i64::try_from(high).ok()?)
    } else {
        let (low, high) = width.integer_range()?;
        (
            i64::try_from(low).ok()?,
            i64::try_from(high).unwrap_or(i64::MAX),
        )
    };
    if range.is_some() && high.checked_sub(low)?.checked_add(1).is_none() {
        return None;
    }
    Some(IntKind {
        policy,
        width,
        low,
        high,
        ranged: range.is_some(),
    })
}

/// Classify an alias-resolved semantic type for scalar conversion planning.
///
/// `id` must belong to `table`. `None` means no scalar category is implemented, not invalid MIR.
/// Optional open data shares `Dyn` because its absent value is the box's null; other option types
/// are not peeled into their payload category. No pair support or runtime hint is checked here.
pub(super) fn num_of(table: &TypeTable, id: TypeId) -> Option<Num> {
    let resolved = resolve(table, id);
    match resolved {
        Type::Primitive(Primitive::Instant) => return Some(Num::Ins(0)),
        Type::SizedInstant(precision) => {
            return Some(Num::Ins(match precision {
                radix_types::InstansPrecision::Millis => 1,
                radix_types::InstansPrecision::Micros => 2,
                radix_types::InstansPrecision::Nanos => 3,
            }));
        }
        _ => {}
    }
    if matches!(
        resolved,
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
            | Type::ModularWord(NumericWidth::Inf)
            | Type::SaturatingWord(NumericWidth::Inf)
    ) {
        return Some(Num::Inf);
    }
    if matches!(resolved, Type::Primitive(Primitive::None)) {
        return Some(Num::Nil);
    }
    if matches!(resolved, Type::Primitive(Primitive::Decimal)) {
        return Some(Num::Dec(NumericWidth::D64));
    }
    if let Type::SizedNumeric(Primitive::Int, width) = resolved
        && width.is_decimal()
    {
        return Some(Num::Dec(*width));
    }
    if let Some(kind) = int_kind(table, id) {
        return Some(Num::Int(kind));
    }
    match resolved {
        Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int() => {
            return Some(Num::WideInt(IntPolicy::Trap, *width));
        }
        Type::ModularWord(width) if width.is_wide_int() => {
            return Some(Num::WideInt(IntPolicy::Wrap, *width));
        }
        Type::SaturatingWord(width) if width.is_wide_int() => {
            return Some(Num::WideInt(IntPolicy::Saturate, *width));
        }
        Type::RangedInt { policy, width, .. } | Type::WitnessRangedInt { policy, width, .. }
            if width.is_wide_int() =>
        {
            let policy = match policy {
                radix_types::IntPolicy::Trapping => IntPolicy::Trap,
                radix_types::IntPolicy::Wrapping => IntPolicy::Wrap,
                radix_types::IntPolicy::Saturating => IntPolicy::Saturate,
            };
            return Some(Num::WideInt(policy, *width));
        }
        _ => {}
    }
    match resolved {
        Type::Primitive(Primitive::Float) => Some(Num::Float(NumericWidth::F64)),
        Type::SizedNumeric(Primitive::Float, width) if width.is_float() => Some(Num::Float(*width)),
        Type::PolicyFloat(policy, width) if width.is_float() => {
            Some(Num::PolicyFloat(*policy, *width))
        }
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } if width.is_float() => Some(Num::RangedFloat(*policy, *width, *lo, *hi, *hi_inclusive)),
        Type::Primitive(Primitive::Bool) => Some(Num::Bool),
        Type::Primitive(Primitive::String | Primitive::Ascii) => Some(Num::Text),
        Type::BoundedString { capacity } => {
            if matches!(
                table.get_index(*capacity),
                radix_types::IndexExpr::Literal(1)
            ) {
                Some(Num::ScalarText { ascii: false })
            } else {
                Some(Num::Text)
            }
        }
        Type::BoundedAscii { capacity } => {
            if matches!(
                table.get_index(*capacity),
                radix_types::IndexExpr::Literal(1)
            ) {
                Some(Num::ScalarText { ascii: true })
            } else {
                Some(Num::Text)
            }
        }
        Type::Primitive(Primitive::Regex) => Some(Num::Regex),
        Type::Primitive(Primitive::Json | Primitive::Value) => Some(Num::Dyn),
        // An absent open-data value is the box's null.
        Type::Option(_) | Type::Union(_)
            if table.nullable_inner(id).is_some_and(|inner| {
                matches!(
                    resolve(table, inner),
                    Type::Primitive(Primitive::Json | Primitive::Value)
                )
            }) =>
        {
            Some(Num::Dyn)
        }
        Type::Bits(width) => Some(Num::Bits(*width)),
        _ => None,
    }
}

/// A scalar pair admitted by `numeric_conversion`, retaining target policy and declared widths.
///
/// This is a type-only decision. Actual operands, rounding/radix hints, and recovery are read
/// later from `MirConversion`; emission may still decline an otherwise classified pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Category used to interpret the already-lowered operand.
    source: Num,
    /// Category and policy the destination variable must accommodate.
    target: Num,
}

impl Plan {
    /// Expose the chosen target category to conversion-matrix tests without emitting code.
    #[cfg(test)]
    pub(crate) fn target(self) -> Num {
        self.target
    }
}

/// Admit a scalar source/target pair supported by this backend's conversion emitter.
///
/// Both IDs belong to `table`; aliases are resolved. `None` declines this planner's subset,
/// allowing the caller to try a different conversion path. Carrier restrictions intentionally
/// exclude several `u64` operations and conversions into policy words from non-integer sources.
/// `Some` does not validate hints, runtime imports, operands, recovery, or the destination slot.
pub(crate) fn numeric_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<Plan> {
    let wide_to_value = matches!(
        (resolve(table, source), resolve(table, target)),
        (Type::SizedNumeric(Primitive::Int, width), Type::Primitive(Primitive::Value))
            if width.is_wide_int()
    );
    let target_is_u64 = super::is_trapping_u64(resolve(table, target));
    let target_is_bare_int = matches!(resolve(table, target), Type::Primitive(Primitive::Int));
    let target = num_of(table, target)?;
    let source = match resolve(table, source) {
        Type::WitnessRangedInt { width, .. } => {
            let (low, high) = super::store::witness_source_range(*width, target_is_u64)?;
            Num::Int(IntKind {
                policy: IntPolicy::Trap,
                width: *width,
                low,
                high,
                ranged: false,
            })
        }
        _ => num_of(table, source)?,
    };
    let supported = match (source.bare_float(), target.bare_float()) {
        (Num::WideInt(..), Num::Dyn) if wide_to_value => true,
        // A `wrapping<u64>` is a bit pattern in the `i64` carrier. It is read zero-extended,
        // so consumers that preserve the full unsigned value (including conversion to a float)
        // must not route it through a signed cast.
        (Num::Int(from), target) if pattern_word(from) => match target {
            Num::Int(to) => to.policy != IntPolicy::Saturate,
            Num::Inf | Num::Float(_) => true,
            // The word's carrier already holds its full-width pattern, so the same-width
            // bit pattern is the identity mask; other widths keep their refusal.
            Num::Bits(width) => width.bits() == 64,
            _ => false,
        },
        (Num::Int(_), Num::Int(to)) => match to.policy {
            IntPolicy::Trap | IntPolicy::Saturate | IntPolicy::Wrap => true,
        },
        (
            Num::Int(_)
            | Num::Bool
            | Num::Float(_)
            | Num::Text
            | Num::ScalarText { .. }
            | Num::Dec(_)
            | Num::Inf,
            Num::Float(_),
        )
        | (Num::Text | Num::ScalarText { .. } | Num::Float(_) | Num::Int(_), Num::Bool)
        | (Num::Text | Num::ScalarText { .. } | Num::Int(_), Num::ScalarText { .. })
        | (Num::Text | Num::ScalarText { .. }, Num::Regex)
        | (
            Num::Text | Num::ScalarText { .. } | Num::Float(_) | Num::Dec(_) | Num::Inf,
            Num::Inf | Num::Dec(_),
        )
        | (Num::Inf, Num::Text)
        | (
            Num::Float(_)
            | Num::Bool
            | Num::Text
            | Num::ScalarText { .. }
            | Num::Nil
            | Num::Ins(_)
            | Num::Inf,
            Num::Dyn,
        )
        | (Num::Dyn, Num::Bool | Num::Text | Num::Inf)
        | (Num::Text | Num::ScalarText { .. } | Num::Ins(_) | Num::Dyn, Num::Ins(_)) => true,
        (Num::Text, Num::Int(to))
            if to.policy == IntPolicy::Trap && to.width == NumericWidth::U64 =>
        {
            true
        }
        (Num::Text | Num::Dyn, Num::Int(to)) => to.policy == IntPolicy::Trap && carrier_exact(to),
        (Num::Float(_), Num::Int(to)) => carrier_exact(to),
        (Num::Dec(_), Num::Int(to)) => match to.policy {
            IntPolicy::Trap => carrier_exact(to),
            IntPolicy::Wrap | IntPolicy::Saturate => true,
        },
        (Num::Inf, Num::Int(to)) => {
            to.policy == IntPolicy::Trap
                || (matches!(to.policy, IntPolicy::Wrap | IntPolicy::Saturate) && !to.ranged)
        }
        (Num::Bool | Num::ScalarText { .. }, Num::Int(to)) => to.policy == IntPolicy::Trap,
        // The epoch read is the inverse of the `(Int, Ins)` unit rule; policy
        // words keep their refusals.
        (Num::Ins(_), Num::Int(to)) => to.policy == IntPolicy::Trap,
        // These targets require an integer that fits the carrier, regardless of source policy.
        (Num::Int(from), Num::Dec(_) | Num::Dyn | Num::Ins(_)) => carrier_exact(from),
        (Num::Int(_), Num::Inf) => true,
        (Num::Dyn, Num::Float(width)) => width == NumericWidth::F64,
        // A trapping integer can expose a same-width pattern; a u64 source keeps its exact
        // carrier until the low bits are extracted by conversion_source_int. A wrapping or
        // saturating word of the pattern's width holds only in-range values, so the store
        // mask is exact without a trap; narrower patterns keep their trapping refusal.
        (Num::Int(from), Num::Bits(width)) => {
            let same = width.bits() == int_bits(from.width);
            from.policy == IntPolicy::Trap && same
                || matches!(from.policy, IntPolicy::Wrap | IntPolicy::Saturate)
                    && same
                    && carrier_exact(from)
        }
        // A matching trapping integer and bit pattern share their full carrier width. `u64`
        // keeps its exact value in an `I128` flow when the pattern's high bit is set. A ruled
        // `bits[N] ↦ int` row from above the carrier is failable, not a reinterpretation:
        // emission narrows through the whole source magnitude and takes the conversion
        // failure route when it exceeds the signed range.
        (Num::Bits(width), Num::Int(to)) => {
            to.policy == IntPolicy::Trap
                && (to
                    .width
                    .int_bit_width()
                    .is_some_and(|bits| u32::from(bits) == width.bits())
                    || target_is_bare_int
                    || (to.width.is_unsigned_int()
                        && to
                            .width
                            .int_bit_width()
                            .is_some_and(|bits| u32::from(bits) >= width.bits())))
        }
        (Num::Float(float), Num::Bits(width)) | (Num::Bits(width), Num::Float(float)) => {
            matches!(
                (float, width),
                (NumericWidth::F32, BitsWidth::B32)
                    | (NumericWidth::F64, BitsWidth::B64)
                    | (NumericWidth::F16, BitsWidth::B16)
            ) || matches!(
                float,
                NumericWidth::FloatBits(format) if u32::from(format.total_bits()) == width.bits()
            )
        }
        (Num::Dec(decimal), Num::Bits(width)) | (Num::Bits(width), Num::Dec(decimal)) => {
            decimal.decimal_bit_width() == u8::try_from(width.bits()).ok()
        }
        (
            Num::WideInt(..),
            Num::WideInt(..) | Num::Int(_) | Num::Inf | Num::Float(_) | Num::Text | Num::Bool,
        )
        | (
            Num::Int(_) | Num::Inf | Num::Float(_) | Num::Text | Num::ScalarText { .. } | Num::Bool,
            Num::WideInt(..),
        ) => true,
        (Num::WideInt(_, width), Num::Bits(bits)) | (Num::Bits(bits), Num::WideInt(_, width))
            if width.int_bit_width() == Some(bits.bits_u16()) =>
        {
            true
        }
        // A ruled zero-extending row (`bN ↦ uM`, `M ≥ N`) also admits wider unsigned wide
        // targets: emission zero-fills the upper limbs. Signed wide targets, unsigned
        // narrowing, policy words, and the reverse widening direction keep their refusals.
        (Num::Bits(bits), Num::WideInt(IntPolicy::Trap, width))
            if !width.is_signed_int()
                && width
                    .int_bit_width()
                    .is_some_and(|target| target >= bits.bits_u16()) =>
        {
            true
        }
        (Num::Bits(from), Num::Bits(to)) if from == to => true,
        _ => false,
    };
    let supported = supported
        && !matches!(
            (source, target),
            (Num::Int(from), Num::Int(to))
                if from.width == NumericWidth::U64 && !from.ranged && to.ranged
        );
    supported.then_some(Plan { source, target })
}

pub(crate) use super::store::optional_numeric_conversion;

/// Whether an explicit conversion moves a modular `u64` pattern into an exact unsigned `u64`.
/// This is identity on the unsigned value, but its destination must use the tracked wide carrier
/// so subsequent arithmetic does not reinterpret the pattern as signed.
pub(crate) fn wrapping_u64_to_u64(table: &TypeTable, source: TypeId, target: TypeId) -> bool {
    matches!(resolve(table, source), Type::ModularWord(NumericWidth::U64))
        && super::is_trapping_u64(resolve(table, target))
}

/// Map a fixed integer width to its bit count; all widths outside 8/16/32 use 64 here.
///
/// Planning must exclude non-fixed-integer widths before relying on this fallback.
fn int_bits(width: NumericWidth) -> u32 {
    match width {
        NumericWidth::I8 | NumericWidth::U8 => 8,
        NumericWidth::I16 | NumericWidth::U16 => 16,
        NumericWidth::I32 | NumericWidth::U32 => 32,
        NumericWidth::SignedBits(bits) | NumericWidth::UnsignedBits(bits) => u32::from(bits),
        _ => 64,
    }
}

/// A sequence, text, or byte/scalar conversion implemented through runtime calls.
///
/// Width units belong to each variant; capacity values are element/scalar counts, not allocation
/// sizes. Optional capacities use `None` for an unbounded target, never an unknown bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Seq {
    /// A list to a set (duplicates collapse).
    ToSet,
    /// A map projected to a list: `values == true` selects values, `false` selects keys.
    /// Planning prefers keys if both key and value types match the requested element type.
    MapProject {
        values: bool,
    },
    /// A list copied into a list or a bounded list of the same element type;
    /// `capacity == Some(n)` makes a source longer than `n` elements fail; `None` is unbounded.
    Copy {
        capacity: Option<u64>,
    },
    /// A list copied into a length-ranged list of the same element type; both inclusive bounds
    /// are checked against the copied source's live length.
    RangedCopy {
        min: u64,
        max: Option<u64>,
    },
    /// A list whose elements keep their bits and change element tag
    /// (for example, `list<b8>` and `list<u8>`). `tag` is the target ABI element tag;
    /// `capacity` has the same element-count meaning as for `Copy`.
    Retag {
        tag: i64,
        capacity: Option<u64>,
    },
    /// A list regrouped at another element width through its bytes, in the
    /// byte order of the conversion's `via` hint; `kind` is the target
    /// element kind (0 raw bits, 1 unsigned, 2 signed, 3 IEEE float). `from` and `to` are widths in bits.
    /// Equal widths reinterpret the same pattern, so they need no byte order.
    Rewidth {
        from: u32,
        to: u32,
        kind: i64,
    },
    /// Checked numeric element conversion; width zero denotes an unbounded integer.
    Elements {
        width: u32,
        signed: bool,
        float: bool,
        capacity: Option<u64>,
    },
    /// Same-width reinterpretation with an element-count bound.
    BoundedReinterpret {
        width: u32,
        kind: i64,
        capacity: u64,
    },
    /// A list of bytes read as one scalar in the byte order of the
    /// conversion's `via` hint; the list must hold exactly `bytes` bytes.
    ReadScalar {
        /// Exact source length in bytes, selected from supported scalar widths.
        bytes: u32,
        /// Sign-extend an integer payload; ignored for floating-point reads.
        signed: bool,
        /// Decode IEEE bits to an `f64` carrier instead of returning integer bits.
        float: bool,
    },
    /// A scalar decoded straight off a checked byte view's window in the byte order of the
    /// conversion's `via` hint. The window holds the view type's static length, so no owned byte
    /// list is materialized; `bytes`, `signed` and `float` mean what they do for
    /// [`Seq::ReadScalar`].
    ViewReadScalar {
        bytes: u32,
        signed: bool,
        float: bool,
    },
    /// A checked byte view's window copied into a fresh owned byte list: the view→owned
    /// `list<b8>` copy-out. No intermediate byte list is built before the copy.
    ViewBytes,
    /// A scalar written as its own bytes in the byte order of the conversion's
    /// `via` hint, into a byte buffer of exactly that capacity. `bytes` is the output length;
    /// `float` requests IEEE encoding rather than integer bits.
    WriteScalar {
        bytes: u32,
        float: bool,
    },
    ReadHalf {
        bf16: bool,
    },
    ViewReadHalf {
        bf16: bool,
    },
    WriteHalf {
        bf16: bool,
    },
    DecodeVector {
        bytes: u32,
        kind: i64,
        bf16: bool,
        lanes: u16,
    },
    EncodeVector {
        bytes: u32,
        float: bool,
        bf16: bool,
    },
    /// Every element of a list written as its own bytes in the byte order of the conversion's
    /// `via` hint, into one unbounded byte list: the bulk encode behind
    /// `list<f32> ↦ list<b8> via le|be` and its wide-scalar siblings. `signed` narrows the
    /// integer carrier per element, exactly as [`Seq::ReadScalar`] reads one scalar.
    EncodeBytes {
        bytes: u32,
        signed: bool,
        float: bool,
    },
    /// Text to a list of unit patterns, passing the requested bit width to `TEXT_ENCODE`.
    /// The runtime uses UTF-8/UTF-16 for 8/16 and UTF-32 otherwise; planning does not filter `b64`.
    Encode(u32),
    /// A list of unit patterns to text; modes 8 and 16 decode UTF-8 and UTF-16,
    /// mode 1 requires ASCII bytes, and all other modes use UTF-32. A malformed list fails.
    Decode(u32),
    /// A text narrowed to ascii: the same handle when every byte is ASCII, else a conversion
    /// failure. The ascii carrier is a text handle, so success is the identity.
    NarrowAscii,
    /// An unbounded integer encoded in minimal two's-complement bytes.
    InfBytes,
    /// A byte list decoded as an unbounded two's-complement integer.
    BytesInf,
    /// Text into a bounded text or ascii; a source of more scalars than the
    /// capacity fails.
    BoundText {
        capacity: u64,
    },
    /// A bounded text or ascii released to its unbounded text.
    Release,
    /// A non-negative integer as zero-padded digits filling a bounded ascii
    /// (the radix comes from the conversion's `via` hint). `capacity` is the digit count.
    Pack {
        capacity: u64,
    },
}

/// Read an array's semantic element type, using an existing `b8` type for byte buffers.
///
/// `None` means this is not a list-like type or the table has no raw-byte type to reuse.
pub(super) fn list_element(table: &TypeTable, id: TypeId) -> Option<TypeId> {
    match resolve(table, id) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::Cursor(element)
        | Type::AsyncCursor(element, _)
        | Type::Queue(element)
        | Type::Stack(element) => Some(*element),
        Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => byte_element(table),
        _ => None,
    }
}

/// Whether `ty` is a list whose static element type is the raw byte pattern.
///
/// The MIR runner folds a whole opener into one byte argument only when every
/// element is that statically unsigned byte, so this predicate is the lowering's
/// half of that rule. The opaque byte buffers (`octeti` and its bounded form) are
/// excluded: they are not `lista<b8>` and keep the runner's positional crossing.
pub(crate) fn is_byte_list(table: &TypeTable, ty: TypeId) -> bool {
    let element = match resolve(table, ty) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::Cursor(element)
        | Type::AsyncCursor(element, _)
        | Type::Queue(element)
        | Type::Stack(element) => element,
        _ => return false,
    };
    matches!(resolve(table, *element), Type::Bits(BitsWidth::B8))
}

/// Find the table's raw `b8` type without extending the arena.
///
/// Byte-buffer planning depends on this element identity. `None` means no equal type is interned,
/// even if a buffer type exists; callers must decline rather than synthesize an unrelated ID.
pub(crate) fn byte_element(table: &TypeTable) -> Option<TypeId> {
    table.find_equal(&Type::Bits(BitsWidth::B8))
}

/// Whether `element` is an 8-bit raw byte or unsigned byte integer (`b8` or `u8`).
fn is_byte_scalar(table: &TypeTable, element: TypeId) -> bool {
    matches!(
        resolve(table, element),
        Type::Bits(BitsWidth::B8) | Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
    )
}

/// Use semantic table equality rather than assuming equal types have the same numeric ID.
fn same_type(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    table.equals(a, b)
}

/// A bits element and an unsigned integer of the same width hold the same
/// pattern: only the element tag differs.
fn bits_unsigned_pair(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    let pair = |bits: &Type, int: &Type| match (bits, int) {
        (Type::Bits(width), Type::SizedNumeric(Primitive::Int, int_width)) => {
            width.bits() < 64 && int_bits(*int_width) == width.bits() && !signed_width(*int_width)
        }
        _ => false,
    };
    let (a, b) = (resolve(table, a), resolve(table, b));
    pair(a, b) || pair(b, a)
}

/// A bounded array of trapping integers read as raw bits, such as the literal `[8] ↦ list<b8>`.
///
/// The runner copies a bounded array's cells without converting them, so the elements stay
/// integers (they display as `8`, not `0x08`) and a later `↦ text` reads their values. The plan
/// is therefore a plain copy. An unbounded array source converts element by element in the
/// runner, which has no native route yet.
fn bounded_ints_as_bits(table: &TypeTable, source: TypeId, from: TypeId, to: TypeId) -> bool {
    matches!(resolve(table, source), Type::BoundedArray { .. })
        && matches!(resolve(table, to), Type::Bits(_))
        && int_kind(table, from).is_some_and(|kind| kind.policy == IntPolicy::Trap)
}

/// A trapping integer element that keeps its value in a trapping integer cell whose interval holds
/// the source's, such as a `u8` list read as `int`s. Both cells use the same tag and carrier, so
/// the elements need no per-element conversion. A `u64` cell is excluded on either side: its upper
/// half does not fit the signed carrier, so a copy could not promise the whole domain.
fn int_cells_widen(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some(from), Some(to)) = (int_kind(table, from), int_kind(table, to)) else {
        return false;
    };
    from.policy == IntPolicy::Trap
        && to.policy == IntPolicy::Trap
        && carrier_exact(from)
        && carrier_exact(to)
        && to.low <= from.low
        && from.high <= to.high
}

/// The scalar a byte list reads as: 2, 4 and 8 byte integers (a 64-bit
/// unsigned is unrepresentable) and 4 and 8 byte floats.
fn read_scalar(target: &Type) -> Option<Seq> {
    Some(match target {
        Type::SizedNumeric(Primitive::Int, width) => match width {
            NumericWidth::I16 => Seq::ReadScalar {
                bytes: 2,
                signed: true,
                float: false,
            },
            NumericWidth::U16 => Seq::ReadScalar {
                bytes: 2,
                signed: false,
                float: false,
            },
            NumericWidth::I32 => Seq::ReadScalar {
                bytes: 4,
                signed: true,
                float: false,
            },
            NumericWidth::U32 => Seq::ReadScalar {
                bytes: 4,
                signed: false,
                float: false,
            },
            NumericWidth::I64 => Seq::ReadScalar {
                bytes: 8,
                signed: true,
                float: false,
            },
            _ => return None,
        },
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Seq::ReadScalar {
            bytes: 4,
            signed: false,
            float: true,
        },
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Seq::ReadScalar {
            bytes: 8,
            signed: false,
            float: true,
        },
        _ => return super::convert_bytes::read_half_scalar(target),
    })
}

/// The bulk-encode plan for one float list element: its byte width and IEEE encoding. Integer
/// elements keep their existing retag/rewidth routes (their bytes are a bit regroup), so only
/// the two float widths plan here.
fn encode_scalar(from: TypeId, table: &TypeTable) -> Option<Seq> {
    let element = resolve(table, from);
    Some(match element {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Seq::EncodeBytes {
            bytes: 4,
            signed: false,
            float: true,
        },
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Seq::EncodeBytes {
            bytes: 8,
            signed: false,
            float: true,
        },
        _ => return None,
    })
}

pub(crate) use super::convert_bytes::{
    BytesTensor, TensorBytes, bytes_tensor_conversion, bytes_view_tensor_conversion,
    tensor_bytes_conversion,
};

pub(crate) use super::convert_words::{tensor_word_list_conversion, words_tensor_conversion};

/// Dense/sparse representation changes share the runner's tensor cell, not a copy.
/// Only matching element types and shapes are representation-only conversions.
pub(crate) fn tensor_representation_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> bool {
    match (resolve(table, source), resolve(table, target)) {
        (Type::Tensor(from, from_shape), Type::Sparse(to, to_shape))
        | (Type::Sparse(from, from_shape), Type::Tensor(to, to_shape)) => {
            table.equals(*from, *to) && table.index_equals(*from_shape, *to_shape)
        }
        _ => false,
    }
}

/// Numeric promotion of same-shape tensor cells to a floating element. Integer targets
/// need rounding/recovery and are handled by [`tensor_integer_conversion`].
pub(crate) fn tensor_float_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<i64> {
    let (Type::Tensor(from, from_shape), Type::Tensor(to, to_shape)) =
        (resolve(table, source), resolve(table, target))
    else {
        return None;
    };
    if !table.index_equals(*from_shape, *to_shape) {
        return None;
    }
    match (num_of(table, *from)?.bare_float(), num_of(table, *to)?) {
        (Num::Int(_) | Num::Float(_), Num::Float(NumericWidth::F32 | NumericWidth::F64)) => {
            super::tensor_kind_code(table, *to)
        }
        _ => None,
    }
}

/// Same-shape numeric tensor conversion to a trapping integer element.
/// Returns its store kind code to preserve the declared range check.
pub(crate) fn tensor_integer_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<i64> {
    let (Type::Tensor(from, from_shape), Type::Tensor(to, to_shape)) =
        (resolve(table, source), resolve(table, target))
    else {
        return None;
    };
    if !table.index_equals(*from_shape, *to_shape) {
        return None;
    }
    match (num_of(table, *from)?.bare_float(), num_of(table, *to)?) {
        (Num::Int(from_int), Num::Int(to_int))
            if !from_int.ranged && !to_int.ranged && to_int.policy == IntPolicy::Trap =>
        {
            tensor_store_kind_code(table, *to)
                .or_else(|| super::packed_tensor_kind_code(table, *to))
        }
        (Num::Float(NumericWidth::F32 | NumericWidth::F64), Num::Int(to_int))
            if !to_int.ranged && to_int.policy == IntPolicy::Trap =>
        {
            tensor_store_kind_code(table, *to)
                .or_else(|| super::packed_tensor_kind_code(table, *to))
        }
        _ => None,
    }
}

/// Whether `source ↦ target` is a same-shape float-to-integer tensor conversion under
/// trapping, saturating, or wrapping destination policy.
pub(crate) fn is_tensor_float_to_int(table: &TypeTable, source: TypeId, target: TypeId) -> bool {
    tensor_float_to_int_elements(table, source, target).is_some()
}

/// Elementwise float-to-integer tensor conversion target metadata (`policy`, `store_kind_code`),
/// covering trapping, saturating, and wrapping fixed-width integer destinations.
fn tensor_float_to_int_elements(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<(IntPolicy, i64)> {
    let (Type::Tensor(from, from_shape), Type::Tensor(to, to_shape)) =
        (resolve(table, source), resolve(table, target))
    else {
        return None;
    };
    if !table.index_equals(*from_shape, *to_shape) {
        return None;
    }
    match (num_of(table, *from)?.bare_float(), num_of(table, *to)?) {
        (Num::Float(NumericWidth::F32 | NumericWidth::F64), Num::Int(to_int)) if !to_int.ranged => {
            Some((to_int.policy, tensor_store_kind_code(table, *to)?))
        }
        _ => None,
    }
}

/// Classify a same-shape float-to-integer tensor conversion (with optional rounding hint and
/// trapping, saturating, or wrapping destination policy) into its `(TENSOR_MAP op, kind)` pair.
pub(crate) fn tensor_float_to_int_conversion(
    table: &TypeTable,
    interner: Option<&radix_lexer::Interner>,
    source: TypeId,
    target: TypeId,
    params: &[radix_lexer::Symbol],
) -> Option<(i64, i64)> {
    let (policy, kind) = tensor_float_to_int_elements(table, source, target)?;
    let rounding = match params {
        [] => Rounding::Trunc,
        [hint] => match interner?.resolve(*hint) {
            "trunc" => Rounding::Trunc,
            "floor" => Rounding::Floor,
            "ceil" => Rounding::Ceil,
            "half_even" => Rounding::HalfEven,
            _ => return None,
        },
        _ => return None,
    };
    let op = match (policy, rounding) {
        (IntPolicy::Trap, Rounding::Trunc) => 104,
        (IntPolicy::Trap, Rounding::Floor) => 110,
        (IntPolicy::Trap, Rounding::Ceil) => 111,
        (IntPolicy::Trap, Rounding::HalfEven) => 112,
        (IntPolicy::Saturate, Rounding::Trunc) => 113,
        (IntPolicy::Saturate, Rounding::Floor) => 114,
        (IntPolicy::Saturate, Rounding::Ceil) => 115,
        (IntPolicy::Saturate, Rounding::HalfEven) => 116,
        (IntPolicy::Wrap, Rounding::Trunc) => 117,
        (IntPolicy::Wrap, Rounding::Floor) => 118,
        (IntPolicy::Wrap, Rounding::Ceil) => 119,
        (IntPolicy::Wrap, Rounding::HalfEven) => 120,
    };
    Some((op, kind))
}

/// Dense/sparse representation-only conversions share a cell, as on the runner. Different
/// element carriers are deliberately not admitted by this identity plan.
pub(crate) fn tensor_identity_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> bool {
    let (Type::Tensor(from, _) | Type::Sparse(from, _)) = resolve(table, source) else {
        return false;
    };
    let (Type::Tensor(to, _) | Type::Sparse(to, _)) = resolve(table, target) else {
        return false;
    };
    resolve(table, *from) == resolve(table, *to)
}

/// Numeric dense tensor retags preserve the existing cell, matching the runner's eager-sequence
/// conversion. This is not an elementwise cast: declared element types select later operations.
/// Keep this separate from the same-carrier dense/sparse representation plan.
///
/// The unbounded numeric primitives retag against each other, and the integer family (the
/// unbounded `numerus` plus every sized integer width) retags within itself. WHY: the widened
/// integer carrier holds every element exactly, so the declared width only selects later
/// operations and its range check lands at a sized store (`tensor_integer_store`), the same
/// widen-at-operation, check-at-store rule the lift arms use. A sized float or decimal element
/// is never a retag: a float target converts elementwise through the float bridge and a decimal
/// cell is its scaled mantissa, so those pairs keep their own rows (or their named refusal).
pub(crate) fn numeric_tensor_retag(table: &TypeTable, source: TypeId, target: TypeId) -> bool {
    let (Type::Tensor(from, _), Type::Tensor(to, _)) =
        (resolve(table, source), resolve(table, target))
    else {
        return false;
    };
    let unbounded =
        |element: &Type| matches!(element, Type::Primitive(Primitive::Int | Primitive::Float));
    let integer = |element: &Type| {
        super::trapping_int_width(element).is_some_and(|w| w.integer_range().is_some())
    };
    let (from, to) = (resolve(table, *from), resolve(table, *to));
    (unbounded(from) && unbounded(to)) || (integer(from) && integer(to))
}

/// The element of a tensor read as a list of the same element: `tensor<E, dims> ↦ list<E>`.
///
/// The cells are the tensor's logical cells in row-major order, copied unchanged; a list of any
/// other element would convert each cell, which this route does not.
pub(crate) fn tensor_array_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<TypeId> {
    let Type::Tensor(from, _) = resolve(table, source) else {
        return None;
    };
    let Type::Array(to) = resolve(table, target) else {
        return None;
    };
    (resolve(table, *from) == resolve(table, *to)).then_some(*to)
}

/// The element of a flat list, vector, or row-major register matrix read as a tensor of the same
/// element with literal extents: `list<E> | vector<E, N> | matrix<E, shape> ↦ tensor<E, dims>`.
///
/// The carrier must fill the shape exactly; a count mismatch is the conversion's recoverable
/// failure. A tensor of another element would convert each cell, and one without literal extents
/// infers its shape from the list, so neither takes this route.
pub(crate) fn flat_tensor_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<TypeId> {
    let (Type::Array(from)
    | Type::BoundedArray { element: from, .. }
    | Type::Matrix(from, _)
    | Type::Vector(from, _)) = resolve(table, source)
    else {
        return None;
    };
    let Type::Tensor(to, _) = resolve(table, target) else {
        return None;
    };
    (resolve(table, *from) == resolve(table, *to)
        && radix_mir::list_tensor_conversion::literal_tensor_dims(target, table).is_some())
    .then_some(*to)
}

/// Classify an integer tensor's implicit element store, not an explicit numeric conversion.
/// An implicit store retains the source shape (the target may be an unshaped element-policy
/// template). Float rounding, decimal policies, and wrapping/saturating destinations must not
/// silently take this trapping path.
pub(crate) fn tensor_integer_store(
    table: &TypeTable,
    conversion: &MirConversion,
) -> Option<NumericWidth> {
    conversion.store.as_ref()?;
    let (Type::Tensor(from, _), Type::Tensor(to, _)) = (
        resolve(table, conversion.source_ty.semantic_id()),
        resolve(table, conversion.target_ty.semantic_id()),
    ) else {
        return None;
    };
    let width = |element| {
        super::trapping_int_width(resolve(table, element)).filter(|w| w.integer_range().is_some())
    };
    width(*from)?;
    width(*to)
}

/// The bridge kind code an integer tensor store names for its target element. The store check
/// must observe the declared target width, while [`super::tensor_kind_code`] collapses the small
/// signed widths onto the `i64` cell carrier so reductions can widen every term; those widths
/// therefore travel under their own bridge codes, and the bridge checks the narrow range over
/// the widened backing every other tensor operation uses.
pub(crate) fn tensor_store_kind_code(table: &TypeTable, element: TypeId) -> Option<i64> {
    if let Some(kind) = super::packed_tensor_kind_code(table, element)
        && abi::device::packed_kind_of(kind).is_some()
    {
        return Some(kind);
    }
    match resolve(table, element) {
        // A complex cell is one boxed runner value, not a storable dense element: the
        // checked element/byte stores keep refusing it by name, while the lift and
        // contraction paths read `tensor_kind_code` directly.
        Type::Complex(_) => None,
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8)
        | Type::ModularWord(NumericWidth::I8)
        | Type::SaturatingWord(NumericWidth::I8) => Some(abi::device::TENSOR_KIND_I8),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I16)
        | Type::ModularWord(NumericWidth::I16)
        | Type::SaturatingWord(NumericWidth::I16) => Some(abi::device::TENSOR_KIND_I16),
        _ => super::tensor_kind_code(table, element),
    }
}

/// Whether `source ↦ u64` reads a byte list as one 64-bit unsigned integer: the exact value spans
/// the full unsigned interval, so like a raw-pattern read it needs an exact (`I128`) destination.
pub(crate) fn bytes_u64_read(table: &TypeTable, source: TypeId, target: TypeId) -> bool {
    let source = super::byte_ref::referent(table, source);
    super::is_trapping_u64(resolve(table, target))
        && list_element(table, source).is_some_and(|element| is_byte_scalar(table, element))
}

/// The target interval when `source ↦ target` converts an exact `u64` to a trapping integer: the
/// one consumer of an exact unsigned value that checks its range at run time instead of narrowing
/// it with a trap.
pub(crate) fn u64_to_trapping_int(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<IntKind> {
    match numeric_conversion(table, source, target) {
        Some(Plan {
            source: Num::Int(from),
            target: Num::Int(to),
        }) if from.width == NumericWidth::U64 && to.policy == IntPolicy::Trap => Some(to),
        _ => None,
    }
}

/// An integer or raw-bits element: its width in bits and kind (0 raw bits, 1
/// unsigned, 2 signed). A 64-bit unsigned element is unrepresentable.
fn bits_cell(table: &TypeTable, id: TypeId) -> Option<(u32, i64)> {
    Some(match resolve(table, id) {
        Type::Bits(width) => (width.bits(), 0),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            NumericWidth::U8 => (8, 1),
            NumericWidth::U16 => (16, 1),
            NumericWidth::U32 => (32, 1),
            NumericWidth::I8 => (8, 2),
            NumericWidth::I16 => (16, 2),
            NumericWidth::I32 => (32, 2),
            NumericWidth::I64 => (64, 2),
            _ => return None,
        },
        _ => return None,
    })
}

/// A regrouped element's width in bits and kind: [`bits_cell`]'s kinds, plus a 64-bit unsigned
/// (kind 1, tagged as a `u64` cell) and the IEEE floats (kind 3). Only a target element may be
/// one of these extras: a read of their cells would not give back the byte pattern.
fn bits_target_cell(table: &TypeTable, id: TypeId) -> Option<(u32, i64)> {
    match resolve(table, id) {
        ty if super::is_trapping_u64(ty) => Some((64, 1)),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some((32, 3)),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some((64, 3)),
        _ => bits_cell(table, id),
    }
}

/// A list element's pattern width and kind, including the 64-bit float whose cell already holds
/// its IEEE pattern. A narrower float carries an `f64` value instead, so reading its cell bytes
/// would not give back the element pattern and it stays out of the regroup.
fn source_cell(table: &TypeTable, id: TypeId) -> Option<(u32, i64)> {
    match resolve(table, id) {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some((64, 3)),
        _ => bits_cell(table, id),
    }
}

/// A width change, or a same-width pattern reinterpretation, between element kinds where one
/// side is raw bits.
///
/// A signed integer or IEEE float of the same width keeps the source pattern and only changes
/// how the cell is read, so `list<b8> ↦ list<i8>` and `list<b32> ↦ list<f32>` are the same
/// runtime regroup as a width change. The bits/unsigned retag pair stays with
/// [`Seq::Retag`], which also checks a bounded target's capacity.
fn rewidth(table: &TypeTable, source: TypeId, target_element: TypeId) -> Option<Seq> {
    let (from, from_kind) = source_cell(table, list_element(table, source)?)?;
    let (to, kind) = bits_target_cell(table, target_element)?;
    let same_width_reinterpretation =
        from == to && matches!((from_kind, kind), (0, 2 | 3) | (2 | 3, 0));
    (same_width_reinterpretation || (from != to && (from_kind == 0 || kind == 0)))
        .then_some(Seq::Rewidth { from, to, kind })
}

/// Select a runtime-backed conversion for collection, text, and byte/scalar type pairs.
///
/// IDs and capacity index expressions must belong to `table`. Bounded targets require literal
/// capacities; a non-literal bound yields `None` rather than a guessed allocation or runtime check.
/// Sequence-to-sequence copies require equal element types or a supported raw-bits/unsigned retag;
/// map projections prefer keys when both sides match. `None` means no plan in this subset.
///
/// Plans defer byte-order/radix hints, runtime symbol availability, and dynamic length/content
/// checks to emission or execution. A plan does not prove a particular value converts successfully.
pub(crate) fn sequence_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<Seq> {
    let rep_ok = |id: TypeId| rep_of(table, MirType::semantic(id)).is_ok();
    let target_type = resolve(table, target);
    let literal = |capacity: &radix_types::IndexId| match table.get_index(*capacity) {
        radix_types::IndexExpr::Literal(bound) => Some(*bound),
        _ => None,
    };
    // A checked byte view is decoded off its own record and never through an owned byte list, so
    // its plans lead. View targets stay unplanned: a read-only source-bound window is not a
    // conversion result.
    if super::is_byte_view_ref(table, source) {
        if let Type::Ref(_, inner) = resolve(table, source)
            && let Some(plan) = super::convert_bytes::vector_byte_window(table, *inner, target)
        {
            return Some(plan);
        }
        return match target_type {
            Type::Array(to) if matches!(resolve(table, *to), Type::Bits(BitsWidth::B8)) => {
                Some(Seq::ViewBytes)
            }
            scalar => read_scalar(scalar).map(|plan| match plan {
                Seq::ReadScalar {
                    bytes,
                    signed,
                    float,
                } => Seq::ViewReadScalar {
                    bytes,
                    signed,
                    float,
                },
                Seq::ReadHalf { bf16 } => Seq::ViewReadHalf { bf16 },
                other => other,
            }),
        };
    }
    if let Some(plan) = super::convert_bytes::vector_byte_window(table, source, target) {
        return Some(plan);
    }
    match (resolve(table, source), target_type) {
        (
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::BoundedBytes { .. }
            | Type::Primitive(Primitive::Bytes),
            scalar,
        ) if list_element(table, source).is_some_and(|element| is_byte_scalar(table, element))
            && read_scalar(scalar).is_some() =>
        {
            read_scalar(scalar)
        }
        (Type::SizedNumeric(Primitive::Int, NumericWidth::Inf), Type::Array(to))
            if matches!(resolve(table, *to), Type::Bits(BitsWidth::B8)) =>
        {
            Some(Seq::InfBytes)
        }
        (
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::BoundedBytes { .. }
            | Type::Primitive(Primitive::Bytes),
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf),
        ) if list_element(table, source).is_some_and(|element| is_byte_scalar(table, element)) => {
            Some(Seq::BytesInf)
        }
        // A list of floats bulk-encoded as bytes: each element becomes its own IEEE `bytes`
        // in the hint's byte order, into one unbounded byte list (`list<f32> ↦ list<b8> via
        // le|be`). Integer elements are a bit regroup and keep the rewidth arm below. The
        // guard claims only pairs with a plan, so same-element copies and byte retags keep
        // their later arms.
        (Type::Array(from) | Type::BoundedArray { element: from, .. }, Type::Array(to))
            if matches!(resolve(table, *to), Type::Bits(BitsWidth::B8))
                && encode_scalar(*from, table).is_some() =>
        {
            encode_scalar(*from, table)
        }
        (Type::SizedNumeric(kind, width), Type::BoundedBytes { capacity }) => {
            let seq = match (kind, width) {
                (Primitive::Int, NumericWidth::I8 | NumericWidth::U8) => (1, false),
                (Primitive::Int, NumericWidth::I16 | NumericWidth::U16) => (2, false),
                (Primitive::Int, NumericWidth::I32 | NumericWidth::U32) => (4, false),
                (Primitive::Int, NumericWidth::I64 | NumericWidth::U64) => (8, false),
                (Primitive::Float, NumericWidth::F32) => (4, true),
                (Primitive::Float, NumericWidth::F64) => (8, true),
                _ => {
                    return super::convert_bytes::write_half_scalar(
                        table,
                        resolve(table, source),
                        capacity,
                    );
                }
            };
            (literal(capacity)? == u64::from(seq.0)).then_some(Seq::WriteScalar {
                bytes: seq.0,
                float: seq.1,
            })
        }
        (
            Type::Primitive(Primitive::String) | Type::BoundedString { .. },
            Type::BoundedString { capacity },
        )
        | (
            Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. },
            Type::BoundedAscii { capacity },
        ) => Some(Seq::BoundText {
            capacity: literal(capacity)?,
        }),
        (
            Type::Primitive(Primitive::String) | Type::BoundedString { .. },
            Type::Primitive(Primitive::Ascii),
        ) => Some(Seq::NarrowAscii),
        (source_ty, Type::BoundedAscii { capacity })
            if super::trapping_int_width(source_ty).is_some_and(|w| w != NumericWidth::U64) =>
        {
            Some(Seq::Pack {
                capacity: literal(capacity)?,
            })
        }
        (Type::BoundedString { .. }, Type::Primitive(Primitive::String))
        | (Type::BoundedAscii { .. }, Type::Primitive(Primitive::String | Primitive::Ascii)) => {
            Some(Seq::Release)
        }
        (Type::Array(from) | Type::BoundedArray { element: from, .. }, Type::Set(to))
            if same_type(table, *from, *to) && rep_ok(*to) =>
        {
            Some(Seq::ToSet)
        }
        (
            Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. },
            Type::Array(to),
        ) => match resolve(table, *to) {
            Type::Bits(width) => Some(Seq::Encode(width.bits())),
            _ => None,
        },
        (Type::Array(from), Type::Primitive(Primitive::String)) => match resolve(table, *from) {
            Type::Bits(width) => Some(Seq::Decode(width.bits())),
            _ => None,
        },
        (Type::Array(from), Type::Primitive(Primitive::Ascii)) => match resolve(table, *from) {
            Type::Bits(BitsWidth::B8) => Some(Seq::Decode(1)),
            _ => None,
        },
        (
            Type::Array(from)
            | Type::BoundedArray { element: from, .. }
            | Type::Cursor(from)
            | Type::AsyncCursor(from, _),
            Type::Array(to) | Type::Cursor(to) | Type::AsyncCursor(to, _),
        ) if same_type(table, *from, *to) && rep_ok(*to) => {
            sequence_copy(table, source, target_type)
        }
        (Type::Map(key, value), Type::Array(to)) => {
            if same_type(table, *key, *to) && rep_ok(*to) {
                Some(Seq::MapProject { values: false })
            } else if same_type(table, *value, *to) && rep_ok(*to) {
                Some(Seq::MapProject { values: true })
            } else {
                None
            }
        }
        (
            Type::Array(from)
            | Type::BoundedArray { element: from, .. }
            | Type::RangedArray { element: from, .. },
            Type::RangedArray {
                element: to,
                min,
                max,
            },
        ) if same_type(table, *from, *to) && rep_ok(*to) => Some(Seq::RangedCopy {
            min: *min,
            max: *max,
        }),
        (
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::BoundedBytes { .. },
            Type::Array(_) | Type::BoundedArray { .. } | Type::Queue(_) | Type::Stack(_),
        ) if rewidth(table, source, list_element(table, target)?).is_some() => {
            let plan = rewidth(table, source, list_element(table, target)?)?;
            match (plan, target_type) {
                (Seq::Rewidth { from, to, kind }, Type::BoundedArray { capacity, .. })
                    if from == to
                        && matches!(
                            resolve(table, source),
                            Type::Array(_) | Type::BoundedArray { .. } | Type::BoundedBytes { .. }
                        )
                        && matches!(
                            (source_cell(table, list_element(table, source)?)?.1, kind),
                            (0, 2 | 3) | (2 | 3, 0)
                        ) =>
                {
                    Some(Seq::BoundedReinterpret {
                        width: from,
                        kind,
                        capacity: literal(capacity)?,
                    })
                }
                (_, Type::BoundedArray { .. }) => None,
                (plan, _) => Some(plan),
            }
        }
        (Type::Array(from), Type::Array(to) | Type::BoundedArray { element: to, .. })
            if sequence_copy(table, source, target_type).is_none() && rep_ok(*to) =>
        {
            let source_numeric = match num_of(table, *from)? {
                Num::Int(kind) => kind.policy == IntPolicy::Trap && !kind.ranged,
                Num::Float(NumericWidth::F32 | NumericWidth::F64) => true,
                Num::Inf => matches!(
                    resolve(table, *from),
                    Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
                ),
                _ => false,
            };
            if !source_numeric {
                return None;
            }
            let (width, signed, float) = match num_of(table, *to)? {
                Num::Int(kind) if kind.policy == IntPolicy::Trap && !kind.ranged => {
                    (int_bits(kind.width), signed_width(kind.width), false)
                }
                Num::Inf
                    if matches!(
                        resolve(table, *to),
                        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
                    ) =>
                {
                    (0, true, false)
                }
                Num::Float(NumericWidth::F32) => (32, false, true),
                Num::Float(NumericWidth::F64) => (64, false, true),
                _ => return None,
            };
            let capacity = match target_type {
                Type::BoundedArray { capacity, .. } => Some(literal(capacity)?),
                _ => None,
            };
            Some(Seq::Elements {
                width,
                signed,
                float,
                capacity,
            })
        }
        (
            _,
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::BoundedBytes { .. }
            | Type::Primitive(Primitive::Bytes),
        ) => sequence_copy(table, source, target_type),
        _ => None,
    }
}

/// Plan a same-element copy or same-width bit/unsigned retag, preserving any literal target bound.
///
/// Other element changes and symbolic bounds return `None`. The target type and all nested IDs
/// must be interpreted in `table`; byte-buffer targets reuse the existing raw-byte element type.
fn sequence_copy(table: &TypeTable, source: TypeId, target_type: &Type) -> Option<Seq> {
    let rep_ok = |id: TypeId| rep_of(table, MirType::semantic(id)).is_ok();
    let to = &match target_type {
        Type::Array(to)
        | Type::BoundedArray { element: to, .. }
        | Type::Cursor(to)
        | Type::AsyncCursor(to, _)
        | Type::Queue(to)
        | Type::Stack(to) => *to,
        _ => byte_element(table)?,
    };
    let from = list_element(table, source)?;
    let capacity = match target_type {
        Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity } => {
            match table.get_index(*capacity) {
                radix_types::IndexExpr::Literal(bound) => Some(*bound),
                _ => return None,
            }
        }
        _ => None,
    };
    if same_type(table, from, *to) {
        rep_ok(*to).then_some(Seq::Copy { capacity })
    } else if bits_unsigned_pair(table, from, *to) {
        let rep = rep_of(table, MirType::semantic(*to)).ok()?;
        let tag = match rep {
            Rep::Int => abi::TAG_INT,
            Rep::Bits(width) => abi::bits_tag(width),
            _ => return None,
        };
        Some(Seq::Retag { tag, capacity })
    } else if bounded_ints_as_bits(table, source, from, *to) || int_cells_widen(table, from, *to) {
        rep_ok(*to).then_some(Seq::Copy { capacity })
    } else {
        None
    }
}

pub(super) use super::conversion_payload::Failure;

/// Select the decoding failure identity.
fn decode_failure(mode: u32) -> Failure {
    match mode {
        8 => Failure::conversion("Failed", "list<b8>", "text"),
        1 => Failure::conversion("Failed", "list<b8>", "ascii"),
        _ => Failure::conversion("Failed", "bits list", "textus"),
    }
}

/// The shared `lista ↦ tensor` conversion failure identity, used by both the flat
/// import and the packed word import.
const LIST_TO_TENSOR_FAILURE: Failure = Failure::conversion("Failed", "lista", "tensor");

/// Context shared by field recursion while decoding one open-data record.
#[derive(Clone, Copy)]
struct StructDecodeContext<'a> {
    json_origin: bool,
    defaults: &'a [radix_mir::MirStructFieldDefaults],
    depth: usize,
}

/// A generated payload, optional `(failed flag, message source)`, and payload representation.
///
/// `None` means no failure check is needed. A present flag can be false at execution time, and the
/// payload must remain defined even when it is true so selection/recovery never uses poison.
pub(super) type SequenceValue = (Value, Option<(Value, Failure)>, Rep);

/// Select a strict dynamic scalar decoder for an array or text-keyed map target.
pub(crate) fn dynamic_collection_kind(table: &TypeTable, target: TypeId) -> Option<i64> {
    let element = match resolve(table, target) {
        Type::Array(element) | Type::BoundedArray { element, .. } => *element,
        Type::Map(key, value)
            if matches!(
                resolve(table, *key),
                Type::Primitive(Primitive::String | Primitive::Ascii)
            ) =>
        {
            *value
        }
        _ => return None,
    };
    Some(match resolve(table, element) {
        ty if super::is_trapping_i64(ty) => 0,
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => 1,
        Type::Primitive(Primitive::Bool) => 2,
        Type::Primitive(Primitive::String | Primitive::Ascii) => 3,
        _ => return None,
    })
}

/// An explicit conversion between dynamic-valued collections and scalar-valued collections.
pub(crate) fn dynamic_collection_conversion(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<i64> {
    let dynamic_source = match (resolve(table, source), resolve(table, target)) {
        (Type::Array(from) | Type::BoundedArray { element: from, .. }, Type::Array(_))
        | (
            Type::Array(from) | Type::BoundedArray { element: from, .. },
            Type::BoundedArray { .. },
        ) => {
            matches!(resolve(table, *from), Type::Primitive(Primitive::Value))
        }
        (Type::Map(source_key, from), Type::Map(target_key, _)) => {
            matches!(resolve(table, *from), Type::Primitive(Primitive::Value))
                && matches!(
                    resolve(table, *source_key),
                    Type::Primitive(Primitive::String | Primitive::Ascii)
                )
                && matches!(
                    resolve(table, *target_key),
                    Type::Primitive(Primitive::String | Primitive::Ascii)
                )
        }
        _ => false,
    };
    dynamic_source
        .then(|| dynamic_collection_kind(table, target))
        .flatten()
}

impl FunctionLower<'_, '_> {
    /// Unwrap an optional scalar, convert its payload, and treat absence as conversion failure.
    /// Open-data optionals use the dynamic box itself as their nullable carrier, so they must not
    /// be unwrapped as an additional `Present` layer.
    pub(super) fn optional_numeric_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        boxed: Value,
        plan: Plan,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let inner = self
            .state
            .input
            .types
            .nullable_inner(conversion.source_ty.semantic_id())
            .ok_or_else(|| Decline::new("optional conversion source"))?;
        let dynamic = matches!(
            resolve(self.state.input.types, inner),
            Type::Primitive(Primitive::Json | Primitive::Value)
        );
        let payload = if dynamic {
            boxed
        } else {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let bits = self
                .call_runtime(&abi::OPT_BITS_OR, &[boxed, zero])?
                .ok_or_else(|| Decline::new("optional conversion payload"))?;
            let source_rep = rep_of(self.state.input.types, MirType::semantic(inner))?;
            self.element_value(bits, source_rep)
        };
        let wide = self.int_carriers.is_wide_slot(Self::base_slot(destination));
        let (converted, numeric_failure) = self.numeric_value(plan, conversion, payload, wide)?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let absent = self.builder.ins().icmp(IntCC::Equal, boxed, zero);
        let (failed, failure) = match numeric_failure {
            Some((numeric_failed, failure)) => {
                (self.builder.ins().bor(absent, numeric_failed), failure)
            }
            None => (
                absent,
                Failure::Site {
                    message: trap_text::OPTIONAL_NUMERIC_CONVERSION_FAILED,
                    variant: "Failed",
                    from: "optional",
                    to: label::INT,
                },
            ),
        };
        let want = match plan.target.bare_float() {
            Num::Int(_) => Rep::Int,
            Num::Float(_) => Rep::Float,
            Num::Dec(_) => Rep::Dec,
            Num::Inf => Rep::Inf,
            Num::Bool => Rep::Bool,
            Num::Text if plan.source == Num::Dyn => Rep::Text,
            Num::Bits(width) => Rep::Bits(width),
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "optional_numeric_conversion_target",
                    "optional numeric conversion target"
                ));
            }
        };
        let converted =
            self.finish_conversion(converted, Some((failed, failure)), recovery, want, region)?;
        let (variable, _) = self.place_slot(destination)?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Emit an admitted scalar plan and define `variable` with its result or selected recovery.
    ///
    /// `value` must use the plan's source representation; the destination variable must already
    /// have the target's CLIF type. Recovery operands use this function's slot/value tables.
    /// Truthiness conversions with an eager default use it for false even without a failure flag.
    /// Lazy regions require a failure flag; a falsy successful result does not enter them.
    ///
    /// # Errors
    ///
    /// Unsupported cases, representation coercions, runtime imports, or failure-channel emission
    /// return `Decline`. A generated failure takes recovery, returns a text error, or traps.
    pub(super) fn numeric_convert(
        &mut self,
        plan: Plan,
        conversion: &MirConversion,
        value: Value,
        variable: Variable,
        wide: bool,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        // A region produces its fallback only on failure; reading its temp here would use the
        // initial slot value and lose the fallback's effects. Only an eager operand is read now.
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => {
                let (default, rep) = self.scalar(operand)?;
                Some((
                    if wide && rep == Rep::Int {
                        self.widen(default)
                    } else {
                        default
                    },
                    rep,
                ))
            }
            _ => None,
        };
        let (converted, failed) = self.numeric_value(plan, conversion, value, wide)?;
        let want = match plan.target {
            Num::Int(_) => Rep::Int,
            Num::WideInt(_, width) => Rep::WideInt(width),
            Num::Float(_) | Num::PolicyFloat(..) | Num::RangedFloat(..) => Rep::Float,
            Num::Bool => Rep::Bool,
            Num::Bits(width) => Rep::Bits(width),
            Num::ScalarText { .. } => Rep::Text,
            Num::Regex => Rep::Regex,
            Num::Dec(_) => Rep::Dec,
            Num::Dyn => Rep::Opt,
            Num::Inf => Rep::Inf,
            Num::Ins(_) => Rep::Ins,
            Num::Nil => return Err(Decline::new("conversion to the absent value")),
            Num::Text if matches!(plan.source, Num::Dyn | Num::Inf) => Rep::Text,
            Num::Text => {
                return Err(crate::lower::decline_not_yet!(
                    "text_conversion_target",
                    "text conversion target"
                ));
            }
        };
        let converted = if matches!(plan.target, Num::RangedFloat(..)) {
            self.finish_ranged_float_conversion(plan.target, converted, failed, recovery, region)?
        } else {
            match (failed, recovery) {
                (None, Some((default, rep)))
                    if plan.target == Num::Bool && plan.source != Num::Bool =>
                {
                    // `⊥` on a truthiness conversion supplies the default for a falsy source.
                    let default = self.coerce(default, rep, Rep::Bool)?;
                    let truthy = self.builder.ins().iconst(types::I8, 1);
                    self.builder.ins().select(converted, truthy, default)
                }
                (failed, recovery) => {
                    self.finish_conversion(converted, failed, recovery, want, region)?
                }
            }
        };
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// The integer operand of an explicit conversion, in the carrier its target reads. A wrapping
    /// target takes the low 64 bits of an exact wide value, as its store would; the unbounded
    /// integer takes the exact value; every other target narrows to `i64` with an overflow trap.
    pub(super) fn conversion_source_int(
        &mut self,
        conversion: &MirConversion,
        value: Value,
    ) -> Lowered<Value> {
        let table = self.state.input.types;
        if matches!(
            resolve(table, conversion.source_ty.semantic_id()),
            Type::ModularWord(NumericWidth::U64)
        ) && matches!(
            resolve(table, conversion.target_ty.semantic_id()),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        ) {
            return Ok(value);
        }
        if matches!(
            resolve(table, conversion.target_ty.semantic_id()),
            Type::BoundedBytes { .. }
        ) && super::is_trapping_u64(resolve(table, conversion.source_ty.semantic_id()))
        {
            return Ok(self.builder.ins().ireduce(types::I64, value));
        }
        if !self.is_wide(value) {
            return Ok(value);
        }
        // A wide integer's low 64 bits are the b64 pattern. Preserve those bits without a
        // checked signed narrowing, which would fail for values above i64::MAX.
        if matches!(
            numeric_conversion(
                self.state.input.types,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            ),
            Some(Plan {
                target: Num::Bits(_),
                ..
            })
        ) {
            return Ok(self.builder.ins().ireduce(types::I64, value));
        }
        match numeric_conversion(
            table,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        ) {
            Some(Plan {
                target: Num::Int(to),
                ..
            }) if to.policy == IntPolicy::Wrap => Ok(self.builder.ins().ireduce(types::I64, value)),
            // Clamp before narrowing: an exact u64 may exceed i64::MAX, but that is a
            // perfectly valid input to a saturating word conversion. Full-range u64 targets
            // cannot use this signed carrier; ranged u64 targets have representable bounds.
            Some(Plan {
                source: Num::Int(from),
                target: Num::Int(to),
            }) if from.policy == IntPolicy::Trap
                && from.width == NumericWidth::U64
                && !from.ranged
                && to.policy == IntPolicy::Saturate
                && (to.width != NumericWidth::U64 || to.ranged) =>
            {
                let low = self.wide_const(i128::from(to.low));
                let high = self.wide_const(i128::from(to.high));
                let clamped = self.clamp_signed(value, low, high);
                Ok(self.builder.ins().ireduce(types::I64, clamped))
            }
            Some(Plan {
                target: Num::Inf, ..
            }) => Ok(value),
            // An exact `u64` above 2^63 converts to a float as an unsigned pattern: keep the low
            // 64 bits and let `convert_int_float` read them unsigned, rather than trapping.
            Some(Plan {
                source: Num::Int(from),
                target,
            }) if from.width == NumericWidth::U64
                && matches!(target.bare_float(), Num::Float(_)) =>
            {
                Ok(self.builder.ins().ireduce(types::I64, value))
            }
            _ => self.narrow(value),
        }
    }

    /// Resolve a temporary recovery operand to a lazy fallback block, when one was discovered.
    ///
    /// `None` means absent recovery, a non-temp recovery, or no mapped CLIF entry; the caller then
    /// treats an existing recovery operand as a value. `lower.rs` builds the block map and records
    /// recovery temps while recognizing reachable MIR conversion branches. Temp/block identities
    /// are local to this function; they are not resolved in any other function's maps.
    pub(super) fn recovery_region(
        &self,
        conversion: &MirConversion,
    ) -> Option<cranelift_codegen::ir::Block> {
        let Some(MirOperand::Temp(id)) = &conversion.recovery else {
            return None;
        };
        self.cfg.recovery_block(*id)
    }

    /// Route an optional failure through a lazy region, eager default selection, or `raise`.
    ///
    /// A lazy region has priority and must store the conversion destination along its own path;
    /// the returned value is for the success continuation only. An eager default is coerced to
    /// `want`. With no failure check, neither recovery form changes the payload. The returned CLIF
    /// value belongs to the current success continuation, which may be a newly made block.
    ///
    /// # Errors
    ///
    /// Coercion and failure emission may return `Decline`; a generated conversion failure is not
    /// itself a compiler error.
    ///
    /// # Panics
    ///
    /// Panics if failure emission needs runtime calls before setup installs the arena.
    pub(super) fn finish_conversion(
        &mut self,
        converted: Value,
        failed: Option<(Value, Failure)>,
        recovery: Option<(Value, Rep)>,
        want: Rep,
        region: Option<cranelift_codegen::ir::Block>,
    ) -> Lowered<Value> {
        if let (Some(region), Some((failed, _))) = (region, &failed) {
            // The fallback runs as its own blocks and stores the destination.
            let next = self.builder.create_block();
            self.builder.ins().brif(*failed, region, &[], next, &[]);
            self.builder.switch_to_block(next);
            return Ok(converted);
        }
        Ok(match (failed, recovery) {
            (Some((failed, _)), Some((default, rep))) => {
                let default = self.coerce(default, rep, want)?;
                self.builder.ins().select(failed, default, converted)
            }
            (Some((failed, failure)), None) => {
                self.raise(failed, failure)?;
                converted
            }
            (None, _) => converted,
        })
    }

    /// Emit a sequence/text/byte plan, defining the target-typed variable after failure handling.
    ///
    /// `value` must match the plan's source carrier. Runtime calls produce the planned target rep;
    /// capacity, malformed input, or sentinel failures use the conversion's recovery/error route.
    /// Copies and retags create runtime lists before testing the original list's length; their
    /// runtime allocation is not undone when recovery is selected. `Release` reuses a text handle.
    /// `rep` is the operand's carrier, which the byte-view plans require to be the view record.
    ///
    /// # Errors
    ///
    /// Missing hints, unsupported capacities/coercions, or runtime-result failures return
    /// `Decline`.
    pub(super) fn sequence_convert(
        &mut self,
        plan: Seq,
        conversion: &MirConversion,
        value: Value,
        variable: Variable,
        rep: Rep,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let (converted, failed, want) = match plan {
            Seq::ToSet => (
                self.call_runtime(&abi::LIST_TO_SET, &[value])?
                    .ok_or_else(|| Decline::new("set result"))?,
                None,
                Rep::Set,
            ),
            Seq::MapProject { values } => {
                let symbol = if values {
                    &abi::MAP_VALUES
                } else {
                    &abi::MAP_KEYS
                };
                (
                    self.call_runtime(symbol, &[value])?
                        .ok_or_else(|| Decline::new("projection result"))?,
                    None,
                    Rep::List,
                )
            }
            Seq::Retag { tag, capacity } => {
                let target_rep = rep_of(self.state.input.types, conversion.target_ty)?;
                let tag = self.builder.ins().iconst(types::I32, tag);
                let (retagged, out_rep) = match (rep, target_rep) {
                    (Rep::PackedBytes, Rep::PackedBytes) => (
                        self.call_runtime(&abi::PACKED_BYTE_LIST_CLONE, &[value])?
                            .ok_or_else(|| Decline::new("packed byte list clone result"))?,
                        Rep::PackedBytes,
                    ),
                    (Rep::PackedBytes, Rep::List) => {
                        let expanded = self
                            .call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[value])?
                            .ok_or_else(|| Decline::new("packed byte list expansion"))?;
                        (
                            self.call_runtime(&abi::LIST_RETAG, &[expanded, tag])?
                                .ok_or_else(|| Decline::new("retag result"))?,
                            Rep::List,
                        )
                    }
                    (Rep::List, Rep::PackedBytes) => (
                        self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[value])?
                            .ok_or_else(|| Decline::new("packed byte list compact result"))?,
                        Rep::PackedBytes,
                    ),
                    _ => (
                        self.call_runtime(&abi::LIST_RETAG, &[value, tag])?
                            .ok_or_else(|| Decline::new("retag result"))?,
                        Rep::List,
                    ),
                };
                let bound_failure = Failure::Site {
                    message: trap_text::LIST_TO_BOUNDED_FAILED,
                    variant: "Failed",
                    from: label::LIST,
                    to: label::LIST,
                };
                let failed = if rep == Rep::PackedBytes {
                    self.over_packed_capacity(value, capacity, bound_failure)?
                } else {
                    self.over_capacity(value, capacity, bound_failure)?
                };
                (retagged, failed, out_rep)
            }
            Seq::Encode(8) => (
                self.call_runtime(&abi::TEXT_ENCODE_PACKED, &[value])?
                    .ok_or_else(|| Decline::new("encode result"))?,
                None,
                Rep::PackedBytes,
            ),
            Seq::Encode(width) => {
                let width = self.builder.ins().iconst(types::I32, i64::from(width));
                (
                    self.call_runtime(&abi::TEXT_ENCODE, &[value, width])?
                        .ok_or_else(|| Decline::new("encode result"))?,
                    None,
                    Rep::List,
                )
            }
            Seq::Decode(mode) => {
                let failure = decode_failure(mode);
                let mode = self.builder.ins().iconst(types::I32, i64::from(mode));
                let decode_sym = if rep == Rep::PackedBytes {
                    &abi::PACKED_BYTE_LIST_DECODE
                } else {
                    &abi::LIST_DECODE
                };
                let decoded = self
                    .call_runtime(decode_sym, &[value, mode])?
                    .ok_or_else(|| Decline::new("decode result"))?;
                let zero = self.builder.ins().iconst(types::I64, 0);
                let failed = self.builder.ins().icmp(IntCC::Equal, decoded, zero);
                (decoded, Some((failed, failure)), Rep::Text)
            }
            Seq::Elements {
                width,
                signed,
                float,
                capacity,
            } => {
                let target_rep = rep_of(self.state.input.types, conversion.target_ty)?;
                let is_inf = width == 0;
                let source_list = if rep == Rep::PackedBytes {
                    self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[value])?
                        .ok_or_else(|| Decline::new("packed byte list expansion"))?
                } else {
                    value
                };
                let width = self.builder.ins().iconst(types::I32, i64::from(width));
                let result = if is_inf {
                    self.call_runtime(&abi::LIST_CONVERT_INF, &[source_list])?
                } else if float {
                    self.call_runtime(&abi::LIST_CONVERT_FLOAT, &[source_list, width])?
                } else {
                    let signed = self.builder.ins().iconst(types::I32, i64::from(signed));
                    self.call_runtime(&abi::LIST_CONVERT_INTEGER, &[source_list, width, signed])?
                }
                .ok_or_else(|| Decline::new("numeric list result"))?;
                let zero = self.builder.ins().iconst(types::I64, 0);
                let mut failed = self.builder.ins().icmp(IntCC::Equal, result, zero);
                let bound_failure = Failure::Site {
                    message: trap_text::LIST_TO_BOUNDED_FAILED,
                    variant: "Failed",
                    from: label::LIST,
                    to: label::LIST,
                };
                let over = if rep == Rep::PackedBytes {
                    self.over_packed_capacity(value, capacity, bound_failure)?
                } else {
                    self.over_capacity(value, capacity, bound_failure)?
                };
                if let Some((over, _)) = over {
                    failed = self.builder.ins().bor(failed, over);
                }
                let (result, out_rep) = if target_rep == Rep::PackedBytes {
                    let good = self.builder.create_block();
                    let bad = self.builder.create_block();
                    let done = self.builder.create_block();
                    self.builder.append_block_param(done, types::I64);
                    self.builder.ins().brif(failed, bad, &[], good, &[]);
                    self.builder.switch_to_block(good);
                    let packed = self
                        .call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[result])?
                        .ok_or_else(|| Decline::new("packed numeric list result"))?;
                    self.builder
                        .ins()
                        .jump(done, &[cranelift_codegen::ir::BlockArg::Value(packed)]);
                    self.builder.switch_to_block(bad);
                    self.builder
                        .ins()
                        .jump(done, &[cranelift_codegen::ir::BlockArg::Value(zero)]);
                    self.builder.switch_to_block(done);
                    (self.builder.block_params(done)[0], Rep::PackedBytes)
                } else {
                    (result, Rep::List)
                };
                let failure = if capacity.is_some() {
                    Failure::Site {
                        message: trap_text::LIST_TO_BOUNDED_FAILED,
                        variant: "Failed",
                        from: label::LIST,
                        to: label::LIST,
                    }
                } else {
                    Failure::conversion("Failed", "valor", "lista")
                };
                (result, Some((failed, failure)), out_rep)
            }
            Seq::Rewidth { from, to, kind } => {
                self.sequence_rewidth(conversion, value, rep, from, to, kind)?
            }
            Seq::BoundedReinterpret {
                width,
                kind,
                capacity,
            } => {
                let (result, failure, out_rep) =
                    self.sequence_rewidth(conversion, value, rep, width, width, kind)?;
                let bound_failure = Failure::Site {
                    message: trap_text::LIST_TO_BOUNDED_FAILED,
                    variant: "Failed",
                    from: label::LIST,
                    to: label::LIST,
                };
                let (over, _) = if rep == Rep::PackedBytes {
                    self.over_packed_capacity(value, Some(capacity), bound_failure)?
                } else {
                    self.over_capacity(value, Some(capacity), bound_failure)?
                }
                .ok_or_else(|| Decline::new("capacity"))?;
                let (invalid, _) = failure.ok_or_else(|| Decline::new("regroup failure"))?;
                let failed = self.builder.ins().bor(over, invalid);
                (
                    result,
                    Some((
                        failed,
                        Failure::Site {
                            message: trap_text::LIST_TO_BOUNDED_FAILED,
                            variant: "Failed",
                            from: label::LIST,
                            to: label::LIST,
                        },
                    )),
                    out_rep,
                )
            }
            Seq::ReadScalar {
                bytes,
                signed,
                float,
            } => self.sequence_read_scalar(conversion, value, rep, bytes, signed, float)?,
            Seq::ViewReadScalar {
                bytes,
                signed,
                float,
            } => {
                if rep != Rep::ByteView {
                    return Err(Decline::new("byte view read source"));
                }
                self.sequence_view_read_scalar(conversion, value, bytes, signed, float)?
            }
            Seq::ViewBytes => {
                if rep != Rep::ByteView {
                    return Err(Decline::new("byte view copy source"));
                }
                let size = self.static_byte_view_size(conversion, "byte view copy")?;
                let copied = self
                    .call_runtime(&abi::BYTE_VIEW_PACKED_BYTES, &[value, size])?
                    .ok_or_else(|| Decline::new("byte view copy result"))?;
                (copied, None, Rep::PackedBytes)
            }
            Seq::WriteScalar { bytes, float } => {
                self.sequence_write_scalar(conversion, value, bytes, float)?
            }
            plan @ (Seq::ReadHalf { .. }
            | Seq::ViewReadHalf { .. }
            | Seq::WriteHalf { .. }
            | Seq::DecodeVector { .. }
            | Seq::EncodeVector { .. }) => {
                self.emit_half_or_vector_seq(conversion, value, rep, plan)?
            }
            Seq::EncodeBytes {
                bytes,
                signed,
                float,
            } => {
                let big = self.byte_order_flag(conversion, "list encode without a byte order")?;
                let flags = big | if signed { 2 } else { 0 } | if float { 4 } else { 0 };
                let width = self.builder.ins().iconst(types::I32, i64::from(bytes));
                let flags = self.builder.ins().iconst(types::I32, flags);
                let encoded = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_ENCODE_BYTES, &[value, width, flags])?
                    .ok_or_else(|| Decline::new("list encode result"))?;
                (encoded, None, Rep::PackedBytes)
            }
            Seq::InfBytes => {
                let big = self.byte_order_flag(conversion, "inf encode without a byte order")?;
                let big = self.builder.ins().iconst(types::I32, big);
                let bytes = self
                    .call_runtime(&abi::INF_TO_PACKED_BYTES, &[value, big])?
                    .ok_or_else(|| Decline::new("inf byte write result"))?;
                (bytes, None, Rep::PackedBytes)
            }
            Seq::BytesInf => {
                let big = self.byte_order_flag(conversion, "inf read without a byte order")?;
                let big = self.builder.ins().iconst(types::I32, big);
                let sym = if rep == Rep::PackedBytes {
                    &abi::INF_FROM_PACKED_BYTES
                } else {
                    &abi::INF_FROM_BYTES
                };
                let integer = self
                    .call_runtime(sym, &[value, big])?
                    .ok_or_else(|| Decline::new("inf byte read result"))?;
                (integer, None, Rep::Inf)
            }
            Seq::Release => (value, None, Rep::Text),
            Seq::NarrowAscii => {
                let narrowed = self
                    .call_runtime(&abi::TEXT_ASCII, &[value])?
                    .ok_or_else(|| Decline::new("text ascii result"))?;
                let zero = self.builder.ins().iconst(types::I64, 0);
                let failed = self.builder.ins().icmp(IntCC::Equal, narrowed, zero);
                (
                    narrowed,
                    Some((failed, Failure::conversion("Failed", "textus", "ascii"))),
                    Rep::Text,
                )
            }
            Seq::BoundText { capacity } => self.sequence_bound_text(conversion, value, capacity)?,
            Seq::Pack { capacity } => self.sequence_pack(conversion, value, capacity)?,
            Seq::Copy { capacity } => {
                let target_rep = rep_of(self.state.input.types, conversion.target_ty)?;
                let start = self.builder.ins().iconst(types::I64, 0);
                let end = self.builder.ins().iconst(types::I64, i64::MAX);
                let (copied, out_rep) = match (rep, target_rep) {
                    (Rep::PackedBytes, Rep::PackedBytes) => (
                        self.call_runtime(&abi::PACKED_BYTE_LIST_SLICE, &[value, start, end])?
                            .ok_or_else(|| Decline::new("copy result"))?,
                        Rep::PackedBytes,
                    ),
                    (Rep::List, Rep::PackedBytes) => (
                        self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[value])?
                            .ok_or_else(|| Decline::new("packed byte list compact result"))?,
                        Rep::PackedBytes,
                    ),
                    (Rep::PackedBytes, Rep::List) => (
                        self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[value])?
                            .ok_or_else(|| Decline::new("packed byte list expand result"))?,
                        Rep::List,
                    ),
                    _ => (
                        self.call_runtime(&abi::LIST_SLICE, &[value, start, end])?
                            .ok_or_else(|| Decline::new("copy result"))?,
                        Rep::List,
                    ),
                };
                let bounded_bytes_failure = matches!(
                    resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                    Type::BoundedBytes { .. }
                ) && matches!(
                    resolve(
                        self.state.input.types,
                        conversion.source_ty.semantic_id()
                    ),
                    Type::Array(element) | Type::BoundedArray { element, .. }
                        if matches!(
                            resolve(self.state.input.types, *element),
                            Type::Bits(BitsWidth::B8)
                        )
                );
                let failure = if bounded_bytes_failure {
                    Failure::Site {
                        message: trap_text::BYTES_TO_BOUNDED_FAILED,
                        variant: "Failed",
                        from: "bytes",
                        to: "bounded bytes",
                    }
                } else {
                    Failure::Site {
                        message: trap_text::LIST_TO_BOUNDED_FAILED,
                        variant: "Failed",
                        from: label::LIST,
                        to: label::LIST,
                    }
                };
                let failed = if rep == Rep::PackedBytes {
                    self.over_packed_capacity(value, capacity, failure)?
                } else {
                    self.over_capacity(value, capacity, failure)?
                };
                (copied, failed, out_rep)
            }
            Seq::RangedCopy { min, max } => {
                let target_rep = rep_of(self.state.input.types, conversion.target_ty)?;
                let start = self.builder.ins().iconst(types::I64, 0);
                let end = self.builder.ins().iconst(types::I64, i64::MAX);
                let (copied, out_rep) = match (rep, target_rep) {
                    (Rep::PackedBytes, Rep::PackedBytes) => (
                        self.call_runtime(&abi::PACKED_BYTE_LIST_SLICE, &[value, start, end])?
                            .ok_or_else(|| Decline::new("copy result"))?,
                        Rep::PackedBytes,
                    ),
                    (Rep::List, Rep::PackedBytes) => (
                        self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[value])?
                            .ok_or_else(|| Decline::new("packed byte list compact result"))?,
                        Rep::PackedBytes,
                    ),
                    (Rep::PackedBytes, Rep::List) => (
                        self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[value])?
                            .ok_or_else(|| Decline::new("packed byte list expand result"))?,
                        Rep::List,
                    ),
                    _ => (
                        self.call_runtime(&abi::LIST_SLICE, &[value, start, end])?
                            .ok_or_else(|| Decline::new("copy result"))?,
                        Rep::List,
                    ),
                };
                let failed = if rep == Rep::PackedBytes {
                    self.outside_ranged_packed_length(value, min, max)?
                } else {
                    self.outside_ranged_length(value, min, max)?
                };
                (copied, failed, out_rep)
            }
        };
        let converted = self.finish_conversion(converted, failed, recovery, want, region)?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Encode a tensor's row-major cells directly as a byte list.
    pub(super) fn tensor_bytes_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
        plan: TensorBytes,
    ) -> Lowered<()> {
        let (tensor, rep) = self.scalar(argument)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor byte source"));
        }
        let complex = matches!(plan, TensorBytes::Complex { .. });
        let bytes = match plan {
            TensorBytes::Complex { element, format } => {
                let list = self.element_tensor_list(tensor, element)?;
                let big = self
                    .byte_order_flag(conversion, "tensor byte conversion without a byte order")?;
                let big = self.builder.ins().iconst(types::I32, big);
                let format = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(format));
                self.call_runtime(&abi::COMPLEX_LIST_TO_PACKED_BYTES, &[list, format, big])?
            }
            TensorBytes::Packed { .. } => {
                let big = self
                    .byte_order_flag(conversion, "tensor byte conversion without a byte order")?;
                let big = self.builder.ins().iconst(types::I32, big);
                let raw = self
                    .call_runtime(&abi::device::PACKED_TENSOR_TO_BYTES, &[tensor, big])?
                    .ok_or_else(|| Decline::new("tensor byte encoding result"))?;
                self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[raw])?
            }
            TensorBytes::Dense {
                element,
                bytes,
                float,
                wide,
            } => {
                let raw = self
                    .dense_tensor_bytes_call(conversion, tensor, element, bytes, float, wide)?
                    .ok_or_else(|| Decline::new("tensor byte encoding result"))?;
                self.call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[raw])?
            }
        }
        .ok_or_else(|| Decline::new("tensor byte encoding result"))?;
        if complex {
            let region = self.recovery_region(conversion);
            let recovery = match (&conversion.recovery, region) {
                (Some(operand), None) => Some(self.scalar(operand)?),
                _ => None,
            };
            let failure =
                self.complex_target_bound_failure(bytes, conversion.target_ty.semantic_id())?;
            let result =
                self.finish_conversion(bytes, failure, recovery, Rep::PackedBytes, region)?;
            self.define_result(destination, Some(result), Rep::PackedBytes)
        } else {
            self.define_result(destination, Some(bytes), Rep::PackedBytes)
        }
    }

    /// Encode a packed tensor's row-padded words as a fresh `lista<b32>`.
    ///
    /// The export has no failure mode and no byte-order hint: the bridge takes the
    /// words at the handle's snapshot shape, exactly as the interpreter's word
    /// export does.
    ///
    /// # Errors
    ///
    /// A non-tensor operand or a missing runtime result declines.
    pub(super) fn tensor_words_convert(
        &mut self,
        destination: &MirPlace,
        argument: &MirOperand,
    ) -> Lowered<()> {
        let (tensor, rep) = self.scalar(argument)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor word source"));
        }
        let words = self
            .call_runtime(&abi::device::PACKED_TENSOR_TO_WORDS, &[tensor])?
            .ok_or_else(|| Decline::new("tensor word encoding result"))?;
        self.define_result(destination, Some(words), Rep::List)
    }

    /// Build a packed tensor from a `lista<b32>` word image, routing a wrong word
    /// count as conversion failure.
    ///
    /// The target's literal dimensions (a plan invariant) give the extents; the
    /// bridge returns the zero handle when the word count is not the shape's padded
    /// layout, which follows the conversion's recovery or error route with the
    /// interpreter's own `lista ↦ tensor` failure identity.
    ///
    /// # Errors
    ///
    /// A non-list operand or a runtime result mismatch declines.
    pub(super) fn words_to_tensor_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        plan: (u8, bool),
        argument: &MirOperand,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let (words, rep) = self.scalar(argument)?;
        if rep != Rep::List {
            return Err(Decline::new("tensor from words source"));
        }
        let extents = self.tensor_extents(conversion.target_ty, None, "tensor from words")?;
        let (bits, signed) = plan;
        let bits = self.builder.ins().iconst(types::I64, i64::from(bits));
        let signed = self.builder.ins().iconst(types::I32, i64::from(signed));
        let handle = self
            .call_runtime(
                &abi::device::PACKED_TENSOR_FROM_WORDS,
                &[words, extents, bits, signed],
            )?
            .ok_or_else(|| Decline::new("tensor from words result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, handle, zero);
        let converted = self.finish_conversion(
            handle,
            Some((failed, LIST_TO_TENSOR_FAILURE)),
            recovery,
            Rep::Tensor,
            region,
        )?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tensor {
            return Err(Decline::new("result representation mismatch"));
        }
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Decode a byte list into a bridge tensor, routing a wrong byte count as conversion failure.
    ///
    /// The target's literal dimensions win over the evaluated shape operand, exactly as in the
    /// interpreter; a dimension that is not literal needs the operand. Wide elements need a
    /// byte-order hint. The bridge returns a zero handle for a length mismatch, which follows the
    /// conversion's recovery or error route; a malformed shape ends the run there.
    ///
    /// # Errors
    ///
    /// A missing hint or shape operand, a non-list operand, or a runtime result mismatch declines.
    pub(super) fn bytes_to_tensor_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        plan: BytesTensor,
        argument: &MirOperand,
        shape: Option<&MirOperand>,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let (bytes, rep) = self.scalar(argument)?;
        if !matches!(rep, Rep::PackedBytes | Rep::List) {
            return Err(Decline::new("tensor from bytes source"));
        }
        let big = match plan {
            BytesTensor::Dense { wide: true, .. }
            | BytesTensor::Packed { .. }
            | BytesTensor::Complex { .. } => {
                self.byte_order_flag(conversion, "tensor from bytes without a byte order")?
            }
            BytesTensor::Dense { wide: false, .. } => 0,
            BytesTensor::Record { .. } => {
                let order =
                    self.byte_order_flag(conversion, "record tensor from bytes needs Le")?;
                if order != 0 {
                    return Err(Decline::new("record tensor from bytes needs Le"));
                }
                0
            }
        };
        let extents = self.tensor_extents(conversion.target_ty, shape, "tensor from bytes")?;
        let handle = match plan {
            BytesTensor::Complex { kind, format } => {
                let format = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(format));
                let big = self.builder.ins().iconst(types::I32, big);
                let sym = if rep == Rep::PackedBytes {
                    &abi::COMPLEX_LIST_FROM_PACKED_BYTES
                } else {
                    &abi::COMPLEX_LIST_FROM_BYTES
                };
                let list = self
                    .call_runtime(sym, &[bytes, format, big])?
                    .ok_or_else(|| Decline::new("complex tensor byte decoding result"))?;
                let zero = self.builder.ins().iconst(types::I64, 0);
                let failed = self.builder.ins().icmp(IntCC::Equal, list, zero);
                let bad = self.builder.create_block();
                let good = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.append_block_param(done, types::I64);
                self.builder.ins().brif(failed, bad, &[], good, &[]);
                self.builder.switch_to_block(bad);
                self.builder.ins().jump(done, &[zero.into()]);
                self.builder.switch_to_block(good);
                let kind = self.builder.ins().iconst(types::I64, kind);
                let zero_tag = self.builder.ins().iconst(types::I32, 0);
                let exact = self.builder.ins().iconst(types::I32, 0);
                let tensor = self
                    .call_runtime(
                        &abi::device::TENSOR_FROM_FLAT,
                        &[list, extents, kind, zero_tag, zero, exact],
                    )?
                    .ok_or_else(|| Decline::new("complex tensor from decoded list"))?;
                self.builder.ins().jump(done, &[tensor.into()]);
                self.builder.switch_to_block(done);
                Some(self.builder.block_params(done)[0])
            }
            BytesTensor::Dense { kind, .. } => {
                let bytes = if rep == Rep::PackedBytes {
                    self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[bytes])?
                        .ok_or_else(|| Decline::new("packed byte list expansion"))?
                } else {
                    bytes
                };
                let kind = self.builder.ins().iconst(types::I64, kind);
                let flags = self.builder.ins().iconst(types::I32, big);
                self.call_runtime(
                    &abi::device::TENSOR_FROM_BYTES,
                    &[bytes, extents, kind, flags],
                )?
            }
            BytesTensor::Packed { bits, signed } => {
                let bytes = if rep == Rep::PackedBytes {
                    self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[bytes])?
                        .ok_or_else(|| Decline::new("packed byte list expansion"))?
                } else {
                    bytes
                };
                let bits = self.builder.ins().iconst(types::I64, i64::from(bits));
                let signed = self.builder.ins().iconst(types::I32, i64::from(signed));
                let big = self.builder.ins().iconst(types::I32, big);
                self.call_runtime(
                    &abi::device::PACKED_TENSOR_FROM_BYTES,
                    &[bytes, extents, bits, signed, big],
                )?
            }
            BytesTensor::Record { element } => {
                let bytes = if rep == Rep::PackedBytes {
                    self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[bytes])?
                        .ok_or_else(|| Decline::new("packed byte list expansion"))?
                } else {
                    bytes
                };
                let element = self.builder.ins().iconst(types::I64, i64::from(element.0));
                self.call_runtime(
                    &abi::device::TENSOR_FROM_RECORD_BYTES,
                    &[bytes, extents, element],
                )?
            }
        }
        .ok_or_else(|| Decline::new("tensor from bytes result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, handle, zero);
        let converted = self.finish_conversion(
            handle,
            Some((
                failed,
                Failure::Site {
                    message: trap_text::BYTES_TENSOR_LENGTH_MISMATCH,
                    variant: "Failed",
                    from: "bytes",
                    to: "tensor",
                },
            )),
            recovery,
            Rep::Tensor,
            region,
        )?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tensor {
            return Err(Decline::new("result representation mismatch"));
        }
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Decode a checked byte view's window into a bridge tensor without an owned byte list.
    ///
    /// The declared window length rides the call, so the decode reads the view's own window; a
    /// wrong byte count still surfaces as the shared zero-handle length failure, and a symbolic
    /// length declines. Wide elements need a byte-order hint.
    ///
    /// # Errors
    ///
    /// A non-view operand, a missing hint, a symbolic window length, or a non-tensor destination
    /// declines.
    pub(super) fn bytes_view_to_tensor_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        plan: BytesTensor,
        argument: &MirOperand,
        shape: Option<&MirOperand>,
    ) -> Lowered<()> {
        let BytesTensor::Dense { kind, wide } = plan else {
            return Err(Decline::new("byte view record tensor"));
        };
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let (view, rep) = self.scalar(argument)?;
        if rep != Rep::ByteView {
            return Err(Decline::new("tensor from byte view source"));
        }
        let big = if wide {
            self.byte_order_flag(conversion, "tensor from bytes without a byte order")?
        } else {
            0
        };
        let size = self.static_byte_view_size(conversion, "tensor from byte view")?;
        let extents = self.tensor_extents(conversion.target_ty, shape, "tensor from bytes")?;
        let kind = self.builder.ins().iconst(types::I64, kind);
        let flags = self.builder.ins().iconst(types::I32, big);
        let handle = self
            .call_runtime(
                &abi::device::BYTE_VIEW_TENSOR,
                &[view, size, extents, kind, flags],
            )?
            .ok_or_else(|| Decline::new("tensor from byte view result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, handle, zero);
        let converted = self.finish_conversion(
            handle,
            Some((
                failed,
                Failure::Site {
                    message: trap_text::BYTES_TENSOR_LENGTH_MISMATCH,
                    variant: "Failed",
                    from: "bytes",
                    to: "tensor",
                },
            )),
            recovery,
            Rep::Tensor,
            region,
        )?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tensor {
            return Err(Decline::new("result representation mismatch"));
        }
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// The extents a list is built into a tensor of: the target's literal dimensions as a fresh
    /// list when it has them, otherwise the run-time shape operand, which must be a list.
    ///
    /// The interpreter prefers the instantiated literal dimensions over the lowered operand, so
    /// the two routes agree when generic lowering left an unresolved one behind.
    pub(super) fn tensor_extents(
        &mut self,
        target: MirType,
        shape: Option<&MirOperand>,
        what: &'static str,
    ) -> Lowered<Value> {
        if let Some(dims) = radix_mir::list_tensor_conversion::literal_tensor_dims(
            target.semantic_id(),
            self.state.input.types,
        ) {
            let list = self
                .call_runtime(&abi::LIST_NEW, &[])?
                .ok_or_else(|| Decline::new("shape list result"))?;
            for dim in dims {
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
                let bits = self.builder.ins().iconst(types::I64, dim);
                self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
            }
            Ok(list)
        } else {
            let operand = shape.ok_or_else(|| Decline::new(format!("{what} shape")))?;
            let (list, rep) = self.scalar(operand)?;
            if rep != Rep::List {
                return Err(Decline::new(format!("{what} shape operand")));
            }
            Ok(list)
        }
    }

    /// Build a tensor from a flat list or register vector with literal extents.
    ///
    /// PERF: vectors already use the flat-list carrier, so the existing bulk construction ABI
    /// copies their lanes directly without an intermediate list or per-lane runtime calls.
    /// The bridge returns a zero handle when the source does not fill the shape, which follows
    /// the conversion's recovery or error route with the interpreter's source-specific wording.
    ///
    /// # Errors
    ///
    /// A non-list source, an element without a dense bridge carrier, or a result slot of another
    /// representation declines.
    pub(super) fn flat_to_tensor_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        element: TypeId,
        argument: &MirOperand,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let kind = self.tensor_from_flat_kind(element)?;
        let (list, rep) = self.scalar(argument)?;
        let list = if rep == Rep::Matrix {
            self.matrix_to_flat_list(list, conversion.source_ty)?
        } else if rep == Rep::List {
            list
        } else {
            return Err(Decline::new("tensor from flat source"));
        };
        let extents = self.tensor_extents(conversion.target_ty, None, "tensor from flat")?;
        let kind = self.builder.ins().iconst(types::I64, kind);
        let zero_tag = self.builder.ins().iconst(types::I32, 0);
        let zero_bits = self.builder.ins().iconst(types::I64, 0);
        let exact = self.builder.ins().iconst(types::I32, 0);
        let handle = self
            .call_runtime(
                &abi::device::TENSOR_FROM_FLAT,
                &[list, extents, kind, zero_tag, zero_bits, exact],
            )?
            .ok_or_else(|| Decline::new("tensor from flat result"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, handle, zero);
        let failure = match resolve(self.state.input.types, conversion.source_ty.semantic_id()) {
            Type::Vector(..) => Failure::conversion("Failed", "vector", "tensor"),
            Type::Matrix(..) => Failure::conversion("Failed", "matrix", "tensor"),
            _ => LIST_TO_TENSOR_FAILURE,
        };
        let converted = self.finish_conversion(
            handle,
            Some((failed, failure)),
            recovery,
            Rep::Tensor,
            region,
        )?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tensor {
            return Err(Decline::new("result representation mismatch"));
        }
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Read a byte list as a `u64` into an exact (`I128`) destination, failing on a wrong length.
    ///
    /// The value can exceed `i64::MAX`, which no `I64` slot carries, so only a plan-checked exact
    /// flow may own the destination (the same rule as `b64 ↦ u64`). The conversion's own recovery is
    /// not supported on this path: the idiom recovers on the integer that follows.
    ///
    /// # Errors
    ///
    /// A destination outside the plan, a recovery, a missing byte order or a non-list source
    /// declines.
    pub(super) fn bytes_to_u64_convert(
        &mut self,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        if !self.int_carriers.is_bit_pattern_active() {
            return Err(crate::lower::decline_not_yet!(
                "byte_list_read_as_u64_without_exact_flow",
                "byte list read as u64 without exact flow"
            ));
        }
        if !self.int_carriers.is_wide_slot(Self::base_slot(destination)) {
            return Err(crate::lower::decline_not_yet!(
                "byte_list_read_as_u64_without_exact_slot",
                "byte list read as u64 without exact slot"
            ));
        }
        if conversion.recovery.is_some() {
            return Err(crate::lower::decline_not_yet!(
                "byte_list_read_as_u64_with_recovery",
                "byte list read as u64 with recovery"
            ));
        }
        let (list, rep) = self.scalar(argument)?;
        if !matches!(rep, Rep::PackedBytes | Rep::List) {
            return Err(crate::lower::decline_not_yet!(
                "byte_list_read_as_u64_from",
                format!("byte list read as u64 from {rep:?}")
            ));
        }
        let (bits, failure, _) =
            self.sequence_read_scalar(conversion, list, rep, 8, false, false)?;
        let bits = self.finish_conversion(bits, failure, None, Rep::Int, None)?;
        let exact = self.builder.ins().uextend(types::I128, bits);
        let (variable, _) = self.place_slot(destination)?;
        self.builder.def_var(variable, exact);
        Ok(())
    }

    /// Convert a wide integer to a full-range `u64` without narrowing through signed `i64`.
    pub(super) fn wide_to_u64_convert(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        variable: Variable,
        wide: bool,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => {
                let (default, rep) = self.scalar_wide(operand)?;
                Some((
                    if wide {
                        self.widen(default)
                    } else {
                        self.u64_pattern(default)?
                    },
                    rep,
                ))
            }
            _ => None,
        };
        let low = self.builder.ins().ireduce(types::I64, value);
        let back = self.builder.ins().uextend(types::I128, low);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, back, value);
        let converted = if wide { value } else { low };
        let converted = self.finish_conversion(
            converted,
            Some((failed, Failure::integer_out_of_range())),
            recovery,
            Rep::Int,
            region,
        )?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Convert an exact `u64` to a trapping integer, failing when it leaves the target interval.
    ///
    /// The operand is `I128` and holds the full unsigned value, so the range check is exact:
    /// 2^63 and above fail for every target, instead of the run trapping when the operand narrows.
    /// A failure follows the conversion's recovery or error route.
    ///
    /// # Errors
    ///
    /// A missing recovery value or an unsupported coercion declines.
    pub(super) fn wide_u64_to_int_convert(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        to: IntKind,
        variable: Variable,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let low = self.builder.ins().ireduce(types::I64, value);
        let back = self.builder.ins().sextend(types::I128, low);
        let mut failed = self.builder.ins().icmp(IntCC::NotEqual, back, value);
        if to.low != i64::MIN {
            let bound = self.builder.ins().iconst(types::I64, to.low);
            let below = self.builder.ins().icmp(IntCC::SignedLessThan, low, bound);
            failed = self.builder.ins().bor(failed, below);
        }
        if to.high != i64::MAX {
            let bound = self.builder.ins().iconst(types::I64, to.high);
            let above = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThan, low, bound);
            failed = self.builder.ins().bor(failed, above);
        }
        let converted = self.finish_conversion(
            low,
            Some((failed, Failure::integer_out_of_range())),
            recovery,
            Rep::Int,
            region,
        )?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Unbox an open-data handle into a map variable, routing a tag mismatch as conversion failure.
    ///
    /// The caller must establish an open-data source and map destination. The payload tag is
    /// checked, but key/value types are not checked per entry. `OPT_BITS_OR` returns payload bits
    /// for every tag, so the bits are replaced with null unless the map tag matches before
    /// `DYN_MAP` is called. A null source also supplies zero bits; recovery or `raise` handles
    /// either mismatch without interpreting another tag's payload as a map pointer.
    ///
    /// # Errors
    ///
    /// Import/result, coercion, and unsupported error-channel failures return `Decline` during
    /// emission. A generated mismatch follows the conversion's lazy/eager recovery or error route.
    pub(super) fn open_map_convert(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        variable: Variable,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        if let Some(kind) =
            dynamic_collection_kind(self.state.input.types, conversion.target_ty.semantic_id())
        {
            let kind = self.builder.ins().iconst(types::I32, kind);
            let map = self
                .call_runtime(&abi::DYN_SCALAR_MAP, &[value, kind])?
                .ok_or_else(|| Decline::new("open scalar map result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::Equal, map, zero);
            let converted = self.finish_conversion(
                map,
                Some((failed, Failure::conversion("Failed", "valor", "map"))),
                recovery,
                Rep::Map,
                region,
            )?;
            self.builder.def_var(variable, converted);
            return Ok(());
        }
        let tag = self.builder.ins().iconst(types::I32, abi::TAG_MAP);
        let is_map = self
            .call_runtime(&abi::UNION_HAS_TAG, &[value, tag])?
            .ok_or_else(|| Decline::new("map tag result"))?;
        let zero = self.builder.ins().iconst(types::I8, 0);
        let not_map = self.builder.ins().icmp(IntCC::Equal, is_map, zero);
        let no_payload = self.builder.ins().iconst(types::I64, 0);
        let bits = self
            .call_runtime(&abi::OPT_BITS_OR, &[value, no_payload])?
            .ok_or_else(|| Decline::new("map payload result"))?;
        // `OPT_BITS_OR` extracts payloads independently of their tag. A boxed scalar such as 7
        // would therefore become an invalid Map pointer if passed directly to `DYN_MAP`.
        let map_bits = self.builder.ins().select(not_map, no_payload, bits);
        let value_kind = match resolve(self.state.input.types, conversion.target_ty.semantic_id()) {
            Type::Map(_, value) | Type::Ledger(_, value)
                if matches!(
                    resolve(self.state.input.types, *value),
                    Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
                ) =>
            {
                1
            }
            _ => 0,
        };
        let value_kind = self.builder.ins().iconst(types::I32, value_kind);
        let map = self
            .call_runtime(&abi::DYN_MAP, &[map_bits, value_kind])?
            .ok_or_else(|| Decline::new("map payload conversion result"))?;
        let zero_map = self.builder.ins().iconst(types::I64, 0);
        let null_map = self.builder.ins().icmp(IntCC::Equal, map, zero_map);
        let failed = self.builder.ins().bor(not_map, null_map);
        let converted = self.finish_conversion(
            map,
            Some((failed, Failure::conversion("Failed", "valor", "map"))),
            recovery,
            Rep::Map,
            region,
        )?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Extract a valor map into a nominal record, or preserve a value already carrying that exact
    /// record. Map fields seed absent list/map/set fields; present collections are accepted when
    /// their outer tag matches, and collection elements retain the source handle. Missing fields
    /// use declared conversion-site defaults first, then the value policy's empty collection
    /// default. Other field kinds decline by name rather than receiving placeholder bits.
    ///
    /// # Errors
    ///
    /// Missing metadata, unsupported field carriers, or runtime-call failures decline emission.
    /// A wrong nominal record, non-map source, or incompatible/nonempty field takes the
    /// conversion's recovery or error route when the generated program runs.
    pub(super) fn valor_struct_convert(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        variable: Variable,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let def = self.struct_def(conversion.target_ty)?;
        let meta = self.state.input.structs;
        let order = meta
            .order
            .get(&def)
            .ok_or_else(|| Decline::new("valor to genus fields"))?;
        let name = meta
            .names
            .get(&def)
            .cloned()
            .unwrap_or_else(|| format!("def{}", def.0));
        let name = self.text_literal(name.as_bytes())?;
        let variant = self.builder.ins().iconst(types::I32, 0);
        let record = self.new_record_for_struct(name, variant, def)?;

        // A wrong source tag still needs a valid map handle for the generated lookups. The
        // separate tag flag sends that path through conversion failure after the record is built.
        let zero_flag = self.builder.ins().iconst(types::I32, 0);
        let empty_source = self
            .call_runtime(&abi::MAP_NEW, &[zero_flag])?
            .ok_or_else(|| Decline::new("valor source map result"))?;
        let wanted_map = self.builder.ins().iconst(types::I32, abi::TAG_MAP);
        let is_map = self
            .call_runtime(&abi::UNION_HAS_TAG, &[value, wanted_map])?
            .ok_or_else(|| Decline::new("valor source tag result"))?;
        let zero_i8 = self.builder.ins().iconst(types::I8, 0);
        let is_record = self
            .call_runtime(&abi::UNION_IS_STRUCT, &[value, name])?
            .ok_or_else(|| Decline::new("valor record tag result"))?;
        let not_map = self.builder.ins().icmp(IntCC::Equal, is_map, zero_i8);
        let not_record = self.builder.ins().icmp(IntCC::Equal, is_record, zero_i8);
        let mut failed = self.builder.ins().band(not_map, not_record);
        let empty_source_bits = self.element_bits(empty_source, Rep::Map)?;
        let map_bits = self
            .call_runtime(&abi::OPT_BITS_OR, &[value, empty_source_bits])?
            .ok_or_else(|| Decline::new("valor source payload result"))?;
        // OPT_BITS_OR only handles absence. A present record has arbitrary payload bits for a
        // map, so use the valid empty map unless the source tag actually says TAG_MAP.
        let map_bits = self
            .builder
            .ins()
            .select(is_map, map_bits, empty_source_bits);
        let source_map = self.element_value(map_bits, Rep::Map);
        let text_tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
        let null = self.builder.ins().iconst(types::I64, 0);

        for (position, field) in order.iter().enumerate() {
            let field_ty = meta
                .fields
                .get(&def)
                .and_then(|fields| fields.get(field))
                .copied()
                .ok_or_else(|| Decline::new("valor genus field type"))?;
            let field_rep = rep_of(self.state.input.types, field_ty)?;
            let (empty, wanted_tag) = match resolve(self.state.input.types, field_ty.semantic_id())
            {
                Type::Array(_) if field_rep == Rep::List => (
                    self.call_runtime(&abi::LIST_NEW, &[])?
                        .ok_or_else(|| Decline::new("valor empty list result"))?,
                    abi::TAG_LIST,
                ),
                Type::Map(..) if field_rep == Rep::Map => {
                    let flag = self.builder.ins().iconst(types::I32, 0);
                    (
                        self.call_runtime(&abi::MAP_NEW, &[flag])?
                            .ok_or_else(|| Decline::new("valor empty map result"))?,
                        abi::TAG_MAP,
                    )
                }
                Type::Set(_) if field_rep == Rep::Set => {
                    let flag = self.builder.ins().iconst(types::I32, 1);
                    (
                        self.call_runtime(&abi::MAP_NEW, &[flag])?
                            .ok_or_else(|| Decline::new("valor empty set result"))?,
                        abi::TAG_MAP,
                    )
                }
                _ if matches!(field_rep, Rep::Int | Rep::Float | Rep::Bool) => (
                    self.zero(field_rep)
                        .ok_or_else(|| Decline::new("valor primitive default"))?,
                    Self::cell_tag(self.state.input.types, field_rep, field_ty)?,
                ),
                _ if super::wide_limbs::is_wide_rep(field_rep) => (
                    self.wide_zero_default(field_rep)?,
                    Self::cell_tag(self.state.input.types, field_rep, field_ty)?,
                ),
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "runtime_call_convert_runtime_explicit_valor_struct",
                        "runtime call Convert Runtime explicit Valor->Struct",
                    ));
                }
            };
            let field_default = conversion
                .struct_defaults
                .iter()
                .find(|defaults| defaults.def_id == def)
                .and_then(|defaults| defaults.fields.iter().find(|item| item.name == *field));
            let default = if let Some(default) = field_default {
                let (default, have) = self.scalar(&default.value)?;
                self.coerce(default, have, field_rep)?
            } else {
                empty
            };

            let wire_key = meta
                .json_keys
                .get(&def)
                .and_then(|keys| keys.get(field))
                .cloned()
                .unwrap_or_else(|| self.state.input.interner.resolve(*field).to_owned());
            let key = self.text_literal(wire_key.as_bytes())?;
            let key_bits = self.element_bits(key, Rep::Text)?;
            let found = self
                .call_runtime(&abi::MAP_HAS, &[source_map, text_tag, key_bits])?
                .ok_or_else(|| Decline::new("valor genus field presence result"))?;
            let field_value = self
                .call_runtime(&abi::MAP_GET_OPEN, &[source_map, text_tag, key_bits])?
                .ok_or_else(|| Decline::new("valor genus field result"))?;
            let expected_tag = self.builder.ins().iconst(types::I32, wanted_tag);
            let matching_tag = self
                .call_runtime(&abi::UNION_HAS_TAG, &[field_value, expected_tag])?
                .ok_or_else(|| Decline::new("valor genus field tag result"))?;
            let field_bits = self
                .call_runtime(&abi::OPT_BITS_OR, &[field_value, null])?
                .ok_or_else(|| Decline::new("valor genus field payload result"))?;
            let input_field = self.element_value(field_bits, field_rep);

            // A wrong tag carries arbitrary bits, so keep the default there. A matching tag is
            // already the collection representation; element policy is the same-type conversion.
            let tag_matches = self
                .builder
                .ins()
                .icmp(IntCC::NotEqual, matching_tag, zero_i8);
            let present = self.builder.ins().icmp(IntCC::NotEqual, found, zero_i8);
            let not_matching_tag = self.builder.ins().bnot(tag_matches);
            let invalid_value = self.builder.ins().band(present, not_matching_tag);
            failed = self.builder.ins().bor(failed, invalid_value);
            let use_input = self.builder.ins().band(present, tag_matches);
            let field_value = self.builder.ins().select(use_input, input_field, default);

            let field_name = self.state.input.interner.resolve(*field).to_owned();
            let tag = self.cell_tag_value(field_rep, field_ty)?;
            self.set_record_field(
                record,
                position,
                &field_name,
                tag,
                field_value,
                field_rep,
                false,
            )?;
        }
        let source_record_bits = self
            .call_runtime(&abi::OPT_BITS_OR, &[value, null])?
            .ok_or_else(|| Decline::new("valor record payload result"))?;
        let source_record = self.element_value(source_record_bits, Rep::Record);
        let record = self.builder.ins().select(is_record, source_record, record);
        let converted = self.finish_conversion(
            record,
            Some((
                failed,
                Failure::Site {
                    message: trap_text::VALOR_TO_GENUS_CONVERSION_FAILED,
                    variant: "Failed",
                    from: label::VALUE,
                    to: "struct",
                },
            )),
            recovery,
            Rep::Record,
            region,
        )?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Extract an open-data list into a typed list, using the target element carrier to select the
    /// element conversion. A mismatch produces a null candidate and follows the conversion's
    /// recovery or error route.
    ///
    /// # Errors
    ///
    /// Import/result and unsupported element kinds decline emission.
    pub(super) fn open_list_convert(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        variable: Variable,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let target_rep = rep_of(self.state.input.types, conversion.target_ty)?;
        let list = self.unbox_open_list(value, conversion.target_ty)?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, list, zero);
        let converted = self.finish_conversion(
            list,
            Some((failed, Failure::conversion("Failed", "valor", "lista"))),
            recovery,
            target_rep,
            region,
        )?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Box a tensor as the open-data tensor carrier. Its display payload is a flat list, while its
    /// distinct tag keeps dynamic list type tests false.
    pub(super) fn tensor_valor_convert(
        &mut self,
        conversion: &MirConversion,
        tensor: Value,
        variable: Variable,
    ) -> Lowered<()> {
        let Type::Tensor(element, _) =
            resolve(self.state.input.types, conversion.source_ty.semantic_id())
        else {
            return Err(Decline::new("valor tensor source"));
        };
        let list = self.dense_tensor_list(tensor, *element)?;
        let tag = self.builder.ins().iconst(types::I32, abi::TAG_TENSOR_VALUE);
        let bits = self.element_bits(list, Rep::List)?;
        let boxed = self
            .call_runtime(&abi::OPT_SOME, &[tag, bits])?
            .ok_or_else(|| Decline::new("valor tensor box result"))?;
        self.builder.def_var(variable, boxed);
        Ok(())
    }

    /// Build the json object for a struct value, failing as `value ↦ json` does on a non-finite
    /// number.
    ///
    /// The caller establishes a struct source and a `json` destination. The object holds one entry
    /// per field under its json key, as the interpreter's materialization does; a nested struct
    /// field becomes a nested object, and the runtime then checks the finished document. Only
    /// integer, float, boolean, text and character fields and nested structs convert here, so a
    /// field of any other kind declines by name.
    ///
    /// # Errors
    ///
    /// Import/result and unsupported error-channel failures, and a field of another kind, return
    /// `Decline` during emission.
    pub(super) fn struct_json_convert(
        &mut self,
        conversion: &MirConversion,
        record: Value,
        variable: Variable,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let def = self.struct_def(conversion.source_ty)?;
        let map = self.struct_json_map(def, record, 0)?;
        let document = self.wrap_some(map, Rep::Map)?;
        let valid = self
            .call_runtime(&abi::DYN_JSON, &[document])?
            .ok_or_else(|| Decline::new("open json result"))?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, valid, zero);
        let converted = self.finish_conversion(
            document,
            Some((failed, Failure::conversion("Failed", "valor", "json"))),
            recovery,
            Rep::Opt,
            region,
        )?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// One json object for the struct `record` of `def`: its fields in declaration order under
    /// their json keys, nested structs as nested objects.
    fn struct_json_map(
        &mut self,
        def: radix_hir::DefId,
        record: Value,
        depth: usize,
    ) -> Lowered<Value> {
        // A struct cannot contain itself by value, but a deep chain is not worth unrolling.
        if depth > 8 {
            return Err(crate::lower::decline_not_yet!(
                "struct_json_nesting",
                "struct json nesting"
            ));
        }
        let meta = self.state.input.structs;
        let order = meta
            .order
            .get(&def)
            .ok_or_else(|| Decline::new("struct json fields"))?;
        let flag = self.builder.ins().iconst(types::I32, 0);
        let map = self
            .call_runtime(&abi::MAP_NEW, &[flag])?
            .ok_or_else(|| Decline::new("map new result"))?;
        for (position, name) in order.iter().enumerate() {
            let field_ty = meta
                .fields
                .get(&def)
                .and_then(|fields| fields.get(name))
                .copied()
                .ok_or_else(|| Decline::new("struct json field type"))?;
            let key = meta
                .json_keys
                .get(&def)
                .and_then(|keys| keys.get(name))
                .cloned()
                .unwrap_or_else(|| self.state.input.interner.resolve(*name).to_owned());
            let position = self.builder.ins().iconst(
                types::I64,
                i64::try_from(position).map_err(|_| Decline::new("field index"))?,
            );
            let bits = self
                .call_runtime(&abi::RECORD_GET, &[record, position])?
                .ok_or_else(|| Decline::new("field result"))?;
            let (tag, bits) = match resolve(self.state.input.types, field_ty.semantic_id()) {
                Type::Struct(inner) => {
                    let inner = *inner;
                    let nested = self.struct_json_map(inner, bits, depth + 1)?;
                    (self.builder.ins().iconst(types::I32, abi::TAG_MAP), nested)
                }
                _ if self.scalar_list_kind(field_ty.semantic_id()).is_some() => {
                    // A document list holds open-data boxes, so the typed list is boxed into a
                    // fresh one: the document owns its list, and a later write to the field
                    // cannot change it. A map entry carries the list payload directly.
                    let list_tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
                    let boxed = self
                        .call_runtime(&abi::DYN_BOX, &[list_tag, bits])?
                        .ok_or_else(|| Decline::new("struct json list box result"))?;
                    let none_bits = self.builder.ins().iconst(types::I64, 0);
                    let boxed_list = self
                        .call_runtime(&abi::OPT_BITS_OR, &[boxed, none_bits])?
                        .ok_or_else(|| Decline::new("struct json list payload result"))?;
                    (
                        self.builder.ins().iconst(types::I32, abi::TAG_LIST),
                        boxed_list,
                    )
                }
                _ => match rep_of(self.state.input.types, field_ty)? {
                    rep @ (Rep::Int | Rep::Float | Rep::Bool | Rep::Text) => {
                        let tag = Self::cell_tag(self.state.input.types, rep, field_ty)?;
                        (self.builder.ins().iconst(types::I32, tag), bits)
                    }
                    // An instant travels as its RFC 3339 wire text.
                    Rep::Ins => {
                        let text = self
                            .call_runtime(&abi::INS_TEXT, &[bits])?
                            .ok_or_else(|| Decline::new("struct json instant text result"))?;
                        (self.builder.ins().iconst(types::I32, abi::TAG_TEXT), text)
                    }
                    _ => {
                        return Err(crate::lower::decline_not_yet!(
                            "struct_json_field_kind",
                            "struct json field kind"
                        ));
                    }
                },
            };
            let key = self.text_literal(key.as_bytes())?;
            let key_tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
            self.call_runtime(&abi::MAP_SET, &[map, key_tag, key, tag, bits])?;
        }
        Ok(map)
    }

    /// Decode an open-data document into a struct value, field by field, with the interpreter's
    /// missing-field policy.
    ///
    /// The caller establishes a `json`/`value` box and a struct destination. The field walk handles
    /// scalar cells, optionals, instants, nested structs, and the supported scalar/record list
    /// shapes; conversion-site defaults are applied on absent fields. A `json` origin fails a
    /// missing required scalar, while a `valor` origin uses its zero/empty defaults. Optional
    /// fields may be absent under either policy; nested structs, characters, and instants have no
    /// natural missing value. Collection-only records use `valor_struct_convert` for map/set
    /// fields. Field failures follow the conversion's recovery or error channel.
    ///
    /// # Errors
    ///
    /// Import/result and unsupported error-channel failures, and a field of another kind,
    /// return `Decline` during emission.
    pub(super) fn struct_json_decode(
        &mut self,
        conversion: &MirConversion,
        document: Value,
        variable: Variable,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let json_origin = matches!(
            resolve(self.state.input.types, conversion.source_ty.semantic_id()),
            Type::Primitive(Primitive::Json),
        );
        let def = self.struct_def(conversion.target_ty)?;
        let source_is_valor = matches!(
            resolve(self.state.input.types, conversion.source_ty.semantic_id()),
            Type::Primitive(Primitive::Value)
        );
        let root_name = self
            .state
            .input
            .structs
            .names
            .get(&def)
            .cloned()
            .unwrap_or_else(|| format!("def{}", def.0));
        let root_name = self.text_literal(root_name.as_bytes())?;
        let record_match = if source_is_valor {
            self.call_runtime(&abi::UNION_IS_STRUCT, &[document, root_name])?
                .ok_or_else(|| Decline::new("valor record tag result"))?
        } else {
            self.builder.ins().iconst(types::I8, 0)
        };
        let map_tag = self.builder.ins().iconst(types::I32, abi::TAG_MAP);
        let is_map = self
            .call_runtime(&abi::UNION_HAS_TAG, &[document, map_tag])?
            .ok_or_else(|| Decline::new("struct json map tag result"))?;
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        let not_map = self.builder.ins().icmp(IntCC::Equal, is_map, zero8);
        let has_map = self.builder.ins().icmp(IntCC::NotEqual, is_map, zero8);
        let none_bits = self.builder.ins().iconst(types::I64, 0);
        let map_bits = self
            .call_runtime(&abi::OPT_BITS_OR, &[document, none_bits])?
            .ok_or_else(|| Decline::new("struct json map payload result"))?;
        let map = self.element_value(map_bits, Rep::Map);
        // Keep the field walk's map handle valid for a boxed record or wrong source tag; the
        // record-match/map flags decide whether that candidate may be selected.
        let empty_flag = self.builder.ins().iconst(types::I32, 0);
        let empty_map = self
            .call_runtime(&abi::MAP_NEW, &[empty_flag])?
            .ok_or_else(|| Decline::new("struct json empty map result"))?;
        let map = self.builder.ins().select(has_map, map, empty_map);
        let (decoded, field_failed) =
            self.struct_decode_fields(def, map, json_origin, 0, &conversion.struct_defaults)?;
        let record_bits = self
            .call_runtime(&abi::OPT_BITS_OR, &[document, none_bits])?
            .ok_or_else(|| Decline::new("valor record payload result"))?;
        let source_record = self.element_value(record_bits, Rep::Record);
        let record = self
            .builder
            .ins()
            .select(record_match, source_record, decoded);
        let invalid_root = self.builder.ins().bor(not_map, field_failed);
        let not_record = self.builder.ins().icmp(IntCC::Equal, record_match, zero8);
        let failed = self.builder.ins().band(invalid_root, not_record);
        let converted = self.finish_conversion(
            record,
            Some((
                failed,
                Failure::Site {
                    message: trap_text::VALOR_TO_GENUS_CONVERSION_FAILED,
                    variant: "Failed",
                    from: label::VALUE,
                    to: "struct",
                },
            )),
            recovery,
            Rep::Record,
            region,
        )?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// One struct of `def` decoded from the open-data map `document`, plus the aggregated
    /// failure flag over every field. Payloads stay defined on the failing paths, so the
    /// record is always fully written before the failure routes.
    fn struct_decode_fields(
        &mut self,
        def: radix_hir::DefId,
        document: Value,
        json_origin: bool,
        depth: usize,
        defaults: &[radix_mir::MirStructFieldDefaults],
    ) -> Lowered<(Value, Value)> {
        // A struct cannot contain itself by value, but a deep chain is not worth unrolling.
        if depth > 8 {
            return Err(crate::lower::decline_not_yet!(
                "struct_json_nesting",
                "struct json nesting"
            ));
        }
        let meta = self.state.input.structs;
        let order = meta
            .order
            .get(&def)
            .ok_or_else(|| Decline::new("struct json fields"))?
            .clone();
        let name = meta
            .names
            .get(&def)
            .cloned()
            .unwrap_or_else(|| format!("def{}", def.0));
        let name = self.text_literal(name.as_bytes())?;
        let variant_flag = self.builder.ins().iconst(types::I32, 0);
        let record = self
            .call_runtime(&abi::RECORD_NEW, &[name, variant_flag])?
            .ok_or_else(|| Decline::new("record new result"))?;
        let no_failure = self.builder.ins().iconst(types::I8, 0);
        let zero8 = no_failure;
        let mut failed = no_failure;
        let zero_bits = self.builder.ins().iconst(types::I64, 0);
        for (position, field) in order.iter().enumerate() {
            let field_ty = meta
                .fields
                .get(&def)
                .and_then(|fields| fields.get(field))
                .copied()
                .ok_or_else(|| Decline::new("struct json field type"))?;
            let key = meta
                .json_keys
                .get(&def)
                .and_then(|keys| keys.get(field))
                .cloned()
                .unwrap_or_else(|| self.state.input.interner.resolve(*field).to_owned());
            let key = self.text_literal(key.as_bytes())?;
            let key_tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
            let key_bits = self.element_bits_unpinned(key, Rep::Text)?;
            // The open-data lookup hands back the entry's own box whether the map stored it
            // as an optional cell (a parsed document's values) or raw, so the payload tag
            // stays visible to the per-kind tests below.
            let entry = self
                .call_runtime(&abi::MAP_GET_OPEN, &[document, key_tag, key_bits])?
                .ok_or_else(|| Decline::new("struct json entry result"))?;
            let absent = self.builder.ins().icmp(IntCC::Equal, entry, zero_bits);
            let (bits, tag, field_failed) = self.struct_decode_field(
                entry,
                absent,
                field_ty.semantic_id(),
                StructDecodeContext {
                    json_origin,
                    defaults,
                    depth,
                },
            )?;
            let target_rep = rep_of(self.state.input.types, field_ty)?;
            let field_default = defaults
                .iter()
                .find(|row| row.def_id == def)
                .and_then(|row| row.fields.iter().find(|item| item.name == *field));
            let (bits, tag, field_failed) = if let Some(default) = field_default {
                let absent_default = self.builder.ins().icmp(IntCC::NotEqual, absent, zero8);
                let (default_value, default_rep) = self.scalar(&default.value)?;
                let default_value = self.coerce(default_value, default_rep, target_rep)?;
                let default_bits = if crate::lower::wide_limbs::wide_rep_bits(target_rep).is_some()
                {
                    self.element_bits_unpinned(default_value, target_rep)?
                } else {
                    self.element_bits(default_value, target_rep)?
                };
                let default_tag = self.cell_tag_value(target_rep, field_ty)?;
                let bits = self
                    .builder
                    .ins()
                    .select(absent_default, default_bits, bits);
                let field_failed = self
                    .builder
                    .ins()
                    .select(absent_default, zero8, field_failed);
                (bits, default_tag, field_failed)
            } else {
                (bits, tag, field_failed)
            };
            failed = self.builder.ins().bor(failed, field_failed);
            let field_name = self.state.input.interner.resolve(*field).to_owned();
            self.set_record_decoded_field(record, position, &field_name, tag, bits, target_rep)?;
        }
        Ok((record, failed))
    }

    /// One field's `(cell bits, cell tag, failure flag)` decoded from its boxed map entry.
    ///
    /// `absent` is the entry's null test. Integer fields accept integer payloads (with range
    /// checks for narrow widths), float fields accept integer or float payloads, and text,
    /// boolean, instant, nested-record and supported list fields use their matching open-data
    /// carriers. Nullable fields recursively decode their non-null payload and box the converted
    /// cell. Missing scalar fields use the origin's default policy; missing nested records,
    /// characters, and instants fail because they have no natural default.
    fn struct_decode_field(
        &mut self,
        entry: Value,
        absent: Value,
        field_ty: TypeId,
        context: StructDecodeContext<'_>,
    ) -> Lowered<(Value, Value, Value)> {
        let StructDecodeContext {
            json_origin,
            defaults,
            depth,
        } = context;
        let zero_bits = self.builder.ins().iconst(types::I64, 0);
        let int_tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        // Boolean flags here are icmp results (0/1 i8); `bnot` would flip all eight bits, so
        // negation is an explicit compare.
        let not_absent = self.builder.ins().icmp(IntCC::Equal, absent, zero8);
        let payload = |this: &mut Self, tag: Value| -> Lowered<(Value, Value)> {
            let has = this
                .call_runtime(&abi::UNION_HAS_TAG, &[entry, tag])?
                .ok_or_else(|| Decline::new("struct json tag result"))?;
            let present = this.builder.ins().icmp(IntCC::NotEqual, has, zero8);
            let bits = this.call_runtime(&abi::OPT_BITS_OR, &[entry, zero_bits])?;
            let bits = bits.ok_or_else(|| Decline::new("struct json payload result"))?;
            Ok((present, bits))
        };
        let wrong_kind = |this: &mut Self, present: Value| -> Value {
            let not_present = this.builder.ins().icmp(IntCC::Equal, present, zero8);
            this.builder.ins().band(not_absent, not_present)
        };
        let scalar_failure = |this: &mut Self, present: Value| -> Value {
            let wrong = wrong_kind(this, present);
            if json_origin {
                this.builder.ins().bor(absent, wrong)
            } else {
                wrong
            }
        };
        if let Some(inner) = self.state.input.types.nullable_inner(field_ty) {
            let (inner_bits, inner_tag, inner_failed) = self.struct_decode_field(
                entry,
                absent,
                inner,
                StructDecodeContext { depth, ..context },
            )?;
            let boxed = self
                .call_runtime(&abi::OPT_SOME, &[inner_tag, inner_bits])?
                .ok_or_else(|| Decline::new("optional field payload box"))?;
            let bits = self.builder.ins().select(absent, zero_bits, boxed);
            let failed = self.builder.ins().band(inner_failed, not_absent);
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_OPT);
            return Ok((bits, tag, failed));
        }
        // Instant fields use the same RFC3339 wire as scalar `valor ↦ instans`; a missing value
        // has no natural default, and malformed or non-text payloads fail the containing record.
        if matches!(
            resolve(self.state.input.types, field_ty),
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
        ) {
            let text_tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
            let (present, bits) = payload(self, text_tag)?;
            let empty = self.text_literal(b"")?;
            let empty_bits = self.element_bits_unpinned(empty, Rep::Text)?;
            let text = self.builder.ins().select(present, bits, empty_bits);
            let precision = match resolve(self.state.input.types, field_ty) {
                Type::SizedInstant(radix_types::InstansPrecision::Millis) => 1,
                Type::SizedInstant(radix_types::InstansPrecision::Micros) => 2,
                Type::SizedInstant(radix_types::InstansPrecision::Nanos) => 3,
                _ => 0,
            };
            let precision = self.builder.ins().iconst(types::I32, precision);
            let instant = self
                .call_runtime(&abi::INS_PARSE, &[text, precision])?
                .ok_or_else(|| Decline::new("struct instant parse result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let parse_failed = self.builder.ins().icmp(IntCC::Equal, instant, zero);
            let wrong = wrong_kind(self, present);
            let failed = self.builder.ins().bor(absent, wrong);
            let failed = self.builder.ins().bor(failed, parse_failed);
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_INS);
            return Ok((instant, tag, failed));
        }
        match resolve(self.state.input.types, field_ty) {
            ty if super::is_trapping_i64(ty) => {
                let (present, bits) = payload(self, int_tag)?;
                let failure = scalar_failure(self, present);
                Ok((bits, int_tag, failure))
            }
            ty if super::is_trapping_u64(ty) => {
                let u64_tag = self.builder.ins().iconst(types::I32, abi::TAG_U64);
                let (u64_ok, bits) = payload(self, u64_tag)?;
                let (int_ok, _) = payload(self, int_tag)?;
                let neg = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedLessThan, bits, zero_bits);
                let bad = self.builder.ins().band(int_ok, neg);
                let any = self.builder.ins().bor(u64_ok, int_ok);
                let base = scalar_failure(self, any);
                let fail = self.builder.ins().bor(base, bad);
                Ok((bits, u64_tag, fail))
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::I16) => {
                let (present, bits) = payload(self, int_tag)?;
                let (low, high) = match resolve(self.state.input.types, field_ty) {
                    Type::SizedNumeric(_, NumericWidth::I32) => {
                        (i64::from(i32::MIN), i64::from(i32::MAX))
                    }
                    _ => (i64::from(i16::MIN), i64::from(i16::MAX)),
                };
                let lo = self.builder.ins().iconst(types::I64, low);
                let hi = self.builder.ins().iconst(types::I64, high);
                let under = self.builder.ins().icmp(IntCC::SignedLessThan, bits, lo);
                let over = self.builder.ins().icmp(IntCC::SignedGreaterThan, bits, hi);
                let out = self.builder.ins().bor(under, over);
                let out = self.builder.ins().band(out, present);
                let wrong = wrong_kind(self, present);
                let failure = self.builder.ins().bor(wrong, out);
                let failure = if json_origin {
                    self.builder.ins().bor(absent, failure)
                } else {
                    failure
                };
                Ok((bits, int_tag, failure))
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::U8 | NumericWidth::U16) => {
                let (present, bits) = payload(self, int_tag)?;
                let high = match resolve(self.state.input.types, field_ty) {
                    Type::SizedNumeric(_, NumericWidth::U8) => 255_i64,
                    _ => 65_535_i64,
                };
                let hi = self.builder.ins().iconst(types::I64, high);
                let over = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, bits, hi);
                let out = self.builder.ins().band(over, present);
                let wrong = wrong_kind(self, present);
                let failure = self.builder.ins().bor(wrong, out);
                let failure = if json_origin {
                    self.builder.ins().bor(absent, failure)
                } else {
                    failure
                };
                Ok((bits, int_tag, failure))
            }
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
                let (int_present, int_bits) = payload(self, int_tag)?;
                let float_tag = self.builder.ins().iconst(types::I32, abi::TAG_FLOAT);
                let (float_present, float_bits) = payload(self, float_tag)?;
                let from_int = self.builder.ins().fcvt_from_sint(types::F64, int_bits);
                let from_int = self.element_bits_unpinned(from_int, Rep::Float)?;
                let bits = self.builder.ins().select(int_present, from_int, float_bits);
                let float_value = self.element_value(bits, Rep::Float);
                let float_value =
                    self.round_float_cell(float_value, MirType::semantic(field_ty))?;
                let bits = self.element_bits_unpinned(float_value, Rep::Float)?;
                let any_present = self.builder.ins().bor(int_present, float_present);
                let failure = scalar_failure(self, any_present);
                Ok((bits, float_tag, failure))
            }
            Type::Primitive(Primitive::Bool) => {
                let bool_tag = self.builder.ins().iconst(types::I32, abi::TAG_BOOL);
                let (present, bits) = payload(self, bool_tag)?;
                let failure = scalar_failure(self, present);
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_BOOL);
                Ok((bits, tag, failure))
            }
            Type::Primitive(Primitive::String) => {
                let text_tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
                let (present, bits) = payload(self, text_tag)?;
                // A missing text takes an empty default under the valor policy.
                let empty = self.text_literal(b"")?;
                let empty = self.element_bits_unpinned(empty, Rep::Text)?;
                let bits = if json_origin {
                    bits
                } else {
                    self.builder.ins().select(absent, empty, bits)
                };
                let mut failure = wrong_kind(self, present);
                if json_origin {
                    failure = self.builder.ins().bor(absent, failure);
                }
                Ok((bits, text_tag, failure))
            }
            Type::Primitive(Primitive::Ascii) => {
                let text_tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
                let (present, payload_bits) = payload(self, text_tag)?;
                let empty = self.text_literal(b"")?;
                let empty = self.element_bits_unpinned(empty, Rep::Text)?;
                // Runtime text handles are valid UTF-8. Encoding then requesting strict ASCII
                // decoding rejects every non-ASCII scalar without inspecting only the first one.
                // Substitute a valid empty handle before the calls on absent/wrong-kind fields.
                let bits = self.builder.ins().select(present, payload_bits, empty);
                let encoded = self
                    .call_runtime(&abi::TEXT_ENCODE_PACKED, &[bits])?
                    .ok_or_else(|| Decline::new("struct ascii encoding result"))?;
                let mode = self.builder.ins().iconst(types::I32, 1);
                let decoded = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_DECODE, &[encoded, mode])?
                    .ok_or_else(|| Decline::new("struct ascii validation result"))?;
                let invalid = self.builder.ins().icmp(IntCC::Equal, decoded, zero_bits);
                let invalid = self.builder.ins().band(invalid, present);
                let mut failure = wrong_kind(self, present);
                failure = self.builder.ins().bor(failure, invalid);
                if json_origin {
                    failure = self.builder.ins().bor(absent, failure);
                }
                Ok((bits, text_tag, failure))
            }
            Type::BoundedString { capacity } => {
                let radix_types::IndexExpr::Literal(expected_len) =
                    self.state.input.types.get_index(*capacity)
                else {
                    return Err(crate::lower::decline_not_yet!(
                        "struct_json_field_kind",
                        "struct json field kind"
                    ));
                };
                let expected_len = *expected_len;
                let text_tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
                let (present, payload_bits) = payload(self, text_tag)?;
                let empty = self.text_literal(b"")?;
                let empty = self.element_bits_unpinned(empty, Rep::Text)?;
                let bits = self.builder.ins().select(present, payload_bits, empty);
                let len = self
                    .call_runtime(&abi::TEXT_LEN, &[bits])?
                    .ok_or_else(|| Decline::new("struct bounded string validation result"))?;
                let bound = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(expected_len).map_err(|_| Decline::new("capacity"))?,
                );
                let invalid = self.builder.ins().icmp(IntCC::NotEqual, len, bound);
                let invalid = self.builder.ins().band(invalid, present);
                let mut failure = wrong_kind(self, present);
                failure = self.builder.ins().bor(failure, invalid);
                if expected_len > 0 || json_origin {
                    failure = self.builder.ins().bor(absent, failure);
                }
                Ok((bits, text_tag, failure))
            }
            Type::Struct(inner) => {
                let inner = *inner;
                let map_tag = self.builder.ins().iconst(types::I32, abi::TAG_MAP);
                let (map_present, map_bits) = payload(self, map_tag)?;
                let map = self.element_value(map_bits, Rep::Map);
                let empty_flag = self.builder.ins().iconst(types::I32, 0);
                let empty_map = self
                    .call_runtime(&abi::MAP_NEW, &[empty_flag])?
                    .ok_or_else(|| Decline::new("struct json nested empty map result"))?;
                let map = self.builder.ins().select(map_present, map, empty_map);
                let (record, inner_failed) =
                    self.struct_decode_fields(inner, map, json_origin, depth + 1, defaults)?;
                let record_bits = self.element_bits_unpinned(record, Rep::Record)?;
                // A missing nested struct fails under both policies, as the interpreter's
                // missing-field default has no struct row.
                let wrong = wrong_kind(self, map_present);
                let failure = self.builder.ins().bor(absent, wrong);
                let failure = self.builder.ins().bor(failure, inner_failed);
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_STRUCT);
                Ok((record_bits, tag, failure))
            }
            Type::Array(element) => {
                let list = match resolve(self.state.input.types, *element) {
                    Type::Bits(BitsWidth::B8) => self.call_runtime(&abi::DYN_BYTES, &[entry])?,
                    Type::Struct(def) => {
                        let (name, schema) = if json_origin {
                            self.json_record_schema(*def)?
                        } else {
                            let name = self
                                .state
                                .input
                                .structs
                                .names
                                .get(def)
                                .cloned()
                                .ok_or_else(|| Decline::new("struct json list record name"))?;
                            (
                                self.text_literal(name.as_bytes())?,
                                self.builder.ins().iconst(types::I64, 0),
                            )
                        };
                        let symbol = if json_origin {
                            &abi::DYN_JSON_RECORD_LIST
                        } else {
                            &abi::DYN_RECORD_LIST
                        };
                        if json_origin {
                            self.call_runtime(symbol, &[entry, name, schema])?
                        } else {
                            self.call_runtime(symbol, &[entry, name])?
                        }
                    }
                    Type::Array(inner) => {
                        let kind = self.scalar_element_kind(*inner).ok_or_else(|| {
                            crate::lower::decline_not_yet!(
                                "struct_json_nested_list_kind",
                                "struct json nested list kind"
                            )
                        })?;
                        let kind = self.builder.ins().iconst(types::I32, kind);
                        self.call_runtime(&abi::DYN_NESTED_SCALAR_LIST, &[entry, kind])?
                    }
                    _ => {
                        let kind = self.scalar_element_kind(*element).ok_or_else(|| {
                            crate::lower::decline_not_yet!(
                                "struct_json_list_kind",
                                "struct json list kind"
                            )
                        })?;
                        let kind = self.builder.ins().iconst(types::I32, kind);
                        self.call_runtime(&abi::DYN_SCALAR_LIST, &[entry, kind])?
                    }
                }
                .ok_or_else(|| Decline::new("struct json list result"))?;
                // A null list is a missing entry or a wrong payload/element. Valor supplies the
                // empty collection default for absence; json requires every declared field.
                let null = self.builder.ins().icmp(IntCC::Equal, list, zero_bits);
                let empty = self
                    .call_runtime(&abi::LIST_NEW, &[])?
                    .ok_or_else(|| Decline::new("struct json empty list result"))?;
                let bits = self.builder.ins().select(null, empty, list);
                let failure = if json_origin {
                    null
                } else {
                    self.builder.ins().band(null, not_absent)
                };
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
                Ok((bits, tag, failure))
            }
            Type::Map(key, value) if json_origin => {
                let Type::Struct(def) = resolve(self.state.input.types, *value) else {
                    return Err(crate::lower::decline_not_yet!(
                        "struct_json_map_value_kind",
                        "struct json map value kind"
                    ));
                };
                if !matches!(
                    resolve(self.state.input.types, *key),
                    Type::Primitive(Primitive::String | Primitive::Ascii)
                ) {
                    return Err(crate::lower::decline_not_yet!(
                        "struct_json_map_key_kind",
                        "struct json map key kind"
                    ));
                }
                let (name, schema) = self.json_record_schema(*def)?;
                let map = self
                    .call_runtime(&abi::DYN_JSON_RECORD_MAP, &[entry, name, schema])?
                    .ok_or_else(|| Decline::new("struct json record map result"))?;
                let null = self.builder.ins().icmp(IntCC::Equal, map, zero_bits);
                let flag = self.builder.ins().iconst(types::I32, 0);
                let empty = self
                    .call_runtime(&abi::MAP_NEW, &[flag])?
                    .ok_or_else(|| Decline::new("struct json empty record map result"))?;
                let bits = self.builder.ins().select(null, empty, map);
                let failed = if json_origin {
                    null
                } else {
                    self.builder.ins().band(null, not_absent)
                };
                let tag = self.builder.ins().iconst(types::I32, abi::TAG_MAP);
                Ok((bits, tag, failed))
            }
            _ => Err(crate::lower::decline_not_yet!(
                "struct_json_field_kind",
                "struct json field kind"
            )),
        }
    }

    /// Encode the scalar field shape needed to materialize JSON objects as records in collection
    /// fields. Lengths are hexadecimal byte counts so field names and JSON keys need no escaping.
    fn json_record_schema(&mut self, def: radix_hir::DefId) -> Lowered<(Value, Value)> {
        let meta = self.state.input.structs;
        let name = meta
            .names
            .get(&def)
            .cloned()
            .ok_or_else(|| Decline::new("struct json list record name"))?;
        let order = meta
            .order
            .get(&def)
            .ok_or_else(|| Decline::new("struct json record fields"))?;
        let fields = meta
            .fields
            .get(&def)
            .ok_or_else(|| Decline::new("struct json record field types"))?;
        let mut schema = String::new();
        for field in order {
            let field_ty = fields
                .get(field)
                .copied()
                .ok_or_else(|| Decline::new("struct json record field type"))?;
            let kind = match resolve(self.state.input.types, field_ty.semantic_id()) {
                ty if super::is_trapping_i64(ty) => 'i',
                ty if super::is_trapping_u64(ty) => 'u',
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => 'd',
                Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => 'f',
                Type::Primitive(Primitive::Bool) => 'b',
                Type::Primitive(Primitive::String | Primitive::Ascii) => 's',
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "struct_json_record_field_kind",
                        "struct json record field kind"
                    ));
                }
            };
            let field_name = self.state.input.interner.resolve(*field);
            let json_key = meta
                .json_keys
                .get(&def)
                .and_then(|keys| keys.get(field))
                .map_or(field_name, String::as_str);
            schema.push(kind);
            write!(schema, "{:08x}{:08x}", field_name.len(), json_key.len())
                .map_err(|_| Decline::new("struct json record schema"))?;
            schema.push_str(field_name);
            schema.push_str(json_key);
        }
        let name = self.text_literal(name.as_bytes())?;
        let schema = self.text_literal(schema.as_bytes())?;
        Ok((name, schema))
    }

    /// The `dyn_scalar_list` element kind (0 integer, 1 float, 2 boolean, 3 text) of a field
    /// typed as a list of that scalar, or `None` for any other field type.
    fn scalar_list_kind(&self, field_ty: TypeId) -> Option<i64> {
        let (Type::Array(element) | Type::BoundedArray { element, .. }) =
            resolve(self.state.input.types, field_ty)
        else {
            return None;
        };
        self.scalar_element_kind(*element)
    }

    /// The element kind for the scalar families supported by dynamic-list materialization.
    pub(super) fn scalar_element_kind(&self, element: TypeId) -> Option<i64> {
        match resolve(self.state.input.types, element) {
            ty if super::is_trapping_i64(ty) => Some(0),
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some(1),
            Type::Primitive(Primitive::Bool) => Some(2),
            Type::Primitive(Primitive::String | Primitive::Ascii) => Some(3),
            Type::Array(_) | Type::BoundedArray { .. } | Type::Struct(_) => Some(4),
            _ => None,
        }
    }

    /// Read an open-data box as a json document: the same box, once the runtime has checked it
    /// holds only finite numbers under any RFC 8259 root, otherwise a conversion failure.
    ///
    /// The caller establishes a `value` source and a `json` destination. Both are the one boxed
    /// representation, so a document passes through unchanged.
    ///
    /// # Errors
    ///
    /// Import/result and unsupported error-channel failures return `Decline` during emission.
    pub(super) fn open_json_convert(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        variable: Variable,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = match (&conversion.recovery, region) {
            (Some(operand), None) => Some(self.scalar(operand)?),
            _ => None,
        };
        let valid = self
            .call_runtime(&abi::DYN_JSON, &[value])?
            .ok_or_else(|| Decline::new("open json result"))?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, valid, zero);
        let converted = self.finish_conversion(
            value,
            Some((failed, Failure::conversion("Failed", "valor", "json"))),
            recovery,
            Rep::Opt,
            region,
        )?;
        self.builder.def_var(variable, converted);
        Ok(())
    }

    /// Encode the first explicit byte-order hint as ABI bit zero: big endian is 1, little is 0.
    ///
    /// Unrecognized hints are skipped. No recognized hint declines with the caller's shape text;
    /// byte-oriented conversions deliberately have no implicit host-endian default.
    pub(super) fn byte_order_flag(
        &self,
        conversion: &MirConversion,
        missing_hint: &'static str,
    ) -> Lowered<i64> {
        conversion
            .params
            .iter()
            .find_map(|param| match self.state.input.interner.resolve(*param) {
                "be" => Some(1),
                "le" => Some(0),
                _ => None,
            })
            .ok_or_else(|| Decline::new(missing_hint))
    }

    /// Emit regrouping between bit widths, treating a null runtime result as length failure.
    ///
    /// `from`/`to` are bits per element and `kind` is the target kind code from `Seq::Rewidth`.
    /// Byte order is mandatory only when the width changes: an equal-width reinterpretation has
    /// one byte per element on both sides, so the hint cannot affect its pattern. The returned
    /// list handle may be zero on the failing path and must pass through `finish_conversion`
    /// before use; missing hints/imports/results decline.
    fn sequence_rewidth(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        source_rep: Rep,
        from: u32,
        to: u32,
        kind: i64,
    ) -> Lowered<SequenceValue> {
        let target_rep = rep_of(self.state.input.types, conversion.target_ty)?;
        if source_rep == Rep::PackedBytes && target_rep == Rep::PackedBytes && from == 8 && to == 8
        {
            let cloned = self
                .call_runtime(&abi::PACKED_BYTE_LIST_CLONE, &[value])?
                .ok_or_else(|| Decline::new("packed byte list clone result"))?;
            return Ok((cloned, None, Rep::PackedBytes));
        }
        Ok({
            let big = if from == to {
                0
            } else {
                self.byte_order_flag(conversion, "list regroup without a byte order")?
            };
            let from = self.builder.ins().iconst(types::I32, i64::from(from));
            let to = self.builder.ins().iconst(types::I32, i64::from(to));
            let flags = self.builder.ins().iconst(types::I32, big | (kind << 1));
            let regrouped = if source_rep == Rep::PackedBytes {
                self.call_runtime(&abi::PACKED_BYTE_LIST_REWIDTH, &[value, to, flags])?
            } else {
                self.call_runtime(&abi::LIST_REWIDTH, &[value, from, to, flags])?
            }
            .ok_or_else(|| Decline::new("regroup result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::Equal, regrouped, zero);
            let (regrouped, out_rep) = if target_rep == Rep::PackedBytes {
                let good = self.builder.create_block();
                let bad = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.append_block_param(done, types::I64);
                self.builder.ins().brif(failed, bad, &[], good, &[]);
                self.builder.switch_to_block(good);
                let packed = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_FROM_LIST, &[regrouped])?
                    .ok_or_else(|| Decline::new("packed rewidth result"))?;
                self.builder
                    .ins()
                    .jump(done, &[cranelift_codegen::ir::BlockArg::Value(packed)]);
                self.builder.switch_to_block(bad);
                self.builder
                    .ins()
                    .jump(done, &[cranelift_codegen::ir::BlockArg::Value(zero)]);
                self.builder.switch_to_block(done);
                (self.builder.block_params(done)[0], Rep::PackedBytes)
            } else {
                (regrouped, Rep::List)
            };
            (
                regrouped,
                Some((
                    failed,
                    Failure::Site {
                        message: trap_text::BITS_LIST_LENGTH_MISMATCH,
                        variant: "Failed",
                        from: "bits list",
                        to: "bits list",
                    },
                )),
                out_rep,
            )
        })
    }

    /// Decode bytes into an integer or `f64` carrier, reporting exact-length mismatch separately.
    /// (Implementation in `convert_bytes.rs`.)
    fn sequence_read_scalar(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        source_rep: Rep,
        bytes: u32,
        signed: bool,
        float: bool,
    ) -> Lowered<SequenceValue> {
        self.sequence_read_scalar_flags(conversion, value, source_rep, bytes, signed, float, 0)
    }

    fn sequence_view_read_scalar(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        bytes: u32,
        signed: bool,
        float: bool,
    ) -> Lowered<SequenceValue> {
        self.sequence_view_read_scalar_flags(conversion, value, bytes, signed, float, 0)
    }

    /// The view type's statically known window length as a constant, or a decline.
    ///
    /// The byte-view helpers read the declared window, so a length the instantiated type does not
    /// pin down cannot be emitted.
    fn static_byte_view_size(
        &mut self,
        conversion: &MirConversion,
        shape: &'static str,
    ) -> Lowered<Value> {
        let size = self.static_byte_view_len(conversion, shape)?;
        let size = i64::try_from(size).map_err(|_| Decline::new(shape))?;
        Ok(self.builder.ins().iconst(types::I64, size))
    }

    /// The view type's statically known window length, or a decline when it is symbolic.
    pub(super) fn static_byte_view_len(
        &mut self,
        conversion: &MirConversion,
        shape: &'static str,
    ) -> Lowered<u64> {
        byte_view_size(self.state.input.types, conversion.source_ty.semantic_id())
            .ok_or_else(|| Decline::new(shape))
    }

    fn sequence_write_scalar(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        bytes: u32,
        float: bool,
    ) -> Lowered<SequenceValue> {
        self.sequence_write_scalar_flags(conversion, value, bytes, float, 0)
    }

    /// Reuse a text handle, adding a failure flag unless its length equals the exact capacity.
    ///
    /// Uses byte length for `ascii[N]` and Unicode scalar count for `string[N]`. Does not
    /// truncate or allocate a replacement. A capacity outside `i64` or a runtime import/result
    /// failure declines instead of narrowing the bound.
    fn sequence_bound_text(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        capacity: u64,
    ) -> Lowered<SequenceValue> {
        let is_ascii = matches!(
            resolve(self.state.input.types, conversion.target_ty.semantic_id()),
            Type::BoundedAscii { .. }
        );
        let failure = if is_ascii {
            Failure::Site {
                message: "ascii to bounded ascii conversion failed",
                variant: "Failed",
                from: "ascii",
                to: "bounded ascii",
            }
        } else {
            Failure::Site {
                message: trap_text::TEXTUS_TO_BOUNDED_TEXTUS_FAILED,
                variant: "Failed",
                from: label::TEXT,
                to: label::TEXT,
            }
        };
        let len_symbol = if is_ascii {
            &abi::TEXT_BYTE_LEN
        } else {
            &abi::TEXT_LEN
        };
        Ok({
            let length = self
                .call_runtime(len_symbol, &[value])?
                .ok_or_else(|| Decline::new("length result"))?;
            let bound = self.builder.ins().iconst(
                types::I64,
                i64::try_from(capacity).map_err(|_| Decline::new("capacity"))?,
            );
            let mismatch = self.builder.ins().icmp(IntCC::NotEqual, length, bound);
            (value, Some((mismatch, failure)), Rep::Text)
        })
    }

    /// Emit fixed-width zero-padded integer digits using a required binary/octal/hexadecimal hint.
    ///
    /// A null runtime text handle becomes a conversion failure; the integer's value is checked by
    /// the runtime. A negative source keeps its own trap identity (`ascii_pack_negative_source`),
    /// as on the runner: it fails before any width check, and a `⊥` recovery covers both identities.
    /// Missing radix, a capacity outside `i64`, or runtime emission failures decline.
    fn sequence_pack(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        capacity: u64,
    ) -> Lowered<SequenceValue> {
        Ok({
            let radix = conversion
                .params
                .iter()
                .find_map(|param| match self.state.input.interner.resolve(*param) {
                    "hex" => Some(16),
                    "bin" => Some(2),
                    "oct" => Some(8),
                    _ => None,
                })
                .ok_or_else(|| Decline::new("ascii pack without a radix"))?;
            let width = self.builder.ins().iconst(
                types::I64,
                i64::try_from(capacity).map_err(|_| Decline::new("capacity"))?,
            );
            let radix = self.builder.ins().iconst(types::I32, radix);
            let inf = matches!(
                resolve(self.state.input.types, conversion.source_ty.semantic_id()),
                Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
            );
            // EDGE: every non-inf source rides the signed `i64` carrier (`u64` has no pack
            // plan; its high bit would otherwise read as a sign), so one signed compare
            // names a negative source; an inf answers through its runtime predicate.
            let negative = if inf {
                self.call_runtime(&abi::INF_NEGATIVE, &[value])?
                    .ok_or_else(|| Decline::new("inf negative result"))?
            } else {
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().icmp(IntCC::SignedLessThan, value, zero)
            };
            let pack_symbol = if inf { &abi::INF_PACK } else { &abi::TEXT_PACK };
            let packed = self
                .call_runtime(pack_symbol, &[value, width, radix])?
                .ok_or_else(|| Decline::new("pack result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let overflow = self.builder.ins().icmp(IntCC::Equal, packed, zero);
            let failed = self.builder.ins().bor(negative, overflow);
            let from = if inf { "inf" } else { label::INT };
            if self.abi.error_exit().conversion_family().is_some() {
                return Ok((
                    packed,
                    Some((failed, Failure::conversion("OutOfRange", from, "ascii"))),
                    Rep::Text,
                ));
            }
            let message = {
                let negative_text =
                    self.text_literal(trap_text::ASCII_PACK_NEGATIVE_SOURCE.as_bytes())?;
                let overflow_text =
                    self.text_literal(trap_text::ASCII_PACK_WIDTH_OVERFLOW.as_bytes())?;
                self.builder
                    .ins()
                    .select(negative, negative_text, overflow_text)
            };
            (
                packed,
                Some((failed, Failure::Message(message, from, "ascii"))),
                Rep::Text,
            )
        })
    }

    /// Emit a packed byte-list length failure flag for an inclusive range.
    pub(super) fn outside_ranged_packed_length(
        &mut self,
        list: Value,
        min: u64,
        max: Option<u64>,
    ) -> Lowered<Option<(Value, Failure)>> {
        let length = self.inline_packed_byte_list_len(list)?;
        self.outside_ranged_from_length(length, min, max)
    }

    /// Emit a list-length failure flag for an inclusive range.
    pub(super) fn outside_ranged_length(
        &mut self,
        list: Value,
        min: u64,
        max: Option<u64>,
    ) -> Lowered<Option<(Value, Failure)>> {
        let length = self
            .call_runtime(&abi::LIST_LEN, &[list])?
            .ok_or_else(|| Decline::new("length result"))?;
        self.outside_ranged_from_length(length, min, max)
    }

    fn outside_ranged_from_length(
        &mut self,
        length: Value,
        min: u64,
        max: Option<u64>,
    ) -> Lowered<Option<(Value, Failure)>> {
        let below = if min > i64::MAX as u64 {
            Some(self.builder.ins().iconst(types::I8, 1))
        } else if min == 0 {
            None
        } else {
            let bound = self
                .builder
                .ins()
                .iconst(types::I64, i64::try_from(min).unwrap_or(i64::MAX));
            Some(
                self.builder
                    .ins()
                    .icmp(IntCC::SignedLessThan, length, bound),
            )
        };
        let above = max
            .and_then(|bound| i64::try_from(bound).ok())
            .map(|bound| {
                let bound = self.builder.ins().iconst(types::I64, bound);
                self.builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, length, bound)
            });
        let failed = match (below, above) {
            (Some(below), Some(above)) => self.builder.ins().bor(below, above),
            (Some(failed), None) | (None, Some(failed)) => failed,
            (None, None) => return Ok(None),
        };
        Ok(Some((
            failed,
            Failure::conversion("Failed", "lista", "ranged lista"),
        )))
    }

    /// Emit a packed byte-list length failure flag for a literal bound; `None` means unbounded.
    pub(super) fn over_packed_capacity(
        &mut self,
        list: Value,
        capacity: Option<u64>,
        failure: Failure,
    ) -> Lowered<Option<(Value, Failure)>> {
        let Some(capacity) = capacity else {
            return Ok(None);
        };
        let length = self.inline_packed_byte_list_len(list)?;
        let bound = self.builder.ins().iconst(
            types::I64,
            i64::try_from(capacity).map_err(|_| Decline::new("capacity"))?,
        );
        let over = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, length, bound);
        Ok(Some((over, failure)))
    }

    /// Emit a list-length failure flag for a literal bound; `None` means an unbounded target.
    ///
    /// Capacity counts elements and must fit `i64`. `Some` contains an `i8` failure flag and its
    /// deferred message source; it does not mean this particular list is known to be overlong.
    ///
    /// # Errors
    ///
    /// An unrepresentable bound or missing runtime length result declines compilation. An overlong
    /// list instead sets the generated flag and is handled by the caller's recovery/error route.
    pub(super) fn over_capacity(
        &mut self,
        list: Value,
        capacity: Option<u64>,
        failure: Failure,
    ) -> Lowered<Option<(Value, Failure)>> {
        let Some(capacity) = capacity else {
            return Ok(None);
        };
        let length = self
            .call_runtime(&abi::LIST_LEN, &[list])?
            .ok_or_else(|| Decline::new("length result"))?;
        let bound = self.builder.ins().iconst(
            types::I64,
            i64::try_from(capacity).map_err(|_| Decline::new("capacity"))?,
        );
        let over = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, length, bound);
        Ok(Some((over, failure)))
    }

    /// Emit a scalar payload plus an optional failure flag/message, without choosing recovery.
    ///
    /// `plan` must be an admitted pair and `value` must match its source carrier. The payload is
    /// defined even on failure, but only `finish_conversion` decides whether it may be used.
    /// `None` means the operation has no conversion failure test. Unsupported pairs or runtime
    /// emission errors decline rather than returning a generated failure.
    fn numeric_value(
        &mut self,
        plan: Plan,
        conversion: &MirConversion,
        value: Value,
        wide: bool,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        if plan.source == Num::Inf && plan.target == Num::Inf {
            return Ok((value, None));
        }
        if let (Num::Int(from), Num::Int(to)) = (plan.source, plan.target) {
            if conversion.flavor == radix_mir::MirConversionFlavor::Shaped {
                return self.shaped_int_to_int(from, to, value);
            }
            return self.int_to_int(from, to, value);
        }
        let source = plan.source.bare_float();
        let target = plan.target.bare_float();
        let saturating_param_target = matches!(
            plan.target,
            Num::PolicyFloat(FloatPolicy::Saturating, NumericWidth::FloatBits(_))
                | Num::RangedFloat(FloatPolicy::Saturating, NumericWidth::FloatBits(_), ..)
        );
        let (converted, failed) = match (source, target) {
            (Num::Int(from), Num::Float(width)) => {
                let (widened, failed) =
                    self.convert_int_float(value, width, from.width == NumericWidth::U64);
                let rounded = if matches!(
                    plan.target,
                    Num::PolicyFloat(FloatPolicy::Saturating, NumericWidth::FloatBits(_))
                        | Num::RangedFloat(FloatPolicy::Saturating, NumericWidth::FloatBits(_), ..)
                ) {
                    widened
                } else if let NumericWidth::FloatBits(format) = width {
                    self.round_param_float(widened, format)?
                } else {
                    widened
                };
                (rounded, failed)
            }
            (Num::Bool, Num::Float(_)) => {
                let wide = self.builder.ins().uextend(types::I64, value);
                (self.builder.ins().fcvt_from_sint(types::F64, wide), None)
            }
            (Num::Bool, Num::Int(_)) => (self.builder.ins().uextend(types::I64, value), None),
            (Num::Float(_), Num::Float(width)) => {
                // Saturating parameterized float targets apply `saturating_round` on the raw
                // value downstream so out-of-domain finite values clamp instead of turning NaN.
                if matches!(
                    plan.target,
                    Num::PolicyFloat(FloatPolicy::Saturating, NumericWidth::FloatBits(_))
                        | Num::RangedFloat(FloatPolicy::Saturating, NumericWidth::FloatBits(_), ..)
                ) {
                    (value, None)
                } else {
                    // Each narrow format rounds at its declared width before it reaches the f64 carrier.
                    (self.round_float_width(value, width)?, None)
                }
            }
            (Num::Nil, Num::Dyn) => (value, None),
            (Num::Float(_), Num::Int(to)) => self.float_to_int(conversion, to, value)?,
            (Num::Text, Num::Int(to)) => self.text_to_int(conversion, to, value)?,
            (
                Num::Int(_) | Num::Float(_) | Num::Bool | Num::Text | Num::ScalarText { .. },
                Num::Dyn,
            ) => self.box_numeric_scalar(plan, value)?,
            (Num::Dyn, target)
                if matches!(target, Num::Int(_) | Num::Float(_) | Num::Bool | Num::Text) =>
            {
                let unboxed = self.unbox_numeric_scalar(value, target)?;
                if target == Num::Text
                    && matches!(
                        resolve(self.state.input.types, conversion.target_ty.semantic_id()),
                        Type::Primitive(Primitive::Ascii)
                    )
                {
                    self.narrow_unboxed_text_to_ascii(unboxed)?
                } else {
                    unboxed
                }
            }
            (Num::Text | Num::ScalarText { .. }, Num::Ins(code)) => {
                self.convert_text_ins(value, code)?
            }
            (Num::Int(_), Num::Ins(code)) => self.convert_int_ins(value, code)?,
            (Num::Ins(_), Num::Ins(code)) => self.convert_ins_ins(value, code)?,
            (Num::Ins(_), Num::Int(to)) => self.convert_ins_int(value, to, wide)?,
            (Num::Ins(_), Num::Dyn) => self.convert_ins_dyn(value)?,
            (Num::Dyn, Num::Ins(code)) => self.convert_dyn_ins(value, code)?,
            (Num::Float(_), Num::Inf) => self.convert_float_inf(conversion, value)?,
            (Num::Dec(_), Num::Inf) => self.convert_dec_inf(conversion, value)?,
            (Num::Int(_), Num::Inf) => self.convert_int_inf(value)?,
            (Num::Inf, Num::Float(width)) => {
                let code = match width {
                    NumericWidth::F32 => 1,
                    NumericWidth::F16 => 2,
                    NumericWidth::BF16 => 3,
                    _ => 0,
                };
                let code = self.builder.ins().iconst(types::I32, code);
                let float = self
                    .call_runtime(&abi::INF_FLOAT, &[value, code])?
                    .ok_or_else(|| Decline::new("inf float result"))?;
                (float, None)
            }
            (Num::Text | Num::ScalarText { .. }, Num::Inf) => {
                self.text_to_inf(conversion, value)?
            }
            (Num::Inf, Num::Int(to)) => self.convert_inf_int(value, to, wide)?,
            (Num::Inf, Num::Text) => (
                self.call_runtime(&abi::INF_TEXT, &[value])?
                    .ok_or_else(|| Decline::new("inf text result"))?,
                None,
            ),
            (Num::Inf, Num::Dec(width)) => self.convert_inf_dec(value, width)?,
            (Num::Inf, Num::Dyn) => self.convert_inf_dyn(value)?,
            (Num::Dyn, Num::Inf) => self.convert_dyn_inf(value)?,
            (Num::Int(_), Num::Dec(width)) => {
                self.decimal_in_width(&abi::DEC_FROM_INT, &abi::DEC_FROM_INT_WS, value, width)?
            }
            (Num::Float(_), Num::Dec(width)) => {
                self.decimal_in_width(&abi::DEC_FROM_FLOAT, &abi::DEC_FROM_FLOAT_WS, value, width)?
            }
            (Num::Text | Num::ScalarText { .. }, Num::Dec(width)) => {
                self.decimal_in_width(&abi::DEC_FROM_TEXT, &abi::DEC_FROM_TEXT_WS, value, width)?
            }
            (Num::Dec(_), Num::Dec(width)) => self.convert_dec_dec(value, width)?,
            (Num::Dec(_), Num::Float(width)) => {
                // Saturating parameterized targets round once, downstream, after clamping.
                let width = if saturating_param_target {
                    NumericWidth::F64
                } else {
                    width
                };
                self.convert_dec_float(value, width)?
            }
            (Num::Dec(_), Num::Int(to)) => self.convert_dec_int(conversion, value, to)?,
            (Num::Text | Num::ScalarText { .. }, Num::Regex) => self.convert_text_regex(value)?,
            (Num::Text | Num::ScalarText { .. }, Num::ScalarText { ascii }) => {
                self.convert_text_char(value, ascii)?
            }
            (Num::Int(_), Num::ScalarText { ascii }) => {
                self.convert_int_char(conversion, value, ascii)?
            }
            (Num::ScalarText { .. }, Num::Int(to)) => {
                self.convert_char_int(conversion, to, value)?
            }
            (Num::Text | Num::ScalarText { .. }, Num::Float(width)) => {
                let (parsed, failure) = self.convert_text_float(value)?;
                // Parsing produces f64 first; any narrowing is a separate round trip through
                // f32 here, rather than a parse directly into the target's format.
                // Saturating parameterized targets clamp before their single rounding
                // downstream, so a value the bare format cannot encode does not become NaN.
                if saturating_param_target {
                    (parsed, failure)
                } else {
                    (self.round_float_width(parsed, width)?, failure)
                }
            }
            (Num::Int(_), Num::Bool) => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                (self.builder.ins().icmp(IntCC::NotEqual, value, zero), None)
            }
            (Num::Float(_), Num::Bool) => self.convert_float_bool(value),
            (Num::Text | Num::ScalarText { .. }, Num::Bool) => self.convert_text_bool(value)?,
            (Num::Int(_), Num::Bits(width)) => (self.mask_pattern(value, width), None),
            (Num::Bits(from), Num::Bits(to)) if from == to => (value, None),
            (Num::Bits(width), Num::Int(to)) => {
                self.convert_bits_numeric(conversion, value, to, width, wide)?
            }
            (Num::Float(NumericWidth::F16), Num::Bits(_)) => self.convert_float_bits_half(value)?,
            (Num::Bits(_), Num::Float(NumericWidth::F16)) => self.convert_bits_float_half(value)?,
            (Num::Float(NumericWidth::FloatBits(format)), Num::Bits(_)) => {
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(format));
                let bits = self
                    .call_runtime(&abi::PARAM_FLOAT_TO_BITS, &[value, fmt])?
                    .ok_or_else(|| Decline::new("param float to bits result"))?;
                (bits, None)
            }
            (Num::Bits(_), Num::Float(NumericWidth::FloatBits(format))) => {
                let fmt = self
                    .builder
                    .ins()
                    .iconst(types::I32, Self::pack_float_format(format));
                let float = self
                    .call_runtime(&abi::PARAM_FLOAT_FROM_BITS, &[value, fmt])?
                    .ok_or_else(|| Decline::new("param float from bits result"))?;
                (float, None)
            }
            (Num::Float(_), Num::Bits(width)) => self.convert_float_bits(value, width),
            (Num::Bits(width), Num::Float(_)) => self.convert_bits_float(value, width),
            (Num::Dec(decimal), Num::Bits(_)) => {
                let fmt = decimal
                    .decimal_format()
                    .ok_or_else(|| Decline::new("decimal format for bitcast"))?;
                let bits = self.builder.ins().iconst(types::I32, i64::from(fmt.bits()));
                let scale = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(fmt.scale()));
                let raw = self
                    .call_runtime(&abi::DEC_TO_BITS_WS, &[value, bits, scale])?
                    .ok_or_else(|| Decline::new("decimal to bits result"))?;
                (raw, None)
            }
            (Num::Bits(_), Num::Dec(decimal)) => {
                let fmt = decimal
                    .decimal_format()
                    .ok_or_else(|| Decline::new("decimal format for bitcast"))?;
                let bits = self.builder.ins().iconst(types::I32, i64::from(fmt.bits()));
                let scale = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(fmt.scale()));
                let dec = self
                    .call_runtime(&abi::DEC_FROM_BITS_WS, &[value, bits, scale])?
                    .ok_or_else(|| Decline::new("bits to decimal result"))?;
                (dec, None)
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "explicit_numeric_conversion",
                    "explicit numeric conversion"
                ));
            }
        };
        self.apply_float_conversion_policy(plan.target, converted, failed)
    }

    /// Convert a signed integer carrier to a float, rounding directly to `f32` for an `F32` target.
    ///
    /// Converting first to `f64` then narrowing could round twice; direct conversion avoids that
    /// for `F32`. Other target widths currently use the `f64` conversion here. No failure flag.
    fn convert_int_float(
        &mut self,
        value: Value,
        width: NumericWidth,
        unsigned: bool,
    ) -> (Value, Option<(Value, Failure)>) {
        let convert = |this: &mut Self, target| {
            if unsigned {
                this.builder.ins().fcvt_from_uint(target, value)
            } else {
                this.builder.ins().fcvt_from_sint(target, value)
            }
        };
        let widened = match width {
            NumericWidth::F32 => {
                // Rounded once, nearest-even, straight from the integer.
                let narrow = convert(self, types::F32);
                self.builder.ins().fpromote(types::F64, narrow)
            }
            NumericWidth::F16 => self.convert_int_exact_for_narrow_float(value, unsigned, 10),
            NumericWidth::BF16 => self.convert_int_exact_for_narrow_float(value, unsigned, 7),
            NumericWidth::FloatBits(format) => {
                self.convert_int_exact_for_narrow_float(value, unsigned, format.mant_bits())
            }
            _ => convert(self, types::F64),
        };
        (widened, None)
    }

    /// Parse an instant at precision `code` (seconds through nanoseconds); null signals failure.
    fn convert_text_ins(
        &mut self,
        value: Value,
        code: i64,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let code = self.builder.ins().iconst(types::I32, code);
            let instant = self
                .call_runtime(&abi::INS_PARSE, &[value, code])?
                .ok_or_else(|| Decline::new("instant result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::Equal, instant, zero);
            (
                instant,
                Some((failed, Failure::conversion("Failed", "textus", "instans"))),
            )
        })
    }

    /// Emit an epoch-count instant at precision `code`, with no generated failure check.
    fn convert_int_ins(
        &mut self,
        value: Value,
        code: i64,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let code = self.builder.ins().iconst(types::I32, code);
            let instant = self
                .call_runtime(&abi::INS_FROM_EPOCH, &[value, code])?
                .ok_or_else(|| Decline::new("instant result"))?;
            (instant, None)
        })
    }

    /// Retag an instant's precision through the runtime, truncating when narrowing precision.
    fn convert_ins_ins(
        &mut self,
        value: Value,
        code: i64,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let code = self.builder.ins().iconst(types::I32, code);
            let instant = self
                .call_runtime(&abi::INS_RETAG, &[value, code])?
                .ok_or_else(|| Decline::new("instant result"))?;
            (instant, None)
        })
    }

    /// Ask the runtime to box an instant as open data, without a conversion failure flag.
    fn convert_ins_dyn(&mut self, value: Value) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let boxed = self
                .call_runtime(&abi::INS_BOX, &[value])?
                .ok_or_else(|| Decline::new("open data result"))?;
            (boxed, None)
        })
    }

    /// Convert open data to an instant at precision `code`; a null result becomes failure.
    fn convert_dyn_ins(
        &mut self,
        value: Value,
        code: i64,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let code = self.builder.ins().iconst(types::I32, code);
            let instant = self
                .call_runtime(&abi::INS_UNBOX, &[value, code])?
                .ok_or_else(|| Decline::new("instant result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::Equal, instant, zero);
            (
                instant,
                Some((failed, Failure::conversion("Failed", "valor", "instans"))),
            )
        })
    }

    /// Convert a rounded binary float to an unbounded integer using the runtime's exact bignum path.
    fn convert_float_inf(
        &mut self,
        conversion: &MirConversion,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let mode = match self.rounding_mode(&conversion.params) {
                Rounding::Floor => 0,
                Rounding::Ceil => 1,
                Rounding::HalfEven => 2,
                Rounding::Trunc => 3,
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            let integer = self
                .call_runtime(&abi::INF_FROM_FLOAT, &[value, mode])?
                .ok_or_else(|| Decline::new("inf float result"))?;
            let status = self.parse_status()?;
            let zero = self.builder.ins().iconst(types::I32, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
            (integer, Some((failed, Failure::Code(status))))
        })
    }

    /// Round an exact decimal by its conversion clause directly into an unbounded integer.
    fn convert_dec_inf(
        &mut self,
        conversion: &MirConversion,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let mode = match self.rounding_mode_or(&conversion.params, Rounding::HalfEven) {
            Rounding::Floor => 0,
            Rounding::Ceil => 1,
            Rounding::HalfEven => 2,
            Rounding::Trunc => 3,
        };
        let mode = self.builder.ins().iconst(types::I32, mode);
        let big = self
            .call_runtime(&abi::INF_FROM_DEC, &[value, mode])?
            .ok_or_else(|| Decline::new("decimal inf result"))?;
        let status = self.parse_status()?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
        Ok((big, Some((failed, Failure::Code(status)))))
    }

    /// Allocate an unbounded-integer handle from a signed carrier, with no range failure.
    fn convert_int_inf(&mut self, value: Value) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            // An exact `u64` arrives as `I128`: its high half is nonzero past `i64::MAX`.
            let big = if self.is_wide(value) {
                let (low, high) = self.split_wide(value);
                self.call_runtime(&abi::INF_WIDE, &[low, high])?
            } else {
                self.call_runtime(&abi::INF_INT, &[value])?
            }
            .ok_or_else(|| Decline::new("inf result"))?;
            (big, None)
        })
    }

    /// Convert an integer-valued inf to a stored decimal; overflow and parse failures are recoverable.
    fn convert_inf_dec(
        &mut self,
        value: Value,
        width: NumericWidth,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let text = self
            .call_runtime(&abi::INF_TEXT, &[value])?
            .ok_or_else(|| Decline::new("inf text result"))?;
        self.decimal_in_width(&abi::DEC_FROM_TEXT, &abi::DEC_FROM_TEXT_WS, text, width)
    }

    /// Narrow an unbounded integer under target bounds, reading failure from runtime status.
    ///
    /// Capture status immediately after conversion, before another status-setting call.
    fn convert_inf_int(
        &mut self,
        value: Value,
        to: IntKind,
        wide: bool,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        if matches!(to.policy, IntPolicy::Wrap | IntPolicy::Saturate) {
            return self.convert_inf_word(value, to, wide);
        }
        Ok({
            let (integer, status) = if to.width == NumericWidth::U64 {
                let integer = self
                    .call_runtime(&abi::INF_TO_U64, &[value])?
                    .ok_or_else(|| Decline::new("inf unsigned integer result"))?;
                let status = self.parse_status()?;
                let integer = if wide {
                    self.builder.ins().uextend(types::I128, integer)
                } else {
                    integer
                };
                (integer, status)
            } else {
                let low = self.builder.ins().iconst(types::I64, to.low);
                let high = self.builder.ins().iconst(types::I64, to.high);
                let integer = self
                    .call_runtime(&abi::INF_TO_INT, &[value, low, high])?
                    .ok_or_else(|| Decline::new("inf integer result"))?;
                let status = self.parse_status()?;
                (integer, status)
            };
            let zero = self.builder.ins().iconst(types::I32, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
            (integer, Some((failed, Failure::Code(status))))
        })
    }

    /// The inf store into a word or ranged slot: the destination's own wrap or
    /// clamp, lowered with the exact rows of [`Self::convert_inf_word`]. Neither
    /// policy fails, so the store carries no failure edge; a trapping range has
    /// no landing row and declines like the Rust target's not-yet row.
    pub(super) fn inf_word_store(
        &mut self,
        target: TypeId,
        value: Value,
        wide: bool,
    ) -> Lowered<Value> {
        let Some(kind) = int_kind(self.state.input.types, target) else {
            return Err(Decline::new("inf store range"));
        };
        let (converted, failure) = self.convert_inf_word(value, kind, wide)?;
        debug_assert!(failure.is_none(), "a wrap or clamp inf store cannot fail");
        Ok(converted)
    }

    /// Reduce or clamp an unbounded integer into a word target; neither policy fails.
    ///
    /// A wrapping target keeps the low `width` bits of the exact value (the floor remainder
    /// modulo `2^width`), then applies the signed or unsigned cell reduction. A saturating
    /// target compares against the cell bounds and picks the nearer one by sign.
    fn convert_inf_word(
        &mut self,
        value: Value,
        to: IntKind,
        wide: bool,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let integer = match to.policy {
            IntPolicy::Wrap => {
                let modulus = 1_i128 << int_bits(to.width);
                let modulus = self.wide_const(modulus);
                let (low, high) = self.split_wide(modulus);
                let modulus = self
                    .call_runtime(&abi::INF_WIDE, &[low, high])?
                    .ok_or_else(|| Decline::new("inf modulus result"))?;
                let code = self.builder.ins().iconst(types::I32, 4);
                let reduced = self
                    .call_runtime(&abi::INF_BINARY, &[value, modulus, code])?
                    .ok_or_else(|| Decline::new("inf wrapping result"))?;
                let integer = self
                    .call_runtime(&abi::INF_TO_U64, &[reduced])?
                    .ok_or_else(|| Decline::new("inf unsigned integer result"))?;
                let carrier = IntKind {
                    policy: IntPolicy::Trap,
                    width: NumericWidth::U64,
                    low: 0,
                    high: i64::MAX,
                    ranged: false,
                };
                self.int_to_int(carrier, to, integer)?.0
            }
            IntPolicy::Saturate => {
                let negative = self
                    .call_runtime(&abi::INF_NEGATIVE, &[value])?
                    .ok_or_else(|| Decline::new("inf sign result"))?;
                let zero_i8 = self.builder.ins().iconst(types::I8, 0);
                let is_negative = self.builder.ins().icmp(IntCC::NotEqual, negative, zero_i8);
                if to.width == NumericWidth::U64 {
                    let integer = self
                        .call_runtime(&abi::INF_TO_U64, &[value])?
                        .ok_or_else(|| Decline::new("inf unsigned integer result"))?;
                    let status = self.parse_status()?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    let out_of_range = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                    let low = self.builder.ins().iconst(types::I64, 0);
                    let high = self.builder.ins().iconst(types::I64, -1);
                    let bound = self.builder.ins().select(is_negative, low, high);
                    self.builder.ins().select(out_of_range, bound, integer)
                } else {
                    let low = self.builder.ins().iconst(types::I64, to.low);
                    let high = self.builder.ins().iconst(types::I64, to.high);
                    let integer = self
                        .call_runtime(&abi::INF_TO_INT, &[value, low, high])?
                        .ok_or_else(|| Decline::new("inf integer result"))?;
                    let status = self.parse_status()?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    let out_of_range = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                    let low = self.builder.ins().iconst(types::I64, to.low);
                    let high = self.builder.ins().iconst(types::I64, to.high);
                    let bound = self.builder.ins().select(is_negative, low, high);
                    self.builder.ins().select(out_of_range, bound, integer)
                }
            }
            IntPolicy::Trap => return Err(Decline::new("inf trapping conversion")),
        };
        let integer = if wide {
            self.builder.ins().uextend(types::I128, integer)
        } else {
            integer
        };
        Ok((integer, None))
    }

    /// Box an unbounded integer as open data through its dedicated runtime representation.
    fn convert_inf_dyn(&mut self, value: Value) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let boxed = self
                .call_runtime(&abi::INF_BOX, &[value])?
                .ok_or_else(|| Decline::new("open data result"))?;
            (boxed, None)
        })
    }

    /// Extract an unbounded integer from open data; a null result signals conversion failure.
    fn convert_dyn_inf(&mut self, value: Value) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let big = self
                .call_runtime(&abi::INF_UNBOX, &[value])?
                .ok_or_else(|| Decline::new("inf result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::Equal, big, zero);
            (
                big,
                Some((failed, Failure::conversion("Failed", "valor", "numerus"))),
            )
        })
    }

    /// Store an exact decimal at `width`'s scale/range; null reports an invalid store.
    fn convert_dec_dec(
        &mut self,
        value: Value,
        width: NumericWidth,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let stored = match width {
                NumericWidth::DecimalBits(fmt) => {
                    let bits = self.builder.ins().iconst(types::I32, i64::from(fmt.bits()));
                    let scale = self
                        .builder
                        .ins()
                        .iconst(types::I32, i64::from(fmt.scale()));
                    self.call_runtime(&abi::DEC_STORE_WS, &[value, bits, scale])?
                        .ok_or_else(|| Decline::new("decimal store result"))?
                }
                _ => self
                    .call_runtime(&abi::DEC_STORE, &[value])?
                    .ok_or_else(|| Decline::new("decimal store result"))?,
            };
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::Equal, stored, zero);
            (
                stored,
                Some((
                    failed,
                    Failure::conversion(
                        "OutOfRange",
                        primitive_site_name(Primitive::String)?,
                        primitive_site_name(Primitive::Int)?,
                    ),
                )),
            )
        })
    }

    /// Convert a decimal to an `f64` carrier, narrowing through `f32` for any non-`F64` target.
    ///
    /// The runtime receives only a narrow flag, not the declared width: `F16` and `BF16` are not
    /// rounded to their distinct formats on this path. There is no generated failure flag;
    /// runtime import/result failures return `Decline`.
    fn convert_dec_float(
        &mut self,
        value: Value,
        width: NumericWidth,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let narrow = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(width != NumericWidth::F64));
            let float = self
                .call_runtime(&abi::DEC_TO_FLOAT, &[value, narrow])?
                .ok_or_else(|| Decline::new("decimal float result"))?;
            (float, None)
        })
    }

    /// Convert decimal to an integer with explicit rounding, defaulting to half-even.
    ///
    /// Trapping cells retain the runtime's checked bounds. Saturating cells clamp an out-of-range
    /// rounded value by its sign; wrapping cells round into the i64 carrier before applying the
    /// target-width mask. Values outside the i64 carrier still take the named conversion failure.
    fn convert_dec_int(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        to: IntKind,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let mode = match self.rounding_mode_or(&conversion.params, Rounding::HalfEven) {
            Rounding::Floor => 0,
            Rounding::Ceil => 1,
            Rounding::HalfEven => 2,
            Rounding::Trunc => 3,
        };
        let mode = self.builder.ins().iconst(types::I32, mode);
        let (low_bound, high_bound) = if to.policy == IntPolicy::Wrap {
            (i64::MIN, i64::MAX)
        } else {
            (to.low, to.high)
        };
        let low = self.builder.ins().iconst(types::I64, low_bound);
        let high = self.builder.ins().iconst(types::I64, high_bound);
        let integer = self
            .call_runtime(&abi::DEC_TO_INT, &[value, mode, low, high])?
            .ok_or_else(|| Decline::new("decimal integer result"))?;
        let status = self.parse_status()?;
        let zero_status = self.builder.ins().iconst(types::I32, 0);
        let not_zero = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, status, zero_status);

        match to.policy {
            IntPolicy::Trap => Ok((integer, Some((not_zero, Failure::Code(status))))),
            IntPolicy::Wrap => {
                let from = IntKind {
                    policy: IntPolicy::Trap,
                    width: NumericWidth::I64,
                    low: i64::MIN,
                    high: i64::MAX,
                    ranged: false,
                };
                let (wrapped, _) = self.int_to_int(from, to, integer)?;
                Ok((wrapped, Some((not_zero, Failure::Code(status)))))
            }
            IntPolicy::Saturate => {
                let range_status = self.builder.ins().iconst(types::I32, 4);
                let out_of_range = self.builder.ins().icmp(IntCC::Equal, status, range_status);
                let low_integer = self.builder.ins().iconst(types::I64, to.low);
                let low_decimal = self
                    .call_runtime(&abi::DEC_INT, &[low_integer])?
                    .ok_or_else(|| Decline::new("decimal lower bound result"))?;
                let order = self
                    .call_runtime(&abi::DEC_COMPARE, &[value, low_decimal])?
                    .ok_or_else(|| Decline::new("decimal lower bound comparison result"))?;
                let zero_order = self.builder.ins().iconst(types::I32, 0);
                let negative = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedLessThan, order, zero_order);
                let low = self.builder.ins().iconst(types::I64, to.low);
                let high = self.builder.ins().iconst(types::I64, to.high);
                let bound = self.builder.ins().select(negative, low, high);
                let saturated = self.builder.ins().select(out_of_range, bound, integer);
                let one = self.builder.ins().iconst(types::I8, 1);
                let range_status_is_not_set = self.builder.ins().bxor(out_of_range, one);
                let failed = self.builder.ins().band(not_zero, range_status_is_not_set);
                Ok((saturated, Some((failed, Failure::Code(status)))))
            }
        }
    }

    /// Compile text as a regex, capturing the runtime error text alongside a null-result flag.
    ///
    /// Read the error handle immediately so later runtime calls cannot replace this failure's text.
    fn convert_text_regex(&mut self, value: Value) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let program = self
                .call_runtime(&abi::REGEX_COMPILE, &[value])?
                .ok_or_else(|| Decline::new("regex result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::Equal, program, zero);
            if self.abi.error_exit().conversion_family().is_some() {
                return Ok((
                    program,
                    Some((failed, Failure::conversion("Failed", label::TEXT, "regex"))),
                ));
            }
            let message = self
                .call_runtime(&abi::REGEX_ERROR, &[])?
                .ok_or_else(|| Decline::new("regex error result"))?;
            (
                program,
                Some((failed, Failure::Message(message, label::TEXT, "regex"))),
            )
        })
    }

    /// Require text containing one Unicode scalar (and single byte when targeting `ascii[1]`).
    fn convert_text_char(
        &mut self,
        value: Value,
        ascii: bool,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let letter = self
                .call_runtime(&abi::CHAR_FROM_TEXT, &[value])?
                .ok_or_else(|| Decline::new("letter result"))?;
            let (letter, mut failure) = self.letter_or_failure(letter, label::TEXT);
            if ascii {
                let byte_len = self
                    .call_runtime(&abi::TEXT_BYTE_LEN, &[value])?
                    .ok_or_else(|| Decline::new("byte length result"))?;
                let one = self.builder.ins().iconst(types::I64, 1);
                let not_ascii = self.builder.ins().icmp(IntCC::NotEqual, byte_len, one);
                if let Some((failed, info)) = failure.take() {
                    let combined = self.builder.ins().bor(failed, not_ascii);
                    failure = Some((combined, info));
                }
            }
            (letter, failure)
        })
    }

    /// Interpret an integer as a code point when hinted, otherwise as a decimal digit.
    ///
    /// Code-point targets into `ascii[1]` reject values above `127`.
    fn convert_int_char(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        ascii: bool,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let code_point = self.has_code_point_hint(&conversion.params);
            let symbol = if code_point {
                &abi::CHAR_FROM_CODE
            } else {
                &abi::CHAR_FROM_DIGIT
            };
            let letter = self
                .call_runtime(symbol, &[value])?
                .ok_or_else(|| Decline::new("letter result"))?;
            let (letter, mut failure) = self.letter_or_failure(letter, label::INT);
            if code_point && ascii {
                let limit = self.builder.ins().iconst(types::I64, 127);
                let non_ascii = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, value, limit);
                if let Some((failed, info)) = failure.take() {
                    let combined = self.builder.ins().bor(failed, non_ascii);
                    failure = Some((combined, info));
                }
            }
            (letter, failure)
        })
    }

    /// Read a character's code point when hinted, its radix-parsed integer when radix-hinted,
    /// otherwise its decimal digit value.
    fn convert_char_int(
        &mut self,
        conversion: &MirConversion,
        to: IntKind,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        if self.has_code_point_hint(&conversion.params) {
            let code = self
                .call_runtime(&abi::CHAR_CODE, &[value])?
                .ok_or_else(|| Decline::new("code point result"))?;
            Ok((code, None))
        } else if self.has_radix_hint(&conversion.params) {
            self.text_to_int(conversion, to, value)
        } else {
            let digit = self
                .call_runtime(&abi::CHAR_DIGIT, &[value])?
                .ok_or_else(|| Decline::new("digit result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let failed = self.builder.ins().icmp(IntCC::SignedLessThan, digit, zero);
            Ok((
                digit,
                Some((
                    failed,
                    Failure::conversion("Failed", label::CHAR, label::INT),
                )),
            ))
        }
    }

    /// Parse text into an `f64` payload and snapshot its runtime status before further conversion.
    fn convert_text_float(&mut self, value: Value) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let parsed = self
                .call_runtime(&abi::PARSE_F64, &[value])?
                .ok_or_else(|| Decline::new("parse result"))?;
            let status = self.parse_status()?;
            let zero = self.builder.ins().iconst(types::I32, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
            (parsed, Some((failed, Failure::Code(status))))
        })
    }

    /// Emit float truthiness as nonzero, without a conversion failure check.
    ///
    /// Both signed zeros are false; NaN compares unequal to zero and is therefore true.
    fn convert_float_bool(&mut self, value: Value) -> (Value, Option<(Value, Failure)>) {
        let zero = self.builder.ins().f64const(0.0);
        (
            self.builder.ins().fcmp(FloatCC::NotEqual, value, zero),
            None,
        )
    }

    /// Parse a boolean word using the runtime's signed `i8` result: zero/positive is false/true.
    ///
    /// A negative result is failure. The candidate payload is still defined, and must be discarded
    /// or replaced by `finish_conversion` when that failure flag is set.
    fn convert_text_bool(&mut self, value: Value) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let parsed = self
                .call_runtime(&abi::TEXT_PARSE_BOOL, &[value])?
                .ok_or_else(|| Decline::new("text parse result"))?;
            let zero = self.builder.ins().iconst(types::I8, 0);
            (
                self.builder.ins().icmp(IntCC::NotEqual, parsed, zero),
                Some((
                    self.builder.ins().icmp(IntCC::SignedLessThan, parsed, zero),
                    Failure::conversion("Failed", "text", "bivalens"),
                )),
            )
        })
    }

    /// Read a same-width bit pattern as an integer, sign-extending signed narrow targets.
    ///
    /// Delegate binary16 encoding to the runtime because the CLIF value is carried as `f64`.
    fn convert_float_bits_half(
        &mut self,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let pattern = self
                .call_runtime(&abi::F16_TO_BITS, &[value])?
                .ok_or_else(|| Decline::new("f16 pattern result"))?;
            (pattern, None)
        })
    }

    /// Decode a binary16 pattern through the runtime into the ordinary `f64` carrier.
    fn convert_bits_float_half(
        &mut self,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok({
            let float = self
                .call_runtime(&abi::F16_FROM_BITS, &[value])?
                .ok_or_else(|| Decline::new("f16 value result"))?;
            (float, None)
        })
    }

    /// Reinterpret IEEE bits after narrowing `F32`; the plan pairs `F32/B32` or `F64/B64`.
    ///
    /// An `f32` NaN carried as `f64` keeps its sign and significand: hardware narrowing would set
    /// the quiet bit of a signaling NaN, so a NaN narrows by moving its fields.
    fn convert_float_bits(
        &mut self,
        value: Value,
        width: BitsWidth,
    ) -> (Value, Option<(Value, Failure)>) {
        let pattern = if width == BitsWidth::B32 {
            let narrow = self.builder.ins().fdemote(types::F32, value);
            let bits = self
                .builder
                .ins()
                .bitcast(types::I32, MemFlagsData::new(), narrow);
            let rounded = self.builder.ins().uextend(types::I64, bits);
            let wide = self
                .builder
                .ins()
                .bitcast(types::I64, MemFlagsData::new(), value);
            let sign = self.builder.ins().ushr_imm_u(wide, 32);
            let sign = self.builder.ins().band_imm_u(sign, 0x8000_0000);
            let significand = self.builder.ins().ushr_imm_u(wide, 29);
            let significand = self.builder.ins().band_imm_u(significand, 0x007f_ffff);
            // A significand that shifts to zero would read as infinity; keep the quiet bit.
            let empty = self.builder.ins().icmp_imm_u(IntCC::Equal, significand, 0);
            let quiet = self.builder.ins().iconst(types::I64, 0x0040_0000);
            let significand = self.builder.ins().select(empty, quiet, significand);
            let fields = self.builder.ins().bor(sign, significand);
            let moved = self.builder.ins().bor_imm_u(fields, 0x7f80_0000);
            let nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
            self.builder.ins().select(nan, moved, rounded)
        } else {
            self.builder
                .ins()
                .bitcast(types::I64, MemFlagsData::new(), value)
        };
        (pattern, None)
    }

    /// Reinterpret a matching IEEE pattern and promote a decoded `F32` value to its `f64` carrier.
    ///
    /// A binary32 NaN widens by moving its fields, so a signaling NaN keeps its payload.
    fn convert_bits_float(
        &mut self,
        value: Value,
        width: BitsWidth,
    ) -> (Value, Option<(Value, Failure)>) {
        let float = if width == BitsWidth::B32 {
            let bits = self.builder.ins().ireduce(types::I32, value);
            let narrow = self
                .builder
                .ins()
                .bitcast(types::F32, MemFlagsData::new(), bits);
            let promoted = self.builder.ins().fpromote(types::F64, narrow);
            let low = self.builder.ins().band_imm_u(value, 0xffff_ffff);
            let sign = self.builder.ins().band_imm_u(low, 0x8000_0000);
            let sign = self.builder.ins().ishl_imm_u(sign, 32);
            let significand = self.builder.ins().band_imm_u(low, 0x007f_ffff);
            let significand = self.builder.ins().ishl_imm_u(significand, 29);
            let fields = self.builder.ins().bor(sign, significand);
            let moved = self.builder.ins().bor_imm_u(fields, 0x7ff0_0000_0000_0000);
            let moved = self
                .builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), moved);
            let nan = self
                .builder
                .ins()
                .fcmp(FloatCC::Unordered, promoted, promoted);
            self.builder.ins().select(nan, moved, promoted)
        } else {
            self.builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), value)
        };
        (float, None)
    }

    /// Pair a candidate character handle with a null-result failure flag and shared failure text.
    fn letter_or_failure(
        &mut self,
        letter: Value,
        from: &'static str,
    ) -> (Value, Option<(Value, Failure)>) {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let failed = self.builder.ins().icmp(IntCC::Equal, letter, zero);
        (
            letter,
            Some((
                failed,
                Failure::Site {
                    message: trap_text::LITTERA_CONVERSION_FAILED,
                    variant: "Failed",
                    from,
                    to: label::CHAR,
                },
            )),
        )
    }

    /// Test for a recognized code-point hint using symbols from the input interner.
    ///
    /// Hint spelling is centralized in `radix_types::is_code_point_hint`; other hints are ignored.
    fn has_code_point_hint(&self, params: &[radix_lexer::Symbol]) -> bool {
        params
            .iter()
            .any(|param| radix_types::is_code_point_hint(self.state.input.interner.resolve(*param)))
    }

    /// Snapshot the runtime's last parse/conversion status as an `i32` CLIF value.
    ///
    /// Zero means success. Call immediately after the status-producing operation: the runtime
    /// slot is shared state, not an error code carried by the payload itself.
    pub(super) fn parse_status(&mut self) -> Lowered<Value> {
        self.call_runtime(&abi::PARSE_STATUS, &[])?
            .ok_or_else(|| Decline::new("parse status result"))
    }

    /// The low `width` bits of `value`, zero-extended.
    pub(super) fn mask_pattern(&mut self, value: Value, width: BitsWidth) -> Value {
        if width.bits() == 64 {
            return value;
        }
        let mask = self.builder.ins().iconst(types::I64, width.mask_i64());
        self.builder.ins().band(value, mask)
    }

    /// A `width`-bit pattern read as an integer: sign-extended when signed.
    pub(super) fn extend_pattern(
        &mut self,
        pattern: Value,
        width: BitsWidth,
        signed: bool,
    ) -> Value {
        if width.bits() == 64 || !signed {
            return pattern;
        }
        let shift = i64::from(64 - width.bits());
        let raised = self.builder.ins().ishl_imm_u(pattern, shift);
        self.builder.ins().sshr_imm_u(raised, shift)
    }

    /// Apply a ranged wrapping ring using exact division helpers, including values in `I128`.
    ///
    /// `span` is positive and representable: type admission refuses larger rings. The remainder
    /// difference is bounded by `span`, and adding its normalized result to `low` lands inside the
    /// admitted interval.
    pub(super) fn wrap_ranged_int(&mut self, value: Value, low: i64, high: i64) -> Lowered<Value> {
        let result = self.wrap_ranged_int_wide(value, i128::from(low), i128::from(high))?;
        self.narrow(result)
    }

    /// Reduce into an inclusive range in the exact carrier, without narrowing its bounds.
    pub(super) fn wrap_ranged_int_wide(
        &mut self,
        value: Value,
        low: i128,
        high: i128,
    ) -> Lowered<Value> {
        let span = high
            .checked_sub(low)
            .and_then(|distance| distance.checked_add(1))
            .ok_or_else(|| Decline::new("ranged integer span"))?;
        let value = self.widen(value);
        let span = self.wide_const(span);
        let lower = self.wide_const(low);
        let value_mod = self.wide_arithmetic(radix_mir::MirBinOp::Mod, value, span)?;
        let lower_mod = self.wide_arithmetic(radix_mir::MirBinOp::Mod, lower, span)?;
        // Remainders can straddle zero, so their difference may temporarily
        // leave the language's exact integer interval even though it fits i128.
        let difference = self.builder.ins().isub(value_mod, lower_mod);
        let remainder = self.wide_arithmetic(radix_mir::MirBinOp::Mod, difference, span)?;
        let zero = self.wide_const(0);
        let negative = self
            .builder
            .ins()
            .icmp(IntCC::SignedLessThan, remainder, zero);
        let adjustment = self.builder.ins().select(negative, span, zero);
        let remainder = self.builder.ins().iadd(remainder, adjustment);
        Ok(self.builder.ins().iadd(remainder, lower))
    }

    /// Apply an admitted integer target's range policy to a signed carrier value.
    ///
    /// A source interval contained by the target needs no check, clamp, or mask. Trapping policy
    /// returns the unchanged candidate plus a failure flag; wrapping/saturating policies produce
    /// the reduced/clamped value without failure. `Plan` must have excluded unsupported widths.
    pub(super) fn int_to_int(
        &mut self,
        from: IntKind,
        to: IntKind,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        Ok(match to.policy {
            IntPolicy::Trap => {
                if from.low >= to.low && from.high <= to.high {
                    return Ok((value, None));
                }
                let below = if to.low == i64::MIN {
                    None
                } else {
                    let bound = self.builder.ins().iconst(types::I64, to.low);
                    Some(self.builder.ins().icmp(IntCC::SignedLessThan, value, bound))
                };
                let above = if to.high == i64::MAX {
                    None
                } else {
                    let bound = self.builder.ins().iconst(types::I64, to.high);
                    Some(
                        self.builder
                            .ins()
                            .icmp(IntCC::SignedGreaterThan, value, bound),
                    )
                };
                let failed = match (below, above) {
                    (Some(below), Some(above)) => self.builder.ins().bor(below, above),
                    (Some(flag), None) | (None, Some(flag)) => flag,
                    (None, None) => return Ok((value, None)),
                };
                (
                    value,
                    Some((failed, Self::integer_conversion_range_failure())),
                )
            }
            IntPolicy::Saturate => {
                if from.low >= to.low && from.high <= to.high {
                    return Ok((value, None));
                }
                let low = self.builder.ins().iconst(types::I64, to.low);
                let high = self.builder.ins().iconst(types::I64, to.high);
                let raised = self.builder.ins().smax(value, low);
                (self.builder.ins().smin(raised, high), None)
            }
            IntPolicy::Wrap => {
                if from.low >= to.low && from.high <= to.high {
                    return Ok((value, None));
                }
                if to.ranged {
                    return Ok((self.wrap_ranged_int(value, to.low, to.high)?, None));
                }
                let bits = int_bits(to.width);
                if bits == 64 {
                    return Ok((value, None));
                }
                if signed_width(to.width) {
                    let shift = i64::from(64 - bits);
                    let raised = self.builder.ins().ishl_imm_u(value, shift);
                    (self.builder.ins().sshr_imm_u(raised, shift), None)
                } else {
                    let mask = self.builder.ins().iconst(types::I64, to.high);
                    (self.builder.ins().band(value, mask), None)
                }
            }
        })
    }

    /// Tensor and register cells carry the full `u64` bit pattern even where
    /// scalar slots use an exact (wide) integer. Do not read that pattern as
    /// a signed value when checking or clamping it.
    fn shaped_int_to_int(
        &mut self,
        from: IntKind,
        to: IntKind,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let unsigned = from.width == NumericWidth::U64 && !from.ranged;
        if to.width == NumericWidth::U64 && !to.ranged {
            if unsigned || from.low >= 0 || to.policy == IntPolicy::Wrap {
                return Ok((value, None));
            }
            let zero = self.builder.ins().iconst(types::I64, 0);
            let negative = self.builder.ins().icmp(IntCC::SignedLessThan, value, zero);
            if to.policy == IntPolicy::Saturate {
                return Ok((self.builder.ins().select(negative, zero, value), None));
            }
            return Ok((
                value,
                Some((negative, Self::integer_conversion_range_failure())),
            ));
        }
        if !unsigned {
            return self.int_to_int(from, to, value);
        }
        if to.policy == IntPolicy::Wrap {
            if to.ranged {
                return Err(Decline::new("unsigned 64-bit cast to a wrapping interval"));
            }
            return self.int_to_int(from, to, value);
        }
        let high = self.builder.ins().iconst(types::I64, to.high.max(0));
        let above = if to.high < 0 {
            self.builder.ins().iconst(types::I8, 1)
        } else {
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, value, high)
        };
        let low = self.builder.ins().iconst(types::I64, to.low.max(0));
        let below = self.builder.ins().icmp(IntCC::UnsignedLessThan, value, low);
        if to.policy == IntPolicy::Saturate {
            let lower = self.builder.ins().select(below, low, value);
            let high = self.builder.ins().iconst(types::I64, to.high);
            return Ok((self.builder.ins().select(above, high, lower), None));
        }
        let failed = self.builder.ins().bor(below, above);
        Ok((
            value,
            Some((failed, Self::integer_conversion_range_failure())),
        ))
    }

    fn integer_conversion_range_failure() -> Failure {
        Failure::conversion("OutOfRange", "numerus", "numerus")
    }

    /// A destination-typed float-to-integer store: round with the conversion's hint, then
    /// report a value outside the declared slot through the store trap, whose message names the
    /// slot and width exactly like an integer-sourced store. The saturated carrier is returned
    /// for `int_store` to narrow under the target's own policy.
    pub(super) fn float_to_int_store(
        &mut self,
        plan: Plan,
        conversion: &MirConversion,
        value: Value,
        site: &radix_hir::HirStoreSite,
    ) -> Lowered<Value> {
        let Num::Int(to) = plan.target else {
            return Err(Decline::new("float store into a non-integer slot"));
        };
        if !matches!(plan.source.bare_float(), Num::Float(_)) {
            return Err(Decline::new("float store from a non-float source"));
        }
        let (converted, failed) = self.float_to_int(conversion, to, value)?;
        if let Some((flag, _)) = failed {
            self.trap_store_if(flag, converted, site, to.width, None, true)?;
        }
        Ok(converted)
    }

    // For large finite integral floats, compute the low word before narrowing.
    // Below 2^63 the signed conversion is exact; adding 2^64 to small
    // negative residues would otherwise round away their low bits.
    fn float_wrap_word_residue(&mut self, rounded: Value) -> Value {
        let signed = self.builder.ins().fcvt_to_sint_sat(types::I64, rounded);
        let magnitude = self.builder.ins().fabs(rounded);
        let threshold = self.builder.ins().f64const(9223372036854775808.0);
        let infinity = self.builder.ins().f64const(f64::INFINITY);
        let big = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, magnitude, threshold);
        let finite = self
            .builder
            .ins()
            .fcmp(FloatCC::LessThan, magnitude, infinity);
        let use_residue = self.builder.ins().band(big, finite);
        let modulus = self.builder.ins().f64const(18446744073709551616.0);
        let quotient = self.builder.ins().fdiv(rounded, modulus);
        let quotient = self.builder.ins().trunc(quotient);
        let multiple = self.builder.ins().fmul(quotient, modulus);
        let residue = self.builder.ins().fsub(rounded, multiple);
        let zero = self.builder.ins().f64const(0.0);
        let negative = self.builder.ins().fcmp(FloatCC::LessThan, residue, zero);
        let positive = self.builder.ins().fadd(residue, modulus);
        let residue = self.builder.ins().select(negative, positive, residue);
        let word = self.builder.ins().fcvt_to_uint_sat(types::I64, residue);
        self.builder.ins().select(use_residue, word, signed)
    }

    /// `x ↦ int via <rounding>`: round, then check the result against the
    /// target's range; NaN and infinities fail.
    fn float_to_int(
        &mut self,
        conversion: &MirConversion,
        to: IntKind,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let mode = self.rounding_mode(&conversion.params);
        let rounded = match mode {
            Rounding::Floor => self.builder.ins().floor(value),
            Rounding::Ceil => self.builder.ins().ceil(value),
            Rounding::HalfEven => self.builder.ins().nearest(value),
            Rounding::Trunc => self.builder.ins().trunc(value),
        };
        if to.policy != IntPolicy::Trap {
            let integer = if to.policy == IntPolicy::Wrap && !to.ranged {
                self.float_wrap_word_residue(rounded)
            } else {
                self.builder.ins().fcvt_to_sint_sat(types::I64, rounded)
            };
            let carrier = IntKind {
                policy: IntPolicy::Trap,
                width: NumericWidth::I64,
                low: i64::MIN,
                high: i64::MAX,
                ranged: false,
            };
            return self.int_to_int(carrier, to, integer);
        }
        // The bounds are exact in f64: powers of two and small integers.
        #[allow(clippy::cast_precision_loss)]
        let low = self.builder.ins().f64const(to.low as f64);
        #[allow(clippy::cast_precision_loss)]
        let above = self.builder.ins().f64const((to.high as f64) + 1.0);
        let at_least = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, rounded, low);
        let below = self.builder.ins().fcmp(FloatCC::LessThan, rounded, above);
        let fits = self.builder.ins().band(at_least, below);
        let one = self.builder.ins().iconst(types::I8, 1);
        let failed = self.builder.ins().bxor(fits, one);
        // The failure flag owns range/NaN handling. A saturating instruction keeps even rejected
        // payloads defined, so recovery can select a default without a hardware conversion trap.
        let converted = self.builder.ins().fcvt_to_sint_sat(types::I64, rounded);

        Ok((
            converted,
            Some((
                failed,
                Failure::conversion(
                    "OutOfRange",
                    primitive_site_name(Primitive::Float)?,
                    primitive_site_name(Primitive::Int)?,
                ),
            )),
        ))
    }

    /// Choose an explicit float-to-integer rounding hint, using truncation when none matches.
    fn rounding_mode(&self, params: &[radix_lexer::Symbol]) -> Rounding {
        self.rounding_mode_or(params, Rounding::Trunc)
    }

    /// Emit an integer, float, or text conversion to a stored decimal handle.
    ///
    /// `symbol` must be the matching `DEC_FROM_*` import for `value`'s carrier. Its runtime status
    /// is read immediately and returned with the candidate handle; null payloads on failure must
    /// reach `finish_conversion` before use. Import/result/status failures return `Decline`.
    fn decimal_in_width(
        &mut self,
        d64_symbol: &'static abi::RuntimeSymbol,
        ws_symbol: &'static abi::RuntimeSymbol,
        value: Value,
        width: NumericWidth,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let decimal = match width {
            NumericWidth::DecimalBits(fmt) => {
                let bits = self.builder.ins().iconst(types::I32, i64::from(fmt.bits()));
                let scale = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(fmt.scale()));
                self.call_runtime(ws_symbol, &[value, bits, scale])?
                    .ok_or_else(|| Decline::new("decimal result"))?
            }
            _ => self
                .call_runtime(d64_symbol, &[value])?
                .ok_or_else(|| Decline::new("decimal result"))?,
        };
        let status = self.parse_status()?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
        Ok((decimal, Some((failed, Failure::Code(status)))))
    }

    /// Resolve the first recognized rounding hint, ignoring others; use `default` if none match.
    ///
    /// Hint legality belongs upstream; this helper does not diagnose unknown or conflicting names.
    fn rounding_mode_or(&self, params: &[radix_lexer::Symbol], default: Rounding) -> Rounding {
        params
            .iter()
            .find_map(|param| match self.state.input.interner.resolve(*param) {
                "floor" => Some(Rounding::Floor),
                "ceil" => Some(Rounding::Ceil),
                "half_even" => Some(Rounding::HalfEven),
                "trunc" => Some(Rounding::Trunc),
                _ => None,
            })
            .unwrap_or(default)
    }

    /// Whether a conversion's parameter list carries a `hex`/`bin`/`oct` radix hint.
    pub(super) fn has_radix_hint(&self, params: &[radix_lexer::Symbol]) -> bool {
        params.iter().any(|param| {
            matches!(
                self.state.input.interner.resolve(*param),
                "hex" | "bin" | "oct"
            )
        })
    }

    /// The digit base a conversion's `hex`/`bin`/`oct` hint names; decimal otherwise.
    fn radix_hint(&self, conversion: &MirConversion) -> i64 {
        conversion
            .params
            .iter()
            .find_map(|param| match self.state.input.interner.resolve(*param) {
                "hex" => Some(16),
                "bin" => Some(2),
                "oct" => Some(8),
                _ => None,
            })
            .unwrap_or(10)
    }

    /// `text ↦ inf`: an exact parse by the radix hint. The runtime returns null and sets the
    /// parse status for malformed text; the unbounded target has no range to check.
    fn text_to_inf(
        &mut self,
        conversion: &MirConversion,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        let radix = self.radix_hint(conversion);
        let radix = self.builder.ins().iconst(types::I32, radix);
        let parsed = self
            .call_runtime(&abi::INF_PARSE, &[value, radix])?
            .ok_or_else(|| Decline::new("inf parse result"))?;
        let status = self.parse_status()?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
        Ok((parsed, Some((failed, Failure::Code(status)))))
    }

    /// `text ↦ int`: a parse by the `hex`/`bin`/`oct` radix hint (decimal
    /// otherwise), range-checked against the target.
    fn text_to_int(
        &mut self,
        conversion: &MirConversion,
        to: IntKind,
        value: Value,
    ) -> Lowered<(Value, Option<(Value, Failure)>)> {
        if to.width == NumericWidth::U64 {
            let radix = self.radix_hint(conversion);
            let radix = self.builder.ins().iconst(types::I32, radix);
            let parsed = self
                .call_runtime(&abi::PARSE_U64, &[value, radix])?
                .ok_or_else(|| Decline::new("parse u64 result"))?;
            let status = self.parse_status()?;
            let zero = self.builder.ins().iconst(types::I32, 0);
            let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
            let exact = self.builder.ins().uextend(types::I128, parsed);
            return Ok((exact, Some((failed, Failure::Code(status)))));
        }
        let radix = self.radix_hint(conversion);
        let radix = self.builder.ins().iconst(types::I32, radix);
        let low = self.builder.ins().iconst(types::I64, to.low);
        let high = self.builder.ins().iconst(types::I64, to.high);
        let parsed = self
            .call_runtime(&abi::PARSE_INT, &[value, radix, low, high])?
            .ok_or_else(|| Decline::new("parse result"))?;
        let status = self.parse_status()?;
        let zero = self.builder.ins().iconst(types::I32, 0);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
        Ok((parsed, Some((failed, Failure::Code(status)))))
    }

    /// Emit a cold failure branch and continue in a fresh block when `failed` is false.
    ///
    /// The canonical conversion channel returns its named variant directly.
    /// A text error channel returns failure status, a zero normal result when needed, and the
    /// message handle; an `ignotum` channel returns the same text boxed as open data. A unit error
    /// channel returns failure with zero payload bits. No error channel calls the conversion trap
    /// and emits a terminal CLIF trap as a backstop. Any other channel type ends the run with the
    /// interpreter's internal error when the failure happens. Text-channel returns keep their
    /// existing write-back behavior; open-data and unit error returns use `error_return`. Message
    /// materialization/import failures decline; arena setup must already have run.
    pub(super) fn raise(&mut self, failed: Value, failure: Failure) -> Lowered<()> {
        let exit = self.abi.error_exit();
        let family = exit.conversion_family();
        if family.is_none() && exit.rejects_recoverable_text_channel() {
            return self.trap_if(failed, trap_text::RECOVERABLE_FAILURE_CHANNEL);
        }
        let raise = self.builder.create_block();
        self.builder.set_cold_block(raise);
        let next = self.builder.create_block();
        self.builder.ins().brif(failed, raise, &[], next, &[]);
        self.builder.switch_to_block(raise);
        if let Some(family) = family {
            self.return_conversion_fault(family, failure)?;
        } else if self.abi.error_rep() == Some(Rep::Unit) {
            self.error_return_unit()?;
        } else if let (None, Failure::FloatStore { value, suffix, .. }) =
            (self.abi.error_rep(), &failure)
        {
            self.call_trap_float_store(*value, suffix)?;
        } else if self.abi.error_rep().is_none()
            && matches!(failure, Failure::Fault { .. } | Failure::Code(_))
        {
            self.raise_uncaught_conversion(failure)?;
        } else {
            let message = match failure {
                Failure::Static(text) | Failure::Site { message: text, .. } => {
                    self.text_literal(text.as_bytes())?
                }
                Failure::Owned(text, ..) => self.text_literal(text.as_bytes())?,
                Failure::Fault { variant, from, to } => {
                    let trap = conversion_fault(variant, from, to)?;
                    self.text_literal(trap.text().as_bytes())?
                }
                Failure::Message(text, ..) => text,
                Failure::NarrowTensor => self
                    .call_runtime(&abi::device::TENSOR_NARROW_FAILURE, &[])?
                    .ok_or_else(|| Decline::new("tensor narrowing message"))?,
                Failure::Call(symbol, ..) => self
                    .call_runtime(symbol, &[])?
                    .ok_or_else(|| Decline::new("conversion message result"))?,
                Failure::Code(code) => self
                    .call_runtime(&abi::CONVERT_MESSAGE, &[code])?
                    .ok_or_else(|| Decline::new("conversion message result"))?,
                Failure::FloatStore {
                    value,
                    suffix,
                    narrow,
                } => {
                    // Go recoverable wording (FormatFloat 'g' at cell bits), not display_fractus.
                    let data = self.state.string_data(suffix.as_bytes())?;
                    let global = self
                        .state
                        .module
                        .declare_data_in_func(data, self.builder.func);
                    let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
                    let length = self
                        .builder
                        .ins()
                        .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
                    let narrow = self.builder.ins().iconst(types::I8, i64::from(narrow));
                    self.call_runtime(&abi::FLOAT_STORE_MESSAGE, &[value, pointer, length, narrow])?
                        .ok_or_else(|| Decline::new("float store failure text"))?
                }
            };
            match self.abi.error_rep() {
                Some(Rep::Text) => {
                    self.error_return_bits(message)?;
                }
                Some(Rep::Opt) => {
                    // The `ignotum` channel carries the same failure text, as an open-data value.
                    let tag = self.builder.ins().iconst(types::I32, abi::TAG_TEXT);
                    let bits = self.element_bits(message, Rep::Text)?;
                    let boxed = self
                        .call_runtime(&abi::DYN_BOX, &[tag, bits])?
                        .ok_or_else(|| Decline::new("open data failure payload"))?;
                    self.error_return(boxed, Rep::Opt)?;
                }
                None => {
                    let reference = self.runtime_ref(&abi::TRAP_CONVERSION_TEXT)?;
                    self.builder
                        .ins()
                        .call(reference, &[self.abi.arena(), message]);
                    self.builder.ins().trap(TrapCode::unwrap_user(1));
                }
                Some(_) => {
                    return Err(crate::lower::decline_not_yet!(
                        "conversion_failure_channel_type",
                        "conversion failure channel type"
                    ));
                }
            }
        }
        self.builder.switch_to_block(next);
        Ok(())
    }

    /// Emit the terminal trap for a conversion failure with no error channel.
    ///
    /// A `Fault` rebuilds the contract trap from its compile-time site labels; a
    /// `Code` maps the captured status through the runtime's conversion table. Both
    /// exit in the conversion class and print the registered coded line.
    fn raise_uncaught_conversion(&mut self, failure: Failure) -> Lowered<()> {
        let arena = self.abi.arena();
        match failure {
            Failure::Fault { variant, from, to } => {
                let trap = conversion_fault(variant, from, to)?;
                let from = self.text_literal(from.as_bytes())?;
                let to = self.text_literal(to.as_bytes())?;
                let flag = i64::from(matches!(trap, ConversionTrap::OutOfRange { .. }));
                let flag = self.builder.ins().iconst(types::I8, flag);
                let reference = self.runtime_ref(&abi::TRAP_CONVERSION_FAULT)?;
                self.builder.ins().call(reference, &[arena, from, to, flag]);
            }
            Failure::Code(code) => {
                let reference = self.runtime_ref(&abi::TRAP_CONVERSION_STATUS)?;
                self.builder.ins().call(reference, &[arena, code]);
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "uncaught_conversion_source",
                    "uncaught conversion source"
                ));
            }
        }
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        Ok(())
    }
}

/// Obtain the canonical site label from the primitive identity registry.
fn primitive_site_name(primitive: Primitive) -> Lowered<&'static str> {
    radix_types::primitive_type_specs()
        .iter()
        .find(|spec| spec.primitive == primitive && spec.canonical)
        .map(|spec| spec.text)
        .ok_or_else(|| Decline::new("primitive has no canonical site name"))
}

/// Resolve a site fault through the runtime contract rather than treating an unknown
/// variant as `Failed`. Future fault-channel construction must use the same identity.
pub(super) fn conversion_fault(variant: &str, from: &str, to: &str) -> Lowered<ConversionTrap> {
    ConversionTrap::from_fault_identity("ConversioFault", variant, from, to)
        .ok_or_else(|| Decline::new("unknown conversion fault identity"))
}

/// Apply valor's erased integer-width law without changing typed-union predicates.
fn value_member_tests(table: &TypeTable, target: TypeId) -> Option<(Vec<MemberTest>, bool, bool)> {
    if let Type::Union(members) = resolve(table, target) {
        let mut tests = Vec::new();
        let (mut integer, mut inf) = (false, false);
        for member in members {
            let (part, has_int, has_inf) = value_member_tests(table, *member)?;
            tests.extend(part);
            integer |= has_int;
            inf |= has_inf;
        }
        return Some((tests, integer, inf));
    }
    let ty = resolve(table, target);
    let inf = matches!(ty, Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let integer = matches!(
        ty,
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
    );
    let mut tests = member_tests(table, target)?;
    if matches!(ty, Type::SizedNumeric(Primitive::Int, NumericWidth::U64)) {
        tests = vec![MemberTest::Tag(abi::TAG_INT)];
    }
    Some((tests, integer, inf))
}

/// Rounding choices translated to CLIF instructions or the decimal runtime's mode codes.
#[derive(Clone, Copy)]
enum Rounding {
    /// Round toward negative infinity.
    Floor,
    /// Round toward positive infinity.
    Ceil,
    /// Round to nearest, choosing the even integer on an exact halfway case.
    HalfEven,
    /// Discard the fractional part, rounding toward zero.
    Trunc,
}

/// One erased runtime membership predicate, used singly or as an alternative in a union test.
///
/// These are not full semantic type comparisons: widths, collection element types, and generic
/// arguments are not recovered from runtime payload tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MemberTest {
    /// Compare the payload tag alone, erasing semantic widths and collection element types.
    Tag(i64),
    /// A record definition from the matching program metadata, tested using its display name.
    /// Direct and boxed record tests distinguish variant records from nominal structs.
    Struct(radix_hir::DefId),
    /// A declared enum family from the matching program metadata: a value is a member when it
    /// carries any of the family's registered variant keys, boxed or as a direct record.
    Enum(radix_hir::DefId),
    /// An anonymous (structural) record. Nominal structs box with the same `TAG_STRUCT` tag,
    /// so the test reads the record's empty display name and non-variant posture instead:
    /// the payload is a record only when no nominal name is carried.
    Record,
    /// The absence of a value, represented by a null optional/open-data handle, not a payload tag.
    Nil,
}

/// Build alternative runtime predicates for a semantic target type from `table`.
///
/// `Some(tests)` means any predicate may establish membership; nested unions concatenate their
/// members' predicates without deduplication. An empty union produces an empty vector, which the
/// dynamic test emitter refuses rather than inventing a matching payload.
/// `None` means a target/member has no implemented tag/definition test, and makes a containing
/// union untestable too. Integer/float widths, instant precisions and collection element types are
/// deliberately erased. Anonymous records test their empty structural name, which keeps them
/// distinct from nominal structs sharing the `TAG_STRUCT` payload tag; tensor payloads use their
/// aggregate-cell tag. Unbounded integers accept both ordinary integer and unbounded-integer
/// tags; decimals have no supported boxed-membership test. This constructs data only, with no CLIF
/// or runtime effects.
pub(crate) fn member_tests(table: &TypeTable, target: TypeId) -> Option<Vec<MemberTest>> {
    Some(vec![match resolve(table, target) {
        Type::Union(members) => {
            let mut tests = Vec::new();
            for member in members {
                tests.extend(member_tests(table, *member)?);
            }
            return Some(tests);
        }
        // An unbounded integer is an integer inside `i64` (the plain tag) or
        // one beyond it (the inf tag): `est inf` holds for every integer.
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf) => {
            return Some(vec![
                MemberTest::Tag(abi::TAG_INT),
                MemberTest::Tag(abi::TAG_INF),
            ]);
        }
        // A decimal has its own payload and no open-data box.
        Type::Primitive(Primitive::Decimal) => return None,
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            return None;
        }
        ty if super::is_trapping_u64(ty) => MemberTest::Tag(abi::TAG_U64),
        ty if super::trapping_int_width(ty).is_some() => MemberTest::Tag(abi::TAG_INT),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            MemberTest::Tag(abi::TAG_FLOAT)
        }
        Type::Primitive(Primitive::Bool) => MemberTest::Tag(abi::TAG_BOOL),
        // An instant boxes with `TAG_INS` whatever its precision, matching the interpreter's
        // membership test, which accepts any instant value for either target spelling.
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            MemberTest::Tag(abi::TAG_INS)
        }
        Type::Primitive(Primitive::String | Primitive::Ascii) => MemberTest::Tag(abi::TAG_TEXT),
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
            MemberTest::Tag(abi::TAG_PACKED_BYTES)
        }
        Type::Array(element) | Type::BoundedArray { element, .. }
            if matches!(resolve(table, *element), Type::Bits(BitsWidth::B8)) =>
        {
            MemberTest::Tag(abi::TAG_PACKED_BYTES)
        }
        Type::Array(_) | Type::BoundedArray { .. } => MemberTest::Tag(abi::TAG_LIST),
        Type::Map(..) => MemberTest::Tag(abi::TAG_MAP),
        Type::Struct(def) => MemberTest::Struct(*def),
        Type::Enum(def) => MemberTest::Enum(*def),
        Type::Record(_) => MemberTest::Record,
        Type::Tensor(..) => MemberTest::Tag(abi::TAG_TENSOR),
        Type::Primitive(Primitive::None) => MemberTest::Nil,
        _ => return None,
    }])
}

impl FunctionLower<'_, '_> {
    /// Emit scalar formatting using an interned spec string and the operand's physical rep.
    ///
    /// Integer formatting preserves the wide carrier by passing low/high halves. Float formatting
    /// also passes the operand's narrow-width flag. Text, decimal, unbounded integer, and instant
    /// reps use their dedicated runtime renderers. The returned CLIF value is a text handle.
    /// Spec parsing and its runtime failures belong to the renderer, not to this emitter. The
    /// caller must supply a supported scalar; formatting does not reuse conversion recovery.
    ///
    /// # Errors
    ///
    /// Unsupported reps, operand lowering, or missing runtime results return `Decline`.
    pub(super) fn format_value(
        &mut self,
        spec: radix_lexer::Symbol,
        operand: &MirOperand,
    ) -> Lowered<Value> {
        let narrow = self.float_narrow(operand);
        let (value, rep) = self.scalar_wide(operand)?;
        let text = self.state.input.interner.resolve(spec).to_owned();
        let spec = self.text_literal(text.as_bytes())?;
        let rendered = match rep {
            Rep::Int => {
                let wide = self.widen(value);
                let (low, high) = self.split_wide(wide);
                self.call_runtime(&abi::FORMAT_INT, &[low, high, spec])?
            }
            Rep::Float => {
                let narrow = self.builder.ins().iconst(types::I32, narrow);
                self.call_runtime(&abi::FORMAT_FLOAT, &[value, narrow, spec])?
            }
            Rep::Text => self.call_runtime(&abi::FORMAT_TEXT, &[value, spec])?,
            Rep::Dec => self.call_runtime(&abi::FORMAT_DEC, &[value, spec])?,
            Rep::Inf => self.call_runtime(&abi::FORMAT_INF, &[value, spec])?,
            Rep::WideInt(_) => self.call_runtime(&abi::WIDE_LIMBS_FORMAT, &[value, spec])?,
            Rep::Ins => self.call_runtime(&abi::FORMAT_INS, &[value, spec])?,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "format_of_this_value",
                    "format of this value"
                ));
            }
        };
        rendered.ok_or_else(|| Decline::new("format result"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WordsPlan {
    WordsToB32List(BitsWidth),
    B32ListToWords(BitsWidth),
    WordsToB8List(BitsWidth),
    B8ListToWords(BitsWidth),
    ListWordsToB32List(BitsWidth),
    B32ListToListWords(BitsWidth),
    ListWordsToB8List(BitsWidth),
    B8ListToListWords(BitsWidth),
    TextToWordsHex(BitsWidth),
    WordsToAsciiHex(BitsWidth),
}

fn words_bits_width(table: &TypeTable, ty: TypeId) -> Option<BitsWidth> {
    let (_, peeled) = table.peel_access_marker(ty);
    match resolve(table, peeled) {
        Type::Bits(width) if width.is_word_aligned() => Some(*width),
        _ => None,
    }
}

fn byte_aligned_wide_bits_width(table: &TypeTable, ty: TypeId) -> Option<BitsWidth> {
    let (_, peeled) = table.peel_access_marker(ty);
    match resolve(table, peeled) {
        Type::Bits(width) if width.is_wide() && width.bits() % 8 == 0 => Some(*width),
        _ => None,
    }
}

fn list_words_bits_width(table: &TypeTable, ty: TypeId) -> Option<BitsWidth> {
    let (_, peeled) = table.peel_access_marker(ty);
    match resolve(table, peeled) {
        Type::Array(elem) => words_bits_width(table, *elem),
        _ => None,
    }
}

fn is_b32_list(table: &TypeTable, ty: TypeId) -> bool {
    let (_, peeled) = table.peel_access_marker(ty);
    match resolve(table, peeled) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => {
            matches!(resolve(table, *elem), Type::Bits(BitsWidth::B32))
        }
        _ => false,
    }
}

fn is_b8_list(table: &TypeTable, ty: TypeId) -> bool {
    let (_, peeled) = table.peel_access_marker(ty);
    match resolve(table, peeled) {
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => {
            matches!(resolve(table, *elem), Type::Bits(BitsWidth::B8))
        }
        _ => false,
    }
}

pub(crate) fn words_conversion_plan(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<WordsPlan> {
    let src_w = words_bits_width(table, source);
    let dst_w = words_bits_width(table, target);
    let src_lw = list_words_bits_width(table, source);
    let dst_lw = list_words_bits_width(table, target);

    let src_lw_multi = src_lw.filter(|w| *w != BitsWidth::B32);
    let dst_lw_multi = dst_lw.filter(|w| *w != BitsWidth::B32);

    if let (Some(width), None) = (src_lw_multi, dst_lw_multi) {
        if is_b32_list(table, target) {
            return Some(WordsPlan::ListWordsToB32List(width));
        }
        if is_b8_list(table, target) {
            return Some(WordsPlan::ListWordsToB8List(width));
        }
    }
    if let (None, Some(width)) = (src_lw_multi, dst_lw_multi) {
        if is_b32_list(table, source) {
            return Some(WordsPlan::B32ListToListWords(width));
        }
        if is_b8_list(table, source) {
            return Some(WordsPlan::B8ListToListWords(width));
        }
    }
    if let Some(width) = src_w {
        if is_b32_list(table, target) {
            return Some(WordsPlan::WordsToB32List(width));
        }
        if is_b8_list(table, target) {
            return Some(WordsPlan::WordsToB8List(width));
        }
        let (_, peeled) = table.peel_access_marker(target);
        if matches!(resolve(table, peeled), Type::BoundedAscii { .. }) {
            return Some(WordsPlan::WordsToAsciiHex(width));
        }
    }
    if let Some(width) = dst_w {
        if is_b32_list(table, source) {
            return Some(WordsPlan::B32ListToWords(width));
        }
        if is_b8_list(table, source) {
            return Some(WordsPlan::B8ListToWords(width));
        }
        let (_, peeled) = table.peel_access_marker(source);
        if matches!(resolve(table, peeled), Type::Primitive(Primitive::String)) {
            return Some(WordsPlan::TextToWordsHex(width));
        }
    }
    if let Some(width) = byte_aligned_wide_bits_width(table, source)
        && is_b8_list(table, target)
    {
        return Some(WordsPlan::WordsToB8List(width));
    }
    if let Some(width) = byte_aligned_wide_bits_width(table, target)
        && is_b8_list(table, source)
    {
        return Some(WordsPlan::B8ListToWords(width));
    }
    None
}

pub(crate) fn words_conversion_supported(table: &TypeTable, conversion: &MirConversion) -> bool {
    conversion.store.is_none()
        && words_conversion_plan(
            table,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        )
        .is_some()
}

impl FunctionLower<'_, '_> {
    fn words_big_endian(&mut self, params: &[radix_lexer::Symbol]) -> Value {
        let is_be = params
            .iter()
            .any(|sym| self.state.input.interner.resolve(*sym) == "be");
        self.builder.ins().iconst(types::I8, i64::from(is_be))
    }

    pub(super) fn words_convert(
        &mut self,
        plan: WordsPlan,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = if region.is_some() {
            None
        } else {
            conversion
                .recovery
                .as_ref()
                .map(|operand| self.scalar(operand))
                .transpose()?
        };
        let (raw_value, _rep) = self.scalar_wide(argument)?;
        let (variable, slot_rep) = self.place_slot(destination)?;

        match plan {
            WordsPlan::WordsToB32List(width) => {
                let count = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits() / 32));
                let sym = if width.is_wide() {
                    &abi::BITS_WIDE_TO_B32_LIST
                } else {
                    &abi::BITS_SMALL_TO_B32_LIST
                };
                let list = self
                    .call_runtime(sym, &[raw_value, count])?
                    .ok_or_else(|| Decline::new("words to b32 list result"))?;
                self.builder.def_var(variable, list);
                Ok(())
            }
            WordsPlan::B32ListToWords(width) => {
                let count = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits() / 32));
                let words = if width.is_wide() {
                    let out = self.wide_dest_stack_addr(destination, width.bits_u16());
                    self.call_runtime(&abi::BITS_WIDE_FROM_B32_LIST, &[raw_value, count, out])?
                        .ok_or_else(|| Decline::new("words from b32 list result"))?
                } else {
                    self.call_runtime(&abi::BITS_SMALL_FROM_B32_LIST, &[raw_value, count])?
                        .ok_or_else(|| Decline::new("words from b32 list result"))?
                };
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let message = trap_text::conversion_failed("lista", "verba");
                let converted = self.finish_conversion(
                    words,
                    Some((failed, Failure::Owned(message, label::LIST, label::WORDS))),
                    recovery,
                    slot_rep,
                    region,
                )?;
                let stored = if width.is_wide() {
                    self.copy_wide_into_place(destination, converted, slot_rep)?
                } else {
                    converted
                };
                self.builder.def_var(variable, stored);
                Ok(())
            }
            WordsPlan::WordsToB8List(width) => {
                let byte_count = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits() / 8));
                let be = self.words_big_endian(&conversion.params);
                let sym = if width.is_wide() {
                    &abi::BITS_WIDE_TO_PACKED_B8
                } else {
                    &abi::BITS_SMALL_TO_PACKED_B8
                };
                let list = self
                    .call_runtime(sym, &[raw_value, byte_count, be])?
                    .ok_or_else(|| Decline::new("words to b8 list result"))?;
                self.builder.def_var(variable, list);
                Ok(())
            }
            WordsPlan::B8ListToWords(width) => {
                let byte_count = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits() / 8));
                let be = self.words_big_endian(&conversion.params);
                let words = if width.is_wide() {
                    let out = self.wide_dest_stack_addr(destination, width.bits_u16());
                    self.call_runtime(
                        &abi::BITS_WIDE_FROM_PACKED_B8,
                        &[raw_value, byte_count, be, out],
                    )?
                    .ok_or_else(|| Decline::new("words from b8 list result"))?
                } else {
                    self.call_runtime(
                        &abi::BITS_SMALL_FROM_PACKED_B8,
                        &[raw_value, byte_count, be],
                    )?
                    .ok_or_else(|| Decline::new("words from b8 list result"))?
                };
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let message = trap_text::conversion_failed("lista", "verba");
                let converted = self.finish_conversion(
                    words,
                    Some((failed, Failure::Owned(message, label::LIST, label::WORDS))),
                    recovery,
                    slot_rep,
                    region,
                )?;
                let stored = if width.is_wide() {
                    self.copy_wide_into_place(destination, converted, slot_rep)?
                } else {
                    converted
                };
                self.builder.def_var(variable, stored);
                Ok(())
            }
            WordsPlan::ListWordsToB32List(width) => {
                let count = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits() / 32));
                let list = self
                    .call_runtime(&abi::LIST_BITS_TO_B32_LIST, &[raw_value, count])?
                    .ok_or_else(|| Decline::new("list words to b32 list result"))?;
                self.builder.def_var(variable, list);
                Ok(())
            }
            WordsPlan::B32ListToListWords(width) => {
                let count = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits() / 32));
                let list = self
                    .call_runtime(&abi::B32_LIST_TO_LIST_BITS, &[raw_value, count])?
                    .ok_or_else(|| Decline::new("b32 list to list words result"))?;
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let failure = Failure::conversion("Failed", "lista", "lista");
                let converted = self.finish_conversion(
                    list,
                    Some((failed, failure)),
                    recovery,
                    slot_rep,
                    region,
                )?;
                self.builder.def_var(variable, converted);
                Ok(())
            }
            WordsPlan::ListWordsToB8List(width) => {
                let byte_count = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits() / 8));
                let be = self.words_big_endian(&conversion.params);
                let list = self
                    .call_runtime(&abi::LIST_BITS_TO_PACKED_B8, &[raw_value, byte_count, be])?
                    .ok_or_else(|| Decline::new("list words to b8 list result"))?;
                self.builder.def_var(variable, list);
                Ok(())
            }
            WordsPlan::B8ListToListWords(width) => {
                let byte_count = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits() / 8));
                let be = self.words_big_endian(&conversion.params);
                let list = self
                    .call_runtime(&abi::PACKED_B8_TO_LIST_BITS, &[raw_value, byte_count, be])?
                    .ok_or_else(|| Decline::new("b8 list to list words result"))?;
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let failure = Failure::conversion("Failed", "lista", "lista");
                let converted = self.finish_conversion(
                    list,
                    Some((failed, failure)),
                    recovery,
                    slot_rep,
                    region,
                )?;
                self.builder.def_var(variable, converted);
                Ok(())
            }
            WordsPlan::TextToWordsHex(width) => {
                let bit_width = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits()));
                let words = if width.is_wide() {
                    let out = self.wide_dest_stack_addr(destination, width.bits_u16());
                    self.call_runtime(&abi::BITS_WIDE_FROM_HEX, &[raw_value, bit_width, out])?
                        .ok_or_else(|| Decline::new("words from hex result"))?
                } else {
                    self.call_runtime(&abi::BITS_SMALL_FROM_HEX, &[raw_value, bit_width])?
                        .ok_or_else(|| Decline::new("words from hex result"))?
                };
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let message = trap_text::conversion_failed("textus", "verba");
                let converted = self.finish_conversion(
                    words,
                    Some((failed, Failure::Owned(message, label::TEXT, label::WORDS))),
                    recovery,
                    slot_rep,
                    region,
                )?;
                let stored = if width.is_wide() {
                    self.copy_wide_into_place(destination, converted, slot_rep)?
                } else {
                    converted
                };
                self.builder.def_var(variable, stored);
                Ok(())
            }
            WordsPlan::WordsToAsciiHex(width) => {
                let bit_width = self
                    .builder
                    .ins()
                    .iconst(types::I64, i64::from(width.bits()));
                let sym = if width.is_wide() {
                    &abi::BITS_WIDE_TO_HEX
                } else {
                    &abi::BITS_SMALL_TO_HEX
                };
                let text = self
                    .call_runtime(sym, &[raw_value, bit_width])?
                    .ok_or_else(|| Decline::new("words to hex result"))?;
                self.builder.def_var(variable, text);
                Ok(())
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PagesPlan {
    Identity,
    PagesToW32List,
    W32ListToPages(u64),
    PagesToB32List,
    B32ListToPages(u64),
    PagesToB8List,
    B8ListToPages(u64),
}

fn pages_literal_count(table: &TypeTable, ty: TypeId) -> Option<u64> {
    let (_, peeled) = table.peel_access_marker(ty);
    match resolve(table, peeled) {
        Type::Pages { count } => match table.get_index(*count) {
            radix_types::IndexExpr::Literal(n)
                if (1..=radix_types::numeric_width::MAX_PAGES_COUNT).contains(n) =>
            {
                Some(*n)
            }
            _ => None,
        },
        _ => None,
    }
}

fn is_w32_list(table: &TypeTable, ty: TypeId) -> bool {
    let (_, peeled) = table.peel_access_marker(ty);
    match resolve(table, peeled) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => {
            words_bits_width(table, *elem) == Some(BitsWidth::Width(1024))
        }
        _ => false,
    }
}

pub(crate) fn pages_conversion_plan(
    table: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<PagesPlan> {
    let src_p = pages_literal_count(table, source);
    let dst_p = pages_literal_count(table, target);
    if let (Some(a), Some(b)) = (src_p, dst_p)
        && a == b
    {
        return Some(PagesPlan::Identity);
    }
    if src_p.is_some() {
        if is_w32_list(table, target) {
            return Some(PagesPlan::PagesToW32List);
        }
        if is_b32_list(table, target) {
            return Some(PagesPlan::PagesToB32List);
        }
        if is_b8_list(table, target) {
            return Some(PagesPlan::PagesToB8List);
        }
    }
    if let Some(n) = dst_p {
        if is_w32_list(table, source) {
            return Some(PagesPlan::W32ListToPages(n));
        }
        if is_b32_list(table, source) {
            return Some(PagesPlan::B32ListToPages(n));
        }
        if is_b8_list(table, source) {
            return Some(PagesPlan::B8ListToPages(n));
        }
    }
    None
}

pub(crate) fn pages_conversion_supported(table: &TypeTable, conversion: &MirConversion) -> bool {
    conversion.store.is_none()
        && pages_conversion_plan(
            table,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        )
        .is_some()
}

impl FunctionLower<'_, '_> {
    pub(super) fn pages_convert(
        &mut self,
        plan: PagesPlan,
        destination: &MirPlace,
        conversion: &MirConversion,
        argument: &MirOperand,
    ) -> Lowered<()> {
        let region = self.recovery_region(conversion);
        let recovery = if region.is_some() {
            None
        } else {
            conversion
                .recovery
                .as_ref()
                .map(|operand| self.scalar(operand))
                .transpose()?
        };
        let (raw_value, _) = self.scalar(argument)?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        match plan {
            PagesPlan::Identity => {
                let cloned = self
                    .call_runtime(&abi::PAGES_CLONE, &[raw_value])?
                    .ok_or_else(|| Decline::new("pages clone result"))?;
                self.builder.def_var(variable, cloned);
                Ok(())
            }
            PagesPlan::PagesToW32List => {
                let list = self
                    .call_runtime(&abi::PAGES_TO_W32_LIST, &[raw_value])?
                    .ok_or_else(|| Decline::new("pages to w32 list result"))?;
                self.builder.def_var(variable, list);
                Ok(())
            }
            PagesPlan::W32ListToPages(n) => {
                let count = self.builder.ins().iconst(types::I64, n as i64);
                let pages = self
                    .call_runtime(&abi::PAGES_FROM_W32_LIST, &[raw_value, count])?
                    .ok_or_else(|| Decline::new("pages from w32 list result"))?;
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let message = trap_text::conversion_failed("lista", "paginae");
                let converted = self.finish_conversion(
                    pages,
                    Some((failed, Failure::Owned(message, label::LIST, label::PAGES))),
                    recovery,
                    slot_rep,
                    region,
                )?;
                self.builder.def_var(variable, converted);
                Ok(())
            }
            PagesPlan::PagesToB32List => {
                let list = self
                    .call_runtime(&abi::PAGES_TO_B32_LIST, &[raw_value])?
                    .ok_or_else(|| Decline::new("pages to b32 list result"))?;
                self.builder.def_var(variable, list);
                Ok(())
            }
            PagesPlan::B32ListToPages(n) => {
                let count = self.builder.ins().iconst(types::I64, n as i64);
                let pages = self
                    .call_runtime(&abi::PAGES_FROM_B32_LIST, &[raw_value, count])?
                    .ok_or_else(|| Decline::new("pages from b32 list result"))?;
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let message = trap_text::conversion_failed("lista", "paginae");
                let converted = self.finish_conversion(
                    pages,
                    Some((failed, Failure::Owned(message, label::LIST, label::PAGES))),
                    recovery,
                    slot_rep,
                    region,
                )?;
                self.builder.def_var(variable, converted);
                Ok(())
            }
            PagesPlan::PagesToB8List => {
                let be = self.words_big_endian(&conversion.params);
                let list = self
                    .call_runtime(&abi::PAGES_TO_PACKED_B8, &[raw_value, be])?
                    .ok_or_else(|| Decline::new("pages to b8 list result"))?;
                self.builder.def_var(variable, list);
                Ok(())
            }
            PagesPlan::B8ListToPages(n) => {
                let count = self.builder.ins().iconst(types::I64, n as i64);
                let be = self.words_big_endian(&conversion.params);
                let pages = self
                    .call_runtime(&abi::PAGES_FROM_PACKED_B8, &[raw_value, count, be])?
                    .ok_or_else(|| Decline::new("pages from b8 list result"))?;
                let status = self.parse_status()?;
                let zero = self.builder.ins().iconst(types::I32, 0);
                let failed = self.builder.ins().icmp(IntCC::NotEqual, status, zero);
                let message = trap_text::conversion_failed("lista", "paginae");
                let converted = self.finish_conversion(
                    pages,
                    Some((failed, Failure::Owned(message, label::LIST, label::PAGES))),
                    recovery,
                    slot_rep,
                    region,
                )?;
                self.builder.def_var(variable, converted);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
#[path = "convert_test.rs"]
mod convert_test;

#[cfg(test)]
#[path = "convert_wide_value_test.rs"]
mod convert_wide_value_test;

#[path = "convert_type_check.rs"]
mod convert_type_check;

#[path = "convert_dynamic_scalar.rs"]
mod convert_dynamic_scalar;

#[path = "convert_instant.rs"]
mod convert_instant;
