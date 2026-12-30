//! Bounded device classification for finite mapping operations.
//!
//! Classifies mapping spaces by known input count, output radix, digit order,
//! and single-integer unsigned carrier width **before** device lowering.
//! Classification never allocates a dense lookup table, never materializes an
//! oversized cardinality, and never relaxes closure totality.

use crate::space_count::SpaceCount;
use crate::space_expr::{SpaceExprArena, SpaceMemberCount};
use crate::space_mapping::{mapping_operands, member_count};
use crate::{SpaceRef, TypeTable};

/// Maximum bit width of a single unsigned machine-integer mapping carrier.
pub const MAX_DEVICE_MAPPING_BITS: u64 = 64;

/// Maximum cardinality representable in a single `u64` ordinal (`2^64`).
///
/// Ordinals range over `0..cardinality`, so cardinality `2^64` fits in `u64`
/// with maximum ordinal `u64::MAX`.
pub const MAX_DEVICE_MAPPING_CARDINALITY: u128 = 1_u128 << MAX_DEVICE_MAPPING_BITS;

// Bits needed to materialize `MAX_DEVICE_MAPPING_BITS` (64 has bit length 7).
const SMALL_INPUT_BITS: u64 = 7;

// Bits needed to materialize `MAX_DEVICE_MAPPING_CARDINALITY` (`2^64` has bit length 65).
const MAX_OUTPUT_RADIX_BITS: u64 = MAX_DEVICE_MAPPING_BITS + 1;

// `SpaceCount` stores values up to `u128::MAX` inline without heap allocation.
const INLINE_COUNT_BITS: u64 = u128::BITS as u64;

/// Supported single-integer unsigned carriers for bounded ordinal-backed mappings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MappingCarrierWidth {
    /// Fits ordinals `0..=255` (cardinality `1..=2^8`).
    U8,
    /// Fits ordinals `0..=65_535` (cardinality `1..=2^16`).
    U16,
    /// Fits ordinals `0..=u32::MAX` (cardinality `1..=2^32`).
    U32,
    /// Fits ordinals `0..=u64::MAX` (cardinality `1..=2^64`).
    U64,
}

impl MappingCarrierWidth {
    /// Machine integer width in bits.
    #[must_use]
    pub const fn bit_width(self) -> u8 {
        match self {
            Self::U8 => 8,
            Self::U16 => 16,
            Self::U32 => 32,
            Self::U64 => 64,
        }
    }

    /// Largest cardinality fitting this carrier (`2^bit_width`).
    #[must_use]
    pub const fn max_cardinality(self) -> u128 {
        1_u128 << self.bit_width()
    }

    /// Largest valid ordinal fitting this carrier (`2^bit_width - 1`).
    #[must_use]
    pub const fn max_ordinal(self) -> u64 {
        match self {
            Self::U8 => u8::MAX as u64,
            Self::U16 => u16::MAX as u64,
            Self::U32 => u32::MAX as u64,
            Self::U64 => u64::MAX,
        }
    }

    /// Smallest supported carrier holding every ordinal in `0..cardinality`.
    /// Returns `None` for empty (`0`) or oversized (`> 2^64`) cardinalities.
    #[must_use]
    pub const fn from_cardinality(cardinality: u128) -> Option<Self> {
        match cardinality {
            0 => None,
            1..=256 => Some(Self::U8),
            257..=65_536 => Some(Self::U16),
            65_537..=4_294_967_296 => Some(Self::U32),
            4_294_967_297..=MAX_DEVICE_MAPPING_CARDINALITY => Some(Self::U64),
            _ => None,
        }
    }
}

/// Positional digit ordering for ordinal-backed finite mappings.
///
/// Matches [`crate::space_mapping_point`]: the last input in compact domain
/// order is the least-significant digit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MappingDigitOrder {
    /// Last input coordinate varies fastest (least-significant digit).
    LastInputFastest,
}

/// Whether a mapping value originates from a compact ordinal or a closure body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MappingSource {
    /// Value is represented by its compact canonical ordinal.
    OrdinalTable,
    /// Value is defined by a closure body over domain points.
    Closure,
}

/// Verified layout for a bounded ordinal-backed mapping fitting one machine integer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoundedMappingLayout {
    /// Exact number of admitted input points (`|domain|`).
    pub input_count: u64,
    /// Exact number of admitted output points (`|codomain|`).
    pub output_radix: u128,
    /// Exact number of total functions (`output_radix ^ input_count`), in `2..=2^64`.
    pub cardinality: u128,
    /// Smallest supported unsigned machine integer holding every ordinal in `0..cardinality`.
    pub carrier: MappingCarrierWidth,
    /// Positional digit ordering matching [`crate::space_mapping_point`].
    pub digit_order: MappingDigitOrder,
}

/// Fixed-width arithmetic strategy for extracting one digit from a bounded ordinal.
///
/// Follows [`MappingDigitOrder::LastInputFastest`]: input `k` in `0..input_count`
/// extracts positional digit `exponent = input_count - 1 - k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MappingDigitStrategy {
    /// `input_count == 1`: the only valid input is `0` and the digit is the ordinal itself
    /// (avoids shifting or dividing by `2^64` when `output_radix == 2^64`).
    Direct,
    /// `output_radix == 2^bits_per_digit` (`1 <= bits_per_digit <= 32`, `input_count >= 2`):
    /// `shift = (input_count - 1 - input) * bits_per_digit` (always in `0..=63`),
    /// `digit = (ordinal >> shift) & mask`.
    PowerOfTwo {
        /// Base-2 width of one output digit, in `1..=32`.
        bits_per_digit: u32,
        /// Exact digit bitmask (`output_radix - 1`).
        mask: u64,
    },
    /// General radix `2 <= radix <= u64::MAX` (`input_count >= 2`):
    /// divide `ordinal` by `radix` for `input_count - 1 - input` steps, then take `% radix`.
    RadixDivMod {
        /// Exact output radix fitting `u64`.
        radix: u64,
    },
}

impl BoundedMappingLayout {
    /// Exclusive upper bound on valid ordinals when `cardinality <= u64::MAX`.
    ///
    /// Returns `None` when `cardinality == 2^64`, where every `u64` value is valid.
    #[must_use]
    pub const fn cardinality_limit_u64(&self) -> Option<u64> {
        if self.cardinality <= u64::MAX as u128 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "guarded by cardinality <= u64::MAX as u128"
            )]
            Some(self.cardinality as u64)
        } else {
            None
        }
    }

    /// Checked fixed-width digit extraction strategy for this layout.
    #[must_use]
    pub const fn digit_strategy(&self) -> MappingDigitStrategy {
        if self.input_count == 1 {
            return MappingDigitStrategy::Direct;
        }
        if self.output_radix.is_power_of_two() && self.output_radix <= u64::MAX as u128 {
            let bits_per_digit = self.output_radix.trailing_zeros();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "guarded by output_radix <= u64::MAX as u128"
            )]
            let mask = (self.output_radix as u64) - 1;
            MappingDigitStrategy::PowerOfTwo {
                bits_per_digit,
                mask,
            }
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "input_count >= 2 and output_radix^input_count <= 2^64 implies output_radix <= 2^32"
            )]
            let radix = self.output_radix as u64;
            MappingDigitStrategy::RadixDivMod { radix }
        }
    }
}

/// Pre-lowering device classification for a finite mapping operation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MappingDeviceClass {
    /// Non-trivial ordinal-backed table fitting a single unsigned machine integer.
    BoundedOrdinalTable(BoundedMappingLayout),
    /// Exactly one valid mapping (`|domain| == 0` or `|codomain| == 1`), ordinal `0`.
    Singleton {
        /// Exact input count when it fits inline without heap allocation.
        input_count: Option<SpaceCount>,
        /// Exact output radix when it fits inline without heap allocation.
        output_radix: Option<SpaceCount>,
        /// Positional digit ordering matching [`crate::space_mapping_point`].
        digit_order: MappingDigitOrder,
    },
    /// Zero valid mappings (`|domain| > 0` and `|codomain| == 0`).
    Empty {
        /// Exact input count when it fits inline without heap allocation.
        input_count: Option<SpaceCount>,
    },
    /// Function space cardinality exceeds the 64-bit single-integer carrier bound (`2^64`).
    OversizedCarrier {
        /// Exact input count when it fits inline without heap allocation.
        input_count: Option<SpaceCount>,
        /// Exact output radix when it fits inline without heap allocation.
        output_radix: Option<SpaceCount>,
        /// Required positional digit ordering.
        digit_order: MappingDigitOrder,
    },
    /// Domain or codomain extent is symbolic, unresolved, or depends on a deferred predicate.
    UnknownExtent,
    /// Mapping value is closure-backed; ordinal-table classification does not relax totality.
    ClosureBacked,
    /// Operands could not be resolved cleanly or carry unlowered scoped refinements.
    UnresolvedOperands,
}

impl MappingDeviceClass {
    /// Whether this operation fits a bounded single-integer ordinal table.
    #[must_use]
    pub const fn is_bounded_ordinal_table(&self) -> bool {
        matches!(self, Self::BoundedOrdinalTable(_))
    }

    /// Whether this operation is admitted for fixed-width in-kernel ordinal-table lowering
    /// (bounded `u8`/`u16`/`u32`/`u64` tables and singleton ordinal `0` tables).
    #[must_use]
    pub const fn is_admitted_device_ordinal_table(&self) -> bool {
        matches!(self, Self::BoundedOrdinalTable(_) | Self::Singleton { .. })
    }

    /// Selected single-integer carrier width, if bounded.
    #[must_use]
    pub const fn carrier(&self) -> Option<MappingCarrierWidth> {
        match self {
            Self::BoundedOrdinalTable(layout) => Some(layout.carrier),
            _ => None,
        }
    }

    /// Positional digit order when defined for this class.
    #[must_use]
    pub const fn digit_order(&self) -> Option<MappingDigitOrder> {
        match self {
            Self::BoundedOrdinalTable(layout) => Some(layout.digit_order),
            Self::Singleton { digit_order, .. } | Self::OversizedCarrier { digit_order, .. } => {
                Some(*digit_order)
            }
            Self::Empty { .. }
            | Self::UnknownExtent
            | Self::ClosureBacked
            | Self::UnresolvedOperands => None,
        }
    }

    /// Exact function-space cardinality when known to fit `u128`.
    #[must_use]
    pub const fn cardinality(&self) -> Option<u128> {
        match self {
            Self::BoundedOrdinalTable(layout) => Some(layout.cardinality),
            Self::Singleton { .. } => Some(1),
            Self::Empty { .. } => Some(0),
            Self::OversizedCarrier { .. }
            | Self::UnknownExtent
            | Self::ClosureBacked
            | Self::UnresolvedOperands => None,
        }
    }

    /// Short classification label suitable for refusal messages and reports.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::BoundedOrdinalTable(layout) => match layout.carrier {
                MappingCarrierWidth::U8 => "bounded u8 ordinal table",
                MappingCarrierWidth::U16 => "bounded u16 ordinal table",
                MappingCarrierWidth::U32 => "bounded u32 ordinal table",
                MappingCarrierWidth::U64 => "bounded u64 ordinal table",
            },
            Self::Singleton { .. } => "singleton mapping",
            Self::Empty { .. } => "empty mapping space",
            Self::OversizedCarrier { .. } => "oversized mapping carrier",
            Self::UnknownExtent => "unknown mapping extent",
            Self::ClosureBacked => "closure-backed mapping",
            Self::UnresolvedOperands => "unresolved mapping operands",
        }
    }
}

/// Classify a mapping from exact resolved input and output member counts.
///
/// Uses bounded integer arithmetic only and never allocates a dense table or
/// materializes an oversized power.
#[must_use]
pub fn classify_mapping_counts(inputs: &SpaceCount, outputs: &SpaceCount) -> MappingDeviceClass {
    if inputs == &SpaceCount::ZERO {
        return MappingDeviceClass::Singleton {
            input_count: Some(SpaceCount::ZERO),
            output_radix: inline_copy(outputs),
            digit_order: MappingDigitOrder::LastInputFastest,
        };
    }
    if outputs == &SpaceCount::ZERO {
        return MappingDeviceClass::Empty {
            input_count: inline_copy(inputs),
        };
    }
    if outputs == &SpaceCount::ONE {
        return MappingDeviceClass::Singleton {
            input_count: inline_copy(inputs),
            output_radix: Some(SpaceCount::ONE),
            digit_order: MappingDigitOrder::LastInputFastest,
        };
    }
    let oversized = || MappingDeviceClass::OversizedCarrier {
        input_count: inline_copy(inputs),
        output_radix: inline_copy(outputs),
        digit_order: MappingDigitOrder::LastInputFastest,
    };
    let Some(input_count) = inputs.to_u128().and_then(|v| u64::try_from(v).ok()) else {
        return oversized();
    };
    // Because outputs >= 2, outputs^inputs >= 2^inputs > 2^64 whenever inputs > 64.
    if input_count > MAX_DEVICE_MAPPING_BITS {
        return oversized();
    }
    let Some(output_radix) = outputs.to_u128() else {
        return oversized();
    };
    if output_radix > MAX_DEVICE_MAPPING_CARDINALITY {
        return oversized();
    }
    let Some(cardinality) =
        bounded_pow_u128(output_radix, input_count, MAX_DEVICE_MAPPING_CARDINALITY)
    else {
        return oversized();
    };
    let Some(carrier) = MappingCarrierWidth::from_cardinality(cardinality) else {
        return oversized();
    };
    MappingDeviceClass::BoundedOrdinalTable(BoundedMappingLayout {
        input_count,
        output_radix,
        cardinality,
        carrier,
        digit_order: MappingDigitOrder::LastInputFastest,
    })
}

/// Classify a mapping space without mutating the caller's type table.
///
/// Generic specialization may append index nodes to a scratch clone; the
/// caller's validated [`TypeTable`] remains unchanged.
#[must_use]
pub fn classify_mapping(
    space: &SpaceRef,
    source: MappingSource,
    types: &TypeTable,
) -> MappingDeviceClass {
    if matches!(source, MappingSource::Closure) {
        return MappingDeviceClass::ClosureBacked;
    }
    let mut scratch = types.clone();
    classify_mapping_ref(space, source, &mut scratch)
}

/// Classify a mapping space, allowing specialization index nodes in `types`.
#[must_use]
pub fn classify_mapping_ref(
    space: &SpaceRef,
    source: MappingSource,
    types: &mut TypeTable,
) -> MappingDeviceClass {
    if matches!(source, MappingSource::Closure) {
        return MappingDeviceClass::ClosureBacked;
    }
    let info = match mapping_operands(space, types) {
        Ok(Some(info)) => info,
        Ok(None) | Err(_) => return MappingDeviceClass::UnresolvedOperands,
    };
    // Scoped refinement predicates are not attached to `types`; refusing them
    // prevents over-counting a refined mapping by ignoring its predicate.
    if !info.refinements.is_empty() {
        return MappingDeviceClass::UnresolvedOperands;
    }
    let mut arena = SpaceExprArena::default();
    let domain_count = match member_count(&info.domain, types, &mut arena) {
        Ok(Some(count)) => count,
        Ok(None) => return MappingDeviceClass::UnknownExtent,
        Err(_) => return MappingDeviceClass::UnresolvedOperands,
    };
    let codomain_count = match member_count(&info.codomain, types, &mut arena) {
        Ok(Some(count)) => count,
        Ok(None) => {
            if let SpaceMemberCount::Exact(d_id) = domain_count
                && arena.materialize(d_id, 1) == Some(SpaceCount::ZERO)
            {
                return MappingDeviceClass::Singleton {
                    input_count: Some(SpaceCount::ZERO),
                    output_radix: None,
                    digit_order: MappingDigitOrder::LastInputFastest,
                };
            }
            return MappingDeviceClass::UnknownExtent;
        }
        Err(_) => return MappingDeviceClass::UnresolvedOperands,
    };
    classify_member_counts(&arena, domain_count, codomain_count)
}

fn classify_member_counts(
    arena: &SpaceExprArena,
    domain: SpaceMemberCount,
    codomain: SpaceMemberCount,
) -> MappingDeviceClass {
    // Check `|domain| == 0` first: c^0 = 1 even when codomain is unknown or huge.
    let domain_id = match domain {
        SpaceMemberCount::Exact(id) if arena.is_concrete(id) => {
            if arena.materialize(id, 1) == Some(SpaceCount::ZERO) {
                let output_radix = match codomain {
                    SpaceMemberCount::Exact(c_id) if arena.is_concrete(c_id) => {
                        arena.materialize(c_id, INLINE_COUNT_BITS)
                    }
                    SpaceMemberCount::Exact(_) | SpaceMemberCount::UnknownPredicate => None,
                };
                return MappingDeviceClass::Singleton {
                    input_count: Some(SpaceCount::ZERO),
                    output_radix,
                    digit_order: MappingDigitOrder::LastInputFastest,
                };
            }
            Some(id)
        }
        SpaceMemberCount::Exact(_) | SpaceMemberCount::UnknownPredicate => None,
    };
    let codomain_id = match codomain {
        SpaceMemberCount::Exact(id) if arena.is_concrete(id) => id,
        SpaceMemberCount::Exact(_) | SpaceMemberCount::UnknownPredicate => {
            return MappingDeviceClass::UnknownExtent;
        }
    };
    // Check `|codomain| == 1` next: 1^d = 1 even when domain is unknown or huge.
    if arena.materialize(codomain_id, 2) == Some(SpaceCount::ONE) {
        let input_count = domain_id.and_then(|d_id| arena.materialize(d_id, INLINE_COUNT_BITS));
        return MappingDeviceClass::Singleton {
            input_count,
            output_radix: Some(SpaceCount::ONE),
            digit_order: MappingDigitOrder::LastInputFastest,
        };
    }
    let Some(domain_id) = domain_id else {
        return MappingDeviceClass::UnknownExtent;
    };
    // Non-empty domain with empty codomain has zero valid mappings.
    if arena.materialize(codomain_id, 1) == Some(SpaceCount::ZERO) {
        return MappingDeviceClass::Empty {
            input_count: arena.materialize(domain_id, INLINE_COUNT_BITS),
        };
    }
    // Here: domain is concrete and >= 1; codomain is concrete and >= 2.
    if arena.proves_at_least(domain_id, u128::from(MAX_DEVICE_MAPPING_BITS) + 1) {
        return MappingDeviceClass::OversizedCarrier {
            input_count: arena.materialize(domain_id, INLINE_COUNT_BITS),
            output_radix: arena.materialize(codomain_id, INLINE_COUNT_BITS),
            digit_order: MappingDigitOrder::LastInputFastest,
        };
    }
    let Some(inputs) = arena.materialize(domain_id, SMALL_INPUT_BITS) else {
        return MappingDeviceClass::OversizedCarrier {
            input_count: arena.materialize(domain_id, INLINE_COUNT_BITS),
            output_radix: arena.materialize(codomain_id, INLINE_COUNT_BITS),
            digit_order: MappingDigitOrder::LastInputFastest,
        };
    };
    let Some(outputs) = arena.materialize(codomain_id, MAX_OUTPUT_RADIX_BITS) else {
        return MappingDeviceClass::OversizedCarrier {
            input_count: Some(inputs),
            output_radix: arena.materialize(codomain_id, INLINE_COUNT_BITS),
            digit_order: MappingDigitOrder::LastInputFastest,
        };
    };
    classify_mapping_counts(&inputs, &outputs)
}

fn inline_copy(count: &SpaceCount) -> Option<SpaceCount> {
    count.to_u128().map(SpaceCount::from)
}

fn bounded_pow_u128(mut base: u128, mut exponent: u64, limit: u128) -> Option<u128> {
    let mut result = 1_u128;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = result.checked_mul(base)?;
            if result > limit {
                return None;
            }
        }
        exponent >>= 1;
        if exponent != 0 {
            base = base.checked_mul(base)?;
            if base > limit {
                return None;
            }
        }
    }
    Some(result)
}

#[cfg(test)]
#[path = "space_mapping_device_test.rs"]
mod tests;
