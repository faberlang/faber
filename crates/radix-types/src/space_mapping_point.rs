//! Ordinal arithmetic for individual members of finite function spaces.
//!
//! Inputs and outputs use compact member ordinals. The last input is the
//! least-significant digit. Powers are capped by the supplied mapping ordinal,
//! so selecting a small point never materializes the cardinality of its space.

use crate::space_count::SpaceCount;
use crate::space_mapping::is_mapping_ref;
use crate::space_mapping_device::{
    MappingCarrierWidth, MappingDeviceClass, MappingSource, classify_mapping,
};
use crate::{NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Existing fixed-width dense unsigned tensor carrier for a bounded mapping point
/// stored as a compact field element (`#4444`).
///
/// Reuses native dense unsigned storage (`u8`, `u32`, `u64`). `u16` is widened
/// to `u32` because host dense tensor storage has no native `u16` array kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MappingPointCarrier {
    /// Native dense `u8` (`1` byte, `1`-byte aligned, ordinals `0..=255`).
    U8,
    /// Native dense `u32` (`4` bytes, `4`-byte aligned, ordinals `0..=u32::MAX`).
    U32,
    /// Native dense `u64` (`8` bytes, `8`-byte aligned, ordinals `0..=u64::MAX`).
    U64,
}

impl MappingPointCarrier {
    /// Select the smallest existing dense unsigned tensor carrier covering `width`.
    #[must_use]
    pub const fn from_carrier_width(width: MappingCarrierWidth) -> Self {
        match width {
            MappingCarrierWidth::U8 => Self::U8,
            MappingCarrierWidth::U16 | MappingCarrierWidth::U32 => Self::U32,
            MappingCarrierWidth::U64 => Self::U64,
        }
    }

    /// Storage size of one element in bytes.
    #[must_use]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::U32 => 4,
            Self::U64 => 8,
        }
    }

    /// Required backing alignment of one element in bytes.
    #[must_use]
    pub const fn elem_align(self) -> u64 {
        self.elem_bytes()
    }

    /// Corresponding fixed-width unsigned integer width.
    #[must_use]
    pub const fn numeric_width(self) -> NumericWidth {
        match self {
            Self::U8 => NumericWidth::U8,
            Self::U32 => NumericWidth::U32,
            Self::U64 => NumericWidth::U64,
        }
    }

    /// Total number of distinct bit patterns representable by this carrier (`2^bits`).
    #[must_use]
    pub const fn capacity(self) -> u128 {
        match self {
            Self::U8 => 1_u128 << 8,
            Self::U32 => 1_u128 << 32,
            Self::U64 => 1_u128 << 64,
        }
    }
}

/// Verified canonical packing contract for a bounded finite mapping point stored
/// as a compact field element (`field<D, point<M>>`, `#4444`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BoundedMappingPointElement {
    /// Exact number of admitted mapping points (`1..=2^64`).
    pub cardinality: u128,
    /// Existing fixed-width dense unsigned tensor carrier holding each ordinal.
    pub carrier: MappingPointCarrier,
}

impl BoundedMappingPointElement {
    /// Exclusive upper bound on canonical ordinals when `cardinality <= u64::MAX`.
    ///
    /// Returns `None` when `cardinality == 2^64`, where every `u64` value is canonical.
    #[must_use]
    pub const fn exclusive_upper_bound(self) -> Option<u64> {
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

    /// Whether the fixed-width carrier contains unused (noncanonical) bit patterns.
    #[must_use]
    pub const fn has_unused_bit_patterns(self) -> bool {
        self.cardinality < self.carrier.capacity()
    }

    /// Runtime validation bound for `TENSOR_VALIDATE_COMPACT_FIELD`: `0` when every
    /// bit pattern of the carrier is canonical, otherwise the exact exclusive upper
    /// bound (`1..=u64::MAX`).
    #[must_use]
    pub const fn validation_cardinality_limit(self) -> u64 {
        if self.has_unused_bit_patterns() {
            match self.exclusive_upper_bound() {
                Some(limit) => limit,
                None => 0,
            }
        } else {
            0
        }
    }

    /// Test whether a raw carrier ordinal is canonical for this mapping domain.
    #[must_use]
    pub const fn is_canonical_ordinal(self, raw: u64) -> bool {
        match self.exclusive_upper_bound() {
            Some(limit) => raw < limit,
            None => true,
        }
    }
}

/// Classify a field element type as a bounded finite mapping point packable into
/// an existing fixed-width dense unsigned tensor carrier (`#4444`).
///
/// Empty mapping spaces, oversized (`> 2^64`) spaces, unknown/symbolic extents,
/// unresolved operands, and non-mapping point spaces return `None`.
#[must_use]
pub fn bounded_mapping_point_element(
    types: &TypeTable,
    element: TypeId,
) -> Option<BoundedMappingPointElement> {
    let mut current = types.peel_access_marker(element).1;
    let space_ref = loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::Point(space_ref) => break space_ref,
            _ => return None,
        }
    };
    if !is_mapping_ref(space_ref, types) {
        return None;
    }
    match classify_mapping(space_ref, MappingSource::OrdinalTable, types) {
        MappingDeviceClass::BoundedOrdinalTable(layout) => Some(BoundedMappingPointElement {
            cardinality: layout.cardinality,
            carrier: MappingPointCarrier::from_carrier_width(layout.carrier),
        }),
        MappingDeviceClass::Singleton { .. } => Some(BoundedMappingPointElement {
            cardinality: 1,
            carrier: MappingPointCarrier::U8,
        }),
        MappingDeviceClass::Empty { .. }
        | MappingDeviceClass::OversizedCarrier { .. }
        | MappingDeviceClass::UnknownExtent
        | MappingDeviceClass::ClosureBacked
        | MappingDeviceClass::UnresolvedOperands => None,
    }
}

/// Test whether `ty` (after peeling access markers and aliases) is the exact
/// unsigned integer tensor element type required for `carrier`.
///
/// Rejects raw bitstrings (`b8`/`b32`/`b64`), signed integers, floats, and
/// mismatched widths so canonical ordinal storage stays explicitly typed.
#[must_use]
pub fn is_exact_mapping_carrier_type(
    types: &TypeTable,
    ty: TypeId,
    carrier: MappingPointCarrier,
) -> bool {
    let mut current = types.peel_access_marker(ty).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::SizedNumeric(Primitive::Int, width) => {
                return *width == carrier.numeric_width();
            }
            Type::Primitive(Primitive::Unsigned) => return carrier == MappingPointCarrier::U64,
            _ => return false,
        }
    }
}

/// An invalid mapping or input ordinal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappingPointError {
    /// The mapping ordinal is outside the function space.
    MappingOutOfBounds,
    /// The input ordinal is outside the domain.
    InputOutOfBounds,
}

/// Test a mapping ordinal without expanding the full space cardinality.
#[must_use]
pub fn contains_ordinal(inputs: &SpaceCount, outputs: &SpaceCount, ordinal: &SpaceCount) -> bool {
    // 0^0 is one: there is exactly one function from an empty domain.
    match power_at_most(outputs, inputs, ordinal) {
        Some(cardinality) => ordinal < &cardinality,
        None => true,
    }
}

/// Read the output ordinal at one input ordinal, without enumerating mappings.
///
/// # Errors
/// Returns an error if either ordinal is outside its corresponding space.
pub fn output_ordinal(
    inputs: &SpaceCount,
    outputs: &SpaceCount,
    ordinal: &SpaceCount,
    input: &SpaceCount,
) -> Result<SpaceCount, MappingPointError> {
    if !contains_ordinal(inputs, outputs, ordinal) {
        return Err(MappingPointError::MappingOutOfBounds);
    }
    if input >= inputs {
        return Err(MappingPointError::InputOutOfBounds);
    }
    let exponent = inputs
        .checked_sub(&SpaceCount::ONE)
        .and_then(|last| last.checked_sub(input))
        .ok_or(MappingPointError::InputOutOfBounds)?;
    let Some(divisor) = power_at_most(outputs, &exponent, ordinal) else {
        return Ok(SpaceCount::ZERO);
    };
    let (quotient, _) = ordinal
        .div_rem(&divisor)
        .ok_or(MappingPointError::MappingOutOfBounds)?;
    let (_, digit) = quotient
        .div_rem(outputs)
        .ok_or(MappingPointError::MappingOutOfBounds)?;
    Ok(digit)
}

/// Test a canonical binary relation ordinal without expanding `2^(left * right)`.
#[must_use]
pub fn relation_contains_ordinal(
    left_count: &SpaceCount,
    right_count: &SpaceCount,
    ordinal: &SpaceCount,
) -> bool {
    let pair_count = left_count * right_count;
    contains_ordinal(&pair_count, &SpaceCount::from(2), ordinal)
}

/// Map two admitted endpoint ordinals to their canonical right-fastest pair ordinal.
///
/// The two sides are validated against their own counts independently, so
/// duplicate axis names or self-relations (`A ↔ A`) never flatten together.
///
/// # Errors
/// Returns [`MappingPointError::InputOutOfBounds`] if either endpoint ordinal is
/// outside its domain.
pub fn relation_pair_ordinal(
    left_count: &SpaceCount,
    right_count: &SpaceCount,
    left: &SpaceCount,
    right: &SpaceCount,
) -> Result<SpaceCount, MappingPointError> {
    if left >= left_count || right >= right_count {
        return Err(MappingPointError::InputOutOfBounds);
    }
    Ok(&(left * right_count) + right)
}

/// Test whether ordered pair `(left, right)` holds in the canonical relation `ordinal`.
///
/// Matches the curried Boolean oracle `A → (B → Bit)` in right-fastest order
/// without materializing `2^(left * right)` or allocating a pair table.
///
/// # Errors
/// Returns [`MappingPointError::MappingOutOfBounds`] if `ordinal` exceeds the
/// relation space, or [`MappingPointError::InputOutOfBounds`] if either endpoint
/// ordinal is outside its domain.
pub fn relation_contains_pair(
    left_count: &SpaceCount,
    right_count: &SpaceCount,
    ordinal: &SpaceCount,
    left: &SpaceCount,
    right: &SpaceCount,
) -> Result<bool, MappingPointError> {
    let pair_count = left_count * right_count;
    let two = SpaceCount::from(2);
    if !contains_ordinal(&pair_count, &two, ordinal) {
        return Err(MappingPointError::MappingOutOfBounds);
    }
    let pair = relation_pair_ordinal(left_count, right_count, left, right)?;
    Ok(output_ordinal(&pair_count, &two, ordinal, &pair)? == SpaceCount::ONE)
}

/// Test a mixed-radix section ordinal without expanding the full product cardinality.
///
/// An empty base (`radices` empty) has exactly one section (ordinal `0`).
/// Any empty fiber (`radix == 0`) yields zero sections regardless of other fibers.
#[must_use]
pub fn section_contains_ordinal(radices: &[SpaceCount], ordinal: &SpaceCount) -> bool {
    if radices.iter().any(|radix| *radix == SpaceCount::ZERO) {
        return false;
    }
    let mut product = SpaceCount::ONE;
    for radix in radices {
        let Some(next) = capped_product(&product, radix, ordinal) else {
            return true;
        };
        product = next;
    }
    ordinal < &product
}

/// Read the fiber output ordinal at `input` from a mixed-radix section ordinal.
///
/// The last base member changes fastest, matching [`output_ordinal`]. Products of
/// trailing radices are capped at `ordinal`, so small ordinals never materialize
/// the full section cardinality.
///
/// # Errors
/// Returns [`MappingPointError::MappingOutOfBounds`] if `ordinal` is outside the
/// section space (including when any fiber is empty), or
/// [`MappingPointError::InputOutOfBounds`] if `input >= radices.len()`.
pub fn section_output_ordinal(
    radices: &[SpaceCount],
    ordinal: &SpaceCount,
    input: usize,
) -> Result<SpaceCount, MappingPointError> {
    if !section_contains_ordinal(radices, ordinal) {
        return Err(MappingPointError::MappingOutOfBounds);
    }
    let radix = radices
        .get(input)
        .ok_or(MappingPointError::InputOutOfBounds)?;
    let mut suffix = SpaceCount::ONE;
    for trailing in &radices[input + 1..] {
        let Some(next) = capped_product(&suffix, trailing, ordinal) else {
            return Ok(SpaceCount::ZERO);
        };
        suffix = next;
    }
    let (quotient, _) = ordinal
        .div_rem(&suffix)
        .ok_or(MappingPointError::MappingOutOfBounds)?;
    let (_, digit) = quotient
        .div_rem(radix)
        .ok_or(MappingPointError::MappingOutOfBounds)?;
    Ok(digit)
}

/// Encode per-base fiber ordinals into a mixed-radix section ordinal.
///
/// The last base member changes fastest: for radices `[2, 3, 4]`, digits
/// `(1, 2, 3)` encode to `((1 * 3) + 2) * 4 + 3 = 23`. Empty `radices` and
/// `digits` encode the unique empty section as `0`.
///
/// # Errors
/// Returns [`MappingPointError::InputOutOfBounds`] if `digits.len() != radices.len()`
/// or any digit is not strictly smaller than its corresponding fiber radix
/// (including any empty fiber of radix `0`).
pub fn section_encode_ordinal(
    radices: &[SpaceCount],
    digits: &[SpaceCount],
) -> Result<SpaceCount, MappingPointError> {
    if digits.len() != radices.len() {
        return Err(MappingPointError::InputOutOfBounds);
    }
    let mut ordinal = SpaceCount::ZERO;
    for (radix, digit) in radices.iter().zip(digits) {
        if digit >= radix {
            return Err(MappingPointError::InputOutOfBounds);
        }
        ordinal = &(&ordinal * radix) + digit;
    }
    Ok(ordinal)
}

/// Decode a mixed-radix section ordinal into all per-base fiber ordinals.
///
/// # Errors
/// Returns [`MappingPointError::MappingOutOfBounds`] if `ordinal` is outside the
/// section space (including when any fiber is empty).
pub fn section_decode_digits(
    radices: &[SpaceCount],
    ordinal: &SpaceCount,
) -> Result<Vec<SpaceCount>, MappingPointError> {
    if !section_contains_ordinal(radices, ordinal) {
        return Err(MappingPointError::MappingOutOfBounds);
    }
    let mut digits = Vec::with_capacity(radices.len());
    let mut remaining = ordinal.clone();
    for radix in radices.iter().rev() {
        let (quotient, digit) = remaining
            .div_rem(radix)
            .ok_or(MappingPointError::MappingOutOfBounds)?;
        digits.push(digit);
        remaining = quotient;
    }
    digits.reverse();
    Ok(digits)
}

// Return None exactly when the power exceeds limit. Each intermediate stays at
// most limit (apart from one bounded multiplication), even for huge exponents.
fn power_at_most(
    base: &SpaceCount,
    exponent: &SpaceCount,
    limit: &SpaceCount,
) -> Option<SpaceCount> {
    if exponent == &SpaceCount::ZERO {
        return (limit >= &SpaceCount::ONE).then_some(SpaceCount::ONE);
    }
    if base == &SpaceCount::ZERO {
        return Some(SpaceCount::ZERO);
    }
    let two = SpaceCount::from(2);
    let mut exponent = exponent.clone();
    let mut factor = (base <= limit).then(|| base.clone());
    let mut result = SpaceCount::ONE;
    while exponent != SpaceCount::ZERO {
        let (half, bit) = exponent.div_rem(&two)?;
        if bit != SpaceCount::ZERO {
            result = capped_product(&result, factor.as_ref()?, limit)?;
        }
        exponent = half;
        if exponent != SpaceCount::ZERO {
            factor = factor.and_then(|value| capped_product(&value, &value, limit));
        }
    }
    Some(result)
}

fn capped_product(left: &SpaceCount, right: &SpaceCount, limit: &SpaceCount) -> Option<SpaceCount> {
    let product = left * right;
    (product <= *limit).then_some(product)
}

#[cfg(test)]
#[path = "space_mapping_point_test.rs"]
mod tests;
