//! Ordinal arithmetic for individual members of finite function spaces.
//!
//! Inputs and outputs use compact member ordinals. The last input is the
//! least-significant digit. Powers are capped by the supplied mapping ordinal,
//! so selecting a small point never materializes the cardinality of its space.

use crate::space_count::SpaceCount;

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
