//! `IntPolicy::wrap_range`: the wrapping-cell reduction shared by the checker's
//! constant range and the C leaf's folded store.

use crate::types::IntPolicy;

const MAX: i128 = i128::MAX;
const MIN: i128 = i128::MIN;

#[test]
fn wrap_range_reduces_a_value_at_either_end_of_the_carrier() {
    // `value - lo` would overflow at both ends; the span is 96.
    assert_eq!(IntPolicy::wrap_range(MIN, 5, 100), 64);
    assert_eq!(IntPolicy::wrap_range(MAX, -5, 90), 31);
    assert_eq!(IntPolicy::wrap_range(-29, MAX - 27, MAX), MAX - 16);
    assert_eq!(IntPolicy::wrap_range(5, MAX - 27, MAX), MAX - 10);
}

#[test]
fn wrap_range_keeps_the_ends_and_folds_a_full_span() {
    assert_eq!(IntPolicy::wrap_range(5, 5, 100), 5);
    assert_eq!(IntPolicy::wrap_range(100, 5, 100), 100);
    assert_eq!(IntPolicy::wrap_range(-91, 5, 100), 5);
    assert_eq!(IntPolicy::wrap_range(-92, 5, 100), 100);
    assert_eq!(IntPolicy::wrap_range(101, 5, 100), 5);
    assert_eq!(IntPolicy::wrap_range(0, 1, 1), 1);
    // A span of 2^128 is the whole carrier: every value is in range.
    assert_eq!(IntPolicy::wrap_range(MIN, MIN, MAX), MIN);
    assert_eq!(IntPolicy::wrap_range(MAX, MIN, MAX), MAX);
    assert_eq!(IntPolicy::wrap_range(0, MIN, MAX), 0);
}
