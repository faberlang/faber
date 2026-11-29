use super::*;

#[test]
fn convert_dyn_map_value_widens_and_narrows_with_nearest_even_rounding() {
    let exact_tie = 9_007_199_254_740_993_i64;
    let widened = convert_dyn_map_value(TAG_FLOAT, TAG_INT, exact_tie).unwrap();
    assert_eq!(widened.0, TAG_FLOAT);
    assert_eq!(
        f64::from_bits(widened.1.cast_unsigned()),
        9_007_199_254_740_992.0
    );

    let narrowed = convert_dyn_map_value(TAG_FLOAT32, TAG_INT, 16_777_217).unwrap();
    assert_eq!(narrowed.0, TAG_FLOAT32);
    assert_eq!(f64::from_bits(narrowed.1.cast_unsigned()), 16_777_216.0);
}

#[test]
fn dynamic_module_has_no_clippy_suppressions() {
    assert!(!include_str!("dynamic.rs").contains("clippy::"));
}
