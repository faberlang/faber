use super::*;

#[test]
fn float32_display_and_equality_follow_runtime_contract() {
    let f32_one_tenth = f64::from(0.1_f32).to_bits().cast_signed();
    assert_eq!(element_text(TAG_FLOAT32, f32_one_tenth), "0.1");

    let pos_zero = 0.0_f64.to_bits().cast_signed();
    let neg_zero = (-0.0_f64).to_bits().cast_signed();
    let nan = f64::NAN.to_bits().cast_signed();
    assert!(element_equal(TAG_FLOAT, pos_zero, neg_zero));
    assert!(!element_equal(TAG_FLOAT, nan, nan));
}
