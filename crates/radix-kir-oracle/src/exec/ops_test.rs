//! Companion unit tests for pure KIR oracle expression operations.

use super::*;
use radix_kir::ir::FloatBits;

#[test]
fn reference_float_f64_widens_f32_exactly_and_rejects_non_floats() {
    assert_eq!(
        reference_float_f64(&Value::F32(1.5), "store").unwrap(),
        1.5_f64
    );
    assert_eq!(
        reference_float_f64(&Value::F64(-2.25), "store").unwrap(),
        -2.25_f64
    );
    assert!(matches!(
        reference_float_f64(&Value::Int(7), "store"),
        Err(Stop::Error(OracleError::TypeMismatch { .. }))
    ));
}

#[test]
fn float_to_bits_and_from_bits_agree_across_exact_and_reference_modes() {
    let exact_bits = eval_float_to_bits(Value::F32(1.5), FloatBits::Brain, false).unwrap();
    let ref_bits = eval_float_to_bits(Value::F64(1.5), FloatBits::Brain, true).unwrap();
    assert_eq!(exact_bits, ref_bits);
    assert!(matches!(
        eval_float_to_bits(Value::F64(1.5), FloatBits::Brain, false),
        Err(Stop::Error(OracleError::TypeMismatch { .. }))
    ));

    let exact_roundtrip = eval_float_from_bits(&exact_bits, FloatBits::Brain, false).unwrap();
    let ref_roundtrip = eval_float_from_bits(&ref_bits, FloatBits::Brain, true).unwrap();
    assert_eq!(exact_roundtrip, Value::F32(1.5));
    assert_eq!(ref_roundtrip, Value::F64(1.5));
}

#[test]
fn bitcast_preserves_reference_f64_widening_and_rejects_invalid_words() {
    let bits = eval_bitcast(Value::F32(-3.25), ScalarType::U32, false).unwrap();
    let ref_bits = eval_bitcast(Value::F64(-3.25), ScalarType::U32, true).unwrap();
    assert_eq!(bits, ref_bits);
    assert_eq!(
        eval_bitcast(bits.clone(), ScalarType::F32, false).unwrap(),
        Value::F32(-3.25)
    );
    assert_eq!(
        eval_bitcast(bits, ScalarType::F32, true).unwrap(),
        Value::F64(-3.25)
    );
    assert!(matches!(
        eval_bitcast(Value::Int(-1), ScalarType::F32, false),
        Err(Stop::Error(OracleError::TypeMismatch { .. }))
    ));
}

#[test]
fn eval_dot_and_extract_validate_vector_shape_and_bounds() {
    let a = Value::Vector(vec![Value::Int(2), Value::Int(3), Value::Int(4)]);
    let b = Value::Vector(vec![Value::Int(5), Value::Int(6), Value::Int(7)]);
    assert_eq!(eval_dot(a.clone(), b).unwrap(), Value::Int(56));
    assert_eq!(eval_extract(a.clone(), 1).unwrap(), Value::Int(3));
    assert!(matches!(
        eval_extract(a, 3),
        Err(Stop::Error(OracleError::TypeMismatch { .. }))
    ));
    assert!(matches!(
        eval_dot(Value::Vector(Vec::new()), Value::Vector(Vec::new())),
        Err(Stop::Error(OracleError::TypeMismatch { .. }))
    ));
}

#[test]
fn exact_sum_cancels_huge_opposites_and_preserves_tiny_residual() {
    let values = [1e100, 1.0, -1e100, 1e-100];
    assert_eq!(exact_sum(&values), 1.0);
    let large = [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 42.0];
    assert_eq!(exact_sum(&large), 42.0);
}
