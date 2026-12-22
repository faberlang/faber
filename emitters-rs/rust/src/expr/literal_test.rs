//! IL-3 Rust carrier spelling pins for non-finite float literals.

use super::{is_inf_literal, rust_float_literal};
use radix_hir::HirLiteral;
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

#[test]
fn non_finite_float_literals_use_width_aware_rust_constants() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let f64_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64));

    assert_eq!(
        rust_float_literal(f32::INFINITY.into(), Some(f32_ty), Some(&types)),
        "f32::INFINITY"
    );
    assert_eq!(
        rust_float_literal(f32::NAN.into(), Some(f32_ty), Some(&types)),
        "f32::NAN"
    );
    assert_eq!(
        rust_float_literal(f64::INFINITY, Some(f64_ty), Some(&types)),
        "f64::INFINITY"
    );
    assert_eq!(
        rust_float_literal(f64::NAN, Some(f64_ty), Some(&types)),
        "f64::NAN"
    );
    assert_eq!(
        rust_float_literal(f64::NEG_INFINITY, Some(f64_ty), Some(&types)),
        "f64::NEG_INFINITY"
    );
}

#[test]
fn finite_float_literals_keep_existing_decimal_convention() {
    assert_eq!(rust_float_literal(7.0, None, None), "7.0");
    assert_eq!(rust_float_literal(0.125, None, None), "0.125");
}

#[test]
fn big_and_unbounded_int_literals_take_the_big_integer_path() {
    let mut types = TypeTable::new();
    let inf_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let f64_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64));

    assert!(is_inf_literal(
        &HirLiteral::Int(5),
        Some(inf_ty),
        Some(&types)
    ));
    assert!(!is_inf_literal(
        &HirLiteral::Int(5),
        Some(f64_ty),
        Some(&types)
    ));
    assert!(!is_inf_literal(&HirLiteral::Int(5), None, None));
    assert!(is_inf_literal(
        &HirLiteral::BigInt("18446744073709551616".into()),
        None,
        None
    ));
    assert!(!is_inf_literal(
        &HirLiteral::Bool(true),
        Some(inf_ty),
        Some(&types)
    ));
}
