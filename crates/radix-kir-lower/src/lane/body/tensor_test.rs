//! Unit tests for constant fitting into an `f16`/`bf16` tensor cell.

use super::*;

fn float(value: f64, ty: ScalarType) -> Constant {
    Constant::Float { ty, value }
}

#[test]
fn a_float_constant_fits_an_f16_or_bf16_cell_exactly() {
    let fitted = fit_constant_to_scalar(float(0.1, ScalarType::F64), ScalarType::F16)
        .expect("a float fits an f16 cell");
    assert_eq!(fitted, float(0.099_975_585_937_5, ScalarType::F32));

    let fitted = fit_constant_to_scalar(float(0.5, ScalarType::F64), ScalarType::Bf16)
        .expect("a float fits a bf16 cell");
    assert_eq!(fitted, float(0.5, ScalarType::F32));

    let fitted = fit_constant_to_scalar(float(0.1, ScalarType::F32), ScalarType::Bf16)
        .expect("a float fits a bf16 cell");
    assert_eq!(fitted, float(0.100_097_656_25, ScalarType::F32));
}

#[test]
fn an_integer_constant_fits_an_f16_cell_through_the_float_conversion() {
    assert_eq!(
        fit_constant_to_scalar(
            Constant::Int {
                ty: ScalarType::I64,
                value: 3,
            },
            ScalarType::F16,
        ),
        Some(float(3.0, ScalarType::F32))
    );
    assert_eq!(
        fit_constant_to_scalar(
            Constant::Int {
                ty: ScalarType::I64,
                value: 65_520,
            },
            ScalarType::F16,
        ),
        Some(float(f64::INFINITY, ScalarType::F32))
    );
}
