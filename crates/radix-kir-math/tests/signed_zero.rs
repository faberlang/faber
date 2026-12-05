//! The odd functions return a zero of the argument's sign: `sin(-0.0)`,
//! `tanh(-0.0)` and `erf(-0.0)` are `-0.0`, as C99 Annex F states.

use radix_kir_math::Function;
use radix_kir_math::eval::Evaluator;

#[test]
fn an_odd_function_of_a_signed_zero_keeps_the_sign() {
    let mut eval = Evaluator::new();
    for function in [Function::Sin, Function::Tanh, Function::Erf] {
        let prog = function.expand_f32();
        for zero in [0.0f32, -0.0f32] {
            let got = eval.f32(&prog, zero);
            assert_eq!(
                got.to_bits(),
                zero.to_bits(),
                "{}({zero:?}) = {got:?}",
                function.name()
            );
        }
    }
}

#[test]
fn cos_of_a_signed_zero_is_one() {
    let mut eval = Evaluator::new();
    let prog = Function::Cos.expand_f32();
    for zero in [0.0f32, -0.0f32] {
        assert_eq!(eval.f32(&prog, zero), 1.0);
    }
}

#[test]
fn atan2_of_a_signed_zero_keeps_the_sign() {
    let mut eval = Evaluator::new();
    let prog = Function::Atan2.expand_f32();
    for zero in [0.0f32, -0.0f32] {
        let got = eval.f32x2(&prog, zero, 1.0);
        assert_eq!(
            got.to_bits(),
            zero.to_bits(),
            "atan2({zero:?}, 1) = {got:?}"
        );
    }
}

#[test]
fn f64_rsqrt_of_a_signed_zero_is_an_infinity_with_its_sign() {
    let mut eval = Evaluator::new();
    let prog = Function::Rsqrt.expand_f64().expect("rsqrt has an f64 form");
    let got = eval.f64(&prog, 0.0);
    assert_eq!(got.to_bits(), f64::INFINITY.to_bits(), "rsqrt(+0) = +inf");
    let got = eval.f64(&prog, -0.0);
    assert_eq!(
        got.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        "rsqrt(-0) = -inf"
    );
}

#[test]
fn f32_rsqrt_special_values() {
    let mut eval = Evaluator::new();
    let prog = Function::Rsqrt.expand_f32();
    for (input, expected) in [
        (0.0f32, f32::INFINITY),
        (-0.0, f32::NEG_INFINITY),
        (f32::INFINITY, 0.0),
        (4.0, 0.5),
    ] {
        assert_eq!(eval.f32(&prog, input).to_bits(), expected.to_bits());
    }
    for input in [-1.0f32, f32::NEG_INFINITY, f32::NAN] {
        assert!(eval.f32(&prog, input).is_nan(), "rsqrt({input:?})");
    }
}

#[test]
fn f64_rsqrt_special_values() {
    let mut eval = Evaluator::new();
    let prog = Function::Rsqrt.expand_f64().expect("rsqrt has an f64 form");
    for (input, expected) in [(f64::INFINITY, 0.0f64), (4.0, 0.5)] {
        assert_eq!(eval.f64(&prog, input).to_bits(), expected.to_bits());
    }
    for input in [-1.0f64, f64::NEG_INFINITY, f64::NAN] {
        assert!(eval.f64(&prog, input).is_nan(), "rsqrt({input:?})");
    }
}
