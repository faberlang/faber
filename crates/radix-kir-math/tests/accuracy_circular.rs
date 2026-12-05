//! `f64` `sin` and `cos` against correctly rounded references (mpmath at 3400
//! bits, `tools/circular_vectors.py`), over magnitudes from `1e-30` to the
//! largest double, doubles next to multiples of `pi/2`, and the edges of the
//! reduction ranges; and the special values.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    reason = "numerical test code compares floats and bit patterns exactly on purpose"
)]

use radix_kir_math::eval::Evaluator;
use radix_kir_math::ir::Ty;
use radix_kir_math::{Function, bound};

const VECTORS: &str = include_str!("data/circular_f64.txt");

/// The spacing of doubles at `x`.
fn ulp(x: f64) -> f64 {
    let exponent = ((x.to_bits() >> 52) & 0x7ff) as i32;
    // Two steps: 2^-1074 alone underflows `powi`.
    2f64.powi(exponent.max(1) - 1075 + 600) * 2f64.powi(-600)
}

fn bits(word: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(word, 16).expect("hex"))
}

fn check(function: Function) {
    let prog = function.expand_f64().expect("an f64 expansion");
    assert_eq!(prog.inputs, [Ty::F64]);
    let limit = f64::from(bound(function, Ty::F64).expect("a bound").ulps);
    let column = if function == Function::Sin { 1 } else { 3 };
    let mut eval = Evaluator::new();
    let mut worst = (0.0f64, 0.0f64, 0.0f64);
    let mut count = 0;
    for line in VECTORS.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        let (x, rounded, lo) = (bits(words[0]), bits(words[column]), bits(words[column + 1]));
        let got = eval.f64(&prog, x);
        let error = ((got - rounded) - lo).abs() / ulp(rounded);
        if error > worst.0 || error.is_nan() {
            worst = (error, x, got);
        }
        count += 1;
    }
    eprintln!(
        "{} f64: max {:.4} ulp over {count} vectors (bound {limit}), worst x = {:e} got {:e}",
        function.name(),
        worst.0,
        worst.1,
        worst.2
    );
    assert!(
        worst.0 <= limit,
        "{}: {} ulp at {:e}",
        function.name(),
        worst.0,
        worst.1
    );
}

#[test]
fn sin_meets_the_documented_bound() {
    check(Function::Sin);
}

#[test]
fn cos_meets_the_documented_bound() {
    check(Function::Cos);
}

/// Zeros keep their sign through sine, infinities and NaN give NaN, and an
/// angle a hair from a multiple of `pi/2` keeps its leading digits.
#[test]
fn the_special_values_follow_c99() {
    let (sin, cos) = (
        Function::Sin.expand_f64().expect("sin"),
        Function::Cos.expand_f64().expect("cos"),
    );
    let mut eval = Evaluator::new();
    for x in [0.0f64, -0.0] {
        assert_eq!(eval.f64(&sin, x).to_bits(), x.to_bits());
        assert_eq!(eval.f64(&cos, x), 1.0);
    }
    for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(eval.f64(&sin, x).is_nan(), "sin({x})");
        assert!(eval.f64(&cos, x).is_nan(), "cos({x})");
    }
    // cos(6381956970095103 * 2^797) = -4.6871659242546277e-19 (Muller et al.): the
    // double known to lie closest to a multiple of pi/2.
    let hard = 6_381_956_970_095_103.0 * 2f64.powi(797);
    let got = eval.f64(&cos, hard);
    assert!(
        (got / -4.687_165_924_254_627_7e-19 - 1.0).abs() < 4e-16,
        "cos(hard) = {got:e}"
    );
}
