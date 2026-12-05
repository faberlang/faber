//! Regression cases for quotient and octant rounding in f32 atan2.

mod common;

use common::error_ulps;
use radix_kir_math::{Function, eval::Evaluator};

#[test]
fn quotient_rounding_and_small_ratios() {
    let prog = Function::Atan2.expand_f32();
    let mut eval = Evaluator::new();
    for (y, x) in [
        (2.2239712e-11_f32, 2.1999439e-11_f32),
        (2.6313339e8, 2.7378474e12),
        (3.24232e-19, 9.329401e19),
        (f32::from_bits(1), 1.0),
    ] {
        for (y, x) in [(y, x), (-y, x), (x, y), (y, -x), (x, -y)] {
            let got = eval.f32x2(&prog, y, x);
            let want = f64::from(y).atan2(f64::from(x));
            assert!(
                error_ulps(got, want) <= 0.51,
                "atan2({y:e}, {x:e}): {got:e} vs {want:e}"
            );
        }
    }
}
