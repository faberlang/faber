//! `f32` accuracy against an `f64` reference.
//!
//! The default run samples 2^21 inputs spread over every exponent and sign.
//! The exhaustive run covers all 2^32 inputs and is ignored by default:
//! `cargo test -p radix-kir-math --release --test accuracy_f32 -- --ignored --nocapture`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "numerical test code moves bit patterns and compares floats exactly on purpose"
)]

mod common;

use radix_kir_math::Function;
use radix_kir_math::eval::Evaluator;

macro_rules! accuracy {
    ($sample:ident, $full:ident, $function:expr) => {
        #[test]
        fn $sample() {
            common::check($function, false);
        }

        #[test]
        #[ignore = "all 2^32 inputs: release mode, about a minute"]
        fn $full() {
            common::check($function, true);
        }
    };
}

accuracy!(exp_sample, exp_exhaustive, Function::Exp);
accuracy!(exp2_sample, exp2_exhaustive, Function::Exp2);
accuracy!(log_sample, log_exhaustive, Function::Log);
accuracy!(log2_sample, log2_exhaustive, Function::Log2);
accuracy!(sin_sample, sin_exhaustive, Function::Sin);
accuracy!(cos_sample, cos_exhaustive, Function::Cos);
accuracy!(tanh_sample, tanh_exhaustive, Function::Tanh);
accuracy!(erf_sample, erf_exhaustive, Function::Erf);
accuracy!(rsqrt_sample, rsqrt_exhaustive, Function::Rsqrt);

/// The 256-bit fixed-point reference, read in `f32` ulps
/// (`bigref::Value::error_f32_ulps`), agrees with the `f64`-reference measure
/// the documented bound is applied under (`common::error_ulps`), and its `f64`
/// rounding (`to_f64`) lands within an `f64` ulp of the `f64` reference. The
/// device harnesses measure their `f32` `exp2`/`log2` rows through these two
/// readers, so the bound they apply on hardware is this measure.
#[test]
fn the_fixed_point_reference_reads_the_f32_error_as_the_f64_measure_does() {
    let count = 1u64 << 16;
    for (function, fixed) in [
        (
            Function::Exp2,
            common::bigref::exp2 as fn(f64) -> common::bigref::Value,
        ),
        (
            Function::Log2,
            common::bigref::log2 as fn(f64) -> common::bigref::Value,
        ),
    ] {
        let prog = function.expand_f32();
        let mut eval = Evaluator::new();
        let reference = common::reference(function);
        let (mut worst_gap, mut worst_round, mut measured) = (0f64, 0f64, 0u32);
        for i in 0..count {
            let x = common::strided(count)(i);
            let want = reference(x);
            if want.is_nan()
                || want.is_infinite()
                || want == 0.0
                || want.abs() > f64::from(f32::MAX)
            {
                continue;
            }
            let exact = fixed(f64::from(x));
            let got = eval.f32(&prog, x);
            if got.is_infinite() {
                continue;
            }
            measured += 1;
            let gap = (exact.error_f32_ulps(got) - common::error_ulps(got, want)).abs();
            worst_gap = worst_gap.max(gap);
            let rounding = (exact.to_f64() - want).abs() / want.abs() / f64::EPSILON;
            worst_round = worst_round.max(rounding);
            assert!(
                rounding <= 2.0,
                "{}: to_f64 gives {}, the f64 reference {want}",
                function.name(),
                exact.to_f64()
            );
        }
        eprintln!(
            "{} f32: fixed-point vs f64 measure gap {worst_gap:.3e} ulp over {measured} finite results; \
             to_f64 within {worst_round:.2} f64 ulp of the f64 reference",
            function.name()
        );
        assert!(
            worst_gap <= 1e-6,
            "{}: the two measures differ by {worst_gap} ulp",
            function.name()
        );
    }
}
