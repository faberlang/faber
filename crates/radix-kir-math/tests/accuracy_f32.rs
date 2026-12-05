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
