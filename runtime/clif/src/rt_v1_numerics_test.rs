//! Live execution parity tests for `faber-rt-v1` extended numeric facades.

use crate::arena::Arena;
use crate::rt_v1::{__faber_rt_v1_array_get, __faber_rt_v1_array_length};
use crate::rt_v1_numerics::*;
use crate::text::{text_bytes, text_new, text_str};
use crate::with_run_arena;

fn mk_text(arena: *const Arena, s: &str) -> *const u8 {
    text_new(arena, s.as_bytes())
}

fn read_text(handle: *const u8) -> String {
    text_str(unsafe { text_bytes(handle) }).into_owned()
}

#[test]
fn rt_v1_inf_arithmetic_shifts_comparisons_and_bytes() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let a =
                __faber_rt_v1_inf_digits(arena, mk_text(arena, "123456789012345678901234567890"));
            let b = __faber_rt_v1_inf_int(arena, 10);
            let sum = __faber_rt_v1_inf_binary(arena, a, b, 0);
            assert_eq!(
                read_text(__faber_rt_v1_inf_text(arena, sum)),
                "123456789012345678901234567900"
            );
            let neg = __faber_rt_v1_inf_neg(arena, b);
            assert_eq!(__faber_rt_v1_inf_negative(arena, neg), 1);
            assert_eq!(__faber_rt_v1_inf_negative(arena, b), 0);
            assert_eq!(__faber_rt_v1_inf_compare(arena, a, b), 1);
            assert_eq!(__faber_rt_v1_inf_compare(arena, b, b), 0);

            let one = __faber_rt_v1_inf_int(arena, 1);
            let shift = __faber_rt_v1_inf_int(arena, 80);
            let big = __faber_rt_v1_inf_shift(arena, one, shift, 0);
            assert_eq!(
                read_text(__faber_rt_v1_inf_text(arena, big)),
                "1208925819614629174706176"
            );

            let bytes = __faber_rt_v1_inf_to_bytes(arena, sum, 1);
            let roundtrip = __faber_rt_v1_inf_from_bytes(arena, bytes, 1);
            assert_eq!(__faber_rt_v1_inf_compare(arena, sum, roundtrip), 0);

            let parsed = __faber_rt_v1_inf_parse(arena, mk_text(arena, "ff"), 16);
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 0);
            assert_eq!(
                __faber_rt_v1_inf_to_int(arena, parsed, i64::MIN, i64::MAX),
                255
            );
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 0);
        });
    }
}

#[test]
fn rt_v1_decimal_arithmetic_scaling_and_formatting() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let x = __faber_rt_v1_dec_from_text(arena, mk_text(arena, "1.25"));
            let y = __faber_rt_v1_dec_from_text(arena, mk_text(arena, "0.50"));
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 0);
            let sum = __faber_rt_v1_dec_binary(arena, x, y, 0);
            assert_eq!(read_text(__faber_rt_v1_dec_text(arena, sum)), "1.75");
            let neg = __faber_rt_v1_dec_neg(arena, sum);
            assert_eq!(read_text(__faber_rt_v1_dec_text(arena, neg)), "-1.75");
            assert_eq!(__faber_rt_v1_dec_compare(arena, x, y), 1);
            assert_eq!(__faber_rt_v1_dec_float_compare(arena, y, 0.5), 0);
            assert!((__faber_rt_v1_dec_to_float(arena, sum, 0) - 1.75).abs() < 1e-12);

            let scaled = __faber_rt_v1_dec_from_text_ws(arena, mk_text(arena, "12.34"), 32, 2);
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 0);
            assert_eq!(
                __faber_rt_v1_dec_cell_ws(arena, scaled, 32, 2, std::ptr::null(), 0),
                1234
            );
            let bits = __faber_rt_v1_dec_to_bits_ws(arena, scaled, 32, 2);
            let from_bits = __faber_rt_v1_dec_from_bits_ws(arena, bits, 32, 2);
            assert_eq!(__faber_rt_v1_dec_compare(arena, scaled, from_bits), 0);

            let inf_rounded = __faber_rt_v1_inf_from_dec(arena, sum, 3);
            assert_eq!(read_text(__faber_rt_v1_inf_text(arena, inf_rounded)), "1");
        });
    }
}

#[test]
fn rt_v1_rational_arithmetic_compare_and_text() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let half =
                __faber_rt_v1_rational_from_texts(arena, mk_text(arena, "2"), mk_text(arena, "4"));
            let third = __faber_rt_v1_rational_parse(arena, mk_text(arena, "1/3"));
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 0);
            assert_eq!(read_text(__faber_rt_v1_rational_text(arena, half)), "1/2");
            let sum = __faber_rt_v1_rational_binary(arena, 0, half, third);
            assert_eq!(read_text(__faber_rt_v1_rational_text(arena, sum)), "5/6");
            let prod = __faber_rt_v1_rational_binary(arena, 2, half, third);
            assert_eq!(read_text(__faber_rt_v1_rational_text(arena, prod)), "1/6");
            assert_eq!(__faber_rt_v1_rational_compare(arena, half, third), 1);
            let neg = __faber_rt_v1_rational_unary(arena, 0, half);
            assert_eq!(read_text(__faber_rt_v1_rational_text(arena, neg)), "-1/2");
            let abs = __faber_rt_v1_rational_unary(arena, 1, neg);
            assert_eq!(__faber_rt_v1_rational_compare(arena, abs, half), 0);
            let num = __faber_rt_v1_rational_numerator(arena, sum);
            let den = __faber_rt_v1_rational_denominator(arena, sum);
            assert_eq!(read_text(__faber_rt_v1_inf_text(arena, num)), "5");
            assert_eq!(read_text(__faber_rt_v1_inf_text(arena, den)), "6");
        });
    }
}

#[test]
fn rt_v1_complex_construction_ops_and_bytes() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let f64_fmt = (1 << 16) | (11 << 8) | 52;
            let a = __faber_rt_v1_complex_new(arena, 3.0, 4.0, f64_fmt);
            let b = __faber_rt_v1_complex_new(arena, 1.0, -2.0, f64_fmt);
            assert!((__faber_rt_v1_complex_re(arena, a) - 3.0).abs() < 1e-12);
            assert!((__faber_rt_v1_complex_im(arena, a) - 4.0).abs() < 1e-12);
            assert!((__faber_rt_v1_complex_abs(arena, a, f64_fmt) - 5.0).abs() < 1e-12);
            let sum = __faber_rt_v1_complex_binary(arena, 0, a, b, f64_fmt);
            assert!((__faber_rt_v1_complex_re(arena, sum) - 4.0).abs() < 1e-12);
            assert!((__faber_rt_v1_complex_im(arena, sum) - 2.0).abs() < 1e-12);
            let conj = __faber_rt_v1_complex_unary(arena, 1, a, f64_fmt);
            assert!((__faber_rt_v1_complex_im(arena, conj) + 4.0).abs() < 1e-12);
            assert_eq!(__faber_rt_v1_complex_cmp(arena, 0, a, a), 1);
            assert_eq!(__faber_rt_v1_complex_cmp(arena, 1, a, b), 1);
            let encoded = __faber_rt_v1_complex_to_bytes(arena, a, f64_fmt, 0);
            let decoded = __faber_rt_v1_complex_from_bytes(arena, encoded, f64_fmt, 0);
            assert_eq!(__faber_rt_v1_complex_cmp(arena, 0, a, decoded), 1);
            assert!(!read_text(__faber_rt_v1_complex_to_text(arena, a)).is_empty());
        });
    }
}

#[test]
fn rt_v1_param_floats_and_f16_round_trip() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let f16_bits = __faber_rt_v1_f16_to_bits(arena, 1.5);
            assert_eq!(f16_bits, 0x3E00);
            assert!((__faber_rt_v1_f16_from_bits(arena, f16_bits) - 1.5).abs() < 1e-12);

            let bf16_fmt = (1 << 16) | (8 << 8) | 7;
            let bf16_bits = __faber_rt_v1_param_float_to_bits(arena, 1.5, bf16_fmt);
            assert!(
                (__faber_rt_v1_param_float_from_bits(arena, bf16_bits, bf16_fmt) - 1.5).abs()
                    < 1e-12
            );
            let rounded = __faber_rt_v1_param_float_round(arena, 1.0001, bf16_fmt);
            assert!((rounded - 1.0).abs() < 1e-12);
            let fma = __faber_rt_v1_float_fma(arena, 2.0, 3.0, 4.0, bf16_fmt);
            assert!((fma - 10.0).abs() < 1e-12);
            let scaled = __faber_rt_v1_float_ldexp(arena, 1.0, 3, 0, bf16_fmt);
            assert!((scaled - 8.0).abs() < 1e-12);
        });
    }
}

#[test]
fn rt_v1_interval_combine_query_materialize_and_text() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let left = __faber_rt_v1_interval_new(arena, 1, 5, 0);
            let right = __faber_rt_v1_interval_new(arena, 3, 7, 1);
            assert_eq!(__faber_rt_v1_interval_start(arena, left), 1);
            assert_eq!(__faber_rt_v1_interval_end(arena, left), 5);
            assert_eq!(__faber_rt_v1_interval_inclusive(arena, left), 0);
            assert_eq!(__faber_rt_v1_interval_step(arena, left), 1);
            assert_eq!(read_text(__faber_rt_v1_interval_text(arena, left)), "1‥5");
            assert_eq!(read_text(__faber_rt_v1_interval_text(arena, right)), "3…7");

            assert_eq!(__faber_rt_v1_interval_query(arena, 0, left, 0), 4);
            assert_eq!(__faber_rt_v1_interval_query(arena, 1, left, 4), 1);
            assert_eq!(__faber_rt_v1_interval_query(arena, 1, left, 5), 0);
            assert_eq!(__faber_rt_v1_interval_query(arena, 2, left, 9), 4);

            let inter = __faber_rt_v1_interval_combine(arena, 0, left, right);
            assert!(!inter.is_null());
            assert_eq!(read_text(__faber_rt_v1_interval_text(arena, inter)), "3‥5");

            let arr = __faber_rt_v1_interval_materialize_array(arena, inter);
            assert_eq!(__faber_rt_v1_array_length(arena, arr), 2);
            assert_eq!(__faber_rt_v1_array_get(arena, arr, 0), 3);
            assert_eq!(__faber_rt_v1_array_get(arena, arr, 1), 4);

            let stepped = __faber_rt_v1_interval_new_stepped(arena, 0, 10, 1, 2);
            assert_eq!(
                read_text(__faber_rt_v1_interval_text(arena, stepped)),
                "0…10 per 2"
            );
            assert_eq!(__faber_rt_v1_interval_query(arena, 0, stepped, 0), 6);
            assert_eq!(__faber_rt_v1_interval_relation(arena, 0, inter, left), 1);

            // Empty half-open interval (5..5) is monotonic and allowed.
            let empty = __faber_rt_v1_interval_new(arena, 5, 5, 0);
            assert_eq!(__faber_rt_v1_interval_query(arena, 0, empty, 0), 0);
        });
    }
}

#[test]
fn rt_v1_interval_new_reversed_bounds_traps_monotonic() {
    const ENV_KEY: &str = "FABER_RT_V1_INTERVAL_TRAP_CHILD";
    if std::env::var_os(ENV_KEY).is_some() {
        unsafe {
            with_run_arena(Vec::new(), |arena| {
                let _ = __faber_rt_v1_interval_new(arena.cast::<Arena>(), 5, 1, 0);
            });
        }
        return;
    }
    let exe = std::env::current_exe().expect("current test binary");
    let output = std::process::Command::new(exe)
        .arg("--exact")
        .arg("rt_v1_numerics::rt_v1_numerics_test::rt_v1_interval_new_reversed_bounds_traps_monotonic")
        .arg("--nocapture")
        .env(ENV_KEY, "1")
        .output()
        .expect("spawn isolated interval trap test");
    assert!(!output.status.success(), "reversed bounds must trap");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("monotonic"),
        "expected monotonic trap message, got: {stderr:?}"
    );
}

#[test]
fn rt_v1_conversion_status_codes_for_failing_inf_dec_and_complex() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();

            // float -> inf with NaN and +inf sets status 7 and returns null.
            let nan_inf = __faber_rt_v1_inf_from_float(arena, f64::NAN, 3);
            assert!(nan_inf.is_null());
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 7);
            let pos_inf = __faber_rt_v1_inf_from_float(arena, f64::INFINITY, 3);
            assert!(pos_inf.is_null());
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 7);

            // Out-of-range inf -> i64 and negative inf -> u64 set status 6.
            let huge = __faber_rt_v1_inf_digits(arena, mk_text(arena, "99999999999999999999999"));
            assert_eq!(__faber_rt_v1_inf_to_int(arena, huge, i64::MIN, i64::MAX), 0);
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 6);
            let neg = __faber_rt_v1_inf_int(arena, -1);
            assert_eq!(__faber_rt_v1_inf_to_u64(arena, neg), 0);
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 6);

            // Malformed text -> decimal sets status 1; out-of-range decimal -> i64 sets status 4.
            let bad_dec = __faber_rt_v1_dec_from_text(arena, mk_text(arena, "not-a-dec"));
            assert!(bad_dec.is_null());
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 1);
            let big_dec = __faber_rt_v1_dec_from_text(arena, mk_text(arena, "1000"));
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 0);
            assert_eq!(__faber_rt_v1_dec_to_int(arena, big_dec, 3, -100, 100), 0);
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 4);

            // Wrong-length bytes -> complex sets status 1 and returns null.
            let f64_fmt = (1 << 16) | (11 << 8) | 52;
            let short = mk_text(arena, "x");
            let bad_cpx = __faber_rt_v1_complex_from_bytes(arena, short, f64_fmt, 0);
            assert!(bad_cpx.is_null());
            assert_eq!(__faber_rt_v1_numeric_parse_status(arena), 1);
        });
    }
}

#[test]
fn rt_v1_math_f64_multi_arg_and_approx_int() {
    unsafe {
        with_run_arena(Vec::new(), |arena| {
            let arena = arena.cast::<Arena>();
            let cases: &[(i32, f64, f64)] = &[
                (0, 1.0, 1.0_f64.exp()),
                (1, std::f64::consts::E, 1.0),
                (2, 100.0, 2.0),
                (3, 0.5, 0.5_f64.sin()),
                (4, 0.5, 0.5_f64.cos()),
                (5, 0.5, 0.5_f64.tan()),
                (6, 27.0, 3.0),
                (7, 0.5, 0.5_f64.asin()),
                (8, 0.5, 0.5_f64.acos()),
                (9, 1.0, 1.0_f64.atan()),
                (10, 0.5, 0.5_f64.sinh()),
                (11, 0.5, 0.5_f64.cosh()),
                (12, 0.5, 0.5_f64.tanh()),
                (13, 0.5, 0.5_f64.asinh()),
                (14, 1.5, 1.5_f64.acosh()),
                (15, 0.5, 0.5_f64.atanh()),
                (16, 3.0, 8.0),
                (17, 8.0, 3.0),
                (18, 0.5, 0.5_f64.exp_m1()),
                (19, 0.5, 0.5_f64.ln_1p()),
                (20, 9.0, 3.0),
                (21, 4.0, 0.5),
                (22, -3.5, -1.0),
                (23, 2.7, 2.0),
                (24, 2.1, 3.0),
                (25, 2.5, 2.0),
                (26, -2.9, -2.0),
            ];
            for &(op, x, expected) in cases {
                let got = __faber_rt_v1_math_f64(arena, op, x);
                assert!(
                    (got - expected).abs() < 1e-12,
                    "math_f64 op={op} x={x}: got={got} expected={expected}"
                );
            }
            // GELU(0) == 0, GELU(1) ~= 0.8411919906082768.
            let g0 = __faber_rt_v1_math_f64(arena, 27, 0.0);
            assert_eq!(g0, 0.0);
            let scale = (2.0_f64 / std::f64::consts::PI).sqrt();
            let g1_expected = 0.5 * 1.0 * (1.0 + (scale * (1.0 + 0.044715)).tanh());
            assert!((__faber_rt_v1_math_f64(arena, 27, 1.0) - g1_expected).abs() < 1e-12);
            // Unknown op returns NaN.
            assert!(__faber_rt_v1_math_f64(arena, 99, 1.0).is_nan());
            // NaN signum stays NaN.
            assert!(__faber_rt_v1_math_f64(arena, 22, f64::NAN).is_nan());

            assert!(
                (__faber_rt_v1_float_atan2(arena, 1.0, 1.0) - std::f64::consts::FRAC_PI_4).abs()
                    < 1e-12
            );
            assert!((__faber_rt_v1_float_hypot(arena, 3.0, 4.0) - 5.0).abs() < 1e-12);
            assert!((__faber_rt_v1_float_rem(arena, -7.5, 2.0) - (-1.5)).abs() < 1e-12);

            let mut cos_out = 0.0_f64;
            let s = __faber_rt_v1_float_sincos(arena, 0.7, &mut cos_out);
            assert!((s - 0.7_f64.sin()).abs() < 1e-12);
            assert!((cos_out - 0.7_f64.cos()).abs() < 1e-12);
            let s_null = __faber_rt_v1_float_sincos(arena, 0.7, std::ptr::null_mut());
            assert!((s_null - 0.7_f64.sin()).abs() < 1e-12);

            assert_eq!(
                __faber_rt_v1_approx_int(arena, 1_000_000_000, 1_000_000_001),
                1
            );
            assert_eq!(__faber_rt_v1_approx_int(arena, 100, 101), 0);
        });
    }
}
