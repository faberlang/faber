// WHY: the float assertions are exact-bit claims (the helpers are pure comparisons), and the
// panic messages are the pinned trap texts.
#![allow(clippy::float_cmp)]

use super::{
    add, approx_f32, approx_f64, approx_int, cmp_int_float, cmp_scaled_float, div, div_word, fit,
    int, mul, pow, rem, rem_word, shl, shr, store, store_inferred, sub,
};
use super::{floor_div_native, floor_rem_native};
use std::cmp::Ordering;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// The text of the panic a call raises (`None` when it returns).
fn panic_text<R>(call: impl FnOnce() -> R) -> Option<String> {
    catch_unwind(AssertUnwindSafe(call)).err().map(|payload| {
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| {
                payload
                    .downcast_ref::<&str>()
                    .map(|text| (*text).to_owned())
            })
            .unwrap_or_default()
    })
}

const LOW: i128 = -9_223_372_036_854_775_808;
const HIGH: i128 = 18_446_744_073_709_551_615;

#[test]
fn wide_product_division_and_remainder_zero_use_the_integer_trap() {
    for remainder in [false, true] {
        let value = super::product_wide::<4>(i128::MAX).mul_i128(i128::MAX);
        let failure = if remainder {
            panic_text(|| value.rem_i128(0))
        } else {
            panic_text(|| value.div_i128(0))
        };
        assert_eq!(failure.as_deref(), Some("integer division failed"));
    }
}

#[test]
fn wide_pair_division_and_remainder_zero_use_the_integer_trap() {
    for remainder in [false, true] {
        let value = super::product_wide::<4>(i128::MAX).mul_i128(i128::MAX);
        let zero = super::product_wide::<4>(0).mul_i128(1);
        let failure = if remainder {
            panic_text(|| value.rem_wide(zero))
        } else {
            panic_text(|| value.div_wide(zero))
        };
        assert_eq!(failure.as_deref(), Some("integer division failed"));
    }
}

#[test]
fn int_accepts_the_window_and_traps_outside_it() {
    assert_eq!(int(Some(LOW)), LOW);
    assert_eq!(int(Some(HIGH)), HIGH);
    assert_eq!(int(Some(0)), 0);
    assert_eq!(
        panic_text(|| int(Some(LOW - 1))).as_deref(),
        Some("integer overflow")
    );
    assert_eq!(
        panic_text(|| int(Some(HIGH + 1))).as_deref(),
        Some("integer overflow")
    );
    assert_eq!(
        panic_text(|| int(None)).as_deref(),
        Some("integer overflow")
    );
}

#[test]
fn fit_narrows_or_traps_numerus_overflow() {
    assert_eq!(fit::<i8>(127), 127_i8);
    assert_eq!(fit::<u8>(0), 0_u8);
    assert_eq!(
        panic_text(|| fit::<i8>(128)).as_deref(),
        Some("integer overflow")
    );
    assert_eq!(
        panic_text(|| fit::<u8>(-1)).as_deref(),
        Some("integer overflow")
    );
}

#[test]
fn pow_is_exact_and_traps_a_negative_exponent_or_overflow() {
    assert_eq!(pow(2, 10), 1024);
    assert_eq!(pow(-3, 3), -27);
    assert_eq!(pow(7, 0), 1);
    assert_eq!(pow(2, 63), 1_i128 << 63);
    assert_eq!(
        panic_text(|| pow(2, -1)).as_deref(),
        Some("integer power failed: negative exponent")
    );
    assert_eq!(
        panic_text(|| pow(2, 65)).as_deref(),
        Some("integer overflow")
    );
}

#[test]
fn div_floors_and_rem_takes_the_divisor_sign() {
    assert_eq!(div(7, 2), 3);
    assert_eq!(div(-7, 2), -4);
    assert_eq!(div(7, -2), -4);
    assert_eq!(div(-7, -2), 3);
    assert_eq!(rem(7, 2), 1);
    assert_eq!(rem(-7, 2), 1);
    assert_eq!(rem(7, -2), -1);
    assert_eq!(rem(-7, -2), -1);
    assert_eq!(
        panic_text(|| div(1, 0)).as_deref(),
        Some("integer division failed")
    );
    assert_eq!(
        panic_text(|| rem(1, 0)).as_deref(),
        Some("integer division failed")
    );
    assert_eq!(div_word(-7, 2), -4);
    assert_eq!(rem_word(-7, 2), 1);
    assert_eq!(
        panic_text(|| div_word(1, 0)).as_deref(),
        Some("modular division failed")
    );
    assert_eq!(
        panic_text(|| rem_word(1, 0)).as_deref(),
        Some("modular division failed")
    );
}

#[test]
fn native_floor_division_matches_the_exact_carrier_over_the_whole_i8_grid() {
    for a in i8::MIN..=i8::MAX {
        for b in i8::MIN..=i8::MAX {
            if b == 0 {
                continue; // the zero divisor is a trap, pinned below
            }
            if a == i8::MIN && b == -1 {
                // The true quotient 2^7 is legal in the ether but not in i8:
                // the native helper declines and the caller falls back.
                assert_eq!(floor_div_native(a, b), None);
                assert_eq!(floor_rem_native(a, b), Some(0_i8));
                continue;
            }
            assert_eq!(
                floor_div_native(a, b),
                Some(div(i128::from(a), i128::from(b)) as i8),
                "{a} / {b}"
            );
            assert_eq!(
                floor_rem_native(a, b),
                Some(rem(i128::from(a), i128::from(b)) as i8),
                "{a} % {b}"
            );
        }
    }
}

#[test]
fn native_floor_division_matches_the_exact_carrier_over_the_whole_u8_grid() {
    for a in u8::MIN..=u8::MAX {
        for b in u8::MIN..=u8::MAX {
            if b == 0 {
                continue;
            }
            // Unsigned widths have no MIN/-1 edge: every quotient fits.
            assert_eq!(
                floor_div_native(a, b),
                Some(div(i128::from(a), i128::from(b)) as u8),
                "{a} / {b}"
            );
            assert_eq!(
                floor_rem_native(a, b),
                Some(rem(i128::from(a), i128::from(b)) as u8),
                "{a} % {b}"
            );
        }
    }
}

#[test]
fn native_floor_division_matches_the_exact_carrier_at_the_i64_edges() {
    let edges = [i64::MIN, -7, -1, 0, 1, 7, i64::MAX];
    for &a in &edges {
        for &b in &edges {
            if b == 0 {
                continue;
            }
            if a == i64::MIN && b == -1 {
                assert_eq!(floor_div_native(a, b), None);
                assert_eq!(floor_rem_native(a, b), Some(0_i64));
                continue;
            }
            assert_eq!(
                floor_div_native(a, b),
                Some(div(i128::from(a), i128::from(b)) as i64),
                "{a} / {b}"
            );
            assert_eq!(
                floor_rem_native(a, b),
                Some(rem(i128::from(a), i128::from(b)) as i64),
                "{a} % {b}"
            );
        }
    }
}

#[test]
fn native_floor_division_traps_a_zero_divisor_like_the_exact_helpers() {
    assert_eq!(
        panic_text(|| floor_div_native(1_i8, 0_i8)).as_deref(),
        Some("integer division failed")
    );
    assert_eq!(
        panic_text(|| floor_rem_native(1_i8, 0_i8)).as_deref(),
        Some("integer division failed")
    );
    assert_eq!(
        panic_text(|| floor_div_native(1_i64, 0_i64)).as_deref(),
        Some("integer division failed")
    );
    assert_eq!(
        panic_text(|| floor_rem_native(1_u64, 0_u64)).as_deref(),
        Some("integer division failed")
    );
}

#[test]
fn shifts_are_unmasked_and_trap_a_negative_count() {
    assert_eq!(shl(1, 10), 1024);
    assert_eq!(shl(0, 1_000), 0);
    assert_eq!(shl(1, 63), 1_i128 << 63);
    assert_eq!(shr(1024, 10), 1);
    assert_eq!(shr(-1, 200), -1);
    assert_eq!(shr(5, 200), 0);
    assert_eq!(shr(-8, 1), -4);
    assert_eq!(
        panic_text(|| shl(1, -1)).as_deref(),
        Some("negative shift count")
    );
    assert_eq!(
        panic_text(|| shr(1, -1)).as_deref(),
        Some("negative shift count")
    );
    assert_eq!(
        panic_text(|| shl(1, 65)).as_deref(),
        Some("integer overflow")
    );
    assert_eq!(
        panic_text(|| shl(HIGH, 1)).as_deref(),
        Some("integer overflow")
    );
}

#[test]
fn add_sub_mul_compute_exactly_and_trap_outside_the_window_like_int() {
    assert_eq!(add(2, 3), 5);
    assert_eq!(sub(2, 3), -1);
    assert_eq!(mul(-4, 5), -20);
    assert_eq!(add(HIGH, 0), HIGH);
    assert_eq!(sub(LOW, 0), LOW);
    // The same trap text as `int(checked_op)`, and the same window.
    for trapped in [
        panic_text(|| add(HIGH, 1)),
        panic_text(|| sub(LOW, 1)),
        panic_text(|| mul(HIGH, 2)),
        panic_text(|| int(HIGH.checked_mul(2))),
        // `i128` overflow (the `checked_*` `None` case) traps the same way.
        panic_text(|| mul(i128::MAX, 2)),
        panic_text(|| add(i128::MAX, 1)),
        panic_text(|| sub(i128::MIN, 1)),
    ] {
        assert_eq!(trapped.as_deref(), Some("integer overflow"));
    }
}

#[test]
fn store_inferred_appends_the_inferred_note_before_the_unsigned_note() {
    assert_eq!(store_inferred::<u8>(255, "x", " (inferred)"), 255_u8);
    assert_eq!(
        panic_text(|| store_inferred::<i8>(300, "x", " (inferred)")).as_deref(),
        Some("300 does not fit in `i8` (x) (inferred)")
    );
    assert_eq!(
        panic_text(|| store_inferred::<u8>(-1, "x", "")).as_deref(),
        Some("-1 does not fit in `u8` (x) (a negative value cannot be stored in an unsigned slot)")
    );
}

#[test]
fn store_narrows_or_traps_with_the_slot_the_site_and_the_unsigned_note() {
    assert_eq!(store::<u8>(255, "return"), 255_u8);
    assert_eq!(store::<i64>(-5, "return"), -5_i64);
    assert_eq!(
        panic_text(|| store::<i8>(300, "x")).as_deref(),
        Some("300 does not fit in `i8` (x)")
    );
    assert_eq!(
        panic_text(|| store_inferred::<i8>(300, "x", " (inferred)")).as_deref(),
        Some("300 does not fit in `i8` (x) (inferred)")
    );
    assert_eq!(
        panic_text(|| store::<u8>(-1, "x")).as_deref(),
        Some("-1 does not fit in `u8` (x) (a negative value cannot be stored in an unsigned slot)")
    );
    assert_eq!(
        panic_text(|| store_inferred::<u8>(-1, "x", " (inferred)")).as_deref(),
        Some(
            "-1 does not fit in `u8` (x) (inferred) (a negative value cannot be stored in an unsigned slot)"
        )
    );
    // A negative value outside a signed slot carries no unsigned note.
    assert_eq!(
        panic_text(|| store::<i8>(-129, "x")).as_deref(),
        Some("-129 does not fit in `i8` (x)")
    );
}

#[test]
fn approx_comparisons_use_the_one_part_in_a_billion_tolerance() {
    assert!(approx_int(1_000_000_000, 1_000_000_001));
    assert!(!approx_int(1_000_000_000, 1_000_000_002));
    assert!(approx_int(0, 0));
    assert!(approx_f64(1.0, 1.0 + 1e-10));
    assert!(!approx_f64(1.0, 1.0 + 1e-8));
    assert!(approx_f32(1.0, 1.0 + 1e-10));
    assert!(!approx_f32(1.0, 1.0 + 1e-3));
}

#[test]
fn cmp_int_float_compares_true_values() {
    assert_eq!(cmp_int_float(3, 3.0), Some(Ordering::Equal));
    assert_eq!(cmp_int_float(3, 3.5), Some(Ordering::Less));
    assert_eq!(cmp_int_float(3, 2.5), Some(Ordering::Greater));
    assert_eq!(cmp_int_float(-3, -3.5), Some(Ordering::Greater));
    assert_eq!(cmp_int_float(0, f64::NAN), None);
    assert_eq!(
        cmp_int_float(i128::MAX, f64::INFINITY),
        Some(Ordering::Less)
    );
    assert_eq!(
        cmp_int_float(i128::MIN, f64::NEG_INFINITY),
        Some(Ordering::Greater)
    );
    // 2^63 + 1 is not representable as a float: the true values differ.
    assert_eq!(
        cmp_int_float((1_i128 << 63) + 1, 9_223_372_036_854_775_808.0),
        Some(Ordering::Greater)
    );
}

#[test]
fn cmp_scaled_float_compares_true_values() {
    // 1.5 as a scale-10 carrier.
    assert_eq!(cmp_scaled_float(15, 10, 1.5), Some(Ordering::Equal));
    assert_eq!(cmp_scaled_float(15, 10, 1.6), Some(Ordering::Less));
    assert_eq!(cmp_scaled_float(15, 10, 1.4), Some(Ordering::Greater));
    assert_eq!(cmp_scaled_float(-15, 10, -1.5), Some(Ordering::Equal));
    assert_eq!(cmp_scaled_float(-15, 10, -1.4), Some(Ordering::Less));
    assert_eq!(cmp_scaled_float(1, 10, f64::NAN), None);
    // 0.1 is not the float 0.1: the exact decimal is smaller than the double.
    assert_eq!(cmp_scaled_float(1, 10, 0.1), Some(Ordering::Less));
    assert_eq!(cmp_scaled_float(0, 1, f64::INFINITY), Some(Ordering::Less));
    assert_eq!(
        cmp_scaled_float(0, 1, f64::NEG_INFINITY),
        Some(Ordering::Greater)
    );
}

/// `approx_int` is a `const fn` (a genus `static` field above 2^53 is a Rust
/// associated const): every verdict below is evaluated by the compiler, and the
/// runtime assertion repeats it. The rows are the edges the exact rule exists
/// for: opposite signs, `MIN` magnitudes, scaled products past 2^64.
#[test]
fn approx_int_is_const_evaluable_and_exact_at_the_edges() {
    const U64_MAX: i128 = 18_446_744_073_709_551_615;
    const I64_MIN: i128 = -9_223_372_036_854_775_808;
    const I64_MAX: i128 = 9_223_372_036_854_775_807;
    const I32_MIN: i128 = -2_147_483_648;
    const ROWS: [(bool, bool); 16] = [
        (approx_int(5, -5), false),
        (approx_int(-5, 5), false),
        (approx_int(0, 0), true),
        (approx_int(I64_MAX, -I64_MAX), false),
        (approx_int(I64_MIN, I64_MIN + 1), true),
        (approx_int(I64_MIN, 0), false),
        (approx_int(I32_MIN, I32_MIN + 1), true),
        (approx_int(I32_MIN, I32_MIN + 10), false),
        (approx_int(1_000_000_000, 999_999_999), true),
        (approx_int(999_999_999, 999_999_998), false),
        (approx_int(U64_MAX, U64_MAX - 1000), true),
        (approx_int(U64_MAX, U64_MAX - 18_446_744_073), true),
        (approx_int(U64_MAX, U64_MAX - 18_446_744_074), false),
        (approx_int(U64_MAX, U64_MAX - 20_000_000_000), false),
        (approx_int(U64_MAX, 0), false),
        (
            approx_int(9_007_199_254_740_993, 9_007_199_254_740_992),
            true,
        ),
    ];
    for (index, (got, want)) in ROWS.into_iter().enumerate() {
        assert_eq!(got, want, "row {index}");
    }
}
