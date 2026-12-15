//! Exact decimal list reductions and their separate scale-8 store boundary.

use super::*;

fn sum(values: &[(i128, u32)]) -> *const u8 {
    let arena = crate::test_arena_ptr();
    let items: Vec<_> = values
        .iter()
        .map(|&(carrier, scale)| (crate::TAG_DEC, make(arena, carrier, scale) as i64))
        .collect();
    let list = crate::list_new_from(arena, &items);
    // SAFETY: every list payload above is a live decimal from this arena.
    unsafe { __faber_clif_v1_list_sum_dec(arena, list) }
}

#[test]
fn decimal_sum_is_exact_and_empty_sum_is_decimal_zero() {
    for (values, expected) in [
        (vec![], "0"),
        (
            vec![(10_000_000, 8), (20_000_000, 8), (30_000_000, 8)],
            "0.6",
        ),
        (vec![(5, 9), (5, 9)], "0.00000001"),
        (
            vec![
                (i128::from(i64::MAX), 8),
                (i128::from(i64::MAX), 8),
                (-i128::from(i64::MAX), 8),
            ],
            "92233720368.54775807",
        ),
    ] {
        assert_eq!(unsafe { text(sum(&values)) }, expected);
    }
}

#[test]
fn decimal_sum_rounds_half_even_only_when_stored() {
    let arena = crate::test_arena_ptr();
    for (values, exact, stored) in [
        ([(5, 9), (0, 8)], "0.000000005", "0"),
        ([(5, 9), (10, 9)], "0.000000015", "0.00000002"),
        ([(15, 9), (10, 9)], "0.000000025", "0.00000002"),
        ([(-15, 9), (-10, 9)], "-0.000000025", "-0.00000002"),
    ] {
        let result = sum(&values);
        assert_eq!(unsafe { text(result) }, exact);
        let result = unsafe { __faber_clif_v1_dec_store(arena, result) };
        assert!(!result.is_null());
        assert_eq!(unsafe { text(result) }, stored);
    }
}

#[test]
fn decimal_sum_keeps_out_of_slot_totals_until_a_store() {
    let arena = crate::test_arena_ptr();
    let result = sum(&[(i128::from(i64::MAX), 8), (1, 8)]);
    assert_eq!(unsafe { text(result) }, "92233720368.54775808");
    assert!(unsafe { __faber_clif_v1_dec_store(arena, result) }.is_null());
}

#[test]
fn decimal_float_order_keeps_exact_boundaries_and_non_finite_values() {
    use Ordering::{Equal, Greater, Less};
    for (carrier, scale, float, expected) in [
        (1, 1, 0.1, Some(Less)),
        (-1, 1, -0.1, Some(Greater)),
        (0, 8, 1e-12, Some(Less)),
        (0, 8, -1e-12, Some(Greater)),
        (1, 8, f64::from_bits(1), Some(Greater)),
        (5, 1, 0.5, Some(Equal)),
        (5 * 10_i128.pow(29) + 1, 30, 0.5, Some(Greater)),
        (
            i128::MIN,
            0,
            -170_141_183_460_469_231_731_687_303_715_884_105_728.0,
            Some(Equal),
        ),
        (i128::MIN, 8, -1e100, Some(Greater)),
        (i128::MAX, 8, 1e100, Some(Less)),
        (1, 8, f64::INFINITY, Some(Less)),
        (-1, 8, f64::NEG_INFINITY, Some(Greater)),
        (0, 8, -0.0, Some(Equal)),
        (1, 8, f64::NAN, None),
    ] {
        assert_eq!(
            decimal_float_order(&Num::Small(carrier, scale), float),
            expected
        );
    }
    let arena = crate::test_arena_ptr();
    let value = make(arena, 150_000_000, 8);
    // The exact comparison must not allocate a rounded decimal operand.
    let allocations = unsafe { &*arena }.allocations();
    for _ in 0..100 {
        // SAFETY: the decimal is live in this test arena.
        assert_eq!(
            unsafe { __faber_clif_v1_dec_float_compare(arena, value, 1.0) },
            1
        );
    }
    assert_eq!(unsafe { &*arena }.allocations(), allocations);
}

#[test]
fn decimal_float_order_agrees_with_unbounded_cross_products() {
    use crate::magnus::Magnus;
    let mut random = 0x7c91_2536_af02_42db_u64;
    for sample in 0..10_000 {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        let carrier = i128::from(random) * i128::from(random.rotate_left(23).cast_signed());
        let scale = sample % 39;
        let float = f64::from_bits(random.rotate_left(37));
        if !float.is_finite() || float == 0.0 {
            continue;
        }
        let bits = float.abs().to_bits();
        let exponent = i32::try_from((bits >> 52) & 0x7ff).expect("11 bits");
        let fraction = bits & ((1_u64 << 52) - 1);
        let (mantissa, exponent) = if exponent == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1_u64 << 52), exponent - 1075)
        };
        let mut left = Magnus::from_i128(carrier);
        let signed = if float.is_sign_negative() {
            -i128::from(mantissa)
        } else {
            i128::from(mantissa)
        };
        let mut right = Magnus::from_i128(signed) * Magnus::from_i128(10_i128.pow(scale));
        if exponent < 0 {
            left = left
                .shl(u64::from(exponent.unsigned_abs()))
                .expect("bounded shift");
        } else {
            right = right
                .shl(u64::try_from(exponent).expect("nonnegative"))
                .expect("bounded shift");
        }
        assert_eq!(
            decimal_float_order(&Num::Small(carrier, scale), float),
            Some(left.cmp(&right)),
            "sample {sample}"
        );
    }
}

#[test]
#[ignore = "focused timing receipt; run explicitly with --nocapture"]
fn decimal_float_comparison_avoids_conversion_timings() {
    let arena = crate::test_arena_ptr();
    let value = make(arena, 150_000_000, 8);
    let mut before = Vec::new();
    let mut after = Vec::new();
    for repeat in 0..8 {
        for direct in [repeat % 2 == 0, repeat % 2 != 0] {
            let start = std::time::Instant::now();
            for _ in 0..100_000 {
                let float = std::hint::black_box(1.0);
                // SAFETY: all handles used by the comparison are live in this arena.
                let order = unsafe {
                    if direct {
                        __faber_clif_v1_dec_float_compare(arena, std::hint::black_box(value), float)
                    } else {
                        let other = __faber_clif_v1_dec_from_float(arena, float);
                        __faber_clif_v1_dec_compare(arena, std::hint::black_box(value), other)
                    }
                };
                assert_eq!(std::hint::black_box(order), 1);
            }
            if repeat != 0 {
                let ns = start.elapsed().as_nanos() / 100_000;
                if direct {
                    after.push(ns);
                } else {
                    before.push(ns);
                }
            }
        }
    }
    eprintln!("decimal-float comparison ns/op before={before:?} after={after:?}");
}

fn handle(carrier: i128, scale: u32) -> *const u8 {
    make(crate::test_arena_ptr(), carrier, scale)
}

fn binary(op: i32, left: *const u8, right: *const u8) -> *const u8 {
    // SAFETY: both handles come from `make` or an earlier result.
    unsafe { __faber_clif_v1_dec_binary(crate::test_arena_ptr(), left, right, op) }
}

#[test]
fn products_beyond_the_carrier_stay_exact() {
    // 123.78901234 ^ 4 has carrier 12378901234^4 (about 2.3e40) at scale 32.
    let big = handle(12_378_901_234, 8);
    let square = binary(2, big, big);
    let fourth = binary(2, square, square);
    assert_eq!(
        unsafe { text(fourth) },
        "234816381.64733873648658106933288888235536"
    );
    let half = handle(50_000_000, 8);
    assert_eq!(unsafe { order(fourth, half) }, Ordering::Greater);
    let negated = unsafe { __faber_clif_v1_dec_neg(crate::test_arena_ptr(), fourth) };
    assert_eq!(unsafe { order(negated, half) }, Ordering::Less);
    // Dividing one square back out returns the other exactly.
    let root = binary(3, fourth, square);
    assert_eq!(unsafe { text(root) }, unsafe { text(square) });
}

#[test]
fn wide_values_return_to_the_narrow_form_and_round_at_the_store() {
    let arena = crate::test_arena_ptr();
    let big = handle(i128::from(i64::MAX), 8);
    let wide = binary(2, binary(2, big, big), binary(2, big, big));
    // (i64::MAX^2)^2 exceeds i128; dividing one square back out is exact again.
    let narrow = binary(3, wide, binary(2, big, big));
    assert_eq!(unsafe { text(narrow) }, unsafe {
        text(binary(2, big, big))
    });
    // Beyond the i64 slot: the store reports failure with the exact value.
    assert!(unsafe { __faber_clif_v1_dec_store(arena, wide) }.is_null());
    // A wide product below the slot rounds half-even at the store only.
    let tiny = handle(3, 8);
    let cube = binary(2, binary(2, tiny, tiny), tiny);
    let sixth = binary(2, cube, cube);
    let eighth = binary(2, binary(2, sixth, tiny), tiny);
    let ninth = binary(2, eighth, tiny);
    let tenth = binary(2, ninth, tiny);
    assert_eq!(unsafe { order(tenth, handle(0, 8)) }, Ordering::Greater);
    let stored = unsafe { __faber_clif_v1_dec_store(arena, tenth) };
    assert_eq!(unsafe { text(stored) }, "0");
}

#[test]
fn wide_sum_difference_remainder_and_division_are_exact() {
    let big = handle(i128::from(i64::MAX), 8);
    let square = binary(2, big, big);
    let wide = binary(2, square, square);
    let one = handle(100_000_000, 8);
    // Adding and subtracting one stay exact beyond the carrier.
    let up = binary(0, wide, one);
    assert_eq!(unsafe { order(up, wide) }, Ordering::Greater);
    assert_eq!(unsafe { text(binary(1, up, wide)) }, "1");
    // Remainder by one is the fraction of the exact value.
    let fraction = binary(4, wide, one);
    assert_eq!(unsafe { order(fraction, one) }, Ordering::Less);
    // A quotient rounds half-even at the larger operand scale: 1 / 3 at scale 8.
    let three = handle(300_000_000, 8);
    assert_eq!(unsafe { text(binary(3, one, three)) }, "0.33333333");
}

#[test]
fn negating_the_most_negative_carrier_does_not_trap() {
    let arena = crate::test_arena_ptr();
    let minimum = handle(i128::MIN, 0);
    let negated = unsafe { __faber_clif_v1_dec_neg(arena, minimum) };
    assert_eq!(
        unsafe { text(negated) },
        "170141183460469231731687303715884105728"
    );
}

#[test]
fn wide_values_convert_to_integers_floats_and_compare_with_integers() {
    let arena = crate::test_arena_ptr();
    let big = handle(i128::from(i64::MAX), 0);
    let wide = binary(2, binary(2, big, big), big);
    let integer = unsafe { __faber_clif_v1_inf_from_dec(arena, wide, 3) };
    assert_eq!(unsafe { crate::inf::text(integer) }, unsafe { text(wide) });
    let float = unsafe { __faber_clif_v1_dec_to_float(arena, wide, 0) };
    assert!((float / 7.846e56 - 1.0).abs() < 1e-3);
    assert_eq!(
        unsafe { __faber_clif_v1_dec_float_compare(arena, wide, f64::MAX) },
        -1
    );
    // The float is the correctly rounded value, so the exact order is its rounding error's sign.
    assert_ne!(
        unsafe { __faber_clif_v1_dec_float_compare(arena, wide, float) },
        2
    );
    // Out of the i64 range of dec_to_int.
    let converted = unsafe { __faber_clif_v1_dec_to_int(arena, wide, 3, i64::MIN, i64::MAX) };
    assert_eq!(converted, 0);
    assert_eq!(
        crate::PARSE_STATUS.load(std::sync::atomic::Ordering::Relaxed),
        4
    );
    let one = unsafe { __faber_clif_v1_inf_from_dec(arena, handle(1, 0), 3) };
    assert_eq!(
        unsafe { crate::inf::__faber_clif_v1_inf_dec_compare(arena, one, wide) },
        -1
    );
}

#[test]
fn scales_beyond_the_i128_power_of_ten_still_compare_and_store() {
    let arena = crate::test_arena_ptr();
    // 3e-8 ^ 9 has scale 72: 10^64 does not fit an i128 alignment factor.
    let tiny = handle(3, 8);
    let mut product = tiny;
    for _ in 0..8 {
        product = binary(2, product, tiny);
    }
    let half = handle(50_000_000, 8);
    assert_eq!(unsafe { order(product, half) }, Ordering::Less);
    assert_eq!(unsafe { order(product, handle(0, 8)) }, Ordering::Greater);
    assert_eq!(
        unsafe { text(__faber_clif_v1_dec_store(arena, product)) },
        "0"
    );
    let float = unsafe { __faber_clif_v1_dec_to_float(arena, product, 0) };
    assert!(float > 0.0 && float < 1e-60);
}

#[test]
fn canonical_matches_naive_trailing_zero_reduction_across_edge_cases() {
    fn naive(mut carrier: i128, mut scale: u32) -> (i128, u32) {
        while scale > STORED_SCALE && carrier % 10 == 0 {
            carrier /= 10;
            scale -= 1;
        }
        if scale <= STORED_SCALE
            && let Some(factor) = 10_i128.checked_pow(STORED_SCALE - scale)
            && let Some(stored) = carrier.checked_mul(factor)
            && i64::try_from(stored).is_ok()
        {
            return (stored, STORED_SCALE);
        }
        (carrier, scale)
    }

    let bases: [i128; 10] = [
        0,
        1,
        -1,
        7,
        -7,
        99_999,
        -99_999,
        i128::from(i64::MAX),
        i128::from(i64::MIN),
        i128::MIN,
    ];
    for base in bases {
        for zeros in 0..=18_u32 {
            let Some(factor) = 10_i128.checked_pow(zeros) else {
                continue;
            };
            let Some(carrier) = base.checked_mul(factor) else {
                continue;
            };
            for scale in [0, 1, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 20, 24, 30] {
                assert_eq!(
                    canonical(carrier, scale),
                    naive(carrier, scale),
                    "carrier={carrier} scale={scale} zeros={zeros}"
                );
            }
        }
    }
    for carrier in [i128::MIN, i128::MAX, i128::MIN + 8, i128::MAX - 7] {
        for scale in [0, 8, 9, 12, 16, 25] {
            assert_eq!(
                canonical(carrier, scale),
                naive(carrier, scale),
                "extreme carrier={carrier} scale={scale}"
            );
        }
    }
}

#[test]
fn dec_store_preserves_destination_arena_ownership_and_rejects_overflow() {
    let dest = crate::arena::Arena::new();
    let dest_ptr = std::ptr::from_ref(&dest);
    let stored = {
        let source = crate::arena::Arena::new();
        let source_ptr = std::ptr::from_ref(&source);
        let value = __faber_clif_v1_dec_stored(source_ptr, 123_456_789);
        // SAFETY: `value` is live in `source`, and the result must live in `dest`.
        let copied = unsafe { __faber_clif_v1_dec_store(dest_ptr, value) };
        assert!(!copied.is_null());
        assert_ne!(copied, value);
        copied
    };
    // `source` has been dropped; reading `stored` from `dest` must stay valid.
    assert_eq!(unsafe { text(stored) }, "1.23456789");

    // Out-of-range scale-8 handle still rejects with null without allocating in `dest`.
    let overflowed = make(dest_ptr, i128::from(i64::MAX) + 1, 8);
    let before_overflow = dest.allocations();
    assert!(unsafe { __faber_clif_v1_dec_store(dest_ptr, overflowed) }.is_null());
    assert_eq!(dest.allocations(), before_overflow);
}

#[test]
fn dec_sqrt_rounds_half_even_at_operand_scale_including_high_scales_and_big_values() {
    let arena = crate::test_arena_ptr();
    for (carrier, scale, expected) in [
        (0_i128, 8_u32, "0"),
        (1, 8, "0.0001"),
        (2, 8, "0.00014142"),
        (3, 8, "0.00017321"),
        (200_000_000, 8, "1.41421356"),
        (400_000_000, 8, "2"),
        (40_000_000_000_000_000, 8, "20000"),
        (i128::from(i64::MAX), 8, "303700.0499976"),
        (25, 2, "0.5"),
        (2, 16, "0.0000000141421356"),
        (20_000_000_000_000_001, 16, "1.4142135623730951"),
        // High-scale `(3e-8)^6 = 729e-48` -> exact `27e-24`
        (729, 48, "0.000000000000000000000027"),
        // Non-perfect square at scale 48 (non-zero trailing digit so canonical keeps scale 48)
        (
            731,
            48,
            "0.000000000000000000000027037011669191549172774138",
        ),
        // High-scale irrational root exceeding i128: (2e-8)^11 = 2048e-88 -> 46-digit Magnus root
        (
            2048,
            88,
            "0.0000000000000000000000000000000000000000004525483399593904156165403917471033851422950001",
        ),
        // High-scale zero
        (0, 48, "0"),
    ] {
        let handle = make(arena, carrier, scale);
        // SAFETY: `handle` is live in `arena`.
        let root = unsafe { __faber_clif_v1_dec_sqrt(arena, handle) };
        assert_eq!(
            unsafe { text(root) },
            expected,
            "sqrt({carrier} * 10^-{scale})"
        );
    }

    // Wide `Num::Big` exact square: `(10^25)^2 = 10^50` at scale 0 -> `10^25`.
    let big_root = Magnus::from_u64(10)
        .potentia(&Magnus::from_u64(25))
        .unwrap();
    let big_square = &big_root * &big_root;
    let big_handle = put_big(arena, big_square, 0);
    // SAFETY: `big_handle` is live in `arena`.
    let big_result = unsafe { __faber_clif_v1_dec_sqrt(arena, big_handle) };
    assert_eq!(unsafe { text(big_result) }, "10000000000000000000000000");

    // Negative narrow and wide inputs are rejected by the pure helper (runtime traps).
    assert!(sqrt_exact_checked(&Num::Small(-1, 8)).is_none());
    assert!(sqrt_exact_checked(&Num::Small(-729, 48)).is_none());
    assert!(sqrt_exact_checked(&Num::Big(-big_root, 0)).is_none());
}

#[test]
fn dec_to_bits_ws_traps_on_carrier_overflow_and_invalid_descriptor() {
    let arena = crate::test_arena_ptr();

    // In-range decimal[8, 2]: -0.01 (carrier -1) -> 0xff; 1.27 (carrier 127) -> 0x7f.
    let neg_cent = make(arena, -1, 2);
    assert_eq!(
        unsafe { __faber_clif_v1_dec_to_bits_ws(arena, neg_cent, 8, 2) },
        0xff
    );
    let max_8_2 = make(arena, 127, 2);
    assert_eq!(
        unsafe { __faber_clif_v1_dec_to_bits_ws(arena, max_8_2, 8, 2) },
        0x7f
    );

    const CHILD: &str = "FABER_TEST_DEC_TO_BITS_TRAP";
    if let Ok(case) = std::env::var(CHILD) {
        match case.as_str() {
            "narrow_overflow" => {
                // 1.00 + 0.50 = 1.50 (carrier 150 > 127 for decimal[8, 2]).
                let a = make(arena, 100, 2);
                let b = make(arena, 50, 2);
                let sum = binary(0, a, b);
                unsafe { __faber_clif_v1_dec_to_bits_ws(arena, sum, 8, 2) };
            }
            "d64_overflow" => {
                let over = make(arena, i128::from(i64::MAX) + 1, 8);
                unsafe { __faber_clif_v1_dec_to_bits_ws(arena, over, 64, 8) };
            }
            "invalid_bits" => {
                let v = make(arena, 0, 0);
                unsafe { __faber_clif_v1_dec_to_bits_ws(arena, v, 0, 0) };
            }
            "invalid_bits_1" => {
                let v = make(arena, 0, 0);
                unsafe { __faber_clif_v1_dec_to_bits_ws(arena, v, 1, 0) };
            }
            "invalid_scale_negative" => {
                let v = make(arena, 0, 0);
                unsafe { __faber_clif_v1_dec_to_bits_ws(arena, v, 8, -1) };
            }
            "invalid_scale_exceeds_width" => {
                // 10^3 = 1000 > 2^7 - 1 = 127: invalid even for value 0.
                let v = make(arena, 0, 0);
                unsafe { __faber_clif_v1_dec_to_bits_ws(arena, v, 8, 3) };
            }
            other => panic!("unknown child case: {other}"),
        }
        panic!("expected __faber_clif_v1_dec_to_bits_ws to trap for {case}");
    }

    for (case, expected_text) in [
        ("narrow_overflow", "1.5"),
        ("d64_overflow", "conversion"),
        ("invalid_bits", "conversion"),
        ("invalid_bits_1", "conversion"),
        ("invalid_scale_negative", "conversion"),
        ("invalid_scale_exceeds_width", "conversion"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "dec::dec_test::dec_to_bits_ws_traps_on_carrier_overflow_and_invalid_descriptor",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(70),
            "{case}: expected trap exit 70, stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_text),
            "{case}: expected stderr containing {expected_text:?}, got {stderr:?}"
        );
    }
}
