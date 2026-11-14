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
        assert_eq!(decimal_float_order(carrier, scale, float), expected);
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
            decimal_float_order(carrier, scale, float),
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
