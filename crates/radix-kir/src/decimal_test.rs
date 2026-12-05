use super::*;

fn d(mantissa: i128, scale: u32) -> Decimal {
    Decimal::ok(mantissa, scale)
}

#[test]
fn stored_values_add_exactly() {
    // 4.2 + 0.1 is exactly 4.3.
    let sum = add(widen(420_000_000), widen(10_000_000));
    assert_eq!(sum, d(430_000_000, 8));
    assert_eq!(store(sum), d(430_000_000, 8));
}

#[test]
fn a_product_grows_the_scale_and_normalizes() {
    // 1.5 * 2.0 = 3 at scale 16 normalizes to scale 8.
    let product = mul(widen(150_000_000), widen(200_000_000));
    assert_eq!(product, d(300_000_000, 8));
    // 0.00000001 * 0.00000001 keeps its sixteen digits.
    let tiny = mul(widen(1), widen(1));
    assert_eq!(tiny, d(1, 16));
    assert_eq!(store(tiny), d(0, 8));
}

#[test]
fn a_store_rounds_half_even_at_scale_8() {
    // 0.000000005 rounds to even: zero. 0.000000015 rounds to 0.00000002.
    assert_eq!(store(d(5, 9)), d(0, 8));
    assert_eq!(store(d(15, 9)), d(2, 8));
    assert_eq!(store(d(-15, 9)), d(-2, 8));
    assert_eq!(store(d(25, 9)), d(2, 8));
}

#[test]
fn division_rounds_half_even_at_the_larger_scale() {
    // 1.83333333: 11 / 6 at scale 8.
    let quotient = div(widen(1_100_000_000), widen(600_000_000));
    assert_eq!(quotient, d(183_333_333, 8));
    // Division by zero is bad.
    assert!(div(widen(1), widen(0)).bad);
}

#[test]
fn a_store_outside_i64_is_bad() {
    assert!(store(d(i128::from(i64::MAX) + 1, 8)).bad);
    assert!(!store(d(i128::from(i64::MIN), 8)).bad);
    assert!(store(d(i128::from(i64::MIN) - 1, 8)).bad);
}

#[test]
fn a_carrier_overflow_is_bad_and_sticky() {
    let big = d(i128::MAX / 2, 0);
    assert!(mul(big, big).bad);
    assert!(add(mul(big, big), widen(1)).bad);
    assert!(store(add(mul(big, big), widen(1))).bad);
    assert!(neg(d(i128::MIN, 0)).bad);
    assert!(!neg(d(5, 0)).bad);
}

#[test]
fn comparison_aligns_and_an_unalignable_operand_decides_by_sign() {
    assert_eq!(compare(d(15, 1), d(150, 2)), Ordering::Equal);
    assert!(holds(CompareOp::Lt, widen(1), d(11, 9)));
    // 10^37 at scale 0 cannot align to scale 8 inside the carrier.
    let huge = d(10i128.pow(37), 0);
    assert_eq!(compare(huge, widen(5)), Ordering::Greater);
    assert_eq!(compare(neg(huge), widen(5)), Ordering::Less);
    assert_eq!(compare(widen(5), huge), Ordering::Less);
}

#[test]
fn integers_scale_into_the_store() {
    assert_eq!(store(from_integer(7)), d(700_000_000, 8));
    assert_eq!(store(from_integer(-3)), d(-300_000_000, 8));
    assert!(store(from_integer(i128::from(i64::MAX))).bad);
}

#[test]
fn a_decimal_converts_to_an_integer_by_the_named_mode() {
    use DecimalRounding::*;
    let x = widen(-250_000_000); // -2.5
    assert_eq!(to_integer(x, Trunc, false), d(-2, 0));
    assert_eq!(to_integer(x, Floor, false), d(-3, 0));
    assert_eq!(to_integer(x, Ceil, false), d(-2, 0));
    assert_eq!(to_integer(x, HalfEven, false), d(-2, 0));
    let y = widen(350_000_000); // 3.5
    assert_eq!(to_integer(y, HalfEven, false), d(4, 0));
    assert_eq!(to_integer(y, Ceil, false), d(4, 0));
    assert_eq!(to_integer(y, Floor, false), d(3, 0));
    // A negative value is outside u64.
    assert!(to_integer(x, Trunc, true).bad);
    assert!(!to_integer(y, Trunc, true).bad);
}

#[test]
fn bytes_round_trip() {
    let value = Decimal {
        value: -123_456_789_012_345_678_901_234_567,
        scale: 16,
        bad: true,
    };
    assert_eq!(Decimal::from_bytes(value.to_bytes()), value);
    assert_eq!(value.to_bytes()[20], 1);
}

/// Zero times any power of ten is zero: raising its scale past the carrier's
/// power table does not flag it.
#[test]
fn zero_aligns_to_any_scale_without_a_flag() {
    let tiny = d(1, 48);
    assert_eq!(compare(widen(0), tiny), Ordering::Less);
    assert_eq!(compare(tiny, widen(0)), Ordering::Greater);
    assert_eq!(compare(widen(0), neg(tiny)), Ordering::Greater);
    assert_eq!(compare(neg(tiny), widen(0)), Ordering::Less);
    assert_eq!(compare(widen(0), d(0, 100)), Ordering::Equal);
    assert_eq!(add(widen(0), tiny), tiny);
    assert_eq!(sub(widen(0), tiny), d(-1, 48));
    assert_eq!(div(widen(0), tiny), d(0, 8));
    assert!(!add(tiny, widen(0)).bad);
}

/// A value below half a unit of the target scale rounds to zero however far
/// the scale reaches past 10^38.
#[test]
fn a_store_of_a_tiny_high_scale_value_rounds_to_zero() {
    assert_eq!(store(d(1, 48)), d(0, 8));
    assert_eq!(store(d(-1, 48)), d(0, 8));
    assert_eq!(store(d(i128::MAX, 47)), d(0, 8));
    assert_eq!(store(d(i128::MIN, 200)), d(0, 8));
    assert_eq!(store(d(7, u32::MAX)), d(0, 8));
    assert!(
        store(Decimal {
            bad: true,
            ..d(1, 48)
        })
        .bad
    );
    // The edge of the power table still rounds by value.
    assert_eq!(store(d(i128::from(10u8) * 10i128.pow(37), 46)), d(1, 8));
}

#[test]
fn an_integer_conversion_of_a_tiny_high_scale_value_rounds_by_mode() {
    use DecimalRounding::*;
    for scale in [39u32, 40, 100, u32::MAX] {
        for value in [i128::MAX, 1, i128::MIN] {
            let a = d(value, scale);
            let positive = value > 0;
            assert_eq!(to_integer(a, Trunc, false), d(0, 0), "{value} at {scale}");
            assert_eq!(
                to_integer(a, HalfEven, false),
                d(0, 0),
                "{value} at {scale}"
            );
            assert_eq!(
                to_integer(a, Floor, false),
                d(if positive { 0 } else { -1 }, 0),
                "{value} at {scale}"
            );
            assert_eq!(
                to_integer(a, Ceil, false),
                d(i128::from(positive), 0),
                "{value} at {scale}"
            );
        }
        for mode in [Trunc, Floor, Ceil, HalfEven] {
            assert_eq!(to_integer(d(0, scale), mode, false), d(0, 0));
        }
    }
    // The floor of a negative value is negative, which is outside `u64`.
    assert!(to_integer(d(-1, 40), Floor, true).bad);
    assert!(!to_integer(d(-1, 40), Trunc, true).bad);
}

/// Scales add as `u32`: a sum that leaves it is a flagged value, not a wrap
/// to a small scale and not a debug-build panic.
#[test]
fn a_scale_past_u32_is_flagged_not_wrapped() {
    assert!(mul(d(1, u32::MAX), d(1, 1)).bad);
    assert!(mul(d(1, 1 << 31), d(1, 1 << 31)).bad);
    assert!(div(d(1, u32::MAX), d(1, 1)).bad);
    assert!(div(d(1, 5), d(1, u32::MAX)).bad);
    assert!(add(d(1, u32::MAX), widen(1)).bad);
    let mut x = widen(1);
    for _ in 0..40 {
        x = mul(x, x);
    }
    assert!(x.bad);
}

#[test]
fn sqrt_rounds_at_operand_scale_and_propagates_faults() {
    assert_eq!(sqrt(widen(200_000_000)), d(141_421_356, 8));
    assert_eq!(sqrt(d(2, 1)), d(4, 1));
    assert_eq!(sqrt(d(3, 1)), d(5, 1));
    assert_eq!(sqrt(d(4, 0)), d(2, 0));
    assert_eq!(sqrt(d(6, 0)), d(2, 0));
    assert_eq!(sqrt(d(7, 0)), d(3, 0));
    assert!(sqrt(d(i128::MAX, 39)).bad);
    assert_eq!(sqrt(d(0, u32::MAX)), d(0, u32::MAX));
    assert!(sqrt(d(-1, 8)).bad);
    assert!(sqrt(Decimal::bad(8)).bad);
    assert!(sqrt(d(1, 77)).bad);
    assert_eq!(sqrt(d(i128::MAX, 0)), d(13_043_817_825_332_782_212, 0));
}
