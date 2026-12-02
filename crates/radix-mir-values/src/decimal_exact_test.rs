//! D11.7 pins for the exact decimal helpers: canonical form, display, compare.

use super::*;
use crate::Value;

#[test]
fn canonical_returns_a_stored_carrier_only_when_the_value_is_exactly_one() {
    // 1.449275 at scale 16 drops its zeros and rescales to a scale-8 carrier.
    assert_eq!(
        canonical(14_492_750_000_000_000, 16),
        Value::Int(144_927_500)
    );
    // 0.500000005 needs nine fraction digits.
    assert_eq!(canonical(500_000_005, 9), Value::Dec(500_000_005, 9));
    // Past the i64 carrier the value stays an intermediate.
    assert_eq!(
        canonical(i128::from(i64::MAX) + 1, 8),
        Value::Dec(i128::from(i64::MAX) + 1, 8)
    );
    // A coarser scale widens to scale 8.
    assert_eq!(canonical(5, 0), Value::Int(500_000_000));
}

#[test]
fn format_is_the_shortest_exact_form() {
    assert_eq!(format(144_927_500, 8), "1.449275");
    assert_eq!(format(1_050_724_375, 10), "0.1050724375");
    assert_eq!(format(-5, 1), "-0.5");
    assert_eq!(format(12, 0), "12");
    assert_eq!(format(1_200, 2), "12");
    assert_eq!(format(0, 8), "0");
}

#[test]
fn compare_aligns_scales_and_survives_overflow() {
    assert_eq!(compare((15, 1), (150, 2)), Ordering::Equal);
    assert_eq!(compare((1, 16), (1, 8)), Ordering::Less);
    assert_eq!(compare((i128::MAX, 0), (1, 30)), Ordering::Greater);
    assert_eq!(compare((i128::MIN, 0), (1, 30)), Ordering::Less);
}

#[test]
fn compare_with_a_zero_carrier_past_the_power_of_ten_gap_orders_by_the_other_sign() {
    // Scale 48 against scale 8 is a gap of 40: `10^40` overflows the i128
    // carrier, so a zero carrier cannot be rescaled by multiplication.
    let wide = |carrier: i128| (carrier, 48);
    let stored = |carrier: i128| (carrier, 8);

    // positive vs zero, zero vs positive
    assert_eq!(compare(wide(1), stored(0)), Ordering::Greater);
    assert_eq!(compare(stored(0), wide(1)), Ordering::Less);
    // negative vs zero, zero vs negative
    assert_eq!(compare(wide(-1), stored(0)), Ordering::Less);
    assert_eq!(compare(stored(0), wide(-1)), Ordering::Greater);
    // the zero is the wide side
    assert_eq!(compare(wide(0), stored(1)), Ordering::Less);
    assert_eq!(compare(stored(1), wide(0)), Ordering::Greater);
    assert_eq!(compare(wide(0), stored(-1)), Ordering::Greater);
    assert_eq!(compare(stored(-1), wide(0)), Ordering::Less);
    // equal zero at different scales
    assert_eq!(compare(wide(0), stored(0)), Ordering::Equal);
    assert_eq!(compare(stored(0), wide(0)), Ordering::Equal);
}

fn run(left: &Value, right: &Value, op: MirBinOp) -> Result<Value, crate::RunnerError> {
    binop(left, right, op, Span::default())
}

#[test]
fn add_and_sub_with_a_zero_carrier_past_the_power_of_ten_gap_are_exact() {
    // `Int(0)` is a scale-8 zero; `Dec(_, 48)` is a gap of 40, so `10^40`
    // overflows the i128 carrier and the zero cannot be rescaled by
    // multiplication.
    let zero = Value::Int(0);
    let wide = Value::Dec(7, 48);
    let negative = Value::Dec(-7, 48);

    assert_eq!(run(&wide, &zero, MirBinOp::Add), Ok(wide.clone()));
    assert_eq!(run(&zero, &wide, MirBinOp::Add), Ok(wide.clone()));
    assert_eq!(run(&wide, &zero, MirBinOp::Sub), Ok(wide.clone()));
    assert_eq!(run(&zero, &wide, MirBinOp::Sub), Ok(negative.clone()));
    assert_eq!(run(&negative, &zero, MirBinOp::Add), Ok(negative.clone()));
    assert_eq!(run(&zero, &negative, MirBinOp::Sub), Ok(wide));
}

#[test]
fn mod_with_a_zero_carrier_past_the_power_of_ten_gap_is_exact() {
    let zero = Value::Int(0);
    let wide = Value::Dec(7, 48);

    // 0 mod x = 0, and a zero divisor is a division failure, not an overflow.
    assert_eq!(run(&zero, &wide, MirBinOp::Mod), Ok(Value::Int(0)));
    let error = run(&wide, &zero, MirBinOp::Mod).unwrap_err();
    assert_eq!(error.issue, "runner_numerus_division_failed");
}

#[test]
fn add_still_traps_when_a_nonzero_carrier_rescale_overflows() {
    // 10^40 overflows the i128 carrier: the power of ten itself is past it.
    let narrow = Value::Int(1);
    let wide = Value::Dec(1, 48);
    let error = run(&narrow, &wide, MirBinOp::Add).unwrap_err();
    assert_eq!(error.issue, "runner_numerus_overflow");

    // The power of ten fits, but the product with the carrier does not.
    let huge = Value::Dec(i128::MAX, 0);
    let fine = Value::Dec(1, 30);
    let error = run(&huge, &fine, MirBinOp::Add).unwrap_err();
    assert_eq!(error.issue, "runner_numerus_overflow");
}

#[test]
fn store_rounds_half_even_and_checks_the_carrier_range() {
    assert_eq!(store_carrier(25, 9), Some(2)); // 0.000000025 -> 2 (even tie)
    assert_eq!(store_carrier(35, 9), Some(4)); // 0.000000035 -> 4
    assert_eq!(store_carrier(-25, 9), Some(-2));
    assert_eq!(store_carrier(i128::from(i64::MAX), 8), Some(i64::MAX));
    assert_eq!(store_carrier(i128::from(i64::MAX) + 1, 8), None);
    // Just past the range at scale 9 rounds back into it.
    assert_eq!(
        store_carrier(i128::from(i64::MAX) * 10 + 4, 9),
        Some(i64::MAX)
    );
}

#[test]
fn sqrt_preserves_operand_scale_handles_high_scales_and_rejects_negatives() {
    let span = Span::default();
    // Scale-8 carrier vectors matching `d64_sqrt_carrier`.
    assert_eq!(sqrt(&Value::Int(0), span), Ok(Value::Int(0)));
    assert_eq!(sqrt(&Value::Int(1), span), Ok(Value::Int(10_000)));
    assert_eq!(sqrt(&Value::Int(2), span), Ok(Value::Int(14_142)));
    assert_eq!(sqrt(&Value::Int(3), span), Ok(Value::Int(17_321)));
    assert_eq!(
        sqrt(&Value::Int(200_000_000), span),
        Ok(Value::Int(141_421_356))
    );
    assert_eq!(
        sqrt(&Value::Int(400_000_000), span),
        Ok(Value::Int(200_000_000))
    );
    assert_eq!(
        sqrt(&Value::Int(i64::MAX), span),
        Ok(Value::Int(30_370_004_999_760))
    );
    // Value 400_000_000 (scale-8 carrier 4e16) -> value 20_000 (scale-8 carrier 2e12).
    assert_eq!(
        sqrt(&Value::Dec(40_000_000_000_000_000, 8), span),
        Ok(Value::Int(2_000_000_000_000))
    );
    // Non-8 scales: scale-2 exact square and scale-16 irrational rounding.
    assert_eq!(sqrt(&Value::Dec(25, 2), span), Ok(Value::Int(50_000_000)));
    assert_eq!(
        sqrt(&Value::Dec(20_000_000_000_000_000, 16), span),
        Ok(Value::Dec(1_414_213_562_373_095, 15))
    );
    // High-scale operands where `carrier * 10^scale` overflows `u128`:
    // `(3e-8)^6 = 729e-48` -> exact root `27e-24`.
    assert_eq!(sqrt(&Value::Dec(729, 48), span), Ok(Value::Dec(27, 24)));
    // Non-perfect squares at scale 48 round half-even without overflowing.
    assert_eq!(
        sqrt(&Value::Dec(730, 48), span),
        Ok(Value::Dec(27_018_512_172_212_592_061_746_834, 48))
    );
    assert_eq!(
        sqrt(&Value::Dec(731, 48), span),
        Ok(Value::Dec(27_037_011_669_191_549_172_774_138, 48))
    );
    // Scale 80 exact square: unstripped `27e40` exceeds `i128`, stripped `(27, 40)` fits.
    assert_eq!(sqrt(&Value::Dec(729, 80), span), Ok(Value::Dec(27, 40)));
    assert_eq!(sqrt(&Value::Dec(0, 48), span), Ok(Value::Int(0)));

    // High-scale irrational root exceeding i128: (2e-8)^11 = 2048e-88 -> 46-digit DecWide.
    let wide_root = sqrt(&Value::Dec(2048, 88), span).expect("2048e-88 sqrt preserves DecWide");
    assert_eq!(
        format_value(&wide_root).as_deref(),
        Some(
            "0.0000000000000000000000000000000000000000004525483399593904156165403917471033851422950001"
        )
    );
    assert_eq!(
        store_value_for_width(&wide_root, radix_types::NumericWidth::D64),
        Some(0)
    );
    assert_eq!(
        compare_values(&wide_root, &Value::Int(0)),
        Some(Ordering::Greater)
    );
    let negated_wide = neg(&wide_root, span).expect("negate DecWide");
    assert_eq!(abs(&negated_wide, span), Ok(wide_root.clone()));
    assert_eq!(
        sqrt(&negated_wide, span)
            .expect_err("negative DecWide sqrt must fault")
            .issue,
        "runner_sqrt_of_negative_float"
    );

    // Negative inputs take the fatal sqrt fault across both carriers and scales.
    for negative in [
        Value::Int(-1),
        Value::Int(i64::MIN),
        Value::Dec(-1, 16),
        Value::Dec(-729, 48),
    ] {
        let error = sqrt(&negative, span).expect_err("negative decimal sqrt must fault");
        assert_eq!(error.issue, "runner_sqrt_of_negative_float");
    }

    // Non-decimal carriers are rejected cleanly.
    let error = sqrt(&Value::Float(4.0), span).expect_err("non-decimal receiver");
    assert_eq!(error.issue, "runner_decimal_receiver_type_mismatch");
}
