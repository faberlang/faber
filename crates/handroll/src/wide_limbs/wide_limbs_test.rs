use super::*;
use crate::magnus::{Magnus, Radix};
use std::cmp::Ordering;

#[test]
fn limb_count_and_top_mask_cover_edges() {
    assert_eq!(limb_count(0), 0);
    assert_eq!(limb_count(1), 1);
    assert_eq!(limb_count(64), 1);
    assert_eq!(limb_count(65), 2);
    assert_eq!(limb_count(128), 2);
    assert_eq!(limb_count(129), 3);
    assert_eq!(limb_count(200), 4);
    assert_eq!(limb_count(256), 4);
    assert_eq!(limb_count(512), 8);
    assert_eq!(limb_count(1024), 16);
    assert_eq!(limb_count(65535), 1024);

    assert_eq!(top_limb_mask(0), 0);
    assert_eq!(top_limb_mask(1), 1);
    assert_eq!(top_limb_mask(64), u64::MAX);
    assert_eq!(top_limb_mask(65), 1);
    assert_eq!(top_limb_mask(128), u64::MAX);
    assert_eq!(top_limb_mask(200), 0xff);
    assert_eq!(top_limb_mask(65535), (1_u64 << 63) - 1);
}

#[test]
fn signed_and_unsigned_magnus_round_trip_across_wide_widths() {
    for bits in [2_u16, 8, 64, 65, 128, 200, 256, 512, 1024] {
        let unsigned_max = Magnus::one().shl(u64::from(bits)).expect("shl") - Magnus::one();
        let limbs = limbs_from_magnus_unsigned(&unsigned_max, bits).expect("fits unsigned");
        assert_eq!(limbs.len(), limb_count(bits));
        assert_eq!(limbs_to_magnus_unsigned(&limbs, bits), unsigned_max);
        assert!(limbs_from_magnus_unsigned(&(&unsigned_max + &Magnus::one()), bits).is_none());
        assert!(limbs_from_magnus_unsigned(&Magnus::from_i64(-1), bits).is_none());

        let half = Magnus::one().shl(u64::from(bits - 1)).expect("shl");
        let signed_max = &half - &Magnus::one();
        let signed_min = -half.clone();
        let max_limbs = limbs_from_magnus_signed(&signed_max, bits).expect("fits signed max");
        assert_eq!(limbs_to_magnus_signed(&max_limbs, bits), signed_max);
        let min_limbs = limbs_from_magnus_signed(&signed_min, bits).expect("fits signed min");
        assert_eq!(limbs_to_magnus_signed(&min_limbs, bits), signed_min);
        assert!(limbs_from_magnus_signed(&half, bits).is_none());
        assert!(limbs_from_magnus_signed(&(&signed_min - &Magnus::one()), bits).is_none());
    }
}

#[test]
fn raw_bits_ops_mask_and_shift_cleanly() {
    let one = limbs_from_u64(1, 200);
    let shifted = bits_shl(&one, 199, 200);
    assert_eq!(shifted.len(), 4);
    assert_eq!(shifted[3], 0x80);
    assert_eq!(bits_shr(&shifted, 199, 200), one);
    assert_eq!(bits_shl(&one, 200, 200), vec![0_u64; 4].into_boxed_slice());
    assert_eq!(
        bits_shr(&shifted, 200, 200),
        vec![0_u64; 4].into_boxed_slice()
    );

    let inverted = bits_not(&vec![0_u64; 4], 200);
    assert_eq!(inverted[0], u64::MAX);
    assert_eq!(inverted[1], u64::MAX);
    assert_eq!(inverted[2], u64::MAX);
    assert_eq!(inverted[3], 0xff);
    assert_eq!(bits_and(&inverted, &shifted, 200), shifted);
    assert_eq!(
        bits_xor(&inverted, &inverted, 200),
        vec![0_u64; 4].into_boxed_slice()
    );
    assert_eq!(bits_or(&one, &shifted, 200)[3], 0x80);
    assert_eq!(bits_cmp(&one, &shifted, 200), Ordering::Less);
    assert_eq!(bits_format_hex(&shifted, 200).len(), 2 + 50);
    assert!(bits_format_hex(&shifted, 200).starts_with("0x8000"));
}

#[test]
fn cross_width_int_comparison_matches_exact_values() {
    let neg_one_200 = limbs_from_i128(-1, 200);
    let neg_one_256 = limbs_from_i128(-1, 256);
    let pos_max_u128 = limbs_from_u128(u128::MAX, 128);
    let pos_max_u256 = limbs_from_u128(u128::MAX, 256);

    assert_eq!(
        limbs_cmp_int(&neg_one_200, 200, true, &neg_one_256, 256, true),
        Ordering::Equal
    );
    assert_eq!(
        limbs_cmp_int(&neg_one_200, 200, true, &pos_max_u128, 128, false),
        Ordering::Less
    );
    assert_eq!(
        limbs_cmp_int(&pos_max_u128, 128, false, &pos_max_u256, 256, false),
        Ordering::Equal
    );
    assert_eq!(
        limbs_format_decimal(&pos_max_u128, 128, false),
        u128::MAX.to_string()
    );
    assert_eq!(
        limbs_parse_radix(&u128::MAX.to_string(), Radix::Dec, 128, false),
        Some(pos_max_u128)
    );
}

#[test]
fn fixed_limb_arithmetic_matches_magnus_oracle() {
    let samples: &[(&str, &str)] = &[
        ("0", "1"),
        ("18446744073709551616", "18446744073709551616"),
        (
            "340282366920938463463374607431768211455",
            "18446744073709551615",
        ),
        (
            "-170141183460469231731687303715884105728",
            "1000000000000000000000000000000",
        ),
        (
            "115792089237316195423570985008687907853269984665640564039457584007913129639935",
            "18446744073709551617",
        ),
        // Knuth Algorithm D add-back trigger: high limbs all ones with large second limb.
        (
            "1461501637330902918203684832716283019655932542975",
            "340282366920938463463374607431768211457",
        ),
        ("-7", "3"),
        ("7", "-3"),
        ("-7", "-3"),
        ("-6", "3"),
    ];
    assert!(limbs_parse_decimal_wrapping("", 128).is_none());
    assert!(limbs_parse_decimal_wrapping("-", 128).is_none());
    assert!(limbs_parse_decimal_wrapping("1x2", 128).is_none());
    for &(as_str, bs_str) in samples {
        let a_m = Magnus::parse_decimal(as_str).expect("parse a");
        let b_m = Magnus::parse_decimal(bs_str).expect("parse b");
        let a = limbs_parse_decimal_wrapping(as_str, 512).expect("valid a");
        let b = limbs_parse_decimal_wrapping(bs_str, 512).expect("valid b");

        let sum = limbs_add(&a, 512, true, &b, 512, true, 512);
        assert_eq!(
            limbs_to_magnus_signed(&sum, 512),
            &a_m + &b_m,
            "add {as_str} {bs_str}"
        );

        let diff = limbs_sub(&a, 512, true, &b, 512, true, 512);
        assert_eq!(
            limbs_to_magnus_signed(&diff, 512),
            &a_m - &b_m,
            "sub {as_str} {bs_str}"
        );

        let prod = limbs_mul(&a, 512, true, &b, 512, true, 1024);
        assert_eq!(
            limbs_to_magnus_signed(&prod, 1024),
            &a_m * &b_m,
            "mul {as_str} {bs_str}"
        );

        if !b_m.is_zero() {
            let quot = limbs_div_floor(&a, 512, true, &b, 512, true, 512).expect("div");
            assert_eq!(
                limbs_to_magnus_signed(&quot, 512),
                a_m.div_floor(&b_m).expect("div"),
                "div {as_str} {bs_str}"
            );
            let rem = limbs_rem_floor(&a, 512, true, &b, 512, true, 512).expect("rem");
            assert_eq!(
                limbs_to_magnus_signed(&rem, 512),
                a_m.mod_floor(&b_m).expect("rem"),
                "rem {as_str} {bs_str}"
            );
        }

        assert_eq!(limbs_format_decimal(&a, 512, true), a_m.to_string());
        assert_eq!(
            limbs_format_radix(&a, 512, true, Radix::Hex),
            a_m.to_string_radix(Radix::Hex)
        );
        assert_eq!(
            limbs_format_radix(&a, 512, true, Radix::Oct),
            a_m.to_string_radix(Radix::Oct)
        );
        assert_eq!(
            limbs_format_radix(&a, 512, true, Radix::Bin),
            a_m.to_string_radix(Radix::Bin)
        );
    }
}

#[test]
fn caller_sized_arithmetic_matches_exact_oracle_at_boundaries() {
    for bits in [129_u16, 192, 255, 256, 257, 511, 512, 513] {
        let half = Magnus::one().shl(u64::from(bits - 1)).unwrap();
        let max = &half - &Magnus::one();
        let values = [
            -half.clone(),
            -Magnus::from_i64(1),
            Magnus::zero(),
            Magnus::one(),
            max.clone(),
        ];
        for a in &values {
            for b in &values {
                let lhs = limbs_from_magnus_signed(a, bits).unwrap();
                let rhs = limbs_from_magnus_signed(b, bits).unwrap();
                let expected = [a + b, a - b, a * b];
                for (op, exact) in expected.iter().enumerate() {
                    let mut out = vec![0xdead_beef; limb_count(bits)];
                    match op {
                        0 => limbs_add_into(&lhs, bits, true, &rhs, bits, true, bits, &mut out),
                        1 => limbs_sub_into(&lhs, bits, true, &rhs, bits, true, bits, &mut out),
                        _ => limbs_mul_into(&lhs, bits, true, &rhs, bits, true, bits, &mut out),
                    }
                    let wrapped = limbs_parse_decimal_wrapping(&exact.to_string(), bits).unwrap();
                    assert_eq!(
                        out.as_slice(),
                        wrapped.as_ref(),
                        "bits={bits}, op={op}, a={a}, b={b}"
                    );
                }
            }
        }
        // A narrow signed operand must extend through the partial high word.
        let lhs = limbs_from_magnus_signed(&-Magnus::from_i64(7), 65).unwrap();
        let rhs = limbs_from_magnus_unsigned(&max, bits).unwrap();
        let mut out = vec![0; limb_count(bits)];
        limbs_mul_into(&lhs, 65, true, &rhs, bits, false, bits, &mut out);
        let expected = (-Magnus::from_i64(7)) * &max;
        assert_eq!(
            out.as_slice(),
            limbs_parse_decimal_wrapping(&expected.to_string(), bits)
                .unwrap()
                .as_ref()
        );
        let unsigned_max = &half + &max;
        let lhs = limbs_from_magnus_unsigned(&unsigned_max, bits).unwrap();
        for (op, expected) in [
            &unsigned_max + &Magnus::one(),
            &Magnus::zero() - &unsigned_max,
            &unsigned_max * &unsigned_max,
        ]
        .iter()
        .enumerate()
        {
            match op {
                0 => limbs_add_into(&lhs, bits, false, &[1], 1, false, bits, &mut out),
                1 => limbs_sub_into(&[0], 1, false, &lhs, bits, false, bits, &mut out),
                _ => limbs_mul_into(&lhs, bits, false, &lhs, bits, false, bits, &mut out),
            }
            assert_eq!(
                out.as_slice(),
                limbs_parse_decimal_wrapping(&expected.to_string(), bits)
                    .unwrap()
                    .as_ref()
            );
        }
    }
}

#[test]
fn caller_sized_arithmetic_at_maximum_width() {
    let bits = u16::MAX;
    let count = limb_count(bits);
    let mut max = vec![u64::MAX; count];
    mask_in_place(&mut max, bits);
    let mut out = vec![0; count];
    limbs_add_into(&max, bits, false, &[1], 1, false, bits, &mut out);
    assert!(out.iter().all(|&word| word == 0));
    limbs_sub_into(&out.clone(), bits, false, &[1], 1, false, bits, &mut out);
    assert_eq!(out, max);
    limbs_mul_into(&max, bits, false, &[3], 2, false, bits, &mut out);
    assert_eq!(out[0], u64::MAX - 2);
    assert_eq!(&out[1..], &max[1..]);
}

#[test]
fn fixed_limb_shifts_stores_and_floats_are_exact() {
    // 1 << 128 in u256, then / 2 -> 2^127.
    let one = limbs_from_u64_buf(1, 256);
    let sh = limbs_from_u64_buf(128, 8);
    let shifted = limbs_int_shl(&one, 256, false, &sh, 8, false, 256).expect("shl 128");
    assert_eq!(
        limbs_format_decimal(&shifted, 256, false),
        "340282366920938463463374607431768211456"
    );
    let two = limbs_from_u64_buf(2, 256);
    let half = limbs_div_floor(&shifted, 256, false, &two, 256, false, 256).expect("div 2");
    assert_eq!(
        limbs_format_decimal(&half, 256, false),
        "170141183460469231731687303715884105728"
    );

    // Arithmetic right shift preserves negative sign.
    let neg_seven = limbs_from_i128_buf(-7, 256);
    let one_shift = limbs_from_u64_buf(1, 8);
    let shr = limbs_int_shr(&neg_seven, 256, true, &one_shift, 8, false, 256).expect("shr");
    assert_eq!(limbs_format_decimal(&shr, 256, true), "-4");

    // Store policies directly on limbs: wrapping, saturating, trapping.
    let u128_max_plus_2 = limbs_add(
        &limbs_from_u128_buf(u128::MAX, 256),
        256,
        false,
        &two,
        256,
        false,
        256,
    );
    assert!(store_trapping(&u128_max_plus_2, 256, false, 128, false).is_none());
    let wrapped = store_wrapping(&u128_max_plus_2, 256, false, 128);
    assert_eq!(limbs_format_decimal(&wrapped, 128, false), "1");
    let sat = store_saturating(&u128_max_plus_2, 256, false, 128, false);
    assert_eq!(
        limbs_format_decimal(&sat, 128, false),
        u128::MAX.to_string()
    );

    // Narrow wrapping store from wide value outside i128.
    let narrow_wrap = limbs_narrow_store(&u128_max_plus_2, 256, false, 0, 255, 1);
    assert_eq!(narrow_wrap, Some(1));
    let narrow_sat = limbs_narrow_store(&u128_max_plus_2, 256, false, 0, 255, 2);
    assert_eq!(narrow_sat, Some(255));
    assert_eq!(
        limbs_narrow_store(&u128_max_plus_2, 256, false, 0, 255, 0),
        None
    );

    // Float round-trip and comparison.
    let f = limbs_to_f64(&shifted, 256, false);
    assert_eq!(f, 2.0_f64.powi(128));
    let back = limbs_from_f64(f, 256, false).expect("from_f64 2^128");
    assert_eq!(
        limbs_cmp_int(&back, 256, false, &shifted, 256, false),
        Ordering::Equal
    );
    assert_eq!(
        limbs_cmp_f64(&shifted, 256, false, f),
        Some(Ordering::Equal)
    );
    assert_eq!(
        limbs_cmp_f64(&shifted, 256, false, 2.0_f64.powi(129)),
        Some(Ordering::Less)
    );
    assert_eq!(limbs_cmp_f64(&shifted, 256, false, f64::NAN), None);
}

#[test]
fn wide_pow_handles_exponents_at_or_above_two_to_64_without_clamping() {
    let exp_2_64 = limbs_from_u128_buf(1_u128 << 64, 128);
    let exp_2_64_plus_1 = limbs_from_u128_buf((1_u128 << 64) + 1, 128);
    let zero = limbs_from_i128_buf(0, 128);
    let one = limbs_from_i128_buf(1, 128);
    let neg_one = limbs_from_i128_buf(-1, 128);
    let two = limbs_from_i128_buf(2, 128);

    // (-1)^(2^64) == 1 (even exponent >= 2^64 must not clamp to odd u64::MAX).
    let even_neg_one =
        limbs_int_pow(&neg_one, 128, true, &exp_2_64, 128, false, 128, true).expect("(-1)^(2^64)");
    assert_eq!(limbs_format_decimal(&even_neg_one, 128, true), "1");

    // (-1)^(2^64 + 1) == -1.
    let odd_neg_one =
        limbs_int_pow(&neg_one, 128, true, &exp_2_64_plus_1, 128, false, 128, true).expect("odd");
    assert_eq!(limbs_format_decimal(&odd_neg_one, 128, true), "-1");

    // 1^(2^64) == 1 and 0^(2^64) == 0.
    let one_pow =
        limbs_int_pow(&one, 128, true, &exp_2_64, 128, false, 128, true).expect("1^(2^64)");
    assert_eq!(limbs_format_decimal(&one_pow, 128, true), "1");
    let zero_pow =
        limbs_int_pow(&zero, 128, true, &exp_2_64, 128, false, 128, true).expect("0^(2^64)");
    assert_eq!(limbs_format_decimal(&zero_pow, 128, true), "0");

    // 2^(2^64) overflows any fixed static width cleanly.
    assert_eq!(
        limbs_int_pow(&two, 128, true, &exp_2_64, 128, false, 256, true),
        Err(PowError::Overflow)
    );
}

#[test]
fn wide_limbs_above_512_bits_and_at_65535_cap_run_on_inline_stack_buffer() {
    // Exercise widths > 512 bits (u1024 / i1024) and the maximum static width (65535 bits)
    // to confirm inline stack `LimbBuf` handles add/sub/mul/div/rem/shl/shr cleanly with
    // zero heap scratch.
    let one_1024 = limbs_from_u64_buf(1, 1024);
    let sh600 = limbs_from_u64_buf(600, 16);
    let sh200 = limbs_from_u64_buf(200, 16);
    let pow600 = limbs_int_shl(&one_1024, 1024, false, &sh600, 16, false, 1024).expect("1 << 600");
    let pow200 = limbs_int_shl(&one_1024, 1024, false, &sh200, 16, false, 1024).expect("1 << 200");
    let sum = limbs_add(&pow600, 1024, false, &pow200, 1024, false, 1024);
    let diff = limbs_sub(&sum, 1024, false, &pow200, 1024, false, 1024);
    assert_eq!(
        limbs_cmp_int(&diff, 1024, false, &pow600, 1024, false),
        Ordering::Equal
    );

    // (2^600 + 2^200) * 3 / (2^200 + 1)
    let three = limbs_from_u64_buf(3, 1024);
    let prod = limbs_mul(&sum, 1024, false, &three, 1024, false, 1024);
    let divisor = limbs_add(&pow200, 1024, false, &one_1024, 1024, false, 1024);
    let quot = limbs_div_floor(&prod, 1024, false, &divisor, 1024, false, 1024).expect("div 1024");
    let rem = limbs_rem_floor(&prod, 1024, false, &divisor, 1024, false, 1024).expect("rem 1024");
    let recomposed = limbs_add(
        &limbs_mul(&quot, 1024, false, &divisor, 1024, false, 1024),
        1024,
        false,
        &rem,
        1024,
        false,
        1024,
    );
    assert_eq!(
        limbs_cmp_int(&recomposed, 1024, false, &prod, 1024, false),
        Ordering::Equal
    );

    // Signed negative floor division on i1024.
    let neg_prod = limbs_int_neg(&prod, 1024, true, 1024);
    let neg_quot =
        limbs_div_floor(&neg_prod, 1024, true, &divisor, 1024, true, 1024).expect("neg div 1024");
    let neg_rem =
        limbs_rem_floor(&neg_prod, 1024, true, &divisor, 1024, true, 1024).expect("neg rem 1024");
    let neg_recomposed = limbs_add(
        &limbs_mul(&neg_quot, 1024, true, &divisor, 1024, true, 1024),
        1024,
        true,
        &neg_rem,
        1024,
        true,
        1024,
    );
    assert_eq!(
        limbs_cmp_int(&neg_recomposed, 1024, true, &neg_prod, 1024, true),
        Ordering::Equal
    );

    // Maximum static bit width (65535 bits = 1024 limbs) executes purely on stack.
    let one_max = limbs_from_u64_buf(1, 65535);
    let sh65534 = limbs_from_u64_buf(65534, 16);
    let top_bit =
        limbs_int_shl(&one_max, 65535, false, &sh65534, 16, false, 65535).expect("1 << 65534");
    assert_eq!(top_bit.len(), 1024);
    assert_eq!(top_bit[1023], 1_u64 << 62);
    let back =
        limbs_int_shr(&top_bit, 65535, false, &sh65534, 16, false, 65535).expect("shr 65534");
    assert_eq!(back[0], 1);
    assert!(back[1..].iter().all(|&w| w == 0));
}

#[test]
fn limbs_div_rem_unsigned_rejects_oversized_slices_and_succeeds_at_1024_limb_boundary() {
    let over_1025 = vec![1_u64; MAX_LIMBS];
    let over_1026 = vec![1_u64; MAX_LIMBS + 1];
    assert!(limbs_div_rem_unsigned(&over_1025, &[1]).is_none());
    assert!(limbs_div_rem_unsigned(&over_1026, &[1]).is_none());
    assert!(limbs_div_rem_unsigned(&[1], &over_1025).is_none());
    assert!(limbs_div_rem_unsigned(&[0; MAX_LIMBS], &[1]).is_none());

    // Exact 1024-limb numerator (reserving the 1025th guard limb for Knuth normalization)
    // divided by a 2-limb divisor requiring a nonzero normalization shift succeeds cleanly.
    let mut num_1024 = [0_u64; MAX_LIMBS - 1];
    num_1024[0] = 0x1234_5678_9abc_def1;
    num_1024[MAX_LIMBS - 2] = 0x0000_0000_0000_0007;
    let den = [3_u64, 1_u64];
    let (q, r) = limbs_div_rem_unsigned(&num_1024, &den).expect("1024-limb division must succeed");
    let prod = limbs_mul(&q, 65535, false, &den, 128, false, 65535);
    let recomposed = limbs_add(&prod, 65535, false, &r, 128, false, 65535);
    assert_eq!(&recomposed[..], &num_1024[..]);

    // `limbs_rem_u128_unsigned` rejects zero divisor and streams exact remainders for
    // arbitrary slice lengths (including > MAX_LIMBS) and > u64::MAX divisors.
    assert_eq!(limbs_rem_u128_unsigned(&[42], 0), None);
    let big_div = (1_u128 << 100) + 12345;
    let expected_2_128_mod = (u128::MAX % big_div + 1) % big_div;
    assert_eq!(
        limbs_rem_u128_unsigned(&[0, 0, 1], big_div),
        Some(expected_2_128_mod)
    );
    assert_eq!(
        limbs_rem_u128_unsigned(&[u64::MAX, u64::MAX, 1], u128::MAX),
        Some(1)
    );
    let mut over_1030 = vec![0_u64; 1030];
    over_1030[0] = 7;
    over_1030[1029] = 1;
    // 2^(64*1029) + 7 mod (2^128 - 1): since 64*1029 = 128*514 + 64, 2^(64*1029) ≡ 2^64 (mod 2^128 - 1).
    assert_eq!(
        limbs_rem_u128_unsigned(&over_1030, u128::MAX),
        Some((1_u128 << 64) + 7)
    );
}

#[test]
fn wide_pow_checks_exact_destination_range() {
    let pow = |base: &[u64], signed, exp, dst_signed| {
        limbs_int_pow(base, 128, signed, &[exp, 0], 128, false, 128, dst_signed)
    };
    assert_eq!(pow(&[2, 0], false, 128, false), Err(PowError::Overflow));
    assert_eq!(pow(&[10, 0], false, 40, false), Err(PowError::Overflow));
    assert_eq!(pow(&[2, 0], true, 127, true), Err(PowError::Overflow));
    assert_eq!(&*pow(&[2, 0], true, 126, true).unwrap(), &[0, 1 << 62]);
    assert_eq!(
        &*pow(&[u64::MAX - 1, u64::MAX], true, 127, true).unwrap(),
        &[0, 1 << 63]
    );
    assert_eq!(
        &*pow(&[u64::MAX - 1, u64::MAX], true, 3, true).unwrap(),
        &[u64::MAX - 7, u64::MAX]
    );
    assert_eq!(
        &*pow(&[u64::MAX - 1, u64::MAX], true, 2, true).unwrap(),
        &[4, 0]
    );
    assert_eq!(&*pow(&[0, 0], false, 0, false).unwrap(), &[1, 0]);
    assert_eq!(
        &*pow(&[u64::MAX, u64::MAX], false, 1, false).unwrap(),
        &[u64::MAX, u64::MAX]
    );
    assert_eq!(&*pow(&[0, 1 << 63], true, 1, true).unwrap(), &[0, 1 << 63]);
    assert_eq!(
        limbs_int_pow(
            &[2, 0],
            128,
            false,
            &[u64::MAX, u64::MAX],
            128,
            true,
            128,
            false
        ),
        Err(PowError::NegativeExponent)
    );
    assert_eq!(
        pow(&[u64::MAX, u64::MAX], true, 1, false),
        Err(PowError::Overflow)
    );
}

#[test]
fn wide_pow_non_word_boundary_and_signed_minimum() {
    let pow =
        |base: &[u64], exp, signed| limbs_int_pow(base, 65, true, &[exp], 64, false, 65, signed);
    assert_eq!(pow(&[2, 0], 64, true), Err(PowError::Overflow));
    assert_eq!(&*pow(&[u64::MAX - 1, 1], 64, false).unwrap(), &[0, 1]);
    assert_eq!(&*pow(&[u64::MAX - 1, 1], 63, true).unwrap(), &[1 << 63, 1]);
    assert_eq!(pow(&[u64::MAX - 1, 1], 63, false), Err(PowError::Overflow));
}

#[test]
fn floor_division_bounded_scratch_matches_exact_oracle() {
    let numerators = [
        "0",
        "6",
        "7",
        "115792089237316195423570985008687907853269984665640564039457584007913129639935",
    ];
    let divisors = [
        "3",
        "18446744073709551617",
        "340282366920938463463374607431768211457",
    ];
    for a in numerators {
        for b in divisors {
            for a_sign in ["", "-"] {
                for b_sign in ["", "-"] {
                    let a_text = format!("{a_sign}{a}");
                    let b_text = format!("{b_sign}{b}");
                    let am = Magnus::parse_decimal(&a_text).unwrap();
                    let bm = Magnus::parse_decimal(&b_text).unwrap();
                    let al = limbs_parse_decimal_wrapping(&a_text, 257).unwrap();
                    let bl = limbs_parse_decimal_wrapping(&b_text, 257).unwrap();
                    for dst_bits in [7, 65, 255, 513] {
                        for remainder in [false, true] {
                            let expected = if remainder {
                                am.mod_floor(&bm).unwrap()
                            } else {
                                am.div_floor(&bm).unwrap()
                            };
                            let expected = limbs_from_magnus_wrapping(&expected, dst_bits);
                            with_floor_division(
                                &al,
                                257,
                                true,
                                &bl,
                                257,
                                true,
                                dst_bits,
                                remainder,
                                |actual, negative| {
                                    let actual =
                                        super::div_pow::division_result(actual, negative, dst_bits)
                                            .unwrap();
                                    assert_eq!(&*actual, &*expected, "{a_text} / {b_text}");
                                },
                            )
                            .unwrap();
                        }
                    }
                }
            }
        }
    }
    for remainder in [false, true] {
        assert!(
            with_floor_division(
                &[1],
                256,
                false,
                &[0],
                256,
                false,
                256,
                remainder,
                |_, _| ()
            )
            .is_none()
        );
    }
}

#[test]
fn floor_division_normalization_uses_guard_at_maximum_width() {
    let mut numerator = [0_u64; MAX_LIMBS - 1];
    numerator[0] = 0x1234_5678_9abc_def1;
    numerator[MAX_LIMBS - 2] = 7;
    let denominator = [3_u64, 1];
    let (q, r) = limbs_div_rem_unsigned(&numerator, &denominator).unwrap();
    for (remainder, expected) in [(false, &*q), (true, &*r)] {
        with_floor_division(
            &numerator,
            65535,
            false,
            &denominator,
            128,
            false,
            65535,
            remainder,
            |actual, negative| {
                assert!(!negative);
                assert_eq!(&actual[..expected.len()], expected);
                assert!(actual[expected.len()..].iter().all(|&word| word == 0));
            },
        )
        .unwrap();
    }
}

#[test]
fn bounded_power_matches_owned_at_limb_and_sign_boundaries() {
    for bits in [1, 7, 63, 64, 65, 127, 128, 129, 255, 256, 511, 512] {
        for base in [-17_i128, -2, -1, 0, 1, 2, 17, i128::MIN] {
            let lhs = limbs_from_i128_buf(base, 128);
            for exp in [0_u64, 1, 2, 3, 63, 64, 65, 127, 128, 255, 512, u64::MAX] {
                for signed in [false, true] {
                    let expected = limbs_int_pow(&lhs, 128, true, &[exp], 64, false, bits, signed);
                    let mut output = vec![0; limb_count(bits)];
                    let actual = limbs_int_pow_into::<8>(
                        &lhs,
                        128,
                        true,
                        &[exp],
                        64,
                        false,
                        bits,
                        signed,
                        &mut output,
                    );
                    match expected {
                        Ok(value) => {
                            assert_eq!(actual, Ok(()), "bits={bits} base={base} exp={exp}");
                            assert_eq!(
                                &*value,
                                output.as_slice(),
                                "bits={bits} base={base} exp={exp}"
                            );
                        }
                        Err(error) => assert_eq!(actual, Err(error)),
                    }
                }
            }
        }
    }
}

#[test]
fn bounded_shift_and_bitwise_non_word_aligned_boundaries() {
    // -3 in signed 65-bit two's complement.
    let lhs = [u64::MAX - 2, 1];
    let mut out = [0_u64; 2];
    for shift in [0, 1, 63, 64, 65, 66, u64::MAX] {
        limbs_int_shr_into(&lhs, 65, true, &[shift], 64, false, 65, &mut out)
            .expect("nonnegative right shift");
        let expected = if shift == 0 {
            [u64::MAX - 2, 1]
        } else if shift == 1 {
            [u64::MAX - 1, 1]
        } else {
            [u64::MAX, 1]
        };
        assert_eq!(out, expected);
    }
    assert_eq!(
        limbs_int_shl_into(&lhs, 65, true, &[1], 64, true, 65, &mut out),
        Ok(())
    );
    assert_eq!(out, [u64::MAX - 5, 1]);
    assert_eq!(
        limbs_int_shl_into(&lhs, 65, true, &[65], 64, false, 65, &mut out),
        Err(ShiftError::Overflow)
    );
    assert_eq!(
        limbs_int_shr_into(&lhs, 65, true, &[u64::MAX], 64, true, 65, &mut out),
        Err(ShiftError::NegativeCount)
    );
    assert_eq!(
        limbs_int_shl_into(&[0], 65, true, &[u64::MAX], 64, false, 65, &mut out),
        Ok(())
    );
    assert_eq!(out, [0, 0]);
    limbs_int_bitwise_into(BitwiseOp::Xor, &lhs, 65, true, &[0], 1, false, 65, &mut out);
    assert_eq!(out, lhs);
    limbs_int_bitnot_into(&lhs, 65, true, 70, &mut [0; 2]);
}

#[test]
fn bounded_power_and_shifts_at_maximum_width() {
    let mut out = [0_u64; 1024];
    assert_eq!(
        limbs_int_pow_into::<1024>(&[2], 2, false, &[65534], 16, false, 65535, false, &mut out),
        Ok(())
    );
    assert!(out[..1023].iter().all(|&word| word == 0));
    assert_eq!(out[1023], 1 << 62);
    assert_eq!(
        limbs_int_pow_into::<1024>(&[2], 2, false, &[65535], 16, false, 65535, false, &mut out),
        Err(PowError::Overflow)
    );
    assert_eq!(
        limbs_int_shl_into(&[1], 1, false, &[65534], 16, false, 65535, &mut out),
        Ok(())
    );
    assert_eq!(out[1023], 1 << 62);
}

#[test]
fn bounded_power_matches_exact_magnus_oracle() {
    for base in [-17_i64, -3, -2, -1, 0, 1, 2, 3, 17] {
        let input = limbs_from_i128_buf(i128::from(base), 65);
        let factor = Magnus::from_i64(base);
        let mut exact = Magnus::one();
        for exp in 0..=130_u64 {
            for bits in [7, 63, 64, 65, 127, 128, 129, 255, 256, 511, 512] {
                for signed in [false, true] {
                    let fits = if signed {
                        magnus_fits_signed(&exact, bits)
                    } else {
                        magnus_fits_unsigned(&exact, bits)
                    };
                    let mut output = vec![0; limb_count(bits)];
                    let actual = limbs_int_pow_into::<8>(
                        &input,
                        65,
                        true,
                        &[exp],
                        64,
                        false,
                        bits,
                        signed,
                        &mut output,
                    );
                    if fits {
                        assert_eq!(actual, Ok(()), "{base}^{exp}, bits={bits}, signed={signed}");
                        assert_eq!(
                            output.as_slice(),
                            &*limbs_from_magnus_wrapping(&exact, bits)
                        );
                    } else {
                        assert_eq!(
                            actual,
                            Err(PowError::Overflow),
                            "{base}^{exp}, bits={bits}, signed={signed}"
                        );
                    }
                }
            }
            exact = exact
                .mul_within(&factor, 2048)
                .expect("bounded oracle product");
        }
    }
}
