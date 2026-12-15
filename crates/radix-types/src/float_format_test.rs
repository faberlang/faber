use super::{FloatFormat, pow2_f64};

#[test]
fn validation_bounds_match_ruling() {
    // Built-in standard aliases
    assert_eq!(FloatFormat::new(true, 5, 10), Some(FloatFormat::F16));
    assert_eq!(FloatFormat::new(true, 8, 7), Some(FloatFormat::BF16));
    assert_eq!(FloatFormat::new(true, 8, 23), Some(FloatFormat::F32));
    assert_eq!(FloatFormat::new(true, 11, 52), Some(FloatFormat::F64));

    // Narrow ML formats and exponent-only formats
    assert!(FloatFormat::new(true, 4, 3).is_some());
    assert!(FloatFormat::new(true, 5, 2).is_some());
    assert!(FloatFormat::new(true, 3, 2).is_some());
    assert!(FloatFormat::new(true, 2, 3).is_some());
    assert!(FloatFormat::new(true, 2, 1).is_some());
    assert!(FloatFormat::new(false, 8, 0).is_some());
    assert!(FloatFormat::new(true, 8, 0).is_some());
    assert!(FloatFormat::new(false, 1, 0).is_some());
    assert!(FloatFormat::new(true, 1, 0).is_some());
    assert!(FloatFormat::new(false, 11, 52).is_some());

    // Rejected bounds
    assert!(FloatFormat::new(true, 0, 5).is_none());
    assert!(FloatFormat::new(false, 0, 0).is_none());
    assert!(FloatFormat::new(true, 1, 1).is_none());
    assert!(FloatFormat::new(false, 1, 3).is_none());
    assert!(FloatFormat::new(true, 12, 10).is_none());
    assert!(FloatFormat::new(true, 11, 53).is_none());
    assert!(FloatFormat::new(false, 11, 53).is_none());
}

#[test]
fn f16_exhaustive_roundtrip_all_65536_bit_patterns() {
    let f16_fmt = FloatFormat::F16;
    for raw in 0_u32..=0xFFFF {
        let bits = u64::from(raw);
        let decoded = f16_fmt.decode_to_f64(bits);
        let exp = (raw >> 10) & 0x1F;
        let mant = raw & 0x3FF;
        if exp == 0x1F && mant != 0 {
            assert!(decoded.is_nan(), "f16 0x{raw:04x} should decode to NaN");
        }
        let reencoded = f16_fmt.encode_f64(decoded);
        assert_eq!(reencoded, bits, "f16 0x{raw:04x} decoded to {decoded}");
    }
    assert_eq!(f16_fmt.max_finite(), 65_504.0);
    assert_eq!(f16_fmt.min_finite(), -65_504.0);
    assert_eq!(f16_fmt.min_positive(), pow2_f64(-24));
    assert_eq!(f16_fmt.epsilon(), pow2_f64(-10));
    // Tie to infinity at 65520.0
    assert!(f16_fmt.round_f64(65_520.0).is_infinite());
    assert_eq!(f16_fmt.round_f64(65_519.0), 65_504.0);
}

#[test]
fn bf16_exhaustive_roundtrip_all_65536_bit_patterns() {
    let bf16_fmt = FloatFormat::BF16;
    for raw in 0_u32..=0xFFFF {
        let bits = u64::from(raw);
        let decoded = bf16_fmt.decode_to_f64(bits);
        let expected_f32 = f32::from_bits(raw << 16);
        let exp = (raw >> 7) & 0xFF;
        let mant = raw & 0x7F;
        if exp == 0xFF && mant != 0 {
            assert!(decoded.is_nan());
            assert_eq!(
                bf16_fmt.encode_f64(decoded),
                bits,
                "bf16 NaN reencode 0x{raw:04x}"
            );
        } else {
            assert_eq!(
                decoded.to_bits(),
                f64::from(expected_f32).to_bits(),
                "bf16 0x{raw:04x}"
            );
            assert_eq!(
                bf16_fmt.encode_f64(decoded),
                bits,
                "bf16 reencode 0x{raw:04x}"
            );
        }
    }
}

#[test]
fn f32_matches_rust_f32_rounding() {
    let f32_fmt = FloatFormat::F32;
    let samples = [
        0.0_f64,
        -0.0,
        1.0,
        -1.0,
        1.5,
        0.1,
        1.0 / 3.0,
        f64::from(f32::MAX),
        f64::from(f32::MIN),
        f64::from(f32::MIN_POSITIVE),
        f64::from(f32::from_bits(1)),
        f64::from(f32::from_bits(1)) * 0.5,
        f64::from(f32::from_bits(1)) * 0.5000001,
        f64::from(f32::from_bits(1)) * 1.5,
        1e40,
        -1e40,
        1e-50,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for x in samples {
        let got = f32_fmt.round_f64(x);
        #[allow(clippy::cast_possible_truncation)]
        let want = f64::from(x as f32);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "f32 round mismatch for {x:?}"
        );
    }
}

#[test]
fn ue8m0_matches_ocp_mx_specification() {
    let ue8m0 = FloatFormat::new(false, 8, 0).expect("valid UE8M0");
    assert_eq!(ue8m0.total_bits(), 8);
    assert_eq!(ue8m0.bias(), 127);
    assert_eq!(ue8m0.emin(), -127);
    assert_eq!(ue8m0.emax(), 127);
    assert_eq!(ue8m0.format_spelling("float"), "float[0, 8, 0]");
    assert_eq!(ue8m0.format_spelling("fractus"), "fractus[0, 8, 0]");

    // Decode all 256 byte values
    for e in 0_u64..=254 {
        let v = ue8m0.decode_to_f64(e);
        let expected = pow2_f64(i32::try_from(e).expect("u8") - 127);
        assert_eq!(v.to_bits(), expected.to_bits(), "ue8m0 e={e}");
        assert_eq!(ue8m0.encode_f64(v), e, "ue8m0 roundtrip e={e}");
    }
    assert!(ue8m0.decode_to_f64(0xFF).is_nan());
    assert_eq!(ue8m0.encode_f64(f64::NAN), 0xFF);
    assert_eq!(ue8m0.encode_f64(0.0), 0xFF);
    assert_eq!(ue8m0.encode_f64(-1.0), 0xFF);
    assert_eq!(ue8m0.encode_f64(f64::INFINITY), 0xFF);

    // Ties-to-even rounding on exponent parity:
    // 1.5 -> e_raw=127 (odd) -> rounds up to 128 (2.0)
    assert_eq!(ue8m0.round_f64(1.5), 2.0);
    // 3.0 = 1.5 * 2^1 -> e_raw=128 (even) -> stays at 128 (2.0)
    assert_eq!(ue8m0.round_f64(3.0), 2.0);
    // 3.0001 -> rounds up to 4.0
    assert_eq!(ue8m0.round_f64(3.0001), 4.0);

    // Policy behavior
    assert!(ue8m0.trapping_store_fails(0.0));
    assert!(ue8m0.trapping_store_fails(-1.0));
    assert!(ue8m0.trapping_store_fails(f64::INFINITY));
    assert!(!ue8m0.trapping_store_fails(1.0));
    assert_eq!(ue8m0.saturating_round_f64(-5.0), pow2_f64(-127));
    assert_eq!(ue8m0.saturating_round_f64(0.0), pow2_f64(-127));
    assert_eq!(ue8m0.saturating_round_f64(1e40), pow2_f64(127));
    assert_eq!(ue8m0.saturating_round_f64(f64::INFINITY), pow2_f64(127));
}

#[test]
fn narrow_ieee_e4m3_and_e2m1_encodings() {
    let e4m3 = FloatFormat::new(true, 4, 3).expect("valid e4m3");
    assert_eq!(e4m3.total_bits(), 8);
    assert_eq!(e4m3.max_finite(), 240.0);
    assert_eq!(e4m3.min_finite(), -240.0);
    assert_eq!(e4m3.min_positive(), pow2_f64(-9));
    assert_eq!(e4m3.encode_f64(1.0), 0x38);
    assert_eq!(e4m3.decode_to_f64(0x38), 1.0);
    assert_eq!(e4m3.decode_to_f64(0x78), f64::INFINITY);
    assert!(e4m3.decode_to_f64(0x7C).is_nan());
    assert_eq!(e4m3.next_below(f64::INFINITY), Some(240.0));
    assert_eq!(e4m3.next_below(0.0), Some(-pow2_f64(-9)));
    // Non-representable exclusive upper bounds must not double-step when rounding already moved below `hi`.
    assert_eq!(e4m3.next_below(1.01), Some(1.0));
    assert_eq!(e4m3.next_below(1.09), Some(1.0));
    assert_eq!(e4m3.next_below(1.0), Some(0.9375));
    assert_eq!(e4m3.next_below(0.0001), Some(0.0));
    assert_eq!(e4m3.next_below(-1.01), Some(-1.125));
    assert_eq!(e4m3.next_below(-1.09), Some(-1.125));
    assert_eq!(e4m3.next_below(-0.0001), Some(-pow2_f64(-9)));
    assert_eq!(e4m3.next_below(-239.9), Some(-240.0));
    assert_eq!(e4m3.next_below(-240.0), None);

    // Exhaustive 256-pattern round trip for float[4, 3], including signaling NaNs (e.g. 0x79, 0xF9).
    for raw in 0_u64..=0xFF {
        let decoded = e4m3.decode_to_f64(raw);
        let reencoded = e4m3.encode_f64(decoded);
        assert_eq!(reencoded, raw, "float[4, 3] bit pattern 0x{raw:02x}");
    }
    assert_eq!(e4m3.encode_f64(e4m3.decode_to_f64(0x79)), 0x79);
    // Low-bit-only f64 NaN payload narrows to a non-zero quiet NaN rather than Infinity.
    assert_eq!(e4m3.encode_f64(f64::from_bits(0x7FF0_0000_0000_0001)), 0x7C);
    // The width-precision helper keeps bare IEEE on signed M >= 1 for ranged cells.
    assert_eq!(e4m3.saturating_round_f64(1000.0), f64::INFINITY);
    assert_eq!(e4m3.saturating_round_f64(-1000.0), f64::NEG_INFINITY);
    // Unranged saturating is the degenerate ranged cell: clamp to [min_finite, max_finite].
    assert_eq!(e4m3.finite_saturating_round_f64(1000.0), 240.0);
    assert_eq!(e4m3.finite_saturating_round_f64(-1000.0), -240.0);
    assert_eq!(e4m3.finite_saturating_round_f64(f64::INFINITY), 240.0);
    assert_eq!(e4m3.finite_saturating_round_f64(f64::NEG_INFINITY), -240.0);
    assert_eq!(
        e4m3.finite_saturating_round_f64(-0.0).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(e4m3.finite_saturating_round_f64(f64::NAN).is_nan());
    let f32_fmt = FloatFormat::F32;
    assert_eq!(
        f32_fmt.finite_saturating_round_f64(1.0e300),
        f64::from(f32::MAX)
    );
    assert_eq!(
        f32_fmt.finite_saturating_round_f64(-1.0e300),
        -f64::from(f32::MAX)
    );
    // Unsigned M >= 1 clamps negatives to 0.0 while keeping IEEE +∞ on positive overflow.
    let ue4m3 = FloatFormat::new(false, 4, 3).expect("valid float[0, 4, 3]");
    assert_eq!(ue4m3.saturating_round_f64(-1.0), 0.0);
    assert_eq!(ue4m3.saturating_round_f64(f64::NEG_INFINITY), 0.0);
    assert_eq!(ue4m3.saturating_round_f64(1000.0), f64::INFINITY);
    assert_eq!(ue4m3.finite_saturating_round_f64(1000.0), 240.0);
    assert_eq!(ue4m3.finite_saturating_round_f64(f64::INFINITY), 240.0);

    for x in [1000.0, f64::INFINITY] {
        assert_eq!(e4m3.finite_saturating_round_f64(x), 240.0);
        assert_eq!(e4m3.finite_saturating_round_f64(-x), -240.0);
        assert_eq!(ue4m3.finite_saturating_round_f64(x), 240.0);
    }
    assert_eq!(ue4m3.finite_saturating_round_f64(f64::NEG_INFINITY), 0.0);
    assert_eq!(
        e4m3.finite_saturating_round_f64(-0.0).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(e4m3.finite_saturating_round_f64(f64::NAN).is_nan());
    let ue8m0 = FloatFormat::new(false, 8, 0).expect("valid ue8m0");
    assert_eq!(ue8m0.finite_saturating_round_f64(0.0), ue8m0.min_finite());
    assert_eq!(
        ue8m0.finite_saturating_round_f64(f64::INFINITY),
        ue8m0.max_finite()
    );

    let e2m1 = FloatFormat::new(true, 2, 1).expect("valid e2m1");
    assert_eq!(e2m1.total_bits(), 4);
    assert_eq!(e2m1.max_finite(), 3.0);
    assert_eq!(e2m1.decode_to_f64(0b0_00_0), 0.0);
    assert_eq!(e2m1.decode_to_f64(0b0_00_1), 0.5);
    assert_eq!(e2m1.decode_to_f64(0b0_01_0), 1.0);
    assert_eq!(e2m1.decode_to_f64(0b0_01_1), 1.5);
    assert_eq!(e2m1.decode_to_f64(0b0_10_0), 2.0);
    assert_eq!(e2m1.decode_to_f64(0b0_10_1), 3.0);
    assert_eq!(e2m1.decode_to_f64(0b0_11_0), f64::INFINITY);
    assert!(e2m1.decode_to_f64(0b0_11_1).is_nan());
}

#[test]
fn ldexp_handles_subnormals_extremes_and_wide_exponents() {
    let f32_fmt = FloatFormat::F32;
    assert_eq!(f32_fmt.ldexp(1.5, 3), 12.0);
    assert_eq!(f32_fmt.ldexp(1.5, -2), 0.375);
    assert_eq!(f32_fmt.ldexp(-0.0, 100).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(f32_fmt.ldexp(1.0, i128::from(i64::MAX)), f64::INFINITY);
    assert_eq!(f32_fmt.ldexp(-1.0, i128::from(i64::MAX)), f64::NEG_INFINITY);
    assert_eq!(
        f32_fmt.ldexp(1.0, i128::from(i64::MIN)).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        f32_fmt.ldexp(-1.0, i128::from(i64::MIN)).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(f32_fmt.ldexp(1.0, i128::from(u64::MAX)), f64::INFINITY);

    // Subnormal rounding in f16 without double rounding:
    // 3.0 * 2^-25 = 1.5 * 2^-24 (exact tie between 1*2^-24 and 2*2^-24 -> rounds to even 2*2^-24)
    let f16_fmt = FloatFormat::F16;
    assert_eq!(f16_fmt.ldexp(3.0, -25), pow2_f64(-23));
    // 1.0 * 2^-25 = 0.5 * 2^-24 (exact tie between 0 and 1*2^-24 -> rounds to even 0)
    assert_eq!(f16_fmt.ldexp(1.0, -25), 0.0);

    // UE8M0 ldexp
    let ue8m0 = FloatFormat::new(false, 8, 0).expect("valid UE8M0");
    assert_eq!(ue8m0.ldexp(1.0, 10), 1024.0);
    assert_eq!(ue8m0.ldexp(1.0, -127), pow2_f64(-127));
    assert_eq!(ue8m0.ldexp(1.0, -128), pow2_f64(-127));
    assert_eq!(ue8m0.ldexp(1.25, -128), pow2_f64(-127));
    assert!(ue8m0.ldexp(1.0, -129).is_nan());
    assert!(ue8m0.ldexp(1.25, 127).is_nan());
    assert!(ue8m0.ldexp(1.0, 128).is_nan());
}

#[test]
fn exponent_only_domain_limits_apply_before_rounding() {
    use crate::NumericWidth;
    use crate::exact_rational::ExactRational;

    // float[0, 1, 0]: bias = 0, only finite value is 2^0 = 1.0, underflow threshold is 2^-1 = 0.5.
    let u1m0 = FloatFormat::new(false, 1, 0).expect("valid float[0, 1, 0]");
    assert_eq!(u1m0.bias(), 0);
    assert_eq!(u1m0.min_positive(), 1.0);
    assert_eq!(u1m0.max_finite(), 1.0);

    // Strictly below 0.5 -> NaN (underflow)
    assert_eq!(u1m0.encode_f64(0.4999), 1);
    assert!(u1m0.round_f64(0.4999).is_nan());
    assert!(u1m0.trapping_store_fails(0.4999));
    assert!(!u1m0.overflows_f64(0.4999));
    assert_eq!(u1m0.saturating_round_f64(0.4999), 1.0);

    // [0.5, 1.0] -> 1.0 (in domain, including 0.625 above the 0.5 threshold)
    for x in [0.5, 0.625, 0.75, 1.0] {
        assert_eq!(u1m0.encode_f64(x), 0, "float[0,1,0] encode({x})");
        assert_eq!(u1m0.round_f64(x), 1.0, "float[0,1,0] round({x})");
        assert!(
            !u1m0.trapping_store_fails(x),
            "float[0,1,0] trapping({x}) should succeed"
        );
        assert!(!u1m0.overflows_f64(x));
        assert_eq!(u1m0.saturating_round_f64(x), 1.0);
    }

    // Strictly above 1.0 -> NaN (overflow past 2^emax = 1.0, including 1.25)
    for x in [1.0001, 1.25, 1.5, 2.0] {
        assert_eq!(u1m0.encode_f64(x), 1, "float[0,1,0] encode({x})");
        assert!(u1m0.round_f64(x).is_nan(), "float[0,1,0] round({x})");
        assert!(
            u1m0.trapping_store_fails(x),
            "float[0,1,0] trapping({x}) should trap"
        );
        assert!(u1m0.overflows_f64(x), "float[0,1,0] overflows({x})");
        assert_eq!(u1m0.saturating_round_f64(x), 1.0);
    }
    assert!(u1m0.ldexp(1.25, 0).is_nan());
    assert_eq!(u1m0.ldexp(1.25, -1), 1.0);
    assert!(u1m0.ldexp(1.25, -2).is_nan());

    // ExactRational literal rounding agrees on every boundary.
    let u1m0_w = NumericWidth::FloatBits(u1m0);
    for (text, expected) in [
        ("0.4999", None),
        ("0.5", Some(1.0)),
        ("0.625", Some(1.0)),
        ("1.0", Some(1.0)),
        ("1.25", None),
        ("2.0", None),
    ] {
        let rat = ExactRational::from_decimal_text(text).expect("valid decimal");
        let got = rat.round_to_width(u1m0_w).expect("float width");
        match expected {
            Some(want) => assert_eq!(got, want, "ExactRational {text} -> float[0,1,0]"),
            None => assert!(got.is_nan(), "ExactRational {text} -> float[0,1,0] = {got}"),
        }
    }

    // Signed float[1, 1, 0]: symmetric limits and next_below across 0.0.
    let s1m0 = FloatFormat::new(true, 1, 0).expect("valid float[1, 1, 0]");
    assert_eq!(s1m0.round_f64(-0.625), -1.0);
    assert!(!s1m0.trapping_store_fails(-0.625));
    assert!(s1m0.round_f64(-1.25).is_nan());
    assert!(s1m0.trapping_store_fails(-1.25));
    assert_eq!(s1m0.saturating_round_f64(-1.25), -1.0);
    assert_eq!(s1m0.next_below(0.0), Some(-1.0));
    assert_eq!(s1m0.next_below(1.0), Some(-1.0));
    assert_eq!(s1m0.next_below(-1.0), None);

    // UE8M0 boundaries: underflow below 2^-128, [2^-128, 2^-127) -> 2^-127, overflow past 2^127.
    let ue8m0 = FloatFormat::new(false, 8, 0).expect("valid UE8M0");
    let min_pos = pow2_f64(-127);
    let half_min = pow2_f64(-128);
    let max_val = pow2_f64(127);
    assert_eq!(ue8m0.round_f64(half_min), min_pos);
    assert_eq!(ue8m0.round_f64(1.25 * half_min), min_pos);
    assert!(!ue8m0.trapping_store_fails(1.25 * half_min));
    assert!(ue8m0.round_f64(0.999 * half_min).is_nan());
    assert!(ue8m0.trapping_store_fails(0.999 * half_min));
    assert_eq!(ue8m0.saturating_round_f64(0.999 * half_min), min_pos);
    assert!(ue8m0.round_f64(1.25 * max_val).is_nan());
    assert!(ue8m0.trapping_store_fails(1.25 * max_val));
    assert!(ue8m0.overflows_f64(1.25 * max_val));
    assert_eq!(ue8m0.saturating_round_f64(1.25 * max_val), max_val);
    assert_eq!(ue8m0.next_below(3.0), Some(2.0));
    assert_eq!(ue8m0.next_below(2.0), Some(1.0));
}

#[test]
fn fma_exact_matches_f32_and_f64_and_prevents_double_rounding() {
    // f64 catastrophic cancellation: (1 + 2^-52)*(1 - 2^-52) - 1 = -2^-104 (unfused gives 0.0).
    let a64 = 1.0_f64 + f64::EPSILON;
    let b64 = 1.0_f64 - f64::EPSILON;
    let c64 = -1.0_f64;
    let want64 = a64.mul_add(b64, c64);
    assert_ne!(want64, a64 * b64 + c64);
    assert_eq!(
        FloatFormat::F64.fma(a64, b64, c64).to_bits(),
        want64.to_bits()
    );
    assert_eq!(
        FloatFormat::F64.fma_exact(a64, b64, c64).to_bits(),
        want64.to_bits()
    );

    // f32 catastrophic cancellation: (1 + 2^-23)*(1 - 2^-23) - 1 = -2^-46 (unfused gives 0.0).
    let a32 = 1.0_f32 + f32::EPSILON;
    let b32 = 1.0_f32 - f32::EPSILON;
    let c32 = -1.0_f32;
    let want32 = f64::from(a32.mul_add(b32, c32));
    assert_ne!(want32, f64::from(a32 * b32 + c32));
    assert_eq!(
        FloatFormat::F32
            .fma(f64::from(a32), f64::from(b32), f64::from(c32))
            .to_bits(),
        want32.to_bits()
    );
    assert_eq!(
        FloatFormat::F32
            .fma_exact(f64::from(a32), f64::from(b32), f64::from(c32))
            .to_bits(),
        want32.to_bits()
    );

    // f16 cancellation: (1 + 2^-10)*(1 - 2^-10) - 1 = -2^-20 (subnormal in f16: 2^-20 = 16 * 2^-24).
    let f16_fmt = FloatFormat::F16;
    let eps16 = pow2_f64(-10);
    let a16 = 1.0 + eps16;
    let b16 = 1.0 - eps16;
    let unfused_16 = f16_fmt.round_f64(f16_fmt.round_f64(a16 * b16) - 1.0);
    assert_eq!(unfused_16, 0.0);
    assert_eq!(f16_fmt.fma(a16, b16, -1.0), -pow2_f64(-20));

    // bf16 cancellation: (1 + 2^-7)*(1 - 2^-7) - 1 = -2^-14 (normal in bf16; unfused rounds to 0).
    let bf16_fmt = FloatFormat::BF16;
    let eps_bf = pow2_f64(-7);
    let a_bf = 1.0 + eps_bf;
    let b_bf = 1.0 - eps_bf;
    let unfused_bf = bf16_fmt.round_f64(bf16_fmt.round_f64(a_bf * b_bf) - 1.0);
    assert_eq!(unfused_bf, 0.0);
    assert_eq!(bf16_fmt.fma(a_bf, b_bf, -1.0), -pow2_f64(-14));

    // bf16 single-rounding midpoint test: 1.0078125 * 1.5 - 2^-30 lies strictly below the
    // bf16 midpoint 1.51171875 between 1.5078125 (odd) and 1.515625 (even), so single-rounded
    // bf16 FMA must round down to 1.5078125. Double-rounding through f32 hits the midpoint
    // and rounds ties-to-even up to 1.515625.
    let double_rounded_bf = bf16_fmt.round_f64(f64::from(
        (1.0078125_f32).mul_add(1.5_f32, -2.0_f32.powi(-30)),
    ));
    assert_eq!(double_rounded_bf, 1.515625);
    assert_eq!(bf16_fmt.fma(1.0078125, 1.5, -pow2_f64(-30)), 1.5078125);

    // Overflowing intermediate product cancelled by addend in f16 (max_finite = 65504):
    // 256 * 256 = 65536 (overflows f16 to +inf), minus 65504 = 32 (exact finite in f16).
    assert!(f16_fmt.round_f64(256.0 * 256.0).is_infinite());
    assert_eq!(f16_fmt.fma(256.0, 256.0, -65504.0), 32.0);

    // Exact tie with tiny opposite-sign perturbation (tests >120-bit sticky subtraction):
    // For f16 (mant=10), 1.0 + 2^-11 is exact midpoint between 1.0 (even) and 1.0 + 2^-10.
    // Adding +2^-200 pushes above midpoint -> rounds up; subtracting 2^-200 stays below -> 1.0.
    let mid16 = 1.0 + pow2_f64(-11);
    assert_eq!(f16_fmt.fma(1.0, mid16, pow2_f64(-200)), 1.0 + pow2_f64(-10));
    assert_eq!(f16_fmt.fma(1.0, mid16, -pow2_f64(-200)), 1.0);
    // Symmetric dominance where `c` dominates `a * b` by >120 bits:
    assert_eq!(
        f16_fmt.fma(pow2_f64(-100), pow2_f64(-100), mid16),
        1.0 + pow2_f64(-10)
    );
    assert_eq!(f16_fmt.fma(-pow2_f64(-100), pow2_f64(-100), mid16), 1.0);

    // Exact cancellation returns +0.0 per IEEE 754 roundTiesToEven.
    let zero_bits = f16_fmt.fma(2.0, 3.0, -6.0).to_bits();
    assert_eq!(zero_bits, 0.0_f64.to_bits());

    // Parameterized FP8 E4M3 (sign=1, exp=4, mant=3) cancellation:
    let e4m3 = FloatFormat::new(true, 4, 3).expect("valid e4m3");
    let eps8 = pow2_f64(-3);
    assert_eq!(e4m3.fma(1.0 + eps8, 1.0 - eps8, -1.0), -pow2_f64(-6));

    // Cross-check fma_exact against f64::mul_add on tricky exponent gaps and subnormals.
    let samples = [
        (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
        (1e300, 1e10, -f64::MAX),
        (1e-200, 1e-200, 1e-300),
        (1.0, 1.0 + pow2_f64(-53), pow2_f64(-200)),
        (1.0, 1.0 + pow2_f64(-53), -pow2_f64(-200)),
        (3.5, -2.25, 7.875),
        (-0.0, 1.0, -0.0),
        (0.0, f64::INFINITY, 1.0),
    ];
    for (a, b, c) in samples {
        let exact = FloatFormat::F64.fma_exact(a, b, c);
        let native = a.mul_add(b, c);
        if native.is_nan() {
            assert!(exact.is_nan(), "expected NaN for ({a}, {b}, {c})");
        } else {
            assert_eq!(
                exact.to_bits(),
                native.to_bits(),
                "mismatch for ({a}, {b}, {c}): exact={exact} native={native}"
            );
        }
    }
}
