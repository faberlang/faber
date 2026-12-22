use super::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};

/// Documented decode patterns: `(bits, decoded f32 bits, label)`. `1.5` is the
/// mantissa row: `1.0` and the subnormal/Inf rows alone leave a wrong mantissa
/// divisor (`1024.0`) decoding identically.
const DOCUMENTED_PATTERNS: &[(u16, u32, &str)] = &[
    (0x3c00, 0x3f80_0000, "1.0"),
    (0x3e00, 0x3fc0_0000, "1.5"),
    (0x0001, 0x3380_0000, "subnormal 2^-24"),
    (0x7c00, 0x7f80_0000, "+Inf"),
    (0xfc00, 0xff80_0000, "-Inf"),
];

#[test]
fn f16_decode_matches_documented_patterns_bit_for_bit() {
    for (bits, expected, label) in DOCUMENTED_PATTERNS {
        assert_eq!(
            f16_bits_to_f32(*bits).to_bits(),
            *expected,
            "{label} ({bits:#06x})"
        );
    }
}

#[test]
fn f16_decode_keeps_signed_zero_and_nan() {
    assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
    assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
    assert!(f16_bits_to_f32(0x7e00).is_nan());
    assert!(f16_bits_to_f32(0xfe00).is_nan());
}

#[test]
fn f16_decode_negates_through_the_sign_bit() {
    assert_eq!(f16_bits_to_f32(0xbc00).to_bits(), (-1.0_f32).to_bits());
    assert_eq!(
        f16_bits_to_f32(0x8001).to_bits(),
        (-(2.0_f32.powi(-24))).to_bits()
    );
}

#[test]
fn f16_pattern_round_trips_for_every_pattern() {
    for bits in 0..=u16::MAX {
        assert_eq!(
            f32_to_f16_bits(f16_bits_to_f32(bits)),
            bits,
            "pattern {bits:#06x}"
        );
    }
}

#[test]
fn f16_decode_keeps_the_nan_payload() {
    assert_eq!(f16_bits_to_f32(0x7e00).to_bits(), 0x7fc0_0000);
    assert_eq!(f16_bits_to_f32(0xfe01).to_bits(), 0xffc0_2000);
    assert_eq!(f16_bits_to_f32(0x7c01).to_bits(), 0x7f80_2000);
}

#[test]
fn f16_encode_rounds_to_nearest_even() {
    // Documented patterns.
    assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
    assert_eq!(f32_to_f16_bits(-1.5), 0xbe00);
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    // Tie at 1 + 2^-11 rounds to the even mantissa; 1 + 3 * 2^-11 rounds up.
    assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)), 0x3c00);
    assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3c02);
    // Overflow: 65504 is the largest half, 65520 is the tie that rounds to Inf.
    assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
    assert_eq!(f32_to_f16_bits(65519.0), 0x7bff);
    assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
    // Subnormals: 2^-24 is the smallest; the tie at 2^-25 rounds to zero.
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-24)), 0x0001);
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000);
    assert_eq!(f32_to_f16_bits(1.5 * 2.0f32.powi(-25)), 0x0001);
    assert_eq!(f32_to_f16_bits(-(2.0f32.powi(-26))), 0x8000);
    // A subnormal that rounds up into the smallest normal.
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-14)), 0x0400);
}

#[test]
fn f16_encode_keeps_nan_and_makes_a_vanished_payload_quiet() {
    assert_eq!(f32_to_f16_bits(f32::NAN), 0x7e00);
    assert_eq!(f32_to_f16_bits(f32::from_bits(0x7f80_0001)), 0x7e00);
    assert_eq!(f32_to_f16_bits(f32::from_bits(0xff80_2000)), 0xfc01);
}

#[test]
fn bf16_pattern_round_trips_for_every_pattern() {
    for bits in 0..=u16::MAX {
        assert_eq!(
            f32_to_bf16_bits(bf16_bits_to_f32(bits)),
            bits,
            "pattern {bits:#06x}"
        );
    }
}

#[test]
fn bf16_decode_is_the_top_half_of_an_f32() {
    assert_eq!(bf16_bits_to_f32(0x3f80).to_bits(), 1.0f32.to_bits());
    assert_eq!(bf16_bits_to_f32(0xc000).to_bits(), (-2.0f32).to_bits());
    assert_eq!(bf16_bits_to_f32(0x7f80).to_bits(), f32::INFINITY.to_bits());
}

#[test]
fn bf16_encode_rounds_to_nearest_even() {
    assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
    assert_eq!(f32_to_bf16_bits(1.0 + 2.0f32.powi(-8)), 0x3f80);
    assert_eq!(f32_to_bf16_bits(1.0 + 3.0 * 2.0f32.powi(-8)), 0x3f82);
    assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7f80);
    assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xff80);
    assert_eq!(f32_to_bf16_bits(f32::NAN), 0x7fc0);
    // A NaN whose payload sits only in the low half stays a NaN.
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x7f80_0001)), 0x7fc0);
    // A signalling NaN with a payload in the top half is kept as written.
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x7f81_0000)), 0x7f81);
}

#[test]
fn sincos_half_rounds_both_results_in_sine_first_order() {
    for (sincos, expected) in [
        (
            super::sincos_f16 as fn(f64) -> (f32, f32),
            (0.949_218_75, 0.315_429_7),
        ),
        (
            super::sincos_bf16 as fn(f64) -> (f32, f32),
            (0.949_218_75, 0.314_453_13),
        ),
    ] {
        let (s, c) = sincos(1.25);
        assert_eq!(
            (s.to_bits(), c.to_bits()),
            (f32::to_bits(expected.0), f32::to_bits(expected.1))
        );
        let (s, c) = sincos(-0.0);
        assert_eq!(
            (s.to_bits(), c.to_bits()),
            ((-0.0_f32).to_bits(), 1.0_f32.to_bits())
        );
        for input in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let (s, c) = sincos(input);
            assert!(s.is_nan() && c.is_nan());
        }
    }
}

#[test]
fn sincos_half_rounding_does_not_double_round_at_midpoints() {
    for (encode, decode) in [
        (
            f32_to_f16_bits as fn(f32) -> u16,
            f16_bits_to_f32 as fn(u16) -> f32,
        ),
        (
            f32_to_bf16_bits as fn(f32) -> u16,
            bf16_bits_to_f32 as fn(u16) -> f32,
        ),
    ] {
        // Check the underflow tie and both parities of normal ties in [0.5, 1].
        let base = encode(0.5);
        for lower in [0, base, base + 1] {
            let upper = lower + 1;
            let midpoint = f64::midpoint(f64::from(decode(lower)), f64::from(decode(upper)));
            for (value, expected) in [
                (midpoint.next_down(), lower),
                (midpoint, lower + (lower & 1)),
                (midpoint.next_up(), upper),
            ] {
                assert_eq!(encode(super::half_rounding_intermediate(value)), expected);
                assert_eq!(
                    encode(super::half_rounding_intermediate(-value)),
                    expected | 0x8000
                );
            }
        }
    }
}
