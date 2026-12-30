use super::{from_bits, ldexp, pow2_f64, round, saturating_round, to_bits};

const fn pack(signed: bool, exp_bits: u8, mant_bits: u8) -> i32 {
    ((signed as i32) << 16) | ((exp_bits as i32) << 8) | (mant_bits as i32)
}

#[test]
fn exponent_only_u1m0_domain_limits_apply_before_rounding() {
    let u1m0 = pack(false, 1, 0);

    // Strictly below 0.5 -> NaN (code 1), saturating -> 1.0
    assert_eq!(to_bits(0.4999, u1m0), 1);
    assert!(round(0.4999, u1m0).is_nan());
    assert_eq!(saturating_round(0.4999, u1m0), 1.0);

    // [0.5, 1.0] -> 1.0 (code 0), including 0.625 above the 0.5 threshold
    for x in [0.5, 0.625, 0.75, 1.0] {
        assert_eq!(to_bits(x, u1m0), 0, "to_bits({x})");
        assert_eq!(round(x, u1m0), 1.0, "round({x})");
        assert_eq!(saturating_round(x, u1m0), 1.0, "saturating({x})");
    }

    // Strictly above 1.0 -> NaN (code 1), saturating -> 1.0, including 1.25
    for x in [1.0001, 1.25, 1.5, 2.0] {
        assert_eq!(to_bits(x, u1m0), 1, "to_bits({x})");
        assert!(round(x, u1m0).is_nan(), "round({x})");
        assert_eq!(saturating_round(x, u1m0), 1.0, "saturating({x})");
    }

    assert_eq!(from_bits(0, u1m0), 1.0);
    assert!(from_bits(1, u1m0).is_nan());
    assert!(ldexp(1.25, 0, 0, u1m0).is_nan());
    assert_eq!(ldexp(1.25, -1, 0, u1m0), 1.0);
    assert!(ldexp(1.25, -2, 0, u1m0).is_nan());
}

#[test]
fn exponent_only_ue8m0_domain_limits_apply_before_rounding() {
    let ue8m0 = pack(false, 8, 0);
    let min_pos = pow2_f64(-127);
    let half_min = pow2_f64(-128);
    let max_val = pow2_f64(127);

    assert_eq!(round(half_min, ue8m0), min_pos);
    assert_eq!(round(1.25 * half_min, ue8m0), min_pos);
    assert!(round(0.999 * half_min, ue8m0).is_nan());
    assert_eq!(saturating_round(0.999 * half_min, ue8m0), min_pos);

    assert_eq!(round(max_val, ue8m0), max_val);
    assert!(round(1.25 * max_val, ue8m0).is_nan());
    assert_eq!(saturating_round(1.25 * max_val, ue8m0), max_val);
    assert!(ldexp(1.25, 127, 0, ue8m0).is_nan());
    assert_eq!(ldexp(1.25, -128, 0, ue8m0), min_pos);
    assert!(ldexp(1.0, -129, 0, ue8m0).is_nan());
}

#[test]
fn e4m3_bitcast_roundtrip_preserves_signaling_nan_payloads() {
    let e4m3 = pack(true, 4, 3);
    for raw in 0_i64..=0xFF {
        let decoded = from_bits(raw, e4m3);
        let reencoded = to_bits(decoded, e4m3);
        assert_eq!(reencoded, raw, "e4m3 bit pattern 0x{raw:02x}");
    }
    assert_eq!(to_bits(from_bits(0x79, e4m3), e4m3), 0x79);
    assert_eq!(to_bits(f64::from_bits(0x7FF0_0000_0000_0001), e4m3), 0x7C);
}

#[test]
fn ranged_saturating_round_keeps_signed_infinite_endpoints() {
    // Ranged `saturating<F, lo … hi>` applies its explicit bounds after this
    // width rounding, so `∞` must survive for an `∞` endpoint to keep it.
    let e4m3 = pack(true, 4, 3);
    assert_eq!(saturating_round(1000.0, e4m3), f64::INFINITY);
    assert_eq!(saturating_round(-1000.0, e4m3), f64::NEG_INFINITY);
    assert_eq!(saturating_round(f64::INFINITY, e4m3), f64::INFINITY);
    assert_eq!(saturating_round(f64::NEG_INFINITY, e4m3), f64::NEG_INFINITY);
    assert_eq!(saturating_round(-0.0, e4m3).to_bits(), (-0.0_f64).to_bits());
    assert!(saturating_round(f64::NAN, e4m3).is_nan());
}

#[test]
fn bf16_bitcast_roundtrip_preserves_all_patterns() {
    let bf16 = pack(true, 8, 7);
    assert_eq!(from_bits(0x3F80, bf16), 1.0);
    assert_eq!(from_bits(0x4000, bf16), 2.0);
    assert_eq!(from_bits(0x7F80, bf16), f64::INFINITY);
    assert_eq!(from_bits(0xFF80, bf16), f64::NEG_INFINITY);
    for raw in 0_i64..=0xFFFF {
        let decoded = from_bits(raw, bf16);
        let reencoded = to_bits(decoded, bf16);
        assert_eq!(reencoded, raw, "bf16 bit pattern 0x{raw:04x}");
    }
    // A NaN payload confined to the low bits becomes canonical quiet NaN, never infinity.
    assert_eq!(to_bits(f64::from_bits(0x7FF0_0000_0000_0001), bf16), 0x7FC0);
}
