use super::{sqrt_d64_carrier, sqrt_scaled_u128, sqrt_u128_rounded};

#[test]
fn sqrt_u128_rounded_matches_exact_midpoint_law() {
    assert_eq!(sqrt_u128_rounded(0), 0);
    assert_eq!(sqrt_u128_rounded(1), 1);
    assert_eq!(sqrt_u128_rounded(2), 1);
    assert_eq!(sqrt_u128_rounded(3), 2);
    assert_eq!(sqrt_u128_rounded(4), 2);
    assert_eq!(sqrt_u128_rounded(6), 2);
    assert_eq!(sqrt_u128_rounded(7), 3);
    assert_eq!(sqrt_u128_rounded(u128::MAX), 1_u128 << 64);
}

#[test]
fn sqrt_d64_carrier_pins_scale_eight_vectors() {
    assert_eq!(sqrt_d64_carrier(-1), None);
    assert_eq!(sqrt_d64_carrier(i64::MIN), None);
    assert_eq!(sqrt_d64_carrier(0), Some(0));
    assert_eq!(sqrt_d64_carrier(1), Some(10_000));
    assert_eq!(sqrt_d64_carrier(2), Some(14_142));
    assert_eq!(sqrt_d64_carrier(3), Some(17_321));
    assert_eq!(sqrt_d64_carrier(200_000_000), Some(141_421_356));
    assert_eq!(sqrt_d64_carrier(400_000_000), Some(200_000_000));
    assert_eq!(sqrt_d64_carrier(i64::MAX), Some(30_370_004_999_760));
}

#[test]
fn sqrt_scaled_u128_handles_zero_other_scales_and_overflow_handoff() {
    assert_eq!(sqrt_scaled_u128(0, 48), Some(0));
    assert_eq!(sqrt_scaled_u128(25, 2), Some(50));
    assert_eq!(
        sqrt_scaled_u128(20_000_000_000_000_000, 16),
        Some(14_142_135_623_730_950)
    );
    // High scales that exceed u128 hand off cleanly to callers' wide path.
    assert_eq!(sqrt_scaled_u128(729, 48), None);
}
