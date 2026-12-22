//! Arithmetic and emitted-source contracts for one-word decimal normalization.

use super::D64_HELPERS;

const LADDER: [(u32, u64, u64); 4] = [
    (8, 0xC767_074B_22E9_0E21, 47_223_664_828_696),
    (4, 0xD288_CE70_3AFB_7E91, 29_514_790_517_935_282),
    (2, 0x8F5C_28F5_C28F_5C29, 737_869_762_948_382_064),
    (1, 0xCCCC_CCCC_CCCC_CCCD, 3_689_348_814_741_910_323),
];

/// Model the MSL's unsigned low-word operations, including modular overflow.
fn norm64(mut magnitude: u64, mut scale: u32) -> (u64, u32) {
    for (digits, inverse, limit) in LADDER {
        if scale < 8 + digits || magnitude & ((1 << digits) - 1) != 0 {
            continue;
        }
        let quotient = (magnitude >> digits).wrapping_mul(inverse);
        if quotient <= limit {
            magnitude = quotient;
            scale -= digits;
        }
    }
    (magnitude, scale)
}

fn check(magnitude: u64) {
    for scale in 9..=16 {
        let (mut want, mut want_scale) = (magnitude, scale);
        while want_scale > 8 && want.is_multiple_of(10) {
            want /= 10;
            want_scale -= 1;
        }
        assert_eq!(
            norm64(magnitude, scale),
            (want, want_scale),
            "magnitude {magnitude}, scale {scale}"
        );
    }
}

#[test]
fn norm64_constants_are_exact_and_match_the_emitted_ladder() {
    for (digits, inverse, limit) in LADDER {
        let odd_divisor = 5u64.pow(digits);
        assert_eq!(odd_divisor.wrapping_mul(inverse), 1);
        assert_eq!(limit, u64::MAX / odd_divisor);
        assert!(D64_HELPERS.contains(&format!(
            "faber_d64_unscale_if_exact(m, {digits}u, 0x{inverse:X}ul, {limit}ul);"
        )));
    }
    assert!(D64_HELPERS.contains("m.scale < 8u + k || (m.lo & ((1ul << k) - 1ul)) != 0ul"));
    assert!(D64_HELPERS.contains("ulong q = (m.lo >> k) * inverse;"));
    assert!(D64_HELPERS.contains("if (q > limit) { return; }"));
    assert!(D64_HELPERS.contains("m.hi == 0ul && m.scale <= 16u"));
    assert!(D64_HELPERS.contains("faber_d128 q = faber_d128_norm64(m);"));
}

#[test]
fn norm64_matches_digitwise_normalization_at_every_scale() {
    for magnitude in 0..=4096 {
        check(magnitude);
    }
    // Exercise the longest runs, and remainders on either side of exact
    // multiples near the unsigned-word boundary (above the signed i64 limit).
    for digits in 0..=19 {
        let divisor = 10u64.pow(digits);
        let largest_multiple = (u64::MAX / divisor) * divisor;
        for magnitude in [divisor, largest_multiple] {
            check(magnitude);
            check(magnitude - 1);
            if magnitude < u64::MAX {
                check(magnitude + 1);
            }
        }
    }
    for offset in 0..=256 {
        check(u64::MAX - offset);
    }
    // Binary zeros alone do not imply decimal zeros; the inverse's quotient
    // bound must reject nonmultiples of the odd factor.
    for bit in 0..64 {
        check(1u64 << bit);
    }
}
