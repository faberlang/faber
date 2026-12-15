//! d11-6 ruling 19 range table over declared widths.

use crate::NumericWidth::{self, I8, I16, I32, I64, U8, U16, U32, U64};
use crate::numeric_range::{self as r, IntRange};

fn of(width: NumericWidth) -> IntRange {
    width.integer_range().unwrap()
}

#[test]
fn u8_table_matches_ruling_19() {
    let a = of(U8);
    assert_eq!(r::smallest_width(r::add(a, a)), U16);
    assert_eq!(r::smallest_width(r::mul(a, a)), U16);
    assert_eq!(r::smallest_width(r::sub(a, a)), I16);
    assert_eq!(r::smallest_width(r::neg(a)), I16);
    assert_eq!(r::smallest_width(r::bit_not(a)), I16);
    assert_eq!(r::smallest_width(r::floor_div(a, a)), U8);
    assert_eq!(r::smallest_width(r::floor_rem(a, a)), U8);
    assert_eq!(r::smallest_width(r::bit_and(a, (255, 255))), U8);
    assert_eq!(r::smallest_width(r::hull(a, a)), U8);
}

#[test]
fn power_of_two_widening_keeps_exact_intervals() {
    use crate::NumericWidth::{SignedBits, UnsignedBits};
    use crate::numeric_range::ExactRange;

    assert_eq!(r::smallest_width(r::sub(of(U64), of(U64))), SignedBits(128));
    assert_eq!(
        r::smallest_width(r::add(of(U64), of(U64))),
        UnsignedBits(128)
    );
    assert_eq!(r::smallest_width(r::add(of(U64), of(I8))), SignedBits(128));
    assert_eq!(r::smallest_width(r::add(of(I64), of(I64))), SignedBits(128));
    assert_eq!(r::smallest_width(r::sub(of(U64), (1, 1))), SignedBits(128));
    assert_eq!(r::smallest_width(r::sub(of(U32), of(U32))), I64);
    assert_eq!(r::smallest_width(r::sub(of(U16), of(U16))), I32);
    assert_eq!(r::smallest_width(r::add(of(U16), of(U16))), U32);

    let u64_r = ExactRange::from_width(U64).unwrap();
    let u128_r = ExactRange::from_width(UnsignedBits(128)).unwrap();
    let i128_r = ExactRange::from_width(SignedBits(128)).unwrap();
    let i256_r = ExactRange::from_width(SignedBits(256)).unwrap();
    assert_eq!(
        u64_r.mul(&u64_r).expect("u64²").smallest_width(),
        UnsignedBits(128)
    );
    assert_eq!(u128_r.add(&u128_r).smallest_width(), UnsignedBits(256));
    assert_eq!(u128_r.sub(&u128_r).smallest_width(), SignedBits(256));
    assert_eq!(i128_r.add(&i128_r).smallest_width(), SignedBits(256));
    assert_eq!(i256_r.add(&i256_r).smallest_width(), SignedBits(512));
}

#[test]
fn mul_corners_select_extremes_across_signs() {
    assert_eq!(r::mul((2, 3), (4, 5)), (8, 15));
    assert_eq!(r::mul((-3, 4), (-5, 6)), (-20, 24));
    assert_eq!(r::mul((-3, -2), (4, 5)), (-15, -8));
}

#[test]
fn constants_take_part_by_value() {
    assert_eq!(r::smallest_width(r::add(of(U8), (1, 1))), U16);
    assert_eq!(r::smallest_width(r::add((10, 10), (-100, -100))), I8);
    assert_eq!(r::smallest_width(r::sub(of(I8), (1, 1))), I16);
}

#[test]
fn remainder_and_shift_ranges() {
    assert_eq!(r::smallest_width(r::floor_rem(of(U8), (10, 10))), U8);
    assert_eq!(r::floor_rem(of(I8), (-7, 7)), (-6, 6));
    assert_eq!(r::smallest_width(r::shl(of(U8), (4, 4))), U16);
    assert_eq!(
        r::smallest_width(r::shl(of(U8), of(U8))),
        NumericWidth::UnsignedBits(128)
    );
    assert_eq!(
        r::smallest_width(r::shl(of(I8), of(U8))),
        NumericWidth::SignedBits(128)
    );
}

#[test]
fn container_check() {
    assert!(r::fits_container(of(I64)));
    assert!(r::fits_container(of(U64)));
    assert!(!r::fits_container(r::sub(of(U64), (-1, -1))));
    assert!(r::fits_container((-1, i128::from(u64::MAX))));
    assert!(!r::fits_container((i128::from(i64::MIN) - 1, 0)));
    assert_eq!(r::smallest_width((0, 0)), U8);
    assert_eq!(r::smallest_width((0, 70_000)), U32);
}

#[test]
fn abs_and_power_ranges_are_exact() {
    // ss1: `|x|` and `x ^ n` are typed by their exact interval.
    assert_eq!(r::abs(of(I8)), (0, 128));
    assert_eq!(r::abs((-5, -2)), (2, 5));
    assert_eq!(r::abs((3, 9)), (3, 9));
    assert_eq!(r::smallest_width(r::abs(of(I64))), U64);
    assert_eq!(r::pow_const(of(I32), 2), (0, 1 << 62));
    assert_eq!(r::pow_const((-3, 2), 3), (-27, 8));
    assert_eq!(r::pow_const((-3, 2), 2), (0, 9));
    assert_eq!(r::pow_const((-4, -2), 2), (4, 16));
    assert_eq!(r::pow_const(of(U8), 0), (1, 1));
    assert_eq!(r::pow_const((-3, 2), -1), (1, 1));
    assert_eq!(r::pow_const(of(U8), 1_000), (0, i128::MAX));
    assert_eq!(r::smallest_width(r::pow_const(of(U8), 3)), U32);
    assert_eq!(
        r::smallest_width(r::pow_unbounded(of(I8))),
        NumericWidth::SignedBits(128)
    );
    assert_eq!(r::smallest_width(r::pow_unbounded(of(U8))), U64);
}

#[test]
fn exact_range_shl_never_under_approximates_runtime_shifts() {
    use r::ExactRange;

    let one = ExactRange::from_int_range((1, 1));
    let u8_r = ExactRange::from_width(U8).expect("u8");
    let i8_r = ExactRange::from_width(I8).expect("i8");
    let u16_r = ExactRange::from_width(U16).expect("u16");
    let i64_r = ExactRange::from_width(I64).expect("i64");

    // `1 << u8` reaches `2^255`, requiring `u256` (never capped at `u128`).
    assert_eq!(
        one.shl(&u8_r).expect("1 << u8").smallest_width(),
        NumericWidth::UnsignedBits(256)
    );
    // `u8 << u8` reaches `255 * 2^255`, requiring `u512`.
    assert_eq!(
        u8_r.shl(&u8_r).expect("u8 << u8").smallest_width(),
        NumericWidth::UnsignedBits(512)
    );
    // `i8 << u8` spans `[-128 * 2^255, 127 * 2^255]`, requiring `i512`.
    assert_eq!(
        i8_r.shl(&u8_r).expect("i8 << u8").smallest_width(),
        NumericWidth::SignedBits(512)
    );
    // Runtime shifts whose upper bound exceeds `MAX_STATIC_BIT_WIDTH` return `None`
    // so callers widen to unbounded `inf` instead of truncating.
    assert_eq!(one.shl(&u16_r), None);
    assert_eq!(one.shl(&i64_r), None);
    // Shifting zero always stays zero.
    let zero = ExactRange::from_int_range((0, 0));
    assert_eq!(zero.shl(&i64_r).expect("0 << i64").smallest_width(), U8);
}

#[test]
fn exact_range_mul_and_pow_const_refuse_past_the_static_bit_cap() {
    use crate::NumericWidth::{SignedBits, UnsignedBits};
    use r::ExactRange;

    let u1024 = ExactRange::from_width(UnsignedBits(1024)).expect("u1024");
    let u32768 = ExactRange::from_width(UnsignedBits(32768)).expect("u32768");
    let u32769 = ExactRange::from_width(UnsignedBits(32769)).expect("u32769");
    let i32769 = ExactRange::from_width(SignedBits(32769)).expect("i32769");
    let i65535 = ExactRange::from_width(SignedBits(65535)).expect("i65535");

    // The 65536-bit exact product still computes and widens to `inf` by bit length.
    assert_eq!(
        u32768
            .mul(&u32768)
            .expect("u32768 * u32768")
            .smallest_width(),
        NumericWidth::Inf
    );
    // In-cap products stay exact.
    assert_eq!(
        u1024.mul(&u1024).expect("u1024²").smallest_width(),
        UnsignedBits(2048)
    );
    // Past the cap, `mul` returns `None` so callers widen to `inf` — never the old
    // `unsigned[65535]`/`signed[65535]` cap that silently truncated modulo `2^65535`.
    assert_eq!(u32769.mul(&u32769), None);
    assert_eq!(i32769.mul(&i32769), None);
    // `u1024 ^ 100` needs 102400 bits: `None`, not the `unsigned[65535]` cap.
    assert_eq!(u1024.pow_const(100), None);
    // A signed odd power past the cap refuses instead of capping signed.
    assert_eq!(i65535.pow_const(3), None);
    // In-cap powers stay exact, including the negative even-power sign rules.
    assert_eq!(
        u1024.pow_const(32).expect("u1024^32").smallest_width(),
        UnsignedBits(32768)
    );
    assert_eq!(i65535.pow_const(0).expect("x^0").smallest_width(), U8);
}

#[test]
fn floor_div_signed_intervals_include_every_quotient() {
    for lo in -5i128..=5 {
        for hi in lo..=5 {
            for dlo in -5i128..=5 {
                for dhi in dlo..=5 {
                    let bounds = r::floor_div((lo, hi), (dlo, dhi));
                    let exact = r::ExactRange::from_int_range((lo, hi))
                        .floor_div(&r::ExactRange::from_int_range((dlo, dhi)));
                    for x in lo..=hi {
                        for y in dlo..=dhi {
                            if y == 0 {
                                continue;
                            }
                            let q = x.div_euclid(y) - i128::from(y < 0 && x.rem_euclid(y) != 0);
                            assert!(
                                bounds.0 <= q && q <= bounds.1,
                                "{lo}..{hi} / {dlo}..{dhi}: {q} not in {bounds:?}"
                            );
                            let singleton = r::ExactRange::from_int_range((q, q));
                            assert!(exact.lo <= singleton.lo && singleton.hi <= exact.hi);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        r::floor_div((i64::MIN as i128, i64::MAX as i128), (2, 2)),
        (i64::MIN as i128 / 2, i64::MAX as i128 / 2)
    );
    let wide = r::ExactRange::from_width(I64)
        .unwrap()
        .floor_div(&r::ExactRange::from_int_range((-1, -1)));
    assert_eq!(wide.smallest_width(), NumericWidth::SignedBits(128));
}
