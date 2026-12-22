use super::*;

#[test]
fn inferred_wide_bounds_contain_all_small_results() {
    for alo in -4_i128..=4 {
        for ahi in alo..=4 {
            for blo in -4_i128..=4 {
                for bhi in blo..=4 {
                    let lhs = Interval { lo: alo, hi: ahi };
                    let rhs = Interval { lo: blo, hi: bhi };
                    for op in [
                        HirBinOp::Div,
                        HirBinOp::Mod,
                        HirBinOp::BitAnd,
                        HirBinOp::BitOr,
                        HirBinOp::BitXor,
                        HirBinOp::Shl,
                        HirBinOp::Shr,
                    ] {
                        let bound = binary(op, lhs, rhs).unwrap();
                        for a in alo..=ahi {
                            for b in blo..=bhi {
                                let result = match op {
                                    HirBinOp::Div | HirBinOp::Mod if b == 0 => continue,
                                    HirBinOp::Div | HirBinOp::Mod => {
                                        let q = a / b;
                                        let r = a % b;
                                        let q = q - i128::from(r != 0 && ((a < 0) != (b < 0)));
                                        if op == HirBinOp::Div { q } else { a - q * b }
                                    }
                                    HirBinOp::BitAnd => a & b,
                                    HirBinOp::BitOr => a | b,
                                    HirBinOp::BitXor => a ^ b,
                                    HirBinOp::Shl if b >= 0 => a << b,
                                    HirBinOp::Shr if b >= 0 => a >> b,
                                    _ => continue,
                                };
                                assert!(
                                    bound.lo <= result && result <= bound.hi,
                                    "{op:?}: {a}, {b}, {bound:?}, {result}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn inferred_wide_bounds_decline_carrier_overflow() {
    let min = Interval {
        lo: i128::MIN,
        hi: i128::MIN,
    };
    let minus_one = Interval { lo: -1, hi: -1 };
    assert!(binary(HirBinOp::Div, min, minus_one).is_none());
    assert!(binary(HirBinOp::Sub, min, minus_one.checked_neg().unwrap()).is_none());
    assert!(binary(HirBinOp::Shl, min, Interval { lo: 1, hi: 1 }).is_none());
}

#[test]
fn inferred_wide_division_bounds_use_divisor_and_floor() {
    let numerator = Interval {
        lo: -1000,
        hi: 1000,
    };
    assert_eq!(
        binary(HirBinOp::Div, numerator, Interval { lo: 256, hi: 512 }),
        Some(Interval { lo: -4, hi: 3 })
    );
    assert_eq!(
        binary(HirBinOp::Div, numerator, Interval { lo: -512, hi: -256 }),
        Some(Interval { lo: -4, hi: 3 })
    );
    assert_eq!(
        binary(
            HirBinOp::Div,
            Interval {
                lo: i128::MIN,
                hi: i128::MIN
            },
            Interval { lo: 1, hi: 2 }
        ),
        Some(Interval {
            lo: i128::MIN,
            hi: i128::MIN / 2
        })
    );
    assert!(
        binary(
            HirBinOp::Div,
            Interval {
                lo: i128::MIN,
                hi: i128::MIN
            },
            Interval { lo: -2, hi: 1 }
        )
        .is_none()
    );
}

#[test]
fn inferred_wide_remainder_bounds_follow_divisor_sign() {
    let lhs = Interval {
        lo: i128::MIN,
        hi: i128::MAX,
    };
    assert_eq!(
        binary(HirBinOp::Mod, lhs, Interval { lo: 0, hi: 256 }),
        Some(Interval { lo: 0, hi: 255 })
    );
    assert_eq!(
        binary(
            HirBinOp::Mod,
            lhs,
            Interval {
                lo: i128::MIN,
                hi: -1
            }
        ),
        Some(Interval {
            lo: i128::MIN + 1,
            hi: 0
        })
    );
    assert_eq!(
        binary(HirBinOp::Mod, lhs, Interval { lo: -7, hi: 11 }),
        Some(Interval { lo: -6, hi: 10 })
    );
}

#[test]
fn inferred_wide_bounds_cover_interior_divisors_and_bits() {
    let lhs = Interval {
        lo: -1000,
        hi: 1000,
    };
    for rhs in [
        Interval { lo: -100, hi: 100 },
        Interval { lo: -100, hi: -2 },
        Interval { lo: 2, hi: 100 },
    ] {
        let bound = binary(HirBinOp::Mod, lhs, rhs).unwrap();
        for a in -1000_i128..=1000 {
            for b in rhs.lo..=rhs.hi {
                if b == 0 {
                    continue;
                }
                let r = a % b;
                let floor_r = if r != 0 && (a < 0) != (b < 0) {
                    r + b
                } else {
                    r
                };
                assert!(
                    bound.lo <= floor_r && floor_r <= bound.hi,
                    "{a} % {b}: {floor_r} outside {bound:?}"
                );
            }
        }
    }
    for lhs in [
        Interval { lo: 0, hi: 256 },
        Interval { lo: -257, hi: -1 },
        Interval { lo: -257, hi: 256 },
    ] {
        let rhs = Interval { lo: -19, hi: -1 };
        for op in [HirBinOp::BitAnd, HirBinOp::BitOr, HirBinOp::BitXor] {
            let bound = binary(op, lhs, rhs).unwrap();
            for a in lhs.lo..=lhs.hi {
                for b in rhs.lo..=rhs.hi {
                    let value = match op {
                        HirBinOp::BitAnd => a & b,
                        HirBinOp::BitOr => a | b,
                        _ => a ^ b,
                    };
                    assert!(
                        bound.lo <= value && value <= bound.hi,
                        "{op:?}: {a}, {b}: {value} outside {bound:?}"
                    );
                }
            }
        }
    }
    for lhs in [
        Interval {
            lo: i128::MIN,
            hi: -1,
        },
        Interval {
            lo: 0,
            hi: i128::MAX,
        },
    ] {
        let rhs = Interval { lo: -1, hi: -1 };
        for op in [HirBinOp::BitAnd, HirBinOp::BitOr, HirBinOp::BitXor] {
            let bound = binary(op, lhs, rhs).unwrap();
            for a in [lhs.lo, lhs.hi] {
                let value = match op {
                    HirBinOp::BitAnd => a & -1,
                    HirBinOp::BitOr => a | -1,
                    _ => a ^ -1,
                };
                assert!(bound.lo <= value && value <= bound.hi);
            }
        }
    }
}

#[test]
fn inferred_wide_bitwise_bounds_preserve_known_sign() {
    let positive = Interval { lo: 0, hi: 1 };
    let negative = Interval { lo: -4, hi: -1 };
    assert_eq!(binary(HirBinOp::BitOr, positive, positive), Some(positive));
    assert_eq!(
        binary(HirBinOp::BitAnd, positive, negative),
        Some(Interval { lo: 0, hi: 3 })
    );
    assert_eq!(
        binary(HirBinOp::BitXor, negative, negative),
        Some(Interval { lo: 0, hi: 3 })
    );
    assert_eq!(
        binary(HirBinOp::BitOr, positive, negative),
        Some(Interval { lo: -4, hi: -1 })
    );
}
