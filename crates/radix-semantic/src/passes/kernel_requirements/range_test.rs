//! Unit tests for symbolic interval transfer, floor division, refinement,
//! loop joins, and `d64` constant scaling in `kernel_requirements::range`.

use super::*;
use radix_hir::DefId;
use radix_types::IndexId;

fn interval(lo: i128, hi: i128) -> AbstractRange {
    AbstractRange(Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(lo),
        maximum: KernelRangeExpr::Constant(hi),
    }))
}

#[test]
fn checked_floor_quotient_floors_toward_negative_infinity() {
    assert_eq!(checked_floor_quotient(7, 3), Some(2));
    assert_eq!(checked_floor_quotient(-7, 3), Some(-3));
    assert_eq!(checked_floor_quotient(7, -3), Some(-3));
    assert_eq!(checked_floor_quotient(-7, -3), Some(2));
    assert_eq!(checked_floor_quotient(-6, 3), Some(-2));
    assert_eq!(checked_floor_quotient(5, 0), None);
    assert_eq!(checked_floor_quotient(i128::MIN, -1), None);
}

#[test]
fn binary_range_handles_arithmetic_shifts_masks_and_zero_divisors() {
    assert_eq!(
        binary_range(HirBinOp::Add, interval(-2, 5), interval(10, 20)),
        interval(8, 25)
    );
    assert_eq!(
        binary_range(HirBinOp::Sub, interval(10, 20), interval(1, 4)),
        interval(6, 19)
    );
    assert_eq!(
        binary_range(HirBinOp::Mul, interval(-3, 2), interval(-4, 5)),
        interval(-15, 12)
    );
    assert_eq!(
        binary_range(HirBinOp::Div, interval(-7, 7), interval(2, 3)),
        interval(-4, 3)
    );
    // Divisor interval crossing zero stays unknown.
    assert_eq!(
        binary_range(HirBinOp::Div, interval(0, 10), interval(-1, 2)),
        AbstractRange::unknown()
    );
    assert_eq!(
        binary_range(HirBinOp::Mod, interval(-10, 10), interval(4, 4)),
        interval(0, 3)
    );
    assert_eq!(
        binary_range(HirBinOp::Mod, interval(-10, 10), interval(-4, -4)),
        interval(-3, 0)
    );
    assert_eq!(
        binary_range(HirBinOp::Shl, interval(-2, 3), interval(2, 2)),
        interval(-8, 12)
    );
    assert_eq!(
        binary_range(HirBinOp::Shr, interval(-5, 9), interval(1, 1)),
        interval(-3, 4)
    );
    assert_eq!(
        binary_range(HirBinOp::BitAnd, interval(-100, 100), interval(0, 15)),
        interval(0, 15)
    );
}

#[test]
fn binary_range_bounds_nonnegative_or_and_xor_by_bit_length() {
    // `c ⊻ (c ⇒ 30)` over a wrapping u32 word cannot set a bit above the
    // wider operand's highest one, so the result stays inside the envelope.
    assert_eq!(
        binary_range(
            HirBinOp::BitXor,
            interval(0, 4_294_967_295),
            interval(0, 131_071)
        ),
        interval(0, 4_294_967_295)
    );
    assert_eq!(
        binary_range(HirBinOp::BitOr, interval(0, 5), interval(0, 9)),
        interval(0, 15)
    );
    // Equal intervals keep the tighter identity result.
    assert_eq!(
        binary_range(HirBinOp::BitXor, interval(0, 7), interval(0, 7)),
        interval(0, 7)
    );
    // A negative or symbolic endpoint stays unknown rather than guessing.
    assert_eq!(
        binary_range(HirBinOp::BitXor, interval(-1, 5), interval(0, 9)),
        AbstractRange::unknown()
    );
    let shape = KernelRangeExpr::Shape(IndexId(0));
    assert_eq!(
        binary_range(
            HirBinOp::BitOr,
            interval(0, 9),
            AbstractRange(Some(KernelValueRange {
                minimum: KernelRangeExpr::Constant(0),
                maximum: shape,
            }))
        ),
        AbstractRange::unknown()
    );
}

#[test]
fn binary_range_mod_bounds_nonnegative_symbolic_extent_divisor() {
    let shape = KernelRangeExpr::Shape(IndexId(0));
    let lhs = interval(0, 100);
    let rhs = AbstractRange(Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(0),
        maximum: shape.clone(),
    }));
    let out = binary_range(HirBinOp::Mod, lhs, rhs);
    assert_eq!(
        out,
        AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: subtract(shape, KernelRangeExpr::Constant(1)),
        }))
    );
}

#[test]
fn refine_interval_narrows_and_rejects_empty_intervals() {
    let cur = KernelValueRange {
        minimum: KernelRangeExpr::Constant(0),
        maximum: KernelRangeExpr::Constant(100),
    };
    let bound = KernelValueRange {
        minimum: KernelRangeExpr::Constant(10),
        maximum: KernelRangeExpr::Constant(20),
    };
    assert_eq!(
        refine_interval(HirBinOp::Lt, cur.clone(), &bound, true),
        Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: KernelRangeExpr::Constant(19),
        })
    );
    assert_eq!(
        refine_interval(HirBinOp::Gt, cur.clone(), &bound, true),
        Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(11),
            maximum: KernelRangeExpr::Constant(100),
        })
    );
    // Contradictory equality returns None rather than an inverted interval.
    let disjoint = KernelValueRange {
        minimum: KernelRangeExpr::Constant(200),
        maximum: KernelRangeExpr::Constant(200),
    };
    assert_eq!(refine_interval(HirBinOp::Eq, cur, &disjoint, true), None);
}

#[test]
fn merge_loop_ranges_preserves_invariant_and_widens_mutated() {
    let mut before = FxHashMap::default();
    before.insert(DefId(1), interval(0, 5));
    before.insert(DefId(2), interval(0, 5));
    before.insert(DefId(3), interval(0, 5));

    let mut after = FxHashMap::default();
    after.insert(DefId(1), interval(0, 5));
    after.insert(DefId(2), interval(0, 10));
    after.insert(DefId(3), interval(0, 5));

    let mut mutated = FxHashSet::default();
    mutated.insert(DefId(2));
    mutated.insert(DefId(3));

    let merged = merge_loop_ranges(before, &after, &mutated);
    assert_eq!(merged.get(&DefId(1)), Some(&interval(0, 5)));
    assert_eq!(merged.get(&DefId(2)), Some(&AbstractRange::unknown()));
    assert_eq!(merged.get(&DefId(3)), Some(&interval(0, 5)));
}

#[test]
fn d64_constant_helpers_scale_normalize_and_detect_overflow() {
    assert_eq!(decimal_constant(3), D64Constant::Value(300_000_000, 8));
    assert_eq!(decimal_constant(i128::MAX), D64Constant::Overflow);
    assert_eq!(scale_d64_constant(42, 8, 10), Some(4200));
    assert_eq!(scale_d64_constant(42, 10, 8), None);
    assert_eq!(
        normalize_d64_constant(123_000, 11),
        D64Constant::Value(123, 8)
    );
    assert_eq!(
        normalize_d64_constant(123_000, 9),
        D64Constant::Value(12_300, 8)
    );
}

#[test]
fn division_widens_symbolic_divisor_endpoints_soundly() {
    let bounded = minimum(
        KernelRangeExpr::Shape(IndexId(0)),
        KernelRangeExpr::Constant(3),
    );
    let positive = AbstractRange(Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(1),
        maximum: bounded.clone(),
    }));
    assert_eq!(
        binary_range(HirBinOp::Div, interval(-7, 7), positive),
        interval(-7, 7)
    );
    let negative = AbstractRange(Some(KernelValueRange {
        minimum: negate(bounded.clone()),
        maximum: KernelRangeExpr::Constant(-1),
    }));
    assert_eq!(
        binary_range(HirBinOp::Div, interval(-7, 7), negative),
        interval(-7, 7)
    );
    let maybe_zero = AbstractRange(Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(0),
        maximum: bounded,
    }));
    assert_eq!(
        binary_range(HirBinOp::Div, interval(-7, 7), maybe_zero),
        AbstractRange::unknown()
    );
    let unbounded = AbstractRange(Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(1),
        maximum: KernelRangeExpr::Shape(IndexId(0)),
    }));
    assert_eq!(
        binary_range(HirBinOp::Div, interval(-7, 7), unbounded),
        AbstractRange::unknown()
    );
}
