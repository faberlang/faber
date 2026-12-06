//! Symbolic interval arithmetic, decimal-constant scaling, flow joins, and
//! bound refinement for `kernel_requirements`.
//!
//! Pure abstract-interpretation primitives: no HIR mutation, no diagnostic
//! construction, and no target-policy decisions.

use super::report::{KernelRangeExpr, KernelValueRange};
use super::types::type_range;
use crate::{TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_types::IndexId;

/// The smallest value in the portable device envelope: the `i32` minimum.
/// Address and launch proofs use this envelope independently of wide values.
pub(super) const DEVICE_INTEGER_MIN: i128 = -2_147_483_648;
/// The largest value in the portable envelope: the `u32` maximum. Signed
/// coordinate contexts cap it further at `i32::MAX`.
pub(super) const DEVICE_INTEGER_MAX: i128 = 4_294_967_295;
/// The host's 64-bit integer intermediate range, the union of the `i64` and
/// `u64` value ranges: every exact integer intermediate must lie in it, on
/// every target.
pub(super) const WIDE_INTEGER_MIN: i128 = -9_223_372_036_854_775_808;
pub(super) const WIDE_INTEGER_MAX: i128 = 18_446_744_073_709_551_615;
/// Scale of a stored `d64`: an `i64` mantissa at 10⁻⁸.
pub(super) const D64_STORE_SCALE: u32 = 8;

/// A `d64` constant as a scaled integer mantissa plus its decimal scale, or
/// the marker for an operation that provably overflows the carrier. Built
/// only from constants, by `constant_d64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum D64Constant {
    /// The value is `mantissa / 10^scale`. Multiplication can retain a scale
    /// above `D64_STORE_SCALE` when no trailing zeros can be removed.
    Value(i128, u32),
    /// A constant operation provably exceeds the 128-bit carrier, so check
    /// time reports it instead of leaving the trap to the device.
    Overflow,
}

/// One abstract integer interval. `None` is *no known range*: the value may
/// be anything, including values beyond every carrier. It is the
/// conservative start for untyped and foreign expressions and the result of
/// joins the analysis cannot express — not an error, and not merely
/// "not computed yet".
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct AbstractRange(pub(super) Option<KernelValueRange>);

impl AbstractRange {
    /// No known bounds.
    pub(super) fn unknown() -> Self {
        Self(None)
    }

    /// The single exact value `value`.
    pub(super) fn exact(value: i128) -> Self {
        Self(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(value),
            maximum: KernelRangeExpr::Constant(value),
        }))
    }

    /// The declared type's constant range, or unknown for a non-integer
    /// type.
    pub(super) fn from_type(ty: TypeId, types: &TypeTable) -> Self {
        type_range(ty, types).map_or_else(Self::unknown, |range| Self(Some(range)))
    }
}

/// Scale a whole-number constant into the stored `d64` form (a mantissa at
/// 10⁻⁸); `Overflow` when the scaled mantissa leaves `i128`.
pub(super) fn decimal_constant(value: i128) -> D64Constant {
    value
        .checked_mul(10i128.pow(D64_STORE_SCALE))
        .map_or(D64Constant::Overflow, |value| {
            D64Constant::Value(value, D64_STORE_SCALE)
        })
}

/// Re-scale a mantissa to a finer (larger) scale; `None` on `i128` overflow.
pub(super) fn scale_d64_constant(value: i128, from: u32, to: u32) -> Option<i128> {
    value.checked_mul(10i128.checked_pow(to.checked_sub(from)?)?)
}

/// Strip trailing zeros from a mantissa held at a finer scale than the
/// store's, so a value carried deeper than 10⁻⁸ is not mistaken for carrier
/// overflow.
pub(super) fn normalize_d64_constant(mut value: i128, mut scale: u32) -> D64Constant {
    while scale > D64_STORE_SCALE && value % 10 == 0 {
        value /= 10;
        scale -= 1;
    }
    D64Constant::Value(value, scale)
}

/// Whether an abstract interval is proven to fit a constant integer slot.
pub(super) fn proven_fits(value: &KernelValueRange, slot: &KernelValueRange) -> bool {
    let (Some(slot_min), Some(slot_max)) = (constant(&slot.minimum), constant(&slot.maximum))
    else {
        return false;
    };
    let minimum = symbolic_bounds(&value.minimum);
    let maximum = symbolic_bounds(&value.maximum);
    minimum.minimum.is_some_and(|minimum| minimum >= slot_min)
        && maximum.maximum.is_some_and(|maximum| maximum <= slot_max)
}

/// Interval transfer for unary operators: `-` flips the interval, `~x` is
/// `-x - 1` (pure math, no width-dependent form), and `!` yields a bool with
/// no integer range.
pub(super) fn unary_range(op: HirUnOp, value: AbstractRange) -> AbstractRange {
    let Some(value) = value.0 else {
        return AbstractRange::unknown();
    };
    match op {
        HirUnOp::Neg => AbstractRange(Some(KernelValueRange {
            minimum: negate(value.maximum),
            maximum: negate(value.minimum),
        })),
        HirUnOp::BitNot => AbstractRange(Some(KernelValueRange {
            minimum: subtract(negate(value.maximum), KernelRangeExpr::Constant(1)),
            maximum: subtract(negate(value.minimum), KernelRangeExpr::Constant(1)),
        })),
        HirUnOp::Not => AbstractRange::unknown(),
    }
}

/// Interval transfer for the modeled binary operators; unhandled forms or
/// missing input bounds return unknown. Division needs bounded divisor endpoints
/// excluding zero; ordinary remainder needs constant divisor endpoints excluding
/// zero. A symbolic nonnegative extent divisor also bounds remainder, with the
/// zero guard checked separately.
/// Shifts require a singleton constant count in `0..127`. Bitwise AND uses a
/// nonnegative constant upper endpoint for the right operand; OR/XOR reuse
/// the interval when the two abstract intervals compare equal, and otherwise
/// bound a nonnegative hull by the wider operand's bit length.
pub(super) fn binary_range(op: HirBinOp, lhs: AbstractRange, rhs: AbstractRange) -> AbstractRange {
    let (Some(lhs), Some(rhs)) = (lhs.0, rhs.0) else {
        return AbstractRange::unknown();
    };
    let result = match op {
        HirBinOp::Add => Some(KernelValueRange {
            minimum: add(lhs.minimum, rhs.minimum),
            maximum: add(lhs.maximum, rhs.maximum),
        }),
        HirBinOp::Sub => Some(KernelValueRange {
            minimum: subtract(lhs.minimum, rhs.maximum),
            maximum: subtract(lhs.maximum, rhs.minimum),
        }),
        HirBinOp::Mul => Some(binary_mul_range(lhs, rhs)),
        // `/` and `⇒` share the floor-division shape: a right shift by a
        // constant n is division by 2ⁿ.
        HirBinOp::Div => binary_div_range(lhs, &rhs),
        HirBinOp::Shr => binary_shr_range(lhs, &rhs),
        HirBinOp::Mod => binary_mod_range(&lhs, rhs),
        // `⇐` by a constant n is multiplication by 2ⁿ; any other count is
        // unmodelled.
        HirBinOp::Shl => binary_shl_range(lhs, &rhs),
        // `x ∧ mask` with a non-negative constant mask lies in [0, mask].
        HirBinOp::BitAnd => binary_bitand_range(&rhs),
        // This test compares intervals, not the identity of the operands;
        // no correlation between distinct source values is retained here.
        HirBinOp::BitOr | HirBinOp::BitXor if lhs == rhs => Some(lhs),
        HirBinOp::BitOr | HirBinOp::BitXor => binary_bit_hull_range(&lhs, &rhs),
        _ => None,
    };
    AbstractRange(result)
}

fn binary_mul_range(lhs: KernelValueRange, rhs: KernelValueRange) -> KernelValueRange {
    // The product's endpoints lie among the four corner products.
    let values = [
        multiply(lhs.minimum.clone(), rhs.minimum.clone()),
        multiply(lhs.minimum, rhs.maximum.clone()),
        multiply(lhs.maximum.clone(), rhs.minimum),
        multiply(lhs.maximum, rhs.maximum),
    ];
    let [first, rest @ ..] = &values;
    KernelValueRange {
        minimum: rest.iter().cloned().fold(first.clone(), minimum),
        maximum: rest.iter().cloned().fold(first.clone(), maximum),
    }
}

fn constant_shift_factor(rhs: &KernelValueRange) -> Option<KernelRangeExpr> {
    let shift = constant(&rhs.minimum).filter(|shift| *shift >= 0 && *shift < 127)?;
    if constant(&rhs.maximum) != Some(shift) {
        return None;
    }
    let shift = u32::try_from(shift).ok()?;
    Some(KernelRangeExpr::Constant(1_i128 << shift))
}

/// Fold four floor-division endpoint quotients over same-sign divisor endpoints.
pub(super) fn fold_quotient_endpoints(
    lhs: KernelValueRange,
    divisor_lo: KernelRangeExpr,
    divisor_hi: KernelRangeExpr,
) -> Option<KernelValueRange> {
    let values = [
        floor_divide(lhs.minimum.clone(), divisor_lo.clone()),
        floor_divide(lhs.minimum, divisor_hi.clone()),
        floor_divide(lhs.maximum.clone(), divisor_lo),
        floor_divide(lhs.maximum, divisor_hi),
    ];
    let values = values.into_iter().collect::<Option<Vec<_>>>()?;
    let mut values = values.into_iter();
    let first = values.next()?;
    let (minimum_value, maximum_value) = values.fold((first.clone(), first), |(lo, hi), value| {
        (minimum(lo, value.clone()), maximum(hi, value))
    });
    Some(KernelValueRange {
        minimum: minimum_value,
        maximum: maximum_value,
    })
}

fn binary_div_range(lhs: KernelValueRange, rhs: &KernelValueRange) -> Option<KernelValueRange> {
    // A symbolic endpoint can be widened to its concrete outer bound.
    // This preserves soundness and lets the quotient use constant divisors.
    let divisor_min = symbolic_bounds(&rhs.minimum).minimum?;
    let divisor_max = symbolic_bounds(&rhs.maximum).maximum?;
    if divisor_min <= 0 && divisor_max >= 0 {
        return None;
    }
    // Both divisor endpoints share a sign (checked above), so the four
    // endpoint quotients bound the floor-division result.
    fold_quotient_endpoints(
        lhs,
        KernelRangeExpr::Constant(divisor_min),
        KernelRangeExpr::Constant(divisor_max),
    )
}

fn binary_shr_range(lhs: KernelValueRange, rhs: &KernelValueRange) -> Option<KernelValueRange> {
    let factor = constant_shift_factor(rhs)?;
    fold_quotient_endpoints(lhs, factor.clone(), factor)
}

fn binary_mod_range(lhs: &KernelValueRange, rhs: KernelValueRange) -> Option<KernelValueRange> {
    // A non-negative numerator over a symbolic extent divisor (a captured
    // `size` binding, a tensor axis) is bounded by the extent: a floored
    // remainder by `d > 0` lies in `[0, d - 1]`. A zero divisor is a separate
    // failure; it never yields a value.
    if (constant(&rhs.minimum).is_none() || constant(&rhs.maximum).is_none())
        && symbolic_bounds(&lhs.minimum)
            .minimum
            .is_some_and(|m| m >= 0)
        && symbolic_bounds(&rhs.minimum)
            .minimum
            .is_some_and(|m| m >= 0)
        && contains_shape(&rhs)
    {
        return Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: subtract(rhs.maximum, KernelRangeExpr::Constant(1)),
        });
    }
    let divisor_min = constant(&rhs.minimum)?;
    let divisor_max = constant(&rhs.maximum)?;
    if divisor_min <= 0 && divisor_max >= 0 {
        return None;
    }
    let bound = divisor_min
        .checked_abs()
        .zip(divisor_max.checked_abs())
        .map(|(lo, hi)| lo.max(hi).saturating_sub(1))?;
    if divisor_min > 0 {
        Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: KernelRangeExpr::Constant(bound),
        })
    } else {
        Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(-bound),
            maximum: KernelRangeExpr::Constant(0),
        })
    }
}

fn binary_shl_range(lhs: KernelValueRange, rhs: &KernelValueRange) -> Option<KernelValueRange> {
    let factor = constant_shift_factor(rhs)?;
    let values = [
        multiply(lhs.minimum, factor.clone()),
        multiply(lhs.maximum, factor),
    ];
    let [first, rest @ ..] = &values;
    Some(KernelValueRange {
        minimum: rest.iter().cloned().fold(first.clone(), minimum),
        maximum: rest.iter().cloned().fold(first.clone(), maximum),
    })
}

/// `x ∨ y` and `x ⊻ y` over nonnegative intervals lie in `[0, 2ⁿ - 1]`,
/// where `n` is the larger operand's bit length: neither operator sets a bit
/// above the highest one either operand holds. A negative or symbolic
/// endpoint keeps the result unknown.
fn binary_bit_hull_range(
    lhs: &KernelValueRange,
    rhs: &KernelValueRange,
) -> Option<KernelValueRange> {
    if !symbolic_bounds(&lhs.minimum)
        .minimum
        .is_some_and(|minimum| minimum >= 0)
        || !symbolic_bounds(&rhs.minimum)
            .minimum
            .is_some_and(|minimum| minimum >= 0)
    {
        return None;
    }
    let highest = u128::try_from(constant(&lhs.maximum)?.max(constant(&rhs.maximum)?)).ok()?;
    let bits = 128 - highest.leading_zeros();
    let maximum = i128::try_from((1u128 << bits) - 1).ok()?;
    Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(0),
        maximum: KernelRangeExpr::Constant(maximum),
    })
}

fn binary_bitand_range(rhs: &KernelValueRange) -> Option<KernelValueRange> {
    let mask = constant(&rhs.maximum).filter(|mask| *mask >= 0)?;
    Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(0),
        maximum: KernelRangeExpr::Constant(mask),
    })
}

/// Smart-constructor arithmetic for range expressions: fold constants with
/// checked operations and drop identity elements. Equal values therefore
/// stay structurally equal, which the report's dedup and equality
/// comparisons rely on, and a constant that overflows `i128` stays symbolic
/// instead of silently wrapping into a wrong bound.
pub(super) fn add(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    if let (Some(lhs), Some(rhs)) = (constant(&lhs), constant(&rhs))
        && let Some(value) = lhs.checked_add(rhs)
    {
        return KernelRangeExpr::Constant(value);
    }
    match (lhs, rhs) {
        (value, KernelRangeExpr::Constant(0)) | (KernelRangeExpr::Constant(0), value) => value,
        (lhs, rhs) => KernelRangeExpr::Add(Box::new(lhs), Box::new(rhs)),
    }
}

/// Subtraction with constant folding and a dropped zero subtrahend.
pub(super) fn subtract(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    if let (Some(lhs), Some(rhs)) = (constant(&lhs), constant(&rhs))
        && let Some(value) = lhs.checked_sub(rhs)
    {
        return KernelRangeExpr::Constant(value);
    }
    match (lhs, rhs) {
        (value, KernelRangeExpr::Constant(0)) => value,
        (lhs, rhs) => KernelRangeExpr::Subtract(Box::new(lhs), Box::new(rhs)),
    }
}

/// Negation as `0 - value`, folded for constants.
pub(super) fn negate(value: KernelRangeExpr) -> KernelRangeExpr {
    match constant(&value).and_then(i128::checked_neg) {
        Some(value) => KernelRangeExpr::Constant(value),
        None => subtract(KernelRangeExpr::Constant(0), value),
    }
}

/// Multiplication with constant folding and dropped zero/one factors.
pub(super) fn multiply(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    if let (Some(lhs), Some(rhs)) = (constant(&lhs), constant(&rhs))
        && let Some(value) = lhs.checked_mul(rhs)
    {
        return KernelRangeExpr::Constant(value);
    }
    match (&lhs, &rhs) {
        (_, KernelRangeExpr::Constant(0)) | (KernelRangeExpr::Constant(0), _) => {
            KernelRangeExpr::Constant(0)
        }
        (_, KernelRangeExpr::Constant(1)) => lhs,
        (KernelRangeExpr::Constant(1), _) => rhs,
        _ => KernelRangeExpr::Multiply(Box::new(lhs), Box::new(rhs)),
    }
}

/// Division constructor: two constant operands fold with floor semantics,
/// yielding `None` for division by zero or quotient overflow. Otherwise the
/// expression stays symbolic; callers must establish divisor legality before
/// using it as a bound.
pub(super) fn floor_divide(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> Option<KernelRangeExpr> {
    if let (Some(lhs), Some(rhs)) = (constant(&lhs), constant(&rhs)) {
        return checked_floor_quotient(lhs, rhs).map(KernelRangeExpr::Constant);
    }
    Some(KernelRangeExpr::FloorDivide(Box::new(lhs), Box::new(rhs)))
}

/// Faber integer division floors toward −∞; `None` on a zero divisor or an
/// `i128` overflow (`i128::MIN / -1`).
pub(super) fn checked_floor_quotient(lhs: i128, rhs: i128) -> Option<i128> {
    let quotient = lhs.checked_div(rhs)?;
    let remainder = lhs.checked_rem(rhs)?;
    if remainder != 0 && (lhs < 0) != (rhs < 0) {
        quotient.checked_sub(1)
    } else {
        Some(quotient)
    }
}

/// The smaller of two endpoints; equal operands collapse to keep ranges
/// canonical.
pub(super) fn minimum(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    match (constant(&lhs), constant(&rhs)) {
        (Some(lhs), Some(rhs)) => KernelRangeExpr::Constant(lhs.min(rhs)),
        _ if lhs == rhs => lhs,
        _ => KernelRangeExpr::Minimum(Box::new(lhs), Box::new(rhs)),
    }
}

/// The larger of two endpoints; equal operands collapse to keep ranges
/// canonical.
pub(super) fn maximum(lhs: KernelRangeExpr, rhs: KernelRangeExpr) -> KernelRangeExpr {
    match (constant(&lhs), constant(&rhs)) {
        (Some(lhs), Some(rhs)) => KernelRangeExpr::Constant(lhs.max(rhs)),
        _ if lhs == rhs => lhs,
        _ => KernelRangeExpr::Maximum(Box::new(lhs), Box::new(rhs)),
    }
}

/// The exact value of a fully constant endpoint; `None` on any symbolic
/// term or an `i128` overflow during folding.
pub(super) fn constant(expr: &KernelRangeExpr) -> Option<i128> {
    match expr {
        KernelRangeExpr::Constant(value) => Some(*value),
        KernelRangeExpr::Shape(_) | KernelRangeExpr::Parameter(_) => None,
        KernelRangeExpr::Add(lhs, rhs) => constant(lhs)?.checked_add(constant(rhs)?),
        KernelRangeExpr::Subtract(lhs, rhs) => constant(lhs)?.checked_sub(constant(rhs)?),
        KernelRangeExpr::Multiply(lhs, rhs) => constant(lhs)?.checked_mul(constant(rhs)?),
        KernelRangeExpr::FloorDivide(lhs, rhs) => {
            checked_floor_quotient(constant(lhs)?, constant(rhs)?)
        }
        KernelRangeExpr::Minimum(lhs, rhs) => Some(constant(lhs)?.min(constant(rhs)?)),
        KernelRangeExpr::Maximum(lhs, rhs) => Some(constant(lhs)?.max(constant(rhs)?)),
    }
}

/// Whether either endpoint mentions a symbolic term — an axis extent or a
/// kernel parameter. Only such a range can be bounded at launch time, which
/// is what turns a refusal into an extent condition.
pub(super) fn contains_shape(range: &KernelValueRange) -> bool {
    fn visit(expr: &KernelRangeExpr) -> bool {
        match expr {
            KernelRangeExpr::Shape(_) | KernelRangeExpr::Parameter(_) => true,
            KernelRangeExpr::Constant(_) => false,
            KernelRangeExpr::Add(lhs, rhs)
            | KernelRangeExpr::Subtract(lhs, rhs)
            | KernelRangeExpr::Multiply(lhs, rhs)
            | KernelRangeExpr::FloorDivide(lhs, rhs)
            | KernelRangeExpr::Minimum(lhs, rhs)
            | KernelRangeExpr::Maximum(lhs, rhs) => visit(lhs) || visit(rhs),
        }
    }
    visit(&range.minimum) || visit(&range.maximum)
}

pub(super) fn expr_contains_shape(expr: &KernelRangeExpr, target: IndexId) -> bool {
    match expr {
        KernelRangeExpr::Shape(id) => *id == target,
        KernelRangeExpr::Constant(_) | KernelRangeExpr::Parameter(_) => false,
        KernelRangeExpr::Add(l, r)
        | KernelRangeExpr::Subtract(l, r)
        | KernelRangeExpr::Multiply(l, r)
        | KernelRangeExpr::FloorDivide(l, r)
        | KernelRangeExpr::Minimum(l, r)
        | KernelRangeExpr::Maximum(l, r) => {
            expr_contains_shape(l, target) || expr_contains_shape(r, target)
        }
    }
}

pub(super) fn extract_shape(expr: &KernelRangeExpr) -> Option<IndexId> {
    match expr {
        KernelRangeExpr::Shape(dim) => Some(*dim),
        KernelRangeExpr::Minimum(lhs, rhs) => extract_shape(lhs).or_else(|| extract_shape(rhs)),
        _ => None,
    }
}

/// Join at a control-flow merge: the convex hull of both sides. A binding
/// that exists only on one side keeps that side's range (it was defined
/// inside the branch); a binding whose range is unknown on either side
/// becomes unknown.
pub(super) fn merge_ranges(
    before: &FxHashMap<DefId, AbstractRange>,
    after: FxHashMap<DefId, AbstractRange>,
) -> FxHashMap<DefId, AbstractRange> {
    let mut merged = before.clone();
    for (def_id, next) in after {
        let Some(previous) = before.get(&def_id).cloned() else {
            merged.insert(def_id, next);
            continue;
        };
        let (Some(previous), Some(next)) = (previous.0, next.0) else {
            merged.insert(def_id, AbstractRange::unknown());
            continue;
        };
        merged.insert(
            def_id,
            AbstractRange(Some(KernelValueRange {
                minimum: minimum(previous.minimum, next.minimum),
                maximum: maximum(previous.maximum, next.maximum),
            })),
        );
    }
    merged
}

/// The hull of several ranges; an empty slice or any unknown input makes
/// the result unknown. This does not represent an unreachable/empty interval.
pub(super) fn merge_abstract_ranges(ranges: &[AbstractRange]) -> AbstractRange {
    let Some(mut ranges) = ranges
        .iter()
        .map(|range| range.0.clone())
        .collect::<Option<Vec<_>>>()
    else {
        return AbstractRange::unknown();
    };
    let Some(mut merged) = ranges.pop() else {
        return AbstractRange::unknown();
    };
    for range in ranges {
        merged.minimum = minimum(merged.minimum, range.minimum);
        merged.maximum = maximum(merged.maximum, range.maximum);
    }
    AbstractRange(Some(merged))
}

/// Collect every local/parameter binding directly mutated inside a loop
/// condition or body (assignments, conversion-assignments, `↑`/`↓`, and
/// `mut` call arguments).
pub(super) fn mutated_bindings_in_loop(
    cond: Option<&HirExpression>,
    body: &HirBlock,
) -> FxHashSet<DefId> {
    struct MutatedCollector {
        defs: FxHashSet<DefId>,
    }

    impl MutatedCollector {
        fn record_target(&mut self, target: &HirExpression) {
            let mut expr = target;
            while let HirExpressionKind::NonNull(inner, _) = &expr.kind {
                expr = inner;
            }
            if let HirExpressionKind::Path(def_id) = expr.kind {
                self.defs.insert(def_id);
            }
        }
    }

    impl HirVisitor for MutatedCollector {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
                self.record_target(&inc_dec.target);
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. } => {
                    self.record_target(target);
                }
                HirExpressionKind::Call(_, _, args, _)
                | HirExpressionKind::MethodCall(_, _, _, args, _) => {
                    for arg in args {
                        if arg.marker == Some(HirArgMarker::Mut) {
                            self.record_target(&arg.expr);
                        }
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = MutatedCollector {
        defs: FxHashSet::default(),
    };
    if let Some(cond) = cond {
        collector.visit_expr(cond);
    }
    collector.visit_block(body);
    collector.defs
}

/// A loop may execute any number of times. Preserve incoming facts for any
/// binding not mutated by the loop, and keep mutated bindings only when the
/// body leaves them unchanged; one-iteration propagation is not a proof for a
/// backedge.
pub(super) fn merge_loop_ranges(
    before: FxHashMap<DefId, AbstractRange>,
    after: &FxHashMap<DefId, AbstractRange>,
    mutated: &FxHashSet<DefId>,
) -> FxHashMap<DefId, AbstractRange> {
    before
        .into_iter()
        .map(|(def_id, original)| {
            let merged = if !mutated.contains(&def_id) || after.get(&def_id) == Some(&original) {
                original
            } else {
                AbstractRange::unknown()
            };
            (def_id, merged)
        })
        .collect()
}

/// Concrete bounds for one symbolic endpoint. `None` means that side has
/// no known bound, not zero. Arithmetic normally propagates missing bounds;
/// the asymmetric `min`/`max` rules can retain a bound from just one operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SymbolicBounds {
    /// Least value the endpoint can take, if bounded.
    pub(super) minimum: Option<i128>,
    /// Greatest value the endpoint can take, if bounded.
    pub(super) maximum: Option<i128>,
}

/// Sound concrete bounds for one endpoint. Constants fold first; an axis
/// extent is `[0, ∞)`; arithmetic combines endpoint bounds with checked
/// operations, where an overflow is a missing bound and never a wrong one; a
/// product needs a constant factor or all four corner products known;
/// `min`/`max` combine with the asymmetric lattice rules below; division
/// needs a constant non-zero divisor.
pub(super) fn symbolic_bounds(expr: &KernelRangeExpr) -> SymbolicBounds {
    if let Some(value) = constant(expr) {
        return SymbolicBounds {
            minimum: Some(value),
            maximum: Some(value),
        };
    }
    match expr {
        KernelRangeExpr::Constant(value) => SymbolicBounds {
            minimum: Some(*value),
            maximum: Some(*value),
        },
        KernelRangeExpr::Shape(_) => SymbolicBounds {
            minimum: Some(0),
            maximum: None,
        },
        KernelRangeExpr::Parameter(_) => SymbolicBounds {
            minimum: None,
            maximum: None,
        },
        KernelRangeExpr::Add(lhs, rhs) => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            SymbolicBounds {
                minimum: checked_binary(lhs.minimum, rhs.minimum, i128::checked_add),
                maximum: checked_binary(lhs.maximum, rhs.maximum, i128::checked_add),
            }
        }
        KernelRangeExpr::Subtract(lhs, rhs) => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            SymbolicBounds {
                minimum: checked_binary(lhs.minimum, rhs.maximum, i128::checked_sub),
                maximum: checked_binary(lhs.maximum, rhs.minimum, i128::checked_sub),
            }
        }
        KernelRangeExpr::Multiply(lhs, rhs) => symbolic_multiply_bounds(lhs, rhs),
        KernelRangeExpr::FloorDivide(lhs, rhs) => symbolic_floor_divide_bounds(lhs, rhs),
        KernelRangeExpr::Minimum(lhs, rhs) => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            SymbolicBounds {
                minimum: checked_min_lower(lhs.minimum, rhs.minimum),
                maximum: checked_min_upper(lhs.maximum, rhs.maximum),
            }
        }
        KernelRangeExpr::Maximum(lhs, rhs) => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            SymbolicBounds {
                minimum: checked_max_lower(lhs.minimum, rhs.minimum),
                maximum: checked_max_upper(lhs.maximum, rhs.maximum),
            }
        }
    }
}

fn symbolic_multiply_bounds(lhs: &KernelRangeExpr, rhs: &KernelRangeExpr) -> SymbolicBounds {
    match (constant(lhs), constant(rhs)) {
        (Some(value), None) => scale_bounds(symbolic_bounds(rhs), value),
        (None, Some(value)) => scale_bounds(symbolic_bounds(lhs), value),
        _ => {
            let lhs = symbolic_bounds(lhs);
            let rhs = symbolic_bounds(rhs);
            let values = [
                checked_binary(lhs.minimum, rhs.minimum, i128::checked_mul),
                checked_binary(lhs.minimum, rhs.maximum, i128::checked_mul),
                checked_binary(lhs.maximum, rhs.minimum, i128::checked_mul),
                checked_binary(lhs.maximum, rhs.maximum, i128::checked_mul),
            ];
            let known: Vec<i128> = values.into_iter().flatten().collect();
            if known.len() == 4 {
                bounds_of_values(&known)
            } else {
                SymbolicBounds {
                    minimum: None,
                    maximum: None,
                }
            }
        }
    }
}

fn symbolic_floor_divide_bounds(lhs: &KernelRangeExpr, rhs: &KernelRangeExpr) -> SymbolicBounds {
    let Some(divisor) = constant(rhs).filter(|divisor| *divisor != 0) else {
        return SymbolicBounds {
            minimum: None,
            maximum: None,
        };
    };
    let numerator = symbolic_bounds(lhs);
    if divisor > 0 {
        SymbolicBounds {
            minimum: numerator
                .minimum
                .and_then(|value| checked_floor_quotient(value, divisor)),
            maximum: numerator
                .maximum
                .and_then(|value| checked_floor_quotient(value, divisor)),
        }
    } else {
        SymbolicBounds {
            minimum: numerator
                .maximum
                .and_then(|value| checked_floor_quotient(value, divisor)),
            maximum: numerator
                .minimum
                .and_then(|value| checked_floor_quotient(value, divisor)),
        }
    }
}

/// Apply `operation` when both bounds exist, propagating a missing one.
fn checked_binary(
    lhs: Option<i128>,
    rhs: Option<i128>,
    operation: fn(i128, i128) -> Option<i128>,
) -> Option<i128> {
    operation(lhs?, rhs?)
}

/// Scale bounds by a constant factor, swapping the endpoints for a negative
/// factor.
fn scale_bounds(bounds: SymbolicBounds, scale: i128) -> SymbolicBounds {
    if scale >= 0 {
        SymbolicBounds {
            minimum: bounds.minimum.and_then(|value| value.checked_mul(scale)),
            maximum: bounds.maximum.and_then(|value| value.checked_mul(scale)),
        }
    } else {
        SymbolicBounds {
            minimum: bounds.maximum.and_then(|value| value.checked_mul(scale)),
            maximum: bounds.minimum.and_then(|value| value.checked_mul(scale)),
        }
    }
}

/// Tightest bounds over a nonempty slice of known corner values. The caller
/// supplies four products; an empty slice would retain the initial inverted
/// sentinel `[i128::MAX, i128::MIN]`, not an unknown range.
fn bounds_of_values(values: &[i128]) -> SymbolicBounds {
    let (minimum, maximum) = values
        .iter()
        .copied()
        .fold((i128::MAX, i128::MIN), |(minimum, maximum), value| {
            (minimum.min(value), maximum.max(value))
        });
    SymbolicBounds {
        minimum: Some(minimum),
        maximum: Some(maximum),
    }
}

/// `min`'s lower bound needs both lower bounds.
fn checked_min_lower(lhs: Option<i128>, rhs: Option<i128>) -> Option<i128> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.min(rhs)),
        _ => None,
    }
}

/// `min`'s upper bound is known when either upper bound is: the smaller of
/// the two is at most that one.
fn checked_min_upper(lhs: Option<i128>, rhs: Option<i128>) -> Option<i128> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.min(rhs)),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

/// `max`'s lower bound is known when either lower bound is.
fn checked_max_lower(lhs: Option<i128>, rhs: Option<i128>) -> Option<i128> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.max(rhs)),
        (Some(lhs), None) | (None, Some(lhs)) => Some(lhs),
        (None, None) => None,
    }
}

/// `max`'s upper bound needs both upper bounds.
fn checked_max_upper(lhs: Option<i128>, rhs: Option<i128>) -> Option<i128> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs.max(rhs)),
        _ => None,
    }
}

/// Whether a symbolic range could still fit `[slot_min, slot_max]`: no
/// known lower bound sits above the slot's top, and no known upper bound
/// sits below its floor. The store check uses this to choose between a
/// launch condition and a certain refusal.
pub(super) fn could_fit_between(
    minimum: SymbolicBounds,
    maximum: SymbolicBounds,
    slot_min: i128,
    slot_max: i128,
) -> bool {
    minimum.minimum.is_none_or(|minimum| minimum <= slot_max)
        && maximum.maximum.is_none_or(|maximum| maximum >= slot_min)
}

/// Whether a range is proven entirely positive or entirely negative, so it
/// cannot be a zero divisor.
pub(super) fn excludes_zero(range: &AbstractRange) -> bool {
    let Some(range) = &range.0 else {
        return false;
    };
    let minimum = symbolic_bounds(&range.minimum);
    let maximum = symbolic_bounds(&range.maximum);
    minimum.minimum.is_some_and(|minimum| minimum > 0)
        || maximum.maximum.is_some_and(|maximum| maximum < 0)
}

/// Whether a range's minimum is at least zero (a legal shift count).
pub(super) fn proves_nonnegative(range: &AbstractRange) -> bool {
    range
        .0
        .as_ref()
        .and_then(|range| symbolic_bounds(&range.minimum).minimum)
        .is_some_and(|minimum| minimum >= 0)
}

/// Mirror a comparison so the path variable sits on the left.
pub(super) fn reverse_comparison(op: HirBinOp) -> HirBinOp {
    match op {
        HirBinOp::Lt => HirBinOp::Gt,
        HirBinOp::Gt => HirBinOp::Lt,
        HirBinOp::LtEq => HirBinOp::GtEq,
        HirBinOp::GtEq => HirBinOp::LtEq,
        other => other,
    }
}

/// Narrow `current` by `var <op> bound` under `truth` (`≺`, `≼`, and their
/// negations), using the appropriate endpoint of `bound`'s interval. `None`
/// means that the operator is not an ordering comparison.
pub(super) fn refine_interval(
    op: HirBinOp,
    current: KernelValueRange,
    bound: &KernelValueRange,
    truth: bool,
) -> Option<KernelValueRange> {
    let range = match (op, truth) {
        (HirBinOp::Lt, true) | (HirBinOp::GtEq, false) => KernelValueRange {
            minimum: current.minimum,
            maximum: minimum(
                current.maximum,
                subtract(bound.maximum.clone(), KernelRangeExpr::Constant(1)),
            ),
        },
        (HirBinOp::Lt, false) | (HirBinOp::GtEq, true) => KernelValueRange {
            minimum: maximum(current.minimum, bound.minimum.clone()),
            maximum: current.maximum,
        },
        (HirBinOp::LtEq, true) | (HirBinOp::Gt, false) => KernelValueRange {
            minimum: current.minimum,
            maximum: minimum(current.maximum, bound.maximum.clone()),
        },
        (HirBinOp::LtEq, false) | (HirBinOp::Gt, true) => KernelValueRange {
            minimum: maximum(
                current.minimum,
                add(bound.minimum.clone(), KernelRangeExpr::Constant(1)),
            ),
            maximum: current.maximum,
        },
        (HirBinOp::Eq | HirBinOp::StrictEq, true)
        | (HirBinOp::NotEq | HirBinOp::StrictNotEq, false) => KernelValueRange {
            minimum: maximum(current.minimum, bound.minimum.clone()),
            maximum: minimum(current.maximum, bound.maximum.clone()),
        },
        _ => return None,
    };
    if constant(&range.minimum)
        .zip(constant(&range.maximum))
        .is_some_and(|(min, max)| min > max)
    {
        None
    } else {
        Some(range)
    }
}

#[cfg(test)]
#[path = "range_test.rs"]
mod range_tests;
