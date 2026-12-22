//! Conservative exact integer interval and intermediate-envelope analysis for HIR source emitters.
//!
//! Host integer arithmetic widens intermediates across arbitrary static power-of-two widths
//! before applying width limits once at destination stores. Checked-carrier text targets erase
//! inferred wide widths (`> 64` bits) back to the default `int` type during semantic checking,
//! so emitters reconstruct the exact mathematical interval and intermediate envelope from the
//! HIR expression tree and leaf types.

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral, HirUnOp,
};
use radix_target::Target;
use radix_types::big_literal::parse_big_literal;
use radix_types::numeric_range::ExactRange;
use radix_types::{Magnus, NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Maximum AST nodes visited per analysis call to keep emission linear and stack-safe.
const MAX_ANALYSIS_NODES: usize = 256;

/// Inclusive lower bound of the legacy 64-bit exact-integer carrier (`-2^63`).
pub const EXACT_64_CAP_MIN: i128 = i64::MIN as i128;

/// Inclusive upper bound of the legacy 64-bit exact-integer carrier (`2^64 - 1`).
pub const EXACT_64_CAP_MAX: i128 = u64::MAX as i128;

/// Exact mathematical value interval and full intermediate envelope of a HIR integer expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactIntEnvelope {
    /// Conservative inclusive bounds of the expression's resulting value.
    pub value: ExactRange,
    /// Conservative inclusive hull of every intermediate value produced during evaluation.
    pub envelope: ExactRange,
}

impl ExactIntEnvelope {
    fn leaf(range: ExactRange) -> Self {
        Self {
            envelope: range.clone(),
            value: range,
        }
    }

    /// Whether any intermediate (or the result itself) can leave `[-2^63, 2^64 - 1]`.
    #[must_use]
    pub fn exceeds_exact_64_cap(&self) -> bool {
        range_exceeds_exact_64_cap(&self.envelope)
    }

    /// Whether the final result itself can leave `[-2^63, 2^64 - 1]`.
    #[must_use]
    pub fn value_exceeds_exact_64_cap(&self) -> bool {
        range_exceeds_exact_64_cap(&self.value)
    }

    /// Whether every intermediate and the result fit in signed `i128` (`[-2^127, 2^127 - 1]`).
    #[must_use]
    pub fn fits_i128(&self) -> bool {
        self.envelope.to_int_range().is_some()
    }

    /// Smallest power-of-two static container holding the full intermediate envelope.
    #[must_use]
    pub fn required_width(&self) -> NumericWidth {
        self.envelope.smallest_width()
    }
}

/// Whether `range` extends outside `[-2^63, 2^64 - 1]`.
#[must_use]
pub fn range_exceeds_exact_64_cap(range: &ExactRange) -> bool {
    match range.to_int_range() {
        Some((lo, hi)) => lo < EXACT_64_CAP_MIN || hi > EXACT_64_CAP_MAX,
        None => true,
    }
}

/// Canonical `E1765` fail-closed refusal when a target cannot preserve a wide inferred range.
#[must_use]
pub fn wide_int_not_yet(target: Target, width: NumericWidth) -> CodegenError {
    let marker = width.faber_marker().into_owned();
    CodegenError::not_yet(
        format!("the wide integer width `{marker}` has no carrier on the {target} target"),
        vec![
            DiagnosticArg::new("issue", "wide_int_width_target_unsupported_not_yet"),
            DiagnosticArg::new("type", marker),
            DiagnosticArg::new("target", target.as_str()),
        ],
    )
}

/// Outcome of conservative exact-integer envelope analysis on a HIR expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvelopeAnalysis {
    /// The expression is not a fixed-width bounded integer tree (e.g. `inf`, float, non-integer).
    NonInteger,
    /// Exact mathematical value interval and full intermediate envelope were computed.
    Bounded(ExactIntEnvelope),
    /// The expression is a bounded integer tree whose exact envelope could not be bounded
    /// (node budget exhausted or intermediate width exceeded `MAX_STATIC_BIT_WIDTH`).
    ///
    /// Callers MUST handle this conservatively: widen on arbitrary-precision targets
    /// (`ts`/`go`) or fail closed with `E1765` on fixed-width targets (`c`/`swift`).
    Unbounded,
}

impl EnvelopeAnalysis {
    /// Whether any intermediate (or the result itself) may leave `[-2^63, 2^64 - 1]`.
    ///
    /// Conservatively returns `true` for [`Self::Unbounded`] and `false` for [`Self::NonInteger`].
    #[must_use]
    pub fn may_exceed_exact_64_cap(&self) -> bool {
        match self {
            Self::Bounded(env) => env.exceeds_exact_64_cap(),
            Self::Unbounded => true,
            Self::NonInteger => false,
        }
    }

    /// Whether the final result itself may leave `[-2^63, 2^64 - 1]`.
    ///
    /// Conservatively returns `true` for [`Self::Unbounded`] and `false` for [`Self::NonInteger`].
    #[must_use]
    pub fn value_may_exceed_exact_64_cap(&self) -> bool {
        match self {
            Self::Bounded(env) => env.value_exceeds_exact_64_cap(),
            Self::Unbounded => true,
            Self::NonInteger => false,
        }
    }

    /// Returns a required wide width when the envelope is not proven to fit signed `i128`
    /// (including [`Self::Unbounded`], which conservatively reports `i256`).
    #[must_use]
    pub fn exceeds_i128_width(&self) -> Option<NumericWidth> {
        match self {
            Self::Bounded(env) if !env.fits_i128() => Some(env.required_width()),
            Self::Unbounded => Some(NumericWidth::SignedBits(256)),
            Self::Bounded(_) | Self::NonInteger => None,
        }
    }

    /// Extract the bounded envelope if analysis succeeded without exhausting limits.
    #[must_use]
    pub fn bounded(&self) -> Option<&ExactIntEnvelope> {
        match self {
            Self::Bounded(env) => Some(env),
            Self::NonInteger | Self::Unbounded => None,
        }
    }
}

/// Reconstruct the conservative exact value interval and intermediate envelope of `expr`.
///
/// Distinguishes non-integer expressions ([`EnvelopeAnalysis::NonInteger`]) from integer
/// expressions whose exact bounds could not be computed within the node or bit-width budget
/// ([`EnvelopeAnalysis::Unbounded`]) so callers never mistake budget exhaustion for a narrow
/// 64-bit-safe expression.
#[must_use]
pub fn analyze_exact_int_envelope(expr: &HirExpression, types: &TypeTable) -> EnvelopeAnalysis {
    let mut budget = MAX_ANALYSIS_NODES;
    analyze_node(expr, types, &mut budget)
}

/// Whether `expr` has any arithmetic sub-expression whose exact envelope is not proven to
/// fit signed `i128` (either exceeding `i128` or [`EnvelopeAnalysis::Unbounded`]), meaning
/// an `i128`-only carrier cannot evaluate it without risking a spurious trap or truncation
/// on a valid intermediate.
#[must_use]
pub fn child_exceeds_i128(expr: &HirExpression, types: &TypeTable) -> Option<NumericWidth> {
    match &expr.kind {
        HirExpressionKind::Binary(_, lhs, rhs) => {
            for operand in [lhs.as_ref(), rhs.as_ref()] {
                if let Some(width) = analyze_exact_int_envelope(operand, types).exceeds_i128_width()
                {
                    return Some(width);
                }
            }
            None
        }
        HirExpressionKind::Unary(_, operand) => {
            analyze_exact_int_envelope(operand, types).exceeds_i128_width()
        }
        _ => None,
    }
}

fn peel<'a>(mut ty: &'a Type, types: &'a TypeTable) -> &'a Type {
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = ty {
        ty = types.get(*inner);
    }
    ty
}

fn stored_type_range(ty: TypeId, types: &TypeTable) -> Option<ExactRange> {
    match peel(types.get(ty), types) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            ExactRange::from_width(NumericWidth::I64)
        }
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
            if width.is_fixed_int() =>
        {
            ExactRange::from_width(*width)
        }
        Type::RangedInt { lo, hi, .. } => Some(ExactRange::from_int_range((*lo, *hi))),
        Type::WitnessRangedInt { width, .. } if width.is_fixed_int() => {
            ExactRange::from_width(*width)
        }
        _ => None,
    }
}

fn is_exact_arith_op(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::Shl
            | HirBinOp::Shr
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
    )
}

fn is_bounded_int_like(expr: &HirExpression, types: &TypeTable) -> bool {
    let ty_ok_or_none = expr
        .ty
        .is_none_or(|ty| stored_type_range(ty, types).is_some());
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => ty_ok_or_none,
        HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, _) => ty_ok_or_none,
        HirExpressionKind::Binary(op, _, _) if is_exact_arith_op(*op) => ty_ok_or_none,
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } if then_block.statements.is_empty()
            && else_block.statements.is_empty()
            && then_block.breakable.is_none()
            && else_block.breakable.is_none()
            && then_block.end.is_none()
            && else_block.end.is_none() =>
        {
            ty_ok_or_none
        }
        HirExpressionKind::Conversion {
            route: None,
            target: HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } => stored_type_range(*target, types).is_some(),
        HirExpressionKind::Path(_)
        | HirExpressionKind::Field(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::Call(..)
        | HirExpressionKind::MethodCall(..) => expr
            .ty
            .is_some_and(|ty| stored_type_range(ty, types).is_some()),
        _ => false,
    }
}

fn analyze_node(expr: &HirExpression, types: &TypeTable, budget: &mut usize) -> EnvelopeAnalysis {
    if !is_bounded_int_like(expr, types) {
        return EnvelopeAnalysis::NonInteger;
    }
    let Some(next) = budget.checked_sub(1) else {
        return EnvelopeAnalysis::Unbounded;
    };
    *budget = next;
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => EnvelopeAnalysis::Bounded(
            ExactIntEnvelope::leaf(ExactRange::singleton(Magnus::from_u64(*value))),
        ),
        HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => match parse_big_literal(digits) {
            Some(value) => {
                EnvelopeAnalysis::Bounded(ExactIntEnvelope::leaf(ExactRange::singleton(value)))
            }
            None => EnvelopeAnalysis::Unbounded,
        },
        HirExpressionKind::Unary(op @ (HirUnOp::Neg | HirUnOp::BitNot), operand) => {
            let inner = match analyze_node(operand, types, budget) {
                EnvelopeAnalysis::Bounded(env) => env,
                other => return other,
            };
            let value = match op {
                HirUnOp::Neg => inner.value.neg(),
                HirUnOp::BitNot => inner.value.bit_not(),
                _ => return EnvelopeAnalysis::NonInteger,
            };
            let envelope = inner.envelope.hull(&value);
            EnvelopeAnalysis::Bounded(ExactIntEnvelope { value, envelope })
        }
        HirExpressionKind::Binary(op, lhs, rhs) => analyze_binary(*op, lhs, rhs, types, budget),
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } if then_block.statements.is_empty()
            && else_block.statements.is_empty()
            && then_block.breakable.is_none()
            && else_block.breakable.is_none()
            && then_block.end.is_none()
            && else_block.end.is_none() =>
        {
            let (Some(then_expr), Some(else_expr)) =
                (then_block.expr.as_deref(), else_block.expr.as_deref())
            else {
                return EnvelopeAnalysis::NonInteger;
            };
            match (
                analyze_node(then_expr, types, budget),
                analyze_node(else_expr, types, budget),
            ) {
                (EnvelopeAnalysis::NonInteger, _) | (_, EnvelopeAnalysis::NonInteger) => {
                    EnvelopeAnalysis::NonInteger
                }
                (EnvelopeAnalysis::Unbounded, _) | (_, EnvelopeAnalysis::Unbounded) => {
                    EnvelopeAnalysis::Unbounded
                }
                (EnvelopeAnalysis::Bounded(left), EnvelopeAnalysis::Bounded(right)) => {
                    EnvelopeAnalysis::Bounded(ExactIntEnvelope {
                        value: left.value.hull(&right.value),
                        envelope: left.envelope.hull(&right.envelope),
                    })
                }
            }
        }
        HirExpressionKind::Conversion {
            route: None,
            target: HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } => match stored_type_range(*target, types) {
            Some(range) => EnvelopeAnalysis::Bounded(ExactIntEnvelope::leaf(range)),
            None => EnvelopeAnalysis::NonInteger,
        },
        HirExpressionKind::Path(_)
        | HirExpressionKind::Field(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::Call(..)
        | HirExpressionKind::MethodCall(..) => {
            match expr.ty.and_then(|ty| stored_type_range(ty, types)) {
                Some(range) => EnvelopeAnalysis::Bounded(ExactIntEnvelope::leaf(range)),
                None => EnvelopeAnalysis::NonInteger,
            }
        }
        _ => EnvelopeAnalysis::NonInteger,
    }
}

fn analyze_binary(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
    budget: &mut usize,
) -> EnvelopeAnalysis {
    if !is_exact_arith_op(op) {
        return EnvelopeAnalysis::NonInteger;
    }
    let (left, right) = match (
        analyze_node(lhs, types, budget),
        analyze_node(rhs, types, budget),
    ) {
        (EnvelopeAnalysis::NonInteger, _) | (_, EnvelopeAnalysis::NonInteger) => {
            return EnvelopeAnalysis::NonInteger;
        }
        (EnvelopeAnalysis::Unbounded, _) | (_, EnvelopeAnalysis::Unbounded) => {
            return EnvelopeAnalysis::Unbounded;
        }
        (EnvelopeAnalysis::Bounded(l), EnvelopeAnalysis::Bounded(r)) => (l, r),
    };
    let value = match op {
        HirBinOp::Add => left.value.add(&right.value),
        HirBinOp::Sub => left.value.sub(&right.value),
        HirBinOp::Mul => match left.value.mul(&right.value) {
            Some(v) => v,
            None => return EnvelopeAnalysis::Unbounded,
        },
        HirBinOp::Div => tight_floor_div(&left.value, &right.value),
        HirBinOp::Mod => left.value.floor_rem(&right.value),
        HirBinOp::Shl => match left.value.shl(&right.value) {
            Some(v) => v,
            None => return EnvelopeAnalysis::Unbounded,
        },
        HirBinOp::Shr => left.value.shr(),
        HirBinOp::BitAnd => left.value.bit_and(&right.value),
        HirBinOp::BitOr | HirBinOp::BitXor => match bitwise_hull(op, &left.value, &right.value) {
            Some(v) => v,
            None => return EnvelopeAnalysis::Unbounded,
        },
        _ => return EnvelopeAnalysis::NonInteger,
    };
    let envelope = left.envelope.hull(&right.envelope).hull(&value);
    EnvelopeAnalysis::Bounded(ExactIntEnvelope { value, envelope })
}

fn tight_floor_div(a: &ExactRange, b: &ExactRange) -> ExactRange {
    let one = Magnus::one();
    let neg_one = -Magnus::one();
    if b.lo.is_zero() && b.hi.is_zero() {
        return ExactRange::singleton(Magnus::zero());
    }
    let (d_lo, d_hi) = if b.lo >= one || b.hi <= neg_one {
        (b.lo.clone(), b.hi.clone())
    } else if b.lo.is_zero() && b.hi >= one {
        (one, b.hi.clone())
    } else if b.hi.is_zero() && b.lo <= neg_one {
        (b.lo.clone(), neg_one)
    } else {
        let a0 = a.lo.abs();
        let a1 = a.hi.abs();
        let max_mag = if a0 >= a1 { a0 } else { a1 };
        return ExactRange {
            lo: -max_mag.clone(),
            hi: max_mag,
        };
    };
    let corners = [
        a.lo.div_floor(&d_lo),
        a.lo.div_floor(&d_hi),
        a.hi.div_floor(&d_lo),
        a.hi.div_floor(&d_hi),
    ];
    if let [Ok(q0), Ok(q1), Ok(q2), Ok(q3)] = corners {
        let lo = q0.clone().min(q1.clone()).min(q2.clone()).min(q3.clone());
        let hi = q0.max(q1).max(q2).max(q3);
        ExactRange { lo, hi }
    } else {
        a.floor_div(b)
    }
}

fn bitwise_hull(op: HirBinOp, a: &ExactRange, b: &ExactRange) -> Option<ExactRange> {
    let max_bits = |r: &ExactRange| {
        let hi_bits = if r.hi.is_negative() {
            0
        } else {
            r.hi.bit_len()
        };
        let lo_bits = if r.lo.is_negative() {
            ((-(&r.lo)) - Magnus::one()).bit_len()
        } else {
            0
        };
        hi_bits.max(lo_bits)
    };
    let bits = max_bits(a).max(max_bits(b));
    let mask = if bits == 0 {
        Magnus::zero()
    } else {
        Magnus::one()
            .shl_within(
                bits,
                u64::from(radix_types::numeric_width::MAX_STATIC_BIT_WIDTH) + 1,
            )
            .ok()?
            - Magnus::one()
    };
    let a_nonneg = !a.lo.is_negative();
    let b_nonneg = !b.lo.is_negative();
    let a_neg = a.hi.is_negative();
    let b_neg = b.hi.is_negative();
    let nonneg = match op {
        HirBinOp::BitOr => a_nonneg && b_nonneg,
        _ => (a_nonneg && b_nonneg) || (a_neg && b_neg),
    };
    let neg = match op {
        HirBinOp::BitOr => a_neg || b_neg,
        _ => (a_nonneg && b_neg) || (a_neg && b_nonneg),
    };
    let lo = if nonneg {
        Magnus::zero()
    } else {
        -mask.clone() - Magnus::one()
    };
    let hi = if neg { -Magnus::one() } else { mask };
    Some(ExactRange { lo, hi })
}

#[cfg(test)]
#[path = "exact_int_envelope_test.rs"]
mod tests;
