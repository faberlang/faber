//! Conservative outward-rounded `binary64` interval enclosures for host whole-space
//! quadratic floating-point extrema.
//!
//! Admits only a small, explicitly characterized finite dyadic host family
//! ([`AdmittedFloatFamily`]) where direct source evaluation intermediates are proven to fit
//! `binary64` exactness bounds without cancellation, narrow intermediate rounding, subnormals,
//! or scaling overflow. Relates exact scaled factor tables and Phase 4.2 conservative prefix
//! bounds ([`PrefixBoundTable`]) to the direct host score via outward-rounded [`FloatInterval`]
//! enclosures, failing closed (`Err(FloatEnclosureDecline)` or `EnclosureOutcome::Unknown`) on
//! anything outside the proven envelope.

use super::candidate::ExtremumDirection;
use super::float_contract::{
    DirectEvalError, FloatArithOp, FloatContractionPolicy, FloatEvalPolicyIdentity, FloatEvaluationContract,
    FloatExceptionalRiskKind, FloatRoundingBoundary, FloatScalarWidth, FloatSumRule, FloatTargetKind,
    FloatWideningMode, eval_direct_sum,
};
use super::layout::{FactorLayoutConfig, FactorLayoutDecline, FactorLayoutRequest, FactorTableLayout};
use super::normalize::TermProvenance;
use super::prefix_bounds::{PrefixBoundDecline, PrefixBoundEvaluation, PrefixBoundTable, build_prefix_bound_table};
use super::range_proof::{
    ExactIntRange, ExecutionTargetContract, FactorIntermediateRanges, IntegerRangeProof, ProvenIntWidth,
};
use super::safety::{ReuseLegality, SafetyDeclineReason, SpaceSafetyReport};
use crate::lower::space::SpaceLoweringDescriptor;
use radix_hir::HirId;
use std::collections::BTreeMap;

/// Maximum per-input negative power-of-two fractional exponent (`2^{-s}`) admitted into the
/// scaled dyadic host family.
#[allow(dead_code)]
pub const MAX_DYADIC_SCALE_EXP: u16 = 24;

/// Maximum combined score scale exponent (`2^{-score_scale_exp}`) admitted for squared sums.
#[allow(dead_code)]
pub const MAX_SCORE_SCALE_EXP: u16 = 72;

/// Maximum halving-tree partials admitted for direct summation validation.
#[allow(dead_code)]
pub const MAX_HALVING_TREE_PARTIALS: u32 = 4096;

/// Minimum product magnitude (`2^-969`) for which `x.mul_add(y, -p)` cannot underflow a nonzero
/// residual of two normal `binary64` operands below `2^-1074`.
const FMA_EXACTNESS_MIN_ABS: f64 = f64::from_bits((1023_u64 - 969_u64) << 52);

/// Exact integer ceiling (`2^53`) within which every integer is exactly representable in `binary64`.
const MAX_EXACT_BINARY64_INT: i128 = 1_i128 << 53;
const MAX_EXACT_BINARY64_U128: u128 = 1_u128 << 53;

/// Closed finite `binary64` interval `[lo, hi]` invariant-checked to satisfy `lo <= hi`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatInterval {
    pub lo: f64,
    pub hi: f64,
}

const fn is_normal_or_zero(value: f64) -> bool {
    value.is_finite() && (value == 0.0 || !value.is_subnormal())
}

#[allow(dead_code)]
impl FloatInterval {
    /// Construct a finite interval `[lo, hi]`, returning `None` if either endpoint is nonfinite
    /// or `lo > hi`.
    #[must_use]
    pub const fn new(lo: f64, hi: f64) -> Option<Self> {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Some(Self { lo, hi })
        } else {
            None
        }
    }

    /// Construct a zero-width exact interval `[v, v]` for a finite scalar.
    #[must_use]
    pub const fn exact(value: f64) -> Option<Self> {
        Self::new(value, value)
    }

    /// Interval width `hi - lo`.
    #[must_use]
    pub const fn width(self) -> f64 {
        self.hi - self.lo
    }

    /// Return `true` when `lo == hi`.
    #[must_use]
    pub const fn is_zero_width(self) -> bool {
        self.lo == self.hi
    }

    /// Return `true` when `value` is finite and lies within `[lo, hi]`.
    #[must_use]
    pub const fn contains(self, value: f64) -> bool {
        value.is_finite() && self.lo <= value && value <= self.hi
    }
}

/// Convert an exact `53`-bit normalized significand (`1 << 52 <= norm_sig < 1 << 53`) and
/// unbiased binary64 exponent into an unsigned normal `f64`.
fn normal_f64_from_parts(norm_sig: u64, unbiased_exp: i32) -> Option<f64> {
    if !(-1022..=1023).contains(&unbiased_exp) {
        return None;
    }
    let biased_exp = u64::try_from(unbiased_exp + 1023).ok()?;
    let fraction = norm_sig & ((1_u64 << 52) - 1);
    let value = f64::from_bits((biased_exp << 52) | fraction);
    is_normal_or_zero(value).then_some(value)
}

/// Convert a scaled exact integer `value * 2^{-scale_exp}` into a tight outward-rounded normal
/// `binary64` [`FloatInterval`], returning `None` on overflow to nonfinite or subnormal underflow.
#[allow(dead_code)]
#[must_use]
pub fn outward_from_scaled_i128(value: i128, scale_exp: u16) -> Option<FloatInterval> {
    if value == 0 {
        return Some(FloatInterval { lo: 0.0, hi: 0.0 });
    }
    let negative = value < 0;
    let abs = value.unsigned_abs();
    let bit_len = 128 - abs.leading_zeros();
    let tz = abs.trailing_zeros();
    let sig_bits = bit_len - tz;
    let bit_len_i32 = i32::try_from(bit_len).ok()?;
    let exp_lo = (bit_len_i32 - 1) - i32::from(scale_exp);
    if !(-1022..=1023).contains(&exp_lo) {
        return None;
    }

    if sig_bits <= 53 {
        let norm_sig = if bit_len <= 53 {
            let sig = u64::try_from(abs).ok()?;
            sig << (53 - bit_len)
        } else {
            let shift = bit_len - 53;
            u64::try_from(abs >> shift).ok()?
        };
        let mag = normal_f64_from_parts(norm_sig, exp_lo)?;
        let signed = if negative { -mag } else { mag };
        return FloatInterval::new(signed, signed);
    }

    let shift = bit_len - 53;
    let sig_lo = u64::try_from(abs >> shift).ok()?;
    let mag_lo = normal_f64_from_parts(sig_lo, exp_lo)?;
    let sig_hi = sig_lo + 1;
    let mag_hi = if sig_hi == (1_u64 << 53) {
        normal_f64_from_parts(1_u64 << 52, exp_lo + 1)?
    } else {
        normal_f64_from_parts(sig_hi, exp_lo)?
    };
    if negative {
        FloatInterval::new(-mag_hi, -mag_lo)
    } else {
        FloatInterval::new(mag_lo, mag_hi)
    }
}

fn outward_sum_scalar(x: f64, y: f64) -> Option<(f64, f64)> {
    if !is_normal_or_zero(x) || !is_normal_or_zero(y) {
        return None;
    }
    let s = x + y;
    if !s.is_finite() {
        return None;
    }
    if s == 0.0 {
        return (x == -y).then_some((0.0, 0.0));
    }
    if s.is_subnormal() {
        return None;
    }
    if x.abs() <= f64::MAX * 0.5 && y.abs() <= f64::MAX * 0.5 {
        let v = s - x;
        let err = (x - (s - v)) + (y - v);
        if err == 0.0 {
            return Some((s, s));
        }
    }
    let lo = s.next_down();
    let hi = s.next_up();
    if is_normal_or_zero(lo) && is_normal_or_zero(hi) {
        Some((lo, hi))
    } else {
        None
    }
}

fn outward_mul_scalar(x: f64, y: f64) -> Option<(f64, f64)> {
    if !is_normal_or_zero(x) || !is_normal_or_zero(y) {
        return None;
    }
    if x == 0.0 || y == 0.0 {
        return Some((0.0, 0.0));
    }
    let p = x * y;
    if !p.is_finite() || p == 0.0 || p.is_subnormal() {
        return None;
    }
    if p.abs() >= FMA_EXACTNESS_MIN_ABS && x.mul_add(y, -p) == 0.0 {
        return Some((p, p));
    }
    let lo = p.next_down();
    let hi = p.next_up();
    if is_normal_or_zero(lo) && is_normal_or_zero(hi) {
        Some((lo, hi))
    } else {
        None
    }
}

/// Outward-rounded `binary64` interval addition, returning `None` on subnormal or nonfinite
/// intermediate/result endpoints.
#[allow(dead_code)]
#[must_use]
pub fn outward_add(lhs: FloatInterval, rhs: FloatInterval) -> Option<FloatInterval> {
    let (lo, _) = outward_sum_scalar(lhs.lo, rhs.lo)?;
    let (_, hi) = outward_sum_scalar(lhs.hi, rhs.hi)?;
    FloatInterval::new(lo, hi)
}

/// Outward-rounded `binary64` interval subtraction, returning `None` on subnormal or nonfinite
/// intermediate/result endpoints.
#[allow(dead_code)]
#[must_use]
pub fn outward_sub(lhs: FloatInterval, rhs: FloatInterval) -> Option<FloatInterval> {
    let (lo, _) = outward_sum_scalar(lhs.lo, -rhs.hi)?;
    let (_, hi) = outward_sum_scalar(lhs.hi, -rhs.lo)?;
    FloatInterval::new(lo, hi)
}

/// Outward-rounded `binary64` interval multiplication, returning `None` on subnormal or nonfinite
/// intermediate/result endpoints.
#[allow(dead_code)]
#[must_use]
pub fn outward_mul(lhs: FloatInterval, rhs: FloatInterval) -> Option<FloatInterval> {
    let (l1, h1) = outward_mul_scalar(lhs.lo, rhs.lo)?;
    let (l2, h2) = outward_mul_scalar(lhs.lo, rhs.hi)?;
    let (l3, h3) = outward_mul_scalar(lhs.hi, rhs.lo)?;
    let (l4, h4) = outward_mul_scalar(lhs.hi, rhs.hi)?;
    let lo = l1.min(l2).min(l3).min(l4);
    let hi = h1.max(h2).max(h3).max(h4);
    FloatInterval::new(lo, hi)
}

fn widen_outward_ulps(interval: FloatInterval, ulps: u64) -> Option<FloatInterval> {
    if !is_normal_or_zero(interval.lo) || !is_normal_or_zero(interval.hi) {
        return None;
    }
    if ulps == 0 {
        return Some(interval);
    }
    if ulps > 1024 {
        return None;
    }
    let mut lo = interval.lo;
    let mut hi = interval.hi;
    for _ in 0..ulps {
        lo = lo.next_down();
        hi = hi.next_up();
        if !is_normal_or_zero(lo) || !is_normal_or_zero(hi) {
            return None;
        }
    }
    FloatInterval::new(lo, hi)
}

/// Explicitly characterized finite host input family admitted for floating-point enclosures.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmittedFloatFamily {
    /// Every input, intermediate, table cell, and bound is an exact integer in `[-2^53, 2^53]`.
    ExactIntegralBinary64,
    /// Finite non-subnormal dyadic rationals mapped by checked power-of-two scaling to exact `i128`.
    ExactScaledDyadicBinary64 { input_scale_exp: u16, score_scale_exp: u16 },
}

/// Proof assumptions and error-unit accounting stored alongside a [`FloatEnclosurePlan`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatEnclosureProofLimits {
    pub policy: FloatEvalPolicyIdentity,
    pub family: AdmittedFloatFamily,
    pub input_scale_exp: u16,
    pub score_scale_exp: u16,
    pub max_direct_intermediate_abs: i128,
    pub max_factored_intermediate_abs: i128,
    pub table_construction_error_units: u64,
    pub summation_error_units: u64,
    pub conversion_error_units: u64,
    pub bound_evaluation_error_units: u64,
    pub direct_term_provenance: Vec<TermProvenance>,
}

/// Direct affine squared-sum row `weight * (constant + sum_i coeff_i * x_i)^2`.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct FloatAffineRow {
    pub weight: f64,
    pub constant: f64,
    pub axis_coeffs: Vec<(usize, f64)>,
    pub provenance: Option<TermProvenance>,
}

/// Direct host affine squared-sum problem over declared space axis domains.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct FloatAffineRowProblem {
    pub axis_values: Vec<Vec<f64>>,
    pub scalar_constant: f64,
    pub rows: Vec<FloatAffineRow>,
}

/// Pre-factored floating-point factor tables aligned with a [`FactorTableLayout`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct FloatFactorTableInput {
    pub layout: FactorTableLayout,
    pub constant: f64,
    pub unary_cells: BTreeMap<usize, Vec<f64>>,
    pub pair_cells: BTreeMap<(usize, usize), Vec<f64>>,
    pub provenance: Vec<TermProvenance>,
}

/// Structured fail-closed decline reason when floating-point enclosure proof cannot be established.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FloatEnclosureDecline {
    DeviceFloatDeferred,
    UnsupportedPolicy,
    NarrowIntermediateRounding,
    UnsupportedContractOp,
    DirectionMismatch,
    MaskedReadRequiresGuard,
    SafetyNotAdmitted(SafetyDeclineReason),
    NonFiniteInput,
    SubnormalNotAdmitted,
    ScalingOverflowOrNonDyadic,
    ExactIntermediateBoundExceeded,
    RankMismatch { expected: usize, actual: usize },
    ExtentMismatch { axis: usize, expected: u64, actual: usize },
    AxisOutOfRange { axis: usize, rank: usize },
    PositionOutOfBounds { axis: usize, position: u64, extent: u64 },
    LayoutMismatch,
    PrefixBoundFailed(PrefixBoundDecline),
    DirectEvalFailed(DirectEvalError),
}

impl From<PrefixBoundDecline> for FloatEnclosureDecline {
    fn from(value: PrefixBoundDecline) -> Self {
        Self::PrefixBoundFailed(value)
    }
}

impl From<FactorLayoutDecline> for FloatEnclosureDecline {
    fn from(_value: FactorLayoutDecline) -> Self {
        Self::LayoutMismatch
    }
}

/// Explicit runtime reason an enclosure query could not produce a valid normal `binary64` bound.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnclosureUnknownReason {
    RankMismatch { expected: usize, actual: usize },
    PositionOutOfBounds { axis: usize, position: u64, extent: u64 },
    CellAccessFailed,
    PointArithmeticOverflow,
    PrefixEvaluationFailed(PrefixBoundDecline),
    ConversionNonFiniteOrSubnormal,
}

/// Result of enclosing a point or prefix score.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub enum EnclosureOutcome {
    Enclosed(FloatInterval),
    EmptySuffix,
    Unknown(EnclosureUnknownReason),
}

/// Conservative prefix-pruning decision derived from an [`EnclosureOutcome`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub enum FloatPruneDecision {
    Keep,
    EliminateStrict,
    EmptySuffix,
    Unseeded,
    UnknownKeep,
}

/// Proven floating-point enclosure evaluator tying direct evaluation semantics to conservative
/// scaled factor tables and prefix bounds.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub struct FloatEnclosurePlan {
    pub limits: FloatEnclosureProofLimits,
    layout: FactorTableLayout,
    cells: Vec<i128>,
    prefix_table: PrefixBoundTable,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InnerSumRuleResolved {
    Sequential,
    DefinedHalvingTree { partials: u32 },
    ExactDyadicF64Once,
}

fn resolve_sum_rule(contract: &FloatEvaluationContract) -> Result<InnerSumRuleResolved, FloatEnclosureDecline> {
    let mut resolved: Option<InnerSumRuleResolved> = None;
    for boundary in &contract.rounding_boundaries {
        if let FloatRoundingBoundary::InnerSum { term_width, accumulator_width, rule, .. } = boundary {
            if *term_width != FloatScalarWidth::F64 || *accumulator_width != FloatScalarWidth::F64 {
                return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
            }
            let next = match rule {
                FloatSumRule::SequentialLeftToRight { accumulator_width: inner_acc } => {
                    if *inner_acc != FloatScalarWidth::F64 {
                        return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
                    }
                    InnerSumRuleResolved::Sequential
                }
                FloatSumRule::DefinedHalvingTree { partials, accumulator_width: inner_acc } => {
                    if *inner_acc != FloatScalarWidth::F64 {
                        return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
                    }
                    if *partials == 0 || !partials.is_power_of_two() || *partials > MAX_HALVING_TREE_PARTIALS {
                        return Err(FloatEnclosureDecline::UnsupportedPolicy);
                    }
                    InnerSumRuleResolved::DefinedHalvingTree { partials: *partials }
                }
                FloatSumRule::ExactDyadicF64Once => InnerSumRuleResolved::ExactDyadicF64Once,
                FloatSumRule::HardwareTargetOrder { .. } => {
                    return Err(FloatEnclosureDecline::UnsupportedPolicy);
                }
            };
            if let Some(prev) = resolved
                && prev != next
            {
                return Err(FloatEnclosureDecline::UnsupportedPolicy);
            }
            resolved = Some(next);
        }
    }
    if let Some(rule) = resolved {
        return Ok(rule);
    }
    if contract.policy.use_exact_dyadic_sum {
        Ok(InnerSumRuleResolved::ExactDyadicF64Once)
    } else {
        Ok(InnerSumRuleResolved::Sequential)
    }
}

fn validate_contract_and_safety(
    descriptor: &SpaceLoweringDescriptor,
    safety: &SpaceSafetyReport,
    contract: &FloatEvaluationContract,
    direction: ExtremumDirection,
) -> Result<InnerSumRuleResolved, FloatEnclosureDecline> {
    if !matches!(contract.policy.target, FloatTargetKind::HostClif) {
        return Err(FloatEnclosureDecline::DeviceFloatDeferred);
    }
    if contract.policy.is_device_callable {
        return Err(FloatEnclosureDecline::UnsupportedPolicy);
    }
    if !contract.unsupported_ops.is_empty() {
        return Err(FloatEnclosureDecline::UnsupportedContractOp);
    }
    if contract.policy.comparison.direction != direction {
        return Err(FloatEnclosureDecline::DirectionMismatch);
    }
    if contract.policy.default_contraction != FloatContractionPolicy::ExplicitFmaOnly {
        return Err(FloatEnclosureDecline::UnsupportedPolicy);
    }
    match contract.policy.widening {
        FloatWideningMode::ExactBinary64PerOperation
        | FloatWideningMode::HostWidenToF64RoundAtStore
        | FloatWideningMode::PerOperationDeclaredWidth => {}
        FloatWideningMode::PolicyFloatUnwidened(_) => {
            return Err(FloatEnclosureDecline::UnsupportedPolicy);
        }
    }
    if contract.term_width != FloatScalarWidth::F64 || contract.result_width != FloatScalarWidth::F64 {
        return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
    }
    for risk in &contract.exceptional_value_risks {
        match risk.kind {
            FloatExceptionalRiskKind::PolicyFloatTrapOrSaturate | FloatExceptionalRiskKind::DivisionOrMod => {
                return Err(FloatEnclosureDecline::UnsupportedPolicy);
            }
            FloatExceptionalRiskKind::PotentialSubnormalOrUnderflow => {
                return Err(FloatEnclosureDecline::SubnormalNotAdmitted);
            }
            FloatExceptionalRiskKind::PotentialNan
            | FloatExceptionalRiskKind::PotentialInfinity
            | FloatExceptionalRiskKind::SignedZeroSensitive => {}
        }
    }
    for operand in &contract.operand_widths {
        if operand.width != FloatScalarWidth::F64 {
            return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
        }
        if operand.policy.is_some() || operand.ranged {
            return Err(FloatEnclosureDecline::UnsupportedPolicy);
        }
    }
    for boundary in &contract.rounding_boundaries {
        match boundary {
            FloatRoundingBoundary::IntermediateStore { from_width, store_width, .. }
            | FloatRoundingBoundary::ReturnStore { from_width, store_width, .. } => {
                if *from_width != FloatScalarWidth::F64 || *store_width != FloatScalarWidth::F64 {
                    return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
                }
            }
            FloatRoundingBoundary::ArithmeticOp { op, eval_width, contraction, .. } => {
                if *eval_width != FloatScalarWidth::F64 {
                    return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
                }
                if !matches!(
                    op,
                    FloatArithOp::Add | FloatArithOp::Sub | FloatArithOp::Mul | FloatArithOp::Neg
                ) {
                    return Err(FloatEnclosureDecline::UnsupportedContractOp);
                }
                if *contraction != FloatContractionPolicy::ExplicitFmaOnly {
                    return Err(FloatEnclosureDecline::UnsupportedPolicy);
                }
            }
            FloatRoundingBoundary::Conversion { from_width, to_width, .. } => {
                if *from_width != FloatScalarWidth::F64 || *to_width != FloatScalarWidth::F64 {
                    return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
                }
            }
            FloatRoundingBoundary::InnerSum { term_width, accumulator_width, .. } => {
                if *term_width != FloatScalarWidth::F64 || *accumulator_width != FloatScalarWidth::F64 {
                    return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
                }
            }
            FloatRoundingBoundary::ComparisonBoundary { compared_width, unrounded_host_widened, .. } => {
                if *compared_width != FloatScalarWidth::F64 || *unrounded_host_widened {
                    return Err(FloatEnclosureDecline::NarrowIntermediateRounding);
                }
            }
        }
    }
    let sum_rule = resolve_sum_rule(contract)?;

    if descriptor.requires_membership_guard() {
        if !safety.can_speculate_unconditionally() {
            return Err(FloatEnclosureDecline::MaskedReadRequiresGuard);
        }
    } else {
        match &safety.legality {
            ReuseLegality::SpeculatableUnconditionally => {
                if safety.domain_empty && !descriptor.is_empty() {
                    return Err(FloatEnclosureDecline::SafetyNotAdmitted(
                        SafetyDeclineReason::UnsupportedExpression,
                    ));
                }
            }
            ReuseLegality::GuardedByMaskOnly { guarded_exprs } if guarded_exprs.is_empty() && descriptor.is_empty() => {
            }
            ReuseLegality::GuardedByMaskOnly { .. } => {
                return Err(FloatEnclosureDecline::MaskedReadRequiresGuard);
            }
            ReuseLegality::Declined { reason, .. } => {
                return Err(FloatEnclosureDecline::SafetyNotAdmitted(reason.clone()));
            }
        }
    }

    Ok(sum_rule)
}

#[derive(Clone, Copy)]
struct DyadicParts {
    negative: bool,
    odd_mant: u64,
    frac_bits: i32,
    needed_scale_exp: u16,
    individually_exceeds_53: bool,
}

fn decompose_dyadic_f64(value: f64) -> Result<DyadicParts, FloatEnclosureDecline> {
    if !value.is_finite() {
        return Err(FloatEnclosureDecline::NonFiniteInput);
    }
    if value == 0.0 {
        return Ok(DyadicParts {
            negative: false,
            odd_mant: 0,
            frac_bits: 0,
            needed_scale_exp: 0,
            individually_exceeds_53: false,
        });
    }
    if value.is_subnormal() {
        return Err(FloatEnclosureDecline::SubnormalNotAdmitted);
    }
    let bits = value.to_bits();
    let negative = (bits >> 63) != 0;
    let raw_exp = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0) - 1023;
    let mant = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let tz = mant.trailing_zeros();
    let odd_mant = mant >> tz;
    let tz_i32 = i32::try_from(tz).unwrap_or(0);
    let frac_bits = (52 - tz_i32) - raw_exp;
    if frac_bits > i32::from(MAX_DYADIC_SCALE_EXP) {
        return Err(FloatEnclosureDecline::ScalingOverflowOrNonDyadic);
    }
    let needed_scale_exp = u16::try_from(frac_bits.max(0)).unwrap_or(MAX_DYADIC_SCALE_EXP);
    let individually_exceeds_53 = raw_exp > 53 || (raw_exp == 53 && odd_mant > 1);
    Ok(DyadicParts { negative, odd_mant, frac_bits, needed_scale_exp, individually_exceeds_53 })
}

fn scale_dyadic_to_i128(parts: DyadicParts, target_scale_exp: u16) -> Result<i128, FloatEnclosureDecline> {
    if parts.odd_mant == 0 {
        return Ok(0);
    }
    let shift_left = i32::from(target_scale_exp) - parts.frac_bits;
    let shift_u32 = u32::try_from(shift_left).map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
    let odd_bits = 64 - parts.odd_mant.leading_zeros();
    if odd_bits + shift_u32 > 127 {
        if parts.individually_exceeds_53 {
            return Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded);
        }
        return Err(FloatEnclosureDecline::ScalingOverflowOrNonDyadic);
    }
    let mag = i128::from(parts.odd_mant) << shift_u32;
    let signed = if parts.negative { -mag } else { mag };
    if signed.unsigned_abs() > MAX_EXACT_BINARY64_U128 {
        if parts.individually_exceeds_53 {
            return Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded);
        }
        return Err(FloatEnclosureDecline::ScalingOverflowOrNonDyadic);
    }
    Ok(signed)
}

fn check_direct_range(
    range: ExactIntRange,
    scale_exp: u16,
    max_direct_abs: &mut i128,
) -> Result<(), FloatEnclosureDecline> {
    let peak = range.lo.unsigned_abs().max(range.hi.unsigned_abs());
    if peak > MAX_EXACT_BINARY64_U128 {
        return Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded);
    }
    if peak > 0 && scale_exp > 1022 {
        return Err(FloatEnclosureDecline::SubnormalNotAdmitted);
    }
    let peak_i128 = i128::try_from(peak).map_err(|_| FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
    *max_direct_abs = (*max_direct_abs).max(peak_i128);
    Ok(())
}

fn check_sum_tree_ranges(
    terms: &[ExactIntRange],
    sum_rule: InnerSumRuleResolved,
    scalar_constant: i128,
    score_scale_exp: u16,
    max_direct_abs: &mut i128,
) -> Result<(), FloatEnclosureDecline> {
    let total_range = match sum_rule {
        InnerSumRuleResolved::Sequential => {
            let mut acc = ExactIntRange::singleton(0);
            for &term in terms {
                acc = acc
                    .checked_add(term)
                    .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
                check_direct_range(acc, score_scale_exp, max_direct_abs)?;
            }
            acc
        }
        InnerSumRuleResolved::DefinedHalvingTree { partials } => {
            let count = usize::try_from(partials).map_err(|_| FloatEnclosureDecline::UnsupportedPolicy)?;
            let mut lanes = vec![ExactIntRange::singleton(0); count];
            for (idx, &term) in terms.iter().enumerate() {
                let slot = idx % count;
                lanes[slot] = lanes[slot]
                    .checked_add(term)
                    .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
                check_direct_range(lanes[slot], score_scale_exp, max_direct_abs)?;
            }
            let mut step = count / 2;
            while step >= 1 {
                for p in 0..step {
                    lanes[p] = lanes[p]
                        .checked_add(lanes[p + step])
                        .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
                    check_direct_range(lanes[p], score_scale_exp, max_direct_abs)?;
                }
                step /= 2;
            }
            lanes[0]
        }
        InnerSumRuleResolved::ExactDyadicF64Once => {
            let mut acc = ExactIntRange::singleton(0);
            for &term in terms {
                acc = acc
                    .checked_add(term)
                    .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
            }
            check_direct_range(acc, score_scale_exp, max_direct_abs)?;
            acc
        }
    };
    if scalar_constant != 0 {
        let with_sc = total_range
            .checked_add(ExactIntRange::singleton(scalar_constant))
            .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
        check_direct_range(with_sc, score_scale_exp, max_direct_abs)?;
    }
    Ok(())
}

fn shift_i128_left_checked(value: i128, shift: u16) -> Result<i128, FloatEnclosureDecline> {
    if value == 0 || shift == 0 {
        return Ok(value);
    }
    let abs = value.unsigned_abs();
    let bit_len = 128 - abs.leading_zeros();
    let shift_u32 = u32::from(shift);
    if bit_len + shift_u32 > 127 {
        if value < 0 && abs.is_power_of_two() && (bit_len - 1) + shift_u32 == 127 {
            return Ok(i128::MIN);
        }
        return Err(FloatEnclosureDecline::ScalingOverflowOrNonDyadic);
    }
    let mag = i128::try_from(abs << shift_u32).map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
    Ok(if value < 0 { -mag } else { mag })
}

struct ScaledRow {
    weight_at_score_scale: i128,
    constant: i128,
    combined_coeffs: BTreeMap<usize, i128>,
}

fn build_integer_proof_from_cells(
    layout: &FactorTableLayout,
    const_cell: i128,
    unary_ranges: BTreeMap<usize, ExactIntRange>,
    pair_ranges: BTreeMap<(usize, usize), ExactIntRange>,
) -> Result<IntegerRangeProof, FloatEnclosureDecline> {
    let constant_range = ExactIntRange::singleton(const_cell);
    let mut table_hull = constant_range;
    for &r in unary_ranges.values() {
        table_hull = ExactIntRange::hull(table_hull, r);
    }
    for &r in pair_ranges.values() {
        table_hull = ExactIntRange::hull(table_hull, r);
    }

    let mut acc = constant_range;
    let mut running_total_peak = acc;
    let mut overall_hull = table_hull;
    for &axis in layout.unary.keys() {
        if let Some(&range) = unary_ranges.get(&axis) {
            acc = acc
                .checked_add(range)
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            running_total_peak = ExactIntRange::hull(running_total_peak, acc);
            overall_hull = ExactIntRange::hull(overall_hull, acc);
        }
    }
    for &pair_key in layout.pairs.keys() {
        if let Some(&range) = pair_ranges.get(&pair_key) {
            acc = acc
                .checked_add(range)
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            running_total_peak = ExactIntRange::hull(running_total_peak, acc);
            overall_hull = ExactIntRange::hull(overall_hull, acc);
        }
    }

    let acc_hull = ExactIntRange::hull(overall_hull, running_total_peak);
    let table_cell_width = ProvenIntWidth::smallest_fitting(table_hull, ExecutionTargetContract::HostExact)
        .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
    let accumulator_width = ProvenIntWidth::smallest_fitting(acc_hull, ExecutionTargetContract::HostExact)
        .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;

    Ok(IntegerRangeProof {
        authorized_target: ExecutionTargetContract::HostExact,
        table_cell_width,
        accumulator_width,
        original_store_proven_equivalent: true,
        ranges: FactorIntermediateRanges {
            constant_range,
            unary_ranges,
            pair_ranges,
            running_total_peak,
            final_score_range: acc,
            overall_intermediate_hull: overall_hull,
        },
        preflight: None,
    })
}

fn slice_value_range(vals: &[i128]) -> Option<ExactIntRange> {
    let mut range: Option<ExactIntRange> = None;
    for &v in vals {
        let sr = ExactIntRange::singleton(v);
        range = Some(match range {
            None => sr,
            Some(r) => ExactIntRange::hull(r, sr),
        });
    }
    range
}

fn assemble_enclosure_plan(
    contract: &FloatEvaluationContract,
    descriptor: &SpaceLoweringDescriptor,
    safety: &SpaceSafetyReport,
    split_depth: usize,
    direction: ExtremumDirection,
    input_scale_exp: u16,
    linear_scale_exp: u16,
    score_scale_exp: u16,
    max_direct_intermediate_abs: i128,
    const_cell: i128,
    unary_cells: BTreeMap<usize, Vec<i128>>,
    pair_cells: BTreeMap<(usize, usize), Vec<i128>>,
    direct_term_provenance: Vec<TermProvenance>,
) -> Result<FloatEnclosurePlan, FloatEnclosureDecline> {
    let mut unary_ranges = BTreeMap::new();
    for (&axis, vals) in &unary_cells {
        if let Some(r) = slice_value_range(vals) {
            unary_ranges.insert(axis, r);
        }
    }
    let mut pair_ranges = BTreeMap::new();
    for (&pair, vals) in &pair_cells {
        if let Some(r) = slice_value_range(vals) {
            pair_ranges.insert(pair, r);
        }
    }

    let present_unary_axes: Vec<usize> = unary_ranges.keys().copied().collect();
    let present_pairs: Vec<(usize, usize)> = pair_ranges.keys().copied().collect();
    let extents = descriptor.extents().to_vec();

    let provisional_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: extents.clone(),
        present_unary_axes: present_unary_axes.clone(),
        present_pairs: present_pairs.clone(),
        config: FactorLayoutConfig::host_i128(u64::MAX),
    })?;

    let proof = build_integer_proof_from_cells(&provisional_layout, const_cell, unary_ranges, pair_ranges)?;
    let config = if proof.table_cell_width == ProvenIntWidth::I64 {
        FactorLayoutConfig::host_i64(u64::MAX)
    } else {
        FactorLayoutConfig::host_i128(u64::MAX)
    };
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: extents.clone(),
        present_unary_axes,
        present_pairs,
        config,
    })?;

    let total_cells =
        usize::try_from(layout.logical_cell_count).map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
    let mut cells = vec![0_i128; total_cells];
    let const_idx =
        usize::try_from(layout.constant.offset_cells).map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
    let const_slot = cells
        .get_mut(const_idx)
        .ok_or(FloatEnclosureDecline::LayoutMismatch)?;
    *const_slot = const_cell;

    for (&axis, vals) in &unary_cells {
        if !layout.unary.contains_key(&axis) {
            continue;
        }
        for (pos, &val) in vals.iter().enumerate() {
            let pos_u64 = u64::try_from(pos).map_err(|_| FloatEnclosureDecline::LayoutMismatch)?;
            let idx_u64 = layout
                .unary_cell_index(axis, pos_u64)
                .map_err(|_| FloatEnclosureDecline::LayoutMismatch)?;
            let idx = usize::try_from(idx_u64).map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            let cell_slot = cells
                .get_mut(idx)
                .ok_or(FloatEnclosureDecline::LayoutMismatch)?;
            *cell_slot = val;
        }
    }

    for (&(left, right), vals) in &pair_cells {
        if !layout.pairs.contains_key(&(left, right)) {
            continue;
        }
        let right_extent = extents[right];
        let left_extent = extents[left];
        for pl in 0..left_extent {
            for pr in 0..right_extent {
                let local =
                    usize::try_from(pl * right_extent + pr).map_err(|_| FloatEnclosureDecline::LayoutMismatch)?;
                let idx_u64 = layout
                    .pair_cell_index(left, pl, right, pr)
                    .map_err(|_| FloatEnclosureDecline::LayoutMismatch)?;
                let idx = usize::try_from(idx_u64).map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
                let val = vals
                    .get(local)
                    .copied()
                    .ok_or(FloatEnclosureDecline::LayoutMismatch)?;
                let cell_slot = cells
                    .get_mut(idx)
                    .ok_or(FloatEnclosureDecline::LayoutMismatch)?;
                *cell_slot = val;
            }
        }
    }

    let prefix_table = build_prefix_bound_table(&layout, &cells, &proof, safety, descriptor, split_depth, direction)?;

    let factored_hull = ExactIntRange::hull(
        proof.ranges.overall_intermediate_hull,
        prefix_table.plan.range_summary.overall_intermediate_hull,
    );
    let max_factored_u128 = factored_hull
        .lo
        .unsigned_abs()
        .max(factored_hull.hi.unsigned_abs());
    let max_factored_intermediate_abs =
        i128::try_from(max_factored_u128).map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;

    let all_fit_53 = max_direct_intermediate_abs <= MAX_EXACT_BINARY64_INT
        && max_factored_intermediate_abs <= MAX_EXACT_BINARY64_INT;
    let family = if input_scale_exp == 0 && linear_scale_exp == 0 && score_scale_exp == 0 && all_fit_53 {
        AdmittedFloatFamily::ExactIntegralBinary64
    } else {
        AdmittedFloatFamily::ExactScaledDyadicBinary64 { input_scale_exp, score_scale_exp }
    };
    let conversion_error_units = u64::from(max_factored_intermediate_abs > MAX_EXACT_BINARY64_INT);

    Ok(FloatEnclosurePlan {
        limits: FloatEnclosureProofLimits {
            policy: contract.policy.clone(),
            family,
            input_scale_exp,
            score_scale_exp,
            max_direct_intermediate_abs,
            max_factored_intermediate_abs,
            table_construction_error_units: 0,
            summation_error_units: 0,
            conversion_error_units,
            bound_evaluation_error_units: 0,
            direct_term_provenance,
        },
        layout,
        cells,
        prefix_table,
    })
}

/// Evaluate the direct host `binary64` score of `problem` at `axis_indices` under `contract`.
///
/// # Errors
/// Returns [`FloatEnclosureDecline`] on rank/coordinate mismatch, non-host/narrow/unsupported
/// contract, non-finite inputs, or `DirectEvalError`.
#[allow(dead_code)]
pub fn evaluate_direct_host_score(
    problem: &FloatAffineRowProblem,
    axis_indices: &[u64],
    contract: &FloatEvaluationContract,
) -> Result<f64, FloatEnclosureDecline> {
    if !matches!(contract.policy.target, FloatTargetKind::HostClif) {
        return Err(FloatEnclosureDecline::DeviceFloatDeferred);
    }
    if !contract.unsupported_ops.is_empty() {
        return Err(FloatEnclosureDecline::UnsupportedContractOp);
    }
    if axis_indices.len() != problem.axis_values.len() {
        return Err(FloatEnclosureDecline::RankMismatch {
            expected: problem.axis_values.len(),
            actual: axis_indices.len(),
        });
    }
    let mut coords = Vec::with_capacity(axis_indices.len());
    for (axis, &pos) in axis_indices.iter().enumerate() {
        let extent = u64::try_from(problem.axis_values[axis].len())
            .map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
        let pos_usize = usize::try_from(pos).map_err(|_| FloatEnclosureDecline::PositionOutOfBounds {
            axis,
            position: pos,
            extent,
        })?;
        let val = problem.axis_values[axis]
            .get(pos_usize)
            .copied()
            .ok_or(FloatEnclosureDecline::PositionOutOfBounds { axis, position: pos, extent })?;
        if !val.is_finite() {
            return Err(FloatEnclosureDecline::NonFiniteInput);
        }
        coords.push(val);
    }

    if !problem.scalar_constant.is_finite() {
        return Err(FloatEnclosureDecline::NonFiniteInput);
    }
    let sum_rule = resolve_sum_rule(contract)?;
    let mut row_terms = Vec::with_capacity(problem.rows.len());
    for row in &problem.rows {
        if !row.weight.is_finite() || !row.constant.is_finite() {
            return Err(FloatEnclosureDecline::NonFiniteInput);
        }
        let mut linear = row.constant;
        for &(axis, coeff) in &row.axis_coeffs {
            if !coeff.is_finite() {
                return Err(FloatEnclosureDecline::NonFiniteInput);
            }
            let x = coords
                .get(axis)
                .copied()
                .ok_or(FloatEnclosureDecline::AxisOutOfRange { axis, rank: coords.len() })?;
            linear += coeff * x;
        }
        row_terms.push(row.weight * (linear * linear));
    }

    let row_sum = match sum_rule {
        InnerSumRuleResolved::Sequential => eval_direct_sum(
            &row_terms,
            FloatSumRule::SequentialLeftToRight { accumulator_width: FloatScalarWidth::F64 },
        ),
        InnerSumRuleResolved::DefinedHalvingTree { partials } => eval_direct_sum(
            &row_terms,
            FloatSumRule::DefinedHalvingTree { partials, accumulator_width: FloatScalarWidth::F64 },
        ),
        InnerSumRuleResolved::ExactDyadicF64Once => eval_direct_sum(&row_terms, FloatSumRule::ExactDyadicF64Once),
    }
    .map_err(FloatEnclosureDecline::DirectEvalFailed)?;

    if problem.scalar_constant == 0.0 {
        Ok(row_sum)
    } else {
        Ok(problem.scalar_constant + row_sum)
    }
}

/// Derive a conservative, outward-rounded `binary64` enclosure plan for a direct affine
/// squared-sum host problem, failing closed outside the admitted dyadic family.
///
/// # Errors
/// Returns [`FloatEnclosureDecline`] when the target/policy/contract/safety is not admitted, any
/// input is non-finite, subnormal, or non-dyadic, scaling overflows, or any direct evaluation
/// intermediate exceeds the exact `[-2^53, 2^53]` cancellation boundary.
#[allow(dead_code)]
pub fn prove_host_float_enclosure(
    problem: &FloatAffineRowProblem,
    descriptor: &SpaceLoweringDescriptor,
    safety: &SpaceSafetyReport,
    contract: &FloatEvaluationContract,
    split_depth: usize,
    direction: ExtremumDirection,
) -> Result<FloatEnclosurePlan, FloatEnclosureDecline> {
    let sum_rule = validate_contract_and_safety(descriptor, safety, contract, direction)?;

    let rank = descriptor.rank();
    if problem.axis_values.len() != rank {
        return Err(FloatEnclosureDecline::RankMismatch { expected: rank, actual: problem.axis_values.len() });
    }
    for (axis, vals) in problem.axis_values.iter().enumerate() {
        let expected = descriptor.extents()[axis];
        let actual_u64 = u64::try_from(vals.len()).map_err(|_| FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
        if actual_u64 != expected {
            return Err(FloatEnclosureDecline::ExtentMismatch { axis, expected, actual: vals.len() });
        }
    }

    let mut input_scale_exp = 0_u16;
    let mut axis_parts = Vec::with_capacity(rank);
    for vals in &problem.axis_values {
        let mut parts_vec = Vec::with_capacity(vals.len());
        for &v in vals {
            let parts = decompose_dyadic_f64(v)?;
            input_scale_exp = input_scale_exp.max(parts.needed_scale_exp);
            parts_vec.push(parts);
        }
        axis_parts.push(parts_vec);
    }

    let sc_parts = decompose_dyadic_f64(problem.scalar_constant)?;
    let mut coeff_scale_exp = 0_u16;
    let mut row_const_scale_exp = 0_u16;
    let mut weight_scale_exp = 0_u16;

    struct RowParts {
        weight: DyadicParts,
        constant: DyadicParts,
        coeffs: Vec<(usize, DyadicParts)>,
        provenance: TermProvenance,
    }

    let mut row_parts = Vec::with_capacity(problem.rows.len());
    for (row_idx, row) in problem.rows.iter().enumerate() {
        let w = decompose_dyadic_f64(row.weight)?;
        let c = decompose_dyadic_f64(row.constant)?;
        weight_scale_exp = weight_scale_exp.max(w.needed_scale_exp);
        row_const_scale_exp = row_const_scale_exp.max(c.needed_scale_exp);

        let mut coeffs = Vec::with_capacity(row.axis_coeffs.len());
        for &(axis, coeff) in &row.axis_coeffs {
            if axis >= rank {
                return Err(FloatEnclosureDecline::AxisOutOfRange { axis, rank });
            }
            let cp = decompose_dyadic_f64(coeff)?;
            coeff_scale_exp = coeff_scale_exp.max(cp.needed_scale_exp);
            coeffs.push((axis, cp));
        }
        let provenance = row.provenance.unwrap_or_else(|| {
            let id_u32 = u32::try_from(row_idx).unwrap_or(u32::MAX);
            TermProvenance { expr_id: HirId(id_u32), helper_callee: None }
        });
        row_parts.push(RowParts { weight: w, constant: c, coeffs, provenance });
    }

    let linear_scale_exp = input_scale_exp
        .checked_add(coeff_scale_exp)
        .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?
        .max(row_const_scale_exp);
    let score_scale_exp = linear_scale_exp
        .checked_mul(2)
        .and_then(|s| s.checked_add(weight_scale_exp))
        .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?
        .max(sc_parts.needed_scale_exp);
    if score_scale_exp > MAX_SCORE_SCALE_EXP {
        return Err(FloatEnclosureDecline::ScalingOverflowOrNonDyadic);
    }

    let mut max_direct_abs = 0_i128;
    let mut axis_scaled = Vec::with_capacity(rank);
    let mut axis_ranges = Vec::with_capacity(rank);
    for parts_vec in &axis_parts {
        let mut scaled_vec = Vec::with_capacity(parts_vec.len());
        let mut range: Option<ExactIntRange> = None;
        for &parts in parts_vec {
            let s = scale_dyadic_to_i128(parts, input_scale_exp)?;
            let sr = ExactIntRange::singleton(s);
            check_direct_range(sr, input_scale_exp, &mut max_direct_abs)?;
            range = Some(match range {
                None => sr,
                Some(r) => ExactIntRange::hull(r, sr),
            });
            scaled_vec.push(s);
        }
        axis_scaled.push(scaled_vec);
        axis_ranges.push(range.unwrap_or_else(|| ExactIntRange::singleton(0)));
    }

    let sc_scaled = scale_dyadic_to_i128(sc_parts, score_scale_exp)?;
    check_direct_range(ExactIntRange::singleton(sc_scaled), score_scale_exp, &mut max_direct_abs)?;

    let coeff_target_scale = linear_scale_exp - input_scale_exp;
    let sq_scale_exp = linear_scale_exp
        .checked_mul(2)
        .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
    let row_natural_scale_exp = sq_scale_exp
        .checked_add(weight_scale_exp)
        .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
    let row_pad_shift = score_scale_exp - row_natural_scale_exp;

    let mut scaled_rows = Vec::with_capacity(row_parts.len());
    let mut row_term_ranges = Vec::with_capacity(row_parts.len());
    let mut direct_term_provenance = Vec::with_capacity(row_parts.len());

    for rp in &row_parts {
        let c_scaled = scale_dyadic_to_i128(rp.constant, linear_scale_exp)?;
        let w_scaled = scale_dyadic_to_i128(rp.weight, weight_scale_exp)?;
        let mut u_range = ExactIntRange::singleton(c_scaled);
        check_direct_range(u_range, linear_scale_exp, &mut max_direct_abs)?;

        let mut combined_coeffs = BTreeMap::new();
        for &(axis, cp) in &rp.coeffs {
            let a_scaled = scale_dyadic_to_i128(cp, coeff_target_scale)?;
            let prod = axis_ranges[axis]
                .checked_scale_const(a_scaled)
                .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
            check_direct_range(prod, linear_scale_exp, &mut max_direct_abs)?;
            u_range = u_range
                .checked_add(prod)
                .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
            check_direct_range(u_range, linear_scale_exp, &mut max_direct_abs)?;

            let entry = combined_coeffs.entry(axis).or_insert(0_i128);
            *entry = entry
                .checked_add(a_scaled)
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
        }

        let u_sq = u_range
            .checked_square()
            .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
        check_direct_range(u_sq, sq_scale_exp, &mut max_direct_abs)?;

        let w_u_sq = u_sq
            .checked_scale_const(w_scaled)
            .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
        check_direct_range(w_u_sq, row_natural_scale_exp, &mut max_direct_abs)?;

        let lo_shifted = shift_i128_left_checked(w_u_sq.lo, row_pad_shift)?;
        let hi_shifted = shift_i128_left_checked(w_u_sq.hi, row_pad_shift)?;
        let row_at_score =
            ExactIntRange::new(lo_shifted, hi_shifted).ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
        check_direct_range(row_at_score, score_scale_exp, &mut max_direct_abs)?;
        row_term_ranges.push(row_at_score);

        let weight_at_score_scale = shift_i128_left_checked(w_scaled, row_pad_shift)?;
        scaled_rows.push(ScaledRow { weight_at_score_scale, constant: c_scaled, combined_coeffs });
        direct_term_provenance.push(rp.provenance);
    }

    check_sum_tree_ranges(&row_term_ranges, sum_rule, sc_scaled, score_scale_exp, &mut max_direct_abs)?;

    let mut const_cell = sc_scaled;
    let mut unary_sq: BTreeMap<usize, i128> = BTreeMap::new();
    let mut unary_lin: BTreeMap<usize, i128> = BTreeMap::new();
    let mut pair_coeff: BTreeMap<(usize, usize), i128> = BTreeMap::new();

    for sr in &scaled_rows {
        let w = sr.weight_at_score_scale;
        if w == 0 {
            continue;
        }
        let c_sq = sr
            .constant
            .checked_mul(sr.constant)
            .and_then(|v| v.checked_mul(w))
            .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
        const_cell = const_cell
            .checked_add(c_sq)
            .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;

        let axes_vec: Vec<(usize, i128)> = sr.combined_coeffs.iter().map(|(&k, &v)| (k, v)).collect();
        for (idx_a, &(axis_a, coeff_a)) in axes_vec.iter().enumerate() {
            if coeff_a == 0 {
                continue;
            }
            let sq_term = coeff_a
                .checked_mul(coeff_a)
                .and_then(|v| v.checked_mul(w))
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            let lin_term = 2_i128
                .checked_mul(sr.constant)
                .and_then(|v| v.checked_mul(coeff_a))
                .and_then(|v| v.checked_mul(w))
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            let sq_entry = unary_sq.entry(axis_a).or_insert(0);
            *sq_entry = sq_entry
                .checked_add(sq_term)
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            let lin_entry = unary_lin.entry(axis_a).or_insert(0);
            *lin_entry = lin_entry
                .checked_add(lin_term)
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;

            for &(axis_b, coeff_b) in axes_vec.iter().skip(idx_a + 1) {
                if coeff_b == 0 {
                    continue;
                }
                let pc = 2_i128
                    .checked_mul(coeff_a)
                    .and_then(|v| v.checked_mul(coeff_b))
                    .and_then(|v| v.checked_mul(w))
                    .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
                let p_entry = pair_coeff.entry((axis_a, axis_b)).or_insert(0);
                *p_entry = p_entry
                    .checked_add(pc)
                    .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            }
        }
    }

    let mut unary_cells = BTreeMap::new();
    for axis in 0..rank {
        let sq = unary_sq.get(&axis).copied().unwrap_or(0);
        let lin = unary_lin.get(&axis).copied().unwrap_or(0);
        if sq == 0 && lin == 0 {
            continue;
        }
        let mut vals = Vec::with_capacity(axis_scaled[axis].len());
        for &x in &axis_scaled[axis] {
            let x_sq = x
                .checked_mul(x)
                .and_then(|v| v.checked_mul(sq))
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            let x_lin = x
                .checked_mul(lin)
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            let total = x_sq
                .checked_add(x_lin)
                .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
            vals.push(total);
        }
        if vals.iter().any(|&v| v != 0) {
            unary_cells.insert(axis, vals);
        }
    }

    let mut pair_cells = BTreeMap::new();
    for ((left, right), coeff) in pair_coeff {
        if coeff == 0 {
            continue;
        }
        let lvals = &axis_scaled[left];
        let rvals = &axis_scaled[right];
        let cap = lvals
            .len()
            .checked_mul(rvals.len())
            .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
        let mut vals = Vec::with_capacity(cap);
        for &lv in lvals {
            for &rv in rvals {
                let prod = lv
                    .checked_mul(rv)
                    .and_then(|v| v.checked_mul(coeff))
                    .ok_or(FloatEnclosureDecline::ScalingOverflowOrNonDyadic)?;
                vals.push(prod);
            }
        }
        if vals.iter().any(|&v| v != 0) {
            pair_cells.insert((left, right), vals);
        }
    }

    assemble_enclosure_plan(
        contract,
        descriptor,
        safety,
        split_depth,
        direction,
        input_scale_exp,
        linear_scale_exp,
        score_scale_exp,
        max_direct_abs,
        const_cell,
        unary_cells,
        pair_cells,
        direct_term_provenance,
    )
}

fn decompose_prefactored_slice(
    vals: &[f64],
    expected_len: u64,
    score_scale_exp: &mut u16,
) -> Result<Vec<DyadicParts>, FloatEnclosureDecline> {
    let len_u64 = u64::try_from(vals.len()).map_err(|_| FloatEnclosureDecline::LayoutMismatch)?;
    if len_u64 != expected_len {
        return Err(FloatEnclosureDecline::LayoutMismatch);
    }
    let mut vec_parts = Vec::with_capacity(vals.len());
    for &v in vals {
        let p = decompose_dyadic_f64(v)?;
        *score_scale_exp = (*score_scale_exp).max(p.needed_scale_exp);
        vec_parts.push(p);
    }
    Ok(vec_parts)
}

fn scale_prefactored_slice(
    pvec: &[DyadicParts],
    score_scale_exp: u16,
    max_direct_abs: &mut i128,
) -> Result<(Option<Vec<i128>>, Option<ExactIntRange>), FloatEnclosureDecline> {
    let mut vals = Vec::with_capacity(pvec.len());
    let mut range: Option<ExactIntRange> = None;
    for &p in pvec {
        let s = scale_dyadic_to_i128(p, score_scale_exp)?;
        let sr = ExactIntRange::singleton(s);
        check_direct_range(sr, score_scale_exp, max_direct_abs)?;
        range = Some(match range {
            None => sr,
            Some(r) => ExactIntRange::hull(r, sr),
        });
        vals.push(s);
    }
    let non_zero = vals.iter().any(|&v| v != 0).then_some(vals);
    Ok((non_zero, range))
}

fn validate_prefactored_layout(
    layout: &FactorTableLayout,
    descriptor: &SpaceLoweringDescriptor,
) -> Result<(), FloatEnclosureDecline> {
    let extents = descriptor.extents();
    let rank = extents.len();
    if layout.extents != extents {
        return Err(FloatEnclosureDecline::LayoutMismatch);
    }
    if layout.constant.len_cells != 1
        || layout
            .constant
            .offset_cells
            .checked_add(1)
            .is_none_or(|end| end > layout.logical_cell_count)
    {
        return Err(FloatEnclosureDecline::LayoutMismatch);
    }
    for (&axis, slice) in &layout.unary {
        let expected_extent = extents
            .get(axis)
            .copied()
            .ok_or(FloatEnclosureDecline::LayoutMismatch)?;
        if slice.axis_index != axis
            || slice.extent != expected_extent
            || slice.slice.len_cells != slice.extent
            || slice
                .slice
                .offset_cells
                .checked_add(slice.slice.len_cells)
                .is_none_or(|end| end > layout.logical_cell_count)
        {
            return Err(FloatEnclosureDecline::LayoutMismatch);
        }
    }
    for (&(left, right), slice) in &layout.pairs {
        if left >= right || right >= rank {
            return Err(FloatEnclosureDecline::LayoutMismatch);
        }
        let left_extent = extents[left];
        let right_extent = extents[right];
        let expected_cells = left_extent
            .checked_mul(right_extent)
            .ok_or(FloatEnclosureDecline::LayoutMismatch)?;
        if slice.left_axis != left
            || slice.right_axis != right
            || slice.left_extent != left_extent
            || slice.right_extent != right_extent
            || slice.slice.len_cells != expected_cells
            || slice
                .slice
                .offset_cells
                .checked_add(slice.slice.len_cells)
                .is_none_or(|end| end > layout.logical_cell_count)
        {
            return Err(FloatEnclosureDecline::LayoutMismatch);
        }
    }
    Ok(())
}

/// Derive a conservative, outward-rounded `binary64` enclosure plan from pre-factored float
/// tables aligned with `input.layout`.
///
/// # Errors
/// Returns [`FloatEnclosureDecline`] when contract, safety, layout, finiteness, dyadic scaling,
/// or exact intermediate checks fail.
#[allow(dead_code)]
pub fn prove_prefactored_float_enclosure(
    input: &FloatFactorTableInput,
    descriptor: &SpaceLoweringDescriptor,
    safety: &SpaceSafetyReport,
    contract: &FloatEvaluationContract,
    split_depth: usize,
    direction: ExtremumDirection,
) -> Result<FloatEnclosurePlan, FloatEnclosureDecline> {
    let sum_rule = validate_contract_and_safety(descriptor, safety, contract, direction)?;
    validate_prefactored_layout(&input.layout, descriptor)?;
    if input.unary_cells.len() != input.layout.unary.len()
        || !input
            .layout
            .unary
            .keys()
            .all(|k| input.unary_cells.contains_key(k))
    {
        return Err(FloatEnclosureDecline::LayoutMismatch);
    }
    if input.pair_cells.len() != input.layout.pairs.len()
        || !input
            .layout
            .pairs
            .keys()
            .all(|k| input.pair_cells.contains_key(k))
    {
        return Err(FloatEnclosureDecline::LayoutMismatch);
    }

    let const_parts = decompose_dyadic_f64(input.constant)?;
    let mut score_scale_exp = const_parts.needed_scale_exp;

    let mut unary_parts = BTreeMap::new();
    for (&axis, vals) in &input.unary_cells {
        let Some(slice) = input.layout.unary.get(&axis) else {
            return Err(FloatEnclosureDecline::LayoutMismatch);
        };
        unary_parts.insert(axis, decompose_prefactored_slice(vals, slice.extent, &mut score_scale_exp)?);
    }

    let mut pair_parts = BTreeMap::new();
    for (&(left, right), vals) in &input.pair_cells {
        let Some(slice) = input.layout.pairs.get(&(left, right)) else {
            return Err(FloatEnclosureDecline::LayoutMismatch);
        };
        pair_parts.insert(
            (left, right),
            decompose_prefactored_slice(vals, slice.slice.len_cells, &mut score_scale_exp)?,
        );
    }

    let mut max_direct_abs = 0_i128;
    let const_cell = scale_dyadic_to_i128(const_parts, score_scale_exp)?;
    let const_range = ExactIntRange::singleton(const_cell);
    check_direct_range(const_range, score_scale_exp, &mut max_direct_abs)?;

    let mut term_ranges = vec![const_range];
    let mut abs_sum = const_cell.unsigned_abs();
    let mut unary_cells = BTreeMap::new();
    for (axis, pvec) in unary_parts {
        let (non_zero, range_opt) = scale_prefactored_slice(&pvec, score_scale_exp, &mut max_direct_abs)?;
        if let Some(r) = range_opt {
            let term_peak = r.lo.unsigned_abs().max(r.hi.unsigned_abs());
            abs_sum = abs_sum
                .checked_add(term_peak)
                .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
            term_ranges.push(r);
        }
        if let Some(vals) = non_zero {
            unary_cells.insert(axis, vals);
        }
    }

    let mut pair_cells = BTreeMap::new();
    for (pair, pvec) in pair_parts {
        let (non_zero, range_opt) = scale_prefactored_slice(&pvec, score_scale_exp, &mut max_direct_abs)?;
        if let Some(r) = range_opt {
            let term_peak = r.lo.unsigned_abs().max(r.hi.unsigned_abs());
            abs_sum = abs_sum
                .checked_add(term_peak)
                .ok_or(FloatEnclosureDecline::ExactIntermediateBoundExceeded)?;
            term_ranges.push(r);
        }
        if let Some(vals) = non_zero {
            pair_cells.insert(pair, vals);
        }
    }

    if !matches!(sum_rule, InnerSumRuleResolved::ExactDyadicF64Once) && abs_sum > MAX_EXACT_BINARY64_U128 {
        return Err(FloatEnclosureDecline::ExactIntermediateBoundExceeded);
    }
    check_sum_tree_ranges(&term_ranges, sum_rule, 0, score_scale_exp, &mut max_direct_abs)?;

    assemble_enclosure_plan(
        contract,
        descriptor,
        safety,
        split_depth,
        direction,
        score_scale_exp,
        score_scale_exp,
        score_scale_exp,
        max_direct_abs,
        const_cell,
        unary_cells,
        pair_cells,
        input.provenance.clone(),
    )
}

#[allow(dead_code)]
impl FloatEnclosurePlan {
    /// Return the configured split depth of the underlying conservative prefix-bound table.
    #[must_use]
    pub const fn split_depth(&self) -> usize {
        self.prefix_table.plan.split_depth
    }

    /// Return the extremum direction (`Min` or `Max`) this plan encloses.
    #[must_use]
    pub const fn direction(&self) -> ExtremumDirection {
        self.prefix_table.plan.direction
    }

    pub(super) fn layout(&self) -> &FactorTableLayout {
        &self.layout
    }

    pub(super) fn cells(&self) -> &[i128] {
        &self.cells
    }

    /// Enclose the exact factored point score for full coordinates `axis_indices`.
    #[must_use]
    pub fn enclose_point(&self, axis_indices: &[u64]) -> EnclosureOutcome {
        let rank = self.layout.extents.len();
        if axis_indices.len() != rank {
            return EnclosureOutcome::Unknown(EnclosureUnknownReason::RankMismatch {
                expected: rank,
                actual: axis_indices.len(),
            });
        }
        for (axis, &pos) in axis_indices.iter().enumerate() {
            let extent = self.layout.extents[axis];
            if pos >= extent {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::PositionOutOfBounds {
                    axis,
                    position: pos,
                    extent,
                });
            }
        }
        let Ok(const_idx) = usize::try_from(self.layout.constant.offset_cells) else {
            return EnclosureOutcome::Unknown(EnclosureUnknownReason::CellAccessFailed);
        };
        let Some(&const_val) = self.cells.get(const_idx) else {
            return EnclosureOutcome::Unknown(EnclosureUnknownReason::CellAccessFailed);
        };
        let mut total = const_val;

        for &axis in self.layout.unary.keys() {
            let Ok(cell_idx_u64) = self.layout.unary_cell_index(axis, axis_indices[axis]) else {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::CellAccessFailed);
            };
            let Ok(cell_idx) = usize::try_from(cell_idx_u64) else {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::CellAccessFailed);
            };
            let Some(&val) = self.cells.get(cell_idx) else {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::CellAccessFailed);
            };
            let Some(next) = total.checked_add(val) else {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::PointArithmeticOverflow);
            };
            total = next;
        }

        for &(left, right) in self.layout.pairs.keys() {
            let Ok(cell_idx_u64) = self
                .layout
                .pair_cell_index(left, axis_indices[left], right, axis_indices[right])
            else {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::CellAccessFailed);
            };
            let Ok(cell_idx) = usize::try_from(cell_idx_u64) else {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::CellAccessFailed);
            };
            let Some(&val) = self.cells.get(cell_idx) else {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::CellAccessFailed);
            };
            let Some(next) = total.checked_add(val) else {
                return EnclosureOutcome::Unknown(EnclosureUnknownReason::PointArithmeticOverflow);
            };
            total = next;
        }

        let extra_ulps = self
            .limits
            .table_construction_error_units
            .saturating_add(self.limits.summation_error_units);
        let Some(base) = outward_from_scaled_i128(total, self.limits.score_scale_exp) else {
            return EnclosureOutcome::Unknown(EnclosureUnknownReason::ConversionNonFiniteOrSubnormal);
        };
        match widen_outward_ulps(base, extra_ulps) {
            Some(interval) => EnclosureOutcome::Enclosed(interval),
            None => EnclosureOutcome::Unknown(EnclosureUnknownReason::ConversionNonFiniteOrSubnormal),
        }
    }

    /// Enclose the conservative prefix bound for `prefix_indices[0..split_depth]`.
    #[must_use]
    pub fn enclose_prefix(&self, prefix_indices: &[u64]) -> EnclosureOutcome {
        match self.prefix_table.evaluate_prefix_bound(prefix_indices) {
            Ok(PrefixBoundEvaluation::EmptySuffix) => EnclosureOutcome::EmptySuffix,
            Ok(PrefixBoundEvaluation::Bounded(breakdown)) => {
                let extra_ulps = self
                    .limits
                    .table_construction_error_units
                    .saturating_add(self.limits.summation_error_units)
                    .saturating_add(self.limits.bound_evaluation_error_units);
                let Some(base) = outward_from_scaled_i128(breakdown.total_bound, self.limits.score_scale_exp) else {
                    return EnclosureOutcome::Unknown(EnclosureUnknownReason::ConversionNonFiniteOrSubnormal);
                };
                match widen_outward_ulps(base, extra_ulps) {
                    Some(interval) => EnclosureOutcome::Enclosed(interval),
                    None => EnclosureOutcome::Unknown(EnclosureUnknownReason::ConversionNonFiniteOrSubnormal),
                }
            }
            Err(decline) => EnclosureOutcome::Unknown(EnclosureUnknownReason::PrefixEvaluationFailed(decline)),
        }
    }
}

/// Decide conservative floating-point prefix pruning against `incumbent_score`.
///
/// Only strict inequality (`enclosure.lo > incumbent` for `Min`, `enclosure.hi < incumbent` for
/// `Max`) with a finite incumbent eliminates the prefix. Equalities, boundary touches, `NaN` or
/// nonfinite incumbents, missing incumbents, and `Unknown` enclosures never prune.
#[allow(dead_code)]
#[must_use]
pub fn decide_float_prefix_pruning(
    enclosure: &EnclosureOutcome,
    incumbent_score: Option<f64>,
    direction: ExtremumDirection,
) -> FloatPruneDecision {
    match enclosure {
        EnclosureOutcome::EmptySuffix => FloatPruneDecision::EmptySuffix,
        EnclosureOutcome::Unknown(_) => FloatPruneDecision::UnknownKeep,
        EnclosureOutcome::Enclosed(interval) => {
            if !interval.lo.is_finite() || !interval.hi.is_finite() || interval.lo > interval.hi {
                return FloatPruneDecision::UnknownKeep;
            }
            let Some(incumbent) = incumbent_score else {
                return FloatPruneDecision::Unseeded;
            };
            if !incumbent.is_finite() {
                return FloatPruneDecision::Keep;
            }
            let can_prune = match direction {
                ExtremumDirection::Min => interval.lo > incumbent,
                ExtremumDirection::Max => interval.hi < incumbent,
            };
            if can_prune {
                FloatPruneDecision::EliminateStrict
            } else {
                FloatPruneDecision::Keep
            }
        }
    }
}
