//! Strict, zero-permission-broadening host floating-point planner wiring `#3094` -> `#3095` -> `#3096` -> `#3097`.
//!
//! Admits only pure `f64` sum-of-squared-affine expressions over concrete `SpaceAxisValue::FloatBits`
//! axes with proven dyadic enclosure bounds and bounded-memory direct-replay refinement. Any narrow
//! intermediate store, non-finite/subnormal value, non-dyadic or out-of-range constant, dynamic
//! runtime parameter, unsupported expression, or budget excess declines cleanly to ordinary direct lowering.

use super::super::ReductionExpr;
use super::candidate::{ExtremumDirection, NumericArithmeticPolicy, SpaceExtremumCandidate, body_has_effects};
use super::float_contract::{
    FloatArithOp, FloatContractDecline, FloatContractionPolicy, FloatDeterminismMode, FloatEvalContext,
    FloatEvaluationContract, FloatExceptionalRiskKind, FloatRoundingBoundary, FloatScalarWidth, FloatTargetKind,
    FloatUnsupportedOpKind,
};
use super::float_enclosure::{
    FloatAffineRow, FloatAffineRowProblem, FloatEnclosureDecline, FloatEnclosurePlan, MAX_DYADIC_SCALE_EXP,
    MAX_SCORE_SCALE_EXP, prove_host_float_enclosure,
};
use super::float_refine::FloatRefinementMode;
use super::float_screen::{
    FixedPointScale, FixedPointScreenConfig, FixedPointScreenPlan, ScreenCarrierWidth, ScreeningCenteringMode,
};
use super::normalize::TermProvenance;
use super::plan::{
    HostPlanConfig, HostPlanDeclineReason, PeakScratchEstimate, is_pure_identity_expr_with_types,
    plan_host_factor_layout,
};
use super::range_proof::{ExactIntRange, ProvenIntWidth};
use super::safety::SpaceSafetyReport;
use crate::lower::FunctionBuilder;
use crate::lower::context::FrozenDeclarationMaps;
use crate::lower::space::SpaceLoweringDescriptor;
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirFunction, HirLiteral, HirParamMode, HirStatement, HirStatementKind, HirUnOp,
};
use radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP;
use radix_types::{
    NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisValue, SpaceDomainSpec, SpaceRef, Type, TypeId, TypeTable,
};
use std::collections::BTreeMap;

/// Exact integer bound (`2^53`) within which IEEE-754 `binary64` values represent integers exactly.
const MAX_EXACT_BINARY64_U64: u64 = 1_u64 << 53;
const MAX_EXACT_BINARY64_U128: u128 = 1_u128 << 53;

/// Minimum product magnitude (`2^-969`) for FMA exactness verification.
const FMA_EXACTNESS_MIN_ABS: f64 = f64::from_bits((1023_u64 - 969_u64) << 52);

/// Maximum traversal depth and node budget for source float quadratic extraction.
const MAX_EXTRACT_NODES: usize = 2048;
const MAX_EXTRACT_CALL_DEPTH: usize = 8;
const MAX_EXTRACT_ROWS: usize = 128;

/// Structured fail-closed decline reason when host floating-point refinement cannot apply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FloatHostPlanDecline {
    UnsupportedContract(String),
    NarrowIntermediateStore,
    NonFiniteOrSubnormal,
    OutOfProvedRangeOrNonDyadic,
    UnsupportedExpression,
    SafetyNotAdmitted,
    ScratchBudgetExceeded { required_bytes: u64, budget_bytes: u64 },
    BelowSplitThreshold,
    LoweringFailed,
}

impl FloatHostPlanDecline {
    /// Stable kebab-case representation for CLI/JSON reporting.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::UnsupportedContract(_) => "unsupported-float-contract",
            Self::NarrowIntermediateStore => "narrow-intermediate-store",
            Self::NonFiniteOrSubnormal => "non-finite-or-subnormal",
            Self::OutOfProvedRangeOrNonDyadic => "out-of-proved-range-or-non-dyadic",
            Self::UnsupportedExpression => "unsupported-float-expression",
            Self::SafetyNotAdmitted => "unproven-trap",
            Self::ScratchBudgetExceeded { .. } => "scratch-budget-exceeded",
            Self::BelowSplitThreshold => "below-split-threshold",
            Self::LoweringFailed => "lowering-precondition-failed",
        }
    }

    /// Human-readable explanation of this float planning decline.
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::UnsupportedContract(reason) => format!("unsupported float evaluation contract: {reason}"),
            Self::NarrowIntermediateStore => {
                "narrow floating-point intermediate or return store requires direct evaluation".to_owned()
            }
            Self::NonFiniteOrSubnormal => {
                "non-finite or subnormal floating-point input or literal requires direct evaluation".to_owned()
            }
            Self::OutOfProvedRangeOrNonDyadic => {
                "floating-point value is non-dyadic or exceeds proved binary64 range".to_owned()
            }
            Self::UnsupportedExpression => {
                "expression is outside pure f64 sum-of-squared-affine float refinement".to_owned()
            }
            Self::SafetyNotAdmitted => "safety not unconditionally admitted for float refinement".to_owned(),
            Self::ScratchBudgetExceeded { required_bytes, budget_bytes } => {
                format!("required float refinement scratch {required_bytes} bytes exceeds budget {budget_bytes} bytes")
            }
            Self::BelowSplitThreshold => {
                "space rank, outer extent, or capacity is below float refinement split threshold".to_owned()
            }
            Self::LoweringFailed => "host float refinement lowering precondition failed".to_owned(),
        }
    }
}

/// Extracted pure `f64` sum-of-squared-affine source representation.
#[derive(Debug, Clone, PartialEq)]
pub struct FloatQuadraticSource {
    pub axis_values: Vec<Vec<f64>>,
    pub scalar_constant: f64,
    pub rows: Vec<FloatAffineRow>,
}

impl FloatQuadraticSource {
    /// Convert into [`FloatAffineRowProblem`] for Phase 5.2 enclosure proving.
    #[must_use]
    pub fn into_problem(self) -> FloatAffineRowProblem {
        FloatAffineRowProblem { axis_values: self.axis_values, scalar_constant: self.scalar_constant, rows: self.rows }
    }
}

/// Verified host floating-point refinement plan combining `#3094`–`#3097`.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct HostFloatSpacePlan {
    pub contract: FloatEvaluationContract,
    pub problem: FloatAffineRowProblem,
    pub enclosure: FloatEnclosurePlan,
    pub screen: Option<FixedPointScreenPlan>,
    pub split_depth: usize,
    pub peak_scratch: PeakScratchEstimate,
    pub row_extrema_bytes: u64,
    pub total_scratch_bytes: u64,
}

impl HostFloatSpacePlan {
    /// Return the selected Phase 5.4 refinement mode referencing either the fixed-point screen
    /// or the unscreened outward enclosure plan.
    #[must_use]
    pub fn refinement_mode(&self) -> FloatRefinementMode<'_> {
        match &self.screen {
            Some(screen) => FloatRefinementMode::FixedPointScreened(screen),
            None => FloatRefinementMode::Unscreened(&self.enclosure),
        }
    }

    /// Return `(unary_term_count, pair_term_count)` of the planned factor layout.
    #[must_use]
    pub fn factor_term_counts(&self) -> (usize, usize) {
        let layout = self.enclosure.layout();
        (layout.unary.len(), layout.pairs.len())
    }
}

/// Check that `value` is finite, normal-or-zero, dyadic within `MAX_DYADIC_SCALE_EXP`, and
/// within the `[-2^53, 2^53]` exact integer envelope.
fn check_dyadic_f64(value: f64) -> Result<f64, FloatHostPlanDecline> {
    if !value.is_finite() {
        return Err(FloatHostPlanDecline::NonFiniteOrSubnormal);
    }
    if value == 0.0 {
        return Ok(value);
    }
    if value.is_subnormal() {
        return Err(FloatHostPlanDecline::NonFiniteOrSubnormal);
    }
    let bits = value.to_bits();
    let raw_exp = i32::try_from((bits >> 52) & 0x7ff).map_err(|_| FloatHostPlanDecline::NonFiniteOrSubnormal)? - 1023;
    let mant = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let tz = mant.trailing_zeros();
    let odd_mant = mant >> tz;
    let tz_i32 = i32::try_from(tz).map_err(|_| FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
    let frac_bits = (52 - tz_i32) - raw_exp;
    if frac_bits > i32::from(MAX_DYADIC_SCALE_EXP) || raw_exp > 53 || (raw_exp == 53 && odd_mant > 1) {
        return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
    }
    Ok(value)
}

fn checked_dyadic_add(lhs: f64, rhs: f64) -> Result<f64, FloatHostPlanDecline> {
    let a = check_dyadic_f64(lhs)?;
    let b = check_dyadic_f64(rhs)?;
    let sum = a + b;
    let checked = check_dyadic_f64(sum)?;
    if sum == 0.0 {
        return Ok(0.0);
    }
    if a.abs() <= f64::MAX * 0.5 && b.abs() <= f64::MAX * 0.5 {
        let v = sum - a;
        let err = (a - (sum - v)) + (b - v);
        if err != 0.0 {
            return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
        }
    }
    Ok(checked)
}

fn checked_dyadic_mul(lhs: f64, rhs: f64) -> Result<f64, FloatHostPlanDecline> {
    let a = check_dyadic_f64(lhs)?;
    let b = check_dyadic_f64(rhs)?;
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let prod = a * b;
    let checked = check_dyadic_f64(prod)?;
    if prod.abs() < FMA_EXACTNESS_MIN_ABS || a.mul_add(b, -prod) != 0.0 {
        return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
    }
    Ok(checked)
}

fn is_plain_f64_type(types: &TypeTable, ty: TypeId) -> Result<bool, FloatHostPlanDecline> {
    let mut current = types.peel_access_marker(ty).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => {
                return Ok(true);
            }
            Type::SizedNumeric(Primitive::Float, width) if width.is_float() => {
                return Err(FloatHostPlanDecline::NarrowIntermediateStore);
            }
            Type::PolicyFloat(..) | Type::RangedFloat { .. } | Type::SymbolicFloat { .. } => {
                return Err(FloatHostPlanDecline::UnsupportedContract(
                    "policy, ranged, or symbolic float type is not admitted".to_owned(),
                ));
            }
            _ => return Ok(false),
        }
    }
}

fn require_f64_type(types: &TypeTable, ty: Option<TypeId>) -> Result<(), FloatHostPlanDecline> {
    let Some(ty) = ty else {
        return Err(FloatHostPlanDecline::UnsupportedExpression);
    };
    if is_plain_f64_type(types, ty)? {
        Ok(())
    } else {
        Err(FloatHostPlanDecline::UnsupportedExpression)
    }
}

fn validate_contract_for_host_plan(contract: &FloatEvaluationContract) -> Result<(), FloatHostPlanDecline> {
    if !matches!(contract.policy.target, FloatTargetKind::HostClif) || contract.policy.is_device_callable {
        return Err(FloatHostPlanDecline::UnsupportedContract(
            "non-host evaluation target".to_owned(),
        ));
    }
    if contract.policy.default_contraction != FloatContractionPolicy::ExplicitFmaOnly {
        return Err(FloatHostPlanDecline::UnsupportedContract(
            "implicit FMA contraction not allowed".to_owned(),
        ));
    }
    if contract.term_width != FloatScalarWidth::F64 || contract.result_width != FloatScalarWidth::F64 {
        return Err(FloatHostPlanDecline::NarrowIntermediateStore);
    }
    if !contract.unsupported_ops.is_empty() {
        return Err(FloatHostPlanDecline::UnsupportedExpression);
    }
    for operand in &contract.operand_widths {
        if operand.width != FloatScalarWidth::F64 {
            return Err(FloatHostPlanDecline::NarrowIntermediateStore);
        }
        if operand.policy.is_some() || operand.ranged {
            return Err(FloatHostPlanDecline::UnsupportedContract(
                "policy or ranged float operand".to_owned(),
            ));
        }
    }
    for boundary in &contract.rounding_boundaries {
        match boundary {
            FloatRoundingBoundary::IntermediateStore { from_width, store_width, .. }
            | FloatRoundingBoundary::ReturnStore { from_width, store_width, .. } => {
                if *from_width != FloatScalarWidth::F64 || *store_width != FloatScalarWidth::F64 {
                    return Err(FloatHostPlanDecline::NarrowIntermediateStore);
                }
            }
            FloatRoundingBoundary::Conversion { from_width, to_width, .. } => {
                if *from_width != FloatScalarWidth::F64 || *to_width != FloatScalarWidth::F64 {
                    return Err(FloatHostPlanDecline::NarrowIntermediateStore);
                }
            }
            FloatRoundingBoundary::ArithmeticOp { op, eval_width, contraction, .. } => {
                if *eval_width != FloatScalarWidth::F64 {
                    return Err(FloatHostPlanDecline::NarrowIntermediateStore);
                }
                if !matches!(
                    op,
                    FloatArithOp::Add | FloatArithOp::Sub | FloatArithOp::Mul | FloatArithOp::Neg
                ) {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                if *contraction != FloatContractionPolicy::ExplicitFmaOnly {
                    return Err(FloatHostPlanDecline::UnsupportedContract(
                        "unexpected contraction policy".to_owned(),
                    ));
                }
            }
            FloatRoundingBoundary::InnerSum { term_width, accumulator_width, .. } => {
                if *term_width != FloatScalarWidth::F64 || *accumulator_width != FloatScalarWidth::F64 {
                    return Err(FloatHostPlanDecline::NarrowIntermediateStore);
                }
                return Err(FloatHostPlanDecline::UnsupportedExpression);
            }
            FloatRoundingBoundary::ComparisonBoundary { compared_width, unrounded_host_widened, .. } => {
                if *compared_width != FloatScalarWidth::F64 || *unrounded_host_widened {
                    return Err(FloatHostPlanDecline::NarrowIntermediateStore);
                }
            }
        }
    }
    for risk in &contract.exceptional_value_risks {
        match risk.kind {
            FloatExceptionalRiskKind::DivisionOrMod => return Err(FloatHostPlanDecline::UnsupportedExpression),
            FloatExceptionalRiskKind::PolicyFloatTrapOrSaturate => {
                return Err(FloatHostPlanDecline::UnsupportedContract(
                    "policy float trap or saturate".to_owned(),
                ));
            }
            FloatExceptionalRiskKind::PotentialSubnormalOrUnderflow => {
                return Err(FloatHostPlanDecline::NonFiniteOrSubnormal);
            }
            FloatExceptionalRiskKind::PotentialNan
            | FloatExceptionalRiskKind::PotentialInfinity
            | FloatExceptionalRiskKind::SignedZeroSensitive => {}
        }
    }
    Ok(())
}

fn map_contract_decline(decline: FloatContractDecline) -> FloatHostPlanDecline {
    match decline {
        FloatContractDecline::SafetyNotAdmitted(_) => FloatHostPlanDecline::SafetyNotAdmitted,
        FloatContractDecline::UnsupportedOperation { kind, .. } => match kind {
            FloatUnsupportedOpKind::BitwiseOrReinterpret => {
                FloatHostPlanDecline::UnsupportedContract("bitwise or reinterpret cast".to_owned())
            }
            FloatUnsupportedOpKind::TranscendentalOrMathMethod
            | FloatUnsupportedOpKind::OpaqueOrEffectfulCall
            | FloatUnsupportedOpKind::UnsupportedExpression
            | FloatUnsupportedOpKind::UnsupportedControlFlow => FloatHostPlanDecline::UnsupportedExpression,
        },
        FloatContractDecline::UnsupportedFloatWidth(_) => {
            FloatHostPlanDecline::UnsupportedContract("unsupported float width".to_owned())
        }
        other => FloatHostPlanDecline::UnsupportedContract(format!("{other:?}")),
    }
}

fn map_enclosure_decline(decline: FloatEnclosureDecline) -> FloatHostPlanDecline {
    match decline {
        FloatEnclosureDecline::NarrowIntermediateRounding => FloatHostPlanDecline::NarrowIntermediateStore,
        FloatEnclosureDecline::DeviceFloatDeferred
        | FloatEnclosureDecline::UnsupportedPolicy
        | FloatEnclosureDecline::UnsupportedContractOp
        | FloatEnclosureDecline::DirectionMismatch => FloatHostPlanDecline::UnsupportedContract(format!("{decline:?}")),
        FloatEnclosureDecline::MaskedReadRequiresGuard | FloatEnclosureDecline::SafetyNotAdmitted(_) => {
            FloatHostPlanDecline::SafetyNotAdmitted
        }
        FloatEnclosureDecline::NonFiniteInput | FloatEnclosureDecline::SubnormalNotAdmitted => {
            FloatHostPlanDecline::NonFiniteOrSubnormal
        }
        FloatEnclosureDecline::ScalingOverflowOrNonDyadic | FloatEnclosureDecline::ExactIntermediateBoundExceeded => {
            FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic
        }
        FloatEnclosureDecline::RankMismatch { .. }
        | FloatEnclosureDecline::ExtentMismatch { .. }
        | FloatEnclosureDecline::AxisOutOfRange { .. }
        | FloatEnclosureDecline::PositionOutOfBounds { .. }
        | FloatEnclosureDecline::LayoutMismatch
        | FloatEnclosureDecline::PrefixBoundFailed(_)
        | FloatEnclosureDecline::DirectEvalFailed(_) => FloatHostPlanDecline::LoweringFailed,
    }
}

#[derive(Clone)]
struct AffineForm {
    constant: f64,
    coeffs: BTreeMap<usize, f64>,
    provenance: Option<TermProvenance>,
}

impl AffineForm {
    const fn constant(value: f64, prov: TermProvenance) -> Self {
        Self { constant: value, coeffs: BTreeMap::new(), provenance: Some(prov) }
    }

    fn axis(axis_index: usize, prov: TermProvenance) -> Self {
        Self { constant: 0.0, coeffs: BTreeMap::from([(axis_index, 1.0)]), provenance: Some(prov) }
    }

    fn as_constant(&self) -> Option<f64> {
        self.coeffs.is_empty().then_some(self.constant)
    }

    fn neg(&self, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        let constant = if self.constant == 0.0 { 0.0 } else { -self.constant };
        let mut coeffs = BTreeMap::new();
        for (&axis, &c) in &self.coeffs {
            coeffs.insert(axis, if c == 0.0 { 0.0 } else { -c });
        }
        Ok(Self { constant, coeffs, provenance: self.provenance.or(Some(prov)) })
    }

    fn add_or_sub(&self, other: &Self, subtract: bool, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        let rhs_const = if subtract { -other.constant } else { other.constant };
        let constant = checked_dyadic_add(self.constant, rhs_const)?;
        let mut coeffs = BTreeMap::new();
        for (&axis, &lc) in &self.coeffs {
            let rc = other.coeffs.get(&axis).copied().unwrap_or(0.0);
            let r_signed = if subtract { -rc } else { rc };
            let sum = checked_dyadic_add(lc, r_signed)?;
            if sum != 0.0 {
                coeffs.insert(axis, sum);
            }
        }
        for (&axis, &rc) in &other.coeffs {
            if !self.coeffs.contains_key(&axis) {
                let r_signed = if subtract { -rc } else { rc };
                if r_signed != 0.0 {
                    coeffs.insert(axis, r_signed);
                }
            }
        }
        Ok(Self { constant, coeffs, provenance: self.provenance.or(other.provenance).or(Some(prov)) })
    }

    fn scale(&self, factor: f64, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        let f = check_dyadic_f64(factor)?;
        if f == 0.0 {
            return Ok(Self::constant(0.0, prov));
        }
        let constant = checked_dyadic_mul(self.constant, f)?;
        let mut coeffs = BTreeMap::new();
        for (&axis, &c) in &self.coeffs {
            let scaled = checked_dyadic_mul(c, f)?;
            if scaled != 0.0 {
                coeffs.insert(axis, scaled);
            }
        }
        Ok(Self { constant, coeffs, provenance: self.provenance.or(Some(prov)) })
    }

    fn proportional_ratio(&self, other: &Self) -> Option<f64> {
        if self.coeffs.len() != other.coeffs.len() {
            return None;
        }
        let mut anchor: Option<(f64, f64)> = None;
        for (&axis, &rc) in &other.coeffs {
            let &lc = self.coeffs.get(&axis)?;
            if rc == 0.0 {
                return None;
            }
            if anchor.is_none() {
                anchor = Some((lc, rc));
            }
        }
        let (l_anchor, r_anchor) = anchor?;
        let ratio = l_anchor / r_anchor;
        if check_dyadic_f64(ratio).is_err() {
            return None;
        }
        if checked_dyadic_mul(ratio, other.constant).ok() != Some(self.constant) {
            return None;
        }
        for (&axis, &rc) in &other.coeffs {
            let lc = self.coeffs.get(&axis).copied().unwrap_or(0.0);
            if checked_dyadic_mul(ratio, rc).ok() != Some(lc) {
                return None;
            }
        }
        Some(ratio)
    }

    fn to_row(&self, weight: f64, prov: TermProvenance) -> FloatAffineRow {
        FloatAffineRow {
            weight,
            constant: self.constant,
            axis_coeffs: self.coeffs.iter().map(|(&axis, &c)| (axis, c)).collect(),
            provenance: Some(self.provenance.unwrap_or(prov)),
        }
    }
}

#[derive(Clone)]
enum ExtractedFloatExpr {
    Affine(AffineForm),
    QuadSum {
        scalar_constant: f64,
        rows: Vec<FloatAffineRow>,
    },
}

impl ExtractedFloatExpr {
    fn neg(&self, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        match self {
            Self::Affine(a) => Ok(Self::Affine(a.neg(prov)?)),
            Self::QuadSum { scalar_constant, rows } => {
                let sc = if *scalar_constant == 0.0 {
                    0.0
                } else {
                    -*scalar_constant
                };
                let negated_rows = rows
                    .iter()
                    .map(|row| FloatAffineRow {
                        weight: if row.weight == 0.0 { 0.0 } else { -row.weight },
                        constant: row.constant,
                        axis_coeffs: row.axis_coeffs.clone(),
                        provenance: row.provenance,
                    })
                    .collect();
                Ok(Self::QuadSum { scalar_constant: sc, rows: negated_rows })
            }
        }
    }

    fn add_or_sub(&self, other: &Self, subtract: bool, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        match (self, other) {
            (Self::Affine(l), Self::Affine(r)) => Ok(Self::Affine(l.add_or_sub(r, subtract, prov)?)),
            (Self::QuadSum { scalar_constant, rows }, Self::Affine(r)) => {
                let Some(rc) = r.as_constant() else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                let rhs = if subtract { -rc } else { rc };
                let sc = checked_dyadic_add(*scalar_constant, rhs)?;
                Ok(Self::QuadSum { scalar_constant: sc, rows: rows.clone() })
            }
            (Self::Affine(l), Self::QuadSum { scalar_constant, rows }) => {
                let Some(lc) = l.as_constant() else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                let rhs = if subtract { -*scalar_constant } else { *scalar_constant };
                let sc = checked_dyadic_add(lc, rhs)?;
                let mut out_rows = rows.clone();
                if subtract {
                    for row in &mut out_rows {
                        row.weight = if row.weight == 0.0 { 0.0 } else { -row.weight };
                    }
                }
                Ok(Self::QuadSum { scalar_constant: sc, rows: out_rows })
            }
            (
                Self::QuadSum { scalar_constant: l_sc, rows: l_rows },
                Self::QuadSum { scalar_constant: r_sc, rows: r_rows },
            ) => {
                if l_rows.len().saturating_add(r_rows.len()) > MAX_EXTRACT_ROWS {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let rhs_sc = if subtract { -*r_sc } else { *r_sc };
                let sc = checked_dyadic_add(*l_sc, rhs_sc)?;
                let mut rows = l_rows.clone();
                for r in r_rows {
                    rows.push(FloatAffineRow {
                        weight: if subtract && r.weight != 0.0 {
                            -r.weight
                        } else {
                            r.weight
                        },
                        constant: r.constant,
                        axis_coeffs: r.axis_coeffs.clone(),
                        provenance: r.provenance,
                    });
                }
                Ok(Self::QuadSum { scalar_constant: sc, rows })
            }
        }
    }

    fn mul(&self, other: &Self, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        match (self, other) {
            (Self::Affine(l), Self::Affine(r)) => {
                if let Some(lc) = l.as_constant() {
                    return Ok(Self::Affine(r.scale(lc, prov)?));
                }
                if let Some(rc) = r.as_constant() {
                    return Ok(Self::Affine(l.scale(rc, prov)?));
                }
                if let Some(ratio) = l.proportional_ratio(r) {
                    return Ok(Self::QuadSum { scalar_constant: 0.0, rows: vec![r.to_row(ratio, prov)] });
                }
                if let Some(ratio) = r.proportional_ratio(l) {
                    return Ok(Self::QuadSum { scalar_constant: 0.0, rows: vec![l.to_row(ratio, prov)] });
                }
                Err(FloatHostPlanDecline::UnsupportedExpression)
            }
            (Self::Affine(l), Self::QuadSum { scalar_constant, rows }) => {
                let Some(w) = l.as_constant() else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                if *scalar_constant != 0.0 || rows.len() != 1 {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let new_weight = checked_dyadic_mul(w, rows[0].weight)?;
                let mut scaled = rows.clone();
                scaled[0].weight = new_weight;
                Ok(Self::QuadSum { scalar_constant: 0.0, rows: scaled })
            }
            (Self::QuadSum { scalar_constant, rows }, Self::Affine(r)) => {
                let Some(w) = r.as_constant() else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                if *scalar_constant != 0.0 || rows.len() != 1 {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let new_weight = checked_dyadic_mul(rows[0].weight, w)?;
                let mut scaled = rows.clone();
                scaled[0].weight = new_weight;
                Ok(Self::QuadSum { scalar_constant: 0.0, rows: scaled })
            }
            (Self::QuadSum { .. }, Self::QuadSum { .. }) => Err(FloatHostPlanDecline::UnsupportedExpression),
        }
    }

    fn into_problem_parts(self) -> Result<(f64, Vec<FloatAffineRow>), FloatHostPlanDecline> {
        match self {
            Self::QuadSum { scalar_constant, rows } => Ok((scalar_constant, rows)),
            Self::Affine(a) => match a.as_constant() {
                Some(c) => Ok((c, Vec::new())),
                None => Err(FloatHostPlanDecline::UnsupportedExpression),
            },
        }
    }
}

/// Exact scaled dyadic interval `[range.lo * 2^{-scale_exp}, range.hi * 2^{-scale_exp}]`
/// tracked in actual source AST evaluation order before any algebraic rewrite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExactDyadicRange {
    scale_exp: u16,
    range: ExactIntRange,
}

impl ExactDyadicRange {
    fn from_f64(value: f64) -> Result<Self, FloatHostPlanDecline> {
        let checked = check_dyadic_f64(value)?;
        if checked == 0.0 {
            return Ok(Self { scale_exp: 0, range: ExactIntRange::singleton(0) });
        }
        let bits = checked.to_bits();
        let negative = (bits >> 63) != 0;
        let raw_exp =
            i32::try_from((bits >> 52) & 0x7ff).map_err(|_| FloatHostPlanDecline::NonFiniteOrSubnormal)? - 1023;
        let mant = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
        let tz = mant.trailing_zeros();
        let odd_mant = mant >> tz;
        let tz_i32 = i32::try_from(tz).map_err(|_| FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
        let frac_bits = (52 - tz_i32) - raw_exp;
        let (scale_exp, mag) = if frac_bits <= 0 {
            let shift = u32::try_from(-frac_bits).map_err(|_| FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
            let shifted = i128::from(odd_mant)
                .checked_shl(shift)
                .ok_or(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
            (0_u16, shifted)
        } else {
            let s = u16::try_from(frac_bits).map_err(|_| FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
            if s > MAX_SCORE_SCALE_EXP {
                return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
            }
            (s, i128::from(odd_mant))
        };
        if mag.unsigned_abs() > MAX_EXACT_BINARY64_U128 {
            return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
        }
        let signed = if negative { -mag } else { mag };
        Ok(Self { scale_exp, range: ExactIntRange::singleton(signed) })
    }

    fn from_exact_int(value: i128) -> Result<Self, FloatHostPlanDecline> {
        if value.unsigned_abs() > MAX_EXACT_BINARY64_U128 {
            return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
        }
        Ok(Self { scale_exp: 0, range: ExactIntRange::singleton(value) })
    }

    fn shift_range_left(range: ExactIntRange, shift: u16) -> Option<ExactIntRange> {
        if shift == 0 {
            return Some(range);
        }
        let shift_u32 = u32::from(shift);
        if shift_u32 >= 127 {
            if range.lo == 0 && range.hi == 0 {
                return Some(range);
            }
            return None;
        }
        let factor = 1_i128.checked_shl(shift_u32)?;
        range.checked_scale_const(factor)
    }

    fn align(self, other: Self) -> Result<(u16, ExactIntRange, ExactIntRange), FloatHostPlanDecline> {
        let common = self.scale_exp.max(other.scale_exp);
        if common > MAX_SCORE_SCALE_EXP {
            return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
        }
        let l = Self::shift_range_left(self.range, common - self.scale_exp)
            .ok_or(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
        let r = Self::shift_range_left(other.range, common - other.scale_exp)
            .ok_or(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
        Ok((common, l, r))
    }

    fn from_axis_values(values: &[f64]) -> Result<Self, FloatHostPlanDecline> {
        let Some((first, rest)) = values.split_first() else {
            return Ok(Self { scale_exp: 0, range: ExactIntRange::singleton(0) });
        };
        let mut acc = Self::from_f64(*first)?;
        for &val in rest {
            let next = Self::from_f64(val)?;
            let (scale_exp, l, r) = acc.align(next)?;
            acc = Self { scale_exp, range: ExactIntRange::hull(l, r) };
        }
        Ok(acc)
    }

    fn normalize_singleton(self) -> Self {
        if self.range.lo == 0 && self.range.hi == 0 {
            return Self { scale_exp: 0, range: ExactIntRange::singleton(0) };
        }
        if self.range.lo != self.range.hi || self.scale_exp == 0 {
            return self;
        }
        let val = self.range.lo;
        let tz = val.unsigned_abs().trailing_zeros();
        let drop = tz.min(u32::from(self.scale_exp));
        if drop == 0 {
            return self;
        }
        let shifted = val >> drop;
        let new_scale = self.scale_exp - u16::try_from(drop).unwrap_or(self.scale_exp);
        Self { scale_exp: new_scale, range: ExactIntRange::singleton(shifted) }
    }

    fn require_exact_binary64(self) -> Result<Self, FloatHostPlanDecline> {
        let norm = self.normalize_singleton();
        if norm.scale_exp > MAX_SCORE_SCALE_EXP {
            return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
        }
        let peak = norm
            .range
            .lo
            .unsigned_abs()
            .max(norm.range.hi.unsigned_abs());
        if peak > MAX_EXACT_BINARY64_U128 {
            return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
        }
        Ok(norm)
    }

    fn neg(self) -> Result<Self, FloatHostPlanDecline> {
        let range = self
            .range
            .checked_neg()
            .ok_or(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
        Self { scale_exp: self.scale_exp, range }.require_exact_binary64()
    }

    fn add_or_sub(self, other: Self, subtract: bool) -> Result<Self, FloatHostPlanDecline> {
        let (scale_exp, l, r) = self.align(other)?;
        let range = if subtract { l.checked_sub(r) } else { l.checked_add(r) }
            .ok_or(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
        Self { scale_exp, range }.require_exact_binary64()
    }

    fn mul(self, other: Self) -> Result<Self, FloatHostPlanDecline> {
        let scale_exp = self
            .scale_exp
            .checked_add(other.scale_exp)
            .filter(|&s| s <= MAX_SCORE_SCALE_EXP)
            .ok_or(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
        let range = self
            .range
            .checked_mul(other.range)
            .ok_or(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic)?;
        Self { scale_exp, range }.require_exact_binary64()
    }
}

#[derive(Clone)]
struct ExtractedValue {
    expr: ExtractedFloatExpr,
    dyadic: ExactDyadicRange,
}

impl ExtractedValue {
    fn neg(&self, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        let dyadic = self.dyadic.neg()?;
        let expr = self.expr.neg(prov)?;
        Ok(Self { expr, dyadic })
    }

    fn add_or_sub(&self, other: &Self, subtract: bool, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        let dyadic = self.dyadic.add_or_sub(other.dyadic, subtract)?;
        let expr = self.expr.add_or_sub(&other.expr, subtract, prov)?;
        Ok(Self { expr, dyadic })
    }

    fn mul(&self, other: &Self, prov: TermProvenance) -> Result<Self, FloatHostPlanDecline> {
        let dyadic = self.dyadic.mul(other.dyadic)?;
        let expr = self.expr.mul(&other.expr, prov)?;
        Ok(Self { expr, dyadic })
    }
}

#[derive(Clone)]
enum ExtractScopeEntry {
    Point,
    Axis(usize),
    Unsupported,
    Expr(ExtractedValue),
}

struct FloatSourceExtractor<'a> {
    candidate: &'a SpaceExtremumCandidate,
    spec: &'a SpaceDomainSpec,
    types: &'a TypeTable,
    frozen: &'a FrozenDeclarationMaps<'a>,
    axis_ranges: Vec<ExactDyadicRange>,
    nodes_visited: usize,
    active_callees: Vec<DefId>,
    scopes: Vec<FxHashMap<DefId, ExtractScopeEntry>>,
}

impl<'a> FloatSourceExtractor<'a> {
    fn lookup(&self, def_id: DefId) -> Option<&ExtractScopeEntry> {
        self.scopes
            .iter()
            .rev()
            .find_map(|frame| frame.get(&def_id))
    }

    fn bind(&mut self, def_id: DefId, entry: ExtractScopeEntry) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(def_id, entry);
        }
    }

    fn bump_node(&mut self) -> Result<(), FloatHostPlanDecline> {
        self.nodes_visited += 1;
        if self.nodes_visited > MAX_EXTRACT_NODES {
            return Err(FloatHostPlanDecline::UnsupportedExpression);
        }
        Ok(())
    }

    fn eval_body(
        &mut self,
        body: &HirBlock,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExtractedValue, FloatHostPlanDecline> {
        let mut return_val: Option<ExtractedValue> = None;
        let tail = self.eval_block_inner(body, helper_callee, call_depth, &mut return_val, true)?;
        match (return_val, tail) {
            (Some(_), Some(_)) | (None, None) => Err(FloatHostPlanDecline::UnsupportedExpression),
            (Some(v), None) | (None, Some(v)) => Ok(v),
        }
    }

    fn eval_block_inner(
        &mut self,
        block: &HirBlock,
        helper_callee: Option<DefId>,
        call_depth: usize,
        return_val: &mut Option<ExtractedValue>,
        allow_return: bool,
    ) -> Result<Option<ExtractedValue>, FloatHostPlanDecline> {
        self.scopes.push(FxHashMap::default());
        let res = (|| {
            for stmt in &block.statements {
                if return_val.is_some() {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                self.eval_stmt(stmt, helper_callee, call_depth, return_val, allow_return)?;
            }
            match &block.expr {
                Some(tail) if return_val.is_some() => Err(FloatHostPlanDecline::UnsupportedExpression),
                Some(tail) => Ok(Some(self.eval_expr(tail, helper_callee, call_depth)?)),
                None => Ok(None),
            }
        })();
        self.scopes.pop();
        res
    }

    fn eval_stmt(
        &mut self,
        stmt: &HirStatement,
        helper_callee: Option<DefId>,
        call_depth: usize,
        return_val: &mut Option<ExtractedValue>,
        allow_return: bool,
    ) -> Result<(), FloatHostPlanDecline> {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if local.mutable || local.is_await || local.await_store.is_some() {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let Some(init) = local.init.as_ref() else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                require_f64_type(self.types, local.ty.or(init.ty))?;
                let val = self.eval_expr(init, helper_callee, call_depth)?;
                self.bind(local.def_id, ExtractScopeEntry::Expr(val));
                Ok(())
            }
            HirStatementKind::Expr(expr) => {
                self.eval_expr(expr, helper_callee, call_depth)?;
                Ok(())
            }
            HirStatementKind::Return(Some(expr)) => {
                if !allow_return || return_val.is_some() {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let val = self.eval_expr(expr, helper_callee, call_depth)?;
                *return_val = Some(val);
                Ok(())
            }
            HirStatementKind::Pass => Ok(()),
            _ => Err(FloatHostPlanDecline::UnsupportedExpression),
        }
    }

    fn eval_expr(
        &mut self,
        expr: &HirExpression,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExtractedValue, FloatHostPlanDecline> {
        self.bump_node()?;
        let prov = TermProvenance { expr_id: expr.id, helper_callee };
        match &expr.kind {
            HirExpressionKind::Literal(lit) => {
                match lit {
                    HirLiteral::Float(val) | HirLiteral::FloatText { value: val, .. } => {
                        require_f64_type(self.types, expr.ty)?;
                        let checked = check_dyadic_f64(*val)?;
                        let dyadic = ExactDyadicRange::from_f64(checked)?;
                        Ok(ExtractedValue {
                            expr: ExtractedFloatExpr::Affine(AffineForm::constant(checked, prov)),
                            dyadic,
                        })
                    }
                    HirLiteral::NaN | HirLiteral::Infinity => Err(FloatHostPlanDecline::NonFiniteOrSubnormal),
                    HirLiteral::Int(val) | HirLiteral::IntText { value: val, .. } => {
                        require_f64_type(self.types, expr.ty)?;
                        if *val > MAX_EXACT_BINARY64_U64 {
                            return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
                        }
                        #[expect(clippy::cast_precision_loss, reason = "val <= 2^53 is exact in binary64")]
                        let f = *val as f64;
                        let dyadic = ExactDyadicRange::from_exact_int(i128::from(*val))?;
                        Ok(ExtractedValue { expr: ExtractedFloatExpr::Affine(AffineForm::constant(f, prov)), dyadic })
                    }
                    _ => Err(FloatHostPlanDecline::UnsupportedExpression),
                }
            }
            HirExpressionKind::Path(def_id) => {
                require_f64_type(self.types, expr.ty)?;
                match self.lookup(*def_id).cloned() {
                    Some(ExtractScopeEntry::Expr(val)) => Ok(val),
                    Some(ExtractScopeEntry::Axis(axis_idx)) => {
                        let Some(axis) = self.candidate.axes.get(axis_idx) else {
                            return Err(FloatHostPlanDecline::UnsupportedExpression);
                        };
                        require_f64_type(self.types, Some(axis.ty))?;
                        let Some(&dyadic) = self.axis_ranges.get(axis_idx) else {
                            return Err(FloatHostPlanDecline::UnsupportedExpression);
                        };
                        Ok(ExtractedValue {
                            expr: ExtractedFloatExpr::Affine(AffineForm::axis(axis_idx, prov)),
                            dyadic,
                        })
                    }
                    Some(ExtractScopeEntry::Point | ExtractScopeEntry::Unsupported) => {
                        Err(FloatHostPlanDecline::UnsupportedExpression)
                    }
                    None => {
                        let Some(konst) = self.frozen.consts.top_level_consts.get(def_id).copied() else {
                            // Captured runtime parameter or outer scalar local -> decline cleanly.
                            return Err(FloatHostPlanDecline::UnsupportedExpression);
                        };
                        if konst.mutable || konst.is_await {
                            return Err(FloatHostPlanDecline::UnsupportedExpression);
                        }
                        require_f64_type(self.types, konst.ty.or(konst.value.ty))?;
                        let saved = std::mem::replace(&mut self.scopes, vec![FxHashMap::default()]);
                        let val = self.eval_expr(&konst.value, helper_callee, call_depth);
                        self.scopes = saved;
                        let val = val?;
                        let ExtractedFloatExpr::Affine(affine) = val.expr else {
                            return Err(FloatHostPlanDecline::UnsupportedExpression);
                        };
                        let Some(c) = affine.as_constant() else {
                            return Err(FloatHostPlanDecline::UnsupportedExpression);
                        };
                        Ok(ExtractedValue {
                            expr: ExtractedFloatExpr::Affine(AffineForm::constant(c, prov)),
                            dyadic: val.dyadic,
                        })
                    }
                }
            }
            HirExpressionKind::Field(object, name) => {
                require_f64_type(self.types, expr.ty)?;
                let HirExpressionKind::Path(obj_id) = object.kind else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                if !matches!(self.lookup(obj_id), Some(ExtractScopeEntry::Point)) {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let Some(axis_idx) = self.spec.axes.iter().position(|axis| axis.name == *name) else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                let Some(axis) = self.candidate.axes.get(axis_idx) else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                require_f64_type(self.types, Some(axis.ty))?;
                let Some(&dyadic) = self.axis_ranges.get(axis_idx) else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                Ok(ExtractedValue { expr: ExtractedFloatExpr::Affine(AffineForm::axis(axis_idx, prov)), dyadic })
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                require_f64_type(self.types, expr.ty)?;
                require_f64_type(self.types, inner.ty)?;
                let val = self.eval_expr(inner, helper_callee, call_depth)?;
                val.neg(prov)
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                require_f64_type(self.types, expr.ty)?;
                let l = self.eval_expr(lhs, helper_callee, call_depth)?;
                let r = self.eval_expr(rhs, helper_callee, call_depth)?;
                match op {
                    HirBinOp::Add => l.add_or_sub(&r, false, prov),
                    HirBinOp::Sub => l.add_or_sub(&r, true, prov),
                    HirBinOp::Mul => l.mul(&r, prov),
                    _ => Err(FloatHostPlanDecline::UnsupportedExpression),
                }
            }
            HirExpressionKind::Conversion { source, target, recovery, route, .. } => {
                if route.is_some() || recovery.is_some() {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let HirConversionTarget::Type(dst_ty) = target;
                require_f64_type(self.types, Some(*dst_ty))?;
                require_f64_type(self.types, source.ty)?;
                self.eval_expr(source, helper_callee, call_depth)
            }
            HirExpressionKind::Widen { operand, to, .. } => {
                require_f64_type(self.types, Some(*to))?;
                require_f64_type(self.types, operand.ty)?;
                self.eval_expr(operand, helper_callee, call_depth)
            }
            HirExpressionKind::Ascribe { source, target, entries: None } => {
                require_f64_type(self.types, Some(*target))?;
                require_f64_type(self.types, source.ty)?;
                self.eval_expr(source, helper_callee, call_depth)
            }
            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                self.eval_expr(inner, helper_callee, call_depth)
            }
            HirExpressionKind::Block(block) => {
                let mut ignored = None;
                let tail = self.eval_block_inner(block, helper_callee, call_depth, &mut ignored, false)?;
                tail.ok_or(FloatHostPlanDecline::UnsupportedExpression)
            }
            HirExpressionKind::MethodCall(receiver, name, generics, args, err_conv) => {
                if !generics.is_empty() || !args.is_empty() || err_conv.is_some() {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let HirExpressionKind::Path(recv_id) = receiver.kind else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                if !matches!(self.lookup(recv_id), Some(ExtractScopeEntry::Point)) {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let Some(method_spec) = self.spec.method(*name) else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                let Some(space_method) = self.frozen.space_method(method_spec.def_id) else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                require_f64_type(self.types, Some(space_method.ret_ty))?;
                if self.active_callees.contains(&method_spec.def_id) || call_depth + 1 > MAX_EXTRACT_CALL_DEPTH {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let mut method_root = FxHashMap::default();
                for axis in &self.candidate.axes {
                    method_root.insert(axis.def_id, ExtractScopeEntry::Axis(axis.axis_index));
                }
                let saved = std::mem::replace(&mut self.scopes, vec![method_root]);
                self.active_callees.push(method_spec.def_id);
                let body_res = self.eval_expr(&space_method.body, Some(method_spec.def_id), call_depth + 1);
                self.active_callees.pop();
                self.scopes = saved;
                body_res
            }
            HirExpressionKind::Call(callee, generics, args, err_conv) => {
                if !generics.is_empty() || err_conv.is_some() {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let HirExpressionKind::Path(callee_def) = callee.kind else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                if self.lookup(callee_def).is_some() {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let Some((function, body)) = self
                    .frozen
                    .local_function(callee_def)
                    .and_then(|f| validate_pure_f64_helper(f, args).map(|b| (f, b)))
                else {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                };
                require_f64_type(self.types, function.ret_ty.or(expr.ty))?;
                if self.active_callees.contains(&callee_def) || call_depth + 1 > MAX_EXTRACT_CALL_DEPTH {
                    return Err(FloatHostPlanDecline::UnsupportedExpression);
                }
                let mut arg_vals = Vec::with_capacity(args.len());
                for arg in args {
                    arg_vals.push(self.eval_expr(&arg.expr, helper_callee, call_depth)?);
                }
                let mut helper_root = FxHashMap::default();
                for (param, arg_val) in function.params.iter().zip(arg_vals) {
                    require_f64_type(self.types, Some(param.ty))?;
                    helper_root.insert(param.def_id, ExtractScopeEntry::Expr(arg_val));
                }
                let saved = std::mem::replace(&mut self.scopes, vec![helper_root]);
                self.active_callees.push(callee_def);
                let body_res = self.eval_body(body, Some(callee_def), call_depth + 1);
                self.active_callees.pop();
                self.scopes = saved;
                body_res
            }
            _ => Err(FloatHostPlanDecline::UnsupportedExpression),
        }
    }
}

fn validate_pure_f64_helper<'a>(function: &'a HirFunction, args: &[HirCallArg]) -> Option<&'a HirBlock> {
    let body = function.body.as_ref()?;
    if function.is_async
        || function.is_generator
        || function.is_kernel
        || function.is_capturing
        || function.err_ty.is_some()
        || !function.type_params.is_empty()
        || function.cli_args.is_some()
        || function.field_walk_template
        || function.field_walk_instance
        || function.params.len() != args.len()
        || function
            .params
            .iter()
            .any(|p| matches!(p.mode, HirParamMode::Mut | HirParamMode::From))
        || args
            .iter()
            .any(|a| a.spread || a.name.is_some() || matches!(a.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)))
        || body_has_effects(body, None)
    {
        return None;
    }
    Some(body)
}

fn extract_float_quadratic_source(
    builder: &FunctionBuilder<'_>,
    candidate: &SpaceExtremumCandidate,
    reduction: ReductionExpr<'_>,
    descriptor: &SpaceLoweringDescriptor,
) -> Result<FloatQuadraticSource, FloatHostPlanDecline> {
    let Some(body) = reduction.body else {
        return Err(FloatHostPlanDecline::UnsupportedExpression);
    };
    let rank = descriptor.rank();
    if descriptor.spec.axes.len() != rank {
        return Err(FloatHostPlanDecline::UnsupportedExpression);
    }

    let mut axis_values = Vec::with_capacity(rank);
    let mut axis_ranges = Vec::with_capacity(rank);
    for (axis_idx, axis) in descriptor.spec.axes.iter().enumerate() {
        require_f64_type(builder.types, Some(axis.ty))?;
        let SpaceAxisDomain::Values(values) = &axis.domain else {
            return Err(FloatHostPlanDecline::UnsupportedExpression);
        };
        let mut vals = Vec::with_capacity(values.len());
        for v in values {
            let SpaceAxisValue::FloatBits(bits) = v else {
                return Err(FloatHostPlanDecline::UnsupportedExpression);
            };
            vals.push(check_dyadic_f64(f64::from_bits(*bits))?);
        }
        let expected_extent = descriptor.extents()[axis_idx];
        let actual_len = u64::try_from(vals.len()).map_err(|_| FloatHostPlanDecline::LoweringFailed)?;
        if actual_len != expected_extent {
            return Err(FloatHostPlanDecline::LoweringFailed);
        }
        axis_ranges.push(ExactDyadicRange::from_axis_values(&vals)?);
        axis_values.push(vals);
    }

    let mut root = FxHashMap::default();
    root.insert(candidate.binders.point_binding, ExtractScopeEntry::Point);
    for coord in candidate.binders.coordinate_bindings.iter().flatten() {
        root.insert(*coord, ExtractScopeEntry::Unsupported);
    }
    for binding in &candidate.binders.destructured_axes {
        if binding.axis_index >= rank {
            return Err(FloatHostPlanDecline::UnsupportedExpression);
        }
        root.insert(binding.local_def_id, ExtractScopeEntry::Axis(binding.axis_index));
    }

    let mut extractor = FloatSourceExtractor {
        candidate,
        spec: &descriptor.spec,
        types: builder.types,
        frozen: builder.context.frozen.as_ref(),
        axis_ranges,
        nodes_visited: 0,
        active_callees: Vec::new(),
        scopes: vec![root],
    };

    let extracted = extractor.eval_body(body, None, 0)?;
    let (scalar_constant, rows) = extracted.expr.into_problem_parts()?;
    Ok(FloatQuadraticSource { axis_values, scalar_constant, rows })
}

fn screen_fits_refine_i64(screen: &FixedPointScreenPlan, direction: ExtremumDirection) -> bool {
    if screen
        .screened_cells
        .iter()
        .any(|&v| i64::try_from(v).is_err())
    {
        return false;
    }
    let Ok(m_i64) = i64::try_from(screen.contributing_terms_per_score) else {
        return false;
    };
    let m_max = if direction == ExtremumDirection::Max { m_i64 } else { 0 };
    let pf = screen.prefix_table.plan.range_summary.total_bound_range;
    let hull = screen
        .prefix_table
        .plan
        .range_summary
        .overall_intermediate_hull;
    let pf_ok = pf
        .lo
        .checked_sub(i128::from(m_max))
        .is_some_and(|v| i64::try_from(v).is_ok())
        && pf
            .hi
            .checked_add(i128::from(m_max))
            .is_some_and(|v| i64::try_from(v).is_ok());
    let hull_ok = ProvenIntWidth::I64.fits(hull)
        && ProvenIntWidth::I64.fits(pf)
        && hull
            .hi
            .checked_add(i128::from(m_max))
            .is_some_and(|v| i64::try_from(v).is_ok());
    pf_ok && hull_ok
}

fn unscreened_fits_refine_i64(enclosure: &FloatEnclosurePlan) -> bool {
    enclosure.limits.max_factored_intermediate_abs <= i128::from(i64::MAX)
        && enclosure.cells().iter().all(|&v| i64::try_from(v).is_ok())
}

/// Plan a host floating-point whole-space extremum reduction through `#3094`–`#3097`.
///
/// Strictly read-only: never mutates `builder` or `builder.errors`.
///
/// # Errors
/// Returns [`FloatHostPlanDecline`] when any contract, expression, dyadic range, split-threshold,
/// scratch-budget, or lowering precondition declines.
pub(in crate::lower) fn plan_host_float_space_extremum(
    builder: &FunctionBuilder<'_>,
    candidate: &SpaceExtremumCandidate,
    reduction: ReductionExpr<'_>,
    descriptor: &SpaceLoweringDescriptor,
    safety: &SpaceSafetyReport,
    determinism: FloatDeterminismMode,
    config: HostPlanConfig,
) -> Result<HostFloatSpacePlan, FloatHostPlanDecline> {
    if builder.is_device_lowering() {
        return Err(FloatHostPlanDecline::UnsupportedContract(
            "device lowering does not use host float refinement".to_owned(),
        ));
    }

    match candidate.arithmetic_policy.term_policy {
        NumericArithmeticPolicy::Float { width: Some(NumericWidth::F64), policy: None, ranged: false } => {}
        NumericArithmeticPolicy::Float { width: Some(w), policy: None, ranged: false } if w.is_float() => {
            return Err(FloatHostPlanDecline::NarrowIntermediateStore);
        }
        _ => {
            return Err(FloatHostPlanDecline::UnsupportedContract(
                "only plain binary64 floating-point term policy is admitted".to_owned(),
            ));
        }
    }
    if !candidate.op.is_arg_extremum() {
        match candidate.arithmetic_policy.result_policy {
            NumericArithmeticPolicy::Float { width: Some(NumericWidth::F64), policy: None, ranged: false } => {}
            NumericArithmeticPolicy::Float { width: Some(w), policy: None, ranged: false } if w.is_float() => {
                return Err(FloatHostPlanDecline::NarrowIntermediateStore);
            }
            _ => {
                return Err(FloatHostPlanDecline::UnsupportedContract(
                    "only plain binary64 floating-point result policy is admitted".to_owned(),
                ));
            }
        }
    }

    if reduction.group.is_some()
        || reduction.filter.is_some()
        || !reduction.lockstep.is_empty()
        || reduction.filum.is_some()
        || reduction.binding.is_none()
        || reduction
            .identity
            .is_some_and(|id| !is_pure_identity_expr_with_types(builder.types, id))
    {
        return Err(FloatHostPlanDecline::UnsupportedContract(
            "grouped, filtered, lockstep, or effectful-identity float reductions are declined".to_owned(),
        ));
    }

    if descriptor.is_empty()
        || descriptor.is_constantly_false
        || safety.domain_empty
        || safety.admitted_member_count == Some(0)
    {
        return Err(FloatHostPlanDecline::BelowSplitThreshold);
    }
    if !reduction.coordinates.is_empty() && reduction.coordinates.len() != descriptor.rank() {
        return Err(FloatHostPlanDecline::UnsupportedContract(
            "reduction coordinate binder count does not match space rank".to_owned(),
        ));
    }
    if !safety.can_speculate_unconditionally() {
        return Err(FloatHostPlanDecline::SafetyNotAdmitted);
    }

    let ctx = FloatEvalContext {
        target: Some(FloatTargetKind::HostClif),
        determinism,
        is_device_callable: false,
        ordered_partials: GRID_REDUCE_WORKGROUP,
        allow_implicit_host_widening: true,
        use_exact_dyadic_sum: false,
        max_call_depth: 8,
        max_nodes: 4096,
    };
    let contract = builder
        .record_space_extremum_float_contract(candidate, reduction, safety, &ctx)
        .map_err(map_contract_decline)?;
    validate_contract_for_host_plan(&contract)?;

    let source = extract_float_quadratic_source(builder, candidate, reduction, descriptor)?;
    let problem = source.into_problem();

    if descriptor.rank() < 2 || descriptor.extents()[0] < 2 || descriptor.capacity() < 16 {
        return Err(FloatHostPlanDecline::BelowSplitThreshold);
    }
    let split_depth = 1_usize;

    let Some(cap_u64) = u64::try_from(descriptor.capacity())
        .ok()
        .filter(|&c| i64::try_from(c).is_ok())
    else {
        return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
    };
    if cap_u64 == 0 {
        return Err(FloatHostPlanDecline::BelowSplitThreshold);
    }

    if builder
        .types
        .find_equal(&Type::Point(SpaceRef::Named(descriptor.space_def_id)))
        .is_none()
    {
        return Err(FloatHostPlanDecline::LoweringFailed);
    }

    let enclosure =
        prove_host_float_enclosure(&problem, descriptor, safety, &contract, split_depth, candidate.op.direction())
            .map_err(map_enclosure_decline)?;

    let layout = enclosure.layout();
    let present_unary_axes: Vec<usize> = layout.unary.keys().copied().collect();
    let present_pairs: Vec<(usize, usize)> = layout.pairs.keys().copied().collect();
    let (_, peak_scratch) = plan_host_factor_layout(
        descriptor.extents(),
        &present_unary_axes,
        &present_pairs,
        ProvenIntWidth::I64,
        config,
    )
    .map_err(|reason| match reason {
        HostPlanDeclineReason::ScratchBudgetExceeded { required_bytes, budget_bytes } => {
            FloatHostPlanDecline::ScratchBudgetExceeded { required_bytes, budget_bytes }
        }
        _ => FloatHostPlanDecline::LoweringFailed,
    })?;

    let mut row_extrema_cells = 0_u64;
    for &(left, _) in layout.pairs.keys().filter(|&&(l, _)| l >= split_depth) {
        row_extrema_cells = row_extrema_cells
            .checked_add(descriptor.extents()[left])
            .ok_or(FloatHostPlanDecline::LoweringFailed)?;
    }
    let row_extrema_bytes = row_extrema_cells
        .checked_mul(8)
        .ok_or(FloatHostPlanDecline::LoweringFailed)?;
    let total_scratch_bytes = peak_scratch
        .padded_total_bytes
        .checked_add(row_extrema_bytes)
        .ok_or(FloatHostPlanDecline::LoweringFailed)?;
    if total_scratch_bytes > config.max_scratch_bytes {
        return Err(FloatHostPlanDecline::ScratchBudgetExceeded {
            required_bytes: total_scratch_bytes,
            budget_bytes: config.max_scratch_bytes,
        });
    }

    let mut screen = None;
    if enclosure.limits.input_scale_exp >= 1
        && let Ok(scale) = FixedPointScale::new(0)
        && let Ok(candidate_screen) = FixedPointScreenPlan::from_enclosure(
            &enclosure,
            descriptor,
            safety,
            FixedPointScreenConfig {
                scale,
                carrier_width: ScreenCarrierWidth::I64,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: false,
            },
        )
        && screen_fits_refine_i64(&candidate_screen, candidate.op.direction())
    {
        screen = Some(candidate_screen);
    }

    if screen.is_none() && !unscreened_fits_refine_i64(&enclosure) {
        return Err(FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic);
    }

    Ok(HostFloatSpacePlan {
        contract,
        problem,
        enclosure,
        screen,
        split_depth,
        peak_scratch,
        row_extrema_bytes,
        total_scratch_bytes,
    })
}
