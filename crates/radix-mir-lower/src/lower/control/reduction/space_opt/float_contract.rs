//! Read-only source floating-point evaluation contract recorder and direct reference evaluator.
//!
//! Captures rounding, accumulation, contraction, determinism, and comparison boundaries at a
//! candidate reduction site while keeping floating-point factoring strictly disabled (`false`).

use super::super::ReductionExpr;
use super::candidate::{
    ExtremumDirection, NanOrderingPolicy, NumericArithmeticPolicy, SpaceExtremumCandidate, TieBreakPolicy,
    body_has_effects,
};
use super::normalize::TermProvenance;
use super::safety::{ReuseLegality, SafetyDeclineReason, SpaceSafetyReport};
use crate::lower::FunctionBuilder;
use crate::lower::context::FrozenDeclarationMaps;
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirFilumDirective, HirFunction, HirId, HirLiteral, HirParamMode, HirReductionOp, HirStatement, HirStatementKind,
    HirUnOp,
};
use radix_intrinsics::IntrinsicId;
use radix_lexer::{Interner, Symbol};
use radix_mir::{ExactF64Sum, abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP};
use radix_types::{
    FloatFormat, FloatPolicy, MirMathFunction, NumericWidth, Primitive, SpaceDomainSpec, Type, TypeId, TypeTable,
};

/// Binary floating-point scalar width carried by an operand, store, or accumulator.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatScalarWidth {
    F16,
    BF16,
    F32,
    F64,
    Parameterized(FloatFormat),
}

impl FloatScalarWidth {
    /// Convert a semantic [`NumericWidth`] into a binary [`FloatScalarWidth`].
    #[allow(dead_code)]
    #[must_use]
    pub const fn from_numeric_width(width: NumericWidth) -> Option<Self> {
        match width {
            NumericWidth::F16 => Some(Self::F16),
            NumericWidth::BF16 => Some(Self::BF16),
            NumericWidth::F32 => Some(Self::F32),
            NumericWidth::F64 => Some(Self::F64),
            NumericWidth::FloatBits(fmt) => Some(Self::Parameterized(fmt)),
            _ => None,
        }
    }

    /// Underlying [`FloatFormat`] for IEEE/OCP single-step rounding.
    #[allow(dead_code)]
    #[must_use]
    pub const fn float_format(self) -> FloatFormat {
        match self {
            Self::F16 => FloatFormat::F16,
            Self::BF16 => FloatFormat::BF16,
            Self::F32 => FloatFormat::F32,
            Self::F64 => FloatFormat::F64,
            Self::Parameterized(fmt) => fmt,
        }
    }

    /// Return `true` when this width is narrower than `f64` (subject to host widening).
    #[allow(dead_code)]
    #[must_use]
    pub const fn is_narrow(self) -> bool {
        !matches!(self, Self::F64)
    }

    /// Return `true` when converting from `self` to `target` represents all finite values losslessly.
    #[allow(dead_code)]
    #[must_use]
    pub const fn is_lossless_to(self, target: Self) -> bool {
        let from = self.float_format();
        let to = target.float_format();
        to.exp_bits() >= from.exp_bits() && to.mant_bits() >= from.mant_bits() && (!from.is_signed() || to.is_signed())
    }

    /// Round `value` once into this scalar width using IEEE/OCP round-to-nearest ties-to-even.
    #[allow(dead_code)]
    #[must_use]
    pub fn round_f64(self, value: f64) -> f64 {
        match self {
            Self::F64 => value,
            other => other.float_format().round_f64(value),
        }
    }
}

/// Target lowering family whose floating-point rules govern evaluation.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FloatTargetKind {
    HostClif,
    DeviceKir { target_id: Option<String> },
}

/// Program-level reproducibility promise governing contraction and fold ordering.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatDeterminismMode {
    Bounded,
    Deterministic,
}

/// Whether `a * b + c` contraction is restricted to explicit FMA or allowed by the backend.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatContractionPolicy {
    ExplicitFmaOnly,
    BackendAllowed,
}

/// Narrow-float evaluation and store-rounding policy matching `float_widen.rs`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatWideningMode {
    HostWidenToF64RoundAtStore,
    PerOperationDeclaredWidth,
    ExactBinary64PerOperation,
    PolicyFloatUnwidened(FloatPolicy),
}

/// Accumulation law governing an inner floating-point `reduce via sum`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatSumRule {
    SequentialLeftToRight {
        accumulator_width: FloatScalarWidth,
    },
    DefinedHalvingTree {
        partials: u32,
        accumulator_width: FloatScalarWidth,
    },
    ExactDyadicF64Once,
    HardwareTargetOrder {
        accumulator_width: FloatScalarWidth,
    },
}

/// Signed-zero tie preservation rule for floating-point extremum comparisons.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignedZeroRule {
    PreserveFirstSeenSign,
    EitherSignedZeroAllowed,
}

/// Complete comparison contract for floating-point extremum reductions.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FloatComparisonContract {
    pub direction: ExtremumDirection,
    pub tie_break: TieBreakPolicy,
    pub nan_ordering: NanOrderingPolicy,
    pub signed_zero_rule: SignedZeroRule,
}

/// Rich evaluation-policy identity preventing cross-mode cache or proof reuse.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FloatEvalPolicyIdentity {
    pub target: FloatTargetKind,
    pub determinism: FloatDeterminismMode,
    pub widening: FloatWideningMode,
    pub implicit_host_widening_enabled: bool,
    pub default_contraction: FloatContractionPolicy,
    pub comparison: FloatComparisonContract,
    pub is_device_callable: bool,
    pub ordered_partials: u32,
    pub use_exact_dyadic_sum: bool,
}

impl FloatEvalPolicyIdentity {
    /// Return `true` only when `self` and `other` share the exact same evaluation contract.
    #[allow(dead_code)]
    #[must_use]
    pub fn is_compatible_with(&self, other: &Self) -> bool {
        self == other
    }
}

/// Cache key pairing a candidate reduction expression with its exact evaluation-policy identity.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FloatProofCacheKey {
    pub candidate_id: HirId,
    pub policy: FloatEvalPolicyIdentity,
}

/// Policy-keyed cache that strictly refuses cross-mode contract reuse.
#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct FloatContractCache {
    entries: FxHashMap<FloatProofCacheKey, FloatEvaluationContract>,
}

impl FloatContractCache {
    /// Create an empty policy-keyed contract cache.
    #[allow(dead_code)]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a recorded contract under its `(candidate_id, policy)` key.
    #[allow(dead_code)]
    pub fn insert(&mut self, contract: FloatEvaluationContract) -> FloatProofCacheKey {
        let key = FloatProofCacheKey { candidate_id: contract.candidate_id, policy: contract.policy.clone() };
        self.entries.insert(key.clone(), contract);
        key
    }

    /// Return a cached contract only when `key` matches both candidate identity and policy exactly.
    #[allow(dead_code)]
    #[must_use]
    pub fn validate_for(&self, key: &FloatProofCacheKey) -> Option<&FloatEvaluationContract> {
        let contract = self.entries.get(key)?;
        (contract.candidate_id == key.candidate_id && contract.policy.is_compatible_with(&key.policy))
            .then_some(contract)
    }
}

/// Caller-supplied execution context used to classify the active evaluation policy.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatEvalContext {
    pub target: Option<FloatTargetKind>,
    pub determinism: FloatDeterminismMode,
    pub is_device_callable: bool,
    pub ordered_partials: u32,
    pub allow_implicit_host_widening: bool,
    pub use_exact_dyadic_sum: bool,
    pub max_call_depth: usize,
    pub max_nodes: usize,
}

impl Default for FloatEvalContext {
    fn default() -> Self {
        Self {
            target: Some(FloatTargetKind::HostClif),
            determinism: FloatDeterminismMode::Bounded,
            is_device_callable: false,
            ordered_partials: GRID_REDUCE_WORKGROUP,
            allow_implicit_host_widening: true,
            use_exact_dyadic_sum: false,
            max_call_depth: 8,
            max_nodes: 4096,
        }
    }
}

/// Core floating-point arithmetic operator recorded on expression boundaries.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatArithOp {
    Add,
    Sub,
    Mul,
    Div,
    TrueDiv,
    Mod,
    Neg,
}

/// Binary floating-point operator supported by [`DirectFloatExpr::Binary`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatBinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    TrueDiv,
    Mod,
}

impl From<FloatBinaryOp> for FloatArithOp {
    fn from(op: FloatBinaryOp) -> Self {
        match op {
            FloatBinaryOp::Add => Self::Add,
            FloatBinaryOp::Sub => Self::Sub,
            FloatBinaryOp::Mul => Self::Mul,
            FloatBinaryOp::Div => Self::Div,
            FloatBinaryOp::TrueDiv => Self::TrueDiv,
            FloatBinaryOp::Mod => Self::Mod,
        }
    }
}

/// Classification of a floating-point leaf or load encountered in source evaluation order.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatOperandKind {
    Literal,
    SpaceAxis,
    LocalLoad,
    CapturedScalarLoad,
    IndexedLoad,
    ConversionInput,
}

/// Recorded float leaf/load with declared width, policy, and provenance.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatOperandRecord {
    pub expr_id: HirId,
    pub kind: FloatOperandKind,
    pub width: FloatScalarWidth,
    pub policy: Option<FloatPolicy>,
    pub ranged: bool,
    pub provenance: TermProvenance,
}

/// Explicit rounding, store, conversion, accumulation, or comparison boundary in evaluation order.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FloatRoundingBoundary {
    IntermediateStore {
        expr_id: HirId,
        binding_def_id: Option<DefId>,
        from_width: FloatScalarWidth,
        store_width: FloatScalarWidth,
        helper_callee: Option<DefId>,
    },
    ReturnStore {
        expr_id: HirId,
        from_width: FloatScalarWidth,
        store_width: FloatScalarWidth,
        helper_callee: Option<DefId>,
    },
    ArithmeticOp {
        expr_id: HirId,
        op: FloatArithOp,
        eval_width: FloatScalarWidth,
        rounds_after_op: bool,
        contraction: FloatContractionPolicy,
        helper_callee: Option<DefId>,
    },
    Conversion {
        expr_id: HirId,
        from_width: FloatScalarWidth,
        to_width: FloatScalarWidth,
        exact_widening: bool,
        helper_callee: Option<DefId>,
    },
    InnerSum {
        expr_id: HirId,
        term_width: FloatScalarWidth,
        accumulator_width: FloatScalarWidth,
        rule: FloatSumRule,
        term_rounds_before_sum: bool,
        helper_callee: Option<DefId>,
    },
    ComparisonBoundary {
        expr_id: HirId,
        compared_width: FloatScalarWidth,
        unrounded_host_widened: bool,
        helper_callee: Option<DefId>,
    },
}

/// Potential exceptional floating-point condition observed along the expression tree.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatExceptionalRiskKind {
    PotentialNan,
    PotentialInfinity,
    PotentialSubnormalOrUnderflow,
    SignedZeroSensitive,
    DivisionOrMod,
    PolicyFloatTrapOrSaturate,
}

/// Recorded exceptional-value risk with provenance.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatExceptionalRisk {
    pub expr_id: HirId,
    pub kind: FloatExceptionalRiskKind,
    pub provenance: TermProvenance,
}

/// Category of operation outside the recognized core arithmetic/sum/conversion vocabulary.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatUnsupportedOpKind {
    TranscendentalOrMathMethod,
    OpaqueOrEffectfulCall,
    BitwiseOrReinterpret,
    UnsupportedExpression,
    UnsupportedControlFlow,
}

/// Recorded unsupported operation that forces clean decline.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatUnsupportedOp {
    pub expr_id: HirId,
    pub kind: FloatUnsupportedOpKind,
    pub provenance: TermProvenance,
}

/// Complete read-only source floating-point evaluation contract for a candidate site.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatEvaluationContract {
    pub candidate_id: HirId,
    pub policy: FloatEvalPolicyIdentity,
    pub factoring_admitted: bool,
    pub term_width: FloatScalarWidth,
    pub result_width: FloatScalarWidth,
    pub operand_widths: Vec<FloatOperandRecord>,
    pub rounding_boundaries: Vec<FloatRoundingBoundary>,
    pub exceptional_value_risks: Vec<FloatExceptionalRisk>,
    pub unsupported_ops: Vec<FloatUnsupportedOp>,
}

/// Structured decline reason when recording a floating-point evaluation contract.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FloatContractDecline {
    SafetyNotAdmitted(SafetyDeclineReason),
    NotFloatingPointCandidate,
    UnsupportedOperation {
        expr_id: HirId,
        kind: FloatUnsupportedOpKind,
    },
    UnknownTargetOrPolicy,
    UnsupportedFloatWidth(Option<HirId>),
    HelperRecursionLimit {
        expr_id: HirId,
    },
    MissingReturnTerm,
}

/// Result of recording a source floating-point evaluation contract.
#[allow(dead_code)]
pub type FloatContractResult = Result<FloatEvaluationContract, FloatContractDecline>;

#[derive(Clone, Copy)]
struct FloatTypeInfo {
    width: FloatScalarWidth,
    policy: Option<FloatPolicy>,
    ranged: bool,
}

impl FloatTypeInfo {
    const fn is_plain_narrow(self) -> bool {
        self.width.is_narrow() && self.policy.is_none() && !self.ranged
    }
}

fn classify_float_type(types: &TypeTable, ty: TypeId) -> Option<FloatTypeInfo> {
    let mut current = types.peel_access_marker(ty).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::Primitive(Primitive::Float) => {
                return Some(FloatTypeInfo { width: FloatScalarWidth::F64, policy: None, ranged: false });
            }
            Type::SizedNumeric(Primitive::Float, width) => {
                return Some(FloatTypeInfo {
                    width: FloatScalarWidth::from_numeric_width(*width)?,
                    policy: None,
                    ranged: false,
                });
            }
            Type::PolicyFloat(policy, width) => {
                return Some(FloatTypeInfo {
                    width: FloatScalarWidth::from_numeric_width(*width)?,
                    policy: Some(*policy),
                    ranged: false,
                });
            }
            Type::RangedFloat { policy, width, .. } => {
                return Some(FloatTypeInfo {
                    width: FloatScalarWidth::from_numeric_width(*width)?,
                    policy: Some(*policy),
                    ranged: true,
                });
            }
            _ => return None,
        }
    }
}

fn classify_is_any_float_like(types: &TypeTable, ty: TypeId) -> bool {
    let mut current = types.peel_access_marker(ty).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::Primitive(Primitive::Float)
            | Type::PolicyFloat(..)
            | Type::RangedFloat { .. }
            | Type::SymbolicFloat { .. } => {
                return true;
            }
            Type::SizedNumeric(Primitive::Float, _) => return true,
            Type::SizedNumeric(_, width) => return width.is_float(),
            _ => return false,
        }
    }
}

fn derive_policy_identity(
    candidate: &SpaceExtremumCandidate,
    ctx: &FloatEvalContext,
) -> Result<(FloatEvalPolicyIdentity, FloatScalarWidth, FloatScalarWidth), FloatContractDecline> {
    let Some(target) = ctx.target.clone() else {
        return Err(FloatContractDecline::UnknownTargetOrPolicy);
    };
    if let FloatTargetKind::DeviceKir { target_id } = &target
        && target_id.as_deref().is_none_or(str::is_empty)
    {
        return Err(FloatContractDecline::UnknownTargetOrPolicy);
    }
    let NumericArithmeticPolicy::Float { width: term_nw, policy: term_policy, .. } =
        candidate.arithmetic_policy.term_policy
    else {
        return Err(FloatContractDecline::NotFloatingPointCandidate);
    };
    let term_width = term_nw
        .and_then(FloatScalarWidth::from_numeric_width)
        .ok_or(FloatContractDecline::UnsupportedFloatWidth(Some(candidate.expr_id)))?;
    let result_width = if candidate.op.is_arg_extremum() {
        term_width
    } else if let NumericArithmeticPolicy::Float { width: res_nw, .. } = candidate.arithmetic_policy.result_policy {
        res_nw
            .and_then(FloatScalarWidth::from_numeric_width)
            .ok_or(FloatContractDecline::UnsupportedFloatWidth(Some(candidate.expr_id)))?
    } else {
        return Err(FloatContractDecline::NotFloatingPointCandidate);
    };

    let is_host = matches!(target, FloatTargetKind::HostClif);
    let implicit_host_widening_enabled = is_host && !ctx.is_device_callable && ctx.allow_implicit_host_widening;
    let widening = if let Some(policy) = term_policy {
        FloatWideningMode::PolicyFloatUnwidened(policy)
    } else if !term_width.is_narrow() {
        FloatWideningMode::ExactBinary64PerOperation
    } else if implicit_host_widening_enabled {
        FloatWideningMode::HostWidenToF64RoundAtStore
    } else {
        FloatWideningMode::PerOperationDeclaredWidth
    };
    let is_det = ctx.determinism == FloatDeterminismMode::Deterministic;
    let default_contraction = if is_host || is_det {
        FloatContractionPolicy::ExplicitFmaOnly
    } else {
        FloatContractionPolicy::BackendAllowed
    };
    let signed_zero_rule = if is_host || is_det || candidate.op.is_arg_extremum() {
        SignedZeroRule::PreserveFirstSeenSign
    } else {
        SignedZeroRule::EitherSignedZeroAllowed
    };
    let identity = FloatEvalPolicyIdentity {
        target,
        determinism: ctx.determinism,
        widening,
        implicit_host_widening_enabled,
        default_contraction,
        comparison: FloatComparisonContract {
            direction: candidate.comparison_policy.direction,
            tie_break: candidate.comparison_policy.tie_break,
            nan_ordering: candidate.comparison_policy.nan_ordering,
            signed_zero_rule,
        },
        is_device_callable: ctx.is_device_callable,
        ordered_partials: ctx.ordered_partials,
        use_exact_dyadic_sum: ctx.use_exact_dyadic_sum,
    };
    Ok((identity, term_width, result_width))
}

#[derive(Clone)]
enum ScopeEntry {
    Point,
    FloatAxis(FloatTypeInfo),
    FloatLocal(FloatTypeInfo),
    NonFloat,
}

#[derive(Clone, Copy, Default)]
struct ExprEvalInfo {
    declared: Option<FloatTypeInfo>,
    eval_width: Option<FloatScalarWidth>,
    has_rounding_op: bool,
    widened_from_narrow: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BodyReturnKind {
    OuterReduction,
    CalleeReturn,
    InnerSum,
}

struct ContractRecorder<'a> {
    candidate: &'a SpaceExtremumCandidate,
    spec: &'a SpaceDomainSpec,
    types: &'a TypeTable,
    frozen: &'a FrozenDeclarationMaps<'a>,
    ctx: &'a FloatEvalContext,
    interner: Option<&'a Interner>,
    policy: FloatEvalPolicyIdentity,
    operand_widths: Vec<FloatOperandRecord>,
    rounding_boundaries: Vec<FloatRoundingBoundary>,
    exceptional_value_risks: Vec<FloatExceptionalRisk>,
    unsupported_ops: Vec<FloatUnsupportedOp>,
    nodes_visited: usize,
    active_callees: Vec<DefId>,
    scopes: Vec<FxHashMap<DefId, ScopeEntry>>,
}

impl<'a> ContractRecorder<'a> {
    fn lookup(&self, def_id: DefId) -> Option<&ScopeEntry> {
        self.scopes
            .iter()
            .rev()
            .find_map(|frame| frame.get(&def_id))
    }

    fn bind(&mut self, def_id: DefId, entry: ScopeEntry) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(def_id, entry);
        }
    }

    fn push_unsupported(
        &mut self,
        expr_id: HirId,
        kind: FloatUnsupportedOpKind,
        helper_callee: Option<DefId>,
    ) -> FloatContractDecline {
        self.unsupported_ops.push(FloatUnsupportedOp {
            expr_id,
            kind,
            provenance: TermProvenance { expr_id, helper_callee },
        });
        FloatContractDecline::UnsupportedOperation { expr_id, kind }
    }

    fn push_risk(&mut self, expr_id: HirId, kind: FloatExceptionalRiskKind, helper_callee: Option<DefId>) {
        self.exceptional_value_risks.push(FloatExceptionalRisk {
            expr_id,
            kind,
            provenance: TermProvenance { expr_id, helper_callee },
        });
    }

    fn note_literal_value_risks(&mut self, expr_id: HirId, val: f64, helper_callee: Option<DefId>) {
        if val.is_nan() {
            self.push_risk(expr_id, FloatExceptionalRiskKind::PotentialNan, helper_callee);
        } else if val.is_infinite() {
            self.push_risk(expr_id, FloatExceptionalRiskKind::PotentialInfinity, helper_callee);
        } else if val == 0.0 && val.is_sign_negative() {
            self.push_risk(expr_id, FloatExceptionalRiskKind::SignedZeroSensitive, helper_callee);
        } else if val != 0.0 && val.is_subnormal() {
            self.push_risk(expr_id, FloatExceptionalRiskKind::PotentialSubnormalOrUnderflow, helper_callee);
        }
    }

    fn push_operand(
        &mut self,
        expr_id: HirId,
        kind: FloatOperandKind,
        info: FloatTypeInfo,
        helper_callee: Option<DefId>,
    ) -> ExprEvalInfo {
        self.operand_widths.push(FloatOperandRecord {
            expr_id,
            kind,
            width: info.width,
            policy: info.policy,
            ranged: info.ranged,
            provenance: TermProvenance { expr_id, helper_callee },
        });
        ExprEvalInfo {
            declared: Some(info),
            eval_width: Some(info.width),
            has_rounding_op: false,
            widened_from_narrow: false,
        }
    }

    fn resolve_float_type(
        &self,
        ty: Option<TypeId>,
        expr_id: HirId,
    ) -> Result<Option<FloatTypeInfo>, FloatContractDecline> {
        let Some(ty) = ty else {
            return Ok(None);
        };
        if let Some(info) = classify_float_type(self.types, ty) {
            return Ok(Some(info));
        }
        if classify_is_any_float_like(self.types, ty) {
            return Err(FloatContractDecline::UnsupportedFloatWidth(Some(expr_id)));
        }
        Ok(None)
    }

    fn eval_body(
        &mut self,
        body: &HirBlock,
        helper_callee: Option<DefId>,
        call_depth: usize,
        return_kind: BodyReturnKind,
    ) -> Result<(HirId, ExprEvalInfo), FloatContractDecline> {
        let mut return_info: Option<(HirId, ExprEvalInfo)> = None;
        let outer_return = return_kind == BodyReturnKind::OuterReduction;
        let tail = self.eval_block_inner(body, helper_callee, call_depth, &mut return_info, true, outer_return)?;
        let (ret_expr_id, mut info) = match (return_info, tail) {
            (Some(_), Some((tail_id, _))) => {
                return Err(self.push_unsupported(
                    tail_id,
                    FloatUnsupportedOpKind::UnsupportedControlFlow,
                    helper_callee,
                ));
            }
            (Some(ret), None) | (None, Some(ret)) => ret,
            (None, None) => return Err(FloatContractDecline::MissingReturnTerm),
        };
        if return_kind == BodyReturnKind::OuterReduction {
            if let (Some(decl), Some(ew)) = (info.declared, info.eval_width)
                && ew != decl.width
                && decl.is_plain_narrow()
            {
                self.rounding_boundaries
                    .push(FloatRoundingBoundary::ReturnStore {
                        expr_id: ret_expr_id,
                        from_width: ew,
                        store_width: decl.width,
                        helper_callee,
                    });
                info.eval_width = Some(decl.width);
                info.widened_from_narrow = false;
            }
            let compared_width = info
                .declared
                .map_or(info.eval_width.unwrap_or(FloatScalarWidth::F64), |d| d.width);
            self.rounding_boundaries
                .push(FloatRoundingBoundary::ComparisonBoundary {
                    expr_id: ret_expr_id,
                    compared_width,
                    unrounded_host_widened: false,
                    helper_callee,
                });
        }
        Ok((ret_expr_id, info))
    }

    fn eval_block_inner(
        &mut self,
        block: &HirBlock,
        helper_callee: Option<DefId>,
        call_depth: usize,
        return_info: &mut Option<(HirId, ExprEvalInfo)>,
        allow_return: bool,
        outer_return_tail: bool,
    ) -> Result<Option<(HirId, ExprEvalInfo)>, FloatContractDecline> {
        self.scopes.push(FxHashMap::default());
        let res = (|| {
            for stmt in &block.statements {
                if return_info.is_some() {
                    return Err(self.push_unsupported(
                        stmt.id,
                        FloatUnsupportedOpKind::UnsupportedControlFlow,
                        helper_callee,
                    ));
                }
                self.eval_stmt(stmt, helper_callee, call_depth, return_info, allow_return, outer_return_tail)?;
            }
            match &block.expr {
                Some(tail) if return_info.is_some() => {
                    Err(self.push_unsupported(tail.id, FloatUnsupportedOpKind::UnsupportedControlFlow, helper_callee))
                }
                Some(tail) => Ok(Some((
                    tail.id,
                    self.eval_expr(tail, helper_callee, call_depth, outer_return_tail)?,
                ))),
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
        return_info: &mut Option<(HirId, ExprEvalInfo)>,
        allow_return: bool,
        outer_return_tail: bool,
    ) -> Result<(), FloatContractDecline> {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                let err_id = local.init.as_ref().map_or(stmt.id, |e| e.id);
                if local.mutable || local.is_await || local.await_store.is_some() {
                    return Err(self.push_unsupported(
                        err_id,
                        FloatUnsupportedOpKind::UnsupportedControlFlow,
                        helper_callee,
                    ));
                }
                let Some(init) = local.init.as_ref() else {
                    return Err(self.push_unsupported(
                        stmt.id,
                        FloatUnsupportedOpKind::UnsupportedExpression,
                        helper_callee,
                    ));
                };
                let pre_len = self.rounding_boundaries.len();
                let init_info = self.eval_expr(init, helper_callee, call_depth, false)?;
                if let Some(store_info) = self.resolve_float_type(local.ty.or(init.ty), err_id)? {
                    if store_info.policy.is_some() || store_info.ranged {
                        self.push_risk(init.id, FloatExceptionalRiskKind::PolicyFloatTrapOrSaturate, helper_callee);
                    }
                    let existing_tail_store = self.rounding_boundaries.len() > pre_len
                        && matches!(
                            self.rounding_boundaries.last_mut(),
                            Some(FloatRoundingBoundary::IntermediateStore { expr_id, binding_def_id, .. })
                            if *expr_id == init.id && binding_def_id.is_none()
                        );
                    if existing_tail_store {
                        if let Some(FloatRoundingBoundary::IntermediateStore { binding_def_id, .. }) =
                            self.rounding_boundaries.last_mut()
                        {
                            *binding_def_id = Some(local.def_id);
                        }
                    } else {
                        let from_width = init_info.eval_width.unwrap_or(store_info.width);
                        self.rounding_boundaries
                            .push(FloatRoundingBoundary::IntermediateStore {
                                expr_id: init.id,
                                binding_def_id: Some(local.def_id),
                                from_width,
                                store_width: store_info.width,
                                helper_callee,
                            });
                    }
                    self.bind(local.def_id, ScopeEntry::FloatLocal(store_info));
                } else {
                    self.bind(local.def_id, ScopeEntry::NonFloat);
                }
                Ok(())
            }
            HirStatementKind::Expr(expr) => {
                self.eval_expr(expr, helper_callee, call_depth, false)?;
                Ok(())
            }
            HirStatementKind::Return(Some(expr)) => {
                if !allow_return || return_info.is_some() {
                    return Err(self.push_unsupported(
                        expr.id,
                        FloatUnsupportedOpKind::UnsupportedControlFlow,
                        helper_callee,
                    ));
                }
                let info = self.eval_expr(expr, helper_callee, call_depth, outer_return_tail)?;
                *return_info = Some((expr.id, info));
                Ok(())
            }
            HirStatementKind::Return(None) => Err(FloatContractDecline::MissingReturnTerm),
            HirStatementKind::Pass => Ok(()),
            _ => Err(self.push_unsupported(stmt.id, FloatUnsupportedOpKind::UnsupportedControlFlow, helper_callee)),
        }
    }

    fn eval_expr(
        &mut self,
        expr: &HirExpression,
        helper_callee: Option<DefId>,
        call_depth: usize,
        is_outer_return_tail: bool,
    ) -> Result<ExprEvalInfo, FloatContractDecline> {
        self.nodes_visited += 1;
        if self.nodes_visited > self.ctx.max_nodes {
            return Err(FloatContractDecline::HelperRecursionLimit { expr_id: expr.id });
        }
        let declared = self.resolve_float_type(expr.ty, expr.id)?;

        match &expr.kind {
            HirExpressionKind::Literal(lit) => match lit {
                HirLiteral::Float(val) | HirLiteral::FloatText { value: val, .. } => {
                    let info =
                        declared.unwrap_or(FloatTypeInfo { width: FloatScalarWidth::F64, policy: None, ranged: false });
                    self.note_literal_value_risks(expr.id, *val, helper_callee);
                    Ok(self.push_operand(expr.id, FloatOperandKind::Literal, info, helper_callee))
                }
                HirLiteral::NaN | HirLiteral::Infinity => {
                    let info =
                        declared.unwrap_or(FloatTypeInfo { width: FloatScalarWidth::F64, policy: None, ranged: false });
                    let risk = if matches!(lit, HirLiteral::NaN) {
                        FloatExceptionalRiskKind::PotentialNan
                    } else {
                        FloatExceptionalRiskKind::PotentialInfinity
                    };
                    self.push_risk(expr.id, risk, helper_callee);
                    Ok(self.push_operand(expr.id, FloatOperandKind::Literal, info, helper_callee))
                }
                HirLiteral::Int(_) | HirLiteral::IntText { .. } | HirLiteral::BigInt(_) | HirLiteral::Bool(_) => {
                    Ok(ExprEvalInfo::default())
                }
                _ => Err(self.push_unsupported(expr.id, FloatUnsupportedOpKind::UnsupportedExpression, helper_callee)),
            },
            HirExpressionKind::Path(def_id) => match self.lookup(*def_id) {
                Some(ScopeEntry::Point | ScopeEntry::NonFloat) => Ok(ExprEvalInfo::default()),
                Some(ScopeEntry::FloatAxis(info)) => {
                    let info = *info;
                    Ok(self.push_operand(expr.id, FloatOperandKind::SpaceAxis, info, helper_callee))
                }
                Some(ScopeEntry::FloatLocal(info)) => {
                    let info = *info;
                    Ok(self.push_operand(expr.id, FloatOperandKind::LocalLoad, info, helper_callee))
                }
                None => Ok(declared.map_or_else(ExprEvalInfo::default, |info| {
                    self.push_operand(expr.id, FloatOperandKind::CapturedScalarLoad, info, helper_callee)
                })),
            },
            HirExpressionKind::Field(object, name) => {
                let HirExpressionKind::Path(obj_id) = object.kind else {
                    return Err(self.push_unsupported(
                        expr.id,
                        FloatUnsupportedOpKind::UnsupportedExpression,
                        helper_callee,
                    ));
                };
                if !matches!(self.lookup(obj_id), Some(ScopeEntry::Point)) {
                    return Err(self.push_unsupported(
                        expr.id,
                        FloatUnsupportedOpKind::UnsupportedExpression,
                        helper_callee,
                    ));
                }
                let Some(axis) = self.spec.axes.iter().find(|axis| axis.name == *name) else {
                    return Err(self.push_unsupported(
                        expr.id,
                        FloatUnsupportedOpKind::UnsupportedExpression,
                        helper_callee,
                    ));
                };
                Ok(self
                    .resolve_float_type(Some(axis.ty), expr.id)?
                    .map_or_else(ExprEvalInfo::default, |info| {
                        self.push_operand(expr.id, FloatOperandKind::SpaceAxis, info, helper_callee)
                    }))
            }
            HirExpressionKind::Index(base, idx) => {
                self.eval_expr(base, helper_callee, call_depth, false)?;
                self.eval_expr(idx, helper_callee, call_depth, false)?;
                Ok(declared.map_or_else(ExprEvalInfo::default, |info| {
                    self.push_operand(expr.id, FloatOperandKind::IndexedLoad, info, helper_callee)
                }))
            }
            HirExpressionKind::Unary(op, inner) => match op {
                HirUnOp::Neg => {
                    let inner_info = self.eval_expr(inner, helper_callee, call_depth, false)?;
                    let Some(decl) = declared.or(inner_info.declared) else {
                        return Ok(ExprEvalInfo::default());
                    };
                    let eval_width = inner_info.eval_width.unwrap_or(decl.width);
                    self.rounding_boundaries
                        .push(FloatRoundingBoundary::ArithmeticOp {
                            expr_id: expr.id,
                            op: FloatArithOp::Neg,
                            eval_width,
                            rounds_after_op: false,
                            contraction: FloatContractionPolicy::ExplicitFmaOnly,
                            helper_callee,
                        });
                    self.push_risk(expr.id, FloatExceptionalRiskKind::SignedZeroSensitive, helper_callee);
                    Ok(ExprEvalInfo {
                        declared: Some(decl),
                        eval_width: Some(eval_width),
                        has_rounding_op: inner_info.has_rounding_op,
                        widened_from_narrow: inner_info.widened_from_narrow,
                    })
                }
                HirUnOp::Not => {
                    self.eval_expr(inner, helper_callee, call_depth, false)?;
                    Ok(ExprEvalInfo::default())
                }
                HirUnOp::BitNot => {
                    Err(self.push_unsupported(expr.id, FloatUnsupportedOpKind::BitwiseOrReinterpret, helper_callee))
                }
            },
            HirExpressionKind::Binary(op, lhs, rhs) => {
                self.eval_binary(expr, *op, lhs, rhs, declared, helper_callee, call_depth)
            }
            HirExpressionKind::Conversion { source, target, recovery, route, implicit, .. } => self.eval_conversion(
                expr.id,
                source,
                target,
                recovery.as_deref(),
                route.is_some(),
                implicit.is_some(),
                is_outer_return_tail,
                helper_callee,
                call_depth,
            ),
            HirExpressionKind::Widen { operand, to, .. } => {
                let src_info = self.eval_expr(operand, helper_callee, call_depth, false)?;
                if let Some(dst_float) = self.resolve_float_type(Some(*to), expr.id)? {
                    let from_width = src_info
                        .eval_width
                        .or_else(|| src_info.declared.map(|d| d.width))
                        .unwrap_or(dst_float.width);
                    self.rounding_boundaries
                        .push(FloatRoundingBoundary::Conversion {
                            expr_id: expr.id,
                            from_width,
                            to_width: dst_float.width,
                            exact_widening: from_width.is_lossless_to(dst_float.width),
                            helper_callee,
                        });
                    Ok(ExprEvalInfo {
                        declared: Some(dst_float),
                        eval_width: Some(dst_float.width),
                        has_rounding_op: false,
                        widened_from_narrow: src_info.widened_from_narrow
                            || (from_width.is_narrow() && !dst_float.width.is_narrow()),
                    })
                } else {
                    Ok(ExprEvalInfo::default())
                }
            }
            HirExpressionKind::Ascribe { source, entries: None, .. } => {
                self.eval_expr(source, helper_callee, call_depth, is_outer_return_tail)
            }
            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    return Err(self.push_unsupported(
                        expr.id,
                        FloatUnsupportedOpKind::OpaqueOrEffectfulCall,
                        helper_callee,
                    ));
                }
                self.eval_expr(inner, helper_callee, call_depth, is_outer_return_tail)
            }
            HirExpressionKind::Block(block) => {
                let mut ignored = None;
                let tail = self.eval_block_inner(block, helper_callee, call_depth, &mut ignored, false, false)?;
                Ok(tail.map_or_else(ExprEvalInfo::default, |(_, info)| info))
            }
            HirExpressionKind::If { cond, then_block, then_catch, else_block } => self.eval_if(
                expr.id,
                cond,
                then_block,
                then_catch.is_some(),
                else_block.as_ref(),
                declared,
                helper_callee,
                call_depth,
            ),
            HirExpressionKind::Reduction { .. } => self.eval_inner_reduction(expr, helper_callee, call_depth),
            HirExpressionKind::MethodCall(receiver, name, generics, args, err_conv) => {
                self.eval_method_call(expr, receiver, *name, generics, args, *err_conv, helper_callee, call_depth)
            }
            HirExpressionKind::Call(callee, generics, args, err_conv) => {
                self.eval_call(expr, callee, generics, args, *err_conv, helper_callee, call_depth)
            }
            HirExpressionKind::Tuple(elems, _) => {
                for elem in elems {
                    self.eval_expr(elem, helper_callee, call_depth, false)?;
                }
                Ok(ExprEvalInfo::default())
            }
            HirExpressionKind::Range { start, end, step, .. } => {
                self.eval_expr(start, helper_callee, call_depth, false)?;
                self.eval_expr(end, helper_callee, call_depth, false)?;
                if let Some(step_expr) = step {
                    self.eval_expr(step_expr, helper_callee, call_depth, false)?;
                }
                Ok(ExprEvalInfo::default())
            }
            _ => Err(self.push_unsupported(expr.id, FloatUnsupportedOpKind::UnsupportedExpression, helper_callee)),
        }
    }

    fn eval_if(
        &mut self,
        expr_id: HirId,
        cond: &HirExpression,
        then_block: &HirBlock,
        has_catch: bool,
        else_block: Option<&HirBlock>,
        declared: Option<FloatTypeInfo>,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExprEvalInfo, FloatContractDecline> {
        if has_catch {
            return Err(self.push_unsupported(expr_id, FloatUnsupportedOpKind::UnsupportedControlFlow, helper_callee));
        }
        self.eval_expr(cond, helper_callee, call_depth, false)?;
        let mut then_ret = None;
        let then_tail = self.eval_block_inner(then_block, helper_callee, call_depth, &mut then_ret, false, false)?;
        let else_tail = if let Some(eb) = else_block {
            let mut else_ret = None;
            self.eval_block_inner(eb, helper_callee, call_depth, &mut else_ret, false, false)?
        } else {
            None
        };
        let Some(if_decl) = declared.or_else(|| then_tail.and_then(|(_, i)| i.declared)) else {
            return Ok(ExprEvalInfo::default());
        };
        for branch_tail in [then_tail, else_tail].into_iter().flatten() {
            let (branch_expr_id, branch_info) = branch_tail;
            if let Some(branch_ew) = branch_info.eval_width
                && branch_ew != if_decl.width
                && if_decl.is_plain_narrow()
            {
                self.rounding_boundaries
                    .push(FloatRoundingBoundary::IntermediateStore {
                        expr_id: branch_expr_id,
                        binding_def_id: None,
                        from_width: branch_ew,
                        store_width: if_decl.width,
                        helper_callee,
                    });
            }
        }
        Ok(ExprEvalInfo {
            declared: Some(if_decl),
            eval_width: Some(if_decl.width),
            has_rounding_op: false,
            widened_from_narrow: false,
        })
    }

    fn eval_conversion(
        &mut self,
        expr_id: HirId,
        source: &HirExpression,
        target: &HirConversionTarget,
        recovery: Option<&HirExpression>,
        has_route: bool,
        is_implicit: bool,
        is_outer_return_tail: bool,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExprEvalInfo, FloatContractDecline> {
        if has_route || recovery.is_some() {
            return Err(self.push_unsupported(expr_id, FloatUnsupportedOpKind::UnsupportedExpression, helper_callee));
        }
        let src_info = self.eval_expr(source, helper_callee, call_depth, false)?;
        let HirConversionTarget::Type(dst_ty) = target;
        let Some(dst_float) = self.resolve_float_type(Some(*dst_ty), expr_id)? else {
            return Err(self.push_unsupported(expr_id, FloatUnsupportedOpKind::BitwiseOrReinterpret, helper_callee));
        };
        if dst_float.policy.is_some() || dst_float.ranged {
            self.push_risk(expr_id, FloatExceptionalRiskKind::PolicyFloatTrapOrSaturate, helper_callee);
        }
        let from_width = src_info
            .eval_width
            .or_else(|| src_info.declared.map(|d| d.width))
            .unwrap_or(dst_float.width);
        let mut widened_from_narrow = false;
        if src_info.declared.is_none() {
            self.push_operand(source.id, FloatOperandKind::ConversionInput, dst_float, helper_callee);
        } else {
            let exact_widening = from_width.is_lossless_to(dst_float.width);
            widened_from_narrow =
                src_info.widened_from_narrow || (from_width.is_narrow() && !dst_float.width.is_narrow());
            self.rounding_boundaries
                .push(FloatRoundingBoundary::Conversion {
                    expr_id,
                    from_width,
                    to_width: dst_float.width,
                    exact_widening,
                    helper_callee,
                });
            if !is_implicit
                && dst_float.width.is_narrow()
                && (from_width != dst_float.width || src_info.has_rounding_op)
            {
                if is_outer_return_tail {
                    self.rounding_boundaries
                        .push(FloatRoundingBoundary::ReturnStore {
                            expr_id,
                            from_width,
                            store_width: dst_float.width,
                            helper_callee,
                        });
                } else {
                    self.rounding_boundaries
                        .push(FloatRoundingBoundary::IntermediateStore {
                            expr_id,
                            binding_def_id: None,
                            from_width,
                            store_width: dst_float.width,
                            helper_callee,
                        });
                }
                widened_from_narrow = false;
            }
        }
        Ok(ExprEvalInfo {
            declared: Some(dst_float),
            eval_width: Some(dst_float.width),
            has_rounding_op: false,
            widened_from_narrow,
        })
    }

    fn eval_binary(
        &mut self,
        expr: &HirExpression,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        declared: Option<FloatTypeInfo>,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExprEvalInfo, FloatContractDecline> {
        let lhs_info = self.eval_expr(lhs, helper_callee, call_depth, false)?;
        let rhs_info = self.eval_expr(rhs, helper_callee, call_depth, false)?;
        if matches!(
            op,
            HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor | HirBinOp::Shl | HirBinOp::Shr
        ) {
            return Err(self.push_unsupported(expr.id, FloatUnsupportedOpKind::BitwiseOrReinterpret, helper_callee));
        }
        if matches!(
            op,
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
        ) {
            if let Some(op_decl) = lhs_info.declared.or(rhs_info.declared) {
                let operand_widened = |info: ExprEvalInfo| {
                    self.policy.implicit_host_widening_enabled
                        && info.eval_width == Some(FloatScalarWidth::F64)
                        && (info.declared.is_some_and(FloatTypeInfo::is_plain_narrow)
                            || (info.has_rounding_op && info.widened_from_narrow))
                };
                let unrounded_host_widened = operand_widened(lhs_info) || operand_widened(rhs_info);
                let compared_width = if unrounded_host_widened {
                    FloatScalarWidth::F64
                } else {
                    lhs_info
                        .eval_width
                        .or(rhs_info.eval_width)
                        .unwrap_or(op_decl.width)
                };
                self.rounding_boundaries
                    .push(FloatRoundingBoundary::ComparisonBoundary {
                        expr_id: expr.id,
                        compared_width,
                        unrounded_host_widened,
                        helper_callee,
                    });
            }
            return Ok(ExprEvalInfo::default());
        }
        if matches!(op, HirBinOp::And | HirBinOp::Or) {
            return Ok(ExprEvalInfo::default());
        }
        let arith_op = match op {
            HirBinOp::Add => FloatArithOp::Add,
            HirBinOp::Sub => FloatArithOp::Sub,
            HirBinOp::Mul => FloatArithOp::Mul,
            HirBinOp::Div => FloatArithOp::Div,
            HirBinOp::TrueDiv => FloatArithOp::TrueDiv,
            HirBinOp::Mod => FloatArithOp::Mod,
            _ => {
                return Err(self.push_unsupported(
                    expr.id,
                    FloatUnsupportedOpKind::UnsupportedExpression,
                    helper_callee,
                ));
            }
        };
        let Some(float_decl) = declared.or(lhs_info.declared).or(rhs_info.declared) else {
            return Ok(ExprEvalInfo::default());
        };
        let (eval_width, rounds_after_op) =
            if self.policy.implicit_host_widening_enabled && float_decl.is_plain_narrow() {
                (FloatScalarWidth::F64, false)
            } else {
                (float_decl.width, true)
            };
        let contraction = match arith_op {
            FloatArithOp::Add | FloatArithOp::Sub | FloatArithOp::Mul => self.policy.default_contraction,
            FloatArithOp::Div | FloatArithOp::TrueDiv | FloatArithOp::Mod | FloatArithOp::Neg => {
                FloatContractionPolicy::ExplicitFmaOnly
            }
        };
        self.rounding_boundaries
            .push(FloatRoundingBoundary::ArithmeticOp {
                expr_id: expr.id,
                op: arith_op,
                eval_width,
                rounds_after_op,
                contraction,
                helper_callee,
            });
        self.push_risk(expr.id, FloatExceptionalRiskKind::SignedZeroSensitive, helper_callee);
        self.push_risk(expr.id, FloatExceptionalRiskKind::PotentialNan, helper_callee);
        self.push_risk(expr.id, FloatExceptionalRiskKind::PotentialInfinity, helper_callee);
        if matches!(arith_op, FloatArithOp::Div | FloatArithOp::TrueDiv | FloatArithOp::Mod) {
            self.push_risk(expr.id, FloatExceptionalRiskKind::DivisionOrMod, helper_callee);
        }
        if float_decl.policy.is_some()
            || float_decl.ranged
            || lhs_info
                .declared
                .is_some_and(|d| d.policy.is_some() || d.ranged)
            || rhs_info
                .declared
                .is_some_and(|d| d.policy.is_some() || d.ranged)
        {
            self.push_risk(expr.id, FloatExceptionalRiskKind::PolicyFloatTrapOrSaturate, helper_callee);
        }
        let widened_from_narrow = lhs_info.widened_from_narrow
            || rhs_info.widened_from_narrow
            || (float_decl.is_plain_narrow() && eval_width == FloatScalarWidth::F64);
        Ok(ExprEvalInfo {
            declared: Some(float_decl),
            eval_width: Some(eval_width),
            has_rounding_op: true,
            widened_from_narrow,
        })
    }

    fn eval_inner_reduction(
        &mut self,
        expr: &HirExpression,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExprEvalInfo, FloatContractDecline> {
        let HirExpressionKind::Reduction {
            op,
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
        } = &expr.kind
        else {
            return Err(self.push_unsupported(expr.id, FloatUnsupportedOpKind::UnsupportedExpression, helper_callee));
        };
        if *op != HirReductionOp::Sum
            || group.is_some()
            || !lockstep.is_empty()
            || !walk_coordinates.is_empty()
            || identity.is_some()
            || *mutable
            || !prelude.is_empty()
            || raw_binding.is_some()
            || *filum == Some(HirFilumDirective::Lane)
        {
            return Err(self.push_unsupported(expr.id, FloatUnsupportedOpKind::UnsupportedExpression, helper_callee));
        }
        let Some((elem_def, _)) = binding else {
            return Err(self.push_unsupported(expr.id, FloatUnsupportedOpKind::UnsupportedExpression, helper_callee));
        };
        let Some(inner_body) = body.as_ref() else {
            return Err(FloatContractDecline::MissingReturnTerm);
        };
        self.eval_expr(source, helper_callee, call_depth, false)?;

        self.scopes.push(FxHashMap::default());
        let (is_tensor_source, elem_float) = source.ty.map_or((false, None), |src_ty| {
            let (_, peeled) = self.types.peel_access_marker(src_ty);
            let (is_tensor, inner) = match self.types.get(peeled) {
                Type::Tensor(inner, _) => (true, Some(*inner)),
                Type::Array(inner)
                | Type::Vector(inner, _)
                | Type::Matrix(inner, _)
                | Type::RangedArray { element: inner, .. } => (false, Some(*inner)),
                _ => (false, None),
            };
            (is_tensor, inner.and_then(|t| classify_float_type(self.types, t)))
        });
        self.bind(*elem_def, elem_float.map_or(ScopeEntry::NonFloat, ScopeEntry::FloatLocal));
        for (coord_def, _) in coordinates {
            self.bind(*coord_def, ScopeEntry::NonFloat);
        }
        let inner_res = (|| {
            if let Some(filter_expr) = filter {
                self.eval_expr(filter_expr, helper_callee, call_depth, false)?;
            }
            self.eval_body(inner_body, helper_callee, call_depth, BodyReturnKind::InnerSum)
        })();
        self.scopes.pop();
        let (_, inner_info) = inner_res?;

        let acc_decl = self
            .resolve_float_type(expr.ty, expr.id)?
            .or(inner_info.declared)
            .ok_or_else(|| {
                self.push_unsupported(expr.id, FloatUnsupportedOpKind::UnsupportedExpression, helper_callee)
            })?;
        let accumulator_width = acc_decl.width;
        let term_width = inner_info.declared.map_or(accumulator_width, |d| d.width);

        let is_ordered = *filum == Some(HirFilumDirective::Ordered);
        if is_ordered && matches!(self.policy.target, FloatTargetKind::HostClif) {
            let range_source = matches!(source.kind, HirExpressionKind::Range { .. });
            let valid_acc = acc_decl.policy.is_none()
                && !acc_decl.ranged
                && matches!(accumulator_width, FloatScalarWidth::F32 | FloatScalarWidth::F64);
            if range_source || !is_tensor_source || !valid_acc || term_width != accumulator_width {
                return Err(self.push_unsupported(
                    expr.id,
                    FloatUnsupportedOpKind::UnsupportedExpression,
                    helper_callee,
                ));
            }
        }

        let rule = if is_ordered
            || (matches!(self.policy.target, FloatTargetKind::DeviceKir { .. })
                && self.policy.determinism == FloatDeterminismMode::Deterministic)
        {
            if self.policy.ordered_partials == 0 || !self.policy.ordered_partials.is_power_of_two() {
                return Err(FloatContractDecline::UnknownTargetOrPolicy);
            }
            FloatSumRule::DefinedHalvingTree { partials: self.policy.ordered_partials, accumulator_width }
        } else {
            match &self.policy.target {
                FloatTargetKind::HostClif if self.policy.use_exact_dyadic_sum => FloatSumRule::ExactDyadicF64Once,
                FloatTargetKind::HostClif => FloatSumRule::SequentialLeftToRight { accumulator_width },
                FloatTargetKind::DeviceKir { .. } => FloatSumRule::HardwareTargetOrder { accumulator_width },
            }
        };
        let term_rounds_before_sum = (term_width.is_narrow()
            && (self.policy.implicit_host_widening_enabled
                || !matches!(self.policy.widening, FloatWideningMode::ExactBinary64PerOperation)))
            || inner_info.has_rounding_op;

        self.rounding_boundaries
            .push(FloatRoundingBoundary::InnerSum {
                expr_id: expr.id,
                term_width,
                accumulator_width,
                rule,
                term_rounds_before_sum,
                helper_callee,
            });
        self.push_risk(expr.id, FloatExceptionalRiskKind::SignedZeroSensitive, helper_callee);
        self.push_risk(expr.id, FloatExceptionalRiskKind::PotentialNan, helper_callee);
        self.push_risk(expr.id, FloatExceptionalRiskKind::PotentialInfinity, helper_callee);
        Ok(ExprEvalInfo {
            declared: Some(acc_decl),
            eval_width: Some(accumulator_width),
            has_rounding_op: true,
            widened_from_narrow: false,
        })
    }

    fn eval_method_call(
        &mut self,
        call_expr: &HirExpression,
        receiver: &HirExpression,
        name: Symbol,
        generics: &[TypeId],
        args: &[HirCallArg],
        err_conv: Option<DefId>,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExprEvalInfo, FloatContractDecline> {
        let call_expr_id = call_expr.id;
        if generics.is_empty()
            && args.is_empty()
            && err_conv.is_none()
            && let HirExpressionKind::Path(recv_id) = receiver.kind
            && matches!(self.lookup(recv_id), Some(ScopeEntry::Point))
            && let Some(method_spec) = self.spec.method(name)
            && let Some(space_method) = self.frozen.space_method(method_spec.def_id)
        {
            if self.active_callees.contains(&method_spec.def_id) || call_depth + 1 > self.ctx.max_call_depth {
                return Err(FloatContractDecline::HelperRecursionLimit { expr_id: call_expr_id });
            }
            let mut method_root = FxHashMap::default();
            for axis in &self.candidate.axes {
                let entry = self
                    .resolve_float_type(Some(axis.ty), call_expr_id)?
                    .map_or(ScopeEntry::NonFloat, ScopeEntry::FloatAxis);
                method_root.insert(axis.def_id, entry);
            }
            let saved = std::mem::replace(&mut self.scopes, vec![method_root]);
            self.active_callees.push(method_spec.def_id);
            let body_res = self.eval_expr(&space_method.body, Some(method_spec.def_id), call_depth + 1, false);
            self.active_callees.pop();
            self.scopes = saved;
            let body_info = body_res?;
            let ret_float = self.resolve_float_type(Some(space_method.ret_ty), call_expr_id)?;
            if let Some(rf) = ret_float {
                if let Some(ew) = body_info.eval_width
                    && ew != rf.width
                    && rf.is_plain_narrow()
                {
                    self.rounding_boundaries
                        .push(FloatRoundingBoundary::IntermediateStore {
                            expr_id: call_expr_id,
                            binding_def_id: None,
                            from_width: ew,
                            store_width: rf.width,
                            helper_callee: Some(method_spec.def_id),
                        });
                }
                return Ok(ExprEvalInfo {
                    declared: Some(rf),
                    eval_width: Some(rf.width),
                    has_rounding_op: false,
                    widened_from_narrow: false,
                });
            }
            return Ok(ExprEvalInfo::default());
        }
        let is_math = self.interner.is_some_and(|interner| {
            let resolved = interner.resolve(name);
            MirMathFunction::from_latin_name(resolved).is_some() || IntrinsicId::from_canonical_key(resolved).is_some()
        });
        let kind = if is_math {
            FloatUnsupportedOpKind::TranscendentalOrMathMethod
        } else {
            FloatUnsupportedOpKind::OpaqueOrEffectfulCall
        };
        Err(self.push_unsupported(call_expr_id, kind, helper_callee))
    }

    fn eval_call(
        &mut self,
        call_expr: &HirExpression,
        callee_expr: &HirExpression,
        generics: &[TypeId],
        args: &[HirCallArg],
        err_conv: Option<DefId>,
        helper_callee: Option<DefId>,
        call_depth: usize,
    ) -> Result<ExprEvalInfo, FloatContractDecline> {
        let call_expr_id = call_expr.id;
        let HirExpressionKind::Path(callee_def) = callee_expr.kind else {
            return Err(self.push_unsupported(
                call_expr_id,
                FloatUnsupportedOpKind::OpaqueOrEffectfulCall,
                helper_callee,
            ));
        };
        if !generics.is_empty() || self.lookup(callee_def).is_some() || err_conv.is_some() {
            return Err(self.push_unsupported(
                call_expr_id,
                FloatUnsupportedOpKind::OpaqueOrEffectfulCall,
                helper_callee,
            ));
        }
        let Some((function, body)) = self
            .frozen
            .local_function(callee_def)
            .and_then(|f| validate_pure_helper(f, args).map(|b| (f, b)))
        else {
            return Err(self.push_unsupported(
                call_expr_id,
                FloatUnsupportedOpKind::OpaqueOrEffectfulCall,
                helper_callee,
            ));
        };
        let mut arg_evals = Vec::with_capacity(args.len());
        for arg in args {
            arg_evals.push(self.eval_expr(&arg.expr, helper_callee, call_depth, false)?);
        }
        if self.active_callees.contains(&callee_def) || call_depth + 1 > self.ctx.max_call_depth {
            return Err(FloatContractDecline::HelperRecursionLimit { expr_id: call_expr_id });
        }
        let mut helper_root = FxHashMap::default();
        for (param, arg_eval) in function.params.iter().zip(arg_evals) {
            if let Some(param_float) = self.resolve_float_type(Some(param.ty), call_expr_id)? {
                let from_width = arg_eval.eval_width.unwrap_or(param_float.width);
                if from_width != param_float.width || arg_eval.has_rounding_op {
                    self.rounding_boundaries
                        .push(FloatRoundingBoundary::IntermediateStore {
                            expr_id: call_expr_id,
                            binding_def_id: Some(param.def_id),
                            from_width,
                            store_width: param_float.width,
                            helper_callee: Some(callee_def),
                        });
                }
                helper_root.insert(param.def_id, ScopeEntry::FloatLocal(param_float));
            } else {
                helper_root.insert(param.def_id, ScopeEntry::NonFloat);
            }
        }
        let saved = std::mem::replace(&mut self.scopes, vec![helper_root]);
        self.active_callees.push(callee_def);
        let body_res = self.eval_body(body, Some(callee_def), call_depth + 1, BodyReturnKind::CalleeReturn);
        self.active_callees.pop();
        self.scopes = saved;
        let (_, body_info) = body_res?;
        let ret_float = self.resolve_float_type(function.ret_ty.or(call_expr.ty), call_expr_id)?;
        if let Some(rf) = ret_float {
            if let Some(ew) = body_info.eval_width
                && ew != rf.width
                && rf.is_plain_narrow()
            {
                self.rounding_boundaries
                    .push(FloatRoundingBoundary::IntermediateStore {
                        expr_id: call_expr_id,
                        binding_def_id: None,
                        from_width: ew,
                        store_width: rf.width,
                        helper_callee: Some(callee_def),
                    });
            }
            return Ok(ExprEvalInfo {
                declared: Some(rf),
                eval_width: Some(rf.width),
                has_rounding_op: false,
                widened_from_narrow: false,
            });
        }
        Ok(ExprEvalInfo::default())
    }
}

fn validate_pure_helper<'a>(function: &'a HirFunction, args: &[HirCallArg]) -> Option<&'a HirBlock> {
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

/// Record the read-only source floating-point evaluation contract for a space extremum candidate.
///
/// Strictly read-only: never mutates HIR, MIR, or `FunctionBuilder.errors`.
///
/// # Errors
/// Returns [`FloatContractDecline`] when safety was declined, the candidate is non-floating-point,
/// the target/policy is unknown, a float width is unsupported, helper recursion exceeds limits, or
/// an unsupported expression/call appears.
#[allow(dead_code)]
pub(crate) fn record_float_evaluation_contract(
    candidate: &SpaceExtremumCandidate,
    reduction: ReductionExpr<'_>,
    spec: &SpaceDomainSpec,
    safety: &SpaceSafetyReport,
    types: &TypeTable,
    frozen: &FrozenDeclarationMaps<'_>,
    ctx: &FloatEvalContext,
    interner: Option<&Interner>,
) -> FloatContractResult {
    if !safety.can_reuse_under_mask() {
        let reason = match &safety.legality {
            ReuseLegality::Declined { reason, .. } => reason.clone(),
            _ => SafetyDeclineReason::UnsupportedExpression,
        };
        return Err(FloatContractDecline::SafetyNotAdmitted(reason));
    }
    let (policy, term_width, result_width) = derive_policy_identity(candidate, ctx)?;
    let Some(body) = reduction.body else {
        return Err(FloatContractDecline::MissingReturnTerm);
    };

    let mut root = FxHashMap::default();
    root.insert(candidate.binders.point_binding, ScopeEntry::Point);
    for coord in candidate.binders.coordinate_bindings.iter().flatten() {
        root.insert(*coord, ScopeEntry::NonFloat);
    }
    for binding in &candidate.binders.destructured_axes {
        if let Some(axis) = candidate.axes.get(binding.axis_index) {
            let entry = classify_float_type(types, axis.ty).map_or(ScopeEntry::NonFloat, ScopeEntry::FloatAxis);
            root.insert(binding.local_def_id, entry);
        }
    }

    let mut recorder = ContractRecorder {
        candidate,
        spec,
        types,
        frozen,
        ctx,
        interner,
        policy: policy.clone(),
        operand_widths: Vec::new(),
        rounding_boundaries: Vec::new(),
        exceptional_value_risks: Vec::new(),
        unsupported_ops: Vec::new(),
        nodes_visited: 0,
        active_callees: Vec::new(),
        scopes: vec![root],
    };
    if let Some(filter_expr) = reduction.filter {
        recorder.eval_expr(filter_expr, None, 0, false)?;
    }
    if let Some(identity_expr) = reduction.identity {
        let id_info = recorder.eval_expr(identity_expr, None, 0, false)?;
        if id_info.declared.is_none() {
            return Err(recorder.push_unsupported(
                identity_expr.id,
                FloatUnsupportedOpKind::UnsupportedExpression,
                None,
            ));
        }
    }
    recorder.eval_body(body, None, 0, BodyReturnKind::OuterReduction)?;

    Ok(FloatEvaluationContract {
        candidate_id: candidate.expr_id,
        policy,
        factoring_admitted: false,
        term_width,
        result_width,
        operand_widths: recorder.operand_widths,
        rounding_boundaries: recorder.rounding_boundaries,
        exceptional_value_risks: recorder.exceptional_value_risks,
        unsupported_ops: recorder.unsupported_ops,
    })
}

impl FunctionBuilder<'_> {
    /// Read-only entry point recording the source floating-point evaluation contract.
    ///
    /// # Errors
    /// Returns [`FloatContractDecline`] when the candidate or expression cannot be contracted.
    #[allow(dead_code)]
    pub(in crate::lower) fn record_space_extremum_float_contract(
        &self,
        candidate: &SpaceExtremumCandidate,
        reduction: ReductionExpr<'_>,
        safety: &SpaceSafetyReport,
        ctx: &FloatEvalContext,
    ) -> FloatContractResult {
        let Some(spec) = self.types.space_domain(candidate.space_def_id) else {
            return Err(FloatContractDecline::UnknownTargetOrPolicy);
        };
        record_float_evaluation_contract(
            candidate,
            reduction,
            spec,
            safety,
            self.types,
            self.context.frozen.as_ref(),
            ctx,
            self.context.interner,
        )
    }
}

/// Pure-Rust expression tree for the independent direct floating-point reference evaluator.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub enum DirectFloatExpr {
    Const(f64),
    Var(usize),
    Neg(Box<Self>),
    Binary {
        op: FloatBinaryOp,
        lhs: Box<Self>,
        rhs: Box<Self>,
    },
    Store {
        width: FloatScalarWidth,
        inner: Box<Self>,
    },
    Sum {
        terms: Vec<Self>,
        term_width: FloatScalarWidth,
        rule: FloatSumRule,
    },
}

/// Errors produced by the direct floating-point reference evaluator.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectEvalError {
    MissingVariable(usize),
    InvalidHalvingPartials(u32),
    NonDeterministicSumOrder,
    ExactSumOverflow,
    TrappedNonFinite,
}

/// Divisor-sign floating-point floor remainder matching `radix-mir-clif-lower`'s `float_floor_rem`.
#[allow(dead_code)]
#[must_use]
pub fn float_floor_rem(a: f64, b: f64) -> f64 {
    let rest = a % b;
    if rest == 0.0 {
        0.0_f64.copysign(b)
    } else if (rest < 0.0) ^ (b < 0.0) {
        rest + b
    } else {
        rest
    }
}

/// Evaluate a slice of floating-point terms under a concrete [`FloatSumRule`].
///
/// # Errors
/// Returns [`DirectEvalError`] if `partials` is not a power of two, `HardwareTargetOrder` is
/// requested, or exact dyadic summation overflows its exponent bins.
#[allow(dead_code)]
pub fn eval_direct_sum(terms: &[f64], rule: FloatSumRule) -> Result<f64, DirectEvalError> {
    match rule {
        FloatSumRule::SequentialLeftToRight { accumulator_width } => Ok(terms.iter().fold(0.0_f64, |acc, &t| {
            let term = accumulator_width.round_f64(t);
            accumulator_width.round_f64(acc + term)
        })),
        FloatSumRule::DefinedHalvingTree { partials, accumulator_width } => {
            if partials == 0 || !partials.is_power_of_two() {
                return Err(DirectEvalError::InvalidHalvingPartials(partials));
            }
            let count = partials as usize;
            let mut part = vec![0.0_f64; count];
            for (i, &value) in terms.iter().enumerate() {
                let slot = i % count;
                let term = accumulator_width.round_f64(value);
                part[slot] = accumulator_width.round_f64(part[slot] + term);
            }
            let mut step = count / 2;
            while step >= 1 {
                for p in 0..step {
                    part[p] = accumulator_width.round_f64(part[p] + part[p + step]);
                }
                step /= 2;
            }
            Ok(part[0])
        }
        FloatSumRule::ExactDyadicF64Once => {
            let mut acc = ExactF64Sum::default();
            for &t in terms {
                if acc.add(t).is_none() {
                    return Err(DirectEvalError::ExactSumOverflow);
                }
            }
            acc.total().ok_or(DirectEvalError::ExactSumOverflow)
        }
        FloatSumRule::HardwareTargetOrder { .. } => Err(DirectEvalError::NonDeterministicSumOrder),
    }
}

fn apply_widening_rounding(
    raw: f64,
    widening: FloatWideningMode,
    declared_width: FloatScalarWidth,
) -> Result<f64, DirectEvalError> {
    match widening {
        FloatWideningMode::HostWidenToF64RoundAtStore | FloatWideningMode::PerOperationDeclaredWidth => {
            Ok(declared_width.round_f64(raw))
        }
        FloatWideningMode::ExactBinary64PerOperation => Ok(raw),
        FloatWideningMode::PolicyFloatUnwidened(FloatPolicy::Trapping) => {
            let rounded = declared_width.round_f64(raw);
            if declared_width.float_format().trapping_store_fails(rounded) {
                Err(DirectEvalError::TrappedNonFinite)
            } else {
                Ok(rounded)
            }
        }
        FloatWideningMode::PolicyFloatUnwidened(FloatPolicy::Saturating) => {
            let rounded = declared_width
                .float_format()
                .finite_saturating_round_f64(raw);
            if rounded.is_nan() {
                Err(DirectEvalError::TrappedNonFinite)
            } else {
                Ok(rounded)
            }
        }
    }
}

fn eval_direct_input(
    val: f64,
    widening: FloatWideningMode,
    declared_width: FloatScalarWidth,
) -> Result<f64, DirectEvalError> {
    match widening {
        FloatWideningMode::HostWidenToF64RoundAtStore | FloatWideningMode::ExactBinary64PerOperation => Ok(val),
        other => apply_widening_rounding(val, other, declared_width),
    }
}

fn eval_direct_inner(
    expr: &DirectFloatExpr,
    widening: FloatWideningMode,
    declared_width: FloatScalarWidth,
    env: &[f64],
) -> Result<f64, DirectEvalError> {
    match expr {
        DirectFloatExpr::Const(v) => eval_direct_input(*v, widening, declared_width),
        DirectFloatExpr::Var(idx) => {
            let val = env
                .get(*idx)
                .copied()
                .ok_or(DirectEvalError::MissingVariable(*idx))?;
            eval_direct_input(val, widening, declared_width)
        }
        DirectFloatExpr::Neg(inner) => Ok(-eval_direct_inner(inner, widening, declared_width, env)?),
        DirectFloatExpr::Binary { op, lhs, rhs } => {
            let l = eval_direct_inner(lhs, widening, declared_width, env)?;
            let r = eval_direct_inner(rhs, widening, declared_width, env)?;
            let raw = match op {
                FloatBinaryOp::Add => l + r,
                FloatBinaryOp::Sub => l - r,
                FloatBinaryOp::Mul => l * r,
                FloatBinaryOp::Div | FloatBinaryOp::TrueDiv => l / r,
                FloatBinaryOp::Mod => float_floor_rem(l, r),
            };
            match widening {
                FloatWideningMode::HostWidenToF64RoundAtStore => Ok(raw),
                other => apply_widening_rounding(raw, other, declared_width),
            }
        }
        DirectFloatExpr::Store { width, inner } => {
            let v = eval_direct_inner(inner, widening, declared_width, env)?;
            let store_mode = match widening {
                FloatWideningMode::PolicyFloatUnwidened(p) => FloatWideningMode::PolicyFloatUnwidened(p),
                _ => FloatWideningMode::PerOperationDeclaredWidth,
            };
            apply_widening_rounding(v, store_mode, *width)
        }
        DirectFloatExpr::Sum { terms, term_width, rule } => {
            let mut evaluated = Vec::with_capacity(terms.len());
            for term in terms {
                let raw = eval_direct_inner(term, widening, *term_width, env)?;
                let item = match widening {
                    FloatWideningMode::HostWidenToF64RoundAtStore if !term_width.is_narrow() => raw,
                    _ => term_width.round_f64(raw),
                };
                evaluated.push(item);
            }
            eval_direct_sum(&evaluated, *rule)
        }
    }
}

/// Evaluate a [`DirectFloatExpr`] under a concrete [`FloatEvalPolicyIdentity`] and declared width.
///
/// # Errors
/// Returns [`DirectEvalError`] on missing variable, invalid sum partials, non-deterministic sum
/// order, or trapping policy failure.
#[allow(dead_code)]
pub fn eval_direct_under_policy(
    expr: &DirectFloatExpr,
    policy: &FloatEvalPolicyIdentity,
    declared_width: FloatScalarWidth,
    env: &[f64],
) -> Result<f64, DirectEvalError> {
    let raw = eval_direct_inner(expr, policy.widening, declared_width, env)?;
    apply_widening_rounding(raw, policy.widening, declared_width)
}

/// Candidate score paired with its declaration-order ordinal for direct extremum comparison.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectExtremumCandidate {
    pub score: f64,
    pub ordinal: usize,
}

/// Combine two extremum candidates under [`FloatComparisonContract`] matching `combine_reduction_bucket`.
#[allow(dead_code)]
#[must_use]
pub fn combine_direct_extremum(
    contract: &FloatComparisonContract,
    current: Option<DirectExtremumCandidate>,
    next: DirectExtremumCandidate,
) -> DirectExtremumCandidate {
    let Some(cur) = current else {
        return next;
    };
    if cur.score.is_nan() && !next.score.is_nan() {
        return next;
    }
    if !cur.score.is_nan() && next.score.is_nan() {
        return cur;
    }
    if cur.score.is_nan() && next.score.is_nan() {
        return if next.ordinal < cur.ordinal { next } else { cur };
    }
    let better = match contract.direction {
        ExtremumDirection::Max => next.score > cur.score,
        ExtremumDirection::Min => next.score < cur.score,
    };
    if better {
        return next;
    }
    let worse = match contract.direction {
        ExtremumDirection::Max => next.score < cur.score,
        ExtremumDirection::Min => next.score > cur.score,
    };
    if worse {
        return cur;
    }
    if next.ordinal < cur.ordinal { next } else { cur }
}

/// Fold a slice of scores in declaration order using [`combine_direct_extremum`].
#[allow(dead_code)]
#[must_use]
pub fn reduce_direct_extremum(contract: &FloatComparisonContract, scores: &[f64]) -> Option<DirectExtremumCandidate> {
    scores
        .iter()
        .enumerate()
        .fold(None, |best, (ordinal, &score)| {
            Some(combine_direct_extremum(
                contract,
                best,
                DirectExtremumCandidate { score, ordinal },
            ))
        })
}
