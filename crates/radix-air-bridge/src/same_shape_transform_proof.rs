//! Bounded AIR transform proof for same-shape elementwise companions.
//!
//! This module owns a proof/check packet for the first generated companion body
//! shape. It constructs pure AIR let-bindings for the existing same-shape
//! elementwise oracle family and validates the companion relation metadata, but
//! it does not wire a general source transform, MIR lowering, runtime autograd,
//! or device execution path.

use crate::{
    AIR_SAME_SHAPE_DERIVATIVE_ORACLE_PACKET, AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY,
    AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY, AirSameShapeDerivativeInput,
    AirSameShapeDerivativeOracleCase, AirSameShapeDerivativeOracleOp,
    AirSameShapeDerivativeSymbolicCase, AirSameShapeSymbolicShape, AirSameShapeTransformProof,
    exact_input_gradient, exact_output,
};
use radix_air::{
    AirBinOp, AirBinding, AirBlock, AirCompanionRelation, AirExpr, AirFunction, AirFunctionId,
    AirLiteral, AirOriginRole, AirParam, AirProgram, AirTensorOp, AirValidationError, AirValueId,
    validate_companion_relation, validate_program,
};
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable};

const LHS_VALUE: AirValueId = AirValueId(0);
const RHS_VALUE: AirValueId = AirValueId(1);
const UPSTREAM_VALUE: AirValueId = AirValueId(2);
const OUTPUT_VALUE: AirValueId = AirValueId(3);
const LHS_GRADIENT_VALUE: AirValueId = AirValueId(4);
const RHS_GRADIENT_VALUE: AirValueId = AirValueId(5);
const RESULT_VALUE: AirValueId = AirValueId(6);
/// Intermediate: upstream * lhs (used by Div rhs gradient).
const PROD_VALUE: AirValueId = AirValueId(7);
/// Intermediate: rhs * rhs (used by Div rhs gradient).
const RHS_SQ_VALUE: AirValueId = AirValueId(8);
/// Intermediate: prod / `rhs_sq` (used by Div rhs gradient negation).
const QUOT_VALUE: AirValueId = AirValueId(9);
/// Intermediate: mask = Gt(lhs, 0.0) (used by `ReLU` VJP select).
const MASK_VALUE: AirValueId = AirValueId(10);
/// Intermediate: literal 2.0 (used by Sqrt VJP).
const TWO_VALUE: AirValueId = AirValueId(11);
/// Intermediate: denom = 2.0 * output (used by Sqrt VJP).
const DENOM_VALUE: AirValueId = AirValueId(12);
/// Literal 0.0: used by `ReLU` VJP (`Select(Gt(lhs, 0.0), upstream, 0.0)`) and
/// broadcast to the rhs input shape as the true zero gradient for unary ops
/// (Neg/Exp/Log/Relu/Sqrt), whose rhs has no influence on output.
const RHS_ZERO_LITERAL_VALUE: AirValueId = AirValueId(16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirSameShapeTransformSymbols {
    pub companion_name: Symbol,
    pub lhs_name: Symbol,
    pub rhs_name: Symbol,
    pub upstream_name: Symbol,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirSameShapeTransformFailureKind {
    InvalidCompanionRelation,
    BoundaryArityMismatch,
    BoundaryPositionMismatch,
    StaticTypeMismatch,
    OracleFamilyMismatch,
    UnsupportedTensorOp,
    ShapeMismatch,
    InvalidAirProgram,
    TargetOrRuntimeLeakage,
}

impl AirSameShapeTransformFailureKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::InvalidCompanionRelation => "invalid companion relation",
            Self::BoundaryArityMismatch => "boundary arity mismatch",
            Self::BoundaryPositionMismatch => "boundary position mismatch",
            Self::StaticTypeMismatch => "static type mismatch",
            Self::OracleFamilyMismatch => "oracle family mismatch",
            Self::UnsupportedTensorOp => "unsupported tensor op",
            Self::ShapeMismatch => "shape mismatch",
            Self::InvalidAirProgram => "invalid AIR program",
            Self::TargetOrRuntimeLeakage => "target/runtime leakage",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirSameShapeTransformFailureRow {
    pub kind: AirSameShapeTransformFailureKind,
    pub requirement: &'static str,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirSameShapeTransformNonClaimKind {
    BroadAutodiffTransform,
    SourcePipelineIntegration,
    AirToMirLowering,
    RuntimeAutograd,
    DeviceExecution,
    PytorchParity,
    TrainingLoop,
}

impl AirSameShapeTransformNonClaimKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::BroadAutodiffTransform => "broad autodiff transform",
            Self::SourcePipelineIntegration => "source pipeline integration",
            Self::AirToMirLowering => "AIR-to-MIR lowering",
            Self::RuntimeAutograd => "runtime autograd",
            Self::DeviceExecution => "device execution",
            Self::PytorchParity => "PyTorch parity",
            Self::TrainingLoop => "training loop",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirSameShapeTransformNonClaim {
    pub claim: AirSameShapeTransformNonClaimKind,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirSameShapeTransformError {
    pub kind: AirSameShapeTransformFailureKind,
    pub detail: String,
}

pub const AIR_SAME_SHAPE_TRANSFORM_FAILURE_ROWS: &[AirSameShapeTransformFailureRow] = &[
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::InvalidCompanionRelation,
        requirement: "The proof must consume valid typed companion relation metadata before constructing a companion body.",
        evidence: "crates/radix/src/air/companion_relation.rs::validate_companion_relation",
    },
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::BoundaryArityMismatch,
        requirement: "The first same-shape elementwise proof consumes exactly two selected differentiable inputs and one selected output.",
        evidence: "design topic: air-same-shape-transform-proof::Accepted Proof Shape",
    },
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
        requirement: "The first same-shape elementwise proof consumes selected input positions 0 then 1 and selected output position 0.",
        evidence: "crates/radix/src/air/same_shape_transform_proof.rs::prove_same_shape_elementwise_companion",
    },
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::StaticTypeMismatch,
        requirement: "The first same-shape elementwise proof uses one static tensor TypeTable shape across lhs, rhs, output, upstream gradient, input gradients, and return type.",
        evidence: "crates/radix/src/semantic/types.rs::TypeTable::equals",
    },
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::OracleFamilyMismatch,
        requirement: "The relation must name the same-shape derivative oracle packet and elementwise case family.",
        evidence: "design topic: air-same-shape-transform-proof::Accepted Proof Shape",
    },
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::UnsupportedTensorOp,
        requirement: "Only same-shape addita, subtracta, and multiplicata are admitted by this proof packet.",
        evidence: "crates/radix/src/air/same_shape_derivative_oracle.rs::AIR_SAME_SHAPE_DERIVATIVE_ORACLE_CASES",
    },
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::ShapeMismatch,
        requirement: "Oracle lhs, rhs, upstream gradient, output, and expected input gradients must have the same element count.",
        evidence: "design topic: air-same-shape-derivative-oracle::Failure Cases",
    },
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::InvalidAirProgram,
        requirement: "The generated companion proof body must be valid pure AIR let-binding structure.",
        evidence: "crates/radix/src/air/validate.rs::validate_program",
    },
    AirSameShapeTransformFailureRow {
        kind: AirSameShapeTransformFailureKind::TargetOrRuntimeLeakage,
        requirement: "The proof must not encode target, MIR lowering, runtime session, device, or provider lifecycle behavior.",
        evidence: "design topic: air-same-shape-transform-proof::Explicit Non-Claims",
    },
];

pub const AIR_SAME_SHAPE_TRANSFORM_NON_CLAIMS: &[AirSameShapeTransformNonClaim] = &[
    AirSameShapeTransformNonClaim {
        claim: AirSameShapeTransformNonClaimKind::BroadAutodiffTransform,
        evidence: "design topic: air-same-shape-transform-proof::Explicit Non-Claims",
    },
    AirSameShapeTransformNonClaim {
        claim: AirSameShapeTransformNonClaimKind::SourcePipelineIntegration,
        evidence: "design topic: air-same-shape-transform-proof::Explicit Non-Claims",
    },
    AirSameShapeTransformNonClaim {
        claim: AirSameShapeTransformNonClaimKind::AirToMirLowering,
        evidence: "design topic: air-same-shape-transform-proof::Explicit Non-Claims",
    },
    AirSameShapeTransformNonClaim {
        claim: AirSameShapeTransformNonClaimKind::RuntimeAutograd,
        evidence: "design topic: air-same-shape-transform-proof::Explicit Non-Claims",
    },
    AirSameShapeTransformNonClaim {
        claim: AirSameShapeTransformNonClaimKind::DeviceExecution,
        evidence: "design topic: air-same-shape-transform-proof::Explicit Non-Claims",
    },
    AirSameShapeTransformNonClaim {
        claim: AirSameShapeTransformNonClaimKind::PytorchParity,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 6",
    },
    AirSameShapeTransformNonClaim {
        claim: AirSameShapeTransformNonClaimKind::TrainingLoop,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 7",
    },
];

#[must_use]
pub fn air_same_shape_transform_failure_rows() -> &'static [AirSameShapeTransformFailureRow] {
    AIR_SAME_SHAPE_TRANSFORM_FAILURE_ROWS
}

#[must_use]
pub fn air_same_shape_transform_non_claims() -> &'static [AirSameShapeTransformNonClaim] {
    AIR_SAME_SHAPE_TRANSFORM_NON_CLAIMS
}

/// Prove the same-shape elementwise companion body for a differentiable relation.
///
/// # Errors
///
/// Returns [`AirSameShapeTransformError`] values for invalid companion
/// relations, boundary arity or position mismatches, static type mismatches,
/// unsupported oracle families or tensor ops, shape mismatches, invalid AIR
/// programs, or target/runtime leakage.
pub fn prove_same_shape_elementwise_companion(
    relation: AirCompanionRelation,
    types: &TypeTable,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    span: Span,
) -> Result<AirSameShapeTransformProof, Vec<AirSameShapeTransformError>> {
    let mut errors = Vec::new();

    if let Err(relation_errors) = validate_companion_relation(&relation, Some(types)) {
        errors.extend(
            relation_errors
                .into_iter()
                .map(|error| AirSameShapeTransformError {
                    kind: AirSameShapeTransformFailureKind::InvalidCompanionRelation,
                    detail: format!("{}: {}", error.kind.label(), error.detail),
                }),
        );
    }
    if relation.selected_inputs.len() != 2 || relation.selected_outputs.len() != 1 {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryArityMismatch,
            "same-shape elementwise proof requires two selected inputs and one selected output",
        ));
    } else {
        validate_same_shape_boundary_positions(&relation, &mut errors);
        validate_same_shape_static_type_contract(&relation, types, &mut errors);
    }
    if relation.oracle.packet != "air-same-shape-derivative-oracle"
        || relation.oracle.case_family != "same_shape_elementwise"
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::OracleFamilyMismatch,
            "relation oracle reference does not name same_shape_elementwise",
        ));
    }
    if !matches!(
        oracle.op,
        AirSameShapeDerivativeOracleOp::Add
            | AirSameShapeDerivativeOracleOp::Sub
            | AirSameShapeDerivativeOracleOp::Mul
            | AirSameShapeDerivativeOracleOp::Div
            | AirSameShapeDerivativeOracleOp::Neg
            | AirSameShapeDerivativeOracleOp::Exp
            | AirSameShapeDerivativeOracleOp::Log
            | AirSameShapeDerivativeOracleOp::Relu
            | AirSameShapeDerivativeOracleOp::Sqrt
    ) {
        errors.push(error(
            AirSameShapeTransformFailureKind::UnsupportedTensorOp,
            format!("unsupported oracle op {}", oracle.op.label()),
        ));
    }
    if !same_element_count(oracle) {
        errors.push(error(
            AirSameShapeTransformFailureKind::ShapeMismatch,
            "oracle buffers do not share one same-shape element count",
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let input_ty = relation.selected_inputs[0].ty;
    let output_ty = relation.selected_outputs[0].ty;
    let function = companion_function(
        relation.clone(),
        types,
        oracle,
        symbols,
        input_ty,
        output_ty,
        span,
    )
    .map_err(|err| vec![err])?;
    let program = AirProgram {
        functions: vec![function.clone()],
    };
    if let Err(validation_errors) = validate_program(&program) {
        return Err(validation_errors
            .into_iter()
            .map(invalid_air_error)
            .collect());
    }

    Ok(AirSameShapeTransformProof {
        relation,
        oracle_case: oracle.name,
        function,
        output_value: OUTPUT_VALUE,
        lhs_gradient_value: LHS_GRADIENT_VALUE,
        rhs_gradient_value: RHS_GRADIENT_VALUE,
        result_value: RESULT_VALUE,
        expected_output: exact_output(oracle),
        expected_lhs_gradient: exact_input_gradient(oracle, AirSameShapeDerivativeInput::Lhs),
        expected_rhs_gradient: exact_input_gradient(oracle, AirSameShapeDerivativeInput::Rhs),
    })
}

fn validate_same_shape_boundary_positions(
    relation: &AirCompanionRelation,
    errors: &mut Vec<AirSameShapeTransformError>,
) {
    if relation.selected_inputs[0].position != 0
        || relation.selected_inputs[1].position != 1
        || relation.selected_outputs[0].position != 0
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
            "same-shape elementwise proof requires selected input positions [0, 1] and selected output position 0",
        ));
    }
}

fn validate_same_shape_static_type_contract(
    relation: &AirCompanionRelation,
    types: &TypeTable,
    errors: &mut Vec<AirSameShapeTransformError>,
) {
    let lhs_ty = relation.selected_inputs[0].ty;
    for (label, ty) in [
        ("rhs input", relation.selected_inputs[1].ty),
        ("lhs gradient", relation.selected_inputs[0].gradient_ty),
        ("rhs gradient", relation.selected_inputs[1].gradient_ty),
        ("selected output", relation.selected_outputs[0].ty),
        (
            "upstream gradient",
            relation.selected_outputs[0].upstream_gradient_ty,
        ),
    ] {
        if !types.equals(lhs_ty, ty) {
            errors.push(error(
                AirSameShapeTransformFailureKind::StaticTypeMismatch,
                format!("same-shape elementwise proof requires {label} type {ty:?} to equal lhs input type {lhs_ty:?}"),
            ));
        }
    }
}

/// Prove the symbolic-shape same-shape elementwise companion body.
///
/// The shape *equation* is symbolic: every boundary type must be one static
/// tensor type whose shape carries the described `Param` dims (unit-3C). The
/// numeric oracle evidence stays concrete — expectations come from the case's
/// numeric twin.
///
/// # Errors
///
/// Returns [`AirSameShapeTransformError`] values for invalid companion
/// relations, boundary arity or position mismatches, static type mismatches
/// (including boundary types that do not carry the symbolic shape), unsupported
/// oracle families or tensor ops, inconsistent oracle buffers, invalid AIR
/// programs, or target/runtime leakage.
pub fn prove_symbolic_same_shape_elementwise_companion(
    relation: AirCompanionRelation,
    types: &TypeTable,
    symbolic_case: &AirSameShapeDerivativeSymbolicCase,
    symbols: AirSameShapeTransformSymbols,
    span: Span,
) -> Result<AirSameShapeTransformProof, Vec<AirSameShapeTransformError>> {
    let mut errors = Vec::new();

    if let Err(relation_errors) = validate_companion_relation(&relation, Some(types)) {
        errors.extend(
            relation_errors
                .into_iter()
                .map(|error| AirSameShapeTransformError {
                    kind: AirSameShapeTransformFailureKind::InvalidCompanionRelation,
                    detail: format!("{}: {}", error.kind.label(), error.detail),
                }),
        );
    }
    if relation.selected_inputs.len() != 2 || relation.selected_outputs.len() != 1 {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryArityMismatch,
            "symbolic same-shape elementwise proof requires two selected inputs and one selected output",
        ));
    } else {
        validate_same_shape_boundary_positions(&relation, &mut errors);
        validate_symbolic_same_shape_static_type_contract(
            &relation,
            types,
            symbolic_case.shape,
            &mut errors,
        );
    }
    if relation.oracle.packet != AIR_SAME_SHAPE_DERIVATIVE_ORACLE_PACKET
        || relation.oracle.case_family != AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::OracleFamilyMismatch,
            "relation oracle reference does not name the symbolic same-shape elementwise family",
        ));
    }
    if !matches!(
        symbolic_case.op(),
        AirSameShapeDerivativeOracleOp::Add
            | AirSameShapeDerivativeOracleOp::Sub
            | AirSameShapeDerivativeOracleOp::Mul
            | AirSameShapeDerivativeOracleOp::Div
            | AirSameShapeDerivativeOracleOp::Neg
            | AirSameShapeDerivativeOracleOp::Exp
            | AirSameShapeDerivativeOracleOp::Log
            | AirSameShapeDerivativeOracleOp::Relu
            | AirSameShapeDerivativeOracleOp::Sqrt
    ) {
        errors.push(error(
            AirSameShapeTransformFailureKind::UnsupportedTensorOp,
            format!(
                "unsupported symbolic oracle op {}",
                symbolic_case.op().label()
            ),
        ));
    }
    if !symbolic_numeric_evidence_consistent(symbolic_case) {
        errors.push(error(
            AirSameShapeTransformFailureKind::ShapeMismatch,
            "symbolic oracle numeric evidence does not share one same-shape element count",
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let input_ty = relation.selected_inputs[0].ty;
    let output_ty = relation.selected_outputs[0].ty;
    let function = companion_function(
        relation.clone(),
        types,
        &symbolic_case.numeric_twin,
        symbols,
        input_ty,
        output_ty,
        span,
    )
    .map_err(|err| vec![err])?;
    let program = AirProgram {
        functions: vec![function.clone()],
    };
    if let Err(validation_errors) = validate_program(&program) {
        return Err(validation_errors
            .into_iter()
            .map(invalid_air_error)
            .collect());
    }

    Ok(AirSameShapeTransformProof {
        relation,
        oracle_case: symbolic_case.name,
        function,
        output_value: OUTPUT_VALUE,
        lhs_gradient_value: LHS_GRADIENT_VALUE,
        rhs_gradient_value: RHS_GRADIENT_VALUE,
        result_value: RESULT_VALUE,
        expected_output: exact_output(&symbolic_case.numeric_twin),
        expected_lhs_gradient: exact_input_gradient(
            &symbolic_case.numeric_twin,
            AirSameShapeDerivativeInput::Lhs,
        ),
        expected_rhs_gradient: exact_input_gradient(
            &symbolic_case.numeric_twin,
            AirSameShapeDerivativeInput::Rhs,
        ),
    })
}

/// Shape-symbolic static type contract: every same-shape elementwise boundary
/// type must equal the lhs input type *and* carry the described `Param` shape.
/// This is a shape-equation check — never "any type accepted".
fn validate_symbolic_same_shape_static_type_contract(
    relation: &AirCompanionRelation,
    types: &TypeTable,
    shape: AirSameShapeSymbolicShape,
    errors: &mut Vec<AirSameShapeTransformError>,
) {
    let lhs_ty = relation.selected_inputs[0].ty;
    for (label, ty) in [
        ("rhs input", relation.selected_inputs[1].ty),
        ("lhs gradient", relation.selected_inputs[0].gradient_ty),
        ("rhs gradient", relation.selected_inputs[1].gradient_ty),
        ("selected output", relation.selected_outputs[0].ty),
        (
            "upstream gradient",
            relation.selected_outputs[0].upstream_gradient_ty,
        ),
    ] {
        if !types.equals(lhs_ty, ty) || !symbolic_shape_matches(types, ty, shape) {
            errors.push(error(
                AirSameShapeTransformFailureKind::StaticTypeMismatch,
                format!(
                    "symbolic same-shape proof requires {label} type {ty:?} to equal lhs input type {lhs_ty:?} over a {} shape",
                    shape.label()
                ),
            ));
        }
    }
}

/// Whether a tensor type's shape structurally matches the symbolic descriptor:
/// `Whole` = one `IndexExpr::Param` shape id, `Rank1` = a tuple of one `Param`,
/// `Rank2` = a tuple of two distinct `Param` dims.
#[must_use]
fn symbolic_shape_matches(types: &TypeTable, ty: TypeId, shape: AirSameShapeSymbolicShape) -> bool {
    match types.get(ty) {
        Type::Tensor(_, shape_id) => match (shape, types.get_index(*shape_id)) {
            (AirSameShapeSymbolicShape::Whole, IndexExpr::Param(_)) => true,
            (AirSameShapeSymbolicShape::Rank1, IndexExpr::Tuple(dims)) if dims.len() == 1 => {
                matches!(types.get_index(dims[0]), IndexExpr::Param(_))
            }
            (AirSameShapeSymbolicShape::Rank2, IndexExpr::Tuple(dims)) if dims.len() == 2 => {
                matches!(types.get_index(dims[0]), IndexExpr::Param(_))
                    && matches!(types.get_index(dims[1]), IndexExpr::Param(_))
                    && dims[0] != dims[1]
            }
            _ => false,
        },
        _ => false,
    }
}

/// Concrete numeric evidence for a symbolic case stays one consistent buffer
/// set, and the descriptor rank must match the twin's shape rank. Reductions
/// carry full-buffer lhs plus a scalar upstream/output; same-shape elementwise
/// evidence shares one full element count.
#[must_use]
fn symbolic_numeric_evidence_consistent(
    symbolic_case: &AirSameShapeDerivativeSymbolicCase,
) -> bool {
    let twin = &symbolic_case.numeric_twin;
    if symbolic_case.shape.rank() != twin.shape.len() {
        return false;
    }
    if matches!(
        symbolic_case.op(),
        AirSameShapeDerivativeOracleOp::Sum | AirSameShapeDerivativeOracleOp::Mean
    ) {
        return !twin.lhs.is_empty()
            && !twin.expected_lhs_grad.is_empty()
            && twin.upstream_grad.len() == 1
            && twin.expected_output.len() == 1;
    }
    same_element_count(twin)
}

#[must_use]
fn tensor_shape_id(types: &TypeTable, ty: TypeId) -> Option<IndexId> {
    match types.get(ty) {
        Type::Tensor(_, shape) => Some(*shape),
        _ => None,
    }
}

fn companion_function(
    relation: AirCompanionRelation,
    types: &TypeTable,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    input_ty: TypeId,
    output_ty: TypeId,
    span: Span,
) -> Result<AirFunction, AirSameShapeTransformError> {
    let bindings =
        companion_bindings(oracle, types, input_ty, output_ty, relation.return_ty, span)?;
    Ok(AirFunction {
        id: AirFunctionId(relation.companion.0),
        source: relation.companion,
        name: symbols.companion_name,
        params: vec![
            AirParam {
                value: LHS_VALUE,
                source: relation.selected_inputs[0].source,
                name: Some(symbols.lhs_name),
                ty: input_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
            AirParam {
                value: RHS_VALUE,
                source: relation.selected_inputs[1].source,
                name: Some(symbols.rhs_name),
                ty: input_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
            AirParam {
                value: UPSTREAM_VALUE,
                source: relation.companion,
                name: Some(symbols.upstream_name),
                ty: output_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
        ],
        body: AirBlock::new(bindings, Some(RESULT_VALUE), span),
        return_ty: relation.return_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    })
}

fn companion_bindings(
    oracle: &AirSameShapeDerivativeOracleCase,
    types: &TypeTable,
    input_ty: TypeId,
    output_ty: TypeId,
    return_ty: TypeId,
    span: Span,
) -> Result<Vec<AirBinding>, AirSameShapeTransformError> {
    let output_op = oracle.op.tensor_op();
    let output_args = if matches!(
        oracle.op,
        AirSameShapeDerivativeOracleOp::Neg
            | AirSameShapeDerivativeOracleOp::Exp
            | AirSameShapeDerivativeOracleOp::Log
            | AirSameShapeDerivativeOracleOp::Relu
            | AirSameShapeDerivativeOracleOp::Sqrt
    ) {
        vec![LHS_VALUE]
    } else {
        vec![LHS_VALUE, RHS_VALUE]
    };
    let output = AirBinding {
        value: OUTPUT_VALUE,
        expr: AirExpr::TensorOp {
            op: output_op,
            args: output_args,
        },
        ty: output_ty,
        span,
        role: AirOriginRole::Primal,
    };

    if matches!(oracle.op, AirSameShapeDerivativeOracleOp::Div) {
        Ok(companion_bindings_div(output, input_ty, return_ty, span))
    } else if matches!(oracle.op, AirSameShapeDerivativeOracleOp::Relu) {
        companion_bindings_relu(output, types, input_ty, return_ty, span)
    } else if matches!(oracle.op, AirSameShapeDerivativeOracleOp::Sqrt) {
        Ok(companion_bindings_sqrt(output, input_ty, return_ty, span))
    } else {
        let lhs_gradient = if matches!(oracle.op, AirSameShapeDerivativeOracleOp::Exp) {
            AirBinding {
                value: LHS_GRADIENT_VALUE,
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![UPSTREAM_VALUE, OUTPUT_VALUE],
                },
                ty: input_ty,
                span,
                role: AirOriginRole::Primal,
            }
        } else {
            AirBinding {
                value: LHS_GRADIENT_VALUE,
                expr: lhs_gradient_expr(oracle.op),
                ty: input_ty,
                span,
                role: AirOriginRole::Primal,
            }
        };
        let rhs_gradient = AirBinding {
            value: RHS_GRADIENT_VALUE,
            expr: rhs_gradient_expr(oracle.op),
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        };
        let result = AirBinding {
            value: RESULT_VALUE,
            expr: AirExpr::Tuple(vec![LHS_GRADIENT_VALUE, RHS_GRADIENT_VALUE]),
            ty: return_ty,
            span,
            role: AirOriginRole::Primal,
        };
        if matches!(
            oracle.op,
            AirSameShapeDerivativeOracleOp::Neg
                | AirSameShapeDerivativeOracleOp::Exp
                | AirSameShapeDerivativeOracleOp::Log
        ) {
            // Unary ops: the rhs has no influence on the output, so its
            // gradient is a true zero (Fill(rhs, 0.0)) rather than the rhs
            // input value. The 0.0 literal must be bound before use.
            let zero_literal = AirBinding {
                value: RHS_ZERO_LITERAL_VALUE,
                expr: AirExpr::Literal(AirLiteral::Float(0.0)),
                ty: input_ty,
                span,
                role: AirOriginRole::Primal,
            };
            Ok(vec![
                output,
                lhs_gradient,
                zero_literal,
                rhs_gradient,
                result,
            ])
        } else {
            Ok(vec![output, lhs_gradient, rhs_gradient, result])
        }
    }
}

/// Div's rhs gradient `-(upstream * lhs) / (rhs * rhs)` requires intermediate
/// let-bindings: prod, `rhs_sq`, quot, then negation.
fn companion_bindings_div(
    output: AirBinding,
    input_ty: TypeId,
    return_ty: TypeId,
    span: Span,
) -> Vec<AirBinding> {
    let prod = AirBinding {
        value: PROD_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![UPSTREAM_VALUE, LHS_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let rhs_sq = AirBinding {
        value: RHS_SQ_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![RHS_VALUE, RHS_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let quot = AirBinding {
        value: QUOT_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args: vec![PROD_VALUE, RHS_SQ_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let lhs_gradient = AirBinding {
        value: LHS_GRADIENT_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args: vec![UPSTREAM_VALUE, RHS_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let rhs_gradient = AirBinding {
        value: RHS_GRADIENT_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args: vec![QUOT_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let result = AirBinding {
        value: RESULT_VALUE,
        expr: AirExpr::Tuple(vec![LHS_GRADIENT_VALUE, RHS_GRADIENT_VALUE]),
        ty: return_ty,
        span,
        role: AirOriginRole::Primal,
    };
    vec![
        prod,
        rhs_sq,
        quot,
        output,
        lhs_gradient,
        rhs_gradient,
        result,
    ]
}

/// `ReLU` VJP: `select(x > 0.0, upstream, 0.0)`.
///
/// Uses an exact comparison mask (`Gt`) and branch selection (`Select`) so
/// every lane — negative, zero, subnormal/tiny, and infinite — receives an
/// exact gradient without division singularities or signed `-0.0`.
fn companion_bindings_relu(
    output: AirBinding,
    types: &TypeTable,
    input_ty: TypeId,
    return_ty: TypeId,
    span: Span,
) -> Result<Vec<AirBinding>, AirSameShapeTransformError> {
    let (elem_ty, mask_ty) = if (input_ty.0 as usize) < types.type_count() {
        match types.get(input_ty) {
            Type::Tensor(elem, shape) => {
                let bool_ty = types.primitive(Primitive::Bool);
                let Some(mask_ty) = types.find_equal(&Type::Tensor(bool_ty, *shape)) else {
                    return Err(error(
                        AirSameShapeTransformFailureKind::InvalidAirProgram,
                        "relu companion proof requires an interned same-shape bool mask tensor type",
                    ));
                };
                (*elem, mask_ty)
            }
            _ => (input_ty, input_ty),
        }
    } else {
        (input_ty, input_ty)
    };
    let zero_literal = AirBinding {
        value: RHS_ZERO_LITERAL_VALUE,
        expr: AirExpr::Literal(AirLiteral::Float(0.0)),
        ty: elem_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let mask = AirBinding {
        value: MASK_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Gt,
            args: vec![LHS_VALUE, RHS_ZERO_LITERAL_VALUE],
        },
        ty: mask_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let lhs_gradient = AirBinding {
        value: LHS_GRADIENT_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Select,
            args: vec![MASK_VALUE, UPSTREAM_VALUE, RHS_ZERO_LITERAL_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let rhs_gradient = AirBinding {
        value: RHS_GRADIENT_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args: vec![RHS_VALUE, RHS_ZERO_LITERAL_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let result = AirBinding {
        value: RESULT_VALUE,
        expr: AirExpr::Tuple(vec![LHS_GRADIENT_VALUE, RHS_GRADIENT_VALUE]),
        ty: return_ty,
        span,
        role: AirOriginRole::Primal,
    };
    Ok(vec![
        output,
        zero_literal,
        mask,
        lhs_gradient,
        rhs_gradient,
        result,
    ])
}

/// Sqrt VJP `upstream / (2 * sqrt(x))` requires intermediate let-bindings
/// for the literal 2.0 and the denominator. Uses forward output (sqrt(x))
/// for the VJP, matching the Exp/Relu pattern.
fn companion_bindings_sqrt(
    output: AirBinding,
    input_ty: TypeId,
    return_ty: TypeId,
    span: Span,
) -> Vec<AirBinding> {
    let two = AirBinding {
        value: TWO_VALUE,
        expr: AirExpr::Literal(AirLiteral::Float(2.0)),
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let denom = AirBinding {
        value: DENOM_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![TWO_VALUE, OUTPUT_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let lhs_gradient = AirBinding {
        value: LHS_GRADIENT_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args: vec![UPSTREAM_VALUE, DENOM_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let rhs_gradient = AirBinding {
        value: RHS_GRADIENT_VALUE,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args: vec![RHS_VALUE, RHS_ZERO_LITERAL_VALUE],
        },
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let zero_literal = AirBinding {
        value: RHS_ZERO_LITERAL_VALUE,
        expr: AirExpr::Literal(AirLiteral::Float(0.0)),
        ty: input_ty,
        span,
        role: AirOriginRole::Primal,
    };
    let result = AirBinding {
        value: RESULT_VALUE,
        expr: AirExpr::Tuple(vec![LHS_GRADIENT_VALUE, RHS_GRADIENT_VALUE]),
        ty: return_ty,
        span,
        role: AirOriginRole::Primal,
    };
    vec![
        output,
        two,
        denom,
        lhs_gradient,
        zero_literal,
        rhs_gradient,
        result,
    ]
}

fn lhs_gradient_expr(op: AirSameShapeDerivativeOracleOp) -> AirExpr {
    match op {
        AirSameShapeDerivativeOracleOp::Add | AirSameShapeDerivativeOracleOp::Sub => {
            AirExpr::Copy(UPSTREAM_VALUE)
        }
        AirSameShapeDerivativeOracleOp::Mul => AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![UPSTREAM_VALUE, RHS_VALUE],
        },
        AirSameShapeDerivativeOracleOp::Div => AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args: vec![UPSTREAM_VALUE, RHS_VALUE],
        },
        AirSameShapeDerivativeOracleOp::Neg => AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args: vec![UPSTREAM_VALUE],
        },
        AirSameShapeDerivativeOracleOp::Log => AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args: vec![UPSTREAM_VALUE, LHS_VALUE],
        },
        AirSameShapeDerivativeOracleOp::Exp
        | AirSameShapeDerivativeOracleOp::Relu
        | AirSameShapeDerivativeOracleOp::Sqrt
        | AirSameShapeDerivativeOracleOp::MatMul
        | AirSameShapeDerivativeOracleOp::Sum
        | AirSameShapeDerivativeOracleOp::Mean
        | AirSameShapeDerivativeOracleOp::Transpose
        | AirSameShapeDerivativeOracleOp::Reshape => {
            unreachable!("matmul, reduction, and shaper ops use separate companion bindings")
        }
    }
}

fn rhs_gradient_expr(op: AirSameShapeDerivativeOracleOp) -> AirExpr {
    match op {
        AirSameShapeDerivativeOracleOp::Add => AirExpr::Copy(UPSTREAM_VALUE),
        AirSameShapeDerivativeOracleOp::Sub => AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args: vec![UPSTREAM_VALUE],
        },
        AirSameShapeDerivativeOracleOp::Mul => AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![UPSTREAM_VALUE, LHS_VALUE],
        },
        AirSameShapeDerivativeOracleOp::Div => {
            // Div rhs gradient uses intermediates; this arm is only reached
            // when rhs_gradient_expr is called directly (tests), not from
            // companion_bindings which routes Div to companion_bindings_div.
            AirExpr::TensorOp {
                op: AirTensorOp::Neg,
                args: vec![RHS_VALUE],
            }
        }
        AirSameShapeDerivativeOracleOp::Neg
        | AirSameShapeDerivativeOracleOp::Exp
        | AirSameShapeDerivativeOracleOp::Log
        | AirSameShapeDerivativeOracleOp::Relu
        | AirSameShapeDerivativeOracleOp::Sqrt => AirExpr::TensorOp {
            // Unary ops: true zero gradient — the rhs has no influence on
            // the output, so its gradient must be zero, not the rhs input.
            op: AirTensorOp::Fill,
            args: vec![RHS_VALUE, RHS_ZERO_LITERAL_VALUE],
        },
        AirSameShapeDerivativeOracleOp::MatMul
        | AirSameShapeDerivativeOracleOp::Sum
        | AirSameShapeDerivativeOracleOp::Mean
        | AirSameShapeDerivativeOracleOp::Transpose
        | AirSameShapeDerivativeOracleOp::Reshape => {
            unreachable!("matmul, reduction, and shaper ops use separate companion bindings")
        }
    }
}

fn same_element_count(oracle: &AirSameShapeDerivativeOracleCase) -> bool {
    let element_count: usize = oracle.shape.iter().product();
    element_count == oracle.lhs.len()
        && element_count == oracle.rhs.len()
        && element_count == oracle.upstream_grad.len()
        && element_count == oracle.expected_output.len()
        && element_count == oracle.expected_lhs_grad.len()
        && element_count == oracle.expected_rhs_grad.len()
}

fn invalid_air_error(error: AirValidationError) -> AirSameShapeTransformError {
    AirSameShapeTransformError {
        kind: AirSameShapeTransformFailureKind::InvalidAirProgram,
        detail: format!("{}: {}", error.issue, error.message),
    }
}

fn error(
    kind: AirSameShapeTransformFailureKind,
    detail: impl Into<String>,
) -> AirSameShapeTransformError {
    AirSameShapeTransformError {
        kind,
        detail: detail.into(),
    }
}

// ── Reduction companion proof ────────────────────────────────────────────

/// Reduction-specific value IDs (separate namespace from elementwise).
const REDUX_LHS_VALUE: AirValueId = AirValueId(0);
const REDUX_UPSTREAM_VALUE: AirValueId = AirValueId(1);
const REDUX_OUTPUT_VALUE: AirValueId = AirValueId(2);
const REDUX_SCALED_VALUE: AirValueId = AirValueId(3);
const REDUX_LHS_GRADIENT_VALUE: AirValueId = AirValueId(4);
/// Placeholder: reduction companions only produce one input gradient.
const REDUX_RHS_GRADIENT_VALUE: AirValueId = AirValueId(5);
const REDUX_RESULT_VALUE: AirValueId = AirValueId(6);
/// N term for media backward (upstream / N): a literal for concrete
/// companions, an `AirExpr::ShapeSize` term for symbolic ones.
const REDUX_N_VALUE: AirValueId = AirValueId(7);

/// Prove the reduction companion body (sum or mean) with broadcast-back.
///
/// # Errors
///
/// Returns [`AirSameShapeTransformError`] values for invalid companion
/// relations, boundary arity or position mismatches, unsupported oracle
/// families or tensor ops, missing reduction axes, shape/element-count
/// mismatches, invalid AIR programs, or target/runtime leakage.
pub fn prove_reduction_companion(
    relation: AirCompanionRelation,
    types: &TypeTable,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    span: Span,
) -> Result<AirSameShapeTransformProof, Vec<AirSameShapeTransformError>> {
    let mut errors = Vec::new();

    if let Err(relation_errors) = validate_companion_relation(&relation, Some(types)) {
        errors.extend(
            relation_errors
                .into_iter()
                .map(|error| AirSameShapeTransformError {
                    kind: AirSameShapeTransformFailureKind::InvalidCompanionRelation,
                    detail: format!("{}: {}", error.kind.label(), error.detail),
                }),
        );
    }
    // Reductions have 1 selected input and 1 selected output.
    if relation.selected_inputs.len() != 1 || relation.selected_outputs.len() != 1 {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryArityMismatch,
            "reduction proof requires one selected input and one selected output",
        ));
    } else {
        validate_reduction_boundary_positions(&relation, &mut errors);
    }
    if relation.oracle.packet != "air-same-shape-derivative-oracle"
        || relation.oracle.case_family != "reduction"
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::OracleFamilyMismatch,
            "relation oracle reference does not name reduction case family",
        ));
    }
    if !matches!(
        oracle.op,
        AirSameShapeDerivativeOracleOp::Sum | AirSameShapeDerivativeOracleOp::Mean
    ) {
        errors.push(error(
            AirSameShapeTransformFailureKind::UnsupportedTensorOp,
            format!("unsupported reduction oracle op {}", oracle.op.label()),
        ));
    }
    if oracle.reduction_axes.is_none() {
        errors.push(error(
            AirSameShapeTransformFailureKind::ShapeMismatch,
            "reduction oracle case must specify reduction axes",
        ));
    }
    if oracle.lhs.is_empty() || oracle.expected_lhs_grad.is_empty() {
        errors.push(error(
            AirSameShapeTransformFailureKind::ShapeMismatch,
            "reduction oracle missing lhs data or expected lhs gradient",
        ));
    }
    // Upstream grad and output should have reduced (scalar) element count.
    if oracle.upstream_grad.len() != 1 || oracle.expected_output.len() != 1 {
        errors.push(error(
            AirSameShapeTransformFailureKind::ShapeMismatch,
            "reduction oracle upstream and output must be scalar (1 element)",
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let input_ty = relation.selected_inputs[0].ty;
    let output_ty = relation.selected_outputs[0].ty;
    // Semantic: reduction oracle N (element count) as the f64 divisor; oracle
    // tensors are small test arrays, far below 2^53.
    #[expect(clippy::cast_precision_loss)]
    let n: f64 = oracle.lhs.len() as f64;
    let function =
        reduction_companion_function(relation, oracle, symbols, input_ty, output_ty, n, span);
    let program = AirProgram {
        functions: vec![function.clone()],
    };
    if let Err(validation_errors) = validate_program(&program) {
        return Err(validation_errors
            .into_iter()
            .map(invalid_air_error)
            .collect());
    }

    Ok(AirSameShapeTransformProof {
        relation,
        oracle_case: oracle.name,
        function,
        output_value: REDUX_OUTPUT_VALUE,
        lhs_gradient_value: REDUX_LHS_GRADIENT_VALUE,
        rhs_gradient_value: REDUX_RHS_GRADIENT_VALUE,
        result_value: REDUX_RESULT_VALUE,
        expected_output: exact_output(oracle),
        expected_lhs_gradient: exact_input_gradient(oracle, AirSameShapeDerivativeInput::Lhs),
        expected_rhs_gradient: exact_input_gradient(oracle, AirSameShapeDerivativeInput::Rhs),
    })
}

fn validate_reduction_boundary_positions(
    relation: &AirCompanionRelation,
    errors: &mut Vec<AirSameShapeTransformError>,
) {
    if relation.selected_inputs[0].position != 0 || relation.selected_outputs[0].position != 0 {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
            "reduction proof requires selected input position 0 and selected output position 0",
        ));
    }
}

/// Prove the symbolic-shape reduction companion body (sum or mean).
///
/// The selected input type carries the symbolic `Param` shape; the Mean
/// backward divides by an `AirExpr::ShapeSize` term over that shape instead
/// of a literal N (unit-3A/OQ6), so the symbolic companion re-lowers with a
/// `MirConstant::ShapeSize` scalar. Numeric expectations stay concrete.
///
/// # Errors
///
/// Returns [`AirSameShapeTransformError`] values for invalid companion
/// relations, boundary arity or position mismatches, unsupported oracle
/// families or tensor ops, static type mismatches (the input type not
/// carrying the symbolic shape), inconsistent oracle buffers, invalid AIR
/// programs, or target/runtime leakage.
pub fn prove_symbolic_reduction_companion(
    relation: AirCompanionRelation,
    types: &TypeTable,
    symbolic_case: &AirSameShapeDerivativeSymbolicCase,
    symbols: AirSameShapeTransformSymbols,
    span: Span,
) -> Result<AirSameShapeTransformProof, Vec<AirSameShapeTransformError>> {
    let mut errors = Vec::new();

    if let Err(relation_errors) = validate_companion_relation(&relation, Some(types)) {
        errors.extend(
            relation_errors
                .into_iter()
                .map(|error| AirSameShapeTransformError {
                    kind: AirSameShapeTransformFailureKind::InvalidCompanionRelation,
                    detail: format!("{}: {}", error.kind.label(), error.detail),
                }),
        );
    }
    if relation.selected_inputs.len() != 1 || relation.selected_outputs.len() != 1 {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryArityMismatch,
            "symbolic reduction proof requires one selected input and one selected output",
        ));
    } else {
        validate_reduction_boundary_positions(&relation, &mut errors);
    }
    if relation.oracle.packet != AIR_SAME_SHAPE_DERIVATIVE_ORACLE_PACKET
        || relation.oracle.case_family != AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::OracleFamilyMismatch,
            "relation oracle reference does not name the symbolic reduction family",
        ));
    }
    if !matches!(
        symbolic_case.op(),
        AirSameShapeDerivativeOracleOp::Sum | AirSameShapeDerivativeOracleOp::Mean
    ) {
        errors.push(error(
            AirSameShapeTransformFailureKind::UnsupportedTensorOp,
            format!(
                "unsupported symbolic reduction oracle op {}",
                symbolic_case.op().label()
            ),
        ));
    }
    if relation.selected_inputs.len() == 1 {
        let input_ty = relation.selected_inputs[0].ty;
        if !symbolic_shape_matches(types, input_ty, symbolic_case.shape) {
            errors.push(error(
                AirSameShapeTransformFailureKind::StaticTypeMismatch,
                format!(
                    "symbolic reduction proof requires the selected input type {input_ty:?} to carry a {} shape",
                    symbolic_case.shape.label()
                ),
            ));
        }
    }
    if !symbolic_numeric_evidence_consistent(symbolic_case) {
        errors.push(error(
            AirSameShapeTransformFailureKind::ShapeMismatch,
            "symbolic oracle numeric evidence does not share one same-shape element count",
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let input_ty = relation.selected_inputs[0].ty;
    let output_ty = relation.selected_outputs[0].ty;
    let shape_id = tensor_shape_id(types, input_ty)
        .expect("symbolic reduction input type validated as a tensor");
    let function = symbolic_reduction_companion_function(
        relation,
        &symbolic_case.numeric_twin,
        symbols,
        input_ty,
        output_ty,
        shape_id,
        span,
    );
    let program = AirProgram {
        functions: vec![function.clone()],
    };
    if let Err(validation_errors) = validate_program(&program) {
        return Err(validation_errors
            .into_iter()
            .map(invalid_air_error)
            .collect());
    }

    Ok(AirSameShapeTransformProof {
        relation,
        oracle_case: symbolic_case.name,
        function,
        output_value: REDUX_OUTPUT_VALUE,
        lhs_gradient_value: REDUX_LHS_GRADIENT_VALUE,
        rhs_gradient_value: REDUX_RHS_GRADIENT_VALUE,
        result_value: REDUX_RESULT_VALUE,
        expected_output: exact_output(&symbolic_case.numeric_twin),
        expected_lhs_gradient: exact_input_gradient(
            &symbolic_case.numeric_twin,
            AirSameShapeDerivativeInput::Lhs,
        ),
        expected_rhs_gradient: exact_input_gradient(
            &symbolic_case.numeric_twin,
            AirSameShapeDerivativeInput::Rhs,
        ),
    })
}

fn reduction_companion_function(
    relation: AirCompanionRelation,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    input_ty: TypeId,
    output_ty: TypeId,
    n: f64,
    span: Span,
) -> AirFunction {
    AirFunction {
        id: AirFunctionId(relation.companion.0),
        source: relation.companion,
        name: symbols.companion_name,
        params: vec![
            AirParam {
                value: REDUX_LHS_VALUE,
                source: relation.selected_inputs[0].source,
                name: Some(symbols.lhs_name),
                ty: input_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
            AirParam {
                value: REDUX_UPSTREAM_VALUE,
                source: relation.companion,
                name: Some(symbols.upstream_name),
                ty: output_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
        ],
        body: AirBlock::new(
            reduction_companion_bindings(
                oracle,
                input_ty,
                output_ty,
                relation.return_ty,
                AirExpr::Literal(AirLiteral::Float(n)),
                span,
            ),
            Some(REDUX_RESULT_VALUE),
            span,
        ),
        return_ty: relation.return_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// Symbolic-reduction companion function: identical to
/// [`reduction_companion_function`] except the Mean N divisor is the
/// `AirExpr::ShapeSize` term over the symbolic input shape (unit-3A), which
/// `to_mir` carries as `MirConstant::ShapeSize` (OQ6).
fn symbolic_reduction_companion_function(
    relation: AirCompanionRelation,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    input_ty: TypeId,
    output_ty: TypeId,
    shape_id: IndexId,
    span: Span,
) -> AirFunction {
    AirFunction {
        id: AirFunctionId(relation.companion.0),
        source: relation.companion,
        name: symbols.companion_name,
        params: vec![
            AirParam {
                value: REDUX_LHS_VALUE,
                source: relation.selected_inputs[0].source,
                name: Some(symbols.lhs_name),
                ty: input_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
            AirParam {
                value: REDUX_UPSTREAM_VALUE,
                source: relation.companion,
                name: Some(symbols.upstream_name),
                ty: output_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
        ],
        body: AirBlock::new(
            reduction_companion_bindings(
                oracle,
                input_ty,
                output_ty,
                relation.return_ty,
                AirExpr::ShapeSize {
                    shape: shape_id,
                    axis: None,
                },
                span,
            ),
            Some(REDUX_RESULT_VALUE),
            span,
        ),
        return_ty: relation.return_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn reduction_companion_bindings(
    oracle: &AirSameShapeDerivativeOracleCase,
    input_ty: TypeId,
    output_ty: TypeId,
    return_ty: TypeId,
    n_expr: AirExpr,
    span: Span,
) -> Vec<AirBinding> {
    let op = oracle.op.tensor_op();
    let mut bindings = Vec::new();

    // Forward output: output = sum(lhs) or output = mean(lhs)
    bindings.push(AirBinding {
        value: REDUX_OUTPUT_VALUE,
        expr: AirExpr::TensorOp {
            op,
            args: vec![REDUX_LHS_VALUE],
        },
        ty: output_ty,
        span,
        role: AirOriginRole::Primal,
    });

    if matches!(oracle.op, AirSameShapeDerivativeOracleOp::Mean) {
        // Mean backward: scaled = upstream / N, then lhs_grad = fill(lhs, scaled)
        bindings.push(AirBinding {
            value: REDUX_N_VALUE,
            expr: n_expr,
            ty: output_ty,
            span,
            role: AirOriginRole::Primal,
        });
        bindings.push(AirBinding {
            value: REDUX_SCALED_VALUE,
            expr: AirExpr::Binary {
                op: AirBinOp::Div,
                lhs: REDUX_UPSTREAM_VALUE,
                rhs: REDUX_N_VALUE,
            },
            ty: output_ty,
            span,
            role: AirOriginRole::Primal,
        });
        bindings.push(AirBinding {
            value: REDUX_LHS_GRADIENT_VALUE,
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                args: vec![REDUX_LHS_VALUE, REDUX_SCALED_VALUE],
            },
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        });
    } else {
        // Sum backward: lhs_grad = fill(lhs, upstream) — tile upstream to input shape
        bindings.push(AirBinding {
            value: REDUX_LHS_GRADIENT_VALUE,
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                args: vec![REDUX_LHS_VALUE, REDUX_UPSTREAM_VALUE],
            },
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        });
    }

    bindings.push(AirBinding {
        value: REDUX_RESULT_VALUE,
        expr: AirExpr::Tuple(vec![REDUX_LHS_GRADIENT_VALUE]),
        ty: return_ty,
        span,
        role: AirOriginRole::Primal,
    });

    bindings
}

// ── Matmul companion proof ────────────────────────────────────────────

/// Matmul-specific value IDs (separate namespace).
const MM_LHS_VALUE: AirValueId = AirValueId(0);
const MM_RHS_VALUE: AirValueId = AirValueId(1);
const MM_UPSTREAM_VALUE: AirValueId = AirValueId(2);
const MM_OUTPUT_VALUE: AirValueId = AirValueId(3);
/// Intermediate: transpose(rhs).
const MM_RHS_T_VALUE: AirValueId = AirValueId(4);
/// Intermediate: transpose(lhs).
const MM_LHS_T_VALUE: AirValueId = AirValueId(5);
const MM_LHS_GRADIENT_VALUE: AirValueId = AirValueId(6);
const MM_RHS_GRADIENT_VALUE: AirValueId = AirValueId(7);
const MM_RESULT_VALUE: AirValueId = AirValueId(8);

/// Prove the rank-2 matmul companion body.
///
/// Constructs:
///   output  = matmul(lhs, rhs)
///   `rhs_t`   = transpose(rhs)
///   `lhs_t`   = transpose(lhs)
///   `lhs_grad` = matmul(upstream, `rhs_t`)
///   `rhs_grad` = `matmul(lhs_t`, upstream)
///   result  = (`lhs_grad`, `rhs_grad`)
///
/// # Errors
///
/// Returns [`AirSameShapeTransformError`] values for invalid companion
/// relations, boundary arity or position mismatches, unsupported oracle
/// families or tensor ops, missing matmul oracle data, invalid AIR programs,
/// or target/runtime leakage.
pub fn prove_matmul_companion(
    relation: AirCompanionRelation,
    types: &TypeTable,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    span: Span,
) -> Result<AirSameShapeTransformProof, Vec<AirSameShapeTransformError>> {
    let mut errors = Vec::new();

    if let Err(relation_errors) = validate_companion_relation(&relation, Some(types)) {
        errors.extend(
            relation_errors
                .into_iter()
                .map(|error| AirSameShapeTransformError {
                    kind: AirSameShapeTransformFailureKind::InvalidCompanionRelation,
                    detail: format!("{}: {}", error.kind.label(), error.detail),
                }),
        );
    }
    // Matmul has 2 selected inputs (lhs, rhs) and 1 selected output.
    if relation.selected_inputs.len() != 2 || relation.selected_outputs.len() != 1 {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryArityMismatch,
            "matmul proof requires two selected inputs and one selected output",
        ));
    } else {
        validate_matmul_boundary_positions(&relation, &mut errors);
    }
    if relation.oracle.packet != "air-same-shape-derivative-oracle"
        || relation.oracle.case_family != "matmul"
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::OracleFamilyMismatch,
            "relation oracle reference does not name matmul case family",
        ));
    }
    if !matches!(oracle.op, AirSameShapeDerivativeOracleOp::MatMul) {
        errors.push(error(
            AirSameShapeTransformFailureKind::UnsupportedTensorOp,
            format!("unsupported matmul oracle op {}", oracle.op.label()),
        ));
    }
    // Matmul: lhs is M×K, rhs is K×N, output/upstream is M×N, lhs_grad is
    // M×K, rhs_grad is K×N. Element counts differ, so skip same_element_count.
    if oracle.lhs.is_empty()
        || oracle.rhs.is_empty()
        || oracle.upstream_grad.is_empty()
        || oracle.expected_lhs_grad.is_empty()
        || oracle.expected_rhs_grad.is_empty()
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::ShapeMismatch,
            "matmul oracle missing data",
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let lhs_ty = relation.selected_inputs[0].ty;
    let output_ty = relation.selected_outputs[0].ty;
    let function = matmul_companion_function(relation, oracle, symbols, lhs_ty, output_ty, span);
    let program = AirProgram {
        functions: vec![function.clone()],
    };
    if let Err(validation_errors) = validate_program(&program) {
        return Err(validation_errors
            .into_iter()
            .map(invalid_air_error)
            .collect());
    }

    Ok(AirSameShapeTransformProof {
        relation,
        oracle_case: oracle.name,
        function,
        output_value: MM_OUTPUT_VALUE,
        lhs_gradient_value: MM_LHS_GRADIENT_VALUE,
        rhs_gradient_value: MM_RHS_GRADIENT_VALUE,
        result_value: MM_RESULT_VALUE,
        expected_output: exact_output(oracle),
        expected_lhs_gradient: exact_input_gradient(oracle, AirSameShapeDerivativeInput::Lhs),
        expected_rhs_gradient: exact_input_gradient(oracle, AirSameShapeDerivativeInput::Rhs),
    })
}

fn validate_matmul_boundary_positions(
    relation: &AirCompanionRelation,
    errors: &mut Vec<AirSameShapeTransformError>,
) {
    if relation.selected_inputs[0].position != 0
        || relation.selected_inputs[1].position != 1
        || relation.selected_outputs[0].position != 0
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
            "matmul proof requires selected input positions [0, 1] and selected output position 0",
        ));
    }
}

fn matmul_companion_function(
    relation: AirCompanionRelation,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    lhs_ty: TypeId,
    output_ty: TypeId,
    span: Span,
) -> AirFunction {
    AirFunction {
        id: AirFunctionId(relation.companion.0),
        source: relation.companion,
        name: symbols.companion_name,
        params: vec![
            AirParam {
                value: MM_LHS_VALUE,
                source: relation.selected_inputs[0].source,
                name: Some(symbols.lhs_name),
                ty: lhs_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
            AirParam {
                value: MM_RHS_VALUE,
                source: relation.selected_inputs[1].source,
                name: Some(symbols.rhs_name),
                ty: relation.selected_inputs[1].ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
            AirParam {
                value: MM_UPSTREAM_VALUE,
                source: relation.companion,
                name: Some(symbols.upstream_name),
                ty: output_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
        ],
        body: AirBlock::new(
            matmul_companion_bindings(oracle, lhs_ty, output_ty, relation.return_ty, span),
            Some(MM_RESULT_VALUE),
            span,
        ),
        return_ty: relation.return_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn matmul_companion_bindings(
    _oracle: &AirSameShapeDerivativeOracleCase,
    input_ty: TypeId,
    output_ty: TypeId,
    return_ty: TypeId,
    span: Span,
) -> Vec<AirBinding> {
    vec![
        // output = matmul(lhs, rhs)
        AirBinding {
            value: MM_OUTPUT_VALUE,
            expr: AirExpr::TensorOp {
                op: AirTensorOp::MatMul,
                args: vec![MM_LHS_VALUE, MM_RHS_VALUE],
            },
            ty: output_ty,
            span,
            role: AirOriginRole::Primal,
        },
        // rhs_t = transpose(rhs)
        AirBinding {
            value: MM_RHS_T_VALUE,
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Transpose,
                args: vec![MM_RHS_VALUE],
            },
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        },
        // lhs_t = transpose(lhs)
        AirBinding {
            value: MM_LHS_T_VALUE,
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Transpose,
                args: vec![MM_LHS_VALUE],
            },
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        },
        // lhs_grad = matmul(upstream, rhs_t)
        AirBinding {
            value: MM_LHS_GRADIENT_VALUE,
            expr: AirExpr::TensorOp {
                op: AirTensorOp::MatMul,
                args: vec![MM_UPSTREAM_VALUE, MM_RHS_T_VALUE],
            },
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        },
        // rhs_grad = matmul(lhs_t, upstream)
        AirBinding {
            value: MM_RHS_GRADIENT_VALUE,
            expr: AirExpr::TensorOp {
                op: AirTensorOp::MatMul,
                args: vec![MM_LHS_T_VALUE, MM_UPSTREAM_VALUE],
            },
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        },
        // result = (lhs_grad, rhs_grad)
        AirBinding {
            value: MM_RESULT_VALUE,
            expr: AirExpr::Tuple(vec![MM_LHS_GRADIENT_VALUE, MM_RHS_GRADIENT_VALUE]),
            ty: return_ty,
            span,
            role: AirOriginRole::Primal,
        },
    ]
}

// ── Shaper companion proof ────────────────────────────────────────────

/// Shaper-specific value IDs (separate namespace).
const SHAPER_LHS_VALUE: AirValueId = AirValueId(0);
const SHAPER_UPSTREAM_VALUE: AirValueId = AirValueId(1);
const SHAPER_OUTPUT_VALUE: AirValueId = AirValueId(2);
const SHAPER_LHS_GRADIENT_VALUE: AirValueId = AirValueId(3);
/// Placeholder: shaper companions only produce one input gradient.
const SHAPER_RHS_GRADIENT_VALUE: AirValueId = AirValueId(4);
const SHAPER_RESULT_VALUE: AirValueId = AirValueId(5);
/// Shape array binding for forma target shape.
const SHAPER_SHAPE_ARRAY_VALUE: AirValueId = AirValueId(6);
/// Start of per-dimension literal bindings for forma target shape.
const SHAPER_DIM_START: u32 = 7;

/// Prove the shaper companion body (Transpose or Forma) with structural VJP.
///
/// Constructs a single-operand companion where the VJP is purely structural:
///
///   Transpose:  output  = transpose(lhs)
///               `lhs_grad` = transpose(upstream)
///               result   = (`lhs_grad`,)
///
///   Forma:      dim₀…dimₙ = literal oracle.shape[i]
///               shape      = [dim₀, …, dimₙ]
///               output     = forma(lhs, shape)
///               `lhs_grad`   = forma(upstream, shape)
///               result     = (`lhs_grad`,)
///
/// # Errors
///
/// Returns [`AirSameShapeTransformError`] values for invalid companion
/// relations, boundary arity or position mismatches, unsupported oracle
/// families or tensor ops, missing shape data, invalid AIR programs,
/// or target/runtime leakage.
pub fn prove_shaper_companion(
    relation: AirCompanionRelation,
    types: &TypeTable,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    span: Span,
) -> Result<AirSameShapeTransformProof, Vec<AirSameShapeTransformError>> {
    let mut errors = Vec::new();

    if let Err(relation_errors) = validate_companion_relation(&relation, Some(types)) {
        errors.extend(
            relation_errors
                .into_iter()
                .map(|error| AirSameShapeTransformError {
                    kind: AirSameShapeTransformFailureKind::InvalidCompanionRelation,
                    detail: format!("{}: {}", error.kind.label(), error.detail),
                }),
        );
    }
    // Shaper has 1 selected input and 1 selected output.
    if relation.selected_inputs.len() != 1 || relation.selected_outputs.len() != 1 {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryArityMismatch,
            "shaper proof requires one selected input and one selected output",
        ));
    } else {
        validate_shaper_boundary_positions(&relation, &mut errors);
    }
    if relation.oracle.packet != "air-same-shape-derivative-oracle"
        || relation.oracle.case_family != "shaper"
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::OracleFamilyMismatch,
            "relation oracle reference does not name shaper case family",
        ));
    }
    if !matches!(
        oracle.op,
        AirSameShapeDerivativeOracleOp::Transpose | AirSameShapeDerivativeOracleOp::Reshape
    ) {
        errors.push(error(
            AirSameShapeTransformFailureKind::UnsupportedTensorOp,
            format!("unsupported shaper oracle op {}", oracle.op.label()),
        ));
    }
    if oracle.lhs.is_empty()
        || oracle.upstream_grad.is_empty()
        || oracle.expected_lhs_grad.is_empty()
    {
        errors.push(error(
            AirSameShapeTransformFailureKind::ShapeMismatch,
            "shaper oracle missing data",
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let input_ty = relation.selected_inputs[0].ty;
    let output_ty = relation.selected_outputs[0].ty;
    let function = shaper_companion_function(relation, oracle, symbols, input_ty, output_ty, span);
    let program = AirProgram {
        functions: vec![function.clone()],
    };
    if let Err(validation_errors) = validate_program(&program) {
        return Err(validation_errors
            .into_iter()
            .map(invalid_air_error)
            .collect());
    }

    Ok(AirSameShapeTransformProof {
        relation,
        oracle_case: oracle.name,
        function,
        output_value: SHAPER_OUTPUT_VALUE,
        lhs_gradient_value: SHAPER_LHS_GRADIENT_VALUE,
        rhs_gradient_value: SHAPER_RHS_GRADIENT_VALUE,
        result_value: SHAPER_RESULT_VALUE,
        expected_output: exact_output(oracle),
        expected_lhs_gradient: exact_input_gradient(oracle, AirSameShapeDerivativeInput::Lhs),
        expected_rhs_gradient: exact_input_gradient(oracle, AirSameShapeDerivativeInput::Rhs),
    })
}

fn validate_shaper_boundary_positions(
    relation: &AirCompanionRelation,
    errors: &mut Vec<AirSameShapeTransformError>,
) {
    if relation.selected_inputs[0].position != 0 || relation.selected_outputs[0].position != 0 {
        errors.push(error(
            AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
            "shaper proof requires selected input position 0 and selected output position 0",
        ));
    }
}

fn shaper_companion_function(
    relation: AirCompanionRelation,
    oracle: &AirSameShapeDerivativeOracleCase,
    symbols: AirSameShapeTransformSymbols,
    input_ty: TypeId,
    output_ty: TypeId,
    span: Span,
) -> AirFunction {
    AirFunction {
        id: AirFunctionId(relation.companion.0),
        source: relation.companion,
        name: symbols.companion_name,
        params: vec![
            AirParam {
                value: SHAPER_LHS_VALUE,
                source: relation.selected_inputs[0].source,
                name: Some(symbols.lhs_name),
                ty: input_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
            AirParam {
                value: SHAPER_UPSTREAM_VALUE,
                source: relation.companion,
                name: Some(symbols.upstream_name),
                ty: output_ty,
                mode: radix_hir::HirParamMode::Owned,
                span,
            },
        ],
        body: AirBlock::new(
            shaper_companion_bindings(oracle, input_ty, output_ty, relation.return_ty, span),
            Some(SHAPER_RESULT_VALUE),
            span,
        ),
        return_ty: relation.return_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn shaper_companion_bindings(
    oracle: &AirSameShapeDerivativeOracleCase,
    input_ty: TypeId,
    output_ty: TypeId,
    return_ty: TypeId,
    span: Span,
) -> Vec<AirBinding> {
    let mut bindings = Vec::new();

    let is_forma = matches!(oracle.op, AirSameShapeDerivativeOracleOp::Reshape);
    let op = oracle.op.tensor_op();

    // For Forma: emit per-dimension literal bindings followed by the shape array.
    if is_forma {
        let shape = oracle.shape;
        for (i, &dim) in shape.iter().enumerate() {
            bindings.push(AirBinding {
                // AirValueId is a u32-by-design id; `i` is bounded by the
                // static shape rank, far below u32::MAX.
                #[expect(clippy::cast_possible_truncation)]
                value: AirValueId(SHAPER_DIM_START + i as u32),
                // Semantic: shape dimension stored as AirLiteral::Int (i64);
                // static test shapes are small, far below i64::MAX.
                #[expect(clippy::cast_possible_wrap)]
                expr: AirExpr::Literal(AirLiteral::Int(dim as i64)),
                ty: input_ty,
                span,
                role: AirOriginRole::Primal,
            });
        }
        let dim_values: Vec<AirValueId> = (0..shape.len())
            .map(|i| {
                // AirValueId is a u32-by-design id; `i` is bounded by the
                // static shape rank, far below u32::MAX.
                #[expect(clippy::cast_possible_truncation)]
                let dim_value = AirValueId(SHAPER_DIM_START + i as u32);
                dim_value
            })
            .collect();
        bindings.push(AirBinding {
            value: SHAPER_SHAPE_ARRAY_VALUE,
            expr: AirExpr::Array(dim_values),
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        });
    }

    // Forward output: transpose(lhs) or forma(lhs, shape)
    {
        let mut output_args = vec![SHAPER_LHS_VALUE];
        if is_forma {
            output_args.push(SHAPER_SHAPE_ARRAY_VALUE);
        }
        bindings.push(AirBinding {
            value: SHAPER_OUTPUT_VALUE,
            expr: AirExpr::TensorOp {
                op,
                args: output_args,
            },
            ty: output_ty,
            span,
            role: AirOriginRole::Primal,
        });
    }

    // Gradient: transpose(upstream) or forma(upstream, shape)
    {
        let mut grad_args = vec![SHAPER_UPSTREAM_VALUE];
        if is_forma {
            grad_args.push(SHAPER_SHAPE_ARRAY_VALUE);
        }
        bindings.push(AirBinding {
            value: SHAPER_LHS_GRADIENT_VALUE,
            expr: AirExpr::TensorOp {
                op,
                args: grad_args,
            },
            ty: input_ty,
            span,
            role: AirOriginRole::Primal,
        });
    }

    // Result: (lhs_grad,)
    bindings.push(AirBinding {
        value: SHAPER_RESULT_VALUE,
        expr: AirExpr::Tuple(vec![SHAPER_LHS_GRADIENT_VALUE]),
        ty: return_ty,
        span,
        role: AirOriginRole::Primal,
    });

    bindings
}

#[cfg(test)]
#[path = "same_shape_transform_proof_test.rs"]
mod tests;
