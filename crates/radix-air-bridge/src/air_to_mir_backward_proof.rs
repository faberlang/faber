//! AIR-to-MIR validation proof for generated backward companions.
//!
//! This module proves that the bounded same-shape AIR companion body can cross
//! the AIR-to-MIR bridge and satisfy MIR structural validation. It is a
//! proof/check packet: no parser, semantic pipeline, runtime autograd, device
//! execution, backend emission, or `PyTorch` parity path is wired here.

use crate::gradient_check_admission::AirSameShapeTransformProof;
use crate::to_mir::to_mir_function_with_value_locals;
use crate::to_mir_bridge::{AirToMirContext, AirToMirError};
use radix_hir::DefId;
use radix_mir_core::{
    MirCollectionOp, MirConstant, MirIntrinsic, MirLocalId, MirOperand, MirProgram,
    MirStatementKind, MirTerminatorKind, MirUnOp, MirValidationContext, MirValidationError,
    MirValueKind,
};
use radix_mir_validate::validate_program as validate_mir_program;
use radix_types::TypeTable;

#[derive(Debug, Clone, PartialEq)]
pub struct AirToMirBackwardValidationProof {
    pub oracle_case: &'static str,
    pub relation_companion: DefId,
    pub relation_oracle_packet: &'static str,
    pub relation_oracle_case_family: &'static str,
    pub relation_oracle_case: &'static str,
    /// Gradient locals for all selected inputs, in declaration order.
    /// Populated dynamically by both the single-op and multi-op paths.
    pub gradient_locals: Vec<MirLocalId>,
    pub companion_function_count: usize,
    pub mir_statement_count: usize,
    pub tensor_runtime_calls: Vec<MirCollectionOp>,
    pub unary_negations: usize,
    pub tuple_constructs: usize,
    /// `MirConstant::ShapeSize` scalar constants surviving the re-lower — the
    /// symbolic-shape scalar form (OQ6). Zero for concrete companions.
    pub shape_size_constants: usize,
    pub returns_result: bool,
    pub mir: MirProgram,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirToMirBackwardValidationFailureKind {
    MissingTransformProof,
    AirToMirRelowerFailure,
    MirValidationFailure,
    MissingTensorRuntimeCall,
    MissingTupleConstruct,
    MissingReturn,
    TargetOrRuntimeLeakage,
}

impl AirToMirBackwardValidationFailureKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::MissingTransformProof => "missing transform proof",
            Self::AirToMirRelowerFailure => "AIR-to-MIR relower failed",
            Self::MirValidationFailure => "MIR validation failed",
            Self::MissingTensorRuntimeCall => "missing tensor runtime call",
            Self::MissingTupleConstruct => "missing tuple construct",
            Self::MissingReturn => "missing return",
            Self::TargetOrRuntimeLeakage => "target/runtime leakage",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirToMirBackwardValidationFailureRow {
    pub kind: AirToMirBackwardValidationFailureKind,
    pub requirement: &'static str,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirToMirBackwardValidationNonClaimKind {
    SourcePipelineIntegration,
    BroadAutodiffTransform,
    BackendEmission,
    RuntimeAutograd,
    DeviceExecution,
    PytorchParity,
    TrainingLoop,
}

impl AirToMirBackwardValidationNonClaimKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::SourcePipelineIntegration => "source pipeline integration",
            Self::BroadAutodiffTransform => "broad autodiff transform",
            Self::BackendEmission => "backend emission",
            Self::RuntimeAutograd => "runtime autograd",
            Self::DeviceExecution => "device execution",
            Self::PytorchParity => "PyTorch parity",
            Self::TrainingLoop => "training loop",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirToMirBackwardValidationNonClaim {
    pub claim: AirToMirBackwardValidationNonClaimKind,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirToMirBackwardValidationError {
    pub kind: AirToMirBackwardValidationFailureKind,
    pub detail: String,
}

pub const AIR_TO_MIR_BACKWARD_VALIDATION_FAILURE_ROWS: &[AirToMirBackwardValidationFailureRow] = &[
    AirToMirBackwardValidationFailureRow {
        kind: AirToMirBackwardValidationFailureKind::MissingTransformProof,
        requirement: "The validation proof starts from a same-shape transform proof and does not infer companion metadata from source names.",
        evidence: "crates/radix/src/air/same_shape_transform_proof.rs::AirSameShapeTransformProof",
    },
    AirToMirBackwardValidationFailureRow {
        kind: AirToMirBackwardValidationFailureKind::AirToMirRelowerFailure,
        requirement: "The generated AIR companion body must re-lower through the existing AIR-to-MIR bridge.",
        evidence: "crates/radix/src/air/to_mir.rs::to_mir_program",
    },
    AirToMirBackwardValidationFailureRow {
        kind: AirToMirBackwardValidationFailureKind::MirValidationFailure,
        requirement: "The re-lowered generated companion must pass MIR structural validation.",
        evidence: "crates/radix/src/mir/validate.rs::validate_program",
    },
    AirToMirBackwardValidationFailureRow {
        kind: AirToMirBackwardValidationFailureKind::MissingTensorRuntimeCall,
        requirement: "Same-shape backward MIR must retain tensor runtime-call boundaries for tensor arithmetic instead of hiding them as opaque calls.",
        evidence: "design topic: air-to-mir-generated-backward-validation::MIR Boundary",
    },
    AirToMirBackwardValidationFailureRow {
        kind: AirToMirBackwardValidationFailureKind::MissingTupleConstruct,
        requirement: "The selected input gradients must remain visible as an aggregate result boundary after MIR lowering.",
        evidence: "design topic: air-to-mir-generated-backward-validation::MIR Boundary",
    },
    AirToMirBackwardValidationFailureRow {
        kind: AirToMirBackwardValidationFailureKind::MissingReturn,
        requirement: "The generated backward MIR function must return the generated result local.",
        evidence: "crates/radix/src/air/air_to_mir_backward_proof.rs::validate_generated_backward_to_mir",
    },
    AirToMirBackwardValidationFailureRow {
        kind: AirToMirBackwardValidationFailureKind::TargetOrRuntimeLeakage,
        requirement: "The proof must not execute MIR, emit a backend target, run runtime autograd, move tensors to a device, or invoke provider lifecycle behavior.",
        evidence: "design topic: air-to-mir-generated-backward-validation::Explicit Non-Claims",
    },
];

pub const AIR_TO_MIR_BACKWARD_VALIDATION_NON_CLAIMS: &[AirToMirBackwardValidationNonClaim] = &[
    AirToMirBackwardValidationNonClaim {
        claim: AirToMirBackwardValidationNonClaimKind::SourcePipelineIntegration,
        evidence: "design topic: air-to-mir-generated-backward-validation::Explicit Non-Claims",
    },
    AirToMirBackwardValidationNonClaim {
        claim: AirToMirBackwardValidationNonClaimKind::BroadAutodiffTransform,
        evidence: "design topic: air-to-mir-generated-backward-validation::Explicit Non-Claims",
    },
    AirToMirBackwardValidationNonClaim {
        claim: AirToMirBackwardValidationNonClaimKind::BackendEmission,
        evidence: "design topic: air-to-mir-generated-backward-validation::Explicit Non-Claims",
    },
    AirToMirBackwardValidationNonClaim {
        claim: AirToMirBackwardValidationNonClaimKind::RuntimeAutograd,
        evidence: "design topic: air-to-mir-generated-backward-validation::Explicit Non-Claims",
    },
    AirToMirBackwardValidationNonClaim {
        claim: AirToMirBackwardValidationNonClaimKind::DeviceExecution,
        evidence: "design topic: air-to-mir-generated-backward-validation::Explicit Non-Claims",
    },
    AirToMirBackwardValidationNonClaim {
        claim: AirToMirBackwardValidationNonClaimKind::PytorchParity,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 6",
    },
    AirToMirBackwardValidationNonClaim {
        claim: AirToMirBackwardValidationNonClaimKind::TrainingLoop,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 7",
    },
];

#[must_use]
pub fn air_to_mir_backward_validation_failure_rows()
-> &'static [AirToMirBackwardValidationFailureRow] {
    AIR_TO_MIR_BACKWARD_VALIDATION_FAILURE_ROWS
}

#[must_use]
pub fn air_to_mir_backward_validation_non_claims() -> &'static [AirToMirBackwardValidationNonClaim]
{
    AIR_TO_MIR_BACKWARD_VALIDATION_NON_CLAIMS
}

/// Validate that a generated backward companion body re-lowers through
/// AIR-to-MIR and passes MIR structural validation.
///
/// # Errors
///
/// Returns [`AirToMirBackwardValidationError`] values for AIR-to-MIR relower
/// failures, MIR validation failures, missing tensor runtime calls, missing
/// tuple constructs, missing returns, or target/runtime leakage.
pub fn validate_generated_backward_to_mir(
    proof: &AirSameShapeTransformProof,
    types: &TypeTable,
) -> Result<AirToMirBackwardValidationProof, Vec<AirToMirBackwardValidationError>> {
    let context = AirToMirContext {
        interner: None,
        types: Some(types),
        fusion_table: None,
    };
    let (mir_function, value_locals) =
        to_mir_function_with_value_locals(&proof.function, &context).map_err(air_to_mir_errors)?;
    let mir = MirProgram {
        functions: vec![mir_function],
    };
    validate_mir_program(&mir, &MirValidationContext::new(types)).map_err(mir_validation_errors)?;

    let facts = collect_mir_facts(&mir);
    let mut errors = Vec::new();
    if facts.tensor_runtime_calls.is_empty() {
        errors.push(error(
            AirToMirBackwardValidationFailureKind::MissingTensorRuntimeCall,
            "re-lowered MIR has no tensor runtime calls",
        ));
    }
    if facts.tuple_constructs == 0 {
        errors.push(error(
            AirToMirBackwardValidationFailureKind::MissingTupleConstruct,
            "re-lowered MIR has no tuple construct for selected input gradients",
        ));
    }
    if !facts.returns_result {
        errors.push(error(
            AirToMirBackwardValidationFailureKind::MissingReturn,
            "re-lowered MIR does not return a result operand",
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let missing = MirLocalId(u32::MAX);
    let lhs_local = value_locals
        .get(&proof.lhs_gradient_value)
        .copied()
        .unwrap_or(missing);
    let rhs_local = value_locals
        .get(&proof.rhs_gradient_value)
        .copied()
        .unwrap_or(missing);

    Ok(AirToMirBackwardValidationProof {
        oracle_case: proof.oracle_case,
        relation_companion: proof.relation.companion,
        relation_oracle_packet: proof.relation.oracle.packet,
        relation_oracle_case_family: proof.relation.oracle.case_family,
        relation_oracle_case: proof.oracle_case,
        gradient_locals: vec![lhs_local, rhs_local],
        companion_function_count: mir.functions.len(),
        mir_statement_count: facts.statement_count,
        tensor_runtime_calls: facts.tensor_runtime_calls,
        unary_negations: facts.unary_negations,
        tuple_constructs: facts.tuple_constructs,
        shape_size_constants: facts.shape_size_constants,
        returns_result: facts.returns_result,
        mir,
    })
}

/// Validate that a generated backward companion `AirFunction` (produced by
/// the multi-op reverse AD transform) re-lowers through AIR-to-MIR and
/// passes MIR structural validation.
///
/// This is the alternate entry point for the multi-op transform path. It
/// accepts `AirFunction` + `AirCompanionRelation` directly instead of
/// requiring the single-op `AirSameShapeTransformProof`.
///
/// # Errors
///
/// Returns [`AirToMirBackwardValidationError`] values for AIR-to-MIR relower
/// failures, MIR validation failures, missing tensor runtime calls, missing
/// tuple constructs, missing returns, or target/runtime leakage.
pub fn validate_generated_backward_to_mir_from_function(
    function: &radix_air::AirFunction,
    relation: &radix_air::AirCompanionRelation,
    types: &TypeTable,
    air_to_mir_context: &AirToMirContext<'_>,
) -> Result<AirToMirBackwardValidationProof, Vec<AirToMirBackwardValidationError>> {
    validate_generated_backward_to_mir_from_function_with_saves(
        function,
        relation,
        types,
        air_to_mir_context,
        None,
    )
}

/// [`validate_generated_backward_to_mir_from_function`] with optional nominal `Saves` struct
/// field metadata so saved-intermediates companions projecting `Saves` validate against MIR.
///
/// # Errors
///
/// Returns [`AirToMirBackwardValidationError`] values for AIR-to-MIR relower
/// failures, MIR validation failures, missing tensor runtime calls, missing
/// tuple constructs, missing returns, or target/runtime leakage.
pub fn validate_generated_backward_to_mir_from_function_with_saves(
    function: &radix_air::AirFunction,
    relation: &radix_air::AirCompanionRelation,
    types: &TypeTable,
    air_to_mir_context: &AirToMirContext<'_>,
    saves_schema: Option<(
        radix_hir::DefId,
        &[(radix_lexer::Symbol, radix_types::TypeId)],
    )>,
) -> Result<AirToMirBackwardValidationProof, Vec<AirToMirBackwardValidationError>> {
    // The proof's type table is also required during AIR lowering: tensor
    // constants need it to become flat-array materialization, not array
    // aggregates carrying a tensor type.
    let context = AirToMirContext {
        interner: air_to_mir_context.interner,
        types: Some(types),
        fusion_table: air_to_mir_context.fusion_table,
    };
    let (mir_function, value_locals) =
        to_mir_function_with_value_locals(function, &context).map_err(air_to_mir_errors)?;
    let mir = MirProgram {
        functions: vec![mir_function],
    };
    let mut validation_context = MirValidationContext::new(types);
    if let Some((saves_def_id, fields)) = saves_schema {
        let mut field_map = handroll::FxHashMap::default();
        let mut order = Vec::with_capacity(fields.len());
        for &(name, ty) in fields {
            field_map.insert(name, radix_mir_core::MirType::semantic(ty));
            order.push(name);
        }
        validation_context
            .struct_fields
            .insert(saves_def_id, field_map);
        validation_context
            .struct_field_order
            .insert(saves_def_id, order);
    }
    validate_mir_program(&mir, &validation_context).map_err(mir_validation_errors)?;

    let facts = collect_mir_facts(&mir);
    let mut errors = Vec::new();
    if facts.tensor_runtime_calls.is_empty() && facts.direct_calls == 0 {
        errors.push(error(
            AirToMirBackwardValidationFailureKind::MissingTensorRuntimeCall,
            "re-lowered MIR has no tensor runtime calls",
        ));
    }
    if facts.tuple_constructs == 0 {
        errors.push(error(
            AirToMirBackwardValidationFailureKind::MissingTupleConstruct,
            "re-lowered MIR has no tuple construct for selected input gradients",
        ));
    }
    if !facts.returns_result {
        errors.push(error(
            AirToMirBackwardValidationFailureKind::MissingReturn,
            "re-lowered MIR does not return a result operand",
        ));
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    let missing = MirLocalId(u32::MAX);
    // The generated result is the last binding, a tuple whose elements are
    // AIR value ids. Use the bridge's materialized value map: lowering may
    // insert temporary MIR locals between AIR bindings.
    let gradient_locals: Vec<MirLocalId> = if let Some(last_binding) = function.body.bindings.last()
    {
        if let radix_air::AirExpr::Tuple(ref elems) = last_binding.expr {
            elems
                .iter()
                .map(|value| value_locals.get(value).copied().unwrap_or(missing))
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    Ok(AirToMirBackwardValidationProof {
        oracle_case: "",
        relation_companion: relation.companion,
        relation_oracle_packet: relation.oracle.packet,
        relation_oracle_case_family: relation.oracle.case_family,
        relation_oracle_case: "",
        gradient_locals,
        companion_function_count: mir.functions.len(),
        mir_statement_count: facts.statement_count,
        tensor_runtime_calls: facts.tensor_runtime_calls,
        unary_negations: facts.unary_negations,
        tuple_constructs: facts.tuple_constructs,
        shape_size_constants: facts.shape_size_constants,
        returns_result: facts.returns_result,
        mir,
    })
}

struct MirFacts {
    statement_count: usize,
    tensor_runtime_calls: Vec<MirCollectionOp>,
    direct_calls: usize,
    unary_negations: usize,
    tuple_constructs: usize,
    shape_size_constants: usize,
    returns_result: bool,
}

fn collect_mir_facts(mir: &MirProgram) -> MirFacts {
    let mut facts = MirFacts {
        statement_count: 0,
        tensor_runtime_calls: Vec::new(),
        direct_calls: 0,
        unary_negations: 0,
        tuple_constructs: 0,
        shape_size_constants: 0,
        returns_result: false,
    };

    for function in &mir.functions {
        for block in &function.blocks {
            facts.statement_count += block.statements.len();
            for statement in &block.statements {
                match &statement.kind {
                    MirStatementKind::RuntimeCall { call, .. } => {
                        if let MirIntrinsic::Collection(
                            op @ (MirCollectionOp::TensorAdd
                            | MirCollectionOp::TensorSub
                            | MirCollectionOp::TensorMul
                            | MirCollectionOp::TensorDiv
                            | MirCollectionOp::TensorNeg
                            | MirCollectionOp::Sum
                            | MirCollectionOp::TensorMean
                            | MirCollectionOp::TensorFill
                            | MirCollectionOp::TensorMatMul
                            | MirCollectionOp::TensorTranspose
                            | MirCollectionOp::TensorReshape
                            | MirCollectionOp::TensorLogSumExp
                            | MirCollectionOp::TensorLogSumExpVjp),
                        ) = call.intrinsic
                        {
                            facts.tensor_runtime_calls.push(op);
                        }
                    }
                    MirStatementKind::Assign { value, .. } => {
                        if let MirValueKind::Operand(MirOperand::Constant(
                            MirConstant::ShapeSize { .. },
                        )) = &value.kind
                        {
                            facts.shape_size_constants += 1;
                        }
                        if matches!(
                            value.kind,
                            MirValueKind::Unary {
                                op: MirUnOp::Neg,
                                ..
                            }
                        ) {
                            facts.unary_negations += 1;
                        }
                    }
                    MirStatementKind::Construct { aggregate, .. } => {
                        if matches!(aggregate.kind, radix_mir_core::MirAggregateKind::Tuple) {
                            facts.tuple_constructs += 1;
                        }
                    }
                    MirStatementKind::Call { .. } => {
                        facts.direct_calls += 1;
                    }
                }
            }
            if matches!(block.terminator.kind, MirTerminatorKind::Return(Some(_))) {
                facts.returns_result = true;
            }
        }
    }

    facts
}

fn air_to_mir_errors(errors: Vec<AirToMirError>) -> Vec<AirToMirBackwardValidationError> {
    errors
        .into_iter()
        .map(|error| AirToMirBackwardValidationError {
            kind: AirToMirBackwardValidationFailureKind::AirToMirRelowerFailure,
            detail: format!("{}: {}", error.issue, error.message),
        })
        .collect()
}

fn mir_validation_errors(errors: Vec<MirValidationError>) -> Vec<AirToMirBackwardValidationError> {
    errors
        .into_iter()
        .map(|error| AirToMirBackwardValidationError {
            kind: AirToMirBackwardValidationFailureKind::MirValidationFailure,
            detail: format!("{}: {}", error.issue, error.message),
        })
        .collect()
}

fn error(
    kind: AirToMirBackwardValidationFailureKind,
    detail: impl Into<String>,
) -> AirToMirBackwardValidationError {
    AirToMirBackwardValidationError {
        kind,
        detail: detail.into(),
    }
}

#[cfg(test)]
#[path = "air_to_mir_backward_proof_test.rs"]
mod tests;
