//! Companion relation boundary metadata validation.
//!
//! Contract: every failure mode has a named row; the relation rejects same-def-id boundaries.

use crate::air_same_shape_derivative_oracle_cases;
use radix_air::AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY;
use radix_air::companion_relation::{
    AirCompanionBoundaryPosture, AirCompanionDerivativeKind, AirCompanionErrorChannel,
    AirCompanionErrorResultSlot, AirCompanionFailedLaneIdentity, AirCompanionOracleRef,
    AirCompanionRelation, AirCompanionRelationError, AirCompanionRelationFailureKind,
    AirCompanionRelationNonClaimKind, AirCompanionSelectedInput, AirCompanionSelectedOutput,
    air_companion_relation_failure_rows, air_companion_relation_non_claims,
    validate_companion_relation,
};
use radix_air::generated_differentiable_eligibility::{
    AirGeneratedDifferentiableEligibilityFacet, air_generated_differentiable_eligibility_rows,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

const TENSOR_TY: TypeId = TypeId(7);
const INPUTS: &[AirCompanionSelectedInput] = &[
    AirCompanionSelectedInput {
        source: DefId(11),
        position: 0,
        ty: TENSOR_TY,
        gradient_ty: TENSOR_TY,
    },
    AirCompanionSelectedInput {
        source: DefId(12),
        position: 1,
        ty: TENSOR_TY,
        gradient_ty: TENSOR_TY,
    },
];
const OUTPUTS: &[AirCompanionSelectedOutput] = &[AirCompanionSelectedOutput {
    position: 0,
    ty: TENSOR_TY,
    upstream_gradient_ty: TENSOR_TY,
}];
const ORACLE: AirCompanionOracleRef = AirCompanionOracleRef {
    packet: "air-same-shape-derivative-oracle",
    case_family: "same_shape_elementwise",
};

#[test]
fn companion_relation_accepts_typed_primal_companion_boundary() {
    let relation = valid_relation();

    assert_eq!(relation.primal, DefId(1));
    assert_eq!(relation.companion, DefId(2));
    assert_eq!(
        relation.derivative,
        AirCompanionDerivativeKind::ReverseModeVjp
    );
    assert_eq!(relation.selected_inputs.len(), 2);
    assert_eq!(relation.selected_outputs.len(), 1);
    assert_eq!(relation.return_ty, TENSOR_TY);
    assert_eq!(relation.oracle, ORACLE);
    assert!(validate_companion_relation(&relation, None).is_ok());
}

#[test]
fn companion_relation_failure_rows_cover_required_metadata_failures() {
    for kind in [
        AirCompanionRelationFailureKind::SameDefId,
        AirCompanionRelationFailureKind::MissingSelectedInput,
        AirCompanionRelationFailureKind::MissingSelectedOutput,
        AirCompanionRelationFailureKind::DuplicateInputPosition,
        AirCompanionRelationFailureKind::DuplicateOutputPosition,
        AirCompanionRelationFailureKind::InputGradientTypeMismatch,
        AirCompanionRelationFailureKind::OutputGradientTypeMismatch,
        AirCompanionRelationFailureKind::ReturnTypeMismatch,
        AirCompanionRelationFailureKind::MissingOracle,
        AirCompanionRelationFailureKind::TargetOrRuntimeLeakage,
        AirCompanionRelationFailureKind::MissingErrorResultSlot,
        AirCompanionRelationFailureKind::MissingFailedLaneIdentity,
        AirCompanionRelationFailureKind::ContradictoryBoundaryErrorType,
        AirCompanionRelationFailureKind::ErrorMetadataOnSuccessOnly,
    ] {
        let row = air_companion_relation_failure_rows()
            .iter()
            .find(|row| row.kind == kind)
            .unwrap_or_else(|| {
                panic!(
                    "missing companion relation failure row for {}",
                    kind.label()
                )
            });
        assert!(!row.requirement.is_empty());
        assert!(!row.evidence.is_empty());
    }
}

#[test]
fn companion_relation_rejects_same_def_id() {
    let relation = AirCompanionRelation {
        primal: DefId(1),
        companion: DefId(1),
        ..valid_relation()
    };

    let errors = validate_companion_relation(&relation, None).expect_err("same def id");
    assert_eq!(errors.len(), 1);
    assert_has_error(&errors, AirCompanionRelationFailureKind::SameDefId);
}

#[test]
fn companion_relation_rejects_missing_selected_inputs() {
    let relation = AirCompanionRelation {
        selected_inputs: &[],
        ..valid_relation()
    };

    let errors = validate_companion_relation(&relation, None).expect_err("missing inputs");
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::MissingSelectedInput,
    );
}

#[test]
fn companion_relation_rejects_missing_selected_outputs() {
    let relation = AirCompanionRelation {
        selected_outputs: &[],
        ..valid_relation()
    };

    let errors = validate_companion_relation(&relation, None).expect_err("missing outputs");
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::MissingSelectedOutput,
    );
}

#[test]
fn companion_relation_rejects_missing_oracle() {
    let relation = AirCompanionRelation {
        oracle: AirCompanionOracleRef {
            packet: "",
            case_family: "",
        },
        ..valid_relation()
    };

    let errors = validate_companion_relation(&relation, None).expect_err("missing oracle");
    assert_has_error(&errors, AirCompanionRelationFailureKind::MissingOracle);
}

#[test]
fn companion_relation_rejects_duplicate_input_positions() {
    const DUP_INPUTS: &[AirCompanionSelectedInput] = &[
        AirCompanionSelectedInput {
            source: DefId(11),
            position: 0,
            ty: TENSOR_TY,
            gradient_ty: TENSOR_TY,
        },
        AirCompanionSelectedInput {
            source: DefId(12),
            position: 0,
            ty: TENSOR_TY,
            gradient_ty: TENSOR_TY,
        },
    ];
    let relation = AirCompanionRelation {
        selected_inputs: DUP_INPUTS,
        ..valid_relation()
    };

    let errors =
        validate_companion_relation(&relation, None).expect_err("duplicate input positions");
    assert_eq!(errors.len(), 1);
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::DuplicateInputPosition,
    );
}

#[test]
fn companion_relation_rejects_duplicate_output_positions() {
    const DUP_OUTPUTS: &[AirCompanionSelectedOutput] = &[
        AirCompanionSelectedOutput {
            position: 0,
            ty: TENSOR_TY,
            upstream_gradient_ty: TENSOR_TY,
        },
        AirCompanionSelectedOutput {
            position: 0,
            ty: TENSOR_TY,
            upstream_gradient_ty: TENSOR_TY,
        },
    ];
    let relation = AirCompanionRelation {
        selected_outputs: DUP_OUTPUTS,
        ..valid_relation()
    };

    let errors =
        validate_companion_relation(&relation, None).expect_err("duplicate output positions");
    assert_eq!(errors.len(), 1);
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::DuplicateOutputPosition,
    );
}

#[test]
fn companion_relation_rejects_output_gradient_type_mismatch() {
    const OTHER_TY: TypeId = TypeId(8);
    const BAD_OUTPUTS: &[AirCompanionSelectedOutput] = &[AirCompanionSelectedOutput {
        position: 0,
        ty: TENSOR_TY,
        upstream_gradient_ty: OTHER_TY,
    }];
    let relation = AirCompanionRelation {
        selected_outputs: BAD_OUTPUTS,
        ..valid_relation()
    };

    let errors =
        validate_companion_relation(&relation, None).expect_err("output gradient type mismatch");
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::OutputGradientTypeMismatch,
    );
}

#[test]
fn companion_relation_rejects_return_type_mismatch() {
    const OTHER_TY: TypeId = TypeId(8);
    let relation = AirCompanionRelation {
        return_ty: OTHER_TY,
        ..valid_relation()
    };

    let errors = validate_companion_relation(&relation, None).expect_err("return type mismatch");
    assert_has_error(&errors, AirCompanionRelationFailureKind::ReturnTypeMismatch);
}

#[test]
fn companion_relation_non_claims_exclude_transform_runtime_and_training_scope() {
    for claim in [
        AirCompanionRelationNonClaimKind::CompanionGeneration,
        AirCompanionRelationNonClaimKind::AirTransformImplementation,
        AirCompanionRelationNonClaimKind::AirToMirLowering,
        AirCompanionRelationNonClaimKind::RuntimeAutograd,
        AirCompanionRelationNonClaimKind::DeviceExecution,
        AirCompanionRelationNonClaimKind::PytorchParity,
        AirCompanionRelationNonClaimKind::TrainingLoop,
    ] {
        assert!(
            air_companion_relation_non_claims()
                .iter()
                .any(|row| row.claim == claim),
            "missing companion relation non-claim {}",
            claim.label()
        );
    }
}

#[test]
fn companion_relation_links_to_eligibility_and_oracle_packets() {
    assert!(
        air_generated_differentiable_eligibility_rows()
            .iter()
            .any(|row| {
                row.facet == AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape
                    && row.subject == "selected_derivative_boundary"
            })
    );
    assert!(!air_same_shape_derivative_oracle_cases().is_empty());

    let missing_oracle = air_companion_relation_failure_rows()
        .iter()
        .find(|row| row.kind == AirCompanionRelationFailureKind::MissingOracle)
        .expect("missing oracle row");
    assert!(
        missing_oracle
            .evidence
            .contains("same_shape_derivative_oracle")
    );
}

fn valid_relation() -> AirCompanionRelation {
    AirCompanionRelation {
        primal: DefId(1),
        companion: DefId(2),
        derivative: AirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: INPUTS,
        selected_outputs: OUTPUTS,
        return_ty: TENSOR_TY,
        oracle: ORACLE,
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    }
}

// ── Tier 1 boundary error channel (AT1-1) ────────────────────────────

const ERROR_TY: TypeId = TypeId(8);
const LANE_TY: TypeId = TypeId(9);

fn failable_error_channel() -> AirCompanionErrorChannel {
    AirCompanionErrorChannel {
        posture: AirCompanionBoundaryPosture::Failable,
        error: Some(AirCompanionErrorResultSlot {
            error_slot: 1,
            error_ty: ERROR_TY,
            failed_lane: Some(AirCompanionFailedLaneIdentity {
                lane_slot: 2,
                lane_ty: LANE_TY,
            }),
        }),
    }
}

fn failable_relation() -> AirCompanionRelation {
    AirCompanionRelation {
        error_channel: failable_error_channel(),
        ..valid_relation()
    }
}

#[test]
fn companion_relation_accepts_failable_boundary_with_typed_error_facts() {
    let relation = failable_relation();

    assert_eq!(
        relation.error_channel.posture,
        AirCompanionBoundaryPosture::Failable
    );
    assert_eq!(relation.error_channel.posture.label(), "failable");
    let error = relation
        .error_channel
        .error
        .expect("failable fixture records error facts");
    assert_eq!(error.error_slot, 1);
    assert_eq!(error.error_ty, ERROR_TY);
    assert_eq!(
        error.failed_lane,
        Some(AirCompanionFailedLaneIdentity {
            lane_slot: 2,
            lane_ty: LANE_TY
        })
    );
    assert!(validate_companion_relation(&relation, None).is_ok());
}

#[test]
fn companion_relation_rejects_failable_boundary_missing_error_result_slot() {
    let relation = AirCompanionRelation {
        error_channel: AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::Failable,
            error: None,
        },
        ..valid_relation()
    };

    let errors =
        validate_companion_relation(&relation, None).expect_err("missing error result slot");
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::MissingErrorResultSlot,
    );
}

#[test]
fn companion_relation_rejects_failable_boundary_missing_failed_lane_identity() {
    let relation = AirCompanionRelation {
        error_channel: AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::Failable,
            error: Some(AirCompanionErrorResultSlot {
                error_slot: 1,
                error_ty: ERROR_TY,
                failed_lane: None,
            }),
        },
        ..valid_relation()
    };

    let errors =
        validate_companion_relation(&relation, None).expect_err("missing failed-lane identity");
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::MissingFailedLaneIdentity,
    );
}

#[test]
fn companion_relation_rejects_contradictory_boundary_error_type() {
    // The typed error result equals the success output type, so success and
    // error states are indistinguishable at the boundary.
    let relation = AirCompanionRelation {
        error_channel: AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::Failable,
            error: Some(AirCompanionErrorResultSlot {
                error_slot: 1,
                error_ty: TENSOR_TY,
                failed_lane: Some(AirCompanionFailedLaneIdentity {
                    lane_slot: 2,
                    lane_ty: LANE_TY,
                }),
            }),
        },
        ..valid_relation()
    };

    let errors =
        validate_companion_relation(&relation, None).expect_err("contradictory boundary error ty");
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::ContradictoryBoundaryErrorType,
    );
}

#[test]
fn companion_relation_rejects_error_metadata_on_success_only_relation() {
    let relation = AirCompanionRelation {
        error_channel: AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::SuccessOnly,
            error: failable_error_channel().error,
        },
        ..valid_relation()
    };

    let errors = validate_companion_relation(&relation, None)
        .expect_err("error metadata on success-only relation");
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::ErrorMetadataOnSuccessOnly,
    );
}

// ── Symbolic (Param-dims) relation validation (unit-3C) ──────────────

/// Build a `TypeTable` with `tensor<f32, [Param R, Param C]>`.
fn symbolic_tensor_types() -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(20)));
    let dim_c = types.intern_index(IndexExpr::Param(Symbol(21)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    (types, tensor_ty)
}

fn symbolic_relation(types: &mut TypeTable, tensor_ty: TypeId) -> AirCompanionRelation {
    let tuple_ty = types.tuple(vec![tensor_ty, tensor_ty]);
    let inputs = Box::leak(Box::new([
        AirCompanionSelectedInput {
            source: DefId(11),
            position: 0,
            ty: tensor_ty,
            gradient_ty: tensor_ty,
        },
        AirCompanionSelectedInput {
            source: DefId(12),
            position: 1,
            ty: tensor_ty,
            gradient_ty: tensor_ty,
        },
    ]));
    let outputs = Box::leak(Box::new([AirCompanionSelectedOutput {
        position: 0,
        ty: tensor_ty,
        upstream_gradient_ty: tensor_ty,
    }]));
    AirCompanionRelation {
        primal: DefId(1),
        companion: DefId(2),
        derivative: AirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: inputs,
        selected_outputs: outputs,
        return_ty: tuple_ty,
        oracle: AirCompanionOracleRef {
            packet: "air-same-shape-derivative-oracle",
            case_family: "symbolic_shape_elementwise",
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    }
}

#[test]
fn companion_relation_accepts_shape_symbolic_types() {
    let (mut types, tensor_ty) = symbolic_tensor_types();
    let relation = symbolic_relation(&mut types, tensor_ty);
    assert!(validate_companion_relation(&relation, Some(&types)).is_ok());
}

#[test]
fn companion_relation_accepts_heterogeneous_symbolic_gradient_types() {
    // A broadcast-style relation whose two selected inputs carry different
    // shape-symbolic gradient types ([R,C] and [R,1]): the aggregate return
    // type is a tuple of both, and validation must accept it structurally.
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(20)));
    let dim_c = types.intern_index(IndexExpr::Param(Symbol(21)));
    let dim_one = types.intern_index(IndexExpr::Literal(1));
    let rc_shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    let r1_shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_one]));
    let tensor_rc = types.tensor_with_shape(f32_ty, rc_shape);
    let tensor_r1 = types.tensor_with_shape(f32_ty, r1_shape);
    let tuple_ty = types.tuple(vec![tensor_rc, tensor_r1]);
    let inputs = Box::leak(Box::new([
        AirCompanionSelectedInput {
            source: DefId(11),
            position: 0,
            ty: tensor_rc,
            gradient_ty: tensor_rc,
        },
        AirCompanionSelectedInput {
            source: DefId(12),
            position: 1,
            ty: tensor_r1,
            gradient_ty: tensor_r1,
        },
    ]));
    let outputs = Box::leak(Box::new([AirCompanionSelectedOutput {
        position: 0,
        ty: tensor_rc,
        upstream_gradient_ty: tensor_rc,
    }]));
    let relation = AirCompanionRelation {
        primal: DefId(1),
        companion: DefId(2),
        derivative: AirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: inputs,
        selected_outputs: outputs,
        return_ty: tuple_ty,
        oracle: AirCompanionOracleRef {
            packet: "air-same-shape-derivative-oracle",
            case_family: "symbolic_shape_elementwise",
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    };
    assert!(validate_companion_relation(&relation, Some(&types)).is_ok());
}

#[test]
fn companion_relation_rejects_mismatched_symbolic_output_gradient_type() {
    // Structural validation must still reject a genuinely different
    // upstream-gradient type — the symbolic path is not "any type accepted".
    let (mut types, tensor_rc) = symbolic_tensor_types();
    let tuple_ty = types.tuple(vec![tensor_rc, tensor_rc]);
    let wrong_upstream_ty = types.primitive(Primitive::Int);
    let inputs = Box::leak(Box::new([
        AirCompanionSelectedInput {
            source: DefId(11),
            position: 0,
            ty: tensor_rc,
            gradient_ty: tensor_rc,
        },
        AirCompanionSelectedInput {
            source: DefId(12),
            position: 1,
            ty: tensor_rc,
            gradient_ty: tensor_rc,
        },
    ]));
    let outputs = Box::leak(Box::new([AirCompanionSelectedOutput {
        position: 0,
        ty: tensor_rc,
        upstream_gradient_ty: wrong_upstream_ty,
    }]));
    let relation = AirCompanionRelation {
        primal: DefId(1),
        companion: DefId(2),
        derivative: AirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: inputs,
        selected_outputs: outputs,
        return_ty: tuple_ty,
        oracle: AirCompanionOracleRef {
            packet: "air-same-shape-derivative-oracle",
            case_family: "symbolic_shape_elementwise",
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    };
    let errors = validate_companion_relation(&relation, Some(&types))
        .expect_err("mismatched symbolic output gradient type should fail");
    assert_has_error(
        &errors,
        AirCompanionRelationFailureKind::OutputGradientTypeMismatch,
    );
}

fn assert_has_error(errors: &[AirCompanionRelationError], kind: AirCompanionRelationFailureKind) {
    assert!(
        errors.iter().any(|error| error.kind == kind),
        "missing companion relation error {} in {errors:?}",
        kind.label()
    );
}
