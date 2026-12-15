//! Companion function generation from same-shape oracle proofs.
//!
//! Contract: the generated companion AIR references tensors and produces correct gradient values.

use crate::same_shape_transform_proof::REDUX_N_VALUE;
use crate::same_shape_transform_proof::{
    AirSameShapeTransformFailureKind, air_same_shape_transform_failure_rows,
    air_same_shape_transform_non_claims, prove_matmul_companion, prove_reduction_companion,
    prove_same_shape_elementwise_companion, prove_shaper_companion,
    prove_symbolic_reduction_companion, prove_symbolic_same_shape_elementwise_companion,
};
use crate::test_support::test_span;
use crate::{
    AIR_GRADIENT_CHECK_ORACLE_PACKET, AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY,
    AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY, AirGradientCheckAdmissionInputs,
    AirSameShapeDerivativeOracleOp, AirSameShapeDerivativeSymbolicCase, AirSameShapeTransformError,
    AirSameShapeTransformNonClaimKind, AirSameShapeTransformProof, AirSameShapeTransformSymbols,
    admit_generated_gradient_check, air_gradient_check_eligibility_witness,
    air_same_shape_derivative_oracle_cases, air_same_shape_derivative_symbolic_cases,
    validate_generated_backward_to_mir, validate_mir_backward_result_contract,
};
use radix_air::{
    AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY, AirCompanionDerivativeKind, AirCompanionOracleRef,
    AirCompanionRelation, AirCompanionSelectedInput, AirCompanionSelectedOutput, AirExpr,
    AirLiteral, AirProgram, AirTensorOp, AirValueId, air_companion_relation_failure_rows,
    dump_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, TypeId, TypeTable};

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
fn same_shape_transform_proof_emits_valid_companion_for_oracle_family() {
    let types = TypeTable::new();
    for oracle in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        matches!(
            c.op,
            AirSameShapeDerivativeOracleOp::Add
                | AirSameShapeDerivativeOracleOp::Sub
                | AirSameShapeDerivativeOracleOp::Mul
                | AirSameShapeDerivativeOracleOp::Div
                | AirSameShapeDerivativeOracleOp::Neg
                | AirSameShapeDerivativeOracleOp::Exp
                | AirSameShapeDerivativeOracleOp::Log
                | AirSameShapeDerivativeOracleOp::Relu
                | AirSameShapeDerivativeOracleOp::Sqrt
        )
    }) {
        let proof = prove_same_shape_elementwise_companion(
            valid_relation(),
            &types,
            oracle,
            symbols(),
            test_span(),
        )
        .expect("same-shape transform proof");

        assert_eq!(proof.relation.companion, DefId(2));
        assert_eq!(proof.oracle_case, oracle.name);
        assert_eq!(proof.function.source, DefId(2));
        assert_eq!(proof.function.params.len(), 3);
        assert_eq!(proof.output_value, AirValueId(3));
        assert_eq!(proof.lhs_gradient_value, AirValueId(4));
        assert_eq!(proof.rhs_gradient_value, AirValueId(5));
        assert_eq!(proof.result_value, AirValueId(6));
        assert_eq!(proof.expected_output, oracle.expected_output);
        assert_eq!(proof.expected_lhs_gradient, oracle.expected_lhs_grad);
        assert_eq!(proof.expected_rhs_gradient, oracle.expected_rhs_grad);

        let dump = dump_program(&AirProgram {
            functions: vec![proof.function.clone()],
        });
        assert!(dump.contains("tensor."));
        assert!(dump.contains("result a6"));
    }
}

fn elementwise_proof(op: AirSameShapeDerivativeOracleOp) -> AirSameShapeTransformProof {
    let types = TypeTable::new();
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|c| c.op == op)
        .unwrap_or_else(|| panic!("missing oracle case for {op:?}"));
    prove_same_shape_elementwise_companion(valid_relation(), &types, oracle, symbols(), test_span())
        .expect("same-shape transform proof")
}

#[test]
fn add_gradient_rules() {
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Add);
    assert_eq!(
        proof.function.body.bindings[1].expr,
        AirExpr::Copy(AirValueId(2))
    );
    assert_eq!(
        proof.function.body.bindings[2].expr,
        AirExpr::Copy(AirValueId(2))
    );
}

#[test]
fn sub_gradient_rules() {
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Sub);
    assert_eq!(
        proof.function.body.bindings[1].expr,
        AirExpr::Copy(AirValueId(2))
    );
    assert_eq!(
        proof.function.body.bindings[2].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args: vec![AirValueId(2)]
        }
    );
}

#[test]
fn mul_gradient_rules() {
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Mul);
    assert_eq!(
        proof.function.body.bindings[1].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![AirValueId(2), AirValueId(1)]
        }
    );
    assert_eq!(
        proof.function.body.bindings[2].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![AirValueId(2), AirValueId(0)]
        }
    );
}

#[test]
fn div_gradient_rules() {
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Div);
    // Div uses companion_bindings_div with 7 bindings.
    // prod (7): upstream * lhs
    assert_eq!(
        proof.function.body.bindings[0].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![AirValueId(2), AirValueId(0)]
        }
    );
    // rhs_sq (8): rhs * rhs
    assert_eq!(
        proof.function.body.bindings[1].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![AirValueId(1), AirValueId(1)]
        }
    );
    // quot (9): prod / rhs_sq
    assert_eq!(
        proof.function.body.bindings[2].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args: vec![AirValueId(7), AirValueId(8)]
        }
    );
    // lhs_gradient (4): upstream / rhs
    assert_eq!(
        proof.function.body.bindings[4].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args: vec![AirValueId(2), AirValueId(1)]
        }
    );
    // rhs_gradient (5): -quot
    assert_eq!(
        proof.function.body.bindings[5].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args: vec![AirValueId(9)]
        }
    );
}

#[test]
fn neg_gradient_rules() {
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Neg);
    assert_eq!(
        proof.function.body.bindings[1].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args: vec![AirValueId(2)]
        }
    );
    // rhs_gradient = 0: the zero literal is bound at index 2 and the rhs
    // gradient is Fill(rhs, 0.0) — a true zero, not the rhs input value.
    assert_eq!(
        proof.function.body.bindings[2].expr,
        AirExpr::Literal(AirLiteral::Float(0.0))
    );
    assert_eq!(
        proof.function.body.bindings[3].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args: vec![AirValueId(1), AirValueId(16)]
        }
    );
}

#[test]
fn exp_gradient_rules() {
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Exp);
    // lhs_gradient = mul(upstream, output)
    assert_eq!(
        proof.function.body.bindings[1].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args: vec![AirValueId(2), AirValueId(3)]
        }
    );
    // rhs_gradient = 0: zero literal at index 2, Fill(rhs, 0.0) at index 3.
    assert_eq!(
        proof.function.body.bindings[2].expr,
        AirExpr::Literal(AirLiteral::Float(0.0))
    );
    assert_eq!(
        proof.function.body.bindings[3].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args: vec![AirValueId(1), AirValueId(16)]
        }
    );
}

#[test]
fn log_gradient_rules() {
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Log);
    // lhs_gradient = div(upstream, lhs)
    assert_eq!(
        proof.function.body.bindings[1].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args: vec![AirValueId(2), AirValueId(0)]
        }
    );
    // rhs_gradient = 0: zero literal at index 2, Fill(rhs, 0.0) at index 3.
    assert_eq!(
        proof.function.body.bindings[2].expr,
        AirExpr::Literal(AirLiteral::Float(0.0))
    );
    assert_eq!(
        proof.function.body.bindings[3].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args: vec![AirValueId(1), AirValueId(16)]
        }
    );
}

#[test]
fn relu_gradient_proof_compiles() {
    // WHY: Relu routes to exact `Select(Gt(lhs, 0.0), upstream, 0.0)` bindings;
    // verify the lhs gradient uses Gt + Select (not epsilon Div/Add/Mul) and
    // that the rhs gradient is a true zero (Fill(rhs, 0.0)).
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Relu);
    let mask = proof
        .function
        .body
        .bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Gt,
                    args,
                } if args == &[AirValueId(0), AirValueId(16)]
            )
        })
        .expect("mask = Gt(lhs, 0.0)");
    let lhs_gradient = proof
        .function
        .body
        .bindings
        .iter()
        .find(|b| b.value == proof.lhs_gradient_value)
        .expect("lhs gradient binding");
    assert_eq!(
        lhs_gradient.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Select,
            args: vec![mask.value, AirValueId(2), AirValueId(16)]
        }
    );
    let rhs_gradient = proof
        .function
        .body
        .bindings
        .iter()
        .find(|b| b.value == proof.rhs_gradient_value)
        .expect("rhs gradient binding");
    assert_eq!(
        rhs_gradient.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args: vec![AirValueId(1), AirValueId(16)]
        }
    );
}

#[test]
fn relu_gradient_proof_rejects_missing_bool_mask_tensor_type() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim4]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let ret_ty = types.tuple(vec![tensor_ty, tensor_ty]);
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
    let relation = AirCompanionRelation {
        selected_inputs: inputs,
        selected_outputs: outputs,
        return_ty: ret_ty,
        ..valid_relation()
    };
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|c| c.op == AirSameShapeDerivativeOracleOp::Relu)
        .expect("relu oracle case");

    let errors =
        prove_same_shape_elementwise_companion(relation, &types, oracle, symbols(), test_span())
            .expect_err("missing bool mask tensor type must fail closed");
    assert_has_error(&errors, AirSameShapeTransformFailureKind::InvalidAirProgram);
}

#[test]
fn sqrt_gradient_proof_compiles() {
    let proof = elementwise_proof(AirSameShapeDerivativeOracleOp::Sqrt);
    let rhs_gradient = proof
        .function
        .body
        .bindings
        .iter()
        .find(|b| b.value == proof.rhs_gradient_value)
        .expect("rhs gradient binding");
    assert_eq!(
        rhs_gradient.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args: vec![AirValueId(1), AirValueId(16)]
        }
    );
}

#[test]
fn same_shape_transform_failure_rows_cover_required_gates() {
    for kind in [
        AirSameShapeTransformFailureKind::InvalidCompanionRelation,
        AirSameShapeTransformFailureKind::BoundaryArityMismatch,
        AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
        AirSameShapeTransformFailureKind::StaticTypeMismatch,
        AirSameShapeTransformFailureKind::OracleFamilyMismatch,
        AirSameShapeTransformFailureKind::UnsupportedTensorOp,
        AirSameShapeTransformFailureKind::ShapeMismatch,
        AirSameShapeTransformFailureKind::InvalidAirProgram,
        AirSameShapeTransformFailureKind::TargetOrRuntimeLeakage,
    ] {
        let row = air_same_shape_transform_failure_rows()
            .iter()
            .find(|row| row.kind == kind)
            .unwrap_or_else(|| {
                panic!(
                    "missing same-shape transform failure row for {}",
                    kind.label()
                )
            });
        assert!(!row.requirement.is_empty());
        assert!(!row.evidence.is_empty());
    }
}

#[test]
fn same_shape_transform_rejects_invalid_relation_and_oracle_family() {
    let types = TypeTable::new();
    let oracle = &air_same_shape_derivative_oracle_cases()[0];
    let bad_relation = AirCompanionRelation {
        primal: DefId(1),
        companion: DefId(1),
        selected_inputs: &[],
        oracle: AirCompanionOracleRef {
            packet: "other",
            case_family: "other",
        },
        ..valid_relation()
    };

    let errors = prove_same_shape_elementwise_companion(
        bad_relation,
        &types,
        oracle,
        symbols(),
        test_span(),
    )
    .expect_err("invalid proof");
    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::InvalidCompanionRelation,
    );
    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::BoundaryArityMismatch,
    );
    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::OracleFamilyMismatch,
    );
}

#[test]
fn same_shape_transform_rejects_reversed_selected_input_positions() {
    const REVERSED_INPUTS: &[AirCompanionSelectedInput] = &[
        AirCompanionSelectedInput {
            source: DefId(12),
            position: 1,
            ty: TENSOR_TY,
            gradient_ty: TENSOR_TY,
        },
        AirCompanionSelectedInput {
            source: DefId(11),
            position: 0,
            ty: TENSOR_TY,
            gradient_ty: TENSOR_TY,
        },
    ];
    let types = TypeTable::new();
    let oracle = &air_same_shape_derivative_oracle_cases()[0];
    let relation = AirCompanionRelation {
        selected_inputs: REVERSED_INPUTS,
        ..valid_relation()
    };

    let errors =
        prove_same_shape_elementwise_companion(relation, &types, oracle, symbols(), test_span())
            .expect_err("reversed selected input positions should fail");

    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
    );
}

#[test]
fn same_shape_transform_rejects_non_contiguous_selected_input_positions() {
    const NON_CONTIGUOUS_INPUTS: &[AirCompanionSelectedInput] = &[
        AirCompanionSelectedInput {
            source: DefId(13),
            position: 2,
            ty: TENSOR_TY,
            gradient_ty: TENSOR_TY,
        },
        AirCompanionSelectedInput {
            source: DefId(14),
            position: 3,
            ty: TENSOR_TY,
            gradient_ty: TENSOR_TY,
        },
    ];
    let types = TypeTable::new();
    let oracle = &air_same_shape_derivative_oracle_cases()[0];
    let relation = AirCompanionRelation {
        selected_inputs: NON_CONTIGUOUS_INPUTS,
        ..valid_relation()
    };

    let errors =
        prove_same_shape_elementwise_companion(relation, &types, oracle, symbols(), test_span())
            .expect_err("non-contiguous selected input positions should fail");

    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
    );
}

#[test]
fn same_shape_transform_rejects_nonzero_selected_output_position() {
    const NONZERO_OUTPUTS: &[AirCompanionSelectedOutput] = &[AirCompanionSelectedOutput {
        position: 1,
        ty: TENSOR_TY,
        upstream_gradient_ty: TENSOR_TY,
    }];
    let types = TypeTable::new();
    let oracle = &air_same_shape_derivative_oracle_cases()[0];
    let relation = AirCompanionRelation {
        selected_outputs: NONZERO_OUTPUTS,
        ..valid_relation()
    };

    let errors =
        prove_same_shape_elementwise_companion(relation, &types, oracle, symbols(), test_span())
            .expect_err("nonzero selected output position should fail");

    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::BoundaryPositionMismatch,
    );
}

#[test]
fn same_shape_transform_rejects_heterogeneous_rhs_type() {
    let (types, tensor_ty, other_ty) = heterogeneous_types();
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
            ty: other_ty,
            gradient_ty: other_ty,
        },
    ]));
    let relation = AirCompanionRelation {
        selected_inputs: inputs,
        selected_outputs: Box::leak(Box::new([AirCompanionSelectedOutput {
            position: 0,
            ty: tensor_ty,
            upstream_gradient_ty: tensor_ty,
        }])),
        return_ty: tensor_ty,
        ..valid_relation()
    };

    assert_static_type_error(&types, relation, "rhs input");
}

#[test]
fn same_shape_transform_rejects_heterogeneous_output_type() {
    let (types, tensor_ty, other_ty) = heterogeneous_types();
    let relation = AirCompanionRelation {
        selected_inputs: Box::leak(Box::new([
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
        ])),
        selected_outputs: Box::leak(Box::new([AirCompanionSelectedOutput {
            position: 0,
            ty: other_ty,
            upstream_gradient_ty: other_ty,
        }])),
        return_ty: tensor_ty,
        ..valid_relation()
    };

    assert_static_type_error(&types, relation, "selected output");
}

#[test]
fn same_shape_transform_rejects_heterogeneous_upstream_gradient_type() {
    let (types, tensor_ty, other_ty) = heterogeneous_types();
    let relation = AirCompanionRelation {
        selected_inputs: Box::leak(Box::new([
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
        ])),
        selected_outputs: Box::leak(Box::new([AirCompanionSelectedOutput {
            position: 0,
            ty: other_ty,
            upstream_gradient_ty: other_ty,
        }])),
        return_ty: tensor_ty,
        ..valid_relation()
    };

    assert_static_type_error(&types, relation, "upstream gradient");
}

#[test]
fn same_shape_transform_rejects_heterogeneous_return_type() {
    let (types, _tensor_ty, other_ty) = heterogeneous_types();
    let relation = AirCompanionRelation {
        return_ty: other_ty,
        ..valid_relation()
    };

    let errors = prove_same_shape_elementwise_companion(
        relation,
        &types,
        &air_same_shape_derivative_oracle_cases()[0],
        symbols(),
        test_span(),
    )
    .expect_err("heterogeneous return type should fail");
    assert!(
        errors.iter().any(|error| matches!(
            error.kind,
            AirSameShapeTransformFailureKind::InvalidCompanionRelation
        ) && error.detail.contains("return type mismatch")),
        "missing return type mismatch error in {errors:?}",
    );
}

#[test]
fn same_shape_transform_non_claims_exclude_broad_pipeline_and_runtime_scope() {
    for claim in [
        AirSameShapeTransformNonClaimKind::BroadAutodiffTransform,
        AirSameShapeTransformNonClaimKind::SourcePipelineIntegration,
        AirSameShapeTransformNonClaimKind::AirToMirLowering,
        AirSameShapeTransformNonClaimKind::RuntimeAutograd,
        AirSameShapeTransformNonClaimKind::DeviceExecution,
        AirSameShapeTransformNonClaimKind::PytorchParity,
        AirSameShapeTransformNonClaimKind::TrainingLoop,
    ] {
        assert!(
            air_same_shape_transform_non_claims()
                .iter()
                .any(|row| row.claim == claim),
            "missing same-shape transform non-claim {}",
            claim.label()
        );
    }
}

#[test]
fn same_shape_transform_links_relation_and_oracle_packets() {
    assert!(
        air_companion_relation_failure_rows()
            .iter()
            .any(|row| row.evidence.contains("air-companion-relation-metadata"))
    );
    assert!(!air_same_shape_derivative_oracle_cases().is_empty());

    let relation_row = air_same_shape_transform_failure_rows()
        .iter()
        .find(|row| row.kind == AirSameShapeTransformFailureKind::InvalidCompanionRelation)
        .expect("missing relation row");
    assert!(
        relation_row
            .evidence
            .contains("validate_companion_relation")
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

fn symbols() -> AirSameShapeTransformSymbols {
    AirSameShapeTransformSymbols {
        companion_name: Symbol(1),
        lhs_name: Symbol(2),
        rhs_name: Symbol(3),
        upstream_name: Symbol(4),
    }
}

fn heterogeneous_types() -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let rows = types.intern_index(IndexExpr::Literal(2));
    let cols = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let other_ty = types.tensor_with_shape(f64_ty, shape);
    (types, tensor_ty, other_ty)
}

fn assert_static_type_error(
    types: &TypeTable,
    relation: AirCompanionRelation,
    expected_detail: &str,
) {
    let oracle = &air_same_shape_derivative_oracle_cases()[0];
    let errors =
        prove_same_shape_elementwise_companion(relation, types, oracle, symbols(), test_span())
            .expect_err("heterogeneous same-shape relation should fail");
    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::StaticTypeMismatch,
    );
    assert!(
        errors.iter().any(|error| {
            error.kind == AirSameShapeTransformFailureKind::StaticTypeMismatch
                && error.detail.contains(expected_detail)
        }),
        "missing static type mismatch detail {expected_detail:?} in {errors:?}"
    );
}

fn assert_has_error(errors: &[AirSameShapeTransformError], kind: AirSameShapeTransformFailureKind) {
    assert!(
        errors.iter().any(|error| error.kind == kind),
        "missing same-shape transform error {} in {errors:?}",
        kind.label()
    );
}

// ── Reduction companion end-to-end tests ──────────────────────────────

fn redux_types() -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim, dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    (types, tensor_ty, f32_ty)
}

fn redux_valid_relation(
    types: &mut TypeTable,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
) -> AirCompanionRelation {
    let tuple_ty = types.tuple(vec![tensor_ty]);
    let inputs = Box::leak(Box::new([AirCompanionSelectedInput {
        source: DefId(11),
        position: 0,
        ty: tensor_ty,
        gradient_ty: tensor_ty,
    }]));
    let outputs = Box::leak(Box::new([AirCompanionSelectedOutput {
        position: 0,
        ty: scalar_ty,
        upstream_gradient_ty: scalar_ty,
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
            case_family: "reduction",
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    }
}

#[test]
fn reduction_companion_proof_emits_valid_companion_for_sum_and_mean() {
    for oracle in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        matches!(
            c.op,
            AirSameShapeDerivativeOracleOp::Sum | AirSameShapeDerivativeOracleOp::Mean
        )
    }) {
        let (mut types, tensor_ty, scalar_ty) = redux_types();
        let relation = redux_valid_relation(&mut types, tensor_ty, scalar_ty);
        let proof = prove_reduction_companion(relation, &types, oracle, symbols(), test_span())
            .expect("reduction transform proof");

        assert_eq!(proof.relation.companion, DefId(2));
        assert_eq!(proof.oracle_case, oracle.name);
        assert_eq!(proof.function.source, DefId(2));
        // Reduction companion has 2 params: lhs + upstream.
        assert_eq!(proof.function.params.len(), 2);
        assert_eq!(proof.expected_output, oracle.expected_output);
        assert_eq!(proof.expected_lhs_gradient, oracle.expected_lhs_grad);
        // Reduction has no rhs gradient (empty).
        assert!(proof.expected_rhs_gradient.is_empty());

        let dump = dump_program(&AirProgram {
            functions: vec![proof.function.clone()],
        });
        assert!(dump.contains("tensor."));
        assert!(dump.contains("result"));
    }
}

#[test]
fn reduction_companion_full_proof_chain() {
    for oracle in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        matches!(
            c.op,
            AirSameShapeDerivativeOracleOp::Sum | AirSameShapeDerivativeOracleOp::Mean
        )
    }) {
        let (mut types, tensor_ty, scalar_ty) = redux_types();
        let relation = redux_valid_relation(&mut types, tensor_ty, scalar_ty);
        let transform = prove_reduction_companion(relation, &types, oracle, symbols(), test_span())
            .expect("reduction transform proof");

        let mir_validation = validate_generated_backward_to_mir(&transform, &types)
            .expect("AIR-to-MIR validation proof");
        let result_contract =
            validate_mir_backward_result_contract(&mir_validation, &transform.relation, &types)
                .expect("MIR backward result contract");

        let eligibility =
            air_gradient_check_eligibility_witness().expect("gradient check eligibility");

        let admission = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
            generated_differentiable_eligibility: Some(&eligibility),
            transform: Some(&transform),
            mir_validation: Some(&mir_validation),
            result_contract: Some(&result_contract),
        })
        .expect("gradient check admission");

        assert_eq!(admission.oracle_case, oracle.name);
        assert_eq!(admission.oracle_packet, AIR_GRADIENT_CHECK_ORACLE_PACKET);
        assert_eq!(admission.oracle_case_family, "reduction");
    }
}

#[test]
fn reduction_companion_gradient_body_uses_fill_broadcast() {
    for oracle in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        matches!(
            c.op,
            AirSameShapeDerivativeOracleOp::Sum | AirSameShapeDerivativeOracleOp::Mean
        )
    }) {
        let (mut types, tensor_ty, scalar_ty) = redux_types();
        let relation = redux_valid_relation(&mut types, tensor_ty, scalar_ty);
        let proof = prove_reduction_companion(relation, &types, oracle, symbols(), test_span())
            .expect("reduction transform proof");

        // Verify the gradient computation uses Fill (broadcast via reple).
        let bindings = &proof.function.body.bindings;
        let has_fill = bindings.iter().any(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        });
        assert!(
            has_fill,
            "reduction companion {name} must use Fill for broadcasting",
            name = oracle.name
        );
    }
}

// ── MatMul companion end-to-end tests ─────────────────────────────────

fn mm_types() -> TypeTable {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let rows = types.intern_index(IndexExpr::Literal(2));
    let cols = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    types.tensor_with_shape(f32_ty, shape);
    types
}

fn mm_tensor_ty(types: &TypeTable) -> TypeId {
    // TypeId is a u32-by-design id; this helper returns the just-interned
    // tensor type, and test type tables stay far below u32::MAX.
    #[expect(clippy::cast_possible_truncation)]
    let id = (types.type_count() - 1) as u32;
    TypeId(id)
}

fn mm_valid_relation(types: &mut TypeTable) -> AirCompanionRelation {
    let ty = mm_tensor_ty(types);
    let tuple_ty = types.tuple(vec![ty, ty]);
    let inputs = Box::leak(Box::new([
        AirCompanionSelectedInput {
            source: DefId(11),
            position: 0,
            ty,
            gradient_ty: ty,
        },
        AirCompanionSelectedInput {
            source: DefId(12),
            position: 1,
            ty,
            gradient_ty: ty,
        },
    ]));
    let outputs = Box::leak(Box::new([AirCompanionSelectedOutput {
        position: 0,
        ty,
        upstream_gradient_ty: ty,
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
            case_family: "matmul",
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    }
}

#[test]
fn matmul_companion_full_proof_chain() {
    let mut types = mm_types();
    let relation = mm_valid_relation(&mut types);
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|c| matches!(c.op, AirSameShapeDerivativeOracleOp::MatMul))
        .expect("matmul oracle case must exist");

    let transform = prove_matmul_companion(relation, &types, oracle, symbols(), test_span())
        .expect("matmul transform proof");

    assert_eq!(transform.oracle_case, oracle.name);
    assert_eq!(transform.expected_output, oracle.expected_output);
    assert_eq!(transform.expected_lhs_gradient, oracle.expected_lhs_grad);
    assert_eq!(transform.expected_rhs_gradient, oracle.expected_rhs_grad);

    let mir_validation = validate_generated_backward_to_mir(&transform, &types)
        .expect("AIR-to-MIR validation proof");
    let result_contract =
        validate_mir_backward_result_contract(&mir_validation, &transform.relation, &types)
            .expect("MIR backward result contract");

    let eligibility = air_gradient_check_eligibility_witness().expect("gradient check eligibility");

    let admission = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect("gradient check admission");

    assert_eq!(admission.oracle_case, oracle.name);
    assert_eq!(admission.oracle_packet, AIR_GRADIENT_CHECK_ORACLE_PACKET);
    assert_eq!(admission.oracle_case_family, "matmul");
}

#[test]
fn matmul_companion_emits_transpose_and_matmul_ops() {
    let mut types = mm_types();
    let relation = mm_valid_relation(&mut types);
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|c| matches!(c.op, AirSameShapeDerivativeOracleOp::MatMul))
        .expect("matmul oracle case must exist");

    let proof = prove_matmul_companion(relation, &types, oracle, symbols(), test_span())
        .expect("matmul transform proof");

    // Verify the companion uses Transpose and MatMul in its body.
    let bindings = &proof.function.body.bindings;
    let has_transpose = bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Transpose,
                ..
            }
        )
    });
    let has_matmul = bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::MatMul,
                ..
            }
        )
    });
    assert!(has_transpose, "matmul companion must use Transpose");
    assert!(has_matmul, "matmul companion must use MatMul");
}

// ── Shaper companion end-to-end tests ─────────────────────────────────

fn shaper_types() -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let rows = types.intern_index(IndexExpr::Literal(2));
    let cols = types.intern_index(IndexExpr::Literal(3));
    let shape_2x3 = types.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    let shape_3x2 = types.intern_index(IndexExpr::Tuple(vec![cols, rows]));
    let input_ty = types.tensor_with_shape(f32_ty, shape_2x3);
    let output_ty = types.tensor_with_shape(f32_ty, shape_3x2);
    (types, input_ty, output_ty)
}

fn shaper_valid_relation(input_ty: TypeId, output_ty: TypeId) -> AirCompanionRelation {
    let inputs = Box::leak(Box::new([AirCompanionSelectedInput {
        source: DefId(11),
        position: 0,
        ty: input_ty,
        gradient_ty: input_ty,
    }]));
    let outputs = Box::leak(Box::new([AirCompanionSelectedOutput {
        position: 0,
        ty: output_ty,
        upstream_gradient_ty: output_ty,
    }]));

    AirCompanionRelation {
        primal: DefId(1),
        companion: DefId(2),
        derivative: AirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: inputs,
        selected_outputs: outputs,
        return_ty: input_ty,
        oracle: AirCompanionOracleRef {
            packet: "air-same-shape-derivative-oracle",
            case_family: "shaper",
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    }
}

#[test]
fn shaper_companion_proof_emits_valid_companion_for_transpose_and_reshape() {
    for oracle in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        matches!(
            c.op,
            AirSameShapeDerivativeOracleOp::Transpose | AirSameShapeDerivativeOracleOp::Reshape
        )
    }) {
        let (types, input_ty, output_ty) = shaper_types();
        let relation = shaper_valid_relation(input_ty, output_ty);
        let proof = prove_shaper_companion(relation, &types, oracle, symbols(), test_span())
            .expect("shaper transform proof");

        assert_eq!(proof.relation.companion, DefId(2));
        assert_eq!(proof.oracle_case, oracle.name);
        assert_eq!(proof.function.source, DefId(2));
        // Shaper companion has 2 params: lhs + upstream.
        assert_eq!(proof.function.params.len(), 2);
        assert_eq!(proof.expected_output, oracle.expected_output);
        assert_eq!(proof.expected_lhs_gradient, oracle.expected_lhs_grad);
        // Shaper has no rhs gradient (empty).
        assert!(proof.expected_rhs_gradient.is_empty());

        let dump = dump_program(&AirProgram {
            functions: vec![proof.function.clone()],
        });
        assert!(dump.contains("tensor."));
        assert!(dump.contains("result"));
    }
}

#[test]
fn transpose_companion_uses_transpose_op() {
    let (types, input_ty, output_ty) = shaper_types();
    let relation = shaper_valid_relation(input_ty, output_ty);
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|c| matches!(c.op, AirSameShapeDerivativeOracleOp::Transpose))
        .expect("transpose oracle case must exist");

    let proof = prove_shaper_companion(relation, &types, oracle, symbols(), test_span())
        .expect("transpose transform proof");

    // Transpose companion body:
    //   output  = transpose(lhs)     [value 2]
    //   lhs_grad = transpose(upstream) [value 3]
    //   result   = (lhs_grad)         [value 5]
    let bindings = &proof.function.body.bindings;
    let transpose_count = bindings
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Transpose,
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        transpose_count, 2,
        "transpose companion must have two Transpose ops"
    );

    // First transpose: transpose(lhs)
    assert_eq!(
        bindings.first().expect("first binding").expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Transpose,
            args: vec![AirValueId(0)]
        }
    );
}

#[test]
fn reshape_companion_uses_reshape_op_with_shape_array() {
    let (types, input_ty, output_ty) = shaper_types();
    let relation = shaper_valid_relation(input_ty, output_ty);
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|c| matches!(c.op, AirSameShapeDerivativeOracleOp::Reshape))
        .expect("forma oracle case must exist");

    let proof = prove_shaper_companion(relation, &types, oracle, symbols(), test_span())
        .expect("forma transform proof");

    // Forma companion body (shape [2, 3]):
    //   dim0 = Literal(2)                               [value 7]
    //   dim1 = Literal(3)                               [value 8]
    //   shape = Array([7, 8])                            [value 6]
    //   output  = forma(lhs, shape)                      [value 2]
    //   lhs_grad = forma(upstream, shape)                [value 3]
    //   result  = (lhs_grad)                             [value 5]
    let bindings = &proof.function.body.bindings;

    // First two bindings: dimension literals
    assert_eq!(
        bindings[0].expr,
        AirExpr::Literal(AirLiteral::Int(2)),
        "first binding must be literal dim 2"
    );
    assert_eq!(
        bindings[1].expr,
        AirExpr::Literal(AirLiteral::Int(3)),
        "second binding must be literal dim 3"
    );
    // Third binding: shape array
    assert_eq!(
        bindings[2].expr,
        AirExpr::Array(vec![AirValueId(7), AirValueId(8)]),
        "third binding must be the shape array [2, 3]"
    );

    // Fourth binding: forma(lhs, shape)
    assert_eq!(
        bindings[3].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Reshape,
            args: vec![AirValueId(0), AirValueId(6)]
        }
    );
    // Fifth binding: forma(upstream, shape)
    assert_eq!(
        bindings[4].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Reshape,
            args: vec![AirValueId(1), AirValueId(6)]
        }
    );
}

#[test]
fn shaper_companion_rejects_invalid_family() {
    let (types, input_ty, output_ty) = shaper_types();
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|c| matches!(c.op, AirSameShapeDerivativeOracleOp::Transpose))
        .expect("transpose oracle case must exist");
    let relation = AirCompanionRelation {
        oracle: AirCompanionOracleRef {
            packet: "air-same-shape-derivative-oracle",
            case_family: "same_shape_elementwise",
        },
        ..shaper_valid_relation(input_ty, output_ty)
    };

    let errors = prove_shaper_companion(relation, &types, oracle, symbols(), test_span())
        .expect_err("wrong family");
    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::OracleFamilyMismatch,
    );
}

#[test]
fn shaper_companion_rejects_wrong_arity() {
    let (types, input_ty, output_ty) = shaper_types();
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|c| matches!(c.op, AirSameShapeDerivativeOracleOp::Transpose))
        .expect("transpose oracle case must exist");
    let inputs: &[AirCompanionSelectedInput] = Box::leak(Box::new([
        AirCompanionSelectedInput {
            source: DefId(11),
            position: 0,
            ty: input_ty,
            gradient_ty: input_ty,
        },
        AirCompanionSelectedInput {
            source: DefId(12),
            position: 1,
            ty: input_ty,
            gradient_ty: input_ty,
        },
    ]));
    let relation = AirCompanionRelation {
        selected_inputs: inputs,
        ..shaper_valid_relation(input_ty, output_ty)
    };

    let errors = prove_shaper_companion(relation, &types, oracle, symbols(), test_span())
        .expect_err("wrong arity");
    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::BoundaryArityMismatch,
    );
}

// ── Symbolic (Param-dims) companion proof tests (unit-3C) ────────────

/// Build a `TypeTable` with `tensor<f32, [Param R, Param C]>` plus the
/// `f32` scalar used as the reduction output type.
fn symbolic_rc_types() -> (TypeTable, TypeId, TypeId, IndexId) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(20)));
    let dim_c = types.intern_index(IndexExpr::Param(Symbol(21)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    (types, tensor_ty, f32_ty, shape)
}

fn symbolic_elementwise_relation(types: &mut TypeTable, tensor_ty: TypeId) -> AirCompanionRelation {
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
            case_family: AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY,
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    }
}

fn symbolic_reduction_relation(
    types: &mut TypeTable,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
) -> AirCompanionRelation {
    let tuple_ty = types.tuple(vec![tensor_ty]);
    let inputs = Box::leak(Box::new([AirCompanionSelectedInput {
        source: DefId(11),
        position: 0,
        ty: tensor_ty,
        gradient_ty: tensor_ty,
    }]));
    let outputs = Box::leak(Box::new([AirCompanionSelectedOutput {
        position: 0,
        ty: scalar_ty,
        upstream_gradient_ty: scalar_ty,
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
            case_family: AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY,
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    }
}

fn symbolic_elementwise_cases() -> impl Iterator<Item = &'static AirSameShapeDerivativeSymbolicCase>
{
    air_same_shape_derivative_symbolic_cases()
        .iter()
        .filter(|c| {
            matches!(
                c.op(),
                AirSameShapeDerivativeOracleOp::Add
                    | AirSameShapeDerivativeOracleOp::Sub
                    | AirSameShapeDerivativeOracleOp::Mul
                    | AirSameShapeDerivativeOracleOp::Div
                    | AirSameShapeDerivativeOracleOp::Neg
                    | AirSameShapeDerivativeOracleOp::Exp
                    | AirSameShapeDerivativeOracleOp::Log
                    | AirSameShapeDerivativeOracleOp::Relu
                    | AirSameShapeDerivativeOracleOp::Sqrt
            )
        })
}

#[test]
fn symbolic_same_shape_elementwise_proof_emits_valid_companion_for_param_types() {
    for symbolic_case in symbolic_elementwise_cases() {
        let (mut types, tensor_ty, _scalar_ty, shape) = symbolic_rc_types();
        let bool_ty = types.primitive(Primitive::Bool);
        let _ = types.tensor_with_shape(bool_ty, shape);
        let relation = symbolic_elementwise_relation(&mut types, tensor_ty);
        let proof = prove_symbolic_same_shape_elementwise_companion(
            relation,
            &types,
            symbolic_case,
            symbols(),
            test_span(),
        )
        .expect("symbolic same-shape transform proof");

        assert_eq!(proof.relation.companion, DefId(2));
        assert_eq!(proof.oracle_case, symbolic_case.name);
        assert_eq!(proof.function.source, DefId(2));
        // The companion's boundary types are the Param-shaped tensor.
        assert_eq!(proof.function.params.len(), 3);
        assert!(
            proof
                .function
                .params
                .iter()
                .all(|param| param.ty == tensor_ty)
        );
        // Numeric expectations come from the concrete twin (evidence stays
        // concrete; only the shape equation generalizes).
        assert_eq!(
            proof.expected_output,
            symbolic_case.numeric_twin.expected_output
        );
        assert_eq!(
            proof.expected_lhs_gradient,
            symbolic_case.numeric_twin.expected_lhs_grad
        );
        assert_eq!(
            proof.expected_rhs_gradient,
            symbolic_case.numeric_twin.expected_rhs_grad
        );

        let dump = dump_program(&AirProgram {
            functions: vec![proof.function.clone()],
        });
        assert!(dump.contains("tensor."));
        assert!(dump.contains("result"));
    }
}

#[test]
fn symbolic_same_shape_proof_rejects_literal_boundary_types() {
    // The shape equation must not silently accept literal boundary types:
    // a [2,2] literal relation named as the symbolic family fails the
    // shape-symbolic static type contract (StaticTypeMismatch is a
    // shape-equation mismatch, never "any type accepted").
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim, dim]));
    let literal_tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let relation = symbolic_elementwise_relation(&mut types, literal_tensor_ty);
    let symbolic_case = symbolic_elementwise_cases().next().expect("symbolic cases");

    let errors = prove_symbolic_same_shape_elementwise_companion(
        relation,
        &types,
        symbolic_case,
        symbols(),
        test_span(),
    )
    .expect_err("literal boundary types must fail the symbolic shape equation");

    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::StaticTypeMismatch,
    );
}

#[test]
fn symbolic_same_shape_proof_rejects_concrete_oracle_family() {
    // The symbolic proof admits only the symbolic family — the concrete
    // family is pinned by the literal proof path, not weakened here.
    let (mut types, tensor_ty, _scalar_ty, _shape) = symbolic_rc_types();
    let relation = AirCompanionRelation {
        oracle: AirCompanionOracleRef {
            packet: "air-same-shape-derivative-oracle",
            case_family: "same_shape_elementwise",
        },
        ..symbolic_elementwise_relation(&mut types, tensor_ty)
    };
    let symbolic_case = symbolic_elementwise_cases().next().expect("symbolic cases");

    let errors = prove_symbolic_same_shape_elementwise_companion(
        relation,
        &types,
        symbolic_case,
        symbols(),
        test_span(),
    )
    .expect_err("concrete family must not admit the symbolic proof");

    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::OracleFamilyMismatch,
    );
}

#[test]
fn symbolic_reduction_proof_emits_valid_companion_for_sum_and_mean() {
    for symbolic_case in air_same_shape_derivative_symbolic_cases()
        .iter()
        .filter(|c| {
            matches!(
                c.op(),
                AirSameShapeDerivativeOracleOp::Sum | AirSameShapeDerivativeOracleOp::Mean
            )
        })
    {
        let (mut types, tensor_ty, scalar_ty, shape) = symbolic_rc_types();
        let relation = symbolic_reduction_relation(&mut types, tensor_ty, scalar_ty);
        let proof = prove_symbolic_reduction_companion(
            relation,
            &types,
            symbolic_case,
            symbols(),
            test_span(),
        )
        .expect("symbolic reduction transform proof");

        assert_eq!(proof.relation.companion, DefId(2));
        assert_eq!(proof.oracle_case, symbolic_case.name);
        // Reduction companion has 2 params: lhs + upstream.
        assert_eq!(proof.function.params.len(), 2);
        assert_eq!(
            proof.expected_output,
            symbolic_case.numeric_twin.expected_output
        );
        assert_eq!(
            proof.expected_lhs_gradient,
            symbolic_case.numeric_twin.expected_lhs_grad
        );
        assert!(proof.expected_rhs_gradient.is_empty());

        // Mean's N divisor is the symbolic ShapeSize term over the input
        // shape; Sum's companion has no N term at all.
        let n_bindings: Vec<_> = proof
            .function
            .body
            .bindings
            .iter()
            .filter(|binding| binding.value == REDUX_N_VALUE)
            .collect();
        if symbolic_case.op() == AirSameShapeDerivativeOracleOp::Mean {
            assert_eq!(n_bindings.len(), 1, "mean companion must bind N");
            assert!(
                matches!(
                    &n_bindings[0].expr,
                    AirExpr::ShapeSize {
                        shape: n_shape,
                        axis: None
                    } if *n_shape == shape
                ),
                "mean N must be the ShapeSize term over the input shape, got {:?}",
                n_bindings[0].expr
            );
        } else {
            assert!(
                n_bindings.is_empty(),
                "sum companion must not bind an N term"
            );
        }

        let dump = dump_program(&AirProgram {
            functions: vec![proof.function.clone()],
        });
        assert!(dump.contains("tensor."));
        assert!(dump.contains("result"));
    }
}

#[test]
fn symbolic_reduction_proof_reports_wrong_boundary_arity_without_panicking() {
    let symbolic_case = air_same_shape_derivative_symbolic_cases()
        .iter()
        .find(|c| c.op() == AirSameShapeDerivativeOracleOp::Mean)
        .expect("symbolic mean case");
    let (mut types, tensor_ty, scalar_ty, _) = symbolic_rc_types();
    let mut relation = symbolic_reduction_relation(&mut types, tensor_ty, scalar_ty);
    relation.selected_inputs = &[];

    let errors =
        prove_symbolic_reduction_companion(relation, &types, symbolic_case, symbols(), test_span())
            .expect_err("missing selected input must fail with a boundary error");

    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::BoundaryArityMismatch,
    );
}

#[test]
fn symbolic_reduction_proof_rejects_literal_input_type() {
    let symbolic_case = air_same_shape_derivative_symbolic_cases()
        .iter()
        .find(|c| c.op() == AirSameShapeDerivativeOracleOp::Mean)
        .expect("symbolic mean case");
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim, dim]));
    let literal_tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let relation = symbolic_reduction_relation(&mut types, literal_tensor_ty, f32_ty);

    let errors =
        prove_symbolic_reduction_companion(relation, &types, symbolic_case, symbols(), test_span())
            .expect_err("literal input type must fail the symbolic reduction shape equation");

    assert_has_error(
        &errors,
        AirSameShapeTransformFailureKind::StaticTypeMismatch,
    );
}
