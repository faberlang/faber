//! Backward AIR to MIR validation for the same-shape elementwise oracle family.
//!
//! Contract: generated backward MIR preserves elementwise gradient shapes.

use crate::test_support::test_span;
use crate::{
    AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY, AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY,
    AirSameShapeDerivativeOracleOp, AirSameShapeTransformSymbols,
    AirToMirBackwardValidationFailureKind, AirToMirBackwardValidationNonClaimKind,
    air_same_shape_derivative_oracle_cases, air_same_shape_derivative_symbolic_cases,
    air_to_mir_backward_validation_failure_rows, air_to_mir_backward_validation_non_claims,
    prove_same_shape_elementwise_companion, prove_symbolic_reduction_companion,
    prove_symbolic_same_shape_elementwise_companion, validate_generated_backward_to_mir,
};
use crate::{AirToMirContext, to_mir_program};
use radix_air::{
    AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY, AirBinding, AirBlock, AirCompanionDerivativeKind,
    AirCompanionOracleRef, AirCompanionRelation, AirCompanionSelectedInput,
    AirCompanionSelectedOutput, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam,
    AirProgram, AirTensorOp, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_mir::MirCollectionOp;
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, TypeId, TypeTable};

#[test]
fn scatter_add_air_to_mir_fails_closed_without_mir_contract() {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let id_ty = types.primitive(Primitive::Int);
    let ids_ty = types.array(id_ty);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let destination_shape = types.intern_index(IndexExpr::Tuple(vec![dim3, dim2]));
    let updates_shape = types.intern_index(IndexExpr::Tuple(vec![dim2, dim2]));
    let destination_ty = types.tensor_with_shape(value_ty, destination_shape);
    let updates_ty = types.tensor_with_shape(value_ty, updates_shape);
    let ids = AirValueId(0);
    let updates = AirValueId(1);
    let result = AirValueId(2);
    let function = AirFunction {
        id: AirFunctionId(0),
        source: DefId(7),
        name: Symbol(7),
        params: vec![
            AirParam {
                value: ids,
                source: DefId(7),
                name: Some(Symbol(8)),
                ty: ids_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: test_span(),
            },
            AirParam {
                value: updates,
                source: DefId(7),
                name: Some(Symbol(9)),
                ty: updates_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: test_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: result,
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::ScatterAdd,
                    args: vec![ids, updates],
                },
                ty: destination_ty,
                span: test_span(),
                role: AirOriginRole::Primal,
            }],
            Some(result),
            test_span(),
        ),
        return_ty: destination_ty,
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let errors = to_mir_program(
        &AirProgram {
            functions: vec![function],
        },
        &AirToMirContext::new(),
    )
    .expect_err("AIR-only ScatterAdd must not lower to MIR");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "air_to_mir_scatter_add_ids_unresolved"),
        "expected the scatter_add unresolved-ids fail-closed issue, got {errors:?}"
    );
}

#[test]
fn generated_backward_air_relowers_to_valid_mir_for_same_shape_family() {
    for oracle in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        // Skip zero-edge-case oracle cases that use non-[2,2] shapes;
        // this test uses a fixed [2,2] type layout.
        let shape_ok = c.shape.len() == 2 && c.shape[0] == 2 && c.shape[1] == 2;
        shape_ok
            && matches!(
                c.op,
                AirSameShapeDerivativeOracleOp::Add
                    | AirSameShapeDerivativeOracleOp::Sub
                    | AirSameShapeDerivativeOracleOp::Mul
                    | AirSameShapeDerivativeOracleOp::Div
                    | AirSameShapeDerivativeOracleOp::Neg
            )
    }) {
        let mut types = proof_types();
        let relation = valid_relation(&mut types);
        let transform = prove_same_shape_elementwise_companion(
            relation,
            &types,
            oracle,
            symbols(),
            test_span(),
        )
        .expect("same-shape transform proof");

        let proof = validate_generated_backward_to_mir(&transform, &types)
            .expect("AIR-to-MIR validation proof");

        assert_eq!(proof.oracle_case, oracle.name);
        assert_eq!(proof.companion_function_count, 1);
        let expected_statement_count = match oracle.op {
            AirSameShapeDerivativeOracleOp::Div => 7,
            // Neg is unary: the rhs gradient is a true zero (Fill(rhs, 0.0)),
            // adding a zero-literal and a Fill binding on top of output +
            // lhs gradient + result.
            AirSameShapeDerivativeOracleOp::Neg => 5,
            _ => 4,
        };
        assert_eq!(proof.mir_statement_count, expected_statement_count);
        assert_eq!(proof.tuple_constructs, 1);
        assert!(proof.returns_result);
        assert_eq!(proof.mir.functions[0].source, Some(DefId(2)));
    }
}

#[test]
fn generated_backward_mir_facts_preserve_elementwise_gradient_shape() {
    for oracle in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        let shape_ok = c.shape.len() == 2 && c.shape[0] == 2 && c.shape[1] == 2;
        shape_ok
            && matches!(
                c.op,
                AirSameShapeDerivativeOracleOp::Add
                    | AirSameShapeDerivativeOracleOp::Sub
                    | AirSameShapeDerivativeOracleOp::Mul
                    | AirSameShapeDerivativeOracleOp::Div
                    | AirSameShapeDerivativeOracleOp::Neg
            )
    }) {
        let mut types = proof_types();
        let transform = prove_same_shape_elementwise_companion(
            valid_relation(&mut types),
            &types,
            oracle,
            symbols(),
            test_span(),
        )
        .expect("same-shape transform proof");
        let proof = validate_generated_backward_to_mir(&transform, &types)
            .expect("AIR-to-MIR validation proof");

        match oracle.op {
            AirSameShapeDerivativeOracleOp::Add => {
                assert_eq!(proof.tensor_runtime_calls, vec![MirCollectionOp::TensorAdd]);
                assert_eq!(proof.unary_negations, 0);
            }
            AirSameShapeDerivativeOracleOp::Sub => {
                assert_eq!(
                    proof.tensor_runtime_calls,
                    vec![MirCollectionOp::TensorSub, MirCollectionOp::TensorNeg]
                );
                assert_eq!(proof.unary_negations, 0);
            }
            AirSameShapeDerivativeOracleOp::Mul => {
                assert_eq!(
                    proof.tensor_runtime_calls,
                    vec![
                        MirCollectionOp::TensorMul,
                        MirCollectionOp::TensorMul,
                        MirCollectionOp::TensorMul
                    ]
                );
                assert_eq!(proof.unary_negations, 0);
            }
            AirSameShapeDerivativeOracleOp::Div => {
                assert_eq!(
                    proof.tensor_runtime_calls,
                    vec![
                        MirCollectionOp::TensorMul,
                        MirCollectionOp::TensorMul,
                        MirCollectionOp::TensorDiv,
                        MirCollectionOp::TensorDiv,
                        MirCollectionOp::TensorDiv,
                        MirCollectionOp::TensorNeg
                    ]
                );
                assert_eq!(proof.unary_negations, 0);
            }
            AirSameShapeDerivativeOracleOp::Neg => {
                assert_eq!(
                    proof.tensor_runtime_calls,
                    vec![
                        MirCollectionOp::TensorNeg,
                        MirCollectionOp::TensorNeg,
                        // Unary rhs gradient is a true zero: Fill(rhs, 0.0).
                        MirCollectionOp::TensorFill
                    ]
                );
                assert_eq!(proof.unary_negations, 0);
            }
            AirSameShapeDerivativeOracleOp::Exp => {
                assert_eq!(proof.tensor_runtime_calls, vec![MirCollectionOp::TensorMul]);
                assert_eq!(proof.unary_negations, 0);
            }
            AirSameShapeDerivativeOracleOp::Log => {
                assert_eq!(proof.tensor_runtime_calls, vec![MirCollectionOp::TensorDiv]);
                assert_eq!(proof.unary_negations, 0);
            }
            AirSameShapeDerivativeOracleOp::Sum
            | AirSameShapeDerivativeOracleOp::Mean
            | AirSameShapeDerivativeOracleOp::MatMul
            | AirSameShapeDerivativeOracleOp::Transpose
            | AirSameShapeDerivativeOracleOp::Reshape
            | AirSameShapeDerivativeOracleOp::Relu
            | AirSameShapeDerivativeOracleOp::Sqrt => {
                // Filtered out above; match arm kept for exhaustiveness.
            }
        }
    }
}

#[test]
fn air_to_mir_backward_failure_rows_cover_required_validation_gates() {
    for kind in [
        AirToMirBackwardValidationFailureKind::MissingTransformProof,
        AirToMirBackwardValidationFailureKind::AirToMirRelowerFailure,
        AirToMirBackwardValidationFailureKind::MirValidationFailure,
        AirToMirBackwardValidationFailureKind::MissingTensorRuntimeCall,
        AirToMirBackwardValidationFailureKind::MissingTupleConstruct,
        AirToMirBackwardValidationFailureKind::MissingReturn,
        AirToMirBackwardValidationFailureKind::TargetOrRuntimeLeakage,
    ] {
        let row = air_to_mir_backward_validation_failure_rows()
            .iter()
            .find(|row| row.kind == kind)
            .unwrap_or_else(|| {
                panic!(
                    "missing AIR-to-MIR backward failure row for {}",
                    kind.label()
                )
            });
        assert!(!row.requirement.is_empty());
        assert!(!row.evidence.is_empty());
    }
}

#[test]
fn air_to_mir_backward_non_claims_exclude_runtime_device_and_training_scope() {
    for claim in [
        AirToMirBackwardValidationNonClaimKind::SourcePipelineIntegration,
        AirToMirBackwardValidationNonClaimKind::BroadAutodiffTransform,
        AirToMirBackwardValidationNonClaimKind::BackendEmission,
        AirToMirBackwardValidationNonClaimKind::RuntimeAutograd,
        AirToMirBackwardValidationNonClaimKind::DeviceExecution,
        AirToMirBackwardValidationNonClaimKind::PytorchParity,
        AirToMirBackwardValidationNonClaimKind::TrainingLoop,
    ] {
        assert!(
            air_to_mir_backward_validation_non_claims()
                .iter()
                .any(|row| row.claim == claim),
            "missing AIR-to-MIR backward non-claim {}",
            claim.label()
        );
    }
}

#[test]
fn air_to_mir_backward_proof_links_transform_and_mir_validation_boundaries() {
    let relower = air_to_mir_backward_validation_failure_rows()
        .iter()
        .find(|row| row.kind == AirToMirBackwardValidationFailureKind::AirToMirRelowerFailure)
        .expect("relower row");
    assert!(relower.evidence.contains("to_mir_program"));

    let validation = air_to_mir_backward_validation_failure_rows()
        .iter()
        .find(|row| row.kind == AirToMirBackwardValidationFailureKind::MirValidationFailure)
        .expect("validation row");
    assert!(validation.evidence.contains("validate_program"));
}

fn proof_types() -> TypeTable {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim, dim]));
    types.tensor_with_shape(f32_ty, shape);
    types
}

fn tensor_ty(types: &TypeTable) -> radix_types::TypeId {
    // TypeId is a u32-by-design id; this helper returns the just-interned
    // tensor type, and test type tables stay far below u32::MAX.
    #[expect(clippy::cast_possible_truncation)]
    let id = (types.type_count() - 1) as u32;
    radix_types::TypeId(id)
}

fn valid_relation(types: &mut TypeTable) -> AirCompanionRelation {
    let ty = tensor_ty(types);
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
            case_family: "same_shape_elementwise",
        },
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

// ── Symbolic (Param-dims) re-lower proof (unit-3C) ───────────────────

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

#[test]
fn symbolic_backward_air_relowers_to_valid_mir_for_symbolic_elementwise() {
    for symbolic_case in air_same_shape_derivative_symbolic_cases()
        .iter()
        .filter(|c| {
            matches!(
                c.op(),
                AirSameShapeDerivativeOracleOp::Add
                    | AirSameShapeDerivativeOracleOp::Sub
                    | AirSameShapeDerivativeOracleOp::Mul
                    | AirSameShapeDerivativeOracleOp::Div
                    | AirSameShapeDerivativeOracleOp::Neg
            )
        })
    {
        let (mut types, tensor_ty, _scalar_ty, _shape) = symbolic_rc_types();
        let relation = symbolic_elementwise_relation(&mut types, tensor_ty);
        let transform = prove_symbolic_same_shape_elementwise_companion(
            relation,
            &types,
            symbolic_case,
            symbols(),
            test_span(),
        )
        .expect("symbolic same-shape transform proof");

        let proof = validate_generated_backward_to_mir(&transform, &types)
            .expect("symbolic AIR-to-MIR validation proof");

        assert_eq!(proof.oracle_case, symbolic_case.name);
        assert_eq!(proof.companion_function_count, 1);
        assert_eq!(proof.mir.functions[0].source, Some(DefId(2)));
        assert!(proof.tuple_constructs >= 1);
        assert!(proof.returns_result);
        assert!(!proof.tensor_runtime_calls.is_empty());
        // Elementwise companions carry no symbolic N term.
        assert_eq!(proof.shape_size_constants, 0);
    }
}

#[test]
fn symbolic_reduction_mean_relowers_with_shapesize_constant() {
    let symbolic_case = air_same_shape_derivative_symbolic_cases()
        .iter()
        .find(|c| c.op() == AirSameShapeDerivativeOracleOp::Mean)
        .expect("symbolic mean case");
    let (mut types, tensor_ty, scalar_ty, _shape) = symbolic_rc_types();
    let relation = symbolic_reduction_relation(&mut types, tensor_ty, scalar_ty);
    let transform =
        prove_symbolic_reduction_companion(relation, &types, symbolic_case, symbols(), test_span())
            .expect("symbolic reduction transform proof");

    let proof = validate_generated_backward_to_mir(&transform, &types)
        .expect("symbolic reduction AIR-to-MIR validation proof");

    assert_eq!(proof.companion_function_count, 1);
    assert!(proof.tuple_constructs >= 1);
    assert!(proof.returns_result);
    // Mean backward divides by the symbolic shape-size scalar: the
    // `MirConstant::ShapeSize` form survives the re-lower (OQ6), and the
    // tensor boundary keeps its Mean + Fill runtime calls.
    assert_eq!(proof.shape_size_constants, 1);
    assert!(
        proof
            .tensor_runtime_calls
            .iter()
            .any(|op| matches!(op, MirCollectionOp::TensorMean)),
        "symbolic mean MIR must keep the TensorMean runtime call"
    );
    assert!(
        proof
            .tensor_runtime_calls
            .iter()
            .any(|op| matches!(op, MirCollectionOp::TensorFill)),
        "symbolic mean MIR must keep the TensorFill runtime call"
    );
}
