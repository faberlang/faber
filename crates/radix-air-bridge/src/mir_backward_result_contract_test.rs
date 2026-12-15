//! MIR backward result contract validation and ABI field roles.
//!
//! Contract: the backward pass output conforms to the ordered-gradient-tuple-v0 ABI.

use crate::test_support::test_span;
use crate::{
    AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY, AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY,
    AirMirBackwardResultAbiKind, AirMirBackwardResultContractFailureKind,
    AirMirBackwardResultFieldRole, AirSameShapeDerivativeOracleOp, AirSameShapeTransformSymbols,
    air_mir_backward_result_contract_failure_rows, air_same_shape_derivative_oracle_cases,
    air_same_shape_derivative_symbolic_cases, prove_same_shape_elementwise_companion,
    prove_symbolic_reduction_companion, prove_symbolic_same_shape_elementwise_companion,
    validate_generated_backward_to_mir, validate_mir_backward_result_contract,
};
use radix_air::{
    AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY, AirCompanionBoundaryPosture,
    AirCompanionDerivativeKind, AirCompanionErrorChannel, AirCompanionErrorResultSlot,
    AirCompanionFailedLaneIdentity, AirCompanionOracleRef, AirCompanionRelation,
    AirCompanionSelectedInput, AirCompanionSelectedOutput,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_mir::{
    MirAggregateItem, MirBlockId, MirLocalId, MirOperand, MirPlace, MirProgram, MirStatementKind,
    MirTerminatorKind,
};
use radix_types::TypeId;
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, TypeTable};

#[test]
fn mir_backward_result_contract_names_ordered_gradient_tuple_abi() {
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
        let relation = valid_relation(&mut types);
        let transform = prove_same_shape_elementwise_companion(
            relation,
            &types,
            oracle,
            symbols(),
            test_span(),
        )
        .expect("same-shape transform proof");
        let validation = validate_generated_backward_to_mir(&transform, &types)
            .expect("AIR-to-MIR validation proof");

        let proof = validate_mir_backward_result_contract(&validation, &transform.relation, &types)
            .expect("result-contract proof");

        assert_eq!(proof.oracle_case, oracle.name);
        assert_eq!(
            proof.contract.abi,
            AirMirBackwardResultAbiKind::OrderedGradientTupleV0
        );
        assert_eq!(proof.contract.abi.label(), "ordered-gradient-tuple-v0");
        assert_eq!(proof.tuple_field_count, 2);
        assert!(proof.returned_result);
        assert_eq!(proof.contract.fields.len(), 2);
        assert_eq!(
            proof.contract.fields[0].role,
            AirMirBackwardResultFieldRole::SelectedInputGradient(0)
        );
        assert_eq!(proof.contract.fields[0].input_position, 0);
        assert_eq!(proof.contract.fields[0].source, DefId(11));
        assert_eq!(
            proof.contract.fields[1].role,
            AirMirBackwardResultFieldRole::SelectedInputGradient(1)
        );
        assert_eq!(proof.contract.fields[1].input_position, 1);
        assert_eq!(proof.contract.fields[1].source, DefId(12));
    }
}

#[test]
fn mir_backward_result_contract_failure_rows_cover_result_abi_gates() {
    for kind in [
        AirMirBackwardResultContractFailureKind::MissingValidationProof,
        AirMirBackwardResultContractFailureKind::MissingResultAggregate,
        AirMirBackwardResultContractFailureKind::AmbiguousResultAggregateShape,
        AirMirBackwardResultContractFailureKind::MissingDerivativeResultField,
        AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType,
        AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldIdentity,
        AirMirBackwardResultContractFailureKind::ValidationProofMismatch,
        AirMirBackwardResultContractFailureKind::MissingResultReturn,
        AirMirBackwardResultContractFailureKind::TargetOrRuntimeLeakage,
        AirMirBackwardResultContractFailureKind::MissingBoundaryErrorResultSlot,
        AirMirBackwardResultContractFailureKind::MissingBoundaryFailedLane,
        AirMirBackwardResultContractFailureKind::BoundaryErrorMetadataOnSuccessOnly,
        AirMirBackwardResultContractFailureKind::ContradictoryBoundaryErrorType,
    ] {
        let row = air_mir_backward_result_contract_failure_rows()
            .iter()
            .find(|row| row.kind == kind)
            .unwrap_or_else(|| panic!("missing result-contract failure row for {}", kind.label()));
        assert!(!row.requirement.is_empty());
        assert!(!row.evidence.is_empty());
    }
}

#[test]
fn mir_backward_result_contract_rejects_swapped_gradient_result_fields() {
    let (types, relation, mut validation) = valid_validation_proof();
    let items = result_tuple_items_mut(&mut validation);
    items.swap(0, 1);

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("swapped result fields should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldIdentity));
}

#[test]
fn mir_backward_result_contract_rejects_duplicate_gradient_result_fields() {
    let (types, relation, mut validation) = valid_validation_proof();
    let lhs = result_tuple_items_mut(&mut validation)[0].clone();
    result_tuple_items_mut(&mut validation)[1] = lhs;

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("duplicate result field should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldIdentity));
}

#[test]
fn mir_backward_result_contract_rejects_same_typed_non_gradient_operand() {
    let (types, relation, mut validation) = valid_validation_proof();
    result_tuple_items_mut(&mut validation)[0] =
        MirAggregateItem::Operand(local_operand(MirLocalId(3)));

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("same-typed non-gradient result field should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldIdentity));
}

#[test]
fn mir_backward_result_contract_rejects_missing_derivative_field() {
    let (types, relation, mut validation) = valid_validation_proof();
    let items = result_tuple_items_mut(&mut validation);
    items.pop();

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("missing result field should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::AmbiguousResultAggregateShape));
    assert!(
        errors.iter().any(|error| error.kind
            == AirMirBackwardResultContractFailureKind::MissingDerivativeResultField)
    );
}

#[test]
fn mir_backward_result_contract_rejects_spread_or_ambiguous_tuple_shape() {
    let (types, relation, mut validation) = valid_validation_proof();
    let items = result_tuple_items_mut(&mut validation);
    let operand = match items[1].clone() {
        MirAggregateItem::Operand(operand) => operand,
        MirAggregateItem::Spread(_) => panic!("fixture starts with non-spread operands"),
    };
    items[1] = MirAggregateItem::Spread(operand);

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("spread result field should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::AmbiguousResultAggregateShape));
    assert!(
        errors.iter().any(|error| error.kind
            == AirMirBackwardResultContractFailureKind::MissingDerivativeResultField)
    );
}

#[test]
fn mir_backward_result_contract_rejects_wrong_derivative_field_type() {
    let (types, mut relation, validation) = valid_validation_proof();
    let wrong_ty = types.primitive(Primitive::Int);
    let inputs = Box::leak(Box::new([
        relation.selected_inputs[0],
        AirCompanionSelectedInput {
            gradient_ty: wrong_ty,
            ..relation.selected_inputs[1]
        },
    ]));
    relation.selected_inputs = inputs;

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("wrong derivative field type should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType));
}

#[test]
fn mir_backward_result_contract_rejects_missing_result_return() {
    let (types, relation, mut validation) = valid_validation_proof();
    validation.mir.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Goto(MirBlockId(0));

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("missing result return should fail");

    assert!(errors
        .iter()
        .any(|error| error.kind == AirMirBackwardResultContractFailureKind::MissingResultReturn));
}

#[test]
fn mir_backward_result_contract_rejects_inconsistent_result_returns() {
    let (types, relation, mut validation) = valid_validation_proof();
    let mut alternate_exit = validation.mir.functions[0].blocks[0].clone();
    alternate_exit.id = MirBlockId(1);
    alternate_exit.statements.clear();
    alternate_exit.terminator.kind = MirTerminatorKind::Return(Some(local_operand(MirLocalId(3))));
    validation.mir.functions[0].blocks.push(alternate_exit);

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("every return must return the constructed result aggregate");

    assert!(errors
        .iter()
        .any(|error| error.kind == AirMirBackwardResultContractFailureKind::MissingResultReturn));
}

#[test]
fn mir_backward_result_contract_rejects_relation_companion_mismatch() {
    let (types, mut relation, validation) = valid_validation_proof();
    relation.companion = DefId(99);

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("wrong relation companion should fail");

    assert!(errors.iter().any(
        |error| error.kind == AirMirBackwardResultContractFailureKind::ValidationProofMismatch
    ));
}

#[test]
fn mir_backward_result_contract_rejects_mir_function_source_mismatch() {
    let (types, relation, mut validation) = valid_validation_proof();
    validation.mir.functions[0].source = Some(DefId(99));

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("wrong MIR function source should fail");

    assert!(errors.iter().any(
        |error| error.kind == AirMirBackwardResultContractFailureKind::ValidationProofMismatch
    ));
}

#[test]
fn mir_backward_result_contract_rejects_relation_oracle_family_mismatch() {
    let (types, mut relation, validation) = valid_validation_proof();
    relation.oracle.case_family = "wrong_family";

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("wrong relation oracle family should fail");

    assert!(errors.iter().any(
        |error| error.kind == AirMirBackwardResultContractFailureKind::ValidationProofMismatch
    ));
}

#[test]
fn mir_backward_result_contract_rejects_validation_oracle_case_mismatch() {
    let (types, relation, mut validation) = valid_validation_proof();
    validation.oracle_case = "wrong_case";

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("wrong validation oracle case should fail");

    assert!(errors.iter().any(
        |error| error.kind == AirMirBackwardResultContractFailureKind::ValidationProofMismatch
    ));
}

#[test]
fn mir_backward_result_contract_rejects_empty_proof_with_no_functions() {
    let mut types = proof_types();
    let relation = valid_relation(&mut types);
    let validation = crate::AirToMirBackwardValidationProof {
        mir: MirProgram { functions: vec![] },
        oracle_case: "",
        relation_companion: relation.companion,
        relation_oracle_packet: relation.oracle.packet,
        relation_oracle_case_family: relation.oracle.case_family,
        relation_oracle_case: air_same_shape_derivative_oracle_cases()[0].name,
        gradient_locals: vec![],
        companion_function_count: 0,
        mir_statement_count: 0,
        tensor_runtime_calls: vec![],
        unary_negations: 0,
        tuple_constructs: 0,
        shape_size_constants: 0,
        returns_result: false,
    };

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("empty proof should fail");

    assert!(
        errors
            .iter()
            .any(|error| error.kind
                == AirMirBackwardResultContractFailureKind::MissingValidationProof)
    );
}

// ── Tier 1 boundary error channel (AT1-1) ────────────────────────────

fn failable_error_channel(types: &TypeTable) -> AirCompanionErrorChannel {
    AirCompanionErrorChannel {
        posture: AirCompanionBoundaryPosture::Failable,
        error: Some(AirCompanionErrorResultSlot {
            error_slot: 2,
            error_ty: types.primitive(Primitive::Int),
            failed_lane: Some(AirCompanionFailedLaneIdentity {
                lane_slot: 3,
                lane_ty: types.primitive(Primitive::Bool),
            }),
        }),
    }
}

#[test]
fn mir_backward_result_contract_records_failable_boundary_error_shape() {
    let (types, mut relation, validation) = valid_validation_proof();
    relation.error_channel = failable_error_channel(&types);

    let proof = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect("failable boundary result-contract proof");

    assert_eq!(
        proof.contract.boundary,
        AirCompanionBoundaryPosture::Failable
    );
    let error = proof
        .contract
        .error
        .expect("failable contract records the error slot");
    assert_eq!(error.error_slot, 2);
    assert_eq!(error.error_ty, types.primitive(Primitive::Int));
    assert_eq!(error.failed_lane.lane_slot, 3);
    assert_eq!(error.failed_lane.lane_ty, types.primitive(Primitive::Bool));
    // Ordered gradient fields still validate alongside the error shape.
    assert_eq!(
        proof.contract.abi,
        AirMirBackwardResultAbiKind::OrderedGradientTupleV0
    );
    assert_eq!(proof.contract.fields.len(), 2);
    assert_eq!(
        proof.contract.fields[0].role,
        AirMirBackwardResultFieldRole::SelectedInputGradient(0)
    );
    assert_eq!(
        proof.contract.fields[1].role,
        AirMirBackwardResultFieldRole::SelectedInputGradient(1)
    );
}

#[test]
fn mir_backward_result_contract_records_success_only_boundary_without_error_shape() {
    let (types, relation, validation) = valid_validation_proof();

    let proof = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect("success-only result-contract proof");

    assert_eq!(
        proof.contract.boundary,
        AirCompanionBoundaryPosture::SuccessOnly
    );
    assert!(proof.contract.error.is_none());
    assert_eq!(proof.tuple_field_count, 2);
}

#[test]
fn mir_backward_result_contract_rejects_failable_relation_missing_error_metadata() {
    let (types, mut relation, validation) = valid_validation_proof();
    relation.error_channel = AirCompanionErrorChannel {
        posture: AirCompanionBoundaryPosture::Failable,
        error: None,
    };

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("failable relation without error metadata should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::MissingBoundaryErrorResultSlot));
}

#[test]
fn mir_backward_result_contract_rejects_failable_relation_missing_failed_lane() {
    let (types, mut relation, validation) = valid_validation_proof();
    let error_ty = types.primitive(Primitive::Int);
    relation.error_channel = AirCompanionErrorChannel {
        posture: AirCompanionBoundaryPosture::Failable,
        error: Some(AirCompanionErrorResultSlot {
            error_slot: 2,
            error_ty,
            failed_lane: None,
        }),
    };

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("failable relation without failed-lane identity should fail");

    assert!(
        errors.iter().any(|error| error.kind
            == AirMirBackwardResultContractFailureKind::MissingBoundaryFailedLane)
    );
}

#[test]
fn mir_backward_result_contract_rejects_success_only_relation_with_error_metadata() {
    let (types, mut relation, validation) = valid_validation_proof();
    relation.error_channel = AirCompanionErrorChannel {
        posture: AirCompanionBoundaryPosture::SuccessOnly,
        error: failable_error_channel(&types).error,
    };

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("success-only relation with error metadata should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::BoundaryErrorMetadataOnSuccessOnly));
}

#[test]
fn mir_backward_result_contract_rejects_contradictory_boundary_error_type() {
    let (types, mut relation, validation) = valid_validation_proof();
    // The error type equals the success output type: success and error
    // states become indistinguishable at the boundary.
    let success_ty = relation.selected_outputs[0].ty;
    relation.error_channel = AirCompanionErrorChannel {
        posture: AirCompanionBoundaryPosture::Failable,
        error: Some(AirCompanionErrorResultSlot {
            error_slot: 2,
            error_ty: success_ty,
            failed_lane: Some(AirCompanionFailedLaneIdentity {
                lane_slot: 3,
                lane_ty: types.primitive(Primitive::Bool),
            }),
        }),
    };

    let errors = validate_mir_backward_result_contract(&validation, &relation, &types)
        .expect_err("contradictory boundary error type should fail");

    assert!(errors.iter().any(|error| error.kind
        == AirMirBackwardResultContractFailureKind::ContradictoryBoundaryErrorType));
}

fn valid_validation_proof() -> (
    TypeTable,
    AirCompanionRelation,
    crate::AirToMirBackwardValidationProof,
) {
    let mut types = proof_types();
    let relation = valid_relation(&mut types);
    let oracle = &air_same_shape_derivative_oracle_cases()[0];
    let transform =
        prove_same_shape_elementwise_companion(relation, &types, oracle, symbols(), test_span())
            .expect("transform proof");
    let validation = validate_generated_backward_to_mir(&transform, &types)
        .expect("AIR-to-MIR validation proof");
    (types, transform.relation, validation)
}

fn result_tuple_items_mut(
    validation: &mut crate::AirToMirBackwardValidationProof,
) -> &mut Vec<MirAggregateItem> {
    for block in &mut validation.mir.functions[0].blocks {
        for statement in &mut block.statements {
            if let MirStatementKind::Construct { aggregate, .. } = &mut statement.kind
                && matches!(aggregate.kind, radix_mir::MirAggregateKind::Tuple)
            {
                let radix_mir::MirAggregateFields::Ordered(items) = &mut aggregate.fields else {
                    panic!("fixture tuple has ordered fields");
                };
                return items;
            }
        }
    }
    panic!("fixture has result tuple");
}

fn local_operand(local: MirLocalId) -> MirOperand {
    MirOperand::Place(MirPlace::local(local))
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

// ── Symbolic (Param-dims) result contract (unit-3C) ──────────────────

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
fn symbolic_mir_backward_result_contract_orders_symbolic_gradient_fields() {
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
        let validation = validate_generated_backward_to_mir(&transform, &types)
            .expect("symbolic AIR-to-MIR validation proof");

        let proof = validate_mir_backward_result_contract(&validation, &transform.relation, &types)
            .expect("symbolic result-contract proof");

        assert_eq!(proof.oracle_case, symbolic_case.name);
        assert_eq!(
            proof.contract.abi,
            AirMirBackwardResultAbiKind::OrderedGradientTupleV0
        );
        assert_eq!(proof.tuple_field_count, 2);
        assert!(proof.returned_result);
        assert_eq!(proof.contract.fields.len(), 2);
        // Field types are the shape-symbolic Param tensor.
        assert_eq!(proof.contract.fields[0].gradient_ty, tensor_ty);
        assert_eq!(proof.contract.fields[1].gradient_ty, tensor_ty);
        assert_eq!(proof.contract.fields[0].input_position, 0);
        assert_eq!(proof.contract.fields[1].input_position, 1);
        assert_eq!(
            proof.contract.fields[0].role,
            AirMirBackwardResultFieldRole::SelectedInputGradient(0)
        );
        assert_eq!(
            proof.contract.fields[1].role,
            AirMirBackwardResultFieldRole::SelectedInputGradient(1)
        );
    }
}

#[test]
fn symbolic_reduction_result_contract_has_one_symbolic_gradient_field() {
    let symbolic_case = air_same_shape_derivative_symbolic_cases()
        .iter()
        .find(|c| c.op() == AirSameShapeDerivativeOracleOp::Mean)
        .expect("symbolic mean case");
    let (mut types, tensor_ty, scalar_ty, _shape) = symbolic_rc_types();
    let relation = symbolic_reduction_relation(&mut types, tensor_ty, scalar_ty);
    let transform =
        prove_symbolic_reduction_companion(relation, &types, symbolic_case, symbols(), test_span())
            .expect("symbolic reduction transform proof");
    let validation = validate_generated_backward_to_mir(&transform, &types)
        .expect("symbolic reduction AIR-to-MIR validation proof");

    let proof = validate_mir_backward_result_contract(&validation, &transform.relation, &types)
        .expect("symbolic reduction result-contract proof");

    assert_eq!(proof.tuple_field_count, 1);
    assert!(proof.returned_result);
    assert_eq!(proof.contract.fields.len(), 1);
    assert_eq!(proof.contract.fields[0].gradient_ty, tensor_ty);
    assert_eq!(
        proof.contract.fields[0].role,
        AirMirBackwardResultFieldRole::SelectedInputGradient(0)
    );
}

#[test]
fn record_gradient_slots_v1_checks_a_record_slot_against_the_plan() {
    use crate::validate_record_gradient_slot;

    let mut names = radix_lexer::Interner::new();
    let encoder = names.intern("encoder");
    let weight = names.intern("weight");
    let frozen = names.intern("frozen");
    let step = names.intern("step");
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Tuple(vec![]));
    let w = types.tensor_with_shape(element, shape);
    let block = types.record([(weight, w)]);
    let model = types.record([
        (encoder, block),
        (frozen, w),
        (step, types.primitive(Primitive::Int)),
    ]);
    let schema =
        radix_types::record_projection::RecordLeafSchema::extract(DefId(1), model, &types, &names)
            .expect("record schema");
    let selected = schema.select(&[vec![encoder]], &types).expect("selection");
    let gradient = schema
        .gradient_type(&selected, &mut types)
        .expect("planned gradient record");

    assert_eq!(
        validate_record_gradient_slot(&schema, &selected, gradient, &mut types),
        Ok(AirMirBackwardResultAbiKind::RecordGradientSlotsV1)
    );
    assert_eq!(
        AirMirBackwardResultAbiKind::RecordGradientSlotsV1.label(),
        "record-gradient-slots-v1"
    );
    // Tensor-only results keep the v0 label.
    assert_eq!(
        AirMirBackwardResultAbiKind::OrderedGradientTupleV0.label(),
        "ordered-gradient-tuple-v0"
    );

    // The primal record keeps `frozen` as a tensor; the encoder-only plan freezes it.
    let mismatch = validate_record_gradient_slot(&schema, &selected, model, &mut types)
        .expect_err("the primal record is not the planned gradient record");
    assert_eq!(
        mismatch.kind,
        AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType
    );
    // A sibling selection plans a different record, so the encoder-only slot is refused
    // against the full-root selection rather than accepted as a matching record.
    let all = schema.select(&[vec![]], &types).expect("all floats");
    let sibling = validate_record_gradient_slot(&schema, &all, gradient, &mut types)
        .expect_err("a sibling selection plans a different record");
    assert_eq!(
        sibling.kind,
        AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType
    );
}

#[test]
fn mir_backward_result_contract_labels_a_record_gradient_slot_abi() {
    use crate::mir_backward_result_contract::result_abi;

    let mut names = radix_lexer::Interner::new();
    let weight = names.intern("weight");
    let step = names.intern("step");
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Tuple(vec![]));
    let w = types.tensor_with_shape(element, shape);
    let model = types.record([(weight, w), (step, types.primitive(Primitive::Int))]);

    // One tensor slot and one record slot: the record makes the result record-shaped.
    let inputs = Box::leak(Box::new([
        AirCompanionSelectedInput {
            source: DefId(11),
            position: 0,
            ty: w,
            gradient_ty: w,
        },
        AirCompanionSelectedInput {
            source: DefId(12),
            position: 1,
            ty: model,
            gradient_ty: model,
        },
    ]));
    let mut relation = valid_relation(&mut types);
    relation.selected_inputs = inputs;

    assert_eq!(
        result_abi(&relation, &types),
        AirMirBackwardResultAbiKind::RecordGradientSlotsV1
    );
    assert_eq!(
        result_abi(&relation, &types).label(),
        "record-gradient-slots-v1"
    );

    let tensor_only = valid_relation(&mut types);
    assert_eq!(
        result_abi(&tensor_only, &types),
        AirMirBackwardResultAbiKind::OrderedGradientTupleV0
    );
}

#[test]
fn nested_type_alias_record_gradient_slot_validates() {
    use crate::mir_backward_result_contract::result_abi;
    use crate::validate_record_gradient_slot;
    use radix_types::Type;

    let mut names = radix_lexer::Interner::new();
    let enc = names.intern("enc");
    let inner = names.intern("inner");
    let inline = names.intern("inline");
    let w = names.intern("w");
    let v = names.intern("v");
    let step = names.intern("step");
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let int_ty = types.primitive(Primitive::Int);

    // 3-level nested alias + mixed inline record + non-diff leaf.
    let weights_body = types.record([(w, tensor_ty)]);
    let weights = types.intern(Type::Alias(DefId(1), weights_body));
    let block_body = types.record([(inner, weights)]);
    let block = types.intern(Type::Alias(DefId(2), block_body));
    let inline_rec = types.record([(v, tensor_ty)]);
    let model_body = types.record([(enc, block), (inline, inline_rec), (step, int_ty)]);
    let model = types.intern(Type::Alias(DefId(3), model_body));

    let schema =
        radix_types::record_projection::RecordLeafSchema::extract(DefId(10), model, &types, &names)
            .expect("nested aliased record schema");
    let selected = schema
        .select(&[Vec::new()], &types)
        .expect("full selection");
    let gradient = schema
        .gradient_type(&selected, &mut types)
        .expect("planned gradient record");

    assert_eq!(
        selected.find_gradient_type(&types).expect("find gradient"),
        Some(gradient)
    );
    assert_eq!(
        validate_record_gradient_slot(&schema, &selected, gradient, &mut types),
        Ok(AirMirBackwardResultAbiKind::RecordGradientSlotsV1)
    );

    let inputs = Box::leak(Box::new([AirCompanionSelectedInput {
        source: DefId(10),
        position: 0,
        ty: model,
        gradient_ty: gradient,
    }]));
    let mut relation = valid_relation(&mut types);
    relation.selected_inputs = inputs;
    assert_eq!(
        result_abi(&relation, &types),
        AirMirBackwardResultAbiKind::RecordGradientSlotsV1
    );
}
