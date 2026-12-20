//! Gradient check admission proof chain.
//!
//! Contract: every gate (eligibility, transform, MIR validation, result contract) is required
//! and the full chain must complete before a companion is admitted.

use crate::gradient_check_admission::{
    AIR_GRADIENT_CHECK_FAIL_CLOSED_ELIGIBILITY_SUBJECTS,
    AIR_GRADIENT_CHECK_NON_CLAIM_ELIGIBILITY_SUBJECTS,
    AIR_GRADIENT_CHECK_REQUIRED_ELIGIBILITY_SUBJECTS, build_air_gradient_check_eligibility_witness,
};
use crate::test_support::test_span;
use crate::test_support::{
    MASKED_LIFTED_COMBINE, masked_callee_info, masked_scan_combine, masked_softmax_driver_primal,
    setup_masked_driver_types,
};
use crate::{
    AIR_GRADIENT_CHECK_ADMISSION_BOUNDARY, AIR_GRADIENT_CHECK_ORACLE_CASE_FAMILY,
    AIR_GRADIENT_CHECK_ORACLE_PACKET, AIR_GRADIENT_CHECK_REVERSE_AD_ADMISSION_BOUNDARY,
    AIR_GRADIENT_CHECK_REVERSE_AD_ORACLE_CASE_FAMILY,
    AIR_GRADIENT_CHECK_SYMBOLIC_ADMISSION_BOUNDARY,
    AIR_GRADIENT_CHECK_SYMBOLIC_ELEMENTWISE_ORACLE_CASE_FAMILY,
    AIR_GRADIENT_CHECK_SYMBOLIC_REDUCTION_ORACLE_CASE_FAMILY,
    AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY, AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY,
    AirGradientCheckAdmissionError, AirGradientCheckAdmissionFailureKind,
    AirGradientCheckAdmissionInputs, AirGradientCheckAdmissionNonClaimKind,
    AirGradientCheckEligibilityWitness, AirMirBackwardResultAbiKind,
    AirMirBackwardResultContractProof, AirSameShapeDerivativeOracleOp, AirSameShapeTransformProof,
    AirSameShapeTransformSymbols, AirToMirBackwardValidationProof, admit_generated_gradient_check,
    air_gradient_check_admission_failure_rows, air_gradient_check_admission_non_claims,
    air_gradient_check_eligibility_witness, air_same_shape_derivative_oracle_cases,
    air_same_shape_derivative_symbolic_cases, prove_same_shape_elementwise_companion,
    prove_symbolic_reduction_companion, prove_symbolic_same_shape_elementwise_companion,
    validate_generated_backward_to_mir, validate_generated_backward_to_mir_from_function,
    validate_mir_backward_result_contract,
};
use crate::{
    AirToMirBackwardValidationError, AirToMirBackwardValidationFailureKind, AirToMirContext,
};
use handroll::FxHashMap;
use radix_air::AirNameAllocator;
use radix_air::reverse_ad::{transform_reverse_ad, transform_reverse_ad_with_combines};
use radix_air::{
    AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY, AirBinding, AirBlock, AirCompanionDerivativeKind,
    AirCompanionOracleRef, AirCompanionRelation, AirCompanionSelectedInput,
    AirCompanionSelectedOutput, AirExpr, AirFunctionId, AirLiteral, AirOriginRole, AirParam,
    AirTensorOp, AirValueId, air_generated_differentiable_eligibility_rows,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, TypeId, TypeTable};

#[test]
fn gradient_check_admission_accepts_special_vjp_companions_after_fd_proof() {
    // RMSNorm and RoPE are both admitted through every gate.
    for kind in [SpecialVjpKind::RmsNorm, SpecialVjpKind::Rope] {
        let (types, primal, selected_inputs, return_ty) = special_vjp_primal(kind);
        let mut names = AirNameAllocator::new();
        let companion = transform_reverse_ad(
            &primal,
            &mut names,
            &types,
            &FxHashMap::default(),
            DefId(702),
            Symbol(702),
            &FxHashMap::default(),
        )
        .expect("special VJP transform");
        let case = kind.oracle_case();
        let relation = AirCompanionRelation {
            primal: DefId(701),
            companion: DefId(702),
            derivative: AirCompanionDerivativeKind::ReverseModeVjp,
            selected_inputs,
            selected_outputs: Box::leak(Box::new([AirCompanionSelectedOutput {
                position: 0,
                ty: primal.return_ty,
                upstream_gradient_ty: primal.return_ty,
            }])),
            return_ty,
            oracle: AirCompanionOracleRef {
                packet: AIR_GRADIENT_CHECK_ORACLE_PACKET,
                case_family: AIR_GRADIENT_CHECK_REVERSE_AD_ORACLE_CASE_FAMILY,
            },
            error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
        };
        let transform = AirSameShapeTransformProof {
            relation,
            oracle_case: case,
            function: companion.clone(),
            output_value: primal.body.result.expect("special primal result"),
            lhs_gradient_value: companion.body.result.expect("special companion result"),
            rhs_gradient_value: companion.body.result.expect("special companion result"),
            result_value: companion.body.result.expect("special companion result"),
            expected_output: Vec::new(),
            expected_lhs_gradient: Vec::new(),
            expected_rhs_gradient: Vec::new(),
        };
        let mut mir_validation = validate_generated_backward_to_mir_from_function(
            &companion,
            &relation,
            &types,
            &AirToMirContext::new(),
        )
        .expect("special VJP AIR-to-MIR proof");
        if matches!(kind, SpecialVjpKind::Rope) {
            assert_special_vjp_rope_mir_contract(&mir_validation.mir);
            assert_special_vjp_rope_mask_materialization(&mir_validation.mir, &types);
        }
        // The generic multi-op proof entry point intentionally does not own an
        // oracle case. Bind its evidence to this test's FD oracle before the
        // common admission gate checks provenance.
        mir_validation.oracle_case = case;
        mir_validation.relation_oracle_case = case;
        let result_contract =
            validate_mir_backward_result_contract(&mir_validation, &relation, &types)
                .expect("special VJP result contract");
        let admission = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
            generated_differentiable_eligibility: Some(&eligibility_witness()),
            transform: Some(&transform),
            mir_validation: Some(&mir_validation),
            result_contract: Some(&result_contract),
        })
        .expect("special VJP gradient-check admission");
        assert_eq!(
            admission.boundary,
            AIR_GRADIENT_CHECK_REVERSE_AD_ADMISSION_BOUNDARY
        );
        assert_eq!(admission.oracle_case, case);
        assert_eq!(admission.selected_input_count, selected_inputs.len());
    }
}

/// Focused contract proof for the `RoPE` special-VJP admission path: every
/// generated `TensorRope` MIR call keeps the fail-closed four-argument
/// `[x, pos, dim, rope_table]` layout, and the generated inverse reuses the
/// replayed primal table operand (a place, never a synthesized constant).
fn assert_special_vjp_rope_mir_contract(mir: &radix_mir::MirProgram) {
    let rope_calls: Vec<&radix_mir::MirRuntimeCall> = mir
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.statements.iter())
        .filter_map(|statement| match &statement.kind {
            radix_mir::MirStatementKind::RuntimeCall { call, .. }
                if matches!(
                    call.intrinsic,
                    radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorRope)
                ) =>
            {
                Some(call)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        rope_calls.len(),
        2,
        "the companion must lower exactly the replayed primal and generated inverse Rope calls"
    );
    let mut table_operands: Vec<&radix_mir::MirOperand> = Vec::new();
    for call in &rope_calls {
        assert_eq!(
            call.args.len(),
            4,
            "every generated TensorRope call must keep the [x, pos, dim, rope_table] MIR contract"
        );
        assert!(
            matches!(
                &call.args[1],
                radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(3))
            ),
            "the position stays the node-payload trailing const operand: {:?}",
            call.args[1]
        );
        assert!(
            matches!(
                &call.args[2],
                radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(6))
            ),
            "the dim stays the node-payload trailing const operand: {:?}",
            call.args[2]
        );
        match &call.args[3] {
            radix_mir::MirOperand::Place(_) => table_operands.push(&call.args[3]),
            operand => panic!(
                "the rope table must be the retained primal operand, not a synthesized constant: {operand:?}"
            ),
        }
    }
    assert_eq!(
        table_operands[0], table_operands[1],
        "the generated inverse must preserve the same primal rope_table operand"
    );
}

/// The tensor-typed AIR array must cross the proof's type-less context as a
/// flat list plus a declared shape, not as an array aggregate with a tensor type.
fn assert_special_vjp_rope_mask_materialization(mir: &radix_mir::MirProgram, types: &TypeTable) {
    use radix_mir::{
        MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCollectionOp, MirConstant,
        MirIntrinsic, MirOperand, MirPlace, MirStatementKind,
    };
    use radix_types::Type;

    let statements = &mir.functions[0].blocks[0].statements;
    let materializations: Vec<_> = statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call,
            } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat) => {
                Some((destination, call))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        materializations.len(),
        1,
        "one materialized inverse sign mask"
    );
    let (mask, call) = materializations[0];
    let [
        MirOperand::Place(seed),
        MirOperand::Place(flat),
        MirOperand::Place(shape),
    ] = call.args.as_slice()
    else {
        panic!("mask conversion must retain seed, flat data, and shape: {call:?}");
    };
    let aggregate = |place: &MirPlace| {
        statements
            .iter()
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } if destination == place => Some(aggregate),
                _ => None,
            })
            .expect("materialization operand has a construction")
    };
    let Type::Tensor(element, dimensions) = types.get(call.return_ty.semantic_id()) else {
        panic!("mask conversion must produce a tensor");
    };
    assert_eq!(
        radix_types::i64s_from_literal_index(*dimensions, types),
        Some(vec![9])
    );
    assert_eq!(aggregate(seed).kind, MirAggregateKind::Tensor);
    assert_eq!(aggregate(seed).ty, call.return_ty);
    assert_eq!(aggregate(flat).kind, MirAggregateKind::Array);
    assert_eq!(
        types.get(aggregate(flat).ty.semantic_id()),
        &Type::Array(*element)
    );
    let MirAggregateFields::Ordered(elements) = &aggregate(flat).fields else {
        panic!("mask data must be an ordered scalar list");
    };
    assert_eq!(elements.len(), 9);
    assert_eq!(
        aggregate(shape).fields,
        MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(MirOperand::Constant(
            MirConstant::Int(9),
        ))])
    );
    assert_eq!(
        statements
            .iter()
            .filter(|statement| matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorMul)
                        && call.args.contains(&MirOperand::Place(mask.clone()))
            ))
            .count(),
        2,
        "both inverse-rotation multiplications must consume the materialized tensor mask"
    );
}

#[derive(Clone, Copy)]
enum SpecialVjpKind {
    RmsNorm,
    Rope,
}

impl SpecialVjpKind {
    fn oracle_case(self) -> &'static str {
        match self {
            Self::RmsNorm => "reverse_ad_rms_norm_fd_1d",
            Self::Rope => "reverse_ad_rope_fd_1d",
        }
    }
}

fn special_vjp_primal(
    kind: SpecialVjpKind,
) -> (
    TypeTable,
    radix_air::AirFunction,
    &'static [AirCompanionSelectedInput],
    TypeId,
) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    // Extent 9 keeps the rope dim 6 ≼ last axis and leaves the Forma table a
    // count-honest [1, dim/2, 3] reshape of the receiver.
    let extent = types.intern_index(IndexExpr::Literal(9));
    let tensor_ty = types.tensor_with_shape(f32_ty, extent);
    types.intern(radix_types::Type::Array(f32_ty));
    let return_ty = f32_ty;
    let source = DefId(701);
    let (params, mut bindings, op_args, op) = match kind {
        SpecialVjpKind::RmsNorm => {
            let params = vec![
                AirParam {
                    value: AirValueId(0),
                    source,
                    name: Some(Symbol(0)),
                    ty: tensor_ty,
                    mode: radix_hir::HirParamMode::Owned,
                    span: test_span(),
                },
                AirParam {
                    value: AirValueId(1),
                    source,
                    name: Some(Symbol(1)),
                    ty: tensor_ty,
                    mode: radix_hir::HirParamMode::Owned,
                    span: test_span(),
                },
            ];
            (
                params,
                Vec::new(),
                vec![AirValueId(0), AirValueId(1)],
                AirTensorOp::RmsNorm {
                    axis: 0,
                    epsilon_bits: Some(1.0e-5_f64.to_bits()),
                },
            )
        }
        SpecialVjpKind::Rope => {
            let params = vec![AirParam {
                value: AirValueId(0),
                source,
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: test_span(),
            }];
            // Explicit non-differentiated table operand, mirroring the
            // production `x.rope_norm<dim>(pos, rope_table)` contract: a
            // locally materialized `[rows, dim/2, 3]` tensor (Forma reshape
            // stand-in; the admission path checks operand structure, not
            // table values) consumed as the canonical second AIR operand. It
            // is not a parameter, so it owns no gradient slot.
            let one = types.intern_index(IndexExpr::Literal(1));
            let three = types.intern_index(IndexExpr::Literal(3));
            let table_shape = types.intern_index(IndexExpr::Tuple(vec![one, three, three]));
            let table_ty = types.tensor_with_shape(f32_ty, table_shape);
            let int_ty = types.primitive(Primitive::Int);
            let int_list_ty = types.intern(radix_types::Type::Array(int_ty));
            let extent_one = AirValueId(1);
            let extent_three_a = AirValueId(2);
            let extent_three_b = AirValueId(3);
            let table_shape_list = AirValueId(4);
            let rope_table = AirValueId(5);
            (
                params,
                vec![
                    AirBinding {
                        value: extent_one,
                        expr: AirExpr::Literal(AirLiteral::Int(1)),
                        ty: int_ty,
                        span: test_span(),
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: extent_three_a,
                        expr: AirExpr::Literal(AirLiteral::Int(3)),
                        ty: int_ty,
                        span: test_span(),
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: extent_three_b,
                        expr: AirExpr::Literal(AirLiteral::Int(3)),
                        ty: int_ty,
                        span: test_span(),
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: table_shape_list,
                        expr: AirExpr::Array(vec![extent_one, extent_three_a, extent_three_b]),
                        ty: int_list_ty,
                        span: test_span(),
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: rope_table,
                        expr: AirExpr::TensorOp {
                            op: AirTensorOp::Reshape,
                            args: vec![AirValueId(0), table_shape_list],
                        },
                        ty: table_ty,
                        span: test_span(),
                        role: AirOriginRole::Primal,
                    },
                ],
                vec![AirValueId(0), rope_table],
                AirTensorOp::Rope { pos: 3, dim: 6 },
            )
        }
    };
    let output = AirValueId(1 + params.len() as u32 + bindings.len() as u32);
    let loss = AirValueId(output.0 + 1);
    bindings.push(AirBinding {
        value: output,
        expr: AirExpr::TensorOp { op, args: op_args },
        ty: tensor_ty,
        span: test_span(),
        role: AirOriginRole::Primal,
    });
    bindings.push(AirBinding {
        value: loss,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args: vec![output],
        },
        ty: return_ty,
        span: test_span(),
        role: AirOriginRole::Primal,
    });
    let primal = radix_air::AirFunction {
        id: AirFunctionId(source.0),
        source,
        name: Symbol(701),
        params,
        body: AirBlock::new(bindings, Some(loss), test_span()),
        return_ty,
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let selected_inputs: &'static [AirCompanionSelectedInput] = match kind {
        SpecialVjpKind::RmsNorm => Box::leak(Box::new([
            AirCompanionSelectedInput {
                source,
                position: 0,
                ty: tensor_ty,
                gradient_ty: tensor_ty,
            },
            AirCompanionSelectedInput {
                source,
                position: 1,
                ty: tensor_ty,
                gradient_ty: tensor_ty,
            },
        ])),
        SpecialVjpKind::Rope => Box::leak(Box::new([AirCompanionSelectedInput {
            source,
            position: 0,
            ty: tensor_ty,
            gradient_ty: tensor_ty,
        }])),
    };
    types.tuple(
        selected_inputs
            .iter()
            .map(|input| input.gradient_ty)
            .collect::<Vec<_>>(),
    );
    (types, primal, selected_inputs, return_ty)
}

#[test]
fn gradient_check_admission_accepts_complete_same_shape_proof_chain() {
    let eligibility = eligibility_witness();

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
        let (transform, mir_validation, result_contract) = valid_proof_chain(oracle.name);

        let proof = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
            generated_differentiable_eligibility: Some(&eligibility),
            transform: Some(&transform),
            mir_validation: Some(&mir_validation),
            result_contract: Some(&result_contract),
        })
        .expect("gradient-check admission proof");

        assert_eq!(proof.boundary, AIR_GRADIENT_CHECK_ADMISSION_BOUNDARY);
        assert_eq!(proof.primal, DefId(1));
        assert_eq!(proof.companion, DefId(2));
        assert_eq!(proof.selected_input_count, 2);
        assert_eq!(proof.selected_output_count, 1);
        assert_eq!(proof.oracle_packet, AIR_GRADIENT_CHECK_ORACLE_PACKET);
        assert_eq!(
            proof.oracle_case_family,
            AIR_GRADIENT_CHECK_ORACLE_CASE_FAMILY
        );
        assert_eq!(proof.oracle_case, oracle.name);
        assert_eq!(
            proof.result_abi,
            AirMirBackwardResultAbiKind::OrderedGradientTupleV0
        );
        assert_eq!(proof.tuple_field_count, 2);
        assert_eq!(
            proof.mir_statement_count,
            mir_validation.mir_statement_count
        );
    }
}

#[test]
fn gradient_check_admission_failure_rows_name_required_gates() {
    for kind in [
        AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
        AirGradientCheckAdmissionFailureKind::MissingTransformProof,
        AirGradientCheckAdmissionFailureKind::MissingAirToMirValidationProof,
        AirGradientCheckAdmissionFailureKind::MissingResultContractProof,
        AirGradientCheckAdmissionFailureKind::InvalidCompanionRelation,
        AirGradientCheckAdmissionFailureKind::MissingIndependentOracle,
        AirGradientCheckAdmissionFailureKind::RelationProvenanceMismatch,
        AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
    ] {
        let row = air_gradient_check_admission_failure_rows()
            .iter()
            .find(|row| row.kind == kind)
            .unwrap_or_else(|| panic!("missing gradient-check admission row for {}", kind.label()));
        assert!(!row.requirement.is_empty());
        assert!(!row.evidence.is_empty());
    }
}

#[test]
fn gradient_check_admission_non_claims_mark_target_runtime_scope_as_table_only() {
    for claim in [
        AirGradientCheckAdmissionNonClaimKind::BroadAutodiffTransform,
        AirGradientCheckAdmissionNonClaimKind::SourcePipelineIntegration,
        AirGradientCheckAdmissionNonClaimKind::BackendEmission,
        AirGradientCheckAdmissionNonClaimKind::RuntimeAutograd,
        AirGradientCheckAdmissionNonClaimKind::DeviceExecution,
        AirGradientCheckAdmissionNonClaimKind::PytorchParity,
        AirGradientCheckAdmissionNonClaimKind::TrainingLoop,
    ] {
        assert!(
            air_gradient_check_admission_non_claims()
                .iter()
                .any(|row| row.claim == claim),
            "missing gradient-check admission non-claim {}",
            claim.label()
        );
    }
}

#[test]
fn gradient_check_eligibility_witness_is_constructed_from_required_ledger_rows() {
    let witness = air_gradient_check_eligibility_witness().expect("eligibility witness");

    assert!(witness.satisfies_contract());
    assert_eq!(
        witness.required,
        AIR_GRADIENT_CHECK_REQUIRED_ELIGIBILITY_SUBJECTS.len()
    );
    assert_eq!(
        witness.fail_closed,
        AIR_GRADIENT_CHECK_FAIL_CLOSED_ELIGIBILITY_SUBJECTS.len()
    );
    assert_eq!(
        witness.non_claim,
        AIR_GRADIENT_CHECK_NON_CLAIM_ELIGIBILITY_SUBJECTS.len()
    );
}

#[test]
fn gradient_check_admission_rejects_missing_eligibility_witness() {
    let (transform, mir_validation, result_contract) = valid_proof_chain("same_shape_addita_2x2");

    let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: None,
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect_err("missing eligibility should fail admission");

    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
    );
}

#[test]
fn gradient_check_admission_rejects_fabricated_eligibility_witness() {
    let (transform, mir_validation, result_contract) = valid_proof_chain("same_shape_addita_2x2");
    let fabricated = AirGradientCheckEligibilityWitness {
        required: AIR_GRADIENT_CHECK_REQUIRED_ELIGIBILITY_SUBJECTS.len(),
        fail_closed: 0,
        non_claim: AIR_GRADIENT_CHECK_NON_CLAIM_ELIGIBILITY_SUBJECTS.len(),
    };

    let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&fabricated),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect_err("fabricated eligibility witness should fail admission");

    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
    );
}

#[test]
fn gradient_check_eligibility_witness_rejects_partial_ledger_evidence() {
    let rows = air_generated_differentiable_eligibility_rows();
    let partial_rows = &rows[..rows.len() - 1];

    let errors = build_air_gradient_check_eligibility_witness(partial_rows)
        .expect_err("partial eligibility rows should fail witness construction");

    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
    );
}

#[test]
fn gradient_check_eligibility_witness_rejects_empty_row_evidence() {
    let mut rows = air_generated_differentiable_eligibility_rows().to_vec();
    let row = rows
        .iter_mut()
        .find(|row| row.subject == "air_lane_metadata")
        .expect("air lane eligibility row");
    row.evidence = "";

    let errors = build_air_gradient_check_eligibility_witness(&rows)
        .expect_err("empty eligibility evidence should fail witness construction");

    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
    );
}

#[test]
fn gradient_check_eligibility_witness_rejects_duplicate_or_conflicting_ledger_rows() {
    let mut rows = air_generated_differentiable_eligibility_rows().to_vec();
    let mut duplicate = *rows
        .iter()
        .find(|row| row.subject == "air_lane_metadata")
        .expect("air lane eligibility row");
    duplicate.evidence = "";
    rows.push(duplicate);

    let errors = build_air_gradient_check_eligibility_witness(&rows)
        .expect_err("duplicate eligibility row should fail witness construction");

    assert_has_error_detail(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
        "duplicate eligibility row air_lane_metadata",
    );
    assert_has_error_detail(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
        "facet accepted source shape",
    );

    let mut conflicting_rows = air_generated_differentiable_eligibility_rows().to_vec();
    let mut conflicting = *conflicting_rows
        .iter()
        .find(|row| row.subject == "air_lane_metadata")
        .expect("air lane eligibility row");
    conflicting.status = radix_air::AirGeneratedDifferentiableEligibilityStatus::FailClosed;
    conflicting_rows.push(conflicting);
    let errors = build_air_gradient_check_eligibility_witness(&conflicting_rows)
        .expect_err("conflicting eligibility row should fail witness construction");
    assert_has_error_detail(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
        "statuses required and fail-closed",
    );
}

#[test]
fn gradient_check_admission_rejects_missing_proof_packets() {
    let (transform, mir_validation, result_contract) = valid_proof_chain("same_shape_addita_2x2");
    let eligibility = eligibility_witness();

    let missing_transform = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: None,
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect_err("missing transform proof should fail admission");
    assert_has_error(
        &missing_transform,
        AirGradientCheckAdmissionFailureKind::MissingTransformProof,
    );

    let missing_mir = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: None,
        result_contract: Some(&result_contract),
    })
    .expect_err("missing MIR validation proof should fail admission");
    assert_has_error(
        &missing_mir,
        AirGradientCheckAdmissionFailureKind::MissingAirToMirValidationProof,
    );

    let missing_result = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: None,
    })
    .expect_err("missing result contract proof should fail admission");
    assert_has_error(
        &missing_result,
        AirGradientCheckAdmissionFailureKind::MissingResultContractProof,
    );
}

#[test]
fn gradient_check_admission_rejects_oracle_and_provenance_drift() {
    let (mut transform, mut mir_validation, result_contract) =
        valid_proof_chain("same_shape_addita_2x2");
    let eligibility = eligibility_witness();
    transform.relation.oracle.case_family = "other";
    mir_validation.relation_companion = DefId(99);

    let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect_err("oracle/provenance drift should fail admission");

    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingIndependentOracle,
    );
    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::RelationProvenanceMismatch,
    );
}

#[test]
fn gradient_check_admission_rejects_each_provenance_mismatch() {
    let cases: [ProvenanceDriftCase; 6] = [
        ProvenanceDriftCase {
            label: "relation companion",
            mutate: mutate_provenance_relation_companion,
            detail: "MIR companion DefId(99)",
        },
        ProvenanceDriftCase {
            label: "relation oracle packet",
            mutate: mutate_provenance_relation_oracle_packet,
            detail: "MIR companion DefId(2) relation oracle other-packet/same_shape_elementwise/same_shape_addita_2x2",
        },
        ProvenanceDriftCase {
            label: "relation oracle case family",
            mutate: mutate_provenance_relation_oracle_case_family,
            detail: "MIR companion DefId(2) relation oracle air-same-shape-derivative-oracle/other-family/same_shape_addita_2x2",
        },
        ProvenanceDriftCase {
            label: "relation oracle case",
            mutate: mutate_provenance_relation_oracle_case,
            detail: "MIR companion DefId(2) relation oracle air-same-shape-derivative-oracle/same_shape_elementwise/other_case",
        },
        ProvenanceDriftCase {
            label: "MIR validation oracle case",
            mutate: mutate_provenance_mir_validation_oracle_case,
            detail: "MIR validation oracle other_case",
        },
        ProvenanceDriftCase {
            label: "result contract oracle case",
            mutate: mutate_provenance_result_contract_oracle_case,
            detail: "result oracle other_case",
        },
    ];

    for case in cases {
        let (transform, mut mir_validation, mut result_contract) =
            valid_proof_chain("same_shape_addita_2x2");
        let eligibility = eligibility_witness();
        (case.mutate)(&mut mir_validation, &mut result_contract);

        let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
            generated_differentiable_eligibility: Some(&eligibility),
            transform: Some(&transform),
            mir_validation: Some(&mir_validation),
            result_contract: Some(&result_contract),
        })
        .unwrap_err();

        assert_eq!(
            errors.len(),
            1,
            "{} should isolate one provenance mismatch error: {errors:?}",
            case.label
        );
        assert_has_error_detail(
            &errors,
            AirGradientCheckAdmissionFailureKind::RelationProvenanceMismatch,
            case.detail,
        );
        assert_has_error_detail(
            &errors,
            AirGradientCheckAdmissionFailureKind::RelationProvenanceMismatch,
            "provenance mismatch",
        );
    }
}

type RelationShapeCase = (
    &'static str,
    fn(&mut AirSameShapeTransformProof),
    &'static str,
    AirGradientCheckAdmissionFailureKind,
);
type ResultContractCase = (
    &'static str,
    fn(&mut AirMirBackwardResultContractProof),
    &'static str,
);

#[test]
fn gradient_check_admission_rejects_invalid_relation_shapes() {
    let cases: [RelationShapeCase; 3] = [
        (
            "same selected DefId",
            make_relation_primal_and_companion_match,
            "companion DefId(1)",
            AirGradientCheckAdmissionFailureKind::InvalidCompanionRelation,
        ),
        (
            "wrong input count",
            truncate_relation_inputs,
            "selected inputs 1",
            AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
        ),
        (
            "wrong output count",
            clear_relation_outputs,
            "selected outputs 0",
            AirGradientCheckAdmissionFailureKind::InvalidCompanionRelation,
        ),
    ];

    for (label, mutate, detail, error_kind) in cases {
        let (mut transform, mir_validation, result_contract) =
            valid_proof_chain("same_shape_addita_2x2");
        let eligibility = eligibility_witness();
        mutate(&mut transform);

        let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
            generated_differentiable_eligibility: Some(&eligibility),
            transform: Some(&transform),
            mir_validation: Some(&mir_validation),
            result_contract: Some(&result_contract),
        })
        .expect_err(label);

        assert_has_error_detail(&errors, error_kind, detail);
    }
}

#[test]
fn gradient_check_admission_rejects_result_contract_drift() {
    let (transform, mir_validation, mut result_contract) =
        valid_proof_chain("same_shape_addita_2x2");
    let eligibility = eligibility_witness();
    result_contract.contract.fields[1].source = DefId(99);

    let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect_err("result contract drift should fail admission");

    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
    );
}

#[test]
fn gradient_check_admission_rejects_top_level_result_contract_drift() {
    let cases: [ResultContractCase; 4] = [
        (
            "unsupported ABI",
            mark_result_contract_abi_unsupported,
            "abi unsupported",
        ),
        (
            "tuple field count mismatch",
            reduce_result_contract_tuple_field_count,
            "tuple fields 1",
        ),
        (
            "missing returned result",
            mark_result_contract_not_returned,
            "returned result false",
        ),
        (
            "result field length mismatch",
            truncate_result_contract_fields,
            "result fields 1",
        ),
    ];

    for (label, mutate, detail) in cases {
        let (transform, mir_validation, mut result_contract) =
            valid_proof_chain("same_shape_addita_2x2");
        let eligibility = eligibility_witness();
        mutate(&mut result_contract);

        let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
            generated_differentiable_eligibility: Some(&eligibility),
            transform: Some(&transform),
            mir_validation: Some(&mir_validation),
            result_contract: Some(&result_contract),
        })
        .expect_err(label);

        assert_has_error_detail(
            &errors,
            AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
            detail,
        );
    }
}

fn valid_proof_chain(
    oracle_name: &'static str,
) -> (
    AirSameShapeTransformProof,
    AirToMirBackwardValidationProof,
    AirMirBackwardResultContractProof,
) {
    let mut types = proof_types();
    let relation = valid_relation(&mut types);
    let oracle = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|case| case.name == oracle_name)
        .expect("oracle fixture");
    let transform =
        prove_same_shape_elementwise_companion(relation, &types, oracle, symbols(), test_span())
            .expect("same-shape transform proof");
    let mir_validation = validate_generated_backward_to_mir(&transform, &types)
        .expect("AIR-to-MIR validation proof");
    let result_contract =
        validate_mir_backward_result_contract(&mir_validation, &transform.relation, &types)
            .expect("result-contract proof");
    (transform, mir_validation, result_contract)
}

fn make_relation_primal_and_companion_match(transform: &mut AirSameShapeTransformProof) {
    transform.relation.companion = transform.relation.primal;
}

fn truncate_relation_inputs(transform: &mut AirSameShapeTransformProof) {
    transform.relation.selected_inputs =
        Box::leak(Box::new([transform.relation.selected_inputs[0]]));
}

fn clear_relation_outputs(transform: &mut AirSameShapeTransformProof) {
    transform.relation.selected_outputs =
        Box::leak(Vec::<AirCompanionSelectedOutput>::new().into_boxed_slice());
}

fn mark_result_contract_abi_unsupported(result_contract: &mut AirMirBackwardResultContractProof) {
    result_contract.contract.abi = AirMirBackwardResultAbiKind::Unsupported;
}

fn reduce_result_contract_tuple_field_count(
    result_contract: &mut AirMirBackwardResultContractProof,
) {
    result_contract.tuple_field_count = 1;
}

fn mark_result_contract_not_returned(result_contract: &mut AirMirBackwardResultContractProof) {
    result_contract.returned_result = false;
}

fn truncate_result_contract_fields(result_contract: &mut AirMirBackwardResultContractProof) {
    result_contract.contract.fields.pop();
}

struct ProvenanceDriftCase {
    label: &'static str,
    mutate: fn(&mut AirToMirBackwardValidationProof, &mut AirMirBackwardResultContractProof),
    detail: &'static str,
}

fn mutate_provenance_relation_companion(
    mir_validation: &mut AirToMirBackwardValidationProof,
    _result_contract: &mut AirMirBackwardResultContractProof,
) {
    mir_validation.relation_companion = DefId(99);
}

fn mutate_provenance_relation_oracle_packet(
    mir_validation: &mut AirToMirBackwardValidationProof,
    _result_contract: &mut AirMirBackwardResultContractProof,
) {
    mir_validation.relation_oracle_packet = "other-packet";
}

fn mutate_provenance_relation_oracle_case_family(
    mir_validation: &mut AirToMirBackwardValidationProof,
    _result_contract: &mut AirMirBackwardResultContractProof,
) {
    mir_validation.relation_oracle_case_family = "other-family";
}

fn mutate_provenance_relation_oracle_case(
    mir_validation: &mut AirToMirBackwardValidationProof,
    _result_contract: &mut AirMirBackwardResultContractProof,
) {
    mir_validation.relation_oracle_case = "other_case";
}

fn mutate_provenance_mir_validation_oracle_case(
    mir_validation: &mut AirToMirBackwardValidationProof,
    _result_contract: &mut AirMirBackwardResultContractProof,
) {
    mir_validation.oracle_case = "other_case";
}

fn mutate_provenance_result_contract_oracle_case(
    _mir_validation: &mut AirToMirBackwardValidationProof,
    result_contract: &mut AirMirBackwardResultContractProof,
) {
    result_contract.oracle_case = "other_case";
}

fn eligibility_witness() -> AirGradientCheckEligibilityWitness {
    air_gradient_check_eligibility_witness().expect("eligibility witness")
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

// ── Symbolic (Param-dims) admission chain (unit-3C) ──────────────────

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

fn valid_symbolic_elementwise_chain(
    oracle_name: &'static str,
) -> (
    AirSameShapeTransformProof,
    AirToMirBackwardValidationProof,
    AirMirBackwardResultContractProof,
) {
    let (mut types, tensor_ty, _scalar_ty, _shape) = symbolic_rc_types();
    let relation = symbolic_elementwise_relation(&mut types, tensor_ty);
    let symbolic_case = air_same_shape_derivative_symbolic_cases()
        .iter()
        .find(|case| case.name == oracle_name)
        .expect("symbolic oracle fixture");
    let transform = prove_symbolic_same_shape_elementwise_companion(
        relation,
        &types,
        symbolic_case,
        symbols(),
        test_span(),
    )
    .expect("symbolic same-shape transform proof");
    let mir_validation = validate_generated_backward_to_mir(&transform, &types)
        .expect("symbolic AIR-to-MIR validation proof");
    let result_contract =
        validate_mir_backward_result_contract(&mir_validation, &transform.relation, &types)
            .expect("symbolic result-contract proof");
    (transform, mir_validation, result_contract)
}

#[test]
fn gradient_check_admission_accepts_symbolic_elementwise_chain() {
    let eligibility = eligibility_witness();
    let symbolic_case = air_same_shape_derivative_symbolic_cases()
        .iter()
        .find(|c| c.op() == AirSameShapeDerivativeOracleOp::Add)
        .expect("symbolic add case");
    let (transform, mir_validation, result_contract) =
        valid_symbolic_elementwise_chain(symbolic_case.name);

    let proof = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect("symbolic gradient-check admission proof");

    assert_eq!(
        proof.boundary,
        AIR_GRADIENT_CHECK_SYMBOLIC_ADMISSION_BOUNDARY
    );
    assert_eq!(proof.primal, DefId(1));
    assert_eq!(proof.companion, DefId(2));
    assert_eq!(proof.selected_input_count, 2);
    assert_eq!(proof.selected_output_count, 1);
    assert_eq!(
        proof.oracle_case_family,
        AIR_GRADIENT_CHECK_SYMBOLIC_ELEMENTWISE_ORACLE_CASE_FAMILY
    );
    assert_eq!(proof.oracle_case, symbolic_case.name);
    assert_eq!(
        proof.result_abi,
        AirMirBackwardResultAbiKind::OrderedGradientTupleV0
    );
    assert_eq!(proof.tuple_field_count, 2);
}

#[test]
fn gradient_check_admission_accepts_symbolic_reduction_chain() {
    let eligibility = eligibility_witness();
    let symbolic_case = air_same_shape_derivative_symbolic_cases()
        .iter()
        .find(|c| c.op() == AirSameShapeDerivativeOracleOp::Mean)
        .expect("symbolic mean case");
    let (mut types, tensor_ty, scalar_ty, _shape) = symbolic_rc_types();
    let relation = symbolic_reduction_relation(&mut types, tensor_ty, scalar_ty);
    let transform =
        prove_symbolic_reduction_companion(relation, &types, symbolic_case, symbols(), test_span())
            .expect("symbolic reduction transform proof");
    let mir_validation = validate_generated_backward_to_mir(&transform, &types)
        .expect("symbolic reduction AIR-to-MIR validation proof");
    let result_contract =
        validate_mir_backward_result_contract(&mir_validation, &transform.relation, &types)
            .expect("symbolic reduction result-contract proof");

    let proof = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect("symbolic reduction gradient-check admission proof");

    assert_eq!(
        proof.boundary,
        AIR_GRADIENT_CHECK_SYMBOLIC_ADMISSION_BOUNDARY
    );
    assert_eq!(proof.selected_input_count, 1);
    assert_eq!(
        proof.oracle_case_family,
        AIR_GRADIENT_CHECK_SYMBOLIC_REDUCTION_ORACLE_CASE_FAMILY
    );
    assert_eq!(proof.oracle_case, symbolic_case.name);
    assert_eq!(proof.tuple_field_count, 1);
}

#[test]
fn gradient_check_admission_rejects_unknown_symbolic_case_name() {
    let (transform, mir_validation, result_contract) =
        valid_symbolic_elementwise_chain(air_same_shape_derivative_symbolic_cases()[0].name);
    let mut transform = transform;
    transform.oracle_case = "symbolic_same_shape_unknown_rc";
    let eligibility = eligibility_witness();

    let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect_err("unknown symbolic case name should fail admission");

    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::MissingIndependentOracle,
    );
}

fn assert_has_error(
    errors: &[AirGradientCheckAdmissionError],
    kind: AirGradientCheckAdmissionFailureKind,
) {
    assert!(
        errors.iter().any(|error| error.kind == kind),
        "missing gradient-check admission error {} in {errors:?}",
        kind.label()
    );
}

fn assert_has_error_detail(
    errors: &[AirGradientCheckAdmissionError],
    kind: AirGradientCheckAdmissionFailureKind,
    detail: &str,
) {
    assert!(
        errors
            .iter()
            .any(|error| error.kind == kind && error.detail.contains(detail)),
        "missing gradient-check admission error {} with detail `{detail}` in {errors:?}",
        kind.label()
    );
}

// ── ARC-7: masked-driver gradient-check admission boundary ─────────────

const MASKED_N: usize = 4;

/// Relation for the masked softmax MSE driver: three selected tensor inputs
/// (x, target, mask) and one scalar output, named as a `reverse_ad`-family
/// gradient-check case.
fn masked_softmax_relation(
    types: &mut TypeTable,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
) -> AirCompanionRelation {
    let return_ty = types.tuple(vec![tensor_ty, tensor_ty, tensor_ty]);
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
        AirCompanionSelectedInput {
            source: DefId(13),
            position: 2,
            ty: tensor_ty,
            gradient_ty: tensor_ty,
        },
    ]));
    let outputs = Box::leak(Box::new([AirCompanionSelectedOutput {
        position: 0,
        ty: scalar_ty,
        upstream_gradient_ty: scalar_ty,
    }]));
    AirCompanionRelation {
        primal: DefId(8),
        companion: DefId(500),
        derivative: AirCompanionDerivativeKind::ReverseModeVjp,
        selected_inputs: inputs,
        selected_outputs: outputs,
        return_ty,
        oracle: AirCompanionOracleRef {
            packet: AIR_GRADIENT_CHECK_ORACLE_PACKET,
            case_family: AIR_GRADIENT_CHECK_REVERSE_AD_ORACLE_CASE_FAMILY,
        },
        error_channel: AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY,
    }
}

/// The ARC-7 masked softmax driver evidence stops at the gradient-check gate
/// boundary today: the generated companion is scan-shaped (a reduction = a
/// `cumulata` scan last-element read), and its replayed prefix keeps a
/// `cumulata` binding that the AIR→MIR bridge rejects — no scan MIR kernel
/// exists yet. The masked-driver done evidence is the companion-evaluator
/// finite-difference gradient-check in `reverse_ad_mask_test`; this fixture
/// pins that the compiler-owned gate does not silently admit it, and names
/// the scan-lowering boundary that must land first.
#[test]
fn masked_softmax_driver_chain_stops_at_mir_relower_until_scan_lowering_lands() {
    let (types, tensor_ty, scalar_ty, int_ty) = setup_masked_driver_types(MASKED_N as u64);
    let combine = masked_scan_combine(scalar_ty);
    let primal = masked_softmax_driver_primal(tensor_ty, scalar_ty, int_ty, MASKED_N as u64);

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(500),
        Symbol(90),
        &masked_callee_info(),
        &FxHashMap::from_iter([(MASKED_LIFTED_COMBINE, &combine)]),
    )
    .expect("masked softmax driver must reach reverse AD");

    let mut types = types;
    let relation = masked_softmax_relation(&mut types, tensor_ty, scalar_ty);
    let errors = validate_generated_backward_to_mir_from_function(
        &companion,
        &relation,
        &types,
        &AirToMirContext::new(),
    )
    .expect_err("scan-shaped companion must not re-lower to MIR today");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            AirToMirBackwardValidationError {
                kind: AirToMirBackwardValidationFailureKind::AirToMirRelowerFailure,
                detail,
                ..
            } if detail.contains("cumulata scan lowering to MIR is not supported")
        )),
        "the decline must name the scan-lowering boundary: {errors:?}"
    );
}

#[test]
fn gradient_check_admission_rejects_mismatched_tuple_vs_record_abi_label() {
    let eligibility = eligibility_witness();

    // 1. Tensor-only transform must reject RecordGradientSlotsV1.
    let (transform, mir_validation, mut result_contract) =
        valid_proof_chain("same_shape_addita_2x2");
    result_contract.contract.abi = AirMirBackwardResultAbiKind::RecordGradientSlotsV1;
    let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&result_contract),
    })
    .expect_err("tensor-only transform must reject RecordGradientSlotsV1");
    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
    );

    // 2. Record-slot transform must reject OrderedGradientTupleV0 and accept RecordGradientSlotsV1.
    let (mut record_transform, mir_validation, mut record_result_contract) =
        valid_proof_chain("same_shape_addita_2x2");
    let record_slot_id = AirValueId(900);
    let tuple_id = record_transform
        .function
        .body
        .result
        .expect("tuple result value");
    let tuple_ty = record_transform.function.return_ty;
    record_transform.function.body.bindings.push(AirBinding {
        value: record_slot_id,
        expr: AirExpr::Record { fields: Vec::new() },
        ty: tuple_ty,
        span: test_span(),
        role: AirOriginRole::Primal,
    });
    if let Some(tuple_binding) = record_transform
        .function
        .body
        .bindings
        .iter_mut()
        .find(|binding| binding.value == tuple_id)
        && let AirExpr::Tuple(elems) = &mut tuple_binding.expr
    {
        elems[0] = record_slot_id;
    }

    record_result_contract.contract.abi = AirMirBackwardResultAbiKind::OrderedGradientTupleV0;
    let errors = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&record_transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&record_result_contract),
    })
    .expect_err("record-slot transform must reject OrderedGradientTupleV0");
    assert_has_error(
        &errors,
        AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
    );

    record_result_contract.contract.abi = AirMirBackwardResultAbiKind::RecordGradientSlotsV1;
    let admitted = admit_generated_gradient_check(AirGradientCheckAdmissionInputs {
        generated_differentiable_eligibility: Some(&eligibility),
        transform: Some(&record_transform),
        mir_validation: Some(&mir_validation),
        result_contract: Some(&record_result_contract),
    })
    .expect("record-slot transform with RecordGradientSlotsV1 should admit");
    assert_eq!(
        admitted.result_abi,
        AirMirBackwardResultAbiKind::RecordGradientSlotsV1
    );
}
