use super::inference_test::{matmul_f64_tensor_seed_function, rms_norm_function};
use super::*;

#[test]
fn elementwise_library_selection_uses_typed_operation() {
    let mut program = elementwise_device_program();
    program.kernels[0].entry = "unrelated_symbol".to_owned();
    program.kernels[0].library_operation = crate::device_plan_compiler::LibraryOperation::SwiGlu;
    assert_eq!(
        executor_plan_extension(&program).selections[0]
            .library_entry
            .as_deref(),
        Some("swiglu")
    );

    program.kernels[0].library_operation =
        crate::device_plan_compiler::LibraryOperation::ResidualRmsNorm;
    assert_eq!(
        executor_plan_extension(&program).selections[0]
            .library_entry
            .as_deref(),
        Some("residual")
    );

    program.kernels[0].library_operation = crate::device_plan_compiler::LibraryOperation::Generated;
    assert_eq!(
        executor_plan_extension(&program).selections[0]
            .library_entry
            .as_deref(),
        None
    );
}

// -----------------------------------------------------------------------
// Plan mapping (typed op → plan).
// -----------------------------------------------------------------------

#[test]
fn sum_maps_to_tree_reduction() {
    let signature = reduction_signature(1024, 256, 4);
    let contract = CollectionOpContract::Reduction {
        length: 1024,
        workgroup_x: 256,
        partials: 4,
    };
    let plan = plan_for_collection_op(&signature, &contract, MirCollectionOp::Sum, None)
        .expect("Sum under a reduction contract carries a plan");
    let CollectionKernelPlan::TreeReduction(reduction) = &plan else {
        panic!("Sum must map to a tree-reduction plan, got {plan:?}");
    };
    assert_eq!(reduction.op, ReduceOp::Sum);
    assert_eq!(reduction.length, 1024);
    assert_eq!(reduction.workgroup_x, 256);
    assert_eq!(reduction.partials, 4);
}

#[test]
fn tensor_mean_maps_to_tree_reduction() {
    let signature = reduction_signature(1024, 256, 4);
    let contract = CollectionOpContract::Reduction {
        length: 1024,
        workgroup_x: 256,
        partials: 4,
    };
    let plan = plan_for_collection_op(&signature, &contract, MirCollectionOp::TensorMean, None)
        .expect("TensorMean under a reduction contract carries a plan");
    let CollectionKernelPlan::TreeReduction(reduction) = &plan else {
        panic!("TensorMean must map to a tree-reduction plan, got {plan:?}");
    };
    assert_eq!(reduction.op, ReduceOp::Mean);
}

#[test]
fn matmul_maps_to_tiled_matmul() {
    let shapes = MatMulShapes {
        m: 17,
        k: 12,
        n: 33,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
    };
    let signature = matmul_signature(shapes, 5, 3);
    let contract = CollectionOpContract::MatMul {
        dispatch: MatMulDispatch::Literal {
            dispatch_x: 5,
            dispatch_y: 3,
        },
    };
    let plan = plan_for_collection_op(
        &signature,
        &contract,
        MirCollectionOp::TensorMatMul,
        Some(shapes),
    )
    .expect("TensorMatMul under a matmul contract carries a plan");
    let CollectionKernelPlan::TiledMatMul(matmul) = &plan else {
        panic!("TensorMatMul must map to a tiled-matmul plan, got {plan:?}");
    };
    assert_eq!(matmul.m, 17);
    assert_eq!(matmul.k, 12);
    assert_eq!(matmul.n, 33);
    assert_eq!(
        matmul.shared_memory.shared_a.buffer_name,
        MATMUL_SHARED_A_BUFFER_NAME
    );
    assert_eq!(
        matmul.shared_memory.shared_b.buffer_name,
        MATMUL_SHARED_B_BUFFER_NAME
    );
}

#[test]
fn elementwise_op_under_recipe_contract_fails_closed() {
    // N3.2: an elementwise op under a recipe (reduction) contract is a
    // dispatch/op mismatch — the op-level mapping must never fall back to a
    // silent Elementwise. Elementwise kernels are decided by the
    // function-level scan ([`kernel_plan_for_function`]) from the body's
    // complete op set instead.
    let signature = reduction_signature(1024, 256, 4);
    let contract = CollectionOpContract::Reduction {
        length: 1024,
        workgroup_x: 256,
        partials: 4,
    };
    let error = plan_for_collection_op(&signature, &contract, MirCollectionOp::TensorRelu, None)
        .expect_err("elementwise op under a recipe contract must fail closed");
    assert!(
        error.message.contains("no kernel plan"),
        "expected the typed plan diagnostic, got: {}",
        error.message
    );
}

#[test]
fn kernel_plan_for_function_derives_reduction_plan() {
    let mut types = TypeTable::new();
    let function = reduction_function(&mut types, 1024);
    let signature = reduction_signature(1024, 256, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("reduction function facts resolve")
        .expect("reduction function carries a recipe plan");
    // A carried plan built by the same typed mapping agrees exactly.
    let carried = carried_reduction_plan(1024, 256, 4);
    assert!(carried_plan_agrees(&carried, Some(&derived)));
    assert_eq!(carried, derived);
}

/// `wt = permute([1, 0], w); y = matmul(x, wt); return y` — the resident rank-2
/// permute swap over an unwritten parameter, as a whole-function kernel body. The
/// physical source is `[n, k]`; the swap view `wt` is `[k, n]`.
fn permute_matmul_function(
    left: MirType,
    source: MirType,
    view: MirType,
    out: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: left,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: source,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: view,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: out,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TensorPermute(
                                radix_mir::MirTensorPermute::from_usizes(&[1, 0])
                                    .expect("swap map"),
                            ),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            return_ty: view,
                        },
                    },
                    span: test_span(),
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            ],
                            return_ty: out,
                        },
                    },
                    span: test_span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: out,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

#[test]
fn kernel_plan_for_function_derives_matmul_plan() {
    let mut types = TypeTable::new();
    let function = matmul_function(&mut types);
    let shapes = MatMulShapes {
        m: 17,
        k: 12,
        n: 33,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
    };
    let signature = matmul_signature(shapes, 5, 3);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("matmul function facts resolve")
        .expect("matmul function carries a recipe plan");
    assert!(matches!(derived, CollectionKernelPlan::TiledMatMul(_)));
    let CollectionKernelPlan::TiledMatMul(plan) = &derived else {
        unreachable!();
    };
    assert!(
        !plan.right_transposed,
        "the contiguous product plan stays untransposed"
    );
}

#[test]
fn kernel_plan_for_function_folds_resident_permute_swap_into_right_transposed() {
    let mut types = TypeTable::new();
    let left = rank2_tensor_ty(&mut types, [17, 12]);
    let source = rank2_tensor_ty(&mut types, [33, 12]);
    let view = rank2_tensor_ty(&mut types, [12, 33]);
    let out = rank2_tensor_ty(&mut types, [17, 33]);
    let function = permute_matmul_function(left, source, view, out);
    let shapes = MatMulShapes {
        m: 17,
        k: 12,
        n: 33,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
    };
    let signature = matmul_signature(shapes, 5, 3);
    // The same shapes without the swap keep the contiguous product plan.
    let plain = matmul_function(&mut types);
    let validation = MirValidationContext::new(&types);
    // The permute swap carries no recipe of its own, so the whole-function plan folds
    // it even without the resident-transpose opt-in: the product reads the physical
    // `[33, 12]` source out-major.
    for opt_in in [false, true] {
        let derived = kernel_plan_for_function_with_resident_transposes(
            &function,
            &signature,
            &validation,
            opt_in,
            true,
        )
        .expect("permute body facts resolve")
        .expect("the product carries the plan");
        let CollectionKernelPlan::TiledMatMul(plan) = &derived else {
            panic!("the product carries the recipe, got {derived:?}");
        };
        assert!(
            plan.right_transposed,
            "the resident swap folds without asking for it (opt_in={opt_in})"
        );
        assert_eq!((plan.m, plan.k, plan.n), (17, 12, 33));
        assert_eq!((plan.batch, plan.right_batch), (1, 1));
    }
    // The materialized test control withdraws the permute-swap recognition too: the swap
    // is a recipe of its own again, so the whole-function product plan is not offered.
    let materialized = kernel_plan_for_function_with_resident_transposes(
        &function,
        &signature,
        &validation,
        false,
        false,
    );
    assert!(
        matches!(materialized, Err(_) | Ok(None))
            || matches!(&materialized, Ok(Some(CollectionKernelPlan::TiledMatMul(plan))) if !plan.right_transposed),
        "the control keeps the swap out of the product plan: {materialized:?}"
    );
    let derived = kernel_plan_for_function(&plain, &signature, &validation)
        .expect("plain facts resolve")
        .expect("the plain product carries the plan");
    let CollectionKernelPlan::TiledMatMul(plan) = &derived else {
        panic!("the plain product carries the recipe, got {derived:?}");
    };
    assert!(!plan.right_transposed);
}

#[test]
fn kernel_plan_for_function_is_none_for_elementwise_function() {
    let mut types = TypeTable::new();
    let function = elementwise_function(&mut types);
    let signature = reduction_signature(1024, 256, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("elementwise facts resolve");
    assert!(derived.is_none());
    // An elementwise kernel unit carries the no-recipe plan; the agreement
    // predicate matches it to the `None` derivation.
    assert!(carried_plan_agrees(
        &CollectionKernelPlan::Elementwise,
        derived.as_ref()
    ));
    // A carried recipe on a function without one must fail the cross-check.
    let carried = carried_reduction_plan(1024, 256, 4);
    assert!(!carried_plan_agrees(&carried, derived.as_ref()));
}

#[test]
fn carried_resources_agree_accepts_unified_inout_on_coherent_abi() {
    // A unified intermediate carries InOut on slots whose ABI is a coherent
    // (Input, Read) or (Output, Write) pair.
    let signature = reduction_signature(4, 1, 1);
    let carried = vec![
        resource(
            identity(1, "x", BufferRole::InOut),
            version(1, signature.input.element_ty, 4),
            0,
            MirKernelResourceAccess::Read,
        ),
        resource(
            identity(2, "y", BufferRole::InOut),
            version(1, signature.output.element_ty, 1),
            1,
            MirKernelResourceAccess::Write,
        ),
    ];
    assert!(carried_resources_agree(&carried, &signature));
}

#[test]
fn carried_resources_agree_rejects_inout_on_incoherent_abi() {
    // InOut does not paper over an incoherent ABI pair (writing an input).
    let mut signature = reduction_signature(4, 1, 1);
    signature.input.access = MirKernelResourceAccess::Write;
    let carried = vec![
        resource(
            identity(1, "x", BufferRole::InOut),
            version(1, signature.input.element_ty, 4),
            0,
            MirKernelResourceAccess::Write,
        ),
        resource(
            identity(2, "y", BufferRole::Output),
            version(1, signature.output.element_ty, 1),
            1,
            MirKernelResourceAccess::Write,
        ),
    ];
    assert!(!carried_resources_agree(&carried, &signature));
}

#[test]
fn library_dispatch_agreement_admits_extras_on_fresh_bindings() {
    // A fused library dispatch carries host-dispatch resources (the K/V
    // weights and outputs of a QkvProjection launch) on bindings outside
    // the carrier signature.
    let signature = reduction_signature(4, 1, 1);
    let mut carried = vec![
        resource(
            identity(1, "x", BufferRole::Input),
            version(1, signature.input.element_ty, 4),
            0,
            MirKernelResourceAccess::Read,
        ),
        resource(
            identity(2, "y", BufferRole::Output),
            version(1, signature.output.element_ty, 1),
            1,
            MirKernelResourceAccess::Write,
        ),
    ];
    let dispatch_extras = vec![
        resource(
            identity(3, "k_weight", BufferRole::Input),
            version(1, signature.input.element_ty, 8),
            2,
            MirKernelResourceAccess::Read,
        ),
        resource(
            identity(4, "k_out", BufferRole::Output),
            version(1, signature.output.element_ty, 2),
            3,
            MirKernelResourceAccess::ReadWrite,
        ),
    ];
    carried.extend(dispatch_extras);
    assert!(carried_resources_agree_for_library_dispatch(
        &carried, &signature
    ));
    // The exact predicate still fails the same carried list — the superset
    // tolerance is scoped to library dispatches, never the default law.
    assert!(!carried_resources_agree(&carried, &signature));
}

#[test]
fn library_dispatch_agreement_keeps_exact_law_on_signature_slots() {
    // The fused admission is not a weakening: a signature slot with wrong
    // typed facts, or a missing signature slot, still fails closed.
    let signature = reduction_signature(4, 1, 1);
    let wrong_count = vec![
        resource(
            identity(1, "x", BufferRole::Input),
            version(1, signature.input.element_ty, 5),
            0,
            MirKernelResourceAccess::Read,
        ),
        resource(
            identity(2, "y", BufferRole::Output),
            version(1, signature.output.element_ty, 1),
            1,
            MirKernelResourceAccess::Write,
        ),
    ];
    assert!(!carried_resources_agree_for_library_dispatch(
        &wrong_count,
        &signature
    ));
    let missing_output = vec![resource(
        identity(1, "x", BufferRole::Input),
        version(1, signature.input.element_ty, 4),
        0,
        MirKernelResourceAccess::Read,
    )];
    assert!(!carried_resources_agree_for_library_dispatch(
        &missing_output,
        &signature
    ));
}

#[test]
fn carried_plan_agrees_rejects_recipe_mismatch() {
    let mut types = TypeTable::new();
    let function = reduction_function(&mut types, 1024);
    let signature = reduction_signature(1024, 256, 4);
    let validation = MirValidationContext::new(&types);
    let derived =
        kernel_plan_for_function(&function, &signature, &validation).expect("facts resolve");
    // A no-recipe carried plan on a function that carries a recipe is a
    // contradiction (and vice versa).
    assert!(!carried_plan_agrees(
        &CollectionKernelPlan::Elementwise,
        derived.as_ref()
    ));
}

#[test]
fn contract_shape_signature_output_carries_produced_local() {
    // A2-2b: a recipe subchain's contract output records the local its
    // recipe statement produces. Decomposition subchains share the source
    // function's local tables, so the producer's `MirLocal` origin joins the
    // companion consumer (same function, same local) by semantic identity —
    // the forward-save value the companion reads comes from an EARLIER
    // subchain of the same decomposed function.
    let mut types = TypeTable::new();
    let reduction = reduction_function(&mut types, 1024);
    let matmul = matmul_function(&mut types);
    let transpose = transpose_rank2_function(&mut types);
    let validation = MirValidationContext::new(&types);

    let reduction_contract = CollectionOpContract::Reduction {
        length: 1024,
        workgroup_x: 256,
        partials: 4,
    };
    let reduction_signature =
        contract_shape_signature(&reduction, &reduction_contract, &validation)
            .expect("reduction contract shape resolves");
    assert_eq!(
        reduction_signature.output.source_local,
        Some(MirLocalId(1)),
        "reduction output must carry the recipe statement's destination local"
    );

    let matmul_contract = CollectionOpContract::MatMul {
        dispatch: MatMulDispatch::Literal {
            dispatch_x: 5,
            dispatch_y: 3,
        },
    };
    let matmul_signature = contract_shape_signature(&matmul, &matmul_contract, &validation)
        .expect("matmul contract shape resolves");
    assert_eq!(
        matmul_signature.output.source_local,
        Some(MirLocalId(2)),
        "matmul output must carry the recipe statement's destination local"
    );

    let transpose_contract = CollectionOpContract::Transpose { m: 4, n: 4 };
    let transpose_signature =
        contract_shape_signature(&transpose, &transpose_contract, &validation)
            .expect("transpose contract shape resolves");
    assert_eq!(
        transpose_signature.output.source_local,
        Some(MirLocalId(1)),
        "transpose output must carry the recipe statement's destination local"
    );
}

/// Recipe signatures must preserve each tensor's own element type, including
/// the primary output when decomposition leaves no explicit output parameter.
#[test]
fn mixed_bf16_matmul_contract_signatures_keep_f32_right_and_output() {
    for runtime in [false, true] {
        for vector in [false, true] {
            let mut types = TypeTable::new();
            types.sized_numeric(Primitive::Int, NumericWidth::U32);
            let bf16 = types.sized_numeric(Primitive::Float, NumericWidth::BF16);
            let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
            let inner = if runtime { Err(0) } else { Ok(64) };
            let left_f32 = rank2_tensor_ty_mixed(&mut types, [Ok(32), inner]);
            let Type::Tensor(_, left_shape) = *types.get(left_f32.semantic_id()) else {
                panic!("fixture is a tensor");
            };
            let left = MirType::semantic(types.intern(Type::Tensor(bf16, left_shape)));
            let (right, out) = if vector {
                let right_shape =
                    match inner {
                        Ok(count) => types.intern_index(IndexExpr::Literal(count)),
                        Err(parameter) => types.intern_index(IndexExpr::Runtime(
                            RuntimeExtentId::ScalarParameter { parameter },
                        )),
                    };
                (
                    MirType::semantic(types.intern(Type::Tensor(f32, right_shape))),
                    tensor_ty(&mut types, 32),
                )
            } else {
                (
                    rank2_tensor_ty_mixed(&mut types, [inner, Ok(32)]),
                    rank2_tensor_ty(&mut types, [32, 32]),
                )
            };
            let function = matmul_function_over(left, right, out);
            let validation = MirValidationContext::new(&types);
            let contract = collection_op_contract(&function, &validation)
                .expect("mixed matmul contract resolves")
                .expect("matmul has a contract");
            let shape = contract_shape_signature(&function, &contract, &validation)
                .expect("mixed matmul recipe signature");
            let emission = subchain_signature_for_emission(&function, &contract, &validation, &[])
                .expect("mixed matmul emission signature");
            for signature in [shape, emission] {
                assert_eq!(signature.input.element_ty, MirType::semantic(bf16));
                assert_eq!(signature.extra_inputs[0].element_ty, MirType::semantic(f32));
                assert_eq!(signature.output.element_ty, MirType::semantic(f32));
                assert_eq!(
                    signature.output.element_count,
                    if vector { 32 } else { 1024 }
                );
            }
        }
    }
}

#[test]
fn contract_shape_signature_output_stays_synthetic_without_local_destination() {
    // A2-2b fallback: when the recipe statement's destination is not a plain
    // local (a temp), the contract output keeps `source_local: None` and the
    // Synthetic origin fallback stays honest.
    let mut types = TypeTable::new();
    let tensor = tensor_ty(&mut types, 1024);
    let validation = MirValidationContext::new(&types);
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: tensor,
            mutable: false,
            span: test_span(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(radix_mir::MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: tensor,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    };
    let contract = CollectionOpContract::Reduction {
        length: 1024,
        workgroup_x: 256,
        partials: 4,
    };
    let signature = contract_shape_signature(&function, &contract, &validation)
        .expect("reduction contract shape resolves");
    assert_eq!(
        signature.output.source_local, None,
        "a non-local destination must leave the Synthetic origin fallback intact"
    );
}

// -----------------------------------------------------------------------
// Fail-closed plan surface (N3.2: no plan is an error, never Elementwise).
// -----------------------------------------------------------------------

#[test]
fn unplannable_collection_op_fails_closed_with_typed_diagnostic() {
    // S6-P1 admission test replacement: a device-routed function emitting
    // the GENUINELY unplannable TensorRank (no recipe, not an
    // elementwise transform) must fail with the typed diagnostic, never a
    // silent Elementwise. (The former fixture used TensorCruxEntropia,
    // which cross-entropy admission promotes to the CruxEntropia recipe.)
    let mut types = TypeTable::new();
    let function = tensor_rank_function(&mut types);
    let signature = reduction_signature(1024, 256, 4);
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(&function, &signature, &validation)
        .expect_err("TensorRank must fail the plan pass");
    assert!(
        error.message.contains("TensorRank"),
        "diagnostic must name the op, got: {}",
        error.message
    );
    assert!(
        error.message.contains("no kernel plan"),
        "diagnostic must say no kernel plan, got: {}",
        error.message
    );
}

// -----------------------------------------------------------------------
// S6-P1 transformer admission (TensorSumAxis / softmax / layer-norm resolve
// a single carried recipe; re-derivation agrees with carried plans).
// -----------------------------------------------------------------------

#[test]
fn softmax_function_resolves_row_softmax_plan() {
    // A softmax-bearing body resolves the RowSoftmax recipe over the last
    // (row) axis — S6-P1 closes the N3.2 fail-closed for this op.
    let mut types = TypeTable::new();
    let function = softmax_rank2_function(&mut types);
    let signature = transformer_signature(16, 16);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("softmax function facts resolve")
        .expect("softmax function carries a recipe plan");
    let CollectionKernelPlan::RowSoftmax(plan) = &derived else {
        panic!("softmax body must derive a row-softmax plan, got {derived:?}");
    };
    assert_eq!(plan.axis, 1, "row softmax normalizes over the last axis");
    derived.validate().expect("the derived plan validates");
    // A carried plan built from the same typed facts agrees exactly.
    let carried = CollectionKernelPlan::RowSoftmax(crate::kernel_plan::RowSoftmaxPlan {
        dims: crate::kernel_plan::RowOpDims::Literal { rows: 4, width: 4 },
        axis: 1,
        batched: None,
    });
    assert!(carried_plan_agrees(&carried, Some(&derived)));
}

#[test]
fn sum_axis_function_resolves_axis_reduction_plan() {
    // A TensorSumAxis-bearing body resolves the AxisReduction recipe with
    // `op: Sum` and the axis from the trailing const operand.
    let mut types = TypeTable::new();
    let function = sum_axis_function(&mut types);
    let signature = transformer_signature(16, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("sum_axis function facts resolve")
        .expect("sum_axis function carries a recipe plan");
    let CollectionKernelPlan::AxisReduction(plan) = &derived else {
        panic!("sum_axis body must derive an axis-reduction plan, got {derived:?}");
    };
    assert_eq!(plan.op, crate::kernel_plan::ReduceOp::Sum);
    assert_eq!(plan.axis, 1, "axis comes from the trailing const operand");
    derived.validate().expect("the derived plan validates");
    // A carried plan built from the same typed facts agrees exactly.
    let carried = CollectionKernelPlan::AxisReduction(crate::kernel_plan::AxisReductionPlan {
        op: crate::kernel_plan::ReduceOp::Sum,
        axis: 1,
        projection: radix_mir::abi::ReducedProjection {
            axis_extent: 4,
            inner_stride: 1,
        },
    });
    assert!(carried_plan_agrees(&carried, Some(&derived)));
}

/// The keep-dims `SumAxis` subchain shape (mirrors `bert_tiny_backward__13`):
/// `t = sum_axis(x, 1); u = t / divisor; v = fill(x, u); w = x - v;
/// q = w * w; return (t, w, q)` over `[2,8]` tensors. The recipe output is
/// the REDUCED `[2]` result while the folded elementwise tail produces the
/// full-shape `[2,8]` consumed outputs.
fn keep_dims_sum_axis_tail_function(types: &mut TypeTable) -> MirFunction {
    let tensor = rank2_tensor_ty(types, [2, 8]);
    let tuple = MirType::semantic(types.intern(Type::Tuple(vec![tensor.semantic_id(); 3])));
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(48),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(63),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: (64..69)
            .map(|id| MirLocal {
                id: MirLocalId(id),
                name: None,
                ty: tensor,
                mutable: false,
                span: test_span(),
            })
            .chain(std::iter::once(MirLocal {
                id: MirLocalId(69),
                name: None,
                ty: tuple,
                mutable: false,
                span: test_span(),
            }))
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(64))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(48))),
                                MirOperand::Constant(MirConstant::Int(1)),
                            ],
                            return_ty: tensor,
                        },
                    },
                    span: test_span(),
                },
                tensor_kernel_collection_call(MirCollectionOp::TensorDiv, &[64, 63], 65, tensor),
                tensor_kernel_collection_call(MirCollectionOp::TensorFill, &[48, 65], 66, tensor),
                tensor_kernel_collection_call(MirCollectionOp::TensorSub, &[48, 66], 67, tensor),
                tensor_kernel_collection_call(MirCollectionOp::TensorMul, &[67, 67], 68, tensor),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(69)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tuple,
                            fields: MirAggregateFields::Ordered(
                                [64u32, 67, 68]
                                    .into_iter()
                                    .map(|id| {
                                        MirAggregateItem::Operand(MirOperand::Place(
                                            MirPlace::local(MirLocalId(id)),
                                        ))
                                    })
                                    .collect(),
                            ),
                        },
                    },
                    span: test_span(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(69),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: tuple,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// A local-destination collection-call statement (the test fixtures'
/// elementwise shape).
pub(super) fn tensor_kernel_collection_call(
    op: MirCollectionOp,
    args: &[u32],
    destination: u32,
    ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args: args
                    .iter()
                    .map(|&local| MirOperand::Place(MirPlace::local(MirLocalId(local))))
                    .collect(),
                return_ty: ty,
            },
        },
        span: test_span(),
    }
}

/// R6 (P1) transformer dispatch: a keep-dims `SumAxis` subchain whose folded
/// elementwise tail carries full-shape consumed outputs dispatches over the
/// UNION of the output extents — the reduced `[2]` recipe output plus the
/// `[2,8]` (16-element) tail outputs — so no tail element is left
/// unwritten. Same-shape recipes (softmax / layer-norm) keep their
/// full-shape dispatch.
#[test]
fn transformer_subchain_dispatch_covers_the_union_of_output_extents() {
    let mut types = TypeTable::new();
    let function = keep_dims_sum_axis_tail_function(&mut types);
    let validation = MirValidationContext::new(&types);
    let signature = transformer_subchain_signature_for_emission(
        &function,
        MirCollectionOp::TensorSumAxis,
        &validation,
        &[MirLocalId(64), MirLocalId(67), MirLocalId(68)],
    )
    .expect("keep-dims SumAxis subchain signature resolves");
    assert_eq!(
        signature.dispatch_size.x, 16,
        "the SumAxis subchain must dispatch over the union (max of the \
         reduced [2] recipe output and the [2,8] tail outputs), got {:?}",
        signature.dispatch_size
    );
    assert_eq!(
        signature.output.element_count, 2,
        "the recipe output keeps the SumAxis-aware reduced count"
    );
    assert_eq!(
        signature.extra_outputs.len(),
        2,
        "the folded tail's consumed outputs stay bound as extra outputs"
    );
    for extra in &signature.extra_outputs {
        assert_eq!(
            extra.element_count, 16,
            "the tail outputs keep their full shape"
        );
    }

    // A same-shape transformer recipe (softmax) keeps its full-shape
    // dispatch — the union equals the recipe output count.
    let mut softmax_types = TypeTable::new();
    let softmax = softmax_rank2_function(&mut softmax_types);
    let softmax_validation = MirValidationContext::new(&softmax_types);
    let softmax_signature = transformer_subchain_signature_for_emission(
        &softmax,
        MirCollectionOp::TensorSoftmax,
        &softmax_validation,
        &[MirLocalId(1)],
    )
    .expect("softmax subchain signature resolves");
    assert_eq!(
        softmax_signature.dispatch_size.x, 16,
        "a same-shape recipe's union dispatch equals its full output count"
    );
}

/// The whole-function plan gate: a kernel signature whose storage-buffer
/// count exceeds the active [`StorageBufferLimitRecord`] (shared default:
/// minimum capacity across admitted lanes) is refused with a typed diagnostic so the callers fall
/// through to the decomposition split — never a silent Elementwise floor.
#[test]
fn kernel_plan_refuses_signature_over_the_buffer_binding_maximum() {
    let mut types = TypeTable::new();
    let function = elementwise_function(&mut types);
    let mut signature = reduction_signature(4, 1, 1);
    // Bloat the signature to 32 storage buffers: the input + output already
    // occupy bindings 0 and 1; 30 extra inputs push past the maximum.
    let element_ty = signature.input.element_ty;
    for binding in 2..32u32 {
        signature.extra_inputs.push(MirKernelResource {
            group: 0,
            binding,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty,
            element_count: 4,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        });
    }
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(&function, &signature, &validation)
        .expect_err("a signature over the binding maximum must be refused");
    assert!(
        error.message.contains("binding maximum"),
        "the diagnostic must name the budget, got: {}",
        error.message
    );
}

#[test]
fn layer_norm_function_resolves_layer_normalization_plan() {
    // A layer-norm-bearing body resolves the LayerNormalization recipe with
    // the axis (and epsilon) from the const operands.
    let mut types = TypeTable::new();
    let function = layer_norm_function(&mut types);
    let signature = transformer_signature(16, 16);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("layer-norm function facts resolve")
        .expect("layer-norm function carries a recipe plan");
    let CollectionKernelPlan::LayerNormalization(plan) = &derived else {
        panic!("layer-norm body must derive a layer-normalization plan, got {derived:?}");
    };
    assert_eq!(plan.axis, 1, "axis comes from the const operands");
    derived.validate().expect("the derived plan validates");
    // A carried plan built from the same typed facts agrees exactly.
    let carried =
        CollectionKernelPlan::LayerNormalization(crate::kernel_plan::LayerNormalizationPlan {
            dims: crate::kernel_plan::RowOpDims::Literal { rows: 4, width: 4 },
            axis: 1,
            epsilon: PlanEpsilon::F32(1e-5_f32.to_bits()),
        });
    assert!(carried_plan_agrees(&carried, Some(&derived)));
}

#[test]
fn elementwise_op_feeding_softmax_derives_row_softmax_plan() {
    // N3.2: an elementwise transform (mul) feeding the admitted softmax
    // recipe still derives the softmax plan from the complete op set — the
    // former "an elementwise op does not excuse an unplannable sibling"
    // boundary is now an admission boundary.
    let mut types = TypeTable::new();
    let function = mul_softmax_function(&mut types);
    let signature = transformer_signature(4, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("mul+softmax body facts resolve")
        .expect("mul+softmax body carries the softmax recipe");
    let CollectionKernelPlan::RowSoftmax(plan) = &derived else {
        panic!("mul+softmax body must derive a row-softmax plan, got {derived:?}");
    };
    assert_eq!(plan.axis, 0, "rank-1 [4] softmax is over axis 0");
}

#[test]
fn transformer_recipe_kinds_are_typed() {
    // The RecipeKind tag mirrors the new plan variants (hosts and backends
    // switch on the tag for launch semantics).
    assert_eq!(
        RecipeKind::from_plan(&CollectionKernelPlan::AxisReduction(
            crate::kernel_plan::AxisReductionPlan {
                op: crate::kernel_plan::ReduceOp::Sum,
                axis: 1,
                projection: radix_mir::abi::ReducedProjection {
                    axis_extent: 4,
                    inner_stride: 1,
                },
            }
        )),
        RecipeKind::AxisReduction
    );
    assert_eq!(
        RecipeKind::from_plan(&CollectionKernelPlan::RowSoftmax(
            crate::kernel_plan::RowSoftmaxPlan {
                dims: crate::kernel_plan::RowOpDims::Literal { rows: 1, width: 1 },
                axis: 1,
                batched: None
            }
        )),
        RecipeKind::RowSoftmax
    );
    assert_eq!(
        RecipeKind::from_plan(&CollectionKernelPlan::LayerNormalization(
            crate::kernel_plan::LayerNormalizationPlan {
                dims: crate::kernel_plan::RowOpDims::Literal { rows: 1, width: 1 },
                axis: 1,
                epsilon: PlanEpsilon::Dynamic,
            }
        )),
        RecipeKind::LayerNormalization
    );
}

#[test]
fn transformer_plans_report_zero_shared_memory() {
    // The transformer recipes declare no shared-memory layout (each row is
    // one thread's serial pass), so the launch descriptor reports a zero
    // workgroup-memory footprint.
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    let input = identity(1, "x", BufferRole::Input);
    let output = identity(2, "y", BufferRole::Output);
    let kernel = KernelUnit {
        function: MirFunctionId(0),
        entry: "softmaxa".to_owned(),
        library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
        plan: CollectionKernelPlan::RowSoftmax(crate::kernel_plan::RowSoftmaxPlan {
            dims: crate::kernel_plan::RowOpDims::Literal { rows: 4, width: 4 },
            axis: 1,
            batched: None,
        }),
        resources: vec![
            resource(
                input,
                version(1, element_ty, 16),
                0,
                MirKernelResourceAccess::Read,
            ),
            resource(
                output,
                version(1, element_ty, 16),
                1,
                MirKernelResourceAccess::Write,
            ),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 16, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 16, y: 1, z: 1 },
        },
    };
    let descriptor = KernelLaunchDescriptor::from_kernel_unit(&kernel, 0);
    assert_eq!(descriptor.recipe, RecipeKind::RowSoftmax);
    assert_eq!(descriptor.shared_memory_bytes, 0);
}

#[test]
fn tensor_unary_admission_declares_exp_and_sqrt() {
    // S6-P1: the MIR-level tensor-unary admission declares Exp/Sqrt (the
    // softmax exp and the LayerNorm sqrt lanes) alongside the pre-existing
    // elementwise tensor unaries — the emitter dispatch seam P2/P3 consume.
    assert!(is_admitted_tensor_unary(MirUnOp::Exp));
    assert!(is_admitted_tensor_unary(MirUnOp::Sqrt));
    assert!(is_admitted_tensor_unary(MirUnOp::Tanh));
    assert!(is_admitted_tensor_unary(MirUnOp::Relu));
    assert!(is_admitted_tensor_unary(MirUnOp::Gelu));
    // A unary outside the admitted set has no elementwise arm.
    assert!(!is_admitted_tensor_unary(MirUnOp::Log));
    assert!(!is_admitted_tensor_unary(MirUnOp::Neg));
}

#[test]
fn transformer_subchain_signature_binds_operand_and_output() {
    // The S6-P1 emission seam: a transformer subchain's emission signature
    // binds the recipe operand as the read input, sizes the output from the
    // flattened output dims, and carries the recipe destination as the
    // output source local.
    let mut types = TypeTable::new();
    let function = sum_axis_function(&mut types);
    let validation = MirValidationContext::new(&types);
    let signature = transformer_subchain_signature_for_emission(
        &function,
        MirCollectionOp::TensorSumAxis,
        &validation,
        &[MirLocalId(1)],
    )
    .expect("sum_axis subchain emission signature resolves");
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(signature.input.element_count, 16);
    assert_eq!(signature.output.source_local, Some(MirLocalId(1)));
    assert_eq!(
        signature.output.element_count, 4,
        "sum over axis 1 of [4,4] yields 4 elements"
    );
    assert_eq!(signature.output.binding, 1);
    assert_eq!(signature.extra_inputs.len(), 0);
    assert_eq!(signature.extra_outputs.len(), 0);
    // The transformer-shaped signature carries the recipe's counts, so the
    // shared plan pass resolves the same plan from it.
    let plan = CollectionKernelPlan::from_transformer_op(
        &signature,
        &function,
        &validation,
        MirCollectionOp::TensorSumAxis,
    )
    .expect("the transformer-shaped signature resolves the carried plan");
    let carried = CollectionKernelPlan::AxisReduction(crate::kernel_plan::AxisReductionPlan {
        op: crate::kernel_plan::ReduceOp::Sum,
        axis: 1,
        projection: radix_mir::abi::ReducedProjection {
            axis_extent: 4,
            inner_stride: 1,
        },
    });
    assert!(carried_plan_agrees(&carried, Some(&plan)));
}

#[test]
fn rms_norm_signature_binds_gamma_as_a_kernel_resource() {
    // GEA2-U4a: gamma is a typed read resource, not a field on the stable
    // RmsNormalizationPlan. The source-shaped and emission signatures must
    // agree on x, gamma, output binding order.
    let mut types = TypeTable::new();
    let function = rms_norm_function(&mut types);
    let validation = MirValidationContext::new(&types);
    let shape = transformer_shape_signature(&function, MirCollectionOp::TensorRmsNorm, &validation)
        .expect("RMSNorm shape signature resolves");
    assert_eq!(shape.input.source_local, Some(MirLocalId(0)));
    assert_eq!(shape.input.element_count, 2 * 960);
    assert_eq!(shape.extra_inputs.len(), 1);
    assert_eq!(shape.extra_inputs[0].binding, 1);
    assert_eq!(shape.extra_inputs[0].source_local, Some(MirLocalId(1)));
    assert_eq!(shape.extra_inputs[0].element_count, 960);
    assert_eq!(shape.output.binding, 2);

    let emission = transformer_subchain_signature_for_emission(
        &function,
        MirCollectionOp::TensorRmsNorm,
        &validation,
        &[MirLocalId(2)],
    )
    .expect("RMSNorm emission signature resolves");
    assert_eq!(emission.extra_inputs.len(), 1);
    assert_eq!(emission.extra_inputs[0].source_local, Some(MirLocalId(1)));
    assert_eq!(emission.output.binding, 2);
    assert!(
        CollectionKernelPlan::from_transformer_op(
            &shape,
            &function,
            &validation,
            MirCollectionOp::TensorRmsNorm,
        )
        .is_some()
    );
}

#[test]
fn layer_norm_affine_emission_signature_binds_the_affine_peers() {
    // 3933dcd00's guard: `rope_table_local` reads `args[3]`, which an affine
    // layer-norm call fills with its GAMMA peer. Without the `is_rope()`
    // guard the gamma was mistaken for a RoPE table operand and marked
    // bound, so the data-flow tail dropped it from the emitted signature —
    // a non-RoPE call silently missing its affine input buffer. The
    // emission signature must carry BOTH affine peers as read inputs.
    let mut types = TypeTable::new();
    let function = layer_norm_affine_function(&mut types);
    let validation = MirValidationContext::new(&types);
    let signature = transformer_subchain_signature_for_emission(
        &function,
        MirCollectionOp::TensorLayerNorm,
        &validation,
        &[MirLocalId(3)],
    )
    .expect("affine layer-norm emission signature resolves");
    assert_eq!(
        signature.input.source_local,
        Some(MirLocalId(0)),
        "the recipe operand x stays the primary read input"
    );
    assert_eq!(
        signature
            .extra_inputs
            .iter()
            .filter(|resource| resource.source_local == Some(MirLocalId(1)))
            .count(),
        1,
        "gamma (args[3]) must be bound as a read input, never swallowed as a \
         RoPE table operand"
    );
    assert_eq!(
        signature
            .extra_inputs
            .iter()
            .filter(|resource| resource.source_local == Some(MirLocalId(2)))
            .count(),
        1,
        "beta (args[4]) must be bound as a read input"
    );
    assert_eq!(signature.extra_inputs.len(), 2);
    assert_eq!(signature.extra_inputs[0].binding, 1);
    assert_eq!(signature.extra_inputs[0].element_count, 4);
    assert_eq!(signature.extra_inputs[1].binding, 2);
    assert_eq!(signature.extra_inputs[1].element_count, 4);
    assert_eq!(
        signature.output.binding, 3,
        "the output binds after both affine peers"
    );
    assert_eq!(signature.output.source_local, Some(MirLocalId(3)));
}

#[test]
fn runtime_layer_norm_affine_resources_follow_all_data_bindings() {
    let mut types = TypeTable::new();
    let mut function = layer_norm_affine_function(&mut types);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let rows = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    let columns = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 1,
    }));
    let input_shape = types.intern_index(IndexExpr::Tuple(vec![rows, columns]));
    let input = MirType::semantic(types.intern(Type::Tensor(f32_ty, input_shape)));
    let affine_shape =
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
            parameter: 0,
            axis: 1,
        }));
    let affine = MirType::semantic(types.intern(Type::Tensor(f32_ty, affine_shape)));

    for param in &mut function.params {
        param.ty = if param.local == MirLocalId(0) {
            input
        } else {
            affine
        };
    }
    for local in &mut function.locals {
        local.ty = if local.id == MirLocalId(0) || local.id == MirLocalId(3) {
            input
        } else {
            affine
        };
    }
    function.return_ty = input;
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("layer-norm fixture begins with its runtime call");
    };
    call.return_ty = input;

    let validation = MirValidationContext::new(&types);
    let signature = transformer_subchain_signature_for_emission(
        &function,
        MirCollectionOp::TensorLayerNorm,
        &validation,
        &[MirLocalId(3)],
    )
    .expect("runtime affine layer-norm signature resolves");
    let mut bindings = vec![signature.input.binding, signature.output.binding];
    bindings.extend(
        signature
            .extra_inputs
            .iter()
            .map(|resource| resource.binding),
    );
    bindings.extend(
        signature
            .extra_outputs
            .iter()
            .map(|resource| resource.binding),
    );
    let binding_count = bindings.len();
    bindings.sort_unstable();
    bindings.dedup();
    assert_eq!(
        bindings.len(),
        binding_count,
        "resource bindings must be unique"
    );
    let extent_bindings: Vec<_> = signature
        .extra_inputs
        .iter()
        .filter(|resource| {
            matches!(
                resource.kind,
                MirKernelResourceKind::TensorAxisExtent { .. }
            )
        })
        .map(|resource| resource.binding)
        .collect();
    assert_eq!(extent_bindings, [4, 5]);
    assert_eq!(signature.output.binding, 3);
}

#[test]
fn kernel_plan_for_function_derives_transpose_plan() {
    // S5-U1 admission: a transpose-bearing body resolves the rank-2
    // Transpose recipe over the contract-shaped signature.
    let mut types = TypeTable::new();
    let function = transpose_rank2_function(&mut types);
    let signature = transpose_signature(4, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("transpose function facts resolve")
        .expect("transpose function carries a recipe plan");
    let CollectionKernelPlan::Transpose(plan) = &derived else {
        panic!("transpose body must derive a transpose plan, got {derived:?}");
    };
    assert_eq!((plan.m, plan.n), (4, 4));
    assert_eq!(plan.dispatch_x, 16);
    derived.validate().expect("transpose plan validates");
    // A carried transpose plan built by the same typed mapping agrees.
    let carried = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m: 4,
        n: 4,
        workgroup_x: crate::kernel_plan::TRANSPOSE_WORKGROUP_X,
        dispatch_x: 16,
        batched: None,
    });
    assert!(carried_plan_agrees(&carried, Some(&derived)));
}

#[test]
fn transpose_plan_is_recipe_kind_transpose() {
    // The RecipeKind tag mirrors the new plan variant (hosts and backends
    // switch on the tag for launch semantics).
    let mut types = TypeTable::new();
    let function = transpose_rank2_function(&mut types);
    let signature = transpose_signature(4, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("transpose facts resolve")
        .expect("transpose carries a recipe plan");
    assert_eq!(RecipeKind::from_plan(&derived), RecipeKind::Transpose);
}

#[test]
fn multi_op_body_mixed_elementwise_and_recipe_derives_recipe_plan() {
    // N3.2: a body mixing an elementwise transform (mul) with a recipe op
    // (Sum) is scanned across ALL statements — the derived plan is the
    // recipe. The old single-op scan saw only the first statement (mul) and
    // silently floored the reduction to Elementwise; the full scan fixes
    // that false floor.
    let mut types = TypeTable::new();
    let function = mul_sum_function(&mut types, 1024);
    let signature = reduction_signature(1024, 256, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("mul+sum body facts resolve")
        .expect("mul+sum body carries the reduction recipe");
    let CollectionKernelPlan::TreeReduction(reduction) = &derived else {
        panic!("mul+sum body must derive a tree-reduction plan, got {derived:?}");
    };
    assert_eq!(reduction.op, ReduceOp::Sum);
    assert_eq!(reduction.length, 1024);
}

#[test]
fn multi_op_body_conflicting_recipes_fail_closed() {
    // Two distinct recipe ops in one body cannot share one carried plan —
    // reject with a typed diagnostic, never guessed.
    let mut types = TypeTable::new();
    let function = sum_mean_function(&mut types, 1024);
    let signature = reduction_signature(1024, 256, 4);
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(&function, &signature, &validation)
        .expect_err("conflicting recipes must be rejected");
    assert!(
        error.message.contains("conflicting recipes"),
        "expected the conflicting-recipes diagnostic, got: {}",
        error.message
    );
}

#[test]
fn whole_function_plan_rejects_multiple_recipe_statements() {
    // Same-kind multiplicity is invisible to the deduplicated op scan (it
    // adopts the second recipe by plan equality while the matmul shape scan
    // reads only the first statement) — the live-recipe census fails closed
    // instead. Distinct-op mixes keep the "conflicting recipes" diagnostic
    // (the test above); this is the same-op tier.
    let mut types = TypeTable::new();
    let function = double_matmul_function(&mut types);
    let shapes = MatMulShapes {
        m: 17,
        k: 12,
        n: 33,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
    };
    let signature = matmul_signature(shapes, 5, 3);
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(&function, &signature, &validation)
        .expect_err("two live same-kind recipe statements must not resolve one plan");
    assert!(
        error.message.contains("one recipe statement per kernel"),
        "expected the census diagnostic, got: {}",
        error.message
    );
}

#[test]
fn multi_op_body_with_unplannable_op_fails_closed() {
    // An elementwise sibling does not excuse an unplannable statement — the
    // full scan still rejects it. (The former fixture used
    // mul+TensorCruxEntropia, which cross-entropy admission now plans, so
    // the genuinely-unplannable TensorRank carries the boundary.)
    let mut types = TypeTable::new();
    let function = mul_tensor_rank_function(&mut types);
    let signature = reduction_signature(1024, 256, 4);
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(&function, &signature, &validation)
        .expect_err("an elementwise op does not excuse an unplannable op");
    assert!(
        error.message.contains("TensorRank"),
        "diagnostic must name the unplannable op, got: {}",
        error.message
    );
}

#[test]
fn elementwise_only_multi_op_body_is_elementwise() {
    // A body whose ops are ALL elementwise transforms carries no recipe: the
    // scan decides `None` (elementwise), the typed decision — not a
    // fallback.
    let mut types = TypeTable::new();
    let function = add_mul_function(&mut types);
    let signature = reduction_signature(1024, 256, 4);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("elementwise-only body facts resolve");
    assert!(
        derived.is_none(),
        "an elementwise-only body carries no recipe"
    );
    assert!(carried_plan_agrees(
        &CollectionKernelPlan::Elementwise,
        derived.as_ref()
    ));
}

// -----------------------------------------------------------------------
// Launch-descriptor construction.
// -----------------------------------------------------------------------

#[test]
fn layer_norm_descriptor_reserves_no_shared_reduction_memory() {
    let plan =
        CollectionKernelPlan::LayerNormalization(crate::kernel_plan::LayerNormalizationPlan {
            dims: crate::kernel_plan::RowOpDims::Literal { rows: 3, width: 37 },
            axis: 1,
            epsilon: PlanEpsilon::F32(1e-5_f32.to_bits()),
        });
    assert_eq!(plan_shared_memory_bytes(&plan), 0);
}

#[test]
fn elementwise_kernel_descriptor_carries_typed_facts() {
    let program = elementwise_device_program();
    let descriptors = launch_descriptors(&program);
    assert_eq!(descriptors.len(), 1);
    let descriptor = &descriptors[0];
    assert_eq!(descriptor.kernel_index, 0);
    assert_eq!(descriptor.entry, "addita");
    assert_eq!(descriptor.recipe, RecipeKind::Elementwise);
    assert_eq!(descriptor.workgroup, MirWorkgroupSize { x: 8, y: 1, z: 1 });
    assert_eq!(
        descriptor.dispatch,
        MirKernelDispatchSize { x: 4, y: 1, z: 1 }
    );
    assert_eq!(
        descriptor.workgroup_count,
        MirKernelWorkgroupCount { x: 1, y: 1, z: 1 }
    );
    assert_eq!(descriptor.shared_memory_bytes, 0);
    assert_eq!(descriptor.slots.len(), 2);
    assert_eq!(
        descriptor.slots[0].binding,
        Binding {
            group: 0,
            binding: 0
        }
    );
    assert_eq!(descriptor.slots[0].element_count, 4);
    assert_eq!(descriptor.slots[0].role, BufferRole::Input);
    assert_eq!(
        descriptor.slots[1].binding,
        Binding {
            group: 0,
            binding: 1
        }
    );
    assert_eq!(descriptor.slots[1].role, BufferRole::Output);
}

#[test]
fn reduction_kernel_descriptor_reports_recipe_and_shared_memory() {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    let input = identity(1, "summa_in", BufferRole::Input);
    let output = identity(2, "summa_out", BufferRole::Output);
    let kernel = KernelUnit {
        function: MirFunctionId(0),
        entry: "summa".to_owned(),
        library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
        plan: carried_reduction_plan(1024, 256, 4),
        resources: vec![
            resource(
                input,
                version(1, element_ty, 1024),
                0,
                MirKernelResourceAccess::Read,
            ),
            resource(
                output,
                version(1, element_ty, 4),
                1,
                MirKernelResourceAccess::Write,
            ),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: 1024,
                y: 1,
                z: 1,
            },
            workgroup_count: MirKernelWorkgroupCount { x: 4, y: 1, z: 1 },
        },
    };
    let descriptor = KernelLaunchDescriptor::from_kernel_unit(&kernel, 0);
    assert_eq!(descriptor.entry, "summa");
    assert_eq!(descriptor.recipe, RecipeKind::TreeReduction);
    assert_eq!(descriptor.shared_memory_bytes, 256 * 4);
    assert_eq!(
        descriptor.workgroup_count,
        MirKernelWorkgroupCount { x: 4, y: 1, z: 1 }
    );
    assert_eq!(descriptor.slots.len(), 2);
}

#[test]
fn matmul_kernel_descriptor_reports_tiled_matmul_recipe() {
    let mut types = TypeTable::new();
    let element_ty = f32_ty(&mut types);
    let left = identity(1, "left", BufferRole::Input);
    let right = identity(2, "right", BufferRole::Input);
    let out = identity(3, "out", BufferRole::Output);
    let tile = 8;
    let tile_slots = tile * tile;
    let matmul_plan = crate::kernel_plan::MatMulPlan {
        dims: crate::kernel_plan::MatMulDims::Literal {
            m: 17,
            k: 12,
            n: 33,
        },
        m: 17,
        k: 12,
        n: 33,
        left_layout: radix_mir::MirScalarLayout::F32,
        right_layout: radix_mir::MirScalarLayout::F32,
        tile,
        workgroup_x: tile,
        workgroup_y: tile,
        shared_memory: MatMulSharedMemory {
            shared_a: SharedMemoryLayout {
                element_byte_width: 4,
                slot_count: tile_slots,
                buffer_name: MATMUL_SHARED_A_BUFFER_NAME.to_owned(),
            },
            shared_b: SharedMemoryLayout {
                element_byte_width: 4,
                slot_count: tile_slots,
                buffer_name: MATMUL_SHARED_B_BUFFER_NAME.to_owned(),
            },
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed: false,
        right_view: None,
    };
    let kernel = KernelUnit {
        function: MirFunctionId(0),
        entry: "multiplico".to_owned(),
        library_operation: crate::device_plan_compiler::LibraryOperation::Generated,
        plan: CollectionKernelPlan::TiledMatMul(matmul_plan),
        resources: vec![
            resource(
                left,
                version(1, element_ty, 17 * 12),
                0,
                MirKernelResourceAccess::Read,
            ),
            resource(
                right,
                version(1, element_ty, 12 * 33),
                1,
                MirKernelResourceAccess::Read,
            ),
            resource(
                out,
                version(1, element_ty, 17 * 33),
                2,
                MirKernelResourceAccess::Write,
            ),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 8, y: 8, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 5, y: 3, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 5, y: 3, z: 1 },
        },
    };
    let descriptor = KernelLaunchDescriptor::from_kernel_unit(&kernel, 0);
    assert_eq!(descriptor.recipe, RecipeKind::TiledMatMul);
    // Two `tile × tile` operand tiles: 2 × (64 slots × 4 bytes).
    assert_eq!(descriptor.shared_memory_bytes, 2 * 64 * 4);
    assert_eq!(descriptor.slots.len(), 3);
}

// -----------------------------------------------------------------------
// Subchain emission signatures (S5-W-A1: scalar data-flow admission).
// -----------------------------------------------------------------------

#[test]
fn f32_scalar_data_flow_param_resolves_in_subchain_emission_signature() {
    // S5-W-A1: the `mlp_backward` companion's recipe subchains carry a
    // SCALAR upstream seed (typed from the primal's f32 return) as a
    // data-flow param beyond the recipe operands. The emission signature
    // must bind it as a 1-element read input at the scalar's own type —
    // the pre-A1 blocker was `recipe operand requires a tensor type` on
    // EVERY non-operand param.
    let mut types = TypeTable::new();
    let seed_ty = f32_ty(&mut types);
    let function = matmul_scalar_seed_function(&mut types, seed_ty);
    let validation = MirValidationContext::new(&types);
    let contract = CollectionOpContract::MatMul {
        dispatch: MatMulDispatch::Literal {
            dispatch_x: 1,
            dispatch_y: 1,
        },
    };

    let signature = subchain_signature_for_emission(&function, &contract, &validation, &[])
        .expect("a scalar f32 data-flow param resolves in the emission signature");

    // Recipe operands bind first (input 0 = x, extra input 1 = w).
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(signature.extra_inputs.len(), 2, "w plus the scalar seed");
    assert_eq!(signature.extra_inputs[0].source_local, Some(MirLocalId(1)));
    // The f32 scalar seed binds as a 1-element read input at binding 2.
    let seed = &signature.extra_inputs[1];
    assert_eq!(seed.source_local, Some(MirLocalId(2)));
    assert_eq!(seed.binding, 2);
    assert_eq!(
        seed.element_ty,
        f32_ty(&mut types),
        "the scalar binds at its own f32 type"
    );
    assert_eq!(
        seed.element_count, 1,
        "a scalar data-flow input is 1 element"
    );
    assert_eq!(seed.role, MirKernelResourceRole::Input);
    assert_eq!(seed.access, MirKernelResourceAccess::Read);
    assert_eq!(
        signature.output.binding, 3,
        "the output binds after the recipe inputs and the scalar seed"
    );
}

#[test]
fn folded_elementwise_before_recipe_binds_recipe_operands() {
    // Decomposition folds a leading elementwise op into the adjacent recipe
    // subchain (`t = mul(x, w); s = sum(t)`). The emission signature must
    // bind the reduction input to the Sum operand (t), not the first
    // collection statement's operands (x, w).
    let mut types = TypeTable::new();
    let function = mul_sum_function(&mut types, 1024);
    let validation = MirValidationContext::new(&types);
    let contract = CollectionOpContract::Reduction {
        length: 1024,
        workgroup_x: 256,
        partials: 4,
    };

    let signature =
        subchain_signature_for_emission(&function, &contract, &validation, &[MirLocalId(3)])
            .expect("mul+sum emission signature resolves");

    assert_eq!(
        signature.input.source_local,
        Some(MirLocalId(2)),
        "the reduction input must be the Sum operand (mul result), not the first mul operand"
    );
    assert_eq!(
        signature.extra_inputs.len(),
        2,
        "x and w remain data-flow inputs of the folded mul"
    );
    assert_eq!(signature.extra_inputs[0].source_local, Some(MirLocalId(0)));
    assert_eq!(signature.extra_inputs[1].source_local, Some(MirLocalId(1)));
    assert_eq!(signature.output.source_local, Some(MirLocalId(3)));
}

#[test]
fn f64_scalar_data_flow_param_fails_closed_in_subchain_emission_signature() {
    // S5A-U2 (CTO correction): an f64 scalar data-flow param (a companion's
    // f64 upstream seed) over an f32 tensor graph FAILS CLOSED with the ABI's
    // typed diagnostic — the former graph-wide "all tensors are f32"
    // narrowing (D-6a) is gone, because graph shape proves nothing about an
    // individual f64 scalar's value. The MLP's scalar-return lane is f32
    // end-to-end now (the fixture returns f32), so the f64 shape is only a
    // regression boundary: no graph configuration may admit an f64 scalar.
    let mut types = TypeTable::new();
    let seed_ty = f64_ty(&mut types);
    let function = matmul_scalar_seed_function(&mut types, seed_ty);
    let validation = MirValidationContext::new(&types);
    let contract = CollectionOpContract::MatMul {
        dispatch: MatMulDispatch::Literal {
            dispatch_x: 1,
            dispatch_y: 1,
        },
    };

    let error = subchain_signature_for_emission(&function, &contract, &validation, &[])
        .expect_err("an f64 scalar data-flow param must fail closed");
    assert!(
        error.message.contains("kernel scalar layout f64"),
        "the diagnostic must name the unsupported scalar layout, got: {}",
        error.message
    );
}

#[test]
fn f64_scalar_return_local_fails_closed_in_subchain_emission_signature() {
    // S5A-U2: a scalar-return local (the f64 loss local shape) in a
    // subchain's consumed-output set over an f32 tensor graph ALSO fails
    // closed with the typed diagnostic — no f64 scalar admits at the device
    // boundary regardless of the operator graph.
    let mut types = TypeTable::new();
    let seed_ty = f64_ty(&mut types);
    let function = matmul_scalar_seed_function(&mut types, seed_ty);
    let validation = MirValidationContext::new(&types);
    let contract = CollectionOpContract::MatMul {
        dispatch: MatMulDispatch::Literal {
            dispatch_x: 1,
            dispatch_y: 1,
        },
    };

    // outputs = [recipe result (4), scalar-return local (2)] — the f64 scalar
    // local is an ADDITIONAL consumed output (D-2b-1 shape).
    let error = subchain_signature_for_emission(
        &function,
        &contract,
        &validation,
        &[MirLocalId(4), MirLocalId(2)],
    )
    .expect_err("an f64 scalar-return local must fail closed");

    assert!(
        error.message.contains("kernel scalar layout f64"),
        "the diagnostic must name the unsupported scalar layout, got: {}",
        error.message
    );
}

#[test]
fn f64_scalar_data_flow_param_fails_closed_for_f64_tensor_graph() {
    // The fail-closed boundary on an explicitly f64 operator graph: a
    // subchain whose recipe operand is an f64 tensor, with an f64 scalar
    // seed, keeps the existing fail-closed typed diagnostic — no f64 scalar
    // admits at the device boundary, never a silent truncation.
    let mut types = TypeTable::new();
    let seed_ty = f64_ty(&mut types);
    let function = matmul_f64_tensor_seed_function(&mut types, seed_ty);
    let validation = MirValidationContext::new(&types);
    let contract = CollectionOpContract::MatMul {
        dispatch: MatMulDispatch::Literal {
            dispatch_x: 1,
            dispatch_y: 1,
        },
    };

    let error = subchain_signature_for_emission(&function, &contract, &validation, &[])
        .expect_err("an f64 scalar over an f64 tensor graph must fail closed");
    assert!(
        error.message.contains("kernel scalar layout f64"),
        "the diagnostic must name the unsupported scalar layout, got: {}",
        error.message
    );
}
