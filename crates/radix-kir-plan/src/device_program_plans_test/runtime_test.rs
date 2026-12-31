use super::inference_test::{rms_norm_function, rope_function};
use super::planning_test::tensor_kernel_collection_call;
use super::*;

fn thread_declaration(lane_width: u32) -> radix_mir::MirFilumReduceOp {
    radix_mir::MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op: radix_mir::MirReduceOp::Sum,
        form: radix_mir::MirFilumForm::Declared,
        term_ty: MirType::semantic(radix_types::TypeId(0)),
        group: None,
        filum_binder: None,
        term_binder: MirLocalId(2),
        term_binder_name: None,
        coordinates: vec![radix_mir::MirFilumCoordinate {
            local: MirLocalId(3),
            name: None,
        }],
        lane_width,
        term_body: Vec::new(),
        term_captures: None,
        term_result: MirLocalId(4),
    }
}

fn thread_function(types: &mut TypeTable) -> MirFunction {
    let tensor = tensor_ty(types, 1024);
    let scalar = f32_ty(types);
    MirFunction {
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
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(thread_declaration(32)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: scalar,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: scalar,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

#[test]
fn kernel_plan_for_function_derives_distributed_sum_plan() {
    let mut types = TypeTable::new();
    let function = thread_function(&mut types);
    let signature = reduction_signature(1024, 32, 32);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("filum declaration facts resolve")
        .expect("filum function carries the declared recipe plan");
    let CollectionKernelPlan::DistributedSum(plan) = &derived else {
        panic!("filum declaration must resolve to DistributedSum, got {derived:?}");
    };
    assert_eq!(plan.length, 1024);
    assert_eq!(plan.workgroup_x, 32);
    assert_eq!(plan.partials, 32);
    assert_eq!(plan.thread.lane_width, 32);
    derived
        .validate()
        .expect("declared distributed sum plan validates");
}

#[test]
fn kernel_plan_for_function_reads_declared_thread_source_through_a_parameter_copy() {
    // Composition binds a callee's tensor parameter by a whole copy of the
    // caller's, so a declared thread inlined from a kernel helper reads the
    // copy. The copy is the parameter's storage: the plan must resolve to the
    // kernel's source buffer exactly as for the direct read.
    let mut types = TypeTable::new();
    let mut function = thread_function(&mut types);
    let tensor = function.locals[0].ty;
    function.locals.push(MirLocal {
        id: MirLocalId(5),
        name: None,
        ty: tensor,
        mutable: false,
        span: test_span(),
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(5)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    ty: tensor,
                    span: test_span(),
                },
            },
            span: test_span(),
        },
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind
    else {
        panic!("filum function statement is a runtime call");
    };
    call.args = vec![MirOperand::Place(MirPlace::local(MirLocalId(5)))];
    let signature = reduction_signature(1024, 32, 32);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("a filum read through a parameter copy resolves its source buffer")
        .expect("filum function carries the declared recipe plan");
    let CollectionKernelPlan::DistributedSum(plan) = &derived else {
        panic!("filum declaration must resolve to DistributedSum, got {derived:?}");
    };
    assert_eq!(plan.length, 1024);
}

#[test]
fn nested_thread_form_is_never_a_declared_sum_plan() {
    // gpu-reset rule 14.5 vocabulary: the nested lane-body form validates
    // like Grid but must never be taken for a Declared plan.
    assert_eq!(radix_mir::MirFilumForm::Nested.name(), "nested");
    let mut types = TypeTable::new();
    let mut function = thread_function(&mut types);
    let mut nested = thread_declaration(32);
    nested.form = radix_mir::MirFilumForm::Nested;
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("filum function statement is a runtime call");
    };
    call.intrinsic = MirIntrinsic::ThreadReduce(nested);
    let signature = reduction_signature(1024, 32, 32);
    let validation = MirValidationContext::new(&types);
    let derived = kernel_plan_for_function(&function, &signature, &validation);
    assert!(
        !matches!(&derived, Ok(Some(CollectionKernelPlan::DistributedSum(_)))),
        "a Nested filum node must not resolve to a DistributedSum plan, got {derived:?}"
    );
}

#[test]
fn distributed_sum_floor_is_the_tree_reduction_recipe() {
    // SFR-5 plan law: a backend with no native arm lowers the declared
    // distributed sum through the shared-memory tree floor — the floor facts
    // must equal the TreeReduction recipe's exactly, by construction.
    let types = TypeTable::new();
    let signature = reduction_signature(1024, 32, 32);
    let validation = MirValidationContext::new(&types);
    let thread = thread_declaration(32);
    let declared = CollectionKernelPlan::from_filum_summa(&thread, 1024)
        .expect("declaration facts resolve a plan");
    let recognized = CollectionKernelPlan::from_contract(
        &signature,
        &CollectionOpContract::Reduction {
            length: 1024,
            workgroup_x: 32,
            partials: 32,
        },
        MirCollectionOp::Sum,
        None,
    )
    .expect("reduction contract resolves the tree recipe");
    let CollectionKernelPlan::DistributedSum(declared_plan) = &declared else {
        panic!("from_filum_summa yields DistributedSum");
    };
    let CollectionKernelPlan::TreeReduction(tree) = &recognized else {
        panic!("from_contract yields TreeReduction");
    };
    assert_eq!(declared_plan.workgroup_x, tree.workgroup_x);
    assert_eq!(declared_plan.length, tree.length);
    assert_eq!(declared_plan.partials, tree.partials);
    assert_eq!(declared_plan.shared_memory, tree.shared_memory);
    assert_eq!(declared_plan.barriers, tree.barriers);
    assert_eq!(declared_plan.oob_padding, tree.oob_padding);
    // The launch tag selects the tree-reduction semantics — the no-native-
    // arm floor.
    assert_eq!(
        RecipeKind::from_plan(&declared),
        RecipeKind::from_plan(&recognized)
    );
    assert_eq!(
        plan_shared_memory_bytes(&declared),
        plan_shared_memory_bytes(&recognized)
    );
    let _ = validation;
}

#[test]
fn distributed_sum_second_recipe_fails_closed() {
    let mut types = TypeTable::new();
    let mut function = thread_function(&mut types);
    // A second, recognized recipe op in the same body must not silently
    // merge with the declared distributed sum.
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSoftmax),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: f32_ty(&mut types),
            },
        },
        span: test_span(),
    });
    let signature = reduction_signature(1024, 32, 32);
    let validation = MirValidationContext::new(&types);
    assert!(kernel_plan_for_function(&function, &signature, &validation).is_err());
}

#[test]
fn from_thread_sum_rejects_degenerate_declarations() {
    let thread = thread_declaration(0);
    assert!(CollectionKernelPlan::from_filum_summa(&thread, 1024).is_none());
    let thread = thread_declaration(24);
    assert!(CollectionKernelPlan::from_filum_summa(&thread, 1024).is_none());
    let thread = thread_declaration(32);
    assert!(CollectionKernelPlan::from_filum_summa(&thread, 0).is_none());
}

#[test]
fn matmul_contract_literal_dims_keep_the_numeric_tile_grid() {
    let mut types = TypeTable::new();
    let function = matmul_function(&mut types);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("literal matmul resolves")
        .expect("literal matmul has a contract");
    assert_eq!(
        contract,
        CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Literal {
                dispatch_x: 5,
                dispatch_y: 3
            }
        }
    );
}

#[test]
fn data_flow_or_runtime_binds_runtime_dims_at_the_marker() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut types = TypeTable::new();
    let runtime = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(4)]);
    let literal = rank2_tensor_ty(&mut types, [3, 5]);
    let overflow = rank2_tensor_ty(&mut types, [4_294_967_296, 4_294_967_296]);
    let marker_collision = rank2_tensor_ty(&mut types, [RUNTIME_SHAPED_ELEMENT_COUNT, 1]);
    let expected_element_ty = f32_ty(&mut types);
    let validation = MirValidationContext::new(&types);

    let (runtime_element_ty, runtime_count) =
        data_flow_element_ty_and_count_or_runtime(runtime, &validation)
            .expect("runtime-shaped data-flow tensor resolves");
    assert_eq!(runtime_element_ty, expected_element_ty);
    assert_eq!(runtime_count, RUNTIME_SHAPED_ELEMENT_COUNT);

    let (literal_element_ty, literal_count) =
        data_flow_element_ty_and_count_or_runtime(literal, &validation)
            .expect("literal data-flow tensor resolves");
    assert_eq!(literal_element_ty, expected_element_ty);
    assert_eq!(literal_count, 15);

    assert!(data_flow_element_ty_and_count_or_runtime(overflow, &validation).is_err());
    let error = data_flow_element_ty_and_count_or_runtime(marker_collision, &validation)
        .expect_err("a literal shape product cannot use the run-time marker");
    assert_eq!(
        error.message,
        radix_mir::tensor_type::DIM_PRODUCT_RUNTIME_MARKER_COLLISION_MESSAGE
    );
    let literal_error = data_flow_element_ty_and_count(marker_collision, &validation)
        .expect_err("literal-only subchain counts also reserve the marker");
    assert_eq!(
        literal_error.message,
        radix_mir::tensor_type::DIM_PRODUCT_RUNTIME_MARKER_COLLISION_MESSAGE
    );
}

#[test]
fn subchain_emission_signature_keeps_runtime_data_flow_facts() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut types = TypeTable::new();
    let left = rank2_tensor_ty(&mut types, [4, 4]);
    let right = rank2_tensor_ty(&mut types, [4, 4]);
    let output = rank2_tensor_ty(&mut types, [4, 4]);
    let runtime = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(4)]);
    let mut function = matmul_function_over(left, right, output);
    function.params.push(MirParam {
        local: MirLocalId(3),
        name: None,
        ty: runtime,
        mode: MirParamMode::Owned,
        span: test_span(),
    });
    function.locals.extend([
        MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: runtime,
            mutable: false,
            span: test_span(),
        },
        MirLocal {
            id: MirLocalId(4),
            name: None,
            ty: runtime,
            mutable: false,
            span: test_span(),
        },
    ]);
    let validation = MirValidationContext::new(&types);
    let signature = subchain_signature_for_emission(
        &function,
        &CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Literal {
                dispatch_x: 1,
                dispatch_y: 1,
            },
        },
        &validation,
        &[MirLocalId(2), MirLocalId(4)],
    )
    .expect("runtime-shaped data-flow input and output resolve");

    assert_eq!(signature.extra_inputs[1].source_local, Some(MirLocalId(3)));
    assert_eq!(
        signature.extra_inputs[1].element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
    assert_eq!(signature.extra_outputs[0].source_local, Some(MirLocalId(4)));
    assert_eq!(
        signature.extra_outputs[0].element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
}

/// The elementwise-only subchain emission signature binds a runtime-shaped
/// intermediate at the [`radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT`] marker:
/// params in declaration order (first at binding 0, the rest as extra
/// inputs), then the outputs — and the predicate agrees the surface carries
/// a run-time shape.
#[test]
fn elementwise_subchain_signature_binds_runtime_markers() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut types = TypeTable::new();
    let runtime = rank2_tensor_ty_mixed(&mut types, [Err(0), Err(1)]);
    let extent_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let mut function = matmul_function_over(runtime, runtime, runtime);
    // The matmul destination local (2) must be declared for the output local
    // type resolution, exactly as a decomposed subchain declares it.
    function.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: runtime,
        mutable: false,
        span: test_span(),
    });
    let validation = MirValidationContext::new(&types);
    assert!(subchain_has_runtime_shaped_buffer(
        &function,
        &[MirLocalId(2)],
        &validation
    ));

    let signature =
        elementwise_subchain_signature_for_emission(&function, &validation, &[MirLocalId(2)])
            .expect("runtime-shaped elementwise subchain resolves");

    // The primary and secondary data inputs bind in declaration order.
    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(signature.input.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    assert_eq!(signature.extra_inputs[0].binding, 1);
    assert_eq!(signature.extra_inputs[0].source_local, Some(MirLocalId(1)));
    assert_eq!(
        signature.extra_inputs[0].element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
    assert_eq!(signature.output.binding, 2);
    assert_eq!(signature.output.source_local, Some(MirLocalId(2)));
    assert_eq!(signature.output.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    let extent_resources = signature
        .resources_by_binding()
        .filter_map(|resource| match resource.kind {
            MirKernelResourceKind::RuntimeExtent => Some((resource.binding, None)),
            MirKernelResourceKind::TensorAxisExtent {
                tensor_binding,
                axis,
            } => Some((resource.binding, Some((tensor_binding, axis)))),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(extent_resources.len(), 7);
    assert_eq!(extent_resources[0], (3, None));
    assert_eq!(
        extent_resources[1..]
            .iter()
            .map(|(_, axis)| axis.expect("tensor-axis extent resource"))
            .collect::<Vec<_>>(),
        vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    );
    assert!(extent_resources.iter().all(|(binding, _)| {
        signature
            .resources_by_binding()
            .find(|resource| resource.binding == *binding)
            .is_some_and(|resource| resource.element_ty == extent_ty && resource.element_count == 1)
    }));
    // The launch geometry of a runtime-shaped kernel is a per-call fact.
    assert_eq!(signature.workgroup, MirWorkgroupSize { x: 1, y: 1, z: 1 });
    assert_eq!(
        signature.dispatch_size,
        MirKernelDispatchSize { x: 1, y: 1, z: 1 }
    );
}

/// The elementwise subchain signature keeps the literal ABI counts (no
/// runtime marker), the predicate reads the literal surface as false, and a
/// kernel-scalar param binds as a 1-element input at its own type.
#[test]
fn elementwise_subchain_signature_keeps_literal_counts() {
    let mut types = TypeTable::new();
    let left = rank2_tensor_ty(&mut types, [3, 5]);
    let right = rank2_tensor_ty(&mut types, [3, 5]);
    let out = rank2_tensor_ty(&mut types, [3, 5]);
    let scalar = f32_ty(&mut types);
    let mut function = matmul_function_over(left, right, out);
    function.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: out,
        mutable: false,
        span: test_span(),
    });
    // A kernel-scalar data-flow param (the elementwise scalar seed) binds at
    // count 1, mirroring the ABI kernel scalar surface.
    function.params.push(MirParam {
        local: MirLocalId(3),
        name: None,
        ty: scalar,
        mode: MirParamMode::Owned,
        span: test_span(),
    });
    function.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: scalar,
        mutable: false,
        span: test_span(),
    });
    let validation = MirValidationContext::new(&types);
    assert!(!subchain_has_runtime_shaped_buffer(
        &function,
        &[MirLocalId(2)],
        &validation
    ));

    let signature =
        elementwise_subchain_signature_for_emission(&function, &validation, &[MirLocalId(2)])
            .expect("literal elementwise subchain resolves");

    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.input.element_count, 15);
    assert_eq!(signature.extra_inputs.len(), 2);
    assert_eq!(signature.extra_inputs[0].binding, 1);
    assert_eq!(signature.extra_inputs[0].element_count, 15);
    assert_eq!(signature.extra_inputs[1].binding, 2);
    assert_eq!(signature.extra_inputs[1].element_count, 1);
    assert_eq!(signature.extra_inputs[1].element_ty, scalar);
    assert_eq!(signature.output.binding, 3);
    assert_eq!(signature.output.element_count, 15);
}

#[test]
fn literal_data_flow_sites_still_fail_closed() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut types = TypeTable::new();
    let runtime = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(4)]);

    // A run-time-shaped gamma may be bound as a resource, but the RMSNorm
    // recipe still rejects a rank-2 affine peer when it resolves the plan.
    let mut rms = rms_norm_function(&mut types);
    rms.params[1].ty = runtime;
    rms.locals[1].ty = runtime;
    let validation = MirValidationContext::new(&types);
    let signature = transformer_shape_signature(&rms, MirCollectionOp::TensorRmsNorm, &validation)
        .expect("runtime gamma receives a run-time-shaped resource marker");
    assert_eq!(
        signature.extra_inputs[0].element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
    assert!(
        CollectionKernelPlan::from_transformer_op(
            &signature,
            &rms,
            &validation,
            MirCollectionOp::TensorRmsNorm,
        )
        .is_none(),
        "the RMSNorm recipe must still reject a rank-2 gamma peer"
    );

    // The batched-attention operand reader also keeps its literal law.
    let left = runtime;
    let right = rank2_tensor_ty(&mut types, [4, 4]);
    let output = rank2_tensor_ty(&mut types, [4, 4]);
    let mut attention = matmul_function_over(left, right, output);
    if let MirStatementKind::RuntimeCall { call, .. } = &mut attention.blocks[0].statements[0].kind
    {
        call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention);
        call.args.extend([
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(4)),
            MirOperand::Constant(MirConstant::Int(4)),
            MirOperand::Constant(MirConstant::Int(4)),
        ]);
    }
    let validation = MirValidationContext::new(&types);
    let contract = CollectionOpContract::BatchedAttention {
        kind: crate::kernel_plan::BatchedAttentionKind::Scores,
        kv_heads: 1,
        q_per_kv: 1,
        seq: 4,
        head_dim: 4,
        hidden: 4,
        layout: None,
        rotate_half: false,
        scale_bits: 0,
        output_elements: 16,
    };
    let error = contract_shape_signature(&attention, &contract, &validation)
        .expect_err("runtime attention operand stays literal-demanding");
    assert_eq!(
        error.message,
        "kernel collection op requires literal dimensions"
    );

    // RoPE's angle table follows the gather rule: a run-time row extent
    // builds a runtime-shaped table resource while every literal extent it
    // does carry is still compared. A literal rotated width against a table
    // whose pair axis disagrees still refuses the recipe.
    let mut rope_types = TypeTable::new();
    let mut rope = rope_function(&mut rope_types, 0, 64);
    let runtime_table = rank2_tensor_ty_mixed(&mut rope_types, [Err(0), Ok(4)]);
    rope.params[1].ty = runtime_table;
    rope.locals[1].ty = runtime_table;
    let validation = MirValidationContext::new(&rope_types);
    let rope_signature =
        transformer_shape_signature(&rope, MirCollectionOp::TensorRope, &validation)
            .expect("a run-time table row extent receives a run-time resource marker");
    assert_eq!(
        rope_signature.extra_inputs[0].element_count, RUNTIME_SHAPED_ELEMENT_COUNT,
        "the table resource carries the run-time shape marker"
    );
    assert!(
        CollectionKernelPlan::from_transformer_op(
            &rope_signature,
            &rope,
            &validation,
            MirCollectionOp::TensorRope,
        )
        .is_none(),
        "a literal rotated width still refuses a disagreeing literal table pair axis"
    );

    // The gather table's transformer shape reader is the rule-11 exception:
    // a run-time table extent builds a runtime-shaped input (the planner
    // cross-checks each resource against the extents it is sized from), while
    // the rank-2 table law still fails closed.
    let mut gather_types = TypeTable::new();
    let mut gather = gather_function(&mut gather_types);
    let runtime_table = rank2_tensor_ty_mixed(&mut gather_types, [Err(0), Ok(4)]);
    gather.params[0].ty = runtime_table;
    gather.locals[0].ty = runtime_table;
    let validation = MirValidationContext::new(&gather_types);
    let signature =
        transformer_shape_signature(&gather, MirCollectionOp::TensorGather, &validation)
            .expect("a run-time gather table extent builds a runtime-shaped input");
    assert_eq!(signature.input.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);

    let mut rank3_types = TypeTable::new();
    let mut rank3_gather = gather_function(&mut rank3_types);
    let rank3_table = rank3_tensor_ty(&mut rank3_types, [960, 4, 4]);
    rank3_gather.params[0].ty = rank3_table;
    rank3_gather.locals[0].ty = rank3_table;
    let validation = MirValidationContext::new(&rank3_types);
    assert!(
        transformer_shape_signature(&rank3_gather, MirCollectionOp::TensorGather, &validation)
            .is_err(),
        "a rank-3 gather table fails closed"
    );
}

#[test]
fn matmul_contract_runtime_dims_resolve_without_a_numeric_grid() {
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let left = rank2_tensor_ty_mixed(&mut types, [Err(0), Err(1)]);
    let right = rank2_tensor_ty_mixed(&mut types, [Err(1), Err(2)]);
    let out = rank2_tensor_ty_mixed(&mut types, [Err(0), Err(2)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("run-time matmul resolves")
        .expect("run-time matmul has a contract");
    assert_eq!(
        contract,
        CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime
        }
    );
    // `MatMulShapes` carries literal dims only, so it still refuses run-time
    // dims by name; the plan pass skips it for `MatMulDispatch::Runtime` and builds the
    // plan from the signature alone.
    let error = kernel_matmul_shapes(&function, &validation).expect_err("no literal shapes");
    assert!(
        error.message.contains("run-time extents"),
        "{}",
        error.message
    );
    let plan = kernel_plan_for_function(
        &function,
        &contract_shape_signature(&function, &contract, &validation).expect("signature"),
        &validation,
    )
    .expect("run-time matmul plans")
    .expect("run-time matmul has a plan");
    assert!(matches!(
        plan,
        CollectionKernelPlan::TiledMatMul(crate::kernel_plan::MatMulPlan {
            dims: crate::kernel_plan::MatMulDims::Runtime { .. },
            ..
        })
    ));
}

/// Design-note item 4: the run-time matmul signature carries runtime-shaped
/// operand/output buffers plus one `TensorAxisExtent` resource per run-time
/// operand axis, after the output.
#[test]
fn matmul_runtime_tensor_extent_resources_follow_the_output() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    // a [?0, ?1] x b [?1, 33] -> o [?0, 33]: M, K runtime; N literal.
    let left = rank2_tensor_ty_mixed(&mut types, [Err(0), Err(1)]);
    let right = rank2_tensor_ty_mixed(&mut types, [Err(1), Ok(33)]);
    let out = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(33)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let signature = contract_shape_signature(
        &function,
        &CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime,
        },
        &validation,
    )
    .expect("run-time matmul signature resolves");
    assert_eq!(signature.input.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    assert_eq!(signature.output.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    assert_eq!(signature.output.binding, 2);
    assert_eq!(signature.output.source_local, Some(MirLocalId(2)));
    assert_eq!(
        signature.extra_inputs[0].element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
    let extents: Vec<_> = signature
        .extra_inputs
        .iter()
        .filter_map(|resource| match resource.kind {
            MirKernelResourceKind::TensorAxisExtent {
                tensor_binding,
                axis,
            } => {
                assert_eq!(resource.element_count, 1);
                Some((resource.binding, tensor_binding, axis))
            }
            _ => None,
        })
        .collect();
    // a axis 0 (M), a axis 1 (K), b axis 0 (K); b axis 1 is literal.
    assert_eq!(extents, vec![(3, 0, 0), (4, 0, 1), (5, 1, 0)]);
    assert_eq!(signature.workgroup, MirWorkgroupSize { x: 8, y: 8, z: 1 });
}

/// Only K runtime: the output stays a literal `M*N` buffer.
#[test]
fn matmul_runtime_tensor_extent_resources_literal_output_when_only_k_is_runtime() {
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let left = rank2_tensor_ty_mixed(&mut types, [Ok(4), Err(0)]);
    let right = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(5)]);
    let out = rank2_tensor_ty_mixed(&mut types, [Ok(4), Ok(5)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let signature = contract_shape_signature(
        &function,
        &CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime,
        },
        &validation,
    )
    .expect("run-time matmul signature resolves");
    assert_eq!(signature.output.element_count, 20);
}

/// The run-time matmul output count comes from the checked dims reader on the
/// DECLARED result: a zero literal axis and a run-time axis retain the runtime
/// marker; an overflowing literal product is refused rather than saturated.
#[test]
fn matmul_runtime_output_count_uses_the_checked_reader() {
    use radix_mir::tensor_type::DIM_PRODUCT_OVERFLOW_MESSAGE;

    // a [?0, ?1] x b [?1, 5] -> o [?0, 0]: a zero literal result axis.
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let left = rank2_tensor_ty_mixed(&mut types, [Err(0), Err(1)]);
    let right = rank2_tensor_ty_mixed(&mut types, [Err(1), Ok(5)]);
    let out = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(0)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("run-time matmul resolves")
        .expect("run-time matmul has a contract");
    let signature = contract_shape_signature(&function, &contract, &validation)
        .expect("a zero literal result axis is admitted");
    assert_eq!(
        signature.output.element_count,
        radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    );

    // a [2^32, ?1] x b [?1, 2^32] -> o [2^32, 2^32]: the literal product
    // leaves u64, so the count is refused instead of saturated.
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let left = rank2_tensor_ty_mixed(&mut types, [Ok(4_294_967_296), Err(1)]);
    let right = rank2_tensor_ty_mixed(&mut types, [Err(1), Ok(4_294_967_296)]);
    let out = rank2_tensor_ty_mixed(&mut types, [Ok(4_294_967_296), Ok(4_294_967_296)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("run-time matmul resolves")
        .expect("run-time matmul has a contract");
    let error = contract_shape_signature(&function, &contract, &validation)
        .expect_err("an overflowing literal result count is refused");
    assert_eq!(error.message, DIM_PRODUCT_OVERFLOW_MESSAGE);

    // a [?0, ?1] x b [?1, 33] -> o [?0, 33]: a run-time result axis is the
    // runtime marker, not a literal count.
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let left = rank2_tensor_ty_mixed(&mut types, [Err(0), Err(1)]);
    let right = rank2_tensor_ty_mixed(&mut types, [Err(1), Ok(33)]);
    let out = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(33)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("run-time matmul resolves")
        .expect("run-time matmul has a contract");
    let signature = contract_shape_signature(&function, &contract, &validation)
        .expect("run-time matmul signature resolves");
    assert_eq!(
        signature.output.element_count,
        radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    );
}

#[test]
fn matmul_contract_mixed_dims_with_equal_literal_inner_is_runtime() {
    let mut types = TypeTable::new();
    let left = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(12)]);
    let right = rank2_tensor_ty_mixed(&mut types, [Ok(12), Ok(33)]);
    let out = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(33)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    assert_eq!(
        collection_op_contract(&function, &validation).unwrap(),
        Some(CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime
        })
    );
}

#[test]
fn matmul_contract_runtime_dims_still_reject_literal_inner_mismatch() {
    let mut types = TypeTable::new();
    let left = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(12)]);
    let right = rank2_tensor_ty_mixed(&mut types, [Ok(11), Ok(33)]);
    let out = rank2_tensor_ty_mixed(&mut types, [Err(0), Ok(33)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let error = collection_op_contract(&function, &validation)
        .expect_err("literal inner mismatch is still an error");
    assert!(
        error.message.contains("inner dimensions"),
        "{}",
        error.message
    );
}

/// The batched dense run-time form takes the literal arm's shape law:
/// `[?, ?, ?] · [?, ?]` resolves as the run-time contraction, and a right
/// operand of rank greater than the left's is still refused.
#[test]
fn matmul_contract_batched_runtime_dims_resolve() {
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let left = batched_tensor_ty_mixed(&mut types, [Err(0), Err(1), Err(2)]);
    let right = batched_tensor_ty_mixed(&mut types, [Err(0), Err(2)]);
    let out = batched_tensor_ty_mixed(&mut types, [Err(0), Err(1), Err(3)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    assert_eq!(
        collection_op_contract(&function, &validation).expect("batched run-time matmul resolves"),
        Some(CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime,
        })
    );

    // A right operand of rank greater than the left's is not a batched
    // contraction, whatever the extents are.
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let left = batched_tensor_ty_mixed(&mut types, [Err(0), Err(1), Err(2)]);
    let right = batched_tensor_ty_mixed(&mut types, [Err(0), Err(0), Err(2), Err(3)]);
    let out = batched_tensor_ty_mixed(&mut types, [Err(0), Err(1), Err(3)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    assert!(
        collection_op_contract(&function, &validation).is_err(),
        "a right rank greater than the left's stays refused"
    );
}

/// The batched run-time signature binds the operands' full extents and puts
/// one `TensorAxisExtent` resource per run-time operand axis after the
/// output. Only-K run-time keeps the literal full output product.
#[test]
fn matmul_runtime_batched_signature_extents_follow_the_operands() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    // a [?0, ?1, ?2] x b [?0, ?2] -> o [?0, ?1, ?3]: every axis run-time.
    let left = batched_tensor_ty_mixed(&mut types, [Err(0), Err(1), Err(2)]);
    let right = batched_tensor_ty_mixed(&mut types, [Err(0), Err(2)]);
    let out = batched_tensor_ty_mixed(&mut types, [Err(0), Err(1), Err(3)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let signature = contract_shape_signature(
        &function,
        &CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime,
        },
        &validation,
    )
    .expect("batched run-time matmul signature resolves");
    assert_eq!(signature.output.binding, 2);
    assert_eq!(signature.output.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    let extents: Vec<_> = signature
        .extra_inputs
        .iter()
        .filter_map(|resource| match resource.kind {
            MirKernelResourceKind::TensorAxisExtent {
                tensor_binding,
                axis,
            } => {
                assert_eq!(resource.element_count, 1);
                Some((resource.binding, tensor_binding, axis))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        extents,
        vec![(3, 0, 0), (4, 0, 1), (5, 0, 2), (6, 1, 0), (7, 1, 1)]
    );
    assert_eq!(signature.workgroup, MirWorkgroupSize { x: 8, y: 8, z: 1 });

    // Only K runtime: a [5, 3, ?] x b [5, ?, 7] -> o [5, 3, 7], so the
    // output extent is the literal full product 5 * 3 * 7.
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let left = batched_tensor_ty_mixed(&mut types, [Ok(5), Ok(3), Err(0)]);
    let right = batched_tensor_ty_mixed(&mut types, [Ok(5), Err(0), Ok(7)]);
    let out = batched_tensor_ty_mixed(&mut types, [Ok(5), Ok(3), Ok(7)]);
    let function = matmul_function_over(left, right, out);
    let validation = MirValidationContext::new(&types);
    let signature = contract_shape_signature(
        &function,
        &CollectionOpContract::MatMul {
            dispatch: MatMulDispatch::Runtime,
        },
        &validation,
    )
    .expect("only-K run-time batched matmul signature resolves");
    assert_eq!(signature.output.element_count, 105);
}

/// Tensor trigonometry is pointwise; unsupported math must still name its refusal.
#[test]
fn tensor_sin_cos_have_elementwise_kernel_plans() {
    use radix_types::MirMathFunction;
    for math in [MirMathFunction::Sin, MirMathFunction::Cos] {
        let mut types = TypeTable::new();
        let function = tensor_kernel_function(
            &mut types,
            4,
            1,
            &[(MirCollectionOp::TensorMath(math), vec![0], 1)],
        );
        let validation = MirValidationContext::new(&types);
        let plan = kernel_plan_for_function(&function, &transformer_signature(4, 4), &validation)
            .expect("tensor trigonometry has an elementwise plan");
        assert!(plan.is_none(), "pointwise math needs no recipe: {math:?}");
    }
    let mut types = TypeTable::new();
    let function = tensor_kernel_function(
        &mut types,
        4,
        1,
        &[(MirCollectionOp::TensorMath(MirMathFunction::Ln), vec![0], 1)],
    );
    let validation = MirValidationContext::new(&types);
    let error = kernel_plan_for_function(&function, &transformer_signature(4, 4), &validation)
        .expect_err("unimplemented tensor math remains unplannable");
    assert!(error.message.contains("`ln`"), "{error}");
}

#[test]
fn unplanned_tensor_math_names_survive_both_plan_scans() {
    use radix_types::{MirBinaryMathFunction, MirMathFunction};
    for (op, name, args) in [
        (
            MirCollectionOp::TensorMath(MirMathFunction::Exp2),
            "exp2",
            vec![0],
        ),
        (
            MirCollectionOp::TensorMath(MirMathFunction::Log2),
            "log2",
            vec![0],
        ),
        (
            MirCollectionOp::TensorMath(MirMathFunction::Expm1),
            "expm1",
            vec![0],
        ),
        (
            MirCollectionOp::TensorMath(MirMathFunction::Log1p),
            "log1p",
            vec![0],
        ),
        (
            MirCollectionOp::TensorMath2(MirBinaryMathFunction::Hypot),
            "hypot",
            vec![0, 0],
        ),
        (
            MirCollectionOp::TensorMath2(MirBinaryMathFunction::Atan2),
            "atan2",
            vec![0, 0],
        ),
    ] {
        let mut types = TypeTable::new();
        let function = tensor_kernel_function(&mut types, 4, 1, &[(op, args, 1)]);
        let validation = MirValidationContext::new(&types);
        let whole = kernel_plan_for_function(&function, &transformer_signature(4, 4), &validation)
            .expect_err("unplanned operation");
        let slice = resolve_subchain_plan(&function, &function, &validation)
            .expect_err("unplanned slice operation");
        let decomposition =
            crate::kernel_decomposition::decompose_kernel_function(&function, &validation)
                .expect_err("unplanned decomposed operation");
        for error in [whole, slice, decomposition] {
            assert!(error.message.contains(&format!("`{name}`")), "{error}");
        }
    }
}

#[test]
fn folded_softmax_signature_binds_external_inputs_not_the_computed_local() {
    let mut types = TypeTable::new();
    let mut function = softmax_rank2_function(&mut types);
    let tensor = function.params[0].ty;
    let mut peer = function.params[0].clone();
    peer.local = MirLocalId(2);
    function.params.push(peer);
    let mut local = function.locals[0].clone();
    local.id = MirLocalId(3);
    function.locals.push(local);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("softmax fixture");
    };
    call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(3)));
    function.blocks[0].statements.insert(
        0,
        tensor_kernel_collection_call(MirCollectionOp::TensorAdd, &[0, 2], 3, tensor),
    );
    let validation = MirValidationContext::new(&types);
    let signature = transformer_subchain_signature_for_emission(
        &function,
        MirCollectionOp::TensorSoftmax,
        &validation,
        &[MirLocalId(1)],
    )
    .expect("folded softmax signature");
    let reads: Vec<_> = signature
        .resources_by_binding()
        .filter(|resource| resource.access == MirKernelResourceAccess::Read)
        .map(|resource| resource.source_local)
        .collect();
    assert_eq!(reads, [Some(MirLocalId(0)), Some(MirLocalId(2))]);
    assert_eq!(signature.output.source_local, Some(MirLocalId(1)));
    assert_eq!(signature.output.binding, 2);
    assert_eq!(signature.dispatch_size.x, 16);
}

/// `axis_concat`: the internal allocating concat and its slice companion have no device
/// recipe, so the planner declines them by name rather than planning a silent fallback.
#[test]
fn axis_concat_ops_are_declined_by_name() {
    for (op, consts, expected) in [
        (
            MirCollectionOp::TensorConcat,
            vec![MirConstant::Int(0)],
            "TensorConcat",
        ),
        (
            MirCollectionOp::TensorSliceAxis,
            vec![MirConstant::Int(0), MirConstant::Int(0)],
            "TensorSliceAxis",
        ),
    ] {
        let mut types = TypeTable::new();
        let function = rank2_const_op_function(&mut types, [4, 4], op, consts);
        let validation = MirValidationContext::new(&types);
        let error =
            kernel_plan_for_function(&function, &transformer_signature(16, 16), &validation)
                .expect_err("an unplanned concat op must fail closed");
        assert!(
            error.message.contains(expected),
            "the diagnostic names the op: {error}"
        );
    }
}
