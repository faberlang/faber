//! Integration tests for `device_program_plans` over MIR kernel signatures
//! and `kernel_plan` facts (relocated from `radix-mir` unit tests when
//! `device_program_plans` moved into `radix-kir-lower`).

use radix_hir::DefId;
use radix_kir_lower::device_program_plans::kernel_plan_for_function;
use radix_kir_lower::kernel_plan::{CollectionKernelPlan, PlanDim};
use radix_lexer::Span;
use radix_mir::abi::{
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirWorkgroupSize,
};
use radix_mir::layout::MirLayoutKind;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, RuntimeExtentId, Type, TypeId, TypeTable};

fn f32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32))
}

fn scatter_tensor_ty(types: &mut TypeTable, element: MirType, dims: Vec<IndexExpr>) -> MirType {
    let dim_ids = dims
        .into_iter()
        .map(|dim| types.intern_index(dim))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(element.semantic_id(), shape)))
}

/// A row-gather kernel over the given table/ids/return extents:
/// `t = gather(table, ids)` with the args and return type carrying the
/// extents the recipe facts read.
fn gather_typed_function(
    types: &mut TypeTable,
    table_dims: Vec<IndexExpr>,
    ids_dims: Vec<IndexExpr>,
    return_dims: Vec<IndexExpr>,
) -> MirFunction {
    let table = tensor_ty_with_dims(types, table_dims);
    let ids = tensor_ty_with_dims(types, ids_dims);
    let output = tensor_ty_with_dims(types, return_dims);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: table,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: ids,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: table,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: ids,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: output,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGather),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: output,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: output,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// A generic rank-2 tensor whose axes are runtime function-parameter extents.
fn runtime_rank2_tensor_ty(types: &mut TypeTable, parameter: u32) -> MirType {
    let element = f32_ty(types);
    let dims = (0..2)
        .map(|axis| {
            types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                parameter,
                axis,
            }))
        })
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    MirType::semantic(types.intern(Type::Tensor(element.semantic_id(), shape)))
}

fn tensor_ty_with_dims(types: &mut TypeTable, dims: Vec<IndexExpr>) -> MirType {
    let element = f32_ty(types);
    let dim_ids = dims
        .into_iter()
        .map(|dim| types.intern_index(dim))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(element.semantic_id(), shape)))
}

fn test_span() -> Span {
    Span::default()
}

/// A rank-2 `tf32[M, N]` tensor type with static literal dims.
fn rank2_tensor_ty(types: &mut TypeTable, dims: [u64; 2]) -> MirType {
    let f32_ty = f32_ty(types);
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), shape)))
}

/// A rank-1 `tf32[n]` tensor type.
fn rank1_tensor_ty(types: &mut TypeTable, count: u64) -> MirType {
    let f32_ty = f32_ty(types);
    let len = types.intern_index(IndexExpr::Literal(count));
    MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), len)))
}

/// A generic rank-1 affine tensor, with the extent supplied by its parameter.
fn runtime_rank1_tensor_ty(types: &mut TypeTable, parameter: u32) -> MirType {
    let element = f32_ty(types);
    let extent = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter,
        axis: 0,
    }));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    MirType::semantic(types.intern(Type::Tensor(element.semantic_id(), shape)))
}

fn scatter_typed_function(
    types: &mut TypeTable,
    ids_dims: Vec<IndexExpr>,
    update_dims: Vec<IndexExpr>,
    result_dims: Vec<IndexExpr>,
    ids_element: MirType,
) -> MirFunction {
    let f32 = f32_ty(types);
    let ids = scatter_tensor_ty(types, ids_element, ids_dims);
    let updates = scatter_tensor_ty(types, f32, update_dims);
    let result = scatter_tensor_ty(types, f32, result_dims);
    let locals = [ids, updates, result]
        .into_iter()
        .enumerate()
        .map(|(index, ty)| MirLocal {
            id: MirLocalId(index as u32),
            name: None,
            ty,
            mutable: false,
            span: test_span(),
        })
        .collect();
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: ids,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: updates,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: result,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: result,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

fn scatter_signature(types: &mut TypeTable, counts: [u64; 3]) -> MirKernelSignature {
    let element_ty = f32_ty(types);
    let ids_element_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let resource = |binding: u32, role, access, element_ty, element_count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty,
        element_count,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            ids_element_ty,
            counts[0],
        ),
        extra_inputs: vec![resource(
            1,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            element_ty,
            counts[1],
        )],
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            element_ty,
            counts[2],
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: counts[2],
            y: 1,
            z: 1,
        },
    }
}

/// A row-gather kernel whose ids operand is the `tensor<u32, [n]>` element
/// type the recipe requires (the shared fixture keeps the table's `tf32`
/// element type on every operand).
fn gather_u32_ids_function(
    types: &mut TypeTable,
    table_dims: Vec<IndexExpr>,
    ids_dims: Vec<IndexExpr>,
    return_dims: Vec<IndexExpr>,
) -> MirFunction {
    let mut function = gather_typed_function(types, table_dims, ids_dims.clone(), return_dims);
    let ids_element = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let dim_ids = ids_dims
        .into_iter()
        .map(|dim| types.intern_index(dim))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    let ids = MirType::semantic(types.intern(Type::Tensor(ids_element, shape)));
    function.params[1].ty = ids;
    function.locals[1].ty = ids;
    function
}

/// `loss = crux_entropia(logits, targets)` over the two tensor types, the
/// scalar loss in local 2.
fn crux_entropia_function(types: &mut TypeTable, logits: MirType, targets: MirType) -> MirFunction {
    let scalar = f32_ty(types);
    let span = test_span();
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: logits.clone(),
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: targets,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: logits,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: targets,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: scalar.clone(),
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCruxEntropia),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: scalar,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: f32_ty(types),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn runtime_copy_into_with_no_collection_op_plans_elementwise_without_a_contract() {
    use radix_kir_lower::device_program_plans::resolve_subchain_plan;
    // `o ⇇ a + b` over the same runtime `[N]` shape, with no dispatch contract.
    let mut types = TypeTable::new();
    let tensor = runtime_rank1_tensor_ty(&mut types, 0);
    let local = |id: u32, ty: MirType, mutable: bool| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: test_span(),
    };
    let place = |id: u32| MirPlace::local(MirLocalId(id));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            local(0, tensor, false),
            local(1, tensor, false),
            local(2, tensor, true),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: place(2),
                    value: radix_mir::MirValue {
                        id: radix_mir::MirValueId(0),
                        kind: radix_mir::MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Add,
                            lhs: MirOperand::Place(place(0)),
                            rhs: MirOperand::Place(place(1)),
                        },
                        ty: tensor,
                        span: test_span(),
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    };
    let context = MirValidationContext::new(&types);
    assert_eq!(
        radix_mir::abi::collection_op_contract(&function, &context)
            .expect("the body has no recipe contract"),
        None
    );
    assert_eq!(
        resolve_subchain_plan(&function, &function, &context)
            .expect("a runtime same-shape body resolves"),
        CollectionKernelPlan::Elementwise
    );
}

#[test]
fn runtime_suffix_bias_copy_into_plans_elementwise_without_a_contract() {
    use radix_kir_lower::device_program_plans::resolve_subchain_plan;
    // MIR for `o ⇇ x + bias` over runtime `[B,D]` and `[D]` axes.
    let mut types = TypeTable::new();
    let tensor = runtime_rank2_tensor_ty(&mut types, 0);
    let element = f32_ty(&mut types);
    let bias_axis =
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
            parameter: 0,
            axis: 1,
        }));
    let bias_shape = types.intern_index(IndexExpr::Tuple(vec![bias_axis]));
    let bias = MirType::semantic(types.intern(Type::Tensor(element.semantic_id(), bias_shape)));
    let local = |id: u32, ty: MirType, mutable: bool| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: test_span(),
    };
    let place = |id: u32| MirPlace::local(MirLocalId(id));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: bias,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            local(0, tensor, false),
            local(1, bias, false),
            local(2, tensor, true),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(place(2)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                        args: vec![MirOperand::Place(place(0)), MirOperand::Place(place(1))],
                        return_ty: tensor,
                    },
                },
                span: test_span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    };
    let context = MirValidationContext::new(&types);
    assert_eq!(
        radix_mir::abi::collection_op_contract(&function, &context)
            .expect("the body has no recipe contract"),
        None
    );
    assert_eq!(
        resolve_subchain_plan(&function, &function, &context)
            .expect("a runtime suffix-bias body resolves"),
        CollectionKernelPlan::Elementwise
    );
}

/// AUD-GATHER-001: the signature builder marks each gather resource from the
/// extents that resource is sized from — the table input from `[V, D]`, the
/// output from `[T, D]`, the ids extra input from `[T]` — so the planner must
/// check each resource against its own extents, not demand that every
/// resource be launch-bound because one extent is. A run-time table with
/// literal ids (`[Runtime, 64]` / `[1]` / `[1, 64]`) and a literal table with
/// run-time ids (`[7, 64]` / `[Runtime]` / `[Runtime, 64]`) resolve the Gather
/// recipe end to end (signature builder → planner), while a shape
/// incompatibility still fails closed.
#[test]
fn gather_mixed_runtime_and_literal_extents_resolve_a_plan() {
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    // Run-time table rows, literal ids and literal output rows.
    let mut types = TypeTable::new();
    let function = gather_u32_ids_function(
        &mut types,
        vec![IndexExpr::Unspecified, IndexExpr::Literal(64)],
        vec![IndexExpr::Literal(1)],
        vec![IndexExpr::Literal(1), IndexExpr::Literal(64)],
    );
    let validation = MirValidationContext::new(&types);
    let signature = radix_kir_lower::device_program_plans::transformer_shape_signature(
        &function,
        MirCollectionOp::TensorGather,
        &validation,
    )
    .expect("a run-time table row count builds a gather signature");
    assert_eq!(signature.input.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    assert_eq!(
        signature.output.element_count, 64,
        "a literal [1, 64] output carries its literal count"
    );
    assert_eq!(
        signature.extra_inputs[0].element_count, 1,
        "a literal [1] ids vector carries its literal count"
    );
    let plan = CollectionKernelPlan::from_transformer_op(
        &signature,
        &function,
        &validation,
        MirCollectionOp::TensorGather,
    )
    .expect("a run-time table with literal ids resolves a plan");
    let CollectionKernelPlan::Gather(gather) = &plan else {
        panic!("gather must map to a gather plan, got {plan:?}");
    };
    assert_eq!(
        (gather.table_rows, gather.table_cols, gather.id_count),
        (PlanDim::Runtime, PlanDim::Literal(64), PlanDim::Literal(1)),
        "each extent keeps its own literal-or-run-time fact"
    );
    plan.validate().expect("the mixed-extent plan validates");

    // Literal table, run-time ids.
    let mut types = TypeTable::new();
    let function = gather_u32_ids_function(
        &mut types,
        vec![IndexExpr::Literal(7), IndexExpr::Literal(64)],
        vec![IndexExpr::Unspecified],
        vec![IndexExpr::Unspecified, IndexExpr::Literal(64)],
    );
    let validation = MirValidationContext::new(&types);
    let signature = radix_kir_lower::device_program_plans::transformer_shape_signature(
        &function,
        MirCollectionOp::TensorGather,
        &validation,
    )
    .expect("a run-time ids count builds a gather signature");
    assert_eq!(signature.input.element_count, 7 * 64);
    assert_eq!(signature.output.element_count, RUNTIME_SHAPED_ELEMENT_COUNT);
    assert_eq!(
        signature.extra_inputs[0].element_count,
        RUNTIME_SHAPED_ELEMENT_COUNT
    );
    let plan = CollectionKernelPlan::from_transformer_op(
        &signature,
        &function,
        &validation,
        MirCollectionOp::TensorGather,
    )
    .expect("a literal table with run-time ids resolves a plan");
    let CollectionKernelPlan::Gather(gather) = &plan else {
        panic!("gather must map to a gather plan, got {plan:?}");
    };
    assert_eq!(
        (gather.table_rows, gather.table_cols, gather.id_count),
        (PlanDim::Literal(7), PlanDim::Literal(64), PlanDim::Runtime)
    );
    plan.validate().expect("the mixed-extent plan validates");

    // A table width that disagrees with the return width is a shape
    // incompatibility: the paired extents cannot be proven equal and the
    // plan stays failed closed.
    let mut types = TypeTable::new();
    let function = gather_u32_ids_function(
        &mut types,
        vec![IndexExpr::Unspecified, IndexExpr::Literal(64)],
        vec![IndexExpr::Literal(1)],
        vec![IndexExpr::Literal(1), IndexExpr::Literal(32)],
    );
    let validation = MirValidationContext::new(&types);
    let signature = radix_kir_lower::device_program_plans::transformer_shape_signature(
        &function,
        MirCollectionOp::TensorGather,
        &validation,
    )
    .expect("the signature builder is not the paired-extent cross-check");
    assert!(
        CollectionKernelPlan::from_transformer_op(
            &signature,
            &function,
            &validation,
            MirCollectionOp::TensorGather,
        )
        .is_none(),
        "a table/return width mismatch must not resolve a plan"
    );

    // A signature whose resource counts contradict the recipe extents is
    // still refused: a literal table with literal ids cannot produce a
    // run-time-shaped output.
    let mut types = TypeTable::new();
    let function = gather_u32_ids_function(
        &mut types,
        vec![IndexExpr::Literal(7), IndexExpr::Literal(64)],
        vec![IndexExpr::Literal(1)],
        vec![IndexExpr::Literal(1), IndexExpr::Literal(64)],
    );
    let validation = MirValidationContext::new(&types);
    let mut signature = radix_kir_lower::device_program_plans::transformer_shape_signature(
        &function,
        MirCollectionOp::TensorGather,
        &validation,
    )
    .expect("the literal gather signature resolves");
    signature.output.element_count = RUNTIME_SHAPED_ELEMENT_COUNT;
    assert!(
        CollectionKernelPlan::from_transformer_op(
            &signature,
            &function,
            &validation,
            MirCollectionOp::TensorGather,
        )
        .is_none(),
        "a run-time-shaped output over literal extents must not resolve a plan"
    );
}

#[test]
fn crux_entropia_production_signature_routes_scalar_and_targets() {
    for shape in [vec![16], vec![4, 8]] {
        let mut types = TypeTable::new();
        let logits = if shape.len() == 1 {
            rank1_tensor_ty(&mut types, shape[0])
        } else {
            rank2_tensor_ty(&mut types, [shape[0], shape[1]])
        };
        let function = crux_entropia_function(&mut types, logits.clone(), logits);
        let validation = MirValidationContext::new(&types);
        let signature =
            radix_kir_lower::device_program_plans::transformer_subchain_signature_for_emission(
                &function,
                MirCollectionOp::TensorCruxEntropia,
                &validation,
                &[MirLocalId(2)],
            )
            .expect("cross-entropy emission signature");
        assert_eq!(signature.output.element_count, 1);
        assert_eq!(signature.output.source_local, Some(MirLocalId(2)));
        assert_eq!(signature.extra_inputs.len(), 1);
        assert_eq!(signature.extra_inputs[0].source_local, Some(MirLocalId(1)));
        assert!(
            CollectionKernelPlan::from_transformer_op(
                &signature,
                &function,
                &validation,
                MirCollectionOp::TensorCruxEntropia,
            )
            .is_some()
        );
    }

    let mut types = TypeTable::new();
    let logits = rank2_tensor_ty(&mut types, [4, 8]);
    let targets = rank2_tensor_ty(&mut types, [8, 4]);
    let function = crux_entropia_function(&mut types, logits, targets);
    let validation = MirValidationContext::new(&types);
    assert!(
        radix_kir_lower::device_program_plans::transformer_subchain_signature_for_emission(
            &function,
            MirCollectionOp::TensorCruxEntropia,
            &validation,
            &[MirLocalId(2)],
        )
        .is_err(),
        "equal element counts must not hide different shapes"
    );
}

#[test]
fn scatter_add_kernel_plan_for_function_admits_unsigned_ids() {
    let mut types = TypeTable::new();
    let ids_element = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let function = scatter_typed_function(
        &mut types,
        vec![IndexExpr::Literal(3)],
        vec![IndexExpr::Literal(3), IndexExpr::Literal(5)],
        vec![IndexExpr::Literal(11), IndexExpr::Literal(5)],
        ids_element,
    );
    let signature = scatter_signature(&mut types, [3, 15, 55]);
    let validation = MirValidationContext::new(&types);
    let plan = kernel_plan_for_function(&function, &signature, &validation)
        .expect("scatter-add mapping succeeds")
        .expect("scatter-add carries a plan");
    let CollectionKernelPlan::ScatterAdd(plan) = plan else {
        panic!("expected scatter-add plan");
    };
    assert_eq!(plan.ids_layout, radix_mir::MirScalarLayout::U32);
    assert_eq!(
        plan.result_rows,
        radix_kir_lower::kernel_plan::PlanDim::Literal(11)
    );
}
#[test]
fn scatter_add_kernel_plan_for_function_admits_signed_ids() {
    let mut types = TypeTable::new();
    let ids_element = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let function = scatter_typed_function(
        &mut types,
        vec![IndexExpr::Literal(3)],
        vec![IndexExpr::Literal(3), IndexExpr::Literal(5)],
        vec![IndexExpr::Literal(11), IndexExpr::Literal(5)],
        ids_element,
    );
    let mut signature = scatter_signature(&mut types, [3, 15, 55]);
    signature.input.element_ty = ids_element;
    let validation = MirValidationContext::new(&types);
    let plan = kernel_plan_for_function(&function, &signature, &validation)
        .expect("signed scatter-add mapping succeeds")
        .expect("signed scatter-add carries a plan");
    let CollectionKernelPlan::ScatterAdd(plan) = plan else {
        panic!("expected scatter-add plan");
    };
    assert_eq!(plan.ids_layout, radix_mir::MirScalarLayout::I32);
    assert_eq!(
        plan.result_rows,
        radix_kir_lower::kernel_plan::PlanDim::Literal(11)
    );
}

/// Build a `MirValidationContext` with device-tensor layouts so tensor
/// types resolve to device-handle device views (the kernel ABI requires
/// the device locus; mirrors the radix crate's `test_support` helper).
fn validation_with_device_tensor_layouts(types: &TypeTable) -> MirValidationContext<'_> {
    let mut validation = MirValidationContext::new(types);
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = TypeId(index as u32);
        let Ok(layout) = validation.layouts.layout_for_type(MirType::semantic(ty)) else {
            continue;
        };
        let MirLayoutKind::DeviceView(view) = layout.kind else {
            continue;
        };
        let mut handle = radix_mir::MirDeviceViewLayout::device_handle_row_major(
            radix_mir::MirScalarLayout::F32,
            view.rank,
        );
        handle.element = view.element;
        validation
            .layouts
            .set_type_layout(ty, MirLayoutKind::DeviceView(handle));
    }
    validation
}

/// Result-tuple kernel function:
/// `functio backward(tf32[4] x, tf32[4] w) → (tf32[4] gx, tf32[4] gw)`.
fn result_tuple_kernel_function(input_ty: MirType, tuple_return_ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(11),
        source: Some(DefId(13)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: input_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: input_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: tuple_return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

/// S3-B1 forward shape:
/// `functio simple_loss(tf32[1000] x, tf32[1000] w) → f32 {
///    sit tensor<f32,[1000]> product ← x.multiplica(w); redde product.media() }`.
fn mul_mean_scalar_return_function(types: &mut TypeTable, shape: IndexExpr) -> MirFunction {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(shape);
    let tensor_id = types.tensor_with_shape(f32_id, shape);
    let tensor_ty = MirType::semantic(tensor_id);
    let f32_ty = MirType::semantic(f32_id);
    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(12)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: f32_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                // product = mul(x, w)
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                            return_ty: tensor_ty,
                        },
                    },
                    span,
                },
                // result = mean(product)
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMean),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                            return_ty: f32_ty,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                )))),
                span,
            },
            span,
        }],
        return_ty: f32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

/// Rank-2 transpose kernel shape (S5-U1):
/// `functio transpono(tf32[M,N] x) → tf32[N,M] {
///    sit tensor<f32,[N,M]> t ← transponi(x); redde t }`.
fn transpose_rank2_function(types: &mut TypeTable, dims: [u64; 2]) -> MirFunction {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, shape)));

    // The transposed `[N,M]` type (the destination / return).
    let out_dims = dims
        .iter()
        .rev()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let out_shape = types.intern_index(IndexExpr::Tuple(out_dims));
    let out_ty = MirType::semantic(types.intern(Type::Tensor(f32_id, out_shape)));

    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(12)),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: out_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: out_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: out_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn abi_result_tuple_signature_plans_elementwise() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_id = types.tensor_with_shape(f32, shape);
    let tensor_ty = MirType::semantic(tensor_id);
    let tuple_return_ty = MirType::semantic(types.intern(Type::Tuple(vec![tensor_id, tensor_id])));
    let validation = validation_with_device_tensor_layouts(&types);
    let function = result_tuple_kernel_function(tensor_ty, tuple_return_ty);
    let mut signature =
        MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");
    signature.push_accumulation_buffer(MirKernelResource {
        group: 0,
        binding: 4,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::ReadWrite,
        element_ty: MirType::semantic(f32),
        element_count: 4,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    });
    let plan = kernel_plan_for_function(&function, &signature, &validation)
        .expect("multi-output signature validates through the plan pass");
    assert!(plan.is_none(), "an elementwise body carries no recipe");
    assert!(radix_kir_lower::kernel_plan::multi_output_contract_valid(
        &signature
    ));
}

#[test]
fn abi_result_tuple_unequal_extents_report_per_output_and_dispatch_extents() {
    for (first, second, expected) in [(2u64, 4u64, vec![2, 4]), (4u64, 2u64, vec![4, 2])] {
        let mut types = TypeTable::new();
        let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let shape_a = types.intern_index(IndexExpr::Literal(first));
        let shape_b = types.intern_index(IndexExpr::Literal(second));
        let tensor_a = MirType::semantic(types.tensor_with_shape(f32, shape_a));
        let tensor_b = MirType::semantic(types.tensor_with_shape(f32, shape_b));
        let tuple_return_ty = MirType::semantic(types.intern(Type::Tuple(vec![
            tensor_a.semantic_id(),
            tensor_b.semantic_id(),
        ])));
        let validation = validation_with_device_tensor_layouts(&types);
        let function = result_tuple_kernel_function(tensor_a, tuple_return_ty);
        let signature =
            MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");
        assert_eq!(
            radix_kir_lower::kernel_plan::multi_output_output_extents(&signature),
            expected
        );
        assert_eq!(
            radix_kir_lower::kernel_plan::multi_output_dispatch_extent(&signature),
            4
        );
    }
}

#[test]
fn abi_runtime_length_reduction_contract_matches_literal_plan_geometry() {
    use radix_mir::abi::{
        CollectionOpContract, RUNTIME_SHAPED_ELEMENT_COUNT, collection_op_contract,
    };

    let mut types = TypeTable::new();
    let function = mul_mean_scalar_return_function(&mut types, IndexExpr::Unspecified);
    let validation = validation_with_device_tensor_layouts(&types);
    let contract = collection_op_contract(&function, &validation)
        .expect("a launch-bound length resolves a reduction contract")
        .expect("contract");
    let f32_ty = f32_ty(&mut types);
    let resource = |binding: u32, role, access, element_count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32_ty,
        element_count,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            RUNTIME_SHAPED_ELEMENT_COUNT,
        ),
        extra_inputs: vec![resource(
            1,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            RUNTIME_SHAPED_ELEMENT_COUNT,
        )],
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            RUNTIME_SHAPED_ELEMENT_COUNT,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: RUNTIME_SHAPED_ELEMENT_COUNT,
            y: 1,
            z: 1,
        },
    };
    let runtime_plan = CollectionKernelPlan::from_contract(
        &signature,
        &contract,
        MirCollectionOp::TensorMean,
        None,
    )
    .expect("a launch-bound reduction contract builds a plan");
    let CollectionKernelPlan::TreeReduction(runtime) = &runtime_plan else {
        panic!("expected a tree-reduction plan, got {runtime_plan:?}");
    };
    runtime_plan
        .validate()
        .expect("runtime tree-reduction plan validates");

    let mut literal_signature = MirKernelSignature {
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: 1000,
            y: 1,
            z: 1,
        },
        ..signature
    };
    literal_signature.input.element_count = 1000;
    literal_signature.output.element_count = 4;
    let literal_contract = CollectionOpContract::Reduction {
        length: 1000,
        workgroup_x: 256,
        partials: 4,
    };
    let literal_plan = CollectionKernelPlan::from_contract(
        &literal_signature,
        &literal_contract,
        MirCollectionOp::TensorMean,
        None,
    )
    .expect("literal contract builds a plan");
    let CollectionKernelPlan::TreeReduction(literal) = &literal_plan else {
        panic!("expected a tree-reduction plan, got {literal_plan:?}");
    };
    assert_eq!(runtime.op, literal.op);
    assert_eq!(runtime.workgroup_x, literal.workgroup_x);
    assert_eq!(runtime.shared_memory, literal.shared_memory);
    assert_eq!(runtime.barriers, literal.barriers);
}

#[test]
fn abi_reduction_scalar_return_signature_plans_tree_reduction() {
    let mut types = TypeTable::new();
    let function = mul_mean_scalar_return_function(&mut types, IndexExpr::Literal(1000));
    let validation = validation_with_device_tensor_layouts(&types);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("scalar-return reduction derives a signature");
    let derived = kernel_plan_for_function(&function, &signature, &validation)
        .expect("plan facts resolve")
        .expect("mul+mean forward carries the reduction recipe");
    assert!(
        matches!(derived, CollectionKernelPlan::TreeReduction(_)),
        "the mul+mean forward must carry a tree-reduction plan, got {derived:?}"
    );
}

#[test]
fn abi_transpose_signatures_plan_transpose_recipe() {
    for dims in [[4, 4], [2, 3]] {
        let mut types = TypeTable::new();
        let function = transpose_rank2_function(&mut types, dims);
        let validation = validation_with_device_tensor_layouts(&types);
        let signature =
            MirKernelSignature::storage_buffer_kernel(&function, &validation).expect("signature");
        let derived = kernel_plan_for_function(&function, &signature, &validation)
            .expect("transpose facts resolve")
            .expect("transpose body carries the transpose recipe");
        assert!(
            matches!(derived, CollectionKernelPlan::Transpose(_)),
            "the transpose body must carry a transpose plan, got {derived:?}"
        );
        derived.validate().expect("transpose plan validates");
    }
}
