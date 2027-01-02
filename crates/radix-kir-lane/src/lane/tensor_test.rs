use super::fixture_tests::elementwise_neg_fixture;
use super::*;
use radix_kir::ScalarType;
use radix_kir_oracle::{Buffer, Memory, Value, run};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn lower_transpose_fixture(
    function: &MirFunction,
    signature: &MirKernelSignature,
    types: &TypeTable,
    target: &Target,
) -> Result<radix_kir::Program, crate::LowerError> {
    let context = MirValidationContext::new(types);
    let kernel = LaneKernel {
        name: "single_operation_provenance",
        function,
        signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
            m: 2,
            n: 3,
            workgroup_x: 64,
            dispatch_x: 6,
            batched: None,
        }),
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
}

#[test]
fn an_unsplit_body_with_a_computed_transpose_prefix_is_refused() {
    // With split recipes off the whole body plans as one transpose, but the first
    // live statement computes the transpose input: direct lowering only reads a
    // transpose-first body and refuses the unnamed prefix operation by name.
    let (mut function, signature, types) = transpose_tail_fixture(false);
    let span = radix_lexer::Span::default();
    let input_ty = function.params[0].ty;
    function.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: input_ty,
        mutable: false,
        span,
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ],
                    return_ty: input_ty,
                },
            },
            span,
        },
    );
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind {
        call.args = vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))];
    }
    let error = lower_transpose_fixture(&function, &signature, &types, &Target::cranelift())
        .expect_err("a computed prefix is not a transpose-first body");
    assert!(
        matches!(
            &error,
            crate::LowerError::Unsupported {
                class: crate::RefusalClass::Internal,
                form,
            } if form == "an operation the plan does not name"
        ),
        "unexpected refusal: {error:?}"
    );
}

fn single_operation_reduction_plan() -> CollectionKernelPlan {
    CollectionKernelPlan::TreeReduction(crate::kernel_plan::ReductionPlan {
        op: crate::kernel_plan::ReduceOp::Sum,
        length: 6,
        workgroup_x: 64,
        partials: 1,
        shared_memory: crate::kernel_plan::SharedMemoryLayout {
            element_byte_width: 4,
            slot_count: 64,
            buffer_name: "shared".into(),
        },
        barriers: Vec::new(),
        oob_padding: crate::kernel_plan::OobPaddingPolicy::ZeroFill,
    })
}

#[test]
fn single_operation_provenance_tree_reduction_runs_numerically() {
    let (mut function, mut signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind {
        call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::Sum);
    }
    signature.output.element_count = 1;
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "single_operation_reduction",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &single_operation_reduction_plan(),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("direct reduction provenance lowers: {error}"));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory).unwrap_or_else(|error| panic!("direct reduction runs: {error}"));
    assert_eq!(memory.buffer("b1").unwrap().f32s(), &[21.0]);
}

#[test]
fn single_operation_provenance_tree_reduction_copy_output_runs_numerically() {
    let (mut function, mut signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    if let MirStatementKind::RuntimeCall { destination, call } =
        &mut function.blocks[0].statements[0].kind
    {
        call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::Sum);
        *destination = Some(MirPlace::local(MirLocalId(2)));
    }
    signature.output.element_count = 1;
    let output_ty = function.locals[1].ty;
    function.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: output_ty,
        mutable: true,
        span: radix_lexer::Span::default(),
    });
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: radix_mir::MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                ty: output_ty,
                span: radix_lexer::Span::default(),
            },
        },
        span: radix_lexer::Span::default(),
    });
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "single_operation_reduction_copy_output",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &single_operation_reduction_plan(),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("copied reduction result lowers: {error}"));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory).unwrap_or_else(|error| panic!("copied reduction runs: {error}"));
    assert_eq!(memory.buffer("b1").unwrap().f32s(), &[21.0]);
}

#[test]
fn single_operation_provenance_abi_output_without_return_runs_numerically() {
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    function.params.truncate(1);
    function.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let program = lower_transpose_fixture(&function, &signature, &types, &Target::cranelift())
        .unwrap_or_else(|error| panic!("ABI output resource tied to operation lowers: {error}"));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    run(&program, &mut memory)
        .unwrap_or_else(|error| panic!("ABI output resource operation runs: {error}"));
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn single_operation_provenance_refuses_a_disconnected_abi_output_without_return() {
    let (mut function, mut signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    function.params.truncate(1);
    function.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: function.locals[1].ty,
        mutable: true,
        span: radix_lexer::Span::default(),
    });
    signature.output.source_local = Some(MirLocalId(2));
    function.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let error =
        lower_transpose_fixture(&function, &signature, &types, &Target::metal()).unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a result resource not tied to the returned operation value"),
        "{error:?}"
    );
}

#[test]
fn single_operation_provenance_direct_and_copy_outputs_run_numerically() {
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    let direct = lower_transpose_fixture(&function, &signature, &types, &Target::cranelift())
        .unwrap_or_else(|error| panic!("direct operation result lowers: {error}"));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    run(&direct, &mut memory).unwrap_or_else(|error| panic!("direct operation runs: {error}"));
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );

    let mut copied = function.clone();
    let output_ty = copied.locals[1].ty;
    copied.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: output_ty,
        mutable: true,
        span: radix_lexer::Span::default(),
    });
    if let MirStatementKind::RuntimeCall { destination, .. } =
        &mut copied.blocks[0].statements[0].kind
    {
        *destination = Some(MirPlace::local(MirLocalId(2)));
    }
    copied.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: radix_mir::MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                ty: output_ty,
                span: radix_lexer::Span::default(),
            },
        },
        span: radix_lexer::Span::default(),
    });
    let copied_program = lower_transpose_fixture(&copied, &signature, &types, &Target::cranelift())
        .unwrap_or_else(|error| panic!("copied operation result lowers: {error}"));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    run(&copied_program, &mut memory)
        .unwrap_or_else(|error| panic!("copied operation runs: {error}"));
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn single_operation_provenance_accepts_a_copied_input_alias() {
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    let input_ty = function.locals[0].ty;
    function.temps.push(MirTemp {
        id: MirTempId(0),
        ty: input_ty,
        span: radix_lexer::Span::default(),
    });
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind {
        call.args[0] = MirOperand::Temp(MirTempId(0));
    }
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: radix_mir::MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    ty: input_ty,
                    span: radix_lexer::Span::default(),
                },
            },
            span: radix_lexer::Span::default(),
        },
    );
    let program = lower_transpose_fixture(&function, &signature, &types, &Target::cranelift())
        .unwrap_or_else(|error| panic!("a copied parameter input lowers: {error}"));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    run(&program, &mut memory)
        .unwrap_or_else(|error| panic!("the copied parameter input runs: {error}"));
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn single_operation_provenance_refuses_a_disconnected_synthetic_result() {
    let (mut function, mut signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))));
    signature.output.source_local = None;
    let error =
        lower_transpose_fixture(&function, &signature, &types, &Target::metal()).unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a result resource not tied to the returned operation value"),
        "{error:?}"
    );
}

#[test]
fn single_operation_provenance_refuses_overwritten_input_and_disconnected_output() {
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: radix_mir::MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    ty: function.locals[0].ty,
                    span: radix_lexer::Span::default(),
                },
            },
            span: radix_lexer::Span::default(),
        },
    );
    let error =
        lower_transpose_fixture(&function, &signature, &types, &Target::metal()).unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "an operation over an overwritten tensor parameter"),
        "{error:?}"
    );

    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: radix_mir::MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                ty: function.locals[1].ty,
                span: radix_lexer::Span::default(),
            },
        },
        span: radix_lexer::Span::default(),
    });
    let error =
        lower_transpose_fixture(&function, &signature, &types, &Target::metal()).unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a writable output not produced by the operation"),
        "{error:?}"
    );

    // A pre-call alias of an input is not the operation result after that input is overwritten.
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: radix_mir::MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    ty: function.locals[1].ty,
                    span: radix_lexer::Span::default(),
                },
            },
            span: radix_lexer::Span::default(),
        },
    );
    if let MirStatementKind::RuntimeCall { destination, .. } =
        &mut function.blocks[0].statements[1].kind
    {
        *destination = Some(MirPlace::local(MirLocalId(0)));
    }
    let error =
        lower_transpose_fixture(&function, &signature, &types, &Target::metal()).unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a writable output not produced by the operation"),
        "{error:?}"
    );
}

#[test]
fn single_operation_provenance_refuses_a_disconnected_return() {
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))));
    let error =
        lower_transpose_fixture(&function, &signature, &types, &Target::metal()).unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a returned value disconnected from the writable output"),
        "{error:?}"
    );

    // Returning the operation result does not authorize writing a different ABI output.
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    let output_ty = function.locals[1].ty;
    function.locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: output_ty,
        mutable: true,
        span: radix_lexer::Span::default(),
    });
    if let MirStatementKind::RuntimeCall { destination, .. } =
        &mut function.blocks[0].statements[0].kind
    {
        *destination = Some(MirPlace::local(MirLocalId(2)));
    }
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))));
    let error =
        lower_transpose_fixture(&function, &signature, &types, &Target::metal()).unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a writable output not produced by the operation"),
        "{error:?}"
    );
}

#[test]
fn computed_reduction_wrong_return_remains_refused() {
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    let input_ty = function.locals[0].ty;
    function.temps.push(MirTemp {
        id: MirTempId(0),
        ty: input_ty,
        span: radix_lexer::Span::default(),
    });
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind {
        call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::Sum);
        call.args[0] = MirOperand::Temp(MirTempId(0));
    }
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: radix_mir::MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    ty: input_ty,
                    span: radix_lexer::Span::default(),
                },
            },
            span: radix_lexer::Span::default(),
        },
    );
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_reduction_wrong_return",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let plan = CollectionKernelPlan::TreeReduction(crate::kernel_plan::ReductionPlan {
        op: crate::kernel_plan::ReduceOp::Sum,
        length: 6,
        workgroup_x: 64,
        partials: 1,
        shared_memory: crate::kernel_plan::SharedMemoryLayout {
            element_byte_width: 4,
            slot_count: 64,
            buffer_name: "shared".into(),
        },
        barriers: Vec::new(),
        oob_padding: crate::kernel_plan::OobPaddingPolicy::ZeroFill,
    });
    let error = lower_tensor_kernel(
        &kernel,
        &plan,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a returned value disconnected from the writable output"),
        "{error:?}"
    );
}

fn computed_operand_reduction_fixture(
    op: MirCollectionOp,
    length: u64,
    partials: u64,
) -> (MirFunction, MirKernelSignature, TypeTable) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let length_axis = types.intern_index(IndexExpr::Literal(length));
    let one_axis = types.intern_index(IndexExpr::Literal(1));
    let input_shape = types.intern_index(IndexExpr::Tuple(vec![length_axis, one_axis]));
    let input_ty = MirType::semantic(types.tensor_with_shape(f32_id, input_shape));
    let scalar_ty = MirType::semantic(f32_id);
    let partials_axis = types.intern_index(IndexExpr::Literal(partials));
    let output_ty = MirType::semantic(types.tensor_with_shape(f32_id, partials_axis));
    let span = radix_lexer::Span::default();
    let params = (0..3)
        .map(|id| MirParam {
            local: MirLocalId(id),
            name: None,
            ty: if id == 2 { output_ty } else { input_ty },
            mode: if id == 2 {
                MirParamMode::MutRef
            } else {
                MirParamMode::Owned
            },
            span,
        })
        .collect();
    let local = |id, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span,
    };
    let call = |destination, intrinsic, args, return_ty| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(intrinsic),
                args,
                return_ty,
            },
        },
        span,
    };
    // residual = prediction - target; squared = residual ⊙ residual;
    // the plan's reduction folds squared.
    let statements = vec![
        call(
            Some(MirPlace::temp(MirTempId(0))),
            MirCollectionOp::TensorSub,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
            input_ty,
        ),
        call(
            Some(MirPlace::temp(MirTempId(1))),
            MirCollectionOp::TensorMul,
            vec![
                MirOperand::Temp(MirTempId(0)),
                MirOperand::Temp(MirTempId(0)),
            ],
            input_ty,
        ),
        call(
            Some(MirPlace::local(MirLocalId(2))),
            op,
            vec![MirOperand::Temp(MirTempId(1))],
            output_ty,
        ),
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: vec![
            local(0, input_ty, false),
            local(1, input_ty, false),
            local(2, output_ty, true),
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: input_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: input_ty,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: output_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource =
        |binding, role, access, element_count, source_local, element_ty| MirKernelResource {
            group: 0,
            binding,
            kind: MirKernelResourceKind::StorageBuffer,
            role,
            access,
            element_ty,
            element_count,
            source_local: Some(MirLocalId(source_local)),
            source_name: Some(format!("b{binding}")),
            reduced_projection: None,
            class_origin: None,
        };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            length,
            0,
            scalar_ty,
        ),
        extra_inputs: vec![resource(
            1,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            length,
            1,
            scalar_ty,
        )],
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            partials,
            2,
            scalar_ty,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: partials,
            y: 1,
            z: 1,
        },
    };
    (function, signature, types)
}

fn computed_operand_reduction_plan(
    op: ReduceOp,
    length: u64,
    partials: u64,
) -> CollectionKernelPlan {
    computed_operand_reduction_plan_with_workgroup(op, length, partials, 64)
}

/// The same plan over another workgroup: a 128-wide workgroup fills every
/// fold lane (FOLD_LANES is 128), so padding cannot enter a partial.
fn computed_operand_reduction_plan_with_workgroup(
    op: ReduceOp,
    length: u64,
    partials: u64,
    workgroup_x: u32,
) -> CollectionKernelPlan {
    CollectionKernelPlan::TreeReduction(crate::kernel_plan::ReductionPlan {
        op,
        length,
        workgroup_x,
        partials,
        shared_memory: crate::kernel_plan::SharedMemoryLayout {
            element_byte_width: 4,
            slot_count: workgroup_x,
            buffer_name: "shared".into(),
        },
        barriers: Vec::new(),
        oob_padding: crate::kernel_plan::OobPaddingPolicy::ZeroFill,
    })
}

/// Lower and run a `(a - b) ⊙ (a - b)` reduction over `a` and `b`.
fn run_computed_operand_reduction(
    op: ReduceOp,
    called: MirCollectionOp,
    length: u64,
    partials: u64,
    a: &[f32],
    b: &[f32],
) -> Vec<f32> {
    let (function, signature, types) = computed_operand_reduction_fixture(called, length, partials);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_operand_reduction",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let lowered = lower_tensor_kernel_with_provenance(
        &kernel,
        None,
        &computed_operand_reduction_plan(op, length, partials),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("a computed reduction operand lowers: {error}"));
    assert_eq!(lowered.reduction_tail_partials, None);
    let program = lowered.program;
    assert_eq!(
        program.stages.len(),
        2,
        "the operand stage precedes the fold"
    );
    radix_kir::validate(&program, &Target::cranelift()).expect("computed stages validate");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(a))
        .with_buffer("b1", Buffer::from_f32(b))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, partials as usize));
    run(&program, &mut memory)
        .unwrap_or_else(|error| panic!("a computed reduction operand runs: {error}"));
    memory
        .buffer("b2")
        .expect("the output buffer")
        .f32s()
        .to_vec()
}

#[test]
fn computed_operand_tree_reduction_sum_and_mean_run_numerically() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [0.0, 1.0, 1.0, 2.0, 3.0, 5.0];
    // (a - b)² = 1 + 1 + 4 + 4 + 4 + 1
    let sum = run_computed_operand_reduction(ReduceOp::Sum, MirCollectionOp::Sum, 6, 1, &a, &b);
    assert_eq!(sum, vec![15.0]);
    let mean =
        run_computed_operand_reduction(ReduceOp::Mean, MirCollectionOp::TensorMean, 6, 1, &a, &b);
    assert_eq!(mean, vec![2.5]);
}

#[test]
fn computed_operand_tree_reduction_splits_into_partials() {
    let a: Vec<f32> = (0..300).map(|value| value as f32).collect();
    let b = vec![0.0_f32; 300];
    let partials = 4;
    let partial_values =
        run_computed_operand_reduction(ReduceOp::Sum, MirCollectionOp::Sum, 300, partials, &a, &b);
    let total: f32 = partial_values.iter().sum();
    let expected: f32 = (0..300).map(|value| (value * value) as f32).sum();
    assert_eq!(total, expected, "the partials fold every element once");
    assert_eq!(partial_values.len(), partials as usize);
}

#[test]
fn computed_operand_tree_reduction_respects_prefix_copy_order() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    let span = radix_lexer::Span::default();
    let input_ty = function.temps[0].ty;
    // Replace the residual before it is squared: the result is sum(a²),
    // not sum((a - b)²).
    function.blocks[0].statements.insert(
        1,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(100),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                    ty: input_ty,
                    span,
                },
            },
            span,
        },
    );
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_operand_copy_order",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("ordered copy lowers");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1., 2., 3., 4., 5., 6.]))
        .with_buffer("b1", Buffer::from_f32(&[1., 1., 1., 1., 1., 1.]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory).expect("ordered copy runs");
    assert_eq!(memory.buffer("b2").unwrap().f32s(), &[91.0]);
}

#[test]
fn computed_operand_tree_reduction_host_combine_order_matters() {
    // One nonzero element in each workgroup: the existing device fold yields
    // these exact partials, which the dispatcher combines left to right.
    let mut a = vec![0.0_f32; 256];
    a[0] = 4096.0;
    a[64] = 1.0;
    a[128] = 1.0;
    a[192] = 1.0;
    let partials = run_computed_operand_reduction(
        ReduceOp::Sum,
        MirCollectionOp::Sum,
        256,
        4,
        &a,
        &[0.0; 256],
    );
    assert_eq!(partials, vec![16_777_216.0, 1.0, 1.0, 1.0]);
    let host = partials.iter().copied().reduce(|a, b| a + b).unwrap();
    let tree = radix_kir::fold::defined_fold(FoldOp::Sum, &partials, 4).unwrap();
    assert_eq!(host, 16_777_216.0);
    assert_eq!(tree, 16_777_218.0);
}

#[test]
fn reduction_tail_positive_zero_fill_loses_negative_zero() {
    // The host starts with cell zero and adds every remaining cell.
    let host = [-0.0_f32, 0.0, 0.0, 0.0]
        .into_iter()
        .reduce(|a, b| a + b)
        .unwrap();
    assert_eq!(host.to_bits(), 0.0_f32.to_bits());
    assert_ne!(host.to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn reduction_tail_all_negative_zero_host_reference() {
    // Reference partials are all negative zero; neutral filling must not alter them.
    let partials = [-0.0_f32; 4];
    let host = partials.iter().copied().reduce(|a, b| a + b).unwrap();
    assert_eq!(host.to_bits(), (-0.0_f32).to_bits());
    // Neutral-fill of the remaining output cells changes the host result.
    let filled = [host, 0.0, 0.0, 0.0]
        .into_iter()
        .reduce(|a, b| a + b)
        .unwrap();
    assert_eq!(filled.to_bits(), 0.0_f32.to_bits());
}

#[test]
fn reduction_tail_sign_bit_lands_in_cell_zero_over_multiple_partials() {
    // A defined Sum fold seeds every partial with the +0.0 identity, so an
    // all-negative-zero operand yields +0.0 partials on the device and on
    // the host alike; negative-zero partials are unproducible through the
    // fold. What this pins instead: the multi-partial chain runs over the
    // scratch, the tail's signed result lands bit-exactly in output cell
    // zero, and cells 1..3 keep the fold's partials — the layout the
    // dispatcher's cell-zero return consumes (the host reference stays in
    // `reduction_tail_all_negative_zero_host_reference`).
    let (mut function, mut signature, types) = direct_reduction_tail_fixture_of_length(512);
    function.blocks[0].statements[1] = reduction_tail_scale(-1.0);
    signature.input.element_count = 512;
    signature.output.element_count = 4;
    signature.workgroup = MirWorkgroupSize { x: 128, y: 1, z: 1 };
    signature.dispatch_size = MirKernelDispatchSize { x: 4, y: 1, z: 1 };
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "negative_zero_multi_partial_tail",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let lowered = lower_tensor_kernel_with_provenance(
        &kernel,
        None,
        &computed_operand_reduction_plan_with_workgroup(ReduceOp::Sum, 512, 4, 128),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("a negative-zero tail lowers: {error}"));
    assert_eq!(lowered.reduction_tail_partials, Some(4));
    assert_eq!(lowered.program.stages.len(), 2);
    let zeros = vec![-0.0_f32; 512];
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&zeros))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4));
    run(&lowered.program, &mut memory)
        .unwrap_or_else(|error| panic!("a negative-zero tail runs: {error}"));
    let cells = memory.buffer("b2").unwrap().f32s().to_vec();
    assert_eq!(cells.len(), 4);
    assert_eq!(
        cells[0].to_bits(),
        (-0.0_f32).to_bits(),
        "cell 0 carries the tail's sign"
    );
    for (index, cell) in cells[1..].iter().enumerate() {
        assert_eq!(
            cell.to_bits(),
            0.0_f32.to_bits(),
            "cell {} keeps its partial",
            index + 1,
        );
    }
}

#[test]
fn reduction_tail_negates_a_mean_over_multiple_partials() {
    // Mean partials are pre-divided by the true length; the operand is
    // squared, so the mean of (v % 4)² over 0..256 is 14×64/256 = 3.5.
    let a: Vec<f32> = (0..256).map(|value| (value % 4) as f32).collect();
    let b = vec![0.0_f32; 256];
    let negated = run_reduction_with_tail(
        ReduceOp::Mean,
        MirCollectionOp::TensorMean,
        256,
        4,
        reduction_tail_statement(MirCollectionOp::TensorNeg, scalar_output_type()),
        3,
        &a,
        &b,
    );
    assert_eq!(negated[0], -3.5);
    assert_eq!(&negated[1..], &[0.875; 3]);
}

/// The order-sensitive operand of the multi-partial tail acceptance tests:
/// one 4096² = 2²⁴ partial then three ones, the data of
/// `computed_operand_tree_reduction_host_combine_order_matters`.
fn order_sensitive_reduction_operands() -> (Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0_f32; 256];
    a[0] = 4096.0;
    a[64] = 1.0;
    a[128] = 1.0;
    a[192] = 1.0;
    let b = vec![0.0_f32; 256];
    (a, b)
}

#[test]
fn computed_operand_tree_reduction_tail_keeps_the_host_combine_order() {
    // The ascending host combine of [2²⁴, 1, 1, 1] rounds 2²⁴+1 back to
    // 2²⁴; a device halving tree would reach 2²⁴+2. The tail negates what
    // the ascending chain produced, so cell zero must come back exactly
    // negative 2²⁴.
    let (a, b) = order_sensitive_reduction_operands();
    let negated = run_reduction_with_tail(
        ReduceOp::Sum,
        MirCollectionOp::Sum,
        256,
        4,
        reduction_tail_statement(MirCollectionOp::TensorNeg, scalar_output_type()),
        3,
        &a,
        &b,
    );
    assert_eq!(negated[0].to_bits(), (-16_777_216.0_f32).to_bits());
    // The tail overwrites cell zero only; the other partials remain.
    assert_eq!(&negated[1..], &[1.0, 1.0, 1.0]);
    // The same operand with 2.0 elements: 4.0 partials make a fill of the
    // remaining cells detectable (2²⁴+4·3 vs 2²⁴), though not the order.
    let mut a = vec![0.0_f32; 256];
    a[0] = 4096.0;
    a[64] = 2.0;
    a[128] = 2.0;
    a[192] = 2.0;
    let b = vec![0.0_f32; 256];
    let negated = run_reduction_with_tail(
        ReduceOp::Sum,
        MirCollectionOp::Sum,
        256,
        4,
        reduction_tail_statement(MirCollectionOp::TensorNeg, scalar_output_type()),
        3,
        &a,
        &b,
    );
    assert_eq!(negated[0].to_bits(), (-16_777_228.0_f32).to_bits());
}

#[test]
fn computed_operand_tree_reduction_assigned_tail_keeps_the_host_combine_order() {
    let (a, b) = order_sensitive_reduction_operands();
    let span = radix_lexer::Span::default();
    let output_ty = scalar_output_type();
    let assigned = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: MirValue {
                id: MirValueId(100),
                kind: MirValueKind::Unary {
                    op: radix_mir::MirUnOp::Neg,
                    operand: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                },
                ty: output_ty,
                span,
            },
        },
        span,
    };
    let negated = run_reduction_with_tail(
        ReduceOp::Sum,
        MirCollectionOp::Sum,
        256,
        4,
        assigned,
        3,
        &a,
        &b,
    );
    assert_eq!(negated[0].to_bits(), (-16_777_216.0_f32).to_bits());
}

#[test]
fn computed_operand_tree_reduction_refuses_a_max_tail_over_multiple_partials() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::TensorMax, 256, 4);
    function.blocks[0].statements.push(reduction_tail_statement(
        MirCollectionOp::TensorNeg,
        scalar_output_type(),
    ));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_max_tail_refusal",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Max, 256, 4),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a tree reduction tail over more than one Max or Min partial"),
        "{error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_refuses_a_tail_over_the_partials_bound() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 257 * 64, 257);
    function.blocks[0].statements.push(reduction_tail_statement(
        MirCollectionOp::TensorNeg,
        scalar_output_type(),
    ));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_over_bound_tail_refusal",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 257 * 64, 257),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a tree reduction tail over more than 256 partials"),
        "{error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_refuses_a_tail_over_a_run_time_shaped_plan() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 256, 4);
    function.blocks[0].statements.push(reduction_tail_statement(
        MirCollectionOp::TensorNeg,
        scalar_output_type(),
    ));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_runtime_shaped_tail_refusal",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let runtime = RUNTIME_SHAPED_ELEMENT_COUNT;
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, runtime, runtime),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a tree reduction tail over a run-time shaped plan"),
        "{error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_refuses_a_second_reduction() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 256, 4);
    let span = radix_lexer::Span::default();
    let output_ty = function.return_ty;
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                return_ty: output_ty,
            },
        },
        span,
    });
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_second_reduction_refusal",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 256, 4),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a computed tree reduction with a second reduction"),
        "{error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_mean_splits_into_partials() {
    let a: Vec<f32> = (0..256).map(|value| (value % 4) as f32).collect();
    let b = vec![0.0_f32; 256];
    let partials =
        run_computed_operand_reduction(ReduceOp::Mean, MirCollectionOp::TensorMean, 256, 4, &a, &b);
    assert_eq!(partials.len(), 4);
    assert_eq!(partials.iter().sum::<f32>(), 3.5);
}

#[test]
fn computed_operand_tree_reduction_extrema_split_into_partials() {
    let a: Vec<f32> = (0..300).map(|value| (value % 17 + 1) as f32).collect();
    let b = vec![0.0_f32; 300];
    let max =
        run_computed_operand_reduction(ReduceOp::Max, MirCollectionOp::TensorMax, 300, 4, &a, &b);
    let min =
        run_computed_operand_reduction(ReduceOp::Min, MirCollectionOp::TensorMin, 300, 4, &a, &b);
    assert_eq!(max.iter().copied().fold(f32::NEG_INFINITY, f32::max), 289.0);
    assert_eq!(min.iter().copied().fold(f32::INFINITY, f32::min), 1.0);
}

#[test]
fn computed_operand_tree_reduction_refuses_disconnected_return() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    let span = radix_lexer::Span::default();
    let output_ty = function.return_ty;
    function.temps.push(MirTemp {
        id: MirTempId(2),
        ty: output_ty,
        span,
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(2)),
                value: MirValue {
                    id: MirValueId(100),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                    ty: output_ty,
                    span,
                },
            },
            span,
        },
    );
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2))));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_operand_disconnected_return",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a returned value disconnected from the writable output"),
        "{error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_refuses_an_unrelated_scalar_return() {
    // The reduction is the body's last statement, so there is no tail: the
    // returned value must still be the one the reduction produced. A scalar
    // initialized before the reduction is a well-typed but unrelated return.
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    let span = radix_lexer::Span::default();
    let scalar_ty = signature.input.element_ty;
    let scalar = MirLocalId(3);
    function.locals.push(MirLocal {
        id: scalar,
        name: None,
        ty: scalar_ty,
        mutable: false,
        span,
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(scalar),
                value: MirValue {
                    id: MirValueId(200),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(7.0))),
                    ty: scalar_ty,
                    span,
                },
            },
            span,
        },
    );
    function.return_ty = scalar_ty;
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(scalar))));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_operand_unrelated_scalar_return",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a returned value disconnected from the writable output"),
        "{error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_refuses_an_extra_writable_result() {
    let (function, mut signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    let mut extra = signature.output.clone();
    extra.binding = 3;
    extra.access = MirKernelResourceAccess::Write;
    extra.source_local = None;
    signature.extra_outputs.push(extra);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_operand_extra_output",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "an operation with more than one result"),
        "{error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_refuses_overwritten_output() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    let span = radix_lexer::Span::default();
    let output_ty = function.return_ty;
    function.temps.push(MirTemp {
        id: MirTempId(2),
        ty: output_ty,
        span,
    });
    let copy = |destination, source, id| MirStatement {
        kind: MirStatementKind::Assign {
            place: destination,
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Operand(source),
                ty: output_ty,
                span,
            },
        },
        span,
    };
    function.blocks[0].statements.insert(
        0,
        copy(
            MirPlace::temp(MirTempId(2)),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            100,
        ),
    );
    function.blocks[0].statements.push(copy(
        MirPlace::local(MirLocalId(2)),
        MirOperand::Temp(MirTempId(2)),
        101,
    ));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_operand_overwritten_output",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { ref form, .. }
        if form == "a writable output not produced by the operation"),
        "{error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_refuses_a_mismatched_length() {
    let (function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "computed_operand_reduction_length",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 5, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            crate::LowerError::Unsupported {
                class: crate::RefusalClass::Internal,
                ..
            }
        ),
        "unexpected refusal: {error:?}"
    );
}

fn transpose_tail_fixture(
    extra_unsupported_op: bool,
) -> (MirFunction, MirKernelSignature, TypeTable) {
    transpose_tail_fixture_with_shape(extra_unsupported_op, 2, 3)
}

fn transpose_tail_fixture_with_shape(
    extra_unsupported_op: bool,
    m: u64,
    n: u64,
) -> (MirFunction, MirKernelSignature, TypeTable) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let void_id = types.primitive(Primitive::Void);
    let two = types.intern_index(IndexExpr::Literal(m));
    let three = types.intern_index(IndexExpr::Literal(n));
    let input_shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let output_shape = types.intern_index(IndexExpr::Tuple(vec![three, two]));
    let input_ty = MirType::semantic(types.tensor_with_shape(f32_id, input_shape));
    let output_ty = MirType::semantic(types.tensor_with_shape(f32_id, output_shape));
    let scalar_ty = MirType::semantic(f32_id);
    let void_ty = MirType::semantic(void_id);
    let span = radix_lexer::Span::default();
    let params = vec![
        MirParam {
            local: MirLocalId(0),
            name: None,
            ty: input_ty,
            mode: MirParamMode::Owned,
            span,
        },
        MirParam {
            local: MirLocalId(1),
            name: None,
            ty: output_ty,
            mode: MirParamMode::MutRef,
            span,
        },
    ];
    let local = |id, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span,
    };
    let call = |intrinsic, args, return_ty| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(intrinsic),
                args,
                return_ty,
            },
        },
        span,
    };
    let mut statements = vec![
        call(
            MirCollectionOp::TensorTranspose,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            output_ty,
        ),
        call(
            MirCollectionOp::TensorNeg,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
            output_ty,
        ),
    ];
    if extra_unsupported_op {
        statements.push(call(MirCollectionOp::TensorFromFlat, Vec::new(), output_ty));
    }
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: vec![local(0, input_ty, false), local(1, output_ty, true)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, element_count, source_local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: scalar_ty,
        element_count,
        source_local: Some(MirLocalId(source_local)),
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            m * n,
            0,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            m * n,
            1,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: m * n,
            y: 1,
            z: 1,
        },
    };
    (function, signature, types)
}

#[test]
fn literal_transpose_uses_a_padded_tile_and_preserves_values() {
    let (mut function, signature, types) = transpose_tail_fixture(false);
    function.blocks[0].statements.truncate(1);
    let target = Target::metal();
    let program = lower_transpose_fixture(&function, &signature, &types, &target).unwrap();
    radix_kir::validate(&program, &target).unwrap();
    let wgsl_target = Target::wgsl();
    let wgsl = lower_transpose_fixture(&function, &signature, &types, &wgsl_target).unwrap();
    radix_kir::validate(&wgsl, &wgsl_target).unwrap();
    let stage = program.stages[0].kernel().unwrap();
    assert_eq!(stage.domain, KernelDomain::Cooperative);
    assert_eq!(stage.shared.len(), 1);
    assert_eq!(stage.shared[0].len, Size::lit(32 * 33));
    assert!(stage.body.iter().any(|stmt| matches!(stmt, Stmt::Barrier)));
    // The literal 32×8 workgroup: the 2×3 source is one tile, so one workgroup
    // on each grid axis and no batch heads.
    assert_eq!(
        program.stages[0].launch.workgroup,
        [Size::lit(32), Size::lit(8), Size::lit(1)]
    );
    assert_eq!(
        program.stages[0].launch.grid,
        [Size::lit(1), Size::lit(1), Size::lit(1)]
    );
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    let execution = run(&program, &mut memory).unwrap();
    assert!(execution.fault.is_none());
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

#[test]
fn explicit_output_transpose_tail_writes_the_final_value() {
    let (mut function, signature, types) = transpose_tail_fixture_with_shape(false, 65, 33);
    let output_ty = function.locals[1].ty;
    let mut temporary = function.locals[1].clone();
    temporary.id = MirLocalId(2);
    temporary.mutable = true;
    function.locals.push(temporary);
    for statement in &mut function.blocks[0].statements {
        if let MirStatementKind::RuntimeCall { destination, call } = &mut statement.kind {
            *destination = Some(MirPlace::local(MirLocalId(2)));
            if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorNeg) {
                call.args = vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))];
            }
        }
    }
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(99),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                ))),
                ty: output_ty,
                span: radix_lexer::Span::default(),
            },
        },
        span: radix_lexer::Span::default(),
    });
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "explicit_transpose_neg",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m: 65,
        n: 33,
        workgroup_x: 64,
        dispatch_x: 65 * 33,
        batched: None,
    });
    for target in [Target::cranelift(), Target::metal()] {
        let program = lower_tensor_kernel(
            &kernel,
            &plan,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let input: Vec<f32> = (0..65 * 33).map(|i| (i + 1) as f32).collect();
        let expected: Vec<f32> = (0..33)
            .flat_map(|c| (0..65).map(move |r| -((r * 33 + c + 1) as f32)))
            .collect();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 65 * 33));
        let result = run(&program, &mut memory).unwrap();
        assert!(result.fault.is_none(), "{:?}", result.fault);
        assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
    }
}

#[test]
fn scalar_transpose_boundary_stages_compile_for_cranelift() {
    for (m, n) in [(33, 35), (35, 33), (32, 32), (1, 33)] {
        let (mut function, signature, types) = transpose_tail_fixture_with_shape(false, m, n);
        function.blocks[0].statements.truncate(1);
        let target = Target::cranelift();
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "transpose_boundary",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
            m,
            n,
            workgroup_x: 64,
            dispatch_x: m * n,
            batched: None,
        });
        let program = lower_tensor_kernel(
            &kernel,
            &plan,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{m}x{n} transpose lowers: {error}"));
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|errors| panic!("{m}x{n} transpose invalid: {errors:?}"));
        let input: Vec<f32> = (0..m * n).map(|i| (i + 1) as f32).collect();
        let expected: Vec<f32> = (0..n)
            .flat_map(|col| (0..m).map(move |row| (row * n + col + 1) as f32))
            .collect();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, (m * n) as usize));
        let execution = run(&program, &mut memory)
            .unwrap_or_else(|error| panic!("{m}x{n} transpose oracle: {error}"));
        assert!(execution.fault.is_none(), "{m}x{n}: {:?}", execution.fault);
        assert_eq!(memory.buffer("b1").unwrap().f32s(), expected, "{m}x{n}");
        for index in 0..program.stages.len() {
            radix_kir_clif::kir::compile_lane_stage(&program, &target, index)
                .unwrap_or_else(|error| panic!("{m}x{n} transpose stage {index}: {error}"));
        }
    }
}

#[test]
fn a_pointwise_tail_after_transpose_runs_and_prints_on_metal() {
    let (function, signature, types) = transpose_tail_fixture(false);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "transpose_neg",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m: 2,
        n: 3,
        workgroup_x: 64,
        dispatch_x: 6,
        batched: None,
    });
    let target = Target::metal();
    let program = lower_tensor_kernel(
        &kernel,
        &plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("transpose plus pointwise tail lowers: {error}"));
    assert_eq!(program.stages.len(), 1, "the transpose launch is preserved");
    if let Err(errors) = radix_kir::validate(&program, &target) {
        panic!("the lowered body validates: {errors:?}");
    }
    // The tail rides the padded tile: one cooperative stage, the 32×33 shared
    // tile, a top-level barrier, and a literal 32×8 workgroup per tile of the
    // 2×3 source — one tile column on grid x, one tile row on grid y.
    let stage = program.stages[0].kernel().unwrap();
    assert_eq!(stage.domain, KernelDomain::Cooperative);
    assert_eq!(stage.shared.len(), 1);
    assert_eq!(stage.shared[0].len, Size::lit(32 * 33));
    assert!(stage.body.iter().any(|stmt| matches!(stmt, Stmt::Barrier)));
    assert_eq!(
        program.stages[0].launch.workgroup,
        [Size::lit(32), Size::lit(8), Size::lit(1)]
    );
    assert_eq!(
        program.stages[0].launch.grid,
        [Size::lit(1), Size::lit(1), Size::lit(1)]
    );
    let mut tiled_memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    let execution = run(&program, &mut tiled_memory)
        .unwrap_or_else(|error| panic!("the oracle runs the tiled transpose tail: {error}"));
    assert!(execution.fault.is_none());
    assert_eq!(
        tiled_memory
            .buffer("b1")
            .unwrap_or_else(|| panic!("the output buffer exists"))
            .f32s(),
        &[-1.0, -4.0, -2.0, -5.0, -3.0, -6.0]
    );

    let cpu = Target::cranelift();
    let cpu_program = lower_tensor_kernel(
        &kernel,
        &plan,
        &cpu,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("transpose tail lowers for the numerical reference: {error}"));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    if let Err(error) = run(&cpu_program, &mut memory) {
        panic!("the oracle runs the transpose tail: {error}");
    }
    assert_eq!(
        memory
            .buffer("b1")
            .unwrap_or_else(|| panic!("the output buffer exists"))
            .f32s(),
        &[-1.0, -4.0, -2.0, -5.0, -3.0, -6.0]
    );
}

#[test]
fn tiled_transpose_tail_matches_scalar_across_tiles_and_all_lane_steps() {
    for (m, n) in [(37_u64, 45_u64), (65, 33), (33, 35), (32, 32)] {
        let (function, signature, types) = transpose_tail_fixture_with_shape(false, m, n);
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "transpose_neg_multitile",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
            m,
            n,
            workgroup_x: 64,
            dispatch_x: m * n,
            batched: None,
        });
        let input: Vec<f32> = (0..m * n).map(|i| (i + 1) as f32).collect();
        let expected: Vec<f32> = (0..n)
            .flat_map(|col| (0..m).map(move |row| -((row * n + col + 1) as f32)))
            .collect();
        let mut outputs = Vec::new();
        for (target, tiled) in [
            (Target::metal(), true),
            (Target::cranelift(), false),
            (Target::nvptx_sm80(), true),
        ] {
            let program = lower_tensor_kernel(
                &kernel,
                &plan,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap();
            radix_kir::validate(&program, &target).unwrap();
            if !tiled {
                for index in 0..program.stages.len() {
                    radix_kir_clif::kir::compile_lane_stage(&program, &target, index)
                        .unwrap_or_else(|error| {
                            panic!("{m}x{n} transpose tail stage {index}: {error}")
                        });
                }
            }
            let stage = program.stages[0].kernel().unwrap();
            assert_eq!(!stage.shared.is_empty(), tiled);
            if tiled {
                assert_eq!(stage.domain, KernelDomain::Cooperative);
                assert!(stage.body.iter().any(|stmt| matches!(stmt, Stmt::Barrier)));
                // The literal 32×8 workgroup: one tile column per grid-x
                // workgroup, one tile row per grid-y, no batch heads here.
                assert_eq!(
                    program.stages[0].launch.workgroup,
                    [Size::lit(32), Size::lit(8), Size::lit(1)],
                    "{m}x{n}"
                );
                assert_eq!(
                    program.stages[0].launch.grid,
                    [
                        Size::lit(n.div_ceil(32)),
                        Size::lit(m.div_ceil(32)),
                        Size::lit(1),
                    ],
                    "{m}x{n}"
                );
            }
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&input))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, (m * n) as usize));
            let execution = run(&program, &mut memory).unwrap();
            assert!(execution.fault.is_none(), "{m}x{n}: {:?}", execution.fault);
            let output = memory.buffer("b1").unwrap().f32s().to_vec();
            assert_eq!(output, expected, "{m}x{n}");
            outputs.push(output);
        }
        assert_eq!(outputs[0], outputs[1], "{m}x{n}");
        assert_eq!(outputs[0], outputs[2], "{m}x{n}");
    }
}

#[test]
fn unsupported_transpose_tail_operations_keep_their_named_refusal() {
    let (function, signature, types) = transpose_tail_fixture(true);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "transpose_refusal",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m: 2,
        n: 3,
        workgroup_x: 64,
        dispatch_x: 6,
        batched: None,
    });
    let error = match lower_tensor_kernel(
        &kernel,
        &plan,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    ) {
        Err(error) => error,
        Ok(_) => panic!("an unsupported operation after the transpose is refused"),
    };
    assert!(
        matches!(
            error,
            crate::LowerError::Unsupported { ref form, .. }
                if form == "the collection operation TensorFromFlat"
        ),
        "unexpected refusal: {error:?}"
    );
}

#[test]
fn computed_operand_tree_reduction_single_element_validates() {
    let result =
        run_computed_operand_reduction(ReduceOp::Sum, MirCollectionOp::Sum, 1, 1, &[3.0], &[1.0]);
    assert_eq!(result, vec![4.0]);
}

/// A scalar statement after the reduction: `local2 = op(local2)` for a
/// collection lift, or a plain binary assignment.
fn reduction_tail_statement(call: MirCollectionOp, return_ty: MirType) -> MirStatement {
    let span = radix_lexer::Span::default();
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(call),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                return_ty,
            },
        },
        span,
    }
}

/// A tail that scales the reduction's result by a constant.
fn reduction_tail_scale(factor: f32) -> MirStatement {
    let span = radix_lexer::Span::default();
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: MirValue {
                id: MirValueId(200),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    rhs: MirOperand::Constant(MirConstant::Float(f64::from(factor))),
                },
                ty: scalar_output_type(),
                span,
            },
        },
        span,
    }
}

/// Lower and run the `(a - b) ⊙ (a - b)` reduction plus one scalar tail
/// statement over its result. With one partial the tail runs as a stage of
/// its own over the partial the fold stored.
fn run_reduction_with_tail(
    op: ReduceOp,
    called: MirCollectionOp,
    length: u64,
    partials: u64,
    tail: MirStatement,
    stages: usize,
    a: &[f32],
    b: &[f32],
) -> Vec<f32> {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(called, length, partials);
    function.blocks[0].statements.push(tail);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "reduction_tail",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let lowered = lower_tensor_kernel_with_provenance(
        &kernel,
        None,
        &computed_operand_reduction_plan(op, length, partials),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("a reduction tail lowers: {error}"));
    assert_eq!(lowered.reduction_tail_partials, Some(partials));
    let program = lowered.program;
    assert_eq!(
        program.stages.len(),
        stages,
        "the tail runs as its own stage after the fold"
    );
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(a))
        .with_buffer("b1", Buffer::from_f32(b))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, partials as usize));
    run(&program, &mut memory).unwrap_or_else(|error| panic!("a reduction tail runs: {error}"));
    memory
        .buffer("b2")
        .expect("the output buffer")
        .f32s()
        .to_vec()
}

#[test]
fn reduction_tail_preserves_operand_provenance_at_the_reduction() {
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    let span = radix_lexer::Span::default();
    let input_ty = function.temps[1].ty;
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(1)),
            value: MirValue {
                id: MirValueId(201),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
                ty: input_ty,
                span,
            },
        },
        span,
    });
    function.blocks[0]
        .statements
        .push(reduction_tail_scale(-1.0));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "tail_operand_provenance",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("reduction lowers: {error}"));
    assert_eq!(program.stages.len(), 3);
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b1", Buffer::from_f32(&[0.0, 1.0, 1.0, 2.0, 3.0, 5.0]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory).unwrap();
    assert_eq!(memory.buffer("b2").unwrap().f32s(), &[-15.0]);
}

#[test]
fn reduction_tail_runs_over_a_direct_operand_with_multiple_partials() {
    let (function, mut signature, types) = direct_reduction_tail_fixture();
    signature.output.element_count = 4;
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "direct_multi_partial_tail",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let lowered = lower_tensor_kernel_with_provenance(
        &kernel,
        None,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 4),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("a direct multi-partial tail lowers: {error}"));
    assert_eq!(lowered.reduction_tail_partials, Some(4));
    assert_eq!(
        lowered.program.stages.len(),
        2,
        "the fold reads the parameter, so no operand stage runs"
    );
    radix_kir::validate(&lowered.program, &Target::cranelift()).expect("stages validate");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4));
    run(&lowered.program, &mut memory)
        .unwrap_or_else(|error| panic!("a direct multi-partial tail runs: {error}"));
    assert_eq!(memory.buffer("b2").unwrap().f32s()[0], -21.0);
}

#[test]
fn reduction_tail_negates_a_computed_sum_and_mean() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [0.0, 1.0, 1.0, 2.0, 3.0, 5.0];
    let negated = run_reduction_with_tail(
        ReduceOp::Sum,
        MirCollectionOp::Sum,
        6,
        1,
        reduction_tail_statement(MirCollectionOp::TensorNeg, scalar_output_type()),
        3,
        &a,
        &b,
    );
    assert_eq!(negated, vec![-15.0]);
    let mean = run_reduction_with_tail(
        ReduceOp::Mean,
        MirCollectionOp::TensorMean,
        6,
        1,
        reduction_tail_statement(MirCollectionOp::TensorNeg, scalar_output_type()),
        3,
        &a,
        &b,
    );
    assert_eq!(mean, vec![-2.5]);
}

#[test]
fn reduction_tail_scales_a_computed_mean_by_a_constant() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [0.0, 1.0, 1.0, 2.0, 3.0, 5.0];
    let doubled = run_reduction_with_tail(
        ReduceOp::Mean,
        MirCollectionOp::TensorMean,
        6,
        1,
        reduction_tail_statement(MirCollectionOp::TensorNeg, scalar_output_type()),
        3,
        &a,
        &b,
    );
    assert_eq!(doubled, vec![-2.5]);
    let scaled = run_reduction_with_tail(
        ReduceOp::Mean,
        MirCollectionOp::TensorMean,
        6,
        1,
        reduction_tail_scale(2.0),
        3,
        &a,
        &b,
    );
    assert_eq!(scaled, vec![5.0]);
}

#[test]
fn reduction_tail_negates_computed_extrema() {
    let a: Vec<f32> = (1..=6).map(|value| value as f32).collect();
    let b = vec![0.0; 6];
    let output_ty = scalar_output_type();
    let max = run_reduction_with_tail(
        ReduceOp::Max,
        MirCollectionOp::TensorMax,
        6,
        1,
        reduction_tail_statement(MirCollectionOp::TensorNeg, output_ty),
        3,
        &a,
        &b,
    );
    assert_eq!(max, vec![-36.0]);
    let min = run_reduction_with_tail(
        ReduceOp::Min,
        MirCollectionOp::TensorMin,
        6,
        1,
        reduction_tail_statement(MirCollectionOp::TensorNeg, scalar_output_type()),
        3,
        &a,
        &b,
    );
    assert_eq!(min, vec![-1.0]);
}

#[test]
fn reduction_tail_preserves_the_sign_bit_through_the_scratch() {
    // sum(0.0) folds to +0.0; the tail multiplies it by -1.0, and the one
    // partial the host combine returns unchanged carries that -0.0 bit-exactly.
    let a = [0.0_f32];
    let b = [0.0_f32];
    let negated = run_reduction_with_tail(
        ReduceOp::Sum,
        MirCollectionOp::Sum,
        1,
        1,
        reduction_tail_scale(-1.0),
        3,
        &a,
        &b,
    );
    assert_eq!(negated.len(), 1);
    assert_eq!(negated[0].to_bits(), (-0.0_f32).to_bits());
}

/// The type of the tail's scalar result: one f32 cell.
fn scalar_output_type() -> MirType {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let one = types.intern_index(IndexExpr::Literal(1));
    MirType::semantic(types.tensor_with_shape(f32_id, one))
}

/// A `sum(a)` reduction over one tensor parameter plus a negation tail: the
/// fold reads the parameter, so only the fold and the tail run as stages.
fn direct_reduction_tail_fixture() -> (MirFunction, MirKernelSignature, TypeTable) {
    direct_reduction_tail_fixture_of_length(6)
}

/// The same fixture over a literal `length`-element input, for plans whose
/// workgroup count needs every fold lane valid.
fn direct_reduction_tail_fixture_of_length(
    length: u64,
) -> (MirFunction, MirKernelSignature, TypeTable) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let six = types.intern_index(IndexExpr::Literal(length));
    let one = types.intern_index(IndexExpr::Literal(1));
    let input_shape = types.intern_index(IndexExpr::Tuple(vec![six, one]));
    let input_ty = MirType::semantic(types.tensor_with_shape(f32_id, input_shape));
    let output_shape = types.intern_index(IndexExpr::Tuple(vec![one, one]));
    let output_ty = MirType::semantic(types.tensor_with_shape(f32_id, output_shape));
    let span = radix_lexer::Span::default();
    let params = vec![
        MirParam {
            local: MirLocalId(0),
            name: None,
            ty: input_ty,
            mode: MirParamMode::Owned,
            span,
        },
        MirParam {
            local: MirLocalId(2),
            name: None,
            ty: output_ty,
            mode: MirParamMode::MutRef,
            span,
        },
    ];
    let local = |id, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span,
    };
    let call = |op, args, return_ty| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty,
            },
        },
        span,
    };
    let statements = vec![
        call(
            MirCollectionOp::Sum,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            output_ty,
        ),
        call(
            MirCollectionOp::TensorNeg,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
            output_ty,
        ),
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: vec![local(0, input_ty, false), local(2, output_ty, true)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: output_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, element_count, source_local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: MirType::semantic(f32_id),
        element_count,
        source_local: Some(MirLocalId(source_local)),
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            6,
            0,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            1,
            2,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (function, signature, types)
}

#[test]
fn reduction_tail_after_a_direct_parameter_operand_runs_in_two_stages() {
    let (function, signature, types) = direct_reduction_tail_fixture();
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "direct_reduction_tail",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("a direct-parameter reduction tail lowers: {error}"));
    assert_eq!(
        program.stages.len(),
        2,
        "the fold reads the parameter, so no operand stage runs"
    );
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory)
        .unwrap_or_else(|error| panic!("a direct-parameter reduction tail runs: {error}"));
    assert_eq!(memory.buffer("b2").unwrap().f32s(), &[-21.0]);
}

#[test]
fn reduction_tail_preserves_statement_order_after_a_direct_reduction() {
    let (mut function, signature, types) = direct_reduction_tail_fixture();
    let mut add = reduction_tail_scale(3.0);
    if let MirStatementKind::Assign { value, .. } = &mut add.kind {
        if let MirValueKind::Binary { op, .. } = &mut value.kind {
            *op = MirBinOp::Add;
        } else {
            panic!("expected a binary tail");
        }
    } else {
        panic!("expected an assignment tail");
    }
    function.blocks[0].statements.push(add);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "ordered_direct_reduction_tail",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("ordered reduction tail lowers");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory).expect("ordered reduction tail runs");
    assert_eq!(memory.buffer("b2").unwrap().f32s(), &[-18.0]);
}

#[test]
fn reduction_tail_copies_the_fold_result_before_computing() {
    let (mut function, signature, types) = direct_reduction_tail_fixture();
    let span = radix_lexer::Span::default();
    let ty = function.return_ty;
    function.temps.push(MirTemp {
        id: MirTempId(0),
        ty,
        span,
    });
    function.blocks[0].statements.insert(
        1,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(202),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                    ty,
                    span,
                },
            },
            span,
        },
    );
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[2].kind {
        call.args[0] = MirOperand::Temp(MirTempId(0));
    } else {
        panic!("expected tail call");
    }
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "copied_reduction_tail",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("copied reduction result lowers");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1));
    run(&program, &mut memory).expect("copied reduction tail runs");
    assert_eq!(memory.buffer("b2").unwrap().f32s(), &[-21.0]);
}

#[test]
fn reduction_tail_refuses_a_tensor_parameter_as_tail_input() {
    let (mut function, signature, types) = direct_reduction_tail_fixture();
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind {
        call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    } else {
        panic!("expected tail call");
    }
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "unrelated_reduction_tail",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, LowerError::Unsupported { ref form, .. }
        if form == "a computed tree reduction tail over a tensor parameter"),
        "{error:?}"
    );
}

#[test]
fn reduction_tail_prints_on_metal() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [0.0, 1.0, 1.0, 2.0, 3.0, 5.0];
    let (mut function, signature, types) =
        computed_operand_reduction_fixture(MirCollectionOp::Sum, 6, 1);
    function.blocks[0].statements.push(reduction_tail_statement(
        MirCollectionOp::TensorNeg,
        scalar_output_type(),
    ));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "reduction_tail_metal",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::metal();
    let program = lower_tensor_kernel(
        &kernel,
        &computed_operand_reduction_plan(ReduceOp::Sum, 6, 1),
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("a reduction tail lowers for Metal: {error}"));
    assert_eq!(program.stages.len(), 3, "operand, fold and tail");
    if let Err(errors) = radix_kir::validate(&program, &target) {
        panic!("the tailed reduction validates: {errors:?}");
    }
    let _ = (a, b);
}

#[test]
fn elementwise_group_discards_wide_cache_on_refusal() {
    let (mut function, signature, types) = elementwise_neg_fixture(4);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("expected elementwise call");
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorAdd);
    call.args
        .push(MirOperand::Place(MirPlace::local(MirLocalId(42))));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "refused_group",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let plan = CollectionKernelPlan::Elementwise;
    let mut unscoped = Lowering::new(&kernel, &target, &plan).unwrap();
    assert!(unscoped.elementwise_grouped().is_err());
    assert!(
        matches!(&unscoped.group, ElementwiseGroup::Wide { reads, .. } if !reads.is_empty()),
        "the refusal occurs after a cached wide read"
    );
    let mut scoped = Lowering::new(&kernel, &target, &plan).unwrap();
    assert!(scoped.elementwise().is_err());
    assert!(matches!(scoped.group, ElementwiseGroup::Scalar));
}

#[test]
fn elementwise_group_runs_every_count_remainder_and_broadcast() {
    for count in [1u64, 2, 3, 4, 5, 6, 7, 8, 127, 128, 129, 130, 131, 256, 257] {
        let (function, signature, types) = elementwise_neg_fixture(count);
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "elementwise_neg",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let target = Target::cranelift();
        let program = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("count {count} lowers: {error}"));
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("count {count} validates: {error:?}"));
        for index in 0..program.stages.len() {
            radix_kir_clif::kir::compile_lane_stage(&program, &target, index)
                .unwrap_or_else(|error| panic!("elementwise count {count} stage {index}: {error}"));
        }
        let launch = &program.stages[0].launch;
        let lanes = count.div_ceil(4);
        assert_eq!(
            launch.grid[0],
            Size::lit(lanes.div_ceil(LANE_WORKGROUP)),
            "count {count} launches one lane per group"
        );
        let input: Vec<f32> = (0..count).map(|at| at as f32).collect();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, count as usize));
        run(&program, &mut memory).unwrap_or_else(|error| panic!("count {count} runs: {error}"));
        let expected: Vec<f32> = input.iter().map(|value| -value).collect();
        assert_eq!(
            memory.buffer("b1").unwrap().f32s(),
            expected,
            "count {count}"
        );
    }
}

#[test]
fn elementwise_sign_lane_preserves_zero_sign_and_nan() {
    let (mut function, signature, types) = elementwise_neg_fixture(5);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("expected call");
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorMath(
        radix_types::MirMathFunction::Sign,
    ));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "elementwise_sign",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    radix_kir_clif::kir::compile_lane_stage(&program, &target, 0).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[-3.0, 2.0, 0.0, -0.0, f32::NAN]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 5));
    run(&program, &mut memory).unwrap();
    let values = memory.buffer("b1").unwrap().f32s();
    assert_eq!(&values[..4], &[-1.0, 1.0, 1.0, -1.0]);
    assert!(values[4].is_nan());
}

#[test]
fn elementwise_round_lane_uses_ties_to_even() {
    let (mut function, signature, types) = elementwise_neg_fixture(12);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("expected call");
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorMath(
        radix_types::MirMathFunction::Round,
    ));
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "elementwise_round",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    radix_kir_clif::kir::compile_lane_stage(&program, &target, 0).unwrap();
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_f32(&[
                2.5,
                3.5,
                -2.5,
                -3.5,
                2.2,
                f32::NAN,
                -0.1,
                -0.5,
                -0.0,
                0.1,
                0.5,
                0.0,
            ]),
        )
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 12));
    run(&program, &mut memory).unwrap();
    let values = memory.buffer("b1").unwrap().f32s();
    assert_eq!(&values[..5], &[2.0, 4.0, -2.0, -4.0, 2.0]);
    assert!(values[5].is_nan());
    // IEEE-754 roundToIntegralTiesToEven preserves the sign of zero on negative inputs in [-0.5, -0.0].
    assert_eq!(values[6].to_bits(), (-0.0_f32).to_bits(), "-0.1 -> -0.0");
    assert_eq!(values[7].to_bits(), (-0.0_f32).to_bits(), "-0.5 -> -0.0");
    assert_eq!(values[8].to_bits(), (-0.0_f32).to_bits(), "-0.0 -> -0.0");
    assert_eq!(values[9].to_bits(), (0.0_f32).to_bits(), "0.1 -> +0.0");
    assert_eq!(values[10].to_bits(), (0.0_f32).to_bits(), "0.5 -> +0.0");
    assert_eq!(values[11].to_bits(), (0.0_f32).to_bits(), "0.0 -> +0.0");
}

#[test]
fn elementwise_sign_lane_rejects_missing_operand() {
    let (mut function, signature, types) = elementwise_neg_fixture(1);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!("expected call");
    };
    call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorMath(
        radix_types::MirMathFunction::Sign,
    ));
    call.args.clear();
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "elementwise_sign_bad_arity",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert!(
        lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .is_err()
    );
}

fn collect_loads(block: &[Stmt], into: &mut Vec<(AccessWidth, radix_kir::param::AlignFact)>) {
    let expr = |value: &Expr, into: &mut Vec<_>| {
        fn walk(value: &Expr, into: &mut Vec<(AccessWidth, radix_kir::param::AlignFact)>) {
            if let Expr::Load { width, align, .. } = value {
                into.push((*width, *align));
            }
            for child in value.children() {
                walk(child, into);
            }
        }
        walk(value, into);
    };
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => expr(value, into),
            Stmt::Store { value, .. } => expr(value, into),
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                expr(cond, into);
                collect_loads(then_block, into);
                collect_loads(else_block, into);
            }
            Stmt::For { from, to, body, .. } => {
                expr(from, into);
                expr(to, into);
                collect_loads(body, into);
            }
            Stmt::Loop { body } => collect_loads(body, into),
            _ => {}
        }
    }
}

/// The `(width, align)` of every store and whether its value packs lanes.
fn collect_stores(
    block: &[Stmt],
    into: &mut Vec<(AccessWidth, radix_kir::param::AlignFact, Option<usize>)>,
) {
    for stmt in block {
        match stmt {
            Stmt::Store {
                value,
                width,
                align,
                ..
            } => into.push((
                *width,
                *align,
                match value {
                    Expr::Pack { lanes } => Some(lanes.len()),
                    _ => None,
                },
            )),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_stores(then_block, into);
                collect_stores(else_block, into);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => collect_stores(body, into),
            _ => {}
        }
    }
}

fn elementwise_neg_program(count: u64, target: &Target) -> radix_kir::Program {
    let (function, signature, types) = elementwise_neg_fixture(count);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "elementwise_neg",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("count {count} lowers: {error}"))
}

#[test]
fn elementwise_group_packs_its_computed_stores() {
    for count in [4u64, 8, 256, 5, 7, 257] {
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = elementwise_neg_program(count, &target);
            radix_kir::validate(&program, &target).unwrap_or_else(|error| {
                panic!("count {count} on {:?} validates: {error:?}", target.kind)
            });
            let radix_kir::program::StageWork::Kernel(stage) = &program.stages[0].work else {
                panic!("an elementwise program is a kernel");
            };
            let mut stores = Vec::new();
            collect_stores(&stage.body, &mut stores);
            assert!(!stores.is_empty(), "count {count} writes the output");
            if count.is_multiple_of(4) {
                assert_eq!(
                    stores,
                    vec![(
                        AccessWidth::W4,
                        radix_kir::param::AlignFact::Bytes(16),
                        Some(4)
                    )],
                    "count {count}: one packed computed store on {:?}",
                    target.kind
                );
            } else {
                assert!(
                    stores
                        .iter()
                        .all(|(width, _, pack)| *width == AccessWidth::W1 && pack.is_none()),
                    "count {count}: the tail keeps scalar stores: {stores:?}"
                );
            }
        }
    }
}

/// `lane_family` refuses exactly the faulting forms: an exact integer
/// operation, a division, and a shift whose count it cannot prove
/// non-negative (a negative shift count faults), so the merged store never
/// moves past them. Float arithmetic and fault-free integer ring and bit
/// operations stay provable, and `Not` checks its operand.
#[test]
fn lane_family_refuses_faulting_integer_operations() {
    use radix_kir::build::expr;
    let lets = BTreeMap::new();
    let proven = BTreeMap::new();
    let reads = BTreeMap::new();
    let families = BTreeMap::new();
    let float = Expr::Const(radix_kir::ir::Constant::Float {
        ty: ScalarType::F32,
        value: 1.0,
    });
    let int = expr::lit_int(ScalarType::I64, 3);
    let not_float = super::lane_family(
        &Expr::Arith(
            ArithOp::Add,
            Box::new(float.clone()),
            Box::new(float.clone()),
        ),
        &lets,
        &proven,
        &reads,
        &families,
    );
    assert_eq!(not_float, Some(true));
    let wrapping = super::lane_family(
        &Expr::Arith(
            ArithOp::WrapAdd,
            Box::new(int.clone()),
            Box::new(int.clone()),
        ),
        &lets,
        &proven,
        &reads,
        &families,
    );
    assert_eq!(wrapping, Some(false));
    for op in [
        ArithOp::Add,
        ArithOp::Sub,
        ArithOp::Mul,
        ArithOp::Div,
        ArithOp::Rem,
        ArithOp::Shl,
        ArithOp::Shr,
        ArithOp::WrapShl,
    ] {
        let family = super::lane_family(
            &Expr::Arith(op, Box::new(int.clone()), Box::new(int.clone())),
            &lets,
            &proven,
            &reads,
            &families,
        );
        assert_eq!(family, None, "{op:?} must not be provable over integers");
    }
    // `Not` inspects its operand: a var it cannot resolve refuses the whole
    // expression, the way `BitNot` does.
    let not = super::lane_family(
        &Expr::Unary(UnaryOp::Not, Box::new(Expr::Var(VarId(300)))),
        &lets,
        &proven,
        &reads,
        &families,
    );
    assert_eq!(not, None);
    let not_const = super::lane_family(
        &Expr::Unary(UnaryOp::Not, Box::new(int.clone())),
        &lets,
        &proven,
        &reads,
        &families,
    );
    assert_eq!(not_const, Some(false));
}

#[test]
fn the_packed_computed_store_prints_as_one_vector_store() {
    for count in [4u64, 256] {
        let target = Target::nvptx_sm80();
        let program = elementwise_neg_program(count, &target);
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("count {count} validates NVPTX: {error:?}"));

        let target = Target::metal();
        let program = elementwise_neg_program(count, &target);
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("count {count} validates Metal: {error:?}"));

        let target = Target::amdgcn_gfx942();
        let program = elementwise_neg_program(count, &target);
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("count {count} validates AMDGCN: {error:?}"));
    }
}

#[test]
fn the_packed_computed_stores_give_the_negated_bits_on_the_oracle() {
    for count in [4u64, 8, 5, 7] {
        let target = Target::cranelift();
        let program = elementwise_neg_program(count, &target);
        let values: Vec<f32> = (0..count).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let mut source = Buffer::zeroed(radix_kir::ScalarType::F32, count as usize);
        for (index, value) in values.iter().enumerate() {
            source
                .write(index as i128, &Value::F32(*value), StorePolicy::Plain)
                .unwrap();
        }
        let mut memory = Memory::new().with_buffer("b0", source).with_buffer(
            "b1",
            Buffer::zeroed(radix_kir::ScalarType::F32, count as usize),
        );
        radix_kir_oracle::run(&program, &mut memory)
            .unwrap_or_else(|error| panic!("count {count}: the oracle runs: {error}"));
        for (index, value) in values.iter().enumerate() {
            let Value::F32(got) = memory.buffer("b1").unwrap().read(index as i128).unwrap() else {
                panic!("count {count}: the output holds f32");
            };
            assert_eq!(
                got.to_bits(),
                (-value).to_bits(),
                "count {count} lane {index}"
            );
        }
    }
}

/// The bit mask the i32 elementwise fixture XORs every lane with, chosen so
/// the check flips bits in both halves of the word.
const XOR_MASK: i64 = 0x5A5A_5A5A;

/// The i32 twin of [`elementwise_neg_fixture`]: one whole-tensor bitwise
/// elementwise statement (`y ⇇ x ^ mask`) whose per-lane value is the
/// fault-free integer computation the store coalescer judges.
fn elementwise_xor_i32_fixture(count: u64) -> (MirFunction, MirKernelSignature, TypeTable) {
    let mut types = TypeTable::new();
    let int_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let void_id = types.primitive(Primitive::Void);
    let shape = types.intern_index(IndexExpr::Literal(count));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(int_id, shape));
    let scalar_ty = MirType::semantic(int_id);
    let void_ty = MirType::semantic(void_id);
    let span = radix_lexer::Span::default();
    let params = vec![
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
            mode: MirParamMode::MutRef,
            span,
        },
    ];
    let local = |id, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span,
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: vec![local(0, tensor_ty, false), local(1, tensor_ty, true)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::BitXor,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Int(XOR_MASK)),
                        },
                        ty: scalar_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, source_local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: scalar_ty,
        element_count: count,
        source_local: Some(MirLocalId(source_local)),
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            1,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: count.div_ceil(4),
            y: 1,
            z: 1,
        },
    };
    (function, signature, types)
}

fn elementwise_xor_i32_program(count: u64, target: &Target) -> radix_kir::Program {
    let (function, signature, types) = elementwise_xor_i32_fixture(count);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "elementwise_xor_i32",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("count {count} lowers: {error}"))
}

/// The i32 bitwise elementwise kernel reads like the f32 negation (one proven
/// `W4` wide load per full group) but its stores stay scalar: the merged
/// computed store is an f32-only transform. The lane values are exact-integer
/// computations the coalescer cannot prove fault-free (each lane's carrier
/// widen is a `Plain` integer convert), and a merged store would also drop
/// the i32 cell's trapping store check, so the groups keep four `W1` stores.
#[test]
fn elementwise_i32_group_keeps_proven_wide_loads_and_scalar_stores() {
    for count in [4u64, 8, 256, 5, 7, 257] {
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = elementwise_xor_i32_program(count, &target);
            radix_kir::validate(&program, &target).unwrap_or_else(|error| {
                panic!("count {count} on {:?} validates: {error:?}", target.kind)
            });
            let radix_kir::program::StageWork::Kernel(stage) = &program.stages[0].work else {
                panic!("an elementwise program is a kernel");
            };
            let mut loads = Vec::new();
            collect_loads(&stage.body, &mut loads);
            assert!(!loads.is_empty(), "count {count} reads input");
            if count.is_multiple_of(4) {
                assert!(
                    loads.iter().all(|(width, align)| *width == AccessWidth::W4
                        && *align == radix_kir::param::AlignFact::Bytes(16)),
                    "count {count}: the i32 lanes read one wide load: {loads:?}"
                );
            } else {
                assert!(
                    loads.iter().all(|(width, _)| *width == AccessWidth::W1),
                    "count {count}: {loads:?}"
                );
            }
            let mut stores = Vec::new();
            collect_stores(&stage.body, &mut stores);
            assert!(!stores.is_empty(), "count {count} writes the output");
            assert!(
                stores
                    .iter()
                    .all(|(width, _, pack)| *width == AccessWidth::W1 && pack.is_none()),
                "count {count}: the integer lanes keep scalar stores: {stores:?}"
            );
        }
    }
}

#[test]
fn the_i32_elementwise_kernel_prints_s32_wide_loads_and_scalar_stores() {
    for count in [4u64, 256] {
        let target = Target::nvptx_sm80();
        let program = elementwise_xor_i32_program(count, &target);
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("count {count} validates NVPTX: {error:?}"));

        let target = Target::metal();
        let program = elementwise_xor_i32_program(count, &target);
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("count {count} validates Metal: {error:?}"));

        let target = Target::amdgcn_gfx942();
        let program = elementwise_xor_i32_program(count, &target);
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("count {count} validates AMDGCN: {error:?}"));
    }
}

/// Bit-equivalence, not value tolerance: the scalar integer stores write the
/// XOR's exact bits, the carrier's sign extension included.
#[test]
fn the_i32_elementwise_stores_give_the_xor_bits_on_the_oracle() {
    for count in [4u64, 8, 5, 7] {
        let target = Target::cranelift();
        let program = elementwise_xor_i32_program(count, &target);
        let inputs: Vec<i32> = (0..count)
            .map(|i| {
                (i as i32)
                    .wrapping_mul(0x4591_6E71)
                    .wrapping_add(0x07F4_A7C1)
            })
            .collect();
        let mut source = Buffer::zeroed(radix_kir::ScalarType::I32, count as usize);
        for (index, value) in inputs.iter().enumerate() {
            source
                .write(
                    index as i128,
                    &Value::Int(i128::from(*value)),
                    StorePolicy::Plain,
                )
                .unwrap();
        }
        let mut memory = Memory::new().with_buffer("b0", source).with_buffer(
            "b1",
            Buffer::zeroed(radix_kir::ScalarType::I32, count as usize),
        );
        radix_kir_oracle::run(&program, &mut memory)
            .unwrap_or_else(|error| panic!("count {count}: the oracle runs: {error}"));
        for (index, value) in inputs.iter().enumerate() {
            let Value::Int(got) = memory.buffer("b1").unwrap().read(index as i128).unwrap() else {
                panic!("count {count}: the output holds i32");
            };
            let expected = (*value ^ XOR_MASK as i32) as i128;
            assert_eq!(got, expected, "count {count} lane {index}");
        }
    }
}

#[test]
fn elementwise_group_uses_proven_wide_loads_and_scalar_tails() {
    for count in [4u64, 5, 6, 7, 256, 257] {
        let (function, signature, types) = elementwise_neg_fixture(count);
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "elementwise_neg",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("count {count} lowers: {error}"));
            radix_kir::validate(&program, &target).unwrap_or_else(|error| {
                panic!("count {count} on {:?} validates: {error:?}", target.kind)
            });
            let mut loads = Vec::new();
            let radix_kir::program::StageWork::Kernel(stage) = &program.stages[0].work else {
                panic!("an elementwise program is a kernel");
            };
            collect_loads(&stage.body, &mut loads);
            assert!(!loads.is_empty(), "count {count} reads input");
            if count.is_multiple_of(4) {
                assert!(
                    loads.iter().all(|(width, align)| *width == AccessWidth::W4
                        && *align == radix_kir::param::AlignFact::Bytes(16)),
                    "count {count}: {loads:?}"
                );
            } else {
                assert!(
                    loads.iter().all(|(width, _)| *width == AccessWidth::W1),
                    "count {count}: {loads:?}"
                );
            }
        }
    }
}

/// The exact value of a guard subexpression built only from literals, or `None`
/// when it reads a value only the device knows (a lane position, a tensor
/// extent).
fn literal_value(expr: &Expr) -> Option<i128> {
    match expr {
        Expr::Const(radix_kir::ir::Constant::Int { value, .. }) => Some(*value),
        Expr::Arith(op, a, b) => {
            let (a, b) = (literal_value(a)?, literal_value(b)?);
            match op {
                radix_kir::ir::ArithOp::Add => a.checked_add(b),
                radix_kir::ir::ArithOp::Sub => a.checked_sub(b),
                radix_kir::ir::ArithOp::Mul => a.checked_mul(b),
                radix_kir::ir::ArithOp::Div => (b != 0).then(|| a.div_euclid(b)),
                radix_kir::ir::ArithOp::Rem => (b != 0).then(|| a.rem_euclid(b)),
                _ => None,
            }
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            if literal_value(cond)? != 0 {
                literal_value(then)
            } else {
                literal_value(otherwise)
            }
        }
        Expr::Compare(op, a, b) => {
            use radix_kir::ir::CompareOp;
            let (a, b) = (literal_value(a)?, literal_value(b)?);
            let held = match op {
                CompareOp::Eq => a == b,
                CompareOp::Ne => a != b,
                CompareOp::Lt => a < b,
                CompareOp::Le => a <= b,
                CompareOp::Gt => a > b,
                CompareOp::Ge => a >= b,
            };
            Some(i128::from(held))
        }
        _ => None,
    }
}

/// Every literal subexpression of `expr` is a non-negative count that fits
/// `u32`: a 32-bit integer sum there would wrap on a target that computes it at
/// the declared width instead of faulting.
fn assert_u32_literals(expr: &Expr, what: &str) {
    if let Some(value) = literal_value(expr) {
        assert!(
            (0..=i128::from(u32::MAX)).contains(&value),
            "{what}: the lane guard computes {value}, which leaves 32 bits"
        );
    }
    for child in expr.children() {
        assert_u32_literals(child, what);
    }
}

#[test]
fn elementwise_group_ceiling_division_stays_in_32_bits_at_the_count_limit() {
    for count in [
        u64::from(u32::MAX) - 4,
        u64::from(u32::MAX) - 3,
        u64::from(u32::MAX) - 2,
        u64::from(u32::MAX) - 1,
        u64::from(u32::MAX),
    ] {
        let (function, signature, types) = elementwise_neg_fixture(count);
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "elementwise_neg",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("count {count} lowers: {error}"));
            radix_kir::validate(&program, &target).unwrap_or_else(|error| {
                panic!("count {count} on {:?} validates: {error:?}", target.kind)
            });
            let lanes = count.div_ceil(4);
            let width = lane_workgroup_for_target(&target);
            assert_eq!(
                program.stages[0].launch.workgroup[0],
                Size::lit(width),
                "count {count} on {:?} uses the target lane workgroup",
                target.kind
            );
            assert_eq!(
                program.stages[0].launch.grid[0],
                Size::lit(lanes.div_ceil(width)),
                "count {count} launches one lane per group"
            );
            let radix_kir::program::StageWork::Kernel(stage) = &program.stages[0].work else {
                panic!("an elementwise program is a kernel");
            };
            let guard = stage
                .body
                .iter()
                .find_map(|stmt| match stmt {
                    Stmt::If { cond, .. } => Some(cond),
                    _ => None,
                })
                .expect("the group's lane guard");
            let what = format!("count {count} on {:?}", target.kind);
            assert_u32_literals(guard, &what);
            let Expr::Compare(_, _, bound) = guard else {
                panic!("{what}: the lane guard is a comparison, not {guard:?}");
            };
            assert_eq!(
                literal_value(bound),
                Some(i128::from(lanes as u32)),
                "{what} guards at the launch's group count"
            );
        }
    }
    // The guard's remainder and select print as WGSL too, over a count its grid
    // can launch.
    let (function, signature, types) = elementwise_neg_fixture(5);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "elementwise_neg",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::wgsl();
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("a five-element group lowers for WGSL: {error}"));
    radix_kir::validate(&program, &target).unwrap();
}

#[derive(Clone, Copy)]
enum ShiftFixtureShape {
    Static(&'static [u64]),
    Runtime(usize),
}

fn whole_tensor_shift_diff_fixture(
    shape_kind: ShiftFixtureShape,
    policy: radix_mir::MirBuiltinEdgePolicy,
    offset_a: &[i64],
    offset_b: Option<&[i64]>,
) -> (MirFunction, MirKernelSignature, TypeTable) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let int_id = types.primitive(Primitive::Int);
    let list_ty = MirType::semantic(types.array(int_id));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let (shape_id, element_count) = match shape_kind {
        ShiftFixtureShape::Static(dims) => {
            let dim_ids: Vec<_> = dims
                .iter()
                .map(|&d| types.intern_index(IndexExpr::Literal(d)))
                .collect();
            let count = dims.iter().product();
            (types.intern_index(IndexExpr::Tuple(dim_ids)), count)
        }
        ShiftFixtureShape::Runtime(rank) => {
            let dim_ids: Vec<_> = (0..rank)
                .map(|axis| types.intern_index(IndexExpr::Param(radix_lexer::Symbol(axis as u32))))
                .collect();
            (
                types.intern_index(IndexExpr::Tuple(dim_ids)),
                RUNTIME_SHAPED_ELEMENT_COUNT,
            )
        }
    };
    let tensor_ty = MirType::semantic(types.tensor_with_shape(f32_id, shape_id));

    let construct_offsets = |dest: u32, offsets: &[i64]| MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(dest)),
            aggregate: radix_mir::MirAggregate {
                kind: radix_mir::MirAggregateKind::Array,
                ty: list_ty,
                fields: radix_mir::MirAggregateFields::Ordered(
                    offsets
                        .iter()
                        .map(|&v| {
                            radix_mir::MirAggregateItem::Operand(MirOperand::Constant(
                                MirConstant::Int(v),
                            ))
                        })
                        .collect(),
                ),
            },
        },
        span: radix_lexer::Span::default(),
    };
    let shift_stmt = |dest: u32, offsets_temp: u32| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(dest))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorShift),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Temp(MirTempId(offsets_temp)),
                ],
                return_ty: tensor_ty,
            },
        },
        span: radix_lexer::Span::default(),
    };
    let edge_stmt = |dest: u32, shifted_temp: u32| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(dest))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TensorEdgePolicy(radix_mir::MirEdgePolicy::Builtin(
                    policy,
                )),
                args: vec![MirOperand::Temp(MirTempId(shifted_temp))],
                return_ty: tensor_ty,
            },
        },
        span: radix_lexer::Span::default(),
    };

    let mut statements = vec![
        construct_offsets(0, offset_a),
        shift_stmt(1, 0),
        edge_stmt(2, 1),
    ];
    let mut temps = vec![
        MirTemp {
            id: MirTempId(0),
            ty: list_ty,
            span: radix_lexer::Span::default(),
        },
        MirTemp {
            id: MirTempId(1),
            ty: tensor_ty,
            span: radix_lexer::Span::default(),
        },
        MirTemp {
            id: MirTempId(2),
            ty: tensor_ty,
            span: radix_lexer::Span::default(),
        },
    ];
    let result_temp = if let Some(offset_b) = offset_b {
        statements.extend([
            construct_offsets(3, offset_b),
            shift_stmt(4, 3),
            edge_stmt(5, 4),
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(6))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorLift(MirLiftOp::Sub),
                        args: vec![
                            MirOperand::Temp(MirTempId(2)),
                            MirOperand::Temp(MirTempId(5)),
                        ],
                        return_ty: tensor_ty,
                    },
                },
                span: radix_lexer::Span::default(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(7))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorLift(MirLiftOp::Mul),
                        args: vec![
                            MirOperand::Temp(MirTempId(6)),
                            MirOperand::Constant(MirConstant::Float(0.5)),
                        ],
                        return_ty: tensor_ty,
                    },
                },
                span: radix_lexer::Span::default(),
            },
        ]);
        temps.extend([
            MirTemp {
                id: MirTempId(3),
                ty: list_ty,
                span: radix_lexer::Span::default(),
            },
            MirTemp {
                id: MirTempId(4),
                ty: tensor_ty,
                span: radix_lexer::Span::default(),
            },
            MirTemp {
                id: MirTempId(5),
                ty: tensor_ty,
                span: radix_lexer::Span::default(),
            },
            MirTemp {
                id: MirTempId(6),
                ty: tensor_ty,
                span: radix_lexer::Span::default(),
            },
            MirTemp {
                id: MirTempId(7),
                ty: tensor_ty,
                span: radix_lexer::Span::default(),
            },
        ]);
        7
    } else {
        2
    };
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(result_temp))),
                ty: tensor_ty,
                span: radix_lexer::Span::default(),
            },
        },
        span: radix_lexer::Span::default(),
    });

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span: radix_lexer::Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::MutRef,
                span: radix_lexer::Span::default(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span: radix_lexer::Span::default(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: true,
                span: radix_lexer::Span::default(),
            },
        ],
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: radix_lexer::Span::default(),
            },
            span: radix_lexer::Span::default(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(radix_mir::MirKernelShaderStage::Compute),
        span: radix_lexer::Span::default(),
    };
    let resource = |binding, role, access, local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32_ty,
        element_count,
        source_local: Some(MirLocalId(local)),
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::ReadWrite,
            1,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (function, signature, types)
}

fn shifted_coord(
    c: usize,
    extent: usize,
    offset: i64,
    policy: radix_mir::MirBuiltinEdgePolicy,
) -> usize {
    match policy {
        radix_mir::MirBuiltinEdgePolicy::Clamp => {
            (c as i64 + offset).clamp(0, (extent as i64) - 1) as usize
        }
        radix_mir::MirBuiltinEdgePolicy::Wrap => {
            (c as i64 + offset).rem_euclid(extent as i64) as usize
        }
        radix_mir::MirBuiltinEdgePolicy::Reflect => unreachable!(),
    }
}

#[test]
fn unspanned_elementwise_widens_operands_before_numbering_lanes() {
    let (function, signature, types) = whole_tensor_shift_diff_fixture(
        ShiftFixtureShape::Runtime(2),
        radix_mir::MirBuiltinEdgePolicy::Clamp,
        &[0, 1],
        None,
    );
    let kernel = LaneKernel {
        name: "wide_unspanned_elementwise",
        function: &function,
        signature: &signature,
        context: &MirValidationContext::new(&types),
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    // 2^35 elements at four per lane give 2^33 grouped positions, with each
    // individual axis still within its 32-bit domain. No buffer is allocated.
    let extents = ["b0", "b1"]
        .into_iter()
        .fold(radix_kir::NamedExtents::new(), |extents, name| {
            extents.with(name, 0, 1 << 16).with(name, 1, 1 << 19)
        });
    for target in [Target::cranelift(), Target::nvptx_sm80()] {
        let program = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        assert_eq!(program.check_index_domain(&extents), Ok(()));
        let stage = &program.stages[0];
        let (workgroup, grid) = stage.launch.eval(&extents).unwrap();
        assert_eq!(workgroup[0] * grid[0], 1 << 33);
        let Some(Stmt::Let {
            value: position, ..
        }) = stage.kernel().unwrap().body.first()
        else {
            panic!("the flattened position must be bound first");
        };
        let wide = |value| expr::convert(value, ScalarType::U64);
        assert_eq!(
            position,
            &expr::add(
                expr::mul(wide(expr::group_x()), wide(expr::group_size_x())),
                wide(expr::thread_x()),
            ),
        );
        if target.kind == radix_kir::TargetKind::Cranelift {
            radix_kir_clif::kir::compile_lane_stage(&program, &target, 0).unwrap();
        } else {
            radix_kir::validate(&program, &target).unwrap();
        }
    }
}

#[test]
fn whole_tensor_shift_view_diff_stencil_runs_static_and_runtime_across_targets() {
    let cases = [
        (
            "static_empty_first_axis_clamp",
            ShiftFixtureShape::Static(&[0, 3]),
            0usize,
            3usize,
            radix_mir::MirBuiltinEdgePolicy::Clamp,
            &[1i64, -1][..],
            None,
        ),
        (
            "static_empty_last_axis_wrap",
            ShiftFixtureShape::Static(&[3, 0]),
            3usize,
            0usize,
            radix_mir::MirBuiltinEdgePolicy::Wrap,
            &[1i64, -1][..],
            None,
        ),
        (
            "runtime_empty_last_axis_wrap",
            ShiftFixtureShape::Runtime(2),
            3usize,
            0usize,
            radix_mir::MirBuiltinEdgePolicy::Wrap,
            &[1i64, -1][..],
            None,
        ),
        (
            "static_aligned_shift_4x4",
            ShiftFixtureShape::Static(&[4, 4]),
            4usize,
            4usize,
            radix_mir::MirBuiltinEdgePolicy::Clamp,
            &[0i64, 1][..],
            None,
        ),
        (
            "static_clamp_diff_3x5",
            ShiftFixtureShape::Static(&[3, 5]),
            3usize,
            5usize,
            radix_mir::MirBuiltinEdgePolicy::Clamp,
            &[0i64, 1][..],
            Some(&[0i64, -1][..]),
        ),
        (
            "runtime_clamp_diff_4x6",
            ShiftFixtureShape::Runtime(2),
            4usize,
            6usize,
            radix_mir::MirBuiltinEdgePolicy::Clamp,
            &[0i64, 1][..],
            Some(&[0i64, -1][..]),
        ),
        (
            "runtime_wrap_past_extent_3x5",
            ShiftFixtureShape::Runtime(2),
            3usize,
            5usize,
            radix_mir::MirBuiltinEdgePolicy::Wrap,
            &[7i64, -11][..],
            None,
        ),
        (
            "static_clamp_past_extent_3x5",
            ShiftFixtureShape::Static(&[3, 5]),
            3usize,
            5usize,
            radix_mir::MirBuiltinEdgePolicy::Clamp,
            &[-9i64, 9][..],
            None,
        ),
        (
            "static_singleton_1x1",
            ShiftFixtureShape::Static(&[1, 1]),
            1usize,
            1usize,
            radix_mir::MirBuiltinEdgePolicy::Wrap,
            &[1i64, -1][..],
            Some(&[-1i64, 1][..]),
        ),
    ];

    for (name, shape_kind, rows, cols, policy, offset_a, offset_b) in cases {
        let (function, signature, types) =
            whole_tensor_shift_diff_fixture(shape_kind, policy, offset_a, offset_b);
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name,
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let input: Vec<f32> = (0..(rows * cols)).map(|k| (k + 1) as f32).collect();
        let input_ref = &input;
        let expected: Vec<f32> = (0..rows)
            .flat_map(|i| {
                (0..cols).map(move |j| {
                    let ai = shifted_coord(i, rows, offset_a[0], policy);
                    let aj = shifted_coord(j, cols, offset_a[1], policy);
                    let va = input_ref[ai * cols + aj];
                    if let Some(ob) = offset_b {
                        let bi = shifted_coord(i, rows, ob[0], policy);
                        let bj = shifted_coord(j, cols, ob[1], policy);
                        let vb = input_ref[bi * cols + bj];
                        (va - vb) * 0.5
                    } else {
                        va
                    }
                })
            })
            .collect();

        for target in [Target::cranelift(), Target::metal()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Relaxed,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("{name} on {:?} lowers: {error}", target.kind));
            radix_kir::validate(&program, &target)
                .unwrap_or_else(|error| panic!("{name} on {:?} validates: {error:?}", target.kind));
            if name == "static_aligned_shift_4x4" {
                let mut loads = Vec::new();
                collect_loads(&program.stages[0].kernel().unwrap().body, &mut loads);
                assert!(
                    !loads.is_empty() && loads.iter().all(|(width, _)| *width == AccessWidth::W1)
                );
            }
            if target.kind == radix_kir::TargetKind::Cranelift {
                for index in 0..program.stages.len() {
                    radix_kir_clif::kir::compile_lane_stage(&program, &target, index)
                        .unwrap_or_else(|error| {
                            panic!("{name} compiles CLIF stage {index}: {error}")
                        });
                }
            }
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&input))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, rows * cols));
            if matches!(shape_kind, ShiftFixtureShape::Runtime(_)) {
                memory = memory
                    .with_extent("b0", 0, rows as u64)
                    .with_extent("b0", 1, cols as u64)
                    .with_extent("b1", 0, rows as u64)
                    .with_extent("b1", 1, cols as u64);
            }
            run(&program, &mut memory)
                .unwrap_or_else(|error| panic!("{name} on {:?} runs: {error}", target.kind));
            assert_eq!(
                memory.buffer("b1").unwrap().f32s(),
                expected,
                "{name} on {:?}",
                target.kind
            );
        }
    }
}

/// Every `Let` binding of a stage body, in statement order.
fn collect_lets<'a>(block: &'a [Stmt], lets: &mut Vec<(VarId, &'a Expr)>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => lets.push((*var, value)),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_lets(then_block, lets);
                collect_lets(else_block, lets);
            }
            _ => {}
        }
    }
}

/// Every input-buffer read of a stage body, in statement order.
fn collect_input_reads<'a>(block: &'a [Stmt], buffer: &str, reads: &mut Vec<&'a Expr>) {
    fn walk<'a>(value: &'a Expr, buffer: &str, reads: &mut Vec<&'a Expr>) {
        if let Expr::Load {
            from: Place::Buffer { param, index },
            ..
        } = value
        {
            if param == buffer {
                reads.push(index);
            }
        }
        for child in value.children() {
            walk(child, buffer, reads);
        }
    }
    for stmt in block {
        match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
                walk(value, buffer, reads);
            }
            Stmt::Store { target, value, .. } => {
                walk(value, buffer, reads);
                walk(target.index(), buffer, reads);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                walk(cond, buffer, reads);
                collect_input_reads(then_block, buffer, reads);
                collect_input_reads(else_block, buffer, reads);
            }
            _ => {}
        }
    }
}

/// The `u32` value of a shift-view index tree at one lane position and one
/// run-time extent: 32-bit wrapping arithmetic at the declared width, the lane
/// position `group_x * group_size_x + thread_x`, and `lets` resolving the
/// stage's bound temporaries.
fn eval_index(expr: &Expr, lets: &[(VarId, &Expr)], position: u32, extent: u32) -> u32 {
    use radix_kir::ir::Constant;
    match expr {
        Expr::Const(Constant::Int { value, .. }) => {
            u32::try_from(i128::from(*value as u32)).expect("index literals are u32")
        }
        Expr::Var(var) => {
            let bound = lets
                .iter()
                .find(|(candidate, _)| candidate == var)
                .map(|(_, value)| *value)
                .unwrap_or_else(|| panic!("unbound index temporary {var:?}"));
            eval_index(bound, lets, position, extent)
        }
        Expr::ExtentOf { .. } => extent,
        Expr::GroupId(_) => position / u32::try_from(LANE_WORKGROUP).unwrap(),
        Expr::GroupSize(_) => u32::try_from(LANE_WORKGROUP).unwrap(),
        Expr::ThreadId(_) => position % u32::try_from(LANE_WORKGROUP).unwrap(),
        Expr::Arith(op, a, b) => {
            let (a, b) = (
                eval_index(a, lets, position, extent),
                eval_index(b, lets, position, extent),
            );
            match op {
                ArithOp::Add => a.wrapping_add(b),
                ArithOp::Sub => a.wrapping_sub(b),
                ArithOp::Mul => a.wrapping_mul(b),
                ArithOp::Div => a.wrapping_div(b.max(1)),
                ArithOp::Rem => a.wrapping_rem(b.max(1)),
                ArithOp::And => u32::from(a != 0 && b != 0),
                other => panic!("unexpected index arithmetic {other:?}"),
            }
        }
        Expr::Compare(op, a, b) => {
            let (a, b) = (
                eval_index(a, lets, position, extent),
                eval_index(b, lets, position, extent),
            );
            let held = match op {
                CompareOp::Eq => a == b,
                CompareOp::Ne => a != b,
                CompareOp::Lt => a < b,
                CompareOp::Le => a <= b,
                CompareOp::Gt => a > b,
                CompareOp::Ge => a >= b,
            };
            u32::from(held)
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            if eval_index(cond, lets, position, extent) != 0 {
                eval_index(then, lets, position, extent)
            } else {
                eval_index(otherwise, lets, position, extent)
            }
        }
        Expr::Convert { value, .. } => eval_index(value, lets, position, extent),
        other => panic!("unexpected expression in a shift-view index: {other:?}"),
    }
}

/// A clamp offset above 2^31-1 on an axis whose run-time extent exceeds
/// 2^31-1 moves to the coordinate the untruncated clamp names: the moved
/// coordinate saturates against the extent, never against the old signed
/// 32-bit offset cap.
#[test]
fn whole_tensor_clamp_offset_above_int32_max_moves_to_the_untruncated_coordinate() {
    let extent = 3_000_000_000_u32;
    let target = Target::cranelift();
    for (name, offset) in [
        ("positive", 2_500_000_000_i64),
        ("negative", -2_500_000_000),
    ] {
        let (function, signature, types) = whole_tensor_shift_diff_fixture(
            ShiftFixtureShape::Runtime(1),
            radix_mir::MirBuiltinEdgePolicy::Clamp,
            &[offset],
            None,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name,
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let program = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &target,
            KernelTier::Relaxed,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{name} lowers: {error}"));
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("{name} validates: {error:?}"));
        let radix_kir::program::StageWork::Kernel(stage) = &program.stages[0].work else {
            panic!("an elementwise program is a kernel");
        };
        let mut lets = Vec::new();
        collect_lets(&stage.body, &mut lets);
        let mut reads = Vec::new();
        collect_input_reads(&stage.body, "b0", &mut reads);
        assert!(
            !reads.is_empty(),
            "{name} reads the shifted view's base parameter"
        );
        eprintln!("{name}: {} reads", reads.len());
        // One read per group lane: copy `k` of four moves thread `p`'s lane
        // `4 * p + k`; sample real lanes (below the extent) in both halves of
        // the 32-bit signed range.
        let lanes = [
            0u32,
            1,
            2,
            3,
            28,
            999_999_996,
            2_147_483_644,
            2_147_483_647,
            2_500_000_000,
            2_500_000_003,
        ];
        for lane_id in lanes {
            let (position, copy) = (lane_id / 4, (lane_id % 4) as usize);
            let moved = eval_index(reads[copy], &lets, position, extent);
            let expected = shifted_coord(
                lane_id as usize,
                extent as usize,
                offset,
                radix_mir::MirBuiltinEdgePolicy::Clamp,
            );
            assert_eq!(
                moved as usize, expected,
                "{name} moves coordinate {lane_id} wrong"
            );
        }
    }
}

#[test]
fn tensor_fma_refuses_bf16_and_lowers_f16_and_f32() {
    let build = |width: NumericWidth| {
        let mut types = TypeTable::new();
        let elem = types.sized_numeric(Primitive::Float, width);
        let n = types.intern_index(IndexExpr::Literal(4));
        let shape = types.intern_index(IndexExpr::Tuple(vec![n]));
        let tensor_ty = MirType::semantic(types.tensor_with_shape(elem, shape));
        let span = radix_lexer::Span::default();
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: tensor_ty,
                    mode: MirParamMode::Ref,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: tensor_ty,
                    mode: MirParamMode::Ref,
                    span,
                },
                MirParam {
                    local: MirLocalId(2),
                    name: None,
                    ty: tensor_ty,
                    mode: MirParamMode::Ref,
                    span,
                },
                MirParam {
                    local: MirLocalId(3),
                    name: None,
                    ty: tensor_ty,
                    mode: MirParamMode::MutRef,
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
                    ty: tensor_ty,
                    mutable: true,
                    span,
                },
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFma),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            ],
                            return_ty: tensor_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(3),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: tensor_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        let resource = |binding, local, access, role| MirKernelResource {
            group: 0,
            binding,
            kind: MirKernelResourceKind::StorageBuffer,
            access,
            role,
            element_ty: MirType::semantic(elem),
            element_count: 4,
            source_local: Some(MirLocalId(local)),
            source_name: Some(format!("b{binding}")),
            reduced_projection: None,
            class_origin: None,
        };
        let signature = MirKernelSignature {
            function: MirFunctionId(0),
            input: resource(
                0,
                0,
                MirKernelResourceAccess::Read,
                MirKernelResourceRole::Input,
            ),
            extra_inputs: vec![
                resource(
                    1,
                    1,
                    MirKernelResourceAccess::Read,
                    MirKernelResourceRole::Input,
                ),
                resource(
                    2,
                    2,
                    MirKernelResourceAccess::Read,
                    MirKernelResourceRole::Input,
                ),
            ],
            output: resource(
                3,
                3,
                MirKernelResourceAccess::Write,
                MirKernelResourceRole::Output,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 4, y: 1, z: 1 },
        };
        (function, signature, types)
    };

    for width in [NumericWidth::BF16] {
        let (function, signature, types) = build(width);
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "tensor_fma_narrow",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let err = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect_err("narrow tensor fma must fail closed rather than double-round");
        assert!(
            matches!(err, crate::LowerError::Unsupported { .. }),
            "expected Unsupported for {width:?}, got {err:?}"
        );
    }

    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let (function, signature, types) = build(NumericWidth::F16);
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "tensor_fma_f16",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let program = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("f16 tensor fma lowers");
        radix_kir::validate::validate(&program, &target).expect("valid f16 fma");
        if target.id == Target::cranelift().id {
            radix_kir_clif::kir::compile_lane_stage(&program, &target, 0).expect("CPU compiles");
        } else {
            radix_kir::validate(&program, &target).expect("GPU KIR validates");
        }
    }

    let (function, signature, types) = build(NumericWidth::F32);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "tensor_fma_f32",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("f32 tensor fma lowers to KIR");
    let a = 1.0_f32 + f32::EPSILON;
    let b = 1.0_f32 - f32::EPSILON;
    let c = -1.0_f32;
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[a, a, a, a]))
        .with_buffer("b1", Buffer::from_f32(&[b, b, b, b]))
        .with_buffer("b2", Buffer::from_f32(&[c, c, c, c]))
        .with_buffer("b3", Buffer::zeroed(ScalarType::F32, 4));
    run(&program, &mut memory).expect("f32 tensor fma runs");
    assert_eq!(memory.buffer("b3").unwrap().f32s(), &[a.mul_add(b, c); 4]);
}

#[test]
fn reduction_tail_partial_chain_starts_at_zero_and_folds_in_order() {
    let mut values = Vec::new();
    let result = reduction_tail_partials(4, |value| {
        let id = VarId(values.len() as u32);
        values.push(value);
        Expr::Var(id)
    });
    let load = |index| expr::load(expr::scratch_at(REDUCTION_TOTAL, expr::lit_u64(index)));
    assert_eq!(
        values,
        vec![
            load(0),
            load(1),
            expr::add(Expr::Var(VarId(0)), Expr::Var(VarId(1))),
            load(2),
            expr::add(Expr::Var(VarId(2)), Expr::Var(VarId(3))),
            load(3),
            expr::add(Expr::Var(VarId(4)), Expr::Var(VarId(5))),
        ]
    );
    assert_eq!(result, Expr::Var(VarId(6)));
}

#[test]
fn strided_copy_materializes_composed_rank_three_view() {
    let (mut function, signature, types) = transpose_tail_fixture_with_shape(false, 2, 12);
    function.blocks[0].statements.truncate(1);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "strided_copy",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m: 2,
        n: 12,
        workgroup_x: 64,
        dispatch_x: 24,
        batched: None,
    });
    // A view whose last addressed element is outside the input must fail closed.
    let mut invalid_lowering = Lowering::new(&kernel, &target, &plan).unwrap();
    let (input, output) = invalid_lowering
        .single_operation(MirCollectionOp::TensorTranspose)
        .unwrap();
    let invalid = radix_mir::MirStridedView::new(vec![24], vec![2], 0).unwrap();
    assert!(
        invalid_lowering
            .copy_strided_view(input, output, &invalid)
            .is_err()
    );

    let mut lowering = Lowering::new(&kernel, &target, &plan).unwrap();
    let (input, output) = lowering
        .single_operation(MirCollectionOp::TensorTranspose)
        .unwrap();
    let view = radix_mir::MirStridedView::resolved_permute(
        vec![2, 3, 4],
        &radix_mir::MirTensorPermute::from_usizes(&[1, 2, 0]).unwrap(),
        0,
    )
    .unwrap()
    .permute(&radix_mir::MirTensorPermute::from_usizes(&[1, 0, 2]).unwrap())
    .unwrap();
    let (body, launch, _) = lowering.copy_strided_view(input, output, &view).unwrap();
    let mut builder =
        radix_kir::build::ProgramBuilder::new("strided_copy", &target, KernelTier::Default);
    builder.stage(
        Kernel {
            signature: lowering.projection.params.clone(),
            domain: KernelDomain::Cooperative,
            name: "strided_copy".into(),
            params: lowering.projection.params.clone(),
            shared: vec![],
            private: vec![],
            body,
            assumptions: vec![],
        },
        launch,
    );
    let program = builder.build();
    radix_kir::validate(&program, &target).unwrap();
    let input: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let expected: Vec<f32> = (0..4)
        .flat_map(|x| (0..3).flat_map(move |y| (0..2).map(move |z| (z * 12 + y * 4 + x) as f32)))
        .collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 24));
    let result = run(&program, &mut memory).unwrap();
    assert!(result.fault.is_none(), "{:?}", result.fault);
    assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
}

#[test]
fn scalar_batched_transpose_preserves_each_matrix() {
    let (mut function, signature, mut types) = transpose_tail_fixture_with_shape(false, 2, 12);
    function.blocks[0].statements.truncate(1);
    let scalar = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let b = types.intern_index(IndexExpr::Literal(4));
    let m = types.intern_index(IndexExpr::Literal(2));
    let n = types.intern_index(IndexExpr::Literal(3));
    let input_shape = types.intern_index(IndexExpr::Tuple(vec![b, m, n]));
    let output_shape = types.intern_index(IndexExpr::Tuple(vec![b, n, m]));
    let input_ty = MirType::semantic(types.tensor_with_shape(scalar, input_shape));
    let output_ty = MirType::semantic(types.tensor_with_shape(scalar, output_shape));
    function.params[0].ty = input_ty;
    function.locals[0].ty = input_ty;
    function.params[1].ty = output_ty;
    function.locals[1].ty = output_ty;
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind {
        call.return_ty = output_ty;
    }
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "batched_transpose",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m: 2,
        n: 3,
        workgroup_x: 64,
        dispatch_x: 24,
        batched: Some(4),
    });
    let target = Target::cranelift();
    let program = lower_tensor_kernel(
        &kernel,
        &plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    let input: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let expected: Vec<f32> = (0..4)
        .flat_map(|batch| {
            (0..3).flat_map(move |col| (0..2).map(move |row| (batch * 6 + row * 3 + col) as f32))
        })
        .collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 24));
    let result = run(&program, &mut memory).unwrap();
    assert!(result.fault.is_none(), "{:?}", result.fault);
    assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
}

#[test]
fn tiled_batched_transpose_puts_each_head_on_grid_z() {
    // 33 * 105 elements so the signature's element count matches the batched
    // plan total (3 * 33 * 35); the parameter types carry the rank-three shape.
    let (mut function, signature, mut types) = transpose_tail_fixture_with_shape(false, 33, 105);
    function.blocks[0].statements.truncate(1);
    let scalar = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let b = types.intern_index(IndexExpr::Literal(3));
    let m = types.intern_index(IndexExpr::Literal(33));
    let n = types.intern_index(IndexExpr::Literal(35));
    let input_shape = types.intern_index(IndexExpr::Tuple(vec![b, m, n]));
    let output_shape = types.intern_index(IndexExpr::Tuple(vec![b, n, m]));
    let input_ty = MirType::semantic(types.tensor_with_shape(scalar, input_shape));
    let output_ty = MirType::semantic(types.tensor_with_shape(scalar, output_shape));
    function.params[0].ty = input_ty;
    function.locals[0].ty = input_ty;
    function.params[1].ty = output_ty;
    function.locals[1].ty = output_ty;
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind {
        call.return_ty = output_ty;
    }
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "batched_tiled_transpose",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m: 33,
        n: 35,
        workgroup_x: 64,
        dispatch_x: 33 * 35 * 3,
        batched: Some(3),
    });
    let target = Target::metal();
    let program = lower_tensor_kernel(
        &kernel,
        &plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    // The literal 32×8 workgroup per tile: tile columns on grid x, tile rows on
    // grid y, and one batch head per grid-z workgroup.
    assert_eq!(
        program.stages[0].launch.workgroup,
        [Size::lit(32), Size::lit(8), Size::lit(1)]
    );
    assert_eq!(
        program.stages[0].launch.grid,
        [Size::lit(2), Size::lit(2), Size::lit(3)]
    );
    let input: Vec<f32> = (0..3 * 33 * 35).map(|x| x as f32).collect();
    let expected: Vec<f32> = (0..3)
        .flat_map(|batch| {
            (0..35).flat_map(move |col| {
                (0..33).map(move |row| (batch * 33 * 35 + row * 35 + col) as f32)
            })
        })
        .collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 3 * 33 * 35));
    let result = run(&program, &mut memory).unwrap();
    assert!(result.fault.is_none(), "{:?}", result.fault);
    assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
}

#[path = "tensor_scalar_sqrt_test.rs"]
mod scalar_sqrt_tests;

#[test]
fn transpose_tail_rejects_an_extent_above_u32_before_emission() {
    let m = u64::from(u32::MAX) + 1;
    let (function, signature, types) = transpose_tail_fixture_with_shape(false, m, 1);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "large_transpose_tail",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let plan = CollectionKernelPlan::Transpose(crate::kernel_plan::TransposePlan {
        m,
        n: 1,
        workgroup_x: 64,
        dispatch_x: m,
        batched: None,
    });
    let error = lower_tensor_kernel(
        &kernel,
        &plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect_err("an extent outside u32 must be refused");
    assert!(
        matches!(error, crate::LowerError::Unsupported { class: crate::RefusalClass::Impossible, ref form } if form == "a transpose extent above 2^32"),
        "{error:?}"
    );
    // The refusal must not allocate the lane-position binding first.
    let target = Target::cranelift();
    let mut lowering = Lowering::new(&kernel, &target, &plan).unwrap();
    let next = lowering.state.next_var;
    let statements = lowering.state.stmts.len();
    let error = lowering.transpose_tail(m, 1, None).unwrap_err();
    assert!(
        matches!(error, crate::LowerError::Unsupported { class: crate::RefusalClass::Impossible, ref form } if form == "a transpose extent above 2^32")
    );
    assert_eq!(lowering.state.next_var, next);
    assert_eq!(lowering.state.stmts.len(), statements);
}

#[path = "tensor_transaction_test.rs"]
mod transaction_tests;

#[path = "tensor_span_read_test.rs"]
mod tensor_span_read_test;
#[path = "tensor_span_test.rs"]
mod tensor_span_test;

fn tensor_expand_elementwise_fixture(
    x_dims: &[u64],
    means_dims: &[u64],
    out_dims: &[u64],
    elem_primitive: Primitive,
    elem_width: NumericWidth,
    writable_source: bool,
    return_output: bool,
) -> (MirFunction, MirKernelSignature, TypeTable) {
    let mut types = TypeTable::new();
    let elem_id = types.sized_numeric(elem_primitive, elem_width);
    let void_id = types.primitive(Primitive::Void);
    let make_tensor = |types: &mut TypeTable, dims: &[u64]| {
        let index_dims = dims
            .iter()
            .map(|d| types.intern_index(IndexExpr::Literal(*d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(index_dims));
        MirType::semantic(types.tensor_with_shape(elem_id, shape))
    };
    let x_ty = make_tensor(&mut types, x_dims);
    let means_ty = make_tensor(&mut types, means_dims);
    let out_ty = make_tensor(&mut types, out_dims);
    let elem_ty = MirType::semantic(elem_id);
    let void_ty = MirType::semantic(void_id);
    let span = radix_lexer::Span::default();

    let x_count: u64 = x_dims.iter().product();
    let means_count: u64 = means_dims.iter().product();
    let out_count: u64 = out_dims.iter().product();

    let mut params = vec![MirParam {
        local: MirLocalId(0),
        name: None,
        ty: x_ty,
        mode: MirParamMode::Owned,
        span,
    }];
    if !writable_source {
        params.push(MirParam {
            local: MirLocalId(1),
            name: None,
            ty: means_ty,
            mode: MirParamMode::Owned,
            span,
        });
    }
    let out_local = if writable_source {
        MirLocalId(0)
    } else {
        MirLocalId(2)
    };
    if !return_output {
        params.push(MirParam {
            local: out_local,
            name: None,
            ty: out_ty,
            mode: MirParamMode::MutRef,
            span,
        });
    }

    let mut locals = vec![MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: x_ty,
        mutable: writable_source,
        span,
    }];
    if !writable_source {
        locals.push(MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: means_ty,
            mutable: false,
            span,
        });
        locals.push(MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: out_ty,
            mutable: !return_output,
            span,
        });
    }

    let source_local = if writable_source {
        MirLocalId(0)
    } else {
        MirLocalId(1)
    };
    let statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorExpand),
                    args: vec![
                        MirOperand::Place(MirPlace::local(source_local)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(out_local)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSub),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Temp(MirTempId(0)),
                    ],
                    return_ty: out_ty,
                },
            },
            span,
        },
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: x_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(
                    return_output.then_some(MirOperand::Place(MirPlace::local(out_local))),
                ),
                span,
            },
            span,
        }],
        return_ty: if return_output { out_ty } else { void_ty },
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, count, source_local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: elem_ty,
        element_count: count,
        source_local,
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    let signature = if writable_source {
        MirKernelSignature {
            function: MirFunctionId(0),
            input: resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::ReadWrite,
                x_count,
                Some(MirLocalId(0)),
            ),
            extra_inputs: Vec::new(),
            output: resource(
                0,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::ReadWrite,
                out_count,
                Some(MirLocalId(0)),
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: out_count.div_ceil(4),
                y: 1,
                z: 1,
            },
        }
    } else {
        MirKernelSignature {
            function: MirFunctionId(0),
            input: resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                x_count,
                Some(MirLocalId(0)),
            ),
            extra_inputs: vec![resource(
                1,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                means_count,
                Some(MirLocalId(1)),
            )],
            output: resource(
                2,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::ReadWrite,
                out_count,
                if return_output {
                    None
                } else {
                    Some(MirLocalId(2))
                },
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: out_count.div_ceil(4),
                y: 1,
                z: 1,
            },
        }
    };
    (function, signature, types)
}

#[test]
fn tensor_expand_elementwise_projects_rows_cols_singleton_and_never_uses_wide_reads() {
    let cases = [
        (
            "row_center_2x3",
            &[2_u64, 3][..],
            &[2_u64, 1][..],
            &[3.0_f32, 8.0][..],
            vec![-2.0_f32, 2.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            "transposed_col_center_2x3",
            &[2_u64, 3][..],
            &[1_u64, 3][..],
            &[1.0_f32, 5.0, 3.0][..],
            vec![0.0_f32, 0.0, 0.0, 7.0, 3.0, 5.0],
        ),
        (
            "singleton_center_2x3",
            &[2_u64, 3][..],
            &[1_u64, 1][..],
            &[3.0_f32][..],
            vec![-2.0_f32, 2.0, 0.0, 5.0, 5.0, 5.0],
        ),
        (
            "divisible_by_four_row_center_2x4",
            &[2_u64, 4][..],
            &[2_u64, 1][..],
            &[3.0_f32, 8.0][..],
            vec![-2.0_f32, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
    ];

    for (name, x_dims, means_dims, means_vals, expected) in cases {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            x_dims,
            means_dims,
            x_dims,
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name,
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let total = x_dims.iter().product::<u64>() as usize;
        let mut x_vals = vec![1.0_f32, 5.0, 3.0];
        if total == 8 {
            x_vals.push(3.0);
        }
        x_vals.extend(vec![8.0_f32; total - x_vals.len()]);

        for target in [Target::cranelift(), Target::metal()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("{name} on {:?} lowers: {error}", target.kind));
            radix_kir::validate(&program, &target)
                .unwrap_or_else(|error| panic!("{name} on {:?} validates: {error:?}", target.kind));
            assert_eq!(program.stages.len(), 1);
            assert!(program.scratch.is_empty());
            let stage_kernel = program.stages[0].kernel().unwrap();
            assert!(stage_kernel.shared.is_empty());
            let mut b1_reads = Vec::new();
            collect_input_reads(&stage_kernel.body, "b1", &mut b1_reads);
            assert!(!b1_reads.is_empty());
            let mut all_loads = Vec::new();
            collect_loads(&stage_kernel.body, &mut all_loads);
            // Expanded source reads (`b1`) are scalar W1 only; `b0` may use W4 on aligned [2,4].
            assert!(all_loads.iter().any(|(w, _)| *w == AccessWidth::W1));
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&x_vals))
                .with_buffer("b1", Buffer::from_f32(means_vals))
                .with_buffer("b2", Buffer::zeroed(ScalarType::F32, total));
            run(&program, &mut memory)
                .unwrap_or_else(|error| panic!("{name} on {:?} runs: {error}", target.kind));
            assert_eq!(
                memory.buffer("b2").unwrap().f32s(),
                expected,
                "{name} on {:?}",
                target.kind
            );
        }
    }
}

#[test]
fn tensor_expand_live_skips_unread_computed_witness_producer() {
    let (mut function, signature, types) = tensor_expand_elementwise_fixture(
        &[2, 3],
        &[2, 1],
        &[2, 3],
        Primitive::Float,
        NumericWidth::F32,
        false,
        false,
    );
    let span = radix_lexer::Span::default();
    let x_ty = function.params[0].ty;
    function.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: x_ty,
        mutable: false,
        span,
    });
    // Statement 0 computes an unread witness tensor `w = x + x`; statement 1 expands `means`
    // using `w` as the witness, and statement 2 writes `out = expanded`.
    function.blocks[0].statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorExpand),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        },
    ];
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "unread_witness",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("unread witness lowers cleanly");
    let mut b0_reads = Vec::new();
    collect_input_reads(
        &program.stages[0].kernel().unwrap().body,
        "b0",
        &mut b0_reads,
    );
    assert!(
        b0_reads.is_empty(),
        "shape-witness producer must not become live: {b0_reads:?}"
    );
}

#[test]
fn tensor_expand_refuses_non_f32_writable_non_parameter_mismatched_and_non_elementwise() {
    // Non-f32 source
    {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Int,
            NumericWidth::I32,
            false,
            false,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "i32_expand",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert!(
            lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );
    }
    // Writable source conflict
    {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 3],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            true,
            false,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "writable_expand",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert!(
            lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );
    }
    // Equal-count shape mismatch between expansion result ([2, 3]) and output ([3, 2])
    {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[3, 2],
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "shape_mismatch_expand",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert!(
            lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );
    }
    // Non-mutable-output (return buffer)
    {
        let (function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            false,
            true,
        );
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "return_buffer_expand",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert!(
            lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );
    }
    // Non-parameter (computed local) source
    {
        let (mut function, signature, types) = tensor_expand_elementwise_fixture(
            &[2, 3],
            &[2, 1],
            &[2, 3],
            Primitive::Float,
            NumericWidth::F32,
            false,
            false,
        );
        let span = radix_lexer::Span::default();
        let means_ty = function.params[1].ty;
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: means_ty,
            mutable: false,
            span,
        });
        function.blocks[0].statements.insert(
            0,
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(3))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorNeg),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: means_ty,
                    },
                },
                span,
            },
        );
        if let MirStatementKind::RuntimeCall { call, .. } =
            &mut function.blocks[0].statements[1].kind
        {
            call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(3)));
        }
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "non_param_expand",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert!(
            lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded,
            )
            .is_err()
        );
    }
}
