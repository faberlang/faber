//! Pure Rust MIR/ABI unit tests for proven returned-tensor static `TensorExpand` kernels.

use crate::abi::{
    MirKernelDispatchSize, MirKernelReflection, MirKernelResourceAccess, MirKernelResourceRole,
    MirKernelSignature,
};
use crate::{
    MirBlock, MirBlockId, MirCollectionOp, MirDeviceViewLayout, MirFunction, MirFunctionId,
    MirIntrinsic, MirLayoutKind, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirRuntimeCall, MirScalarLayout, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind,
};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

fn tensor_ty(types: &mut TypeTable, elem_id: TypeId, dims: &[u64]) -> MirType {
    let dim_ids = dims
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.tensor_with_shape(elem_id, shape))
}

fn device_validation(types: &TypeTable) -> MirValidationContext<'_> {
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
        let mut handle =
            MirDeviceViewLayout::device_handle_row_major(MirScalarLayout::F32, view.rank);
        handle.element = view.element;
        validation
            .layouts
            .set_type_layout(ty, MirLayoutKind::DeviceView(handle));
    }
    validation
}

fn expanded_center_function(
    types: &mut TypeTable,
    elem_primitive: Primitive,
    elem_width: NumericWidth,
    x_dims: &[u64],
    means_dims: &[u64],
    use_shape_call: bool,
) -> (MirFunction, MirType, MirType, MirType, MirType) {
    let elem_id = types.sized_numeric(elem_primitive, elem_width);
    let u32_id = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let shape_list_ty = MirType::semantic(types.array(u32_id));
    let x_ty = tensor_ty(types, elem_id, x_dims);
    let means_ty = tensor_ty(types, elem_id, means_dims);
    let elem_ty = MirType::semantic(elem_id);
    let span = Span::default();

    let mut statements = Vec::new();
    let witness_operand = if use_shape_call {
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorShape),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: shape_list_ty,
                },
            },
            span,
        });
        MirOperand::Temp(MirTempId(0))
    } else {
        MirOperand::Place(MirPlace::local(MirLocalId(0)))
    };

    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorExpand),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    witness_operand,
                ],
                return_ty: x_ty,
            },
        },
        span,
    });
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSub),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Temp(MirTempId(1)),
                ],
                return_ty: x_ty,
            },
        },
        span,
    });

    let function = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(21)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: x_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: means_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: x_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: means_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: x_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: shape_list_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: x_ty,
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
        return_ty: x_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    (function, x_ty, means_ty, elem_ty, shape_list_ty)
}

#[test]
fn expanded_return_synthesizes_true_input_buffer_counts() {
    for use_shape_call in [true, false] {
        let mut types = TypeTable::new();
        let (function, _x_ty, _means_ty, elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            use_shape_call,
        );
        let validation = device_validation(&types);

        let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect("proven expanded return kernel synthesizes ABI");
        assert_eq!(signature.input.binding, 0);
        assert_eq!(signature.input.element_ty, elem_ty);
        assert_eq!(signature.input.element_count, 6);
        assert_eq!(signature.input.access, MirKernelResourceAccess::Read);
        assert_eq!(signature.extra_inputs.len(), 1);
        assert_eq!(signature.extra_inputs[0].binding, 1);
        assert_eq!(signature.extra_inputs[0].element_ty, elem_ty);
        // Critical: 2-cell input MUST keep element_count = 2, never relabeled to 6!
        assert_eq!(signature.extra_inputs[0].element_count, 2);
        assert_eq!(
            signature.extra_inputs[0].access,
            MirKernelResourceAccess::Read
        );
        assert_eq!(signature.output.binding, 2);
        assert_eq!(signature.output.role, MirKernelResourceRole::Output);
        assert_eq!(signature.output.access, MirKernelResourceAccess::Write);
        assert_eq!(signature.output.source_local, None);
        assert_eq!(signature.output.element_ty, elem_ty);
        assert_eq!(signature.output.element_count, 6);
        assert_eq!(
            signature.dispatch_size,
            MirKernelDispatchSize { x: 6, y: 1, z: 1 }
        );

        let reflection = MirKernelReflection::from_signature("center", &signature, &validation)
            .expect("reflection succeeds");
        assert_eq!(reflection.resources.len(), 3);
        assert_eq!(reflection.resources[0].element_count, 6);
        assert_eq!(reflection.resources[0].buffer_byte_len, 24);
        assert_eq!(reflection.resources[1].element_count, 2);
        assert_eq!(reflection.resources[1].buffer_byte_len, 8);
        assert_eq!(reflection.resources[2].element_count, 6);
        assert_eq!(reflection.resources[2].buffer_byte_len, 24);
    }
}

#[test]
fn single_input_expanded_return_requires_verified_witness() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let src_ty = tensor_ty(&mut types, f32_id, &[1, 1]);
    let out_ty = tensor_ty(&mut types, f32_id, &[2, 3]);
    let span = Span::default();

    // Positive single-input case with explicit static witness local.
    let expanded = MirFunction {
        id: MirFunctionId(2),
        source: Some(DefId(22)),
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: src_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: src_ty,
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
            MirLocal {
                id: MirLocalId(2),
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
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorExpand),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: out_ty,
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
        return_ty: out_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let validation = device_validation(&types);
    let signature = MirKernelSignature::storage_buffer_kernel(&expanded, &validation)
        .expect("single-input proven expansion synthesizes ABI");
    assert_eq!(signature.input.element_count, 1);
    assert_eq!(signature.output.element_count, 6);

    // Negative single-input case without TensorExpand witness must fail closed.
    let mut unexpanded = expanded;
    unexpanded.blocks[0].statements = vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorNeg),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: out_ty,
            },
        },
        span,
    }];
    let error = MirKernelSignature::storage_buffer_kernel(&unexpanded, &validation)
        .expect_err("single-input unequal return without witness must refuse");
    assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
}

#[test]
fn expanded_return_preserves_element_mismatch_on_unproven_and_mixed_cases() {
    // 1. Ordinary unequal-shape TensorSub without TensorExpand
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.blocks[0].statements = vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSub),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: x_ty,
                },
            },
            span: Span::default(),
        }];
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("unexpanded unequal subtraction must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 2. Incompatible expansion witness ([2, 2] -> [2, 3])
    {
        let mut types = TypeTable::new();
        let (function, _x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 2],
            true,
        );
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("incompatible expansion witness must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 3. Mixed direct + expanded read of smaller input `means`
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        let span = Span::default();
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: means_ty,
            mutable: false,
            span,
        });
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(3)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    ty: means_ty,
                    span,
                },
            },
            span,
        });
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSub),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        });
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("mixed direct + expanded read must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 4. Non-f32 unequal shapes even with TensorExpand
    {
        let mut types = TypeTable::new();
        let (function, _x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Int,
            NumericWidth::I32,
            &[2, 3],
            &[2, 1],
            true,
        );
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("non-f32 expanded return must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 5. MutRef parameter alongside unequal return
    {
        let mut types = TypeTable::new();
        let (mut function, _x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.params[1].mode = MirParamMode::MutRef;
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("MutRef param in expanded return must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 6. Unused unequal-count parameter
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.blocks[0].statements.clear();
        function.blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))));
        function.return_ty = x_ty;
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("unused unequal-count parameter must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 7. Multi-block function
    {
        let mut types = TypeTable::new();
        let (mut function, _x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        let second_block = MirBlock {
            id: MirBlockId(1),
            statements: Vec::new(),
            terminator: function.blocks[0].terminator.clone(),
            span: Span::default(),
        };
        function.blocks[0].terminator.kind = MirTerminatorKind::Goto(MirBlockId(1));
        function.blocks.push(second_block);
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("multi-block expanded return must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 8. Dead unexpanded TensorSub(x, means) still fails closed
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            true,
        );
        let span = Span::default();
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: x_ty,
            mutable: false,
            span,
        });
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSub),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        });
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("dead unexpanded subtraction of smaller input must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 9. Dead TensorSum / TensorMatMul still fail closed
    for op in [MirCollectionOp::Sum, MirCollectionOp::TensorMatMul] {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            true,
        );
        let span = Span::default();
        let dead_ty = if op == MirCollectionOp::Sum {
            elem_ty
        } else {
            x_ty
        };
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: dead_ty,
            mutable: false,
            span,
        });
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    return_ty: dead_ty,
                },
            },
            span,
        });
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("dead non-elementwise op must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 10. Aliasing `let t = means; TensorFill(t, 0.0)` must fail closed
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, means_ty, elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            true,
        );
        let span = Span::default();
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: means_ty,
            mutable: false,
            span,
        });
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(3)),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                    ty: means_ty,
                    span,
                },
            },
            span,
        });
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFill),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        MirOperand::Constant(crate::MirConstant::Float(0.0)),
                    ],
                    return_ty: x_ty,
                },
            },
            span,
        });
        let _ = elem_ty;
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("aliased TensorFill receiver from smaller input must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }
}

#[test]
fn expanded_return_admits_static_shape_construct_and_repeated_local_reads() {
    let mut types = TypeTable::new();
    let elem_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_id = types.primitive(Primitive::Int);
    let shape_list_ty = MirType::semantic(types.array(i64_id));
    let x_ty = tensor_ty(&mut types, elem_id, &[2, 3]);
    let means_ty = tensor_ty(&mut types, elem_id, &[2, 1]);
    let span = Span::default();

    let function = MirFunction {
        id: MirFunctionId(3),
        source: Some(DefId(23)),
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: x_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: means_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: x_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: means_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: x_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: shape_list_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: x_ty,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: x_ty,
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: x_ty,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: crate::MirAggregate {
                            kind: crate::MirAggregateKind::Array,
                            ty: shape_list_ty,
                            fields: crate::MirAggregateFields::Ordered(vec![
                                crate::MirAggregateItem::Operand(MirOperand::Constant(
                                    crate::MirConstant::Int(2),
                                )),
                                crate::MirAggregateItem::Operand(MirOperand::Constant(
                                    crate::MirConstant::Int(3),
                                )),
                            ]),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorExpand),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                MirOperand::Temp(MirTempId(0)),
                            ],
                            return_ty: x_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                            ty: x_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSub),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            ],
                            return_ty: x_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                            args: vec![
                                MirOperand::Temp(MirTempId(2)),
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            ],
                            return_ty: x_ty,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(3)))),
                span,
            },
            span,
        }],
        return_ty: x_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let validation = device_validation(&types);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("static shape construct and repeated local reads synthesize ABI");
    assert_eq!(signature.input.element_count, 6);
    assert_eq!(signature.extra_inputs[0].element_count, 2);
    assert_eq!(signature.output.element_count, 6);
}

fn assign_operand_stmt(
    local: MirLocalId,
    value_id: u32,
    operand: MirOperand,
    ty: MirType,
) -> MirStatement {
    let span = Span::default();
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(local),
            value: MirValue {
                id: MirValueId(value_id),
                kind: MirValueKind::Operand(operand),
                ty,
                span,
            },
        },
        span,
    }
}

fn tensor_op_stmt(
    destination: MirPlace,
    op: MirCollectionOp,
    args: Vec<MirOperand>,
    return_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty,
            },
        },
        span: Span::default(),
    }
}

#[test]
fn expanded_return_rejects_overwritten_expansion() {
    // Variant 1: `repeated <- x - means.expanded([2, 3]); repeated <- x + x; return repeated`
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.locals[2].mutable = true;
        function.blocks[0].statements.push(tensor_op_stmt(
            MirPlace::local(MirLocalId(2)),
            MirCollectionOp::TensorAdd,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
            ],
            x_ty,
        ));
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("overwritten expanded binding must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // Direct expansion overwritten: `repeated <- means.expanded([2, 3]); repeated <- x + x; return repeated`
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.locals[2].mutable = true;
        function.blocks[0].statements = vec![
            tensor_op_stmt(
                MirPlace::local(MirLocalId(2)),
                MirCollectionOp::TensorExpand,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                ],
                x_ty,
            ),
            tensor_op_stmt(
                MirPlace::local(MirLocalId(2)),
                MirCollectionOp::TensorAdd,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                ],
                x_ty,
            ),
        ];
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("overwritten direct TensorExpand destination must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // Variant 2: `repeated <- x - means.expanded([2, 3]); repeated <- x + x; return x + x`
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.locals[2].mutable = true;
        function.blocks[0].statements.push(tensor_op_stmt(
            MirPlace::local(MirLocalId(2)),
            MirCollectionOp::TensorAdd,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
            ],
            x_ty,
        ));
        function.blocks[0].statements.push(tensor_op_stmt(
            MirPlace::temp(MirTempId(0)),
            MirCollectionOp::TensorAdd,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
            ],
            x_ty,
        ));
        function.temps[0].ty = x_ty;
        function.blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("dead expansion before unrelated return must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }
}

#[test]
fn expanded_return_admits_self_read_update_retaining_dependency() {
    let mut types = TypeTable::new();
    let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
        &mut types,
        Primitive::Float,
        NumericWidth::F32,
        &[2, 3],
        &[2, 1],
        false,
    );
    function.locals[2].mutable = true;
    function.blocks[0].statements.push(tensor_op_stmt(
        MirPlace::local(MirLocalId(2)),
        MirCollectionOp::TensorAdd,
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
        ],
        x_ty,
    ));

    let validation = device_validation(&types);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("self-read update retains expansion dependency");
    assert_eq!(signature.input.element_count, 6);
    assert_eq!(signature.extra_inputs.len(), 1);
    assert_eq!(signature.extra_inputs[0].element_count, 2);
    assert_eq!(signature.output.element_count, 6);
}

#[test]
fn expanded_return_rejects_multiple_unequal_inputs_when_only_one_is_live() {
    let span = Span::default();
    let build = |overwrite_same_local: bool| {
        let mut types = TypeTable::new();
        let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let x_ty = tensor_ty(&mut types, f32_id, &[2, 3]);
        let means_ty = tensor_ty(&mut types, f32_id, &[2, 1]);
        let scales_ty = tensor_ty(&mut types, f32_id, &[1, 3]);
        let second_dest = if overwrite_same_local {
            MirLocalId(3)
        } else {
            MirLocalId(4)
        };
        let function = MirFunction {
            id: MirFunctionId(10),
            source: Some(DefId(30)),
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: x_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: means_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(2),
                    name: None,
                    ty: scales_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: x_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: means_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: scales_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(3),
                    name: None,
                    ty: x_ty,
                    mutable: overwrite_same_local,
                    span,
                },
                MirLocal {
                    id: MirLocalId(4),
                    name: None,
                    ty: x_ty,
                    mutable: false,
                    span,
                },
            ],
            temps: vec![
                MirTemp {
                    id: MirTempId(0),
                    ty: x_ty,
                    span,
                },
                MirTemp {
                    id: MirTempId(1),
                    ty: x_ty,
                    span,
                },
            ],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    tensor_op_stmt(
                        MirPlace::temp(MirTempId(0)),
                        MirCollectionOp::TensorExpand,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ],
                        x_ty,
                    ),
                    tensor_op_stmt(
                        MirPlace::local(MirLocalId(3)),
                        MirCollectionOp::TensorSub,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Temp(MirTempId(0)),
                        ],
                        x_ty,
                    ),
                    tensor_op_stmt(
                        MirPlace::temp(MirTempId(1)),
                        MirCollectionOp::TensorExpand,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ],
                        x_ty,
                    ),
                    tensor_op_stmt(
                        MirPlace::local(second_dest),
                        MirCollectionOp::TensorAdd,
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Temp(MirTempId(1)),
                        ],
                        x_ty,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        second_dest,
                    )))),
                    span,
                },
                span,
            }],
            return_ty: x_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        };
        (types, function)
    };

    for overwrite_same_local in [true, false] {
        let (types, function) = build(overwrite_same_local);
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("kernel with one live and one dead unequal input must refuse");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }
}

#[test]
fn expanded_return_tracks_value_ids_and_validates_dead_statements() {
    let span = Span::default();

    // 1. Live `MirOperand::Value(id)` remains live even after the slot is overwritten.
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.locals[2].mutable = true;
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: x_ty,
            mutable: false,
            span,
        });
        function.blocks[0].statements = vec![
            tensor_op_stmt(
                MirPlace::temp(MirTempId(1)),
                MirCollectionOp::TensorExpand,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                ],
                x_ty,
            ),
            assign_operand_stmt(MirLocalId(2), 10, MirOperand::Temp(MirTempId(1)), x_ty),
            assign_operand_stmt(
                MirLocalId(2),
                11,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                x_ty,
            ),
            assign_operand_stmt(MirLocalId(3), 12, MirOperand::Value(MirValueId(10)), x_ty),
        ];
        function.blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))));
        let validation = device_validation(&types);
        let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect("live ValueId must trace back to TensorExpand even if slot is overwritten");
        assert_eq!(signature.input.element_count, 6);
        assert_eq!(signature.extra_inputs[0].element_count, 2);
        assert_eq!(signature.output.element_count, 6);
    }

    // 2. Overwritten `Assign` where only the overwriting `ValueId` is returned must refuse.
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.locals[2].mutable = true;
        function.blocks[0].statements = vec![
            tensor_op_stmt(
                MirPlace::temp(MirTempId(1)),
                MirCollectionOp::TensorExpand,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                ],
                x_ty,
            ),
            assign_operand_stmt(MirLocalId(2), 10, MirOperand::Temp(MirTempId(1)), x_ty),
            assign_operand_stmt(
                MirLocalId(2),
                11,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                x_ty,
            ),
        ];
        function.blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Value(MirValueId(11))));
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("returning overwriting ValueId must not credit dead expansion");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 3. Consuming both `live_slots` and `live_values` on the overwriting statement keeps prior dead.
    {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            &[2, 3],
            &[2, 1],
            false,
        );
        function.locals[2].mutable = true;
        function.locals.push(MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: x_ty,
            mutable: false,
            span,
        });
        function.blocks[0].statements = vec![
            tensor_op_stmt(
                MirPlace::temp(MirTempId(1)),
                MirCollectionOp::TensorExpand,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                ],
                x_ty,
            ),
            assign_operand_stmt(MirLocalId(2), 10, MirOperand::Temp(MirTempId(1)), x_ty),
            assign_operand_stmt(
                MirLocalId(2),
                11,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                x_ty,
            ),
            tensor_op_stmt(
                MirPlace::local(MirLocalId(3)),
                MirCollectionOp::TensorAdd,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Value(MirValueId(11)),
                ],
                x_ty,
            ),
        ];
        function.blocks[0].terminator.kind =
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))));
        let validation = device_validation(&types);
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("overwritten slot + ValueId must not credit earlier dead expansion");
        assert_eq!(error.issue, "mir_kernel_io_element_mismatch");
    }

    // 4. Dead overwritten statements still fail closed on unexpanded reads and disallowed ops.
    for (x_dims, op, args) in [
        (
            &[2, 3][..],
            MirCollectionOp::TensorSub,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
        ),
        (
            &[2, 2][..],
            MirCollectionOp::TensorMatMul,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
            ],
        ),
    ] {
        let mut types = TypeTable::new();
        let (mut function, x_ty, _means_ty, _elem_ty, _) = expanded_center_function(
            &mut types,
            Primitive::Float,
            NumericWidth::F32,
            x_dims,
            &[2, 1],
            false,
        );
        function.locals[2].mutable = true;
        let dead = tensor_op_stmt(MirPlace::local(MirLocalId(2)), op, args, x_ty);
        let mut statements = vec![dead];
        statements.extend(function.blocks[0].statements.clone());
        function.blocks[0].statements = statements;
        let validation = device_validation(&types);
        assert!(
            !super::is_proven_expanded_return_kernel(&function, &validation),
            "dead overwritten invalid statement must fail expanded-return proof"
        );
        let error = MirKernelSignature::storage_buffer_kernel(&function, &validation)
            .expect_err("dead overwritten invalid statement must still fail closed");
        assert_eq!(
            error.issue, "mir_kernel_io_element_mismatch",
            "unexpected ABI error: {error:?}"
        );
    }
}
