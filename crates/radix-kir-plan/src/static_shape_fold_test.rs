use super::*;
use crate::device_program_plans::kernel_plan_for_function;
use crate::kernel_plan::CollectionKernelPlan;
use radix_lexer::Span;
use radix_mir::abi::MirKernelSignature;
use radix_mir::layout::{MirDeviceViewLayout, MirLayoutKind, MirScalarLayout};
use radix_mir::validate::ValidatedMir;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand,
    MirParam, MirParamMode, MirPlace, MirPlaceBase, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_types::{IndexExpr, IndexVar, NumericWidth, Primitive, Type, TypeTable};

/// A validation context whose given tensor types carry device-handle layouts
/// (the kernel ABI's `require_kernel_device_view` gate).
fn device_validation<'a>(types: &'a TypeTable, tensors: &[MirType]) -> MirValidationContext<'a> {
    let mut validation = MirValidationContext::new(types);
    for ty in tensors {
        let Type::Tensor(element, shape) = types.get(ty.semantic_id()) else {
            continue;
        };
        let scalar = match types.get(*element) {
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => MirScalarLayout::F32,
            _ => continue,
        };
        let rank = match types.get_index(*shape) {
            IndexExpr::Tuple(dims) => u8::try_from(dims.len()).unwrap_or(0),
            IndexExpr::Literal(_) => 1,
            _ => continue,
        };
        validation.layouts.set_type_layout(
            ty.semantic_id(),
            MirLayoutKind::DeviceView(MirDeviceViewLayout::device_handle_row_major(scalar, rank)),
        );
    }
    validation
}

fn test_span() -> Span {
    Span::default()
}

fn f32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32))
}

/// A rank-2 `tf32[M, N]` tensor type with static literal dims (the MLP
/// operand shape the device path folds).
fn rank2_tensor_ty(types: &mut TypeTable, dims: [u64; 2]) -> MirType {
    let f32 = f32_ty(types).semantic_id();
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32, shape)))
}

/// A rank-0 `tf32[]` vacua seed template.
fn rank0_tensor_ty(types: &mut TypeTable) -> MirType {
    let f32 = f32_ty(types).semantic_id();
    let shape = types.intern_index(IndexExpr::Tuple(Vec::new()));
    MirType::semantic(types.intern(Type::Tensor(f32, shape)))
}

/// A dynamic-shape tensor type (unfoldable `magnitudines()` receiver).
fn dynamic_tensor_ty(types: &mut TypeTable) -> MirType {
    let f32 = f32_ty(types).semantic_id();
    let shape = types.intern_index(IndexExpr::Infer(IndexVar(0)));
    MirType::semantic(types.intern(Type::Tensor(f32, shape)))
}

/// The `list<number>` shape-list type `magnitudines()` returns.
fn shape_list_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.array(types.primitive(Primitive::Int)))
}

/// A `list<f32>` flat-buffer type (the `TensorFromFlat` flat operand).
fn flat_list_ty(types: &mut TypeTable) -> MirType {
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    MirType::semantic(types.array(f32))
}

/// A four-element tuple of one tensor type (the MLP result shape).
fn tuple_of_four_ty(types: &mut TypeTable, element: MirType) -> MirType {
    let element = element.semantic_id();
    MirType::semantic(types.intern(Type::Tuple(vec![element; 4])))
}

/// A collection runtime-call statement.
fn collection_statement(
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

/// A construct statement (tensor vacua, shape list, or the result tuple).
fn construct_statement(
    destination: u32,
    ty: MirType,
    kind: MirAggregateKind,
    fields: Vec<MirOperand>,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(destination)),
            aggregate: MirAggregate {
                kind,
                ty,
                fields: MirAggregateFields::Ordered(
                    fields.into_iter().map(MirAggregateItem::Operand).collect(),
                ),
            },
        },
        span: test_span(),
    }
}

/// The device-resident `train_step_4x4` body shape (S5-U4): for each of the
/// four params, `shape ← param.magnitudines()`, `lr_fill ← seed.crea(lr,
/// shape)`, `scaled ← grad.multiplica(lr_fill)`, `new ← param.subtrahe(scaled)`;
/// returns the four `new` tensors as a tuple.
///
/// Locals: 0-7 tensor params, 8 `lr` (f32), 9 seed (rank-0), 10-13 shape
/// lists, 14-17 lr fills, 18-21 scaled, 22-25 new params, 26 result tuple.
fn train_step_4x4_function(types: &mut TypeTable) -> MirFunction {
    let r2 = rank2_tensor_ty(types, [4, 4]);
    let r0 = rank0_tensor_ty(types);
    let list = shape_list_ty(types);
    let tuple = tuple_of_four_ty(types, r2);
    let f32 = f32_ty(types);

    let params = (0..8)
        .map(|local| MirParam {
            local: MirLocalId(local),
            name: None,
            ty: r2,
            mode: MirParamMode::Owned,
            span: test_span(),
        })
        .chain([MirParam {
            local: MirLocalId(8),
            name: None,
            ty: f32,
            mode: MirParamMode::Owned,
            span: test_span(),
        }])
        .collect::<Vec<_>>();

    // Every local the body writes (9..26), all typed.
    let local_tys = [
        (9, r0),
        (10, list),
        (11, list),
        (12, list),
        (13, list),
        (14, r2),
        (15, r2),
        (16, r2),
        (17, r2),
        (18, r2),
        (19, r2),
        (20, r2),
        (21, r2),
        (22, r2),
        (23, r2),
        (24, r2),
        (25, r2),
        (26, tuple),
    ];
    let locals = local_tys
        .into_iter()
        .map(|(id, ty)| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: false,
            span: test_span(),
        })
        .collect();

    let statements = vec![
        // seed ← vacua
        construct_statement(9, r0, MirAggregateKind::Tensor, Vec::new()),
        // shape_wN ← weightN.magnitudines()
        collection_statement(MirCollectionOp::TensorShape, &[0], 10, list),
        collection_statement(MirCollectionOp::TensorShape, &[1], 11, list),
        collection_statement(MirCollectionOp::TensorShape, &[2], 12, list),
        collection_statement(MirCollectionOp::TensorShape, &[3], 13, list),
        // lr_fill_wN ← seed.crea(lr, shape_wN)
        collection_statement(MirCollectionOp::TensorCreate, &[9, 8, 10], 14, r2),
        collection_statement(MirCollectionOp::TensorCreate, &[9, 8, 11], 15, r2),
        collection_statement(MirCollectionOp::TensorCreate, &[9, 8, 12], 16, r2),
        collection_statement(MirCollectionOp::TensorCreate, &[9, 8, 13], 17, r2),
        // scaled_wN ← grad_wN.multiplica(lr_fill_wN)
        collection_statement(MirCollectionOp::TensorMul, &[4, 14], 18, r2),
        collection_statement(MirCollectionOp::TensorMul, &[5, 15], 19, r2),
        collection_statement(MirCollectionOp::TensorMul, &[6, 16], 20, r2),
        collection_statement(MirCollectionOp::TensorMul, &[7, 17], 21, r2),
        // new_wN ← weightN.subtrahe(scaled_wN)
        collection_statement(MirCollectionOp::TensorSub, &[0, 18], 22, r2),
        collection_statement(MirCollectionOp::TensorSub, &[1, 19], 23, r2),
        collection_statement(MirCollectionOp::TensorSub, &[2, 20], 24, r2),
        collection_statement(MirCollectionOp::TensorSub, &[3, 21], 25, r2),
        // result tuple
        construct_statement(
            26,
            tuple,
            MirAggregateKind::Tuple,
            (22..=25)
                .map(|local| MirOperand::Place(MirPlace::local(MirLocalId(local))))
                .collect(),
        ),
    ];

    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(26),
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

/// A minimal device-resident body with one `magnitudines()` on a dynamic
/// tensor — the unfoldable fail-closed case.
fn unfoldable_magnitudines_function(types: &mut TypeTable) -> MirFunction {
    let dynamic = dynamic_tensor_ty(types);
    let list = shape_list_ty(types);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: dynamic,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: dynamic,
            mutable: false,
            span: test_span(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![collection_statement(
                MirCollectionOp::TensorShape,
                &[0],
                1,
                list,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: list,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// A minimal device-resident body with `crea` on a dynamic destination — the
/// non-static-destination fail-closed case.
fn crea_on_dynamic_destination_function(types: &mut TypeTable) -> MirFunction {
    let dynamic = dynamic_tensor_ty(types);
    let r0 = rank0_tensor_ty(types);
    let list = shape_list_ty(types);
    let f32 = f32_ty(types);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f32,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: f32,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: r0,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: list,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                construct_statement(1, r0, MirAggregateKind::Tensor, Vec::new()),
                construct_statement(
                    2,
                    list,
                    MirAggregateKind::Array,
                    vec![MirOperand::Constant(MirConstant::Int(2))],
                ),
                collection_statement(MirCollectionOp::TensorCreate, &[1, 0, 2], 3, dynamic),
            ],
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
    }
}

/// A device-resident body with `TensorFromFlat` on a static destination — the
/// fold records a shape fact and keeps the data movement.
fn from_flat_static_function(types: &mut TypeTable) -> MirFunction {
    let r2 = rank2_tensor_ty(types, [4, 4]);
    let flat = flat_list_ty(types);
    let list = shape_list_ty(types);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: flat,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: r2,
                mode: MirParamMode::Owned,
                span: test_span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: flat,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: r2,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: list,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                // shape ← weights.magnitudines()
                collection_statement(MirCollectionOp::TensorShape, &[1], 2, list),
                // grid ← seed.strue(flat, shape) — from-flat on a static dest
                collection_statement(MirCollectionOp::TensorFromFlat, &[2, 0, 2], 3, r2),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: r2,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// A device-resident body with one `view` reshape (two MIR operands) feeding a pointwise
/// consumer. A literal shape operand mirrors `formata`; a bare local mirrors a runtime
/// `forma` shape and must stay refused.
fn static_view_function(
    types: &mut TypeTable,
    literal_shape: bool,
    view_dims: [u64; 2],
) -> MirFunction {
    let source = rank2_tensor_ty(types, [2, 3]);
    let view = rank2_tensor_ty(types, view_dims);
    let list = shape_list_ty(types);
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: source,
            mode: MirParamMode::Owned,
            span: test_span(),
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: source,
                mutable: false,
                span: test_span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: view,
                mutable: false,
                span: test_span(),
            },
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
                ty: list,
                mutable: false,
                span: test_span(),
            },
        ],
        temps: if literal_shape {
            vec![
                MirTemp {
                    id: MirTempId(0),
                    ty: view,
                    span: test_span(),
                },
                MirTemp {
                    id: MirTempId(1),
                    ty: list,
                    span: test_span(),
                },
            ]
        } else {
            vec![MirTemp {
                id: MirTempId(0),
                ty: view,
                span: test_span(),
            }]
        },
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: {
                let mut statements = Vec::new();
                if literal_shape {
                    let mut shape = construct_statement(
                        3,
                        list,
                        MirAggregateKind::Array,
                        vec![
                            MirOperand::Constant(MirConstant::Int(
                                i64::try_from(view_dims[0]).unwrap(),
                            )),
                            MirOperand::Constant(MirConstant::Int(
                                i64::try_from(view_dims[1]).unwrap(),
                            )),
                        ],
                    );
                    let MirStatementKind::Construct { destination, .. } = &mut shape.kind else {
                        unreachable!()
                    };
                    *destination = MirPlace::temp(MirTempId(1));
                    statements.push(shape);
                }
                let shape = if literal_shape {
                    MirOperand::Temp(MirTempId(1))
                } else {
                    MirOperand::Place(MirPlace::local(MirLocalId(3)))
                };
                statements.push(MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0))), shape],
                            return_ty: view,
                        },
                    },
                    span: test_span(),
                });
                statements.push(MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            ty: view,
                            span: test_span(),
                        },
                    },
                    span: test_span(),
                });
                statements.push(collection_statement(
                    MirCollectionOp::TensorNeg,
                    &[1],
                    2,
                    view,
                ));
                statements
            },
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: view,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    }
}

/// The collection ops a function body carries, in statement order.
fn body_collection_ops(function: &MirFunction) -> Vec<MirCollectionOp> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                MirIntrinsic::Collection(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn train_step_4x4_body_folds_shape_ops_to_elementwise_fills() {
    let mut types = TypeTable::new();
    let function = train_step_4x4_function(&mut types);
    let validation = MirValidationContext::new(&types);

    // The UNFOLDED body is not device-plannable: TensorShape/TensorCreate
    // have no kernel plan under the shared plan surface.
    let device = device_validation(&types, &[function.params[0].ty]);
    assert_eq!(
        device
            .layouts
            .layout_for_type(function.params[0].ty)
            .expect("r2 layout")
            .kind,
        MirLayoutKind::DeviceView(MirDeviceViewLayout::device_handle_row_major(
            MirScalarLayout::F32,
            2,
        )),
        "r2 must carry the device-handle layout for kernel admission"
    );
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &device)
        .expect("signature derivation precedes the plan scan");
    assert!(
        kernel_plan_for_function(&function, &signature, &device).is_err(),
        "unfolded shape ops must fail the plan pass (fail-closed), not plan silently"
    );

    let outcome = fold_static_shapes(&function, &validation).expect("fold succeeds");
    let folded = &outcome.function;

    // All shape ops are gone; only elementwise fill/mul/sub + the result
    // tuple tail remain.
    let ops = body_collection_ops(folded);
    assert_eq!(
        ops,
        vec![
            MirCollectionOp::TensorFill,
            MirCollectionOp::TensorFill,
            MirCollectionOp::TensorFill,
            MirCollectionOp::TensorFill,
            MirCollectionOp::TensorMul,
            MirCollectionOp::TensorMul,
            MirCollectionOp::TensorMul,
            MirCollectionOp::TensorMul,
            MirCollectionOp::TensorSub,
            MirCollectionOp::TensorSub,
            MirCollectionOp::TensorSub,
            MirCollectionOp::TensorSub,
        ],
        "folded body must carry only elementwise fill/mul/sub"
    );
    assert!(
        ops.iter()
            .all(|op| crate::device_program_plans::is_elementwise_collection_op(*op)),
        "every remaining op must be in the elementwise closed set"
    );

    // The dead fold artifacts (vacua seed, folded shape lists) are dropped:
    // the body keeps only the result tuple construct.
    let constructs: Vec<MirAggregateKind> = folded
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Construct { aggregate, .. } => Some(aggregate.kind.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(constructs, vec![MirAggregateKind::Tuple]);

    // The fill receivers are the shape-source tensors (the params whose
    // magnitudines() supplied the shape), not the vacua seed.
    let fills: Vec<&MirRuntimeCall> = folded
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => {
                if matches!(
                    call.intrinsic,
                    MirIntrinsic::Collection(MirCollectionOp::TensorFill)
                ) {
                    Some(call)
                } else {
                    None
                }
            }
            _ => None,
        })
        .collect();
    for (index, call) in fills.iter().enumerate() {
        assert_eq!(call.args.len(), 2, "folded fill carries (receiver, scalar)");
        let MirOperand::Place(receiver) = &call.args[0] else {
            panic!("folded fill receiver must be a local place");
        };
        let expected_receiver = [0u32, 1, 2, 3][index];
        assert_eq!(
            receiver.base,
            MirPlaceBase::Local(MirLocalId(expected_receiver)),
            "fill {index} must broadcast over its shape-source tensor (param {expected_receiver})"
        );
    }
}

#[test]
fn train_step_4x4_fold_reports_literal_shape_facts() {
    let mut types = TypeTable::new();
    let function = train_step_4x4_function(&mut types);
    let validation = MirValidationContext::new(&types);

    let outcome = fold_static_shapes(&function, &validation).expect("fold succeeds");
    let facts = &outcome.report.facts;

    assert_eq!(facts.len(), 8, "four magnitudines + four crea folds");
    for (index, fact) in facts.iter().enumerate() {
        assert_eq!(fact.dims, vec![4, 4], "fact {index} dims are literal 4×4");
        assert_eq!(fact.element_count, 16, "fact {index} flat element count");
        let expected_source = if index < 4 {
            ShapeFactSource::Dims
        } else {
            ShapeFactSource::Create
        };
        assert_eq!(fact.source, expected_source, "fact {index} source op");
    }
    // The magnitudines facts name the shape-list locals; the crea facts name
    // the fill destinations.
    assert_eq!(facts[0].local, MirLocalId(10));
    assert_eq!(facts[4].local, MirLocalId(14));
    assert_eq!(facts[7].local, MirLocalId(17));
}

#[test]
fn folded_train_step_plans_as_elementwise_kernel() {
    let mut types = TypeTable::new();
    let function = train_step_4x4_function(&mut types);
    let validation = MirValidationContext::new(&types);

    let outcome = fold_static_shapes(&function, &validation).expect("fold succeeds");
    let device = device_validation(&types, &[function.params[0].ty]);
    let signature = MirKernelSignature::storage_buffer_kernel(&outcome.function, &device)
        .expect("folded body derives a storage-buffer kernel signature");
    let plan = kernel_plan_for_function(&outcome.function, &signature, &device)
        .expect("folded body plans without a typed diagnostic");
    assert_eq!(plan, None, "elementwise-only body carries no recipe");
}

#[test]
fn admission_folds_and_admits_the_train_step_body() {
    let mut types = TypeTable::new();
    let function = train_step_4x4_function(&mut types);
    let device = device_validation(&types, &[function.params[0].ty]);

    let admission = admit_device_shape_materialization(&function, &device)
        .expect("train_step body is device-materializable after folding");
    assert_eq!(
        admission.plan,
        CollectionKernelPlan::Elementwise,
        "folded train_step resolves to an elementwise kernel"
    );
    assert_eq!(admission.facts.len(), 8);
    assert!(
        admission
            .facts
            .iter()
            .all(|fact| fact.dims == vec![4, 4] && fact.element_count == 16),
        "admission carries the literal 4×4 shape facts"
    );
}

#[test]
fn folded_train_step_revalidates_as_mir() {
    let mut types = TypeTable::new();
    let function = train_step_4x4_function(&mut types);
    let validation = MirValidationContext::new(&types);

    let outcome = fold_static_shapes(&function, &validation).expect("fold succeeds");
    let program = radix_mir::MirProgram {
        functions: vec![outcome.function],
    };
    let validated = ValidatedMir::new(program, MirValidationContext::new(&types));
    assert!(
        validated.is_ok(),
        "folded body must remain well-formed MIR: {validated:?}"
    );
}

#[test]
fn unfoldable_magnitudines_fails_closed_with_typed_diagnostic() {
    let mut types = TypeTable::new();
    let function = unfoldable_magnitudines_function(&mut types);
    let validation = MirValidationContext::new(&types);

    let error = fold_static_shapes(&function, &validation)
        .expect_err("dynamic magnitudines must fail closed");
    assert_eq!(error.kind, ShapeFoldKind::UnfoldableMagnitudines);
}

#[test]
fn crea_on_dynamic_destination_fails_closed_with_typed_diagnostic() {
    let mut types = TypeTable::new();
    let function = crea_on_dynamic_destination_function(&mut types);
    let validation = MirValidationContext::new(&types);

    let error = fold_static_shapes(&function, &validation)
        .expect_err("crea on a dynamic destination must fail closed");
    assert_eq!(error.kind, ShapeFoldKind::NonStaticShapeDestination);
}

#[test]
fn from_flat_on_static_destination_keeps_data_movement_and_records_shape() {
    let mut types = TypeTable::new();
    let function = from_flat_static_function(&mut types);
    let validation = MirValidationContext::new(&types);

    let outcome = fold_static_shapes(&function, &validation).expect("fold succeeds");
    let ops = body_collection_ops(&outcome.function);
    assert!(
        ops.contains(&MirCollectionOp::TensorFromFlat),
        "from-flat data movement survives the fold"
    );
    let from_flat_facts = outcome
        .report
        .facts
        .iter()
        .filter(|fact| fact.source == ShapeFactSource::FromFlat)
        .collect::<Vec<_>>();
    assert_eq!(from_flat_facts.len(), 1);
    assert_eq!(from_flat_facts[0].dims, vec![4, 4]);
    assert_eq!(from_flat_facts[0].element_count, 16);
}

/// The LOWERED shape-construction pattern (S5-U5c): the package lowering
/// lands every runtime call's result in a TEMP with a following copy into
/// the local (`Local(l) ← Temp(t)`) — shape construction is no exception
/// (`lr_fill ← seed.crea(lr, shape)`). The fold must trace the temp
/// destination through the copy so a lowered library `train_step` body
/// (gradus) folds exactly like the hand-written local-destination body.
#[test]
fn lowered_temp_destination_create_folds_through_the_local_copy() {
    let mut types = TypeTable::new();
    let r2 = rank2_tensor_ty(&mut types, [2, 2]);
    let r0 = rank0_tensor_ty(&mut types);
    let list = shape_list_ty(&mut types);
    let f32 = f32_ty(&mut types);

    let params = vec![
        MirParam {
            local: MirLocalId(0),
            name: None,
            ty: r2,
            mode: MirParamMode::Owned,
            span: test_span(),
        },
        MirParam {
            local: MirLocalId(1),
            name: None,
            ty: f32,
            mode: MirParamMode::Owned,
            span: test_span(),
        },
    ];
    let locals = vec![
        MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: r0,
            mutable: false,
            span: test_span(),
        },
        MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: list,
            mutable: false,
            span: test_span(),
        },
        MirLocal {
            id: MirLocalId(4),
            name: None,
            ty: r2,
            mutable: false,
            span: test_span(),
        },
    ];

    let create_to_temp = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace {
                base: MirPlaceBase::Temp(MirTempId(0)),
                projections: Vec::new(),
            }),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                ],
                return_ty: r2,
            },
        },
        span: test_span(),
    };
    let temp_to_local = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(4)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                ty: r2,
                span: test_span(),
            },
        },
        span: test_span(),
    };

    let statements = vec![
        // shape ← weight.magnitudines()
        collection_statement(MirCollectionOp::TensorShape, &[0], 3, list),
        // seed ← vacua
        construct_statement(2, r0, MirAggregateKind::Tensor, Vec::new()),
        create_to_temp,
        temp_to_local,
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: r2,
            span: test_span(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: r2,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: test_span(),
    };

    let validation = MirValidationContext::new(&types);
    let outcome = fold_static_shapes(&function, &validation).expect("fold succeeds");

    // The create folded to a fill whose receiver is the SHAPE-SOURCE tensor
    // (param 0 — the dims agree) and whose value is the scalar lr (param 1).
    let ops: Vec<&MirStatement> = outcome.function.blocks[0]
        .statements
        .iter()
        .filter(|statement| matches!(statement.kind, MirStatementKind::RuntimeCall { .. }))
        .collect();
    let fill = ops
        .iter()
        .find_map(|statement| {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            matches!(
                call.intrinsic,
                MirIntrinsic::Collection(MirCollectionOp::TensorFill)
            )
            .then_some(call)
        })
        .expect("the temp-destination create folded to a fill");
    assert_eq!(fill.args.len(), 2, "fill carries (receiver, scalar)");
    let MirOperand::Place(receiver) = &fill.args[0] else {
        panic!("fill receiver must be a place");
    };
    assert_eq!(
        receiver.base,
        MirPlaceBase::Local(MirLocalId(0)),
        "fill broadcasts over the shape-source tensor"
    );

    // The folded create's destination stayed the TEMP; the copy into local 4
    // remains in the body (the fill result flows through it).
    assert!(
        outcome.function.blocks[0]
            .statements
            .iter()
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign { place, value }
                    if matches!(place.base, MirPlaceBase::Local(MirLocalId(4)))
                        && matches!(&value.kind, MirValueKind::Operand(MirOperand::Temp(MirTempId(0))))
            )),
        "the copy Local(4) ← Temp(0) survives the fold"
    );

    // No TensorShape/TensorCreate op remains in the folded body.
    for statement in &outcome.function.blocks[0].statements {
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
            continue;
        };
        assert!(
            !matches!(
                call.intrinsic,
                MirIntrinsic::Collection(
                    MirCollectionOp::TensorShape | MirCollectionOp::TensorCreate
                )
            ),
            "shape construction folded away"
        );
    }

    // The fact records under the traced local (the value identity), not the
    // temp.
    let crea_facts: Vec<&FoldedShapeFact> = outcome
        .report
        .facts
        .iter()
        .filter(|fact| fact.source == ShapeFactSource::Create)
        .collect();
    assert_eq!(crea_facts.len(), 1);
    assert_eq!(
        crea_facts[0].local,
        MirLocalId(4),
        "fact names the copied local"
    );
    assert_eq!(crea_facts[0].dims, vec![2, 2]);
    assert_eq!(crea_facts[0].element_count, 4);
}

#[test]
fn literal_and_runtime_shape_reshapes_remain_refused() {
    for literal in [true, false] {
        let mut types = TypeTable::new();
        let function = static_view_function(&mut types, literal, [3, 2]);
        let validation = device_validation(&types, &[function.params[0].ty, function.return_ty]);
        let sources = resolve_shape_sources(&function, &validation, &BTreeMap::new()).unwrap();
        assert_eq!(
            sources.get(&MirLocalId(1)),
            literal.then_some(&ShapeSource {
                dims: vec![3, 2],
                source_receiver: Some(MirLocalId(1)),
            })
        );
        let folded = fold_static_shapes(&function, &validation).unwrap().function;
        assert!(body_collection_ops(&folded).contains(&MirCollectionOp::TensorReshape));
        let error = admit_device_shape_materialization(&function, &validation)
            .expect_err("a shape operand alone cannot prove a static view");
        assert_eq!(error.kind, ShapeFoldKind::NotDeviceMaterializable);
    }
}

#[test]
fn resident_view_shape_source_keeps_reshape_until_planning_supports_it() {
    let mut types = TypeTable::new();
    let mut function = train_step_4x4_function(&mut types);
    let source_ty = function.params[0].ty;
    let view_ty = rank2_tensor_ty(&mut types, [1, 16]);
    function.locals[0].ty = view_ty;
    function.temps = vec![MirTemp {
        id: MirTempId(0),
        ty: view_ty,
        span: test_span(),
    }];
    let reshape = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: view_ty,
            },
        },
        span: test_span(),
    };
    let forward = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(9)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                ty: view_ty,
                span: test_span(),
            },
        },
        span: test_span(),
    };
    function.blocks[0].statements = vec![
        reshape.clone(),
        forward,
        collection_statement(MirCollectionOp::TensorMul, &[9, 1], 14, view_ty),
    ];
    let validation = device_validation(&types, &[source_ty, view_ty]);
    let sources = resolve_shape_sources(&function, &validation, &BTreeMap::new()).unwrap();
    assert_eq!(
        sources.get(&MirLocalId(9)),
        Some(&ShapeSource {
            dims: vec![1, 16],
            source_receiver: Some(MirLocalId(9)),
        })
    );
    assert_eq!(
        fold_static_shapes(&function, &validation)
            .unwrap()
            .function
            .blocks[0]
            .statements[0],
        reshape
    );

    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args
        .push(MirOperand::Place(MirPlace::local(MirLocalId(1))));
    assert!(
        !resolve_shape_sources(&function, &validation, &BTreeMap::new())
            .unwrap()
            .contains_key(&MirLocalId(9))
    );
}

#[test]
fn folded_shape_temp_forward_is_removed_only_when_dead() {
    let mut types = TypeTable::new();
    let mut function = train_step_4x4_function(&mut types);
    let list = shape_list_ty(&mut types);
    let temp = MirTempId(100);
    function.temps.push(MirTemp {
        id: temp,
        ty: list,
        span: test_span(),
    });
    let shape = &mut function.blocks[0].statements[1];
    let MirStatementKind::RuntimeCall { destination, .. } = &mut shape.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    function.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(10)),
                value: MirValue {
                    id: MirValueId(100),
                    kind: MirValueKind::Operand(MirOperand::Temp(temp)),
                    ty: list,
                    span: test_span(),
                },
            },
            span: test_span(),
        },
    );
    let validation = device_validation(&types, &[function.params[0].ty]);
    let folded = fold_static_shapes(&function, &validation).unwrap().function;
    assert!(!folded.blocks[0].statements.iter().any(|s| {
        radix_mir::read_analysis::statement_destination_place(s).is_some_and(|p| {
            p.base == MirPlaceBase::Temp(temp) || p.base == MirPlaceBase::Local(MirLocalId(10))
        })
    }));
    assert!(folded.blocks[0].statements.iter().any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFill))));

    // Value IDs can escape independently of the forwarding destination local.
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Value(MirValueId(100))));
    let folded = fold_static_shapes(&function, &validation).unwrap().function;
    assert!(folded.blocks[0].statements.iter().any(|s| {
        radix_mir::read_analysis::statement_destination_place(s)
            .is_some_and(|p| p.base == MirPlaceBase::Temp(temp))
    }));
    assert!(folded.blocks[0].statements.iter().any(|s| matches!(
        &s.kind, MirStatementKind::Assign { value, .. } if value.id == MirValueId(100)
    )));

    // An escaping shape remains available, including its producer and forward.
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(10)))));
    let folded = fold_static_shapes(&function, &validation).unwrap().function;
    assert!(folded.blocks[0].statements.iter().any(|s| {
        radix_mir::read_analysis::statement_destination_place(s)
            .is_some_and(|p| p.base == MirPlaceBase::Temp(temp))
    }));
    assert!(
        folded.blocks[0]
            .statements
            .iter()
            .any(|s| radix_mir::read_analysis::is_pure_temp_forward(s, temp))
    );
}

#[test]
fn folded_create_removes_literal_shape_temp_but_keeps_reshape_shape() {
    let mut types = TypeTable::new();
    let mut function = train_step_4x4_function(&mut types);
    let list = shape_list_ty(&mut types);
    let temp = MirTempId(100);
    function.temps.push(MirTemp {
        id: temp,
        ty: list,
        span: test_span(),
    });
    let mut shape = construct_statement(
        10,
        list,
        MirAggregateKind::Array,
        vec![
            MirOperand::Constant(MirConstant::Int(4)),
            MirOperand::Constant(MirConstant::Int(4)),
        ],
    );
    let MirStatementKind::Construct { destination, .. } = &mut shape.kind else {
        unreachable!()
    };
    *destination = MirPlace::temp(temp);
    function.blocks[0].statements[1] = shape.clone();
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[5].kind
    else {
        unreachable!()
    };
    call.args[2] = MirOperand::Temp(temp);
    let validation = device_validation(&types, &[function.params[0].ty]);
    let folded = fold_static_shapes(&function, &validation).unwrap().function;
    assert!(!folded.blocks[0].statements.contains(&shape));
    assert!(folded.blocks[0].statements.iter().any(|s| matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFill))));

    // A dynamically constructed array is outside the pure literal cleanup.
    let mut dynamic = function.clone();
    let MirStatementKind::Construct { aggregate, .. } = &mut dynamic.blocks[0].statements[1].kind
    else {
        unreachable!()
    };
    let MirAggregateFields::Ordered(items) = &mut aggregate.fields else {
        unreachable!()
    };
    items[0] = MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(MirLocalId(8))));
    let dynamic_shape = dynamic.blocks[0].statements[1].clone();
    assert!(
        fold_static_shapes(&dynamic, &validation)
            .unwrap()
            .function
            .blocks[0]
            .statements
            .contains(&dynamic_shape)
    );

    // A separate reshape still needs the shape, even if create no longer does.
    let mut reshape = collection_statement(
        MirCollectionOp::TensorReshape,
        &[0],
        18,
        function.params[0].ty,
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut reshape.kind else {
        unreachable!()
    };
    call.args.push(MirOperand::Temp(temp));
    function.blocks[0].statements.push(reshape);
    let folded = fold_static_shapes(&function, &validation).unwrap().function;
    assert!(folded.blocks[0].statements.contains(&shape));
}
