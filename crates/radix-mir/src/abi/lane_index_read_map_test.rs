use super::{lane_identity_sum, lane_read_maps, lane_write_maps};
use crate::abi::MirClassResourceOrigin;
use crate::abi::{
    LaneReadMap, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirWorkgroupSize,
};
use crate::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirCollectionOp, MirConstant, MirFilumCoordinate,
    MirFilumForm, MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection,
    MirReduceOp, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

struct Fixture {
    types: TypeTable,
    function: MirFunction,
    signature: MirKernelSignature,
    tensor_ty: MirType,
    scalar_ty: MirType,
}

fn fixture(dynamic_offset: bool) -> Fixture {
    let mut types = TypeTable::new();
    let scalar = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = types.tensor_with_shape(scalar, shape);
    let tensor_ty = MirType::semantic(tensor);
    let scalar_ty = MirType::semantic(scalar);
    let span = Span::default();
    let input = MirLocalId(0);
    let output = MirLocalId(1);
    let lane = MirLocalId(2);
    let lane_operand = MirOperand::Place(MirPlace::local(lane));
    let temps = (0_u32..11)
        .map(|id| MirTemp {
            id: MirTempId(id),
            ty: scalar_ty,
            span,
        })
        .collect::<Vec<_>>();
    let entry = vec![assign(
        MirPlace::temp(MirTempId(0)),
        MirValueId(0),
        scalar_ty,
        MirValueKind::Binary {
            op: MirBinOp::GtEq,
            lhs: lane_operand.clone(),
            rhs: MirOperand::Constant(MirConstant::Int(8)),
        },
    )];
    let minus = MirTempId(1);
    let plus = MirTempId(2);
    let body = vec![
        assign(
            MirPlace::temp(minus),
            MirValueId(1),
            scalar_ty,
            MirValueKind::Binary {
                op: MirBinOp::Sub,
                lhs: lane_operand.clone(),
                rhs: MirOperand::Constant(MirConstant::Int(1)),
            },
        ),
        assign(
            MirPlace::temp(plus),
            MirValueId(2),
            scalar_ty,
            MirValueKind::Binary {
                op: if dynamic_offset {
                    MirBinOp::Mod
                } else {
                    MirBinOp::Add
                },
                lhs: lane_operand.clone(),
                rhs: MirOperand::Constant(MirConstant::Int(1)),
            },
        ),
        assign(
            MirPlace::temp(MirTempId(4)),
            MirValueId(3),
            scalar_ty,
            MirValueKind::Operand(MirOperand::Place(indexed(input, lane_operand.clone()))),
        ),
        assign(
            MirPlace::temp(MirTempId(8)),
            MirValueId(4),
            scalar_ty,
            MirValueKind::Binary {
                op: MirBinOp::Lt,
                lhs: lane_operand.clone(),
                rhs: MirOperand::Constant(MirConstant::Int(7)),
            },
        ),
        assign(
            MirPlace::temp(MirTempId(9)),
            MirValueId(5),
            scalar_ty,
            MirValueKind::Binary {
                op: MirBinOp::Gt,
                lhs: lane_operand.clone(),
                rhs: MirOperand::Constant(MirConstant::Int(0)),
            },
        ),
        assign(
            MirPlace::temp(MirTempId(10)),
            MirValueId(6),
            scalar_ty,
            MirValueKind::Binary {
                op: MirBinOp::And,
                lhs: MirOperand::Temp(MirTempId(8)),
                rhs: MirOperand::Temp(MirTempId(9)),
            },
        ),
    ];
    let interior = vec![
        assign(
            MirPlace::temp(MirTempId(3)),
            MirValueId(7),
            scalar_ty,
            MirValueKind::Operand(MirOperand::Place(indexed(input, MirOperand::Temp(minus)))),
        ),
        assign(
            MirPlace::temp(MirTempId(5)),
            MirValueId(8),
            scalar_ty,
            MirValueKind::Operand(MirOperand::Place(indexed(input, MirOperand::Temp(plus)))),
        ),
        assign(
            MirPlace::temp(MirTempId(6)),
            MirValueId(9),
            scalar_ty,
            MirValueKind::Binary {
                op: MirBinOp::Add,
                lhs: MirOperand::Temp(MirTempId(3)),
                rhs: MirOperand::Temp(MirTempId(4)),
            },
        ),
        assign(
            MirPlace::temp(MirTempId(7)),
            MirValueId(10),
            scalar_ty,
            MirValueKind::Binary {
                op: MirBinOp::Add,
                lhs: MirOperand::Temp(MirTempId(6)),
                rhs: MirOperand::Temp(MirTempId(5)),
            },
        ),
        assign(
            indexed(output, lane_operand.clone()),
            MirValueId(11),
            scalar_ty,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(7))),
        ),
    ];
    let edges = vec![assign(
        indexed(output, lane_operand.clone()),
        MirValueId(12),
        scalar_ty,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
    )];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: input,
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: output,
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: lane,
                name: None,
                ty: scalar_ty,
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: Vec::new(),
        temps,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: entry,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: body,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(10)),
                        then_block: MirBlockId(3),
                        else_block: MirBlockId(4),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(3),
                statements: interior,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(4),
                statements: edges,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
        ],
        return_ty: scalar_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            0,
            tensor_ty,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            1,
            tensor_ty,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 8, y: 1, z: 1 },
    };
    Fixture {
        types,
        function,
        signature,
        tensor_ty,
        scalar_ty,
    }
}

fn resource(
    binding: u32,
    source_local: u32,
    element_ty: MirType,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty,
        element_count: 8,
        source_local: Some(MirLocalId(source_local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

fn indexed(local: MirLocalId, index: MirOperand) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(local),
        projections: vec![MirProjection::Index(index)],
    }
}

fn assign(place: MirPlace, id: MirValueId, ty: MirType, kind: MirValueKind) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id,
                kind,
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn analyze(fixture: &Fixture) -> Option<Vec<LaneReadMap>> {
    let validation = MirValidationContext::new(&fixture.types);
    lane_read_maps(
        &fixture.function,
        &validation,
        &fixture.signature,
        MirLocalId(1),
    )
}

fn in_place_lane_function() -> (TypeTable, MirFunction) {
    let mut types = TypeTable::new();
    let scalar = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = MirType::semantic(types.tensor_with_shape(scalar, shape));
    let scalar_ty = MirType::semantic(scalar);
    let lane_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let field = MirLocalId(0);
    let lane = MirLocalId(1);
    let lane_operand = MirOperand::Place(MirPlace::local(lane));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: field,
                name: None,
                ty: tensor,
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: lane,
                name: None,
                ty: lane_ty,
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: scalar_ty,
            span,
        }],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(
                    MirPlace::temp(MirTempId(0)),
                    MirValueId(0),
                    scalar_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::GtEq,
                        lhs: lane_operand.clone(),
                        rhs: MirOperand::Constant(MirConstant::Int(8)),
                    },
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![assign(
                    indexed(field, lane_operand),
                    MirValueId(1),
                    scalar_ty,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
        ],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    (types, function)
}

fn identity_sum_fixture(
    helper_returns_term: bool,
    helper_has_effect: bool,
    extra_kernel_effect: bool,
) -> (TypeTable, MirProgram, MirKernelSignature) {
    let mut types = TypeTable::new();
    let scalar = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let scalar_ty = MirType::semantic(scalar);
    let source_shape = types.intern_index(IndexExpr::Literal(8));
    let output_shape = types.intern_index(IndexExpr::Literal(1));
    let source_ty = MirType::semantic(types.tensor_with_shape(scalar, source_shape));
    let output_ty = MirType::semantic(types.tensor_with_shape(scalar, output_shape));
    let span = Span::default();
    let source = MirLocalId(0);
    let output = MirLocalId(1);
    let coordinate = MirLocalId(0);
    let term = MirLocalId(1);
    let helper_id = MirFunctionId(1);
    let thread = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op: MirReduceOp::Sum,
        form: MirFilumForm::Grid,
        filum_binder: None,
        term_binder: term,
        term_binder_name: None,
        coordinates: vec![MirFilumCoordinate {
            local: coordinate,
            name: None,
        }],
        lane_width: 256,
        term_body: Vec::new(),
        term_captures: Some(0),
        term_result: term,
        term_ty: scalar_ty,
        group: None,
    };
    let mut kernel_statements = vec![
        assign(
            MirPlace::temp(MirTempId(0)),
            MirValueId(0),
            scalar_ty,
            MirValueKind::TensorExtent {
                tensor: MirOperand::Place(MirPlace::local(source)),
                axis: 0,
            },
        ),
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ThreadReduce(thread),
                    args: vec![
                        MirOperand::Place(MirPlace::local(source)),
                        MirOperand::Temp(MirTempId(0)),
                        MirOperand::Constant(MirConstant::Function(helper_id)),
                    ],
                    return_ty: scalar_ty,
                },
            },
            span,
        },
        assign(
            MirPlace {
                base: MirPlaceBase::Local(output),
                projections: vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            MirValueId(1),
            scalar_ty,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
        ),
    ];
    if extra_kernel_effect {
        kernel_statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                    args: Vec::new(),
                    return_ty: scalar_ty,
                },
            },
            span,
        });
    }
    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: source,
                name: None,
                ty: source_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: output,
                name: None,
                ty: output_ty,
                mode: MirParamMode::MutRef,
                span,
            },
        ],
        locals: Vec::new(),
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: scalar_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: scalar_ty,
                span,
            },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: kernel_statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: scalar_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let helper = MirFunction {
        id: helper_id,
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: coordinate,
                name: None,
                ty: scalar_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: term,
                name: None,
                ty: scalar_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: if helper_has_effect {
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(99)),
                        args: Vec::new(),
                    },
                    span,
                }]
            } else {
                Vec::new()
            },
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    if helper_returns_term {
                        term
                    } else {
                        coordinate
                    },
                )))),
                span,
            },
            span,
        }],
        return_ty: scalar_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let mut output_resource = resource(
        1,
        output.0,
        scalar_ty,
        MirKernelResourceRole::Output,
        MirKernelResourceAccess::Write,
    );
    output_resource.element_count = 1;
    let signature = MirKernelSignature {
        function: kernel.id,
        input: resource(
            0,
            source.0,
            scalar_ty,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: output_resource,
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 8, y: 1, z: 1 },
    };
    (
        types,
        MirProgram {
            functions: vec![kernel, helper],
        },
        signature,
    )
}

#[test]
fn guarded_radius_one_reads_produce_a_symmetric_lane_window_and_keep_bounds_guards() {
    let fixture = fixture(false);
    let maps = analyze(&fixture).expect("fixed lane reads and dense writes");
    let input = maps.iter().find(|map| map.binding == 0).expect("input map");
    assert_eq!(input.min_offset, Some(-1));
    assert_eq!(input.max_offset, Some(1));
    assert_eq!(input.access, MirKernelResourceAccess::Read);
    assert!(!input.writes_full_lane_domain);
    assert!(input.bounds_guard_required);
    let output = maps
        .iter()
        .find(|map| map.binding == 1)
        .expect("output map");
    assert_eq!(output.min_offset, None);
    assert_eq!(output.max_offset, None);
    assert!(output.writes_full_lane_domain);
}

#[test]
fn a_complete_transposed_lane_store_is_reported_as_not_a_lane_slice() {
    let mut fixture = fixture(false);
    let two = fixture.types.intern_index(IndexExpr::Literal(2));
    let three = fixture.types.intern_index(IndexExpr::Literal(3));
    let source_shape = fixture
        .types
        .intern_index(IndexExpr::Tuple(vec![two, three]));
    let output_shape = fixture
        .types
        .intern_index(IndexExpr::Tuple(vec![three, two]));
    let scalar = fixture
        .types
        .sized_numeric(Primitive::Int, NumericWidth::I32);
    let source_ty = MirType::semantic(fixture.types.tensor_with_shape(scalar, source_shape));
    let output_ty = MirType::semantic(fixture.types.tensor_with_shape(scalar, output_shape));
    fixture.function.params[0].ty = source_ty;
    fixture.function.params[1].ty = output_ty;
    fixture.signature.dispatch_size.x = 6;
    fixture.function.blocks[0].statements[0] = assign(
        MirPlace::temp(MirTempId(0)),
        MirValueId(0),
        fixture.scalar_ty,
        MirValueKind::Binary {
            op: MirBinOp::GtEq,
            lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
            rhs: MirOperand::Constant(MirConstant::Int(6)),
        },
    );
    for id in 11..=14 {
        fixture.function.temps.push(MirTemp {
            id: MirTempId(id),
            ty: fixture.scalar_ty,
            span: Span::default(),
        });
    }
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(2)));
    let coordinates = [
        (MirTempId(11), MirValueId(13), MirBinOp::Mod, 3),
        (MirTempId(12), MirValueId(14), MirBinOp::Div, 3),
    ];
    for (temp, value, op, extent) in coordinates {
        fixture.function.blocks[2].statements.push(assign(
            MirPlace::temp(temp),
            value,
            fixture.scalar_ty,
            MirValueKind::Binary {
                op,
                lhs: lane.clone(),
                rhs: MirOperand::Constant(MirConstant::Int(extent)),
            },
        ));
    }
    fixture.function.blocks[2].statements.push(assign(
        MirPlace::temp(MirTempId(13)),
        MirValueId(15),
        fixture.scalar_ty,
        MirValueKind::Binary {
            op: MirBinOp::Mul,
            lhs: MirOperand::Temp(MirTempId(11)),
            rhs: MirOperand::Constant(MirConstant::Int(2)),
        },
    ));
    fixture.function.blocks[2].statements.push(assign(
        MirPlace::temp(MirTempId(14)),
        MirValueId(16),
        fixture.scalar_ty,
        MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs: MirOperand::Temp(MirTempId(13)),
            rhs: MirOperand::Temp(MirTempId(12)),
        },
    ));
    for block in [3, 4] {
        let store = fixture.function.blocks[block]
            .statements
            .iter_mut()
            .find(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { place, .. }
                        if matches!(place.base, MirPlaceBase::Local(MirLocalId(1)))
                )
            })
            .expect("fixture output store");
        let MirStatementKind::Assign { place, .. } = &mut store.kind else {
            unreachable!("filtered output store")
        };
        *place = indexed(MirLocalId(1), MirOperand::Temp(MirTempId(14)));
    }
    let validation = MirValidationContext::new(&fixture.types);
    let maps = lane_write_maps(
        &fixture.function,
        &validation,
        &fixture.signature,
        MirLocalId(0),
    )
    .expect("recognized transposed write, but not a lane slice");
    assert_eq!(maps.len(), 0);
}

#[test]
fn a_conditional_store_does_not_prove_full_lane_coverage() {
    let mut fixture = fixture(false);
    fixture.function.blocks[4].statements.clear();
    let validation = MirValidationContext::new(&fixture.types);
    assert!(
        lane_write_maps(
            &fixture.function,
            &validation,
            &fixture.signature,
            MirLocalId(0),
        )
        .is_some()
    );
    assert!(
        analyze(&fixture).is_none(),
        "the path that skips the output store must refuse private partition admission"
    );
}

#[test]
fn a_read_bound_class_field_does_not_need_a_field_write_map() {
    let mut fixture = fixture(false);
    fixture.signature.input.class_origin =
        Some(MirClassResourceOrigin::TensorField(radix_lexer::Symbol(41)));
    let validation = MirValidationContext::new(&fixture.types);
    let maps = lane_write_maps(
        &fixture.function,
        &validation,
        &fixture.signature,
        MirLocalId(0),
    )
    .expect("read-bound class fields do not require a write map");
    assert_eq!(maps.len(), 1);
    assert_eq!(maps[0].binding, fixture.signature.output.binding);
}

#[test]
fn an_actual_lane_write_to_a_class_field_refuses_a_field_write_map() {
    let mut fixture = fixture(false);
    fixture.signature.output.class_origin =
        Some(MirClassResourceOrigin::TensorField(radix_lexer::Symbol(42)));
    let validation = MirValidationContext::new(&fixture.types);
    assert!(
        lane_write_maps(
            &fixture.function,
            &validation,
            &fixture.signature,
            MirLocalId(0),
        )
        .is_none()
    );
}

#[test]
fn read_bound_class_field_projection_does_not_block_other_writes() {
    use radix_types::{DefId, Type};
    let mut fixture = fixture(false);
    let field = radix_lexer::Symbol(41);
    let class = DefId(901);
    fixture.function.params[0].ty = MirType::semantic(fixture.types.intern(Type::Struct(class)));
    fixture.signature.input.class_origin = Some(MirClassResourceOrigin::TensorField(field));
    for block in &mut fixture.function.blocks {
        for statement in &mut block.statements {
            if let MirStatementKind::Assign { value, .. } = &mut statement.kind
                && let MirValueKind::Operand(MirOperand::Place(place)) = &mut value.kind
                && place.base == MirPlaceBase::Local(MirLocalId(0))
            {
                place.projections.insert(0, MirProjection::Field(field));
            }
        }
    }
    let mut validation = MirValidationContext::new(&fixture.types);
    validation
        .struct_fields
        .entry(class)
        .or_default()
        .insert(field, fixture.tensor_ty);
    let maps = lane_write_maps(
        &fixture.function,
        &validation,
        &fixture.signature,
        MirLocalId(1),
    )
    .expect("a read-only class field needs no write map");
    assert_eq!(maps.len(), 1);
    assert_eq!(maps[0].binding, fixture.signature.output.binding);
}

#[test]
fn indexed_class_field_stores_and_aliases_are_refused() {
    use radix_types::{DefId, Type};
    let field = radix_lexer::Symbol(42);
    for alias_kind in 0..3 {
        let mut fixture = fixture(false);
        let class = DefId(900);
        let class_ty = MirType::semantic(fixture.types.intern(Type::Struct(class)));
        fixture.function.params[1].ty = class_ty;
        fixture.signature.output.class_origin = Some(MirClassResourceOrigin::TensorField(field));
        if alias_kind != 0 {
            let alias = MirLocalId(3);
            let alias_ty = if alias_kind == 1 {
                class_ty
            } else {
                fixture.tensor_ty
            };
            let mut source = MirPlace::local(MirLocalId(1));
            if alias_kind == 2 {
                source.projections.push(MirProjection::Field(field));
            }
            fixture.function.locals.push(MirLocal {
                id: alias,
                name: None,
                ty: alias_ty,
                mutable: false,
                span: Span::default(),
            });
            fixture.function.blocks[2].statements.insert(
                0,
                assign(
                    MirPlace::local(alias),
                    MirValueId(20),
                    alias_ty,
                    MirValueKind::Operand(MirOperand::Place(source)),
                ),
            );
        }
        for block in [3, 4] {
            let MirStatementKind::Assign { place, .. } = &mut fixture.function.blocks[block]
                .statements
                .last_mut()
                .unwrap()
                .kind
            else {
                unreachable!()
            };
            if alias_kind != 2 {
                place.projections.insert(0, MirProjection::Field(field));
            }
            if alias_kind != 0 {
                place.base = MirPlaceBase::Local(MirLocalId(3));
            }
        }
        let mut validation = MirValidationContext::new(&fixture.types);
        validation
            .struct_fields
            .entry(class)
            .or_default()
            .insert(field, fixture.tensor_ty);
        assert!(
            lane_write_maps(
                &fixture.function,
                &validation,
                &fixture.signature,
                MirLocalId(0)
            )
            .is_none()
        );
    }
}

#[test]
fn an_indexed_store_through_a_mutated_alias_refuses_the_write_map() {
    let mut fixture = fixture(false);
    let alias = MirLocalId(3);
    fixture.function.locals.push(MirLocal {
        id: alias,
        name: None,
        ty: fixture.tensor_ty,
        mutable: false,
        span: Span::default(),
    });
    fixture.function.blocks[2].statements.insert(
        0,
        assign(
            MirPlace::local(alias),
            MirValueId(20),
            fixture.tensor_ty,
            MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        ),
    );
    for block in [3, 4] {
        let store = fixture.function.blocks[block]
            .statements
            .iter_mut()
            .find(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { place, .. }
                        if matches!(place.base, MirPlaceBase::Local(MirLocalId(1)))
                )
            })
            .expect("output lane store");
        let MirStatementKind::Assign { place, .. } = &mut store.kind else {
            unreachable!("filtered output store")
        };
        place.base = MirPlaceBase::Local(alias);
    }
    let validation = MirValidationContext::new(&fixture.types);
    assert!(
        lane_write_maps(
            &fixture.function,
            &validation,
            &fixture.signature,
            MirLocalId(0),
        )
        .is_none()
    );
}

#[test]
fn an_unanalysed_call_receiving_a_writable_output_alias_refuses_the_write_map() {
    let mut fixture = fixture(false);
    let alias = MirLocalId(3);
    fixture.function.locals.push(MirLocal {
        id: alias,
        name: None,
        ty: fixture.tensor_ty,
        mutable: false,
        span: Span::default(),
    });
    fixture.function.blocks[2].statements.insert(
        0,
        assign(
            MirPlace::local(alias),
            MirValueId(20),
            fixture.tensor_ty,
            MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        ),
    );
    fixture.function.blocks[2].statements.push(MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(99)),
            args: vec![MirOperand::Place(MirPlace::local(alias))],
        },
        span: Span::default(),
    });
    let validation = MirValidationContext::new(&fixture.types);
    assert!(
        lane_write_maps(
            &fixture.function,
            &validation,
            &fixture.signature,
            MirLocalId(0),
        )
        .is_none()
    );
}

#[test]
fn dynamic_read_index_does_not_become_a_bounded_footprint() {
    let fixture = fixture(true);
    assert!(analyze(&fixture).is_none());
}

#[test]
fn non_lane_owned_write_refuses_a_complete_footprint() {
    let mut fixture = fixture(false);
    let body = &mut fixture.function.blocks[3].statements;
    let Some(MirStatement {
        kind: MirStatementKind::Assign { place, .. },
        ..
    }) = body.iter_mut().find(|statement| {
        matches!(
            &statement.kind,
            MirStatementKind::Assign { place, .. }
                if matches!(place.base, MirPlaceBase::Local(MirLocalId(1)))
        )
    })
    else {
        panic!("fixture has an output store");
    };
    place.projections = vec![MirProjection::Index(MirOperand::Temp(MirTempId(2)))];
    assert!(analyze(&fixture).is_none());
}

#[test]
fn an_unanalysed_helper_receiving_an_input_alias_refuses_the_map() {
    let mut fixture = fixture(false);
    let span = Span::default();
    fixture.function.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: fixture.tensor_ty,
        mutable: false,
        span,
    });
    fixture.function.blocks[2].statements.insert(
        0,
        assign(
            MirPlace::local(MirLocalId(3)),
            MirValueId(20),
            fixture.tensor_ty,
            MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
        ),
    );
    fixture.function.blocks[2].statements.push(MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(99)),
            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(3)))],
        },
        span,
    });
    assert!(analyze(&fixture).is_none());
}

#[test]
fn a_non_lane_kernel_has_no_footprint_proof() {
    let mut fixture = fixture(false);
    fixture.function.params[2].mode = MirParamMode::Owned;
    assert!(analyze(&fixture).is_none());
}

#[test]
fn a_mut_only_lane_kernel_has_one_readwrite_storage_binding() {
    let (types, function) = in_place_lane_function();
    let validation = MirValidationContext::new(&types);
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &validation,
        &Interner::new(),
    )
    .expect("mut-only LaneGrid ABI");
    assert_eq!(signature.input.binding, 0);
    assert_eq!(signature.input.access, MirKernelResourceAccess::ReadWrite);
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(signature.output.binding, 0);
    assert_eq!(signature.output.access, MirKernelResourceAccess::ReadWrite);
    assert_eq!(signature.output.source_local, Some(MirLocalId(0)));
    let resources: Vec<_> = signature.resources().collect();
    assert_eq!(resources.len(), 1);
    assert_eq!(resources[0].binding, 0);
    assert_eq!(resources[0].access, MirKernelResourceAccess::ReadWrite);
    let maps = lane_write_maps(&function, &validation, &signature, MirLocalId(0))
        .expect("dense lane write map");
    assert_eq!(maps.len(), 1);
    assert_eq!(maps[0].binding, 0);
    let read_maps = lane_read_maps(&function, &validation, &signature, MirLocalId(0))
        .expect("one-resource lane read map");
    assert_eq!(read_maps.len(), 1);
    assert!(read_maps[0].writes_full_lane_domain);
}

#[test]
fn a_non_lane_single_lane_kernel_keeps_distinct_input_and_output_bindings() {
    let (mut types, mut function) = in_place_lane_function();
    function.params[1].mode = MirParamMode::Owned;
    function.params[1].ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let validation = MirValidationContext::new(&types);
    assert!(MirKernelSignature::is_single_lane_form(
        &function,
        &validation
    ));
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &validation,
        &Interner::new(),
    )
    .expect("ordinary single-lane ABI");
    assert_ne!(signature.input.binding, signature.output.binding);
    assert_eq!(signature.input.source_local, Some(MirLocalId(1)));
    assert_eq!(signature.output.source_local, Some(MirLocalId(0)));
}

fn analyze_identity_sum(
    types: &TypeTable,
    program: &MirProgram,
    signature: &MirKernelSignature,
) -> Option<u32> {
    let validation = MirValidationContext::new(types);
    lane_identity_sum(&program.functions[0], &validation, signature, program)
}

#[test]
fn identity_grid_sum_returns_its_source_binding() {
    let (types, program, signature) = identity_sum_fixture(true, false, false);
    assert_eq!(analyze_identity_sum(&types, &program, &signature), Some(0));
}

#[test]
fn overwriting_a_tensor_extent_invalidates_its_extent_proof() {
    let (types, mut program, signature) = identity_sum_fixture(true, false, false);
    let function = &mut program.functions[0];
    function.blocks[0].statements.insert(
        1,
        assign(
            MirPlace::temp(MirTempId(0)),
            MirValueId(20),
            function.temps[0].ty,
            MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(8))),
        ),
    );
    assert!(analyze_identity_sum(&types, &program, &signature).is_none());
}

#[test]
fn inline_identity_grid_sum_is_admitted_without_a_helper_function() {
    let (types, mut program, signature) = identity_sum_fixture(true, false, false);
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut program.functions[0].blocks[0].statements[1].kind
    else {
        panic!("fixture has a grid sum call");
    };
    let MirIntrinsic::ThreadReduce(thread) = &mut call.intrinsic else {
        panic!("fixture has a filum reduction");
    };
    thread.term_captures = None;
    thread.term_result = thread.term_binder;
    call.args.pop();
    assert_eq!(analyze_identity_sum(&types, &program, &signature), Some(0));
}

#[test]
fn nonidentity_terms_and_helper_effects_are_rejected() {
    let (types, program, signature) = identity_sum_fixture(false, false, false);
    assert!(analyze_identity_sum(&types, &program, &signature).is_none());

    let (types, program, signature) = identity_sum_fixture(true, true, false);
    assert!(analyze_identity_sum(&types, &program, &signature).is_none());
}

#[test]
fn output_store_and_extra_kernel_effects_are_checked() {
    let (types, mut program, signature) = identity_sum_fixture(true, false, false);
    let MirStatementKind::Assign { place, .. } =
        &mut program.functions[0].blocks[0].statements[2].kind
    else {
        panic!("fixture has an output-cell store");
    };
    place.projections = vec![MirProjection::Index(MirOperand::Constant(
        MirConstant::Int(1),
    ))];
    assert!(analyze_identity_sum(&types, &program, &signature).is_none());

    let (types, program, signature) = identity_sum_fixture(true, false, true);
    assert!(analyze_identity_sum(&types, &program, &signature).is_none());
}

#[test]
fn an_unrelated_tensor_temp_index_is_not_silently_ignored() {
    let mut fixture = fixture(false);
    let temp_place = MirPlace {
        base: MirPlaceBase::Temp(MirTempId(11)),
        projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
            MirLocalId(2),
        )))],
    };
    fixture.function.temps.push(MirTemp {
        id: MirTempId(11),
        ty: fixture.tensor_ty,
        span: Span::default(),
    });
    fixture.function.blocks[2].statements.push(assign(
        MirPlace::temp(MirTempId(12)),
        MirValueId(30),
        fixture.scalar_ty,
        MirValueKind::Operand(MirOperand::Place(temp_place)),
    ));
    fixture.function.temps.push(MirTemp {
        id: MirTempId(12),
        ty: fixture.scalar_ty,
        span: Span::default(),
    });
    assert!(analyze(&fixture).is_none());
}

struct RankNFixture {
    types: TypeTable,
    function: MirFunction,
    signature: MirKernelSignature,
}

/// Build a rank-N stencil kernel over literal `[dims]` i32 tensors: one flat
/// lane iteration read, one composite read per `read_deltas` tuple (per-axis
/// deltas beyond the rank are ignored), and a full-domain `ProvenIndex` write
/// at the canonical coordinates. `generic_axis` interns that axis as a size
/// parameter instead of a literal extent; `literal_axis` replaces the first
/// read's coordinate on that axis with the literal zero, the absolute-position
/// form the analysis must refuse.
fn rank_n_fixture(
    dims: &[u64],
    generic_axis: Option<usize>,
    literal_axis: Option<usize>,
    read_deltas: &[(i64, i64, i64)],
) -> RankNFixture {
    struct Builder {
        temps: Vec<MirTemp>,
        body: Vec<MirStatement>,
        next_temp: u32,
        next_value: u32,
        scalar_ty: MirType,
        span: Span,
    }

    impl Builder {
        fn temp(&mut self, kind: MirValueKind) -> MirTempId {
            let id = MirTempId(self.next_temp);
            self.next_temp += 1;
            let value_id = MirValueId(self.next_value);
            self.next_value += 1;
            self.temps.push(MirTemp {
                id,
                ty: self.scalar_ty,
                span: self.span,
            });
            self.body
                .push(assign(MirPlace::temp(id), value_id, self.scalar_ty, kind));
            id
        }

        fn binary(&mut self, op: MirBinOp, lhs: MirOperand, rhs: MirOperand) -> MirTempId {
            self.temp(MirValueKind::Binary { op, lhs, rhs })
        }

        /// One composite index over `coords` with per-axis `deltas`, or the
        /// literal zero on `literal_axis`.
        fn composite(
            &mut self,
            dims: &[u64],
            coords: &[MirTempId],
            deltas: &[i64],
            literal_axis: Option<usize>,
        ) -> MirOperand {
            let coordinate = |builder: &mut Builder, axis: usize| -> MirOperand {
                if literal_axis == Some(axis) {
                    return MirOperand::Constant(MirConstant::Int(0));
                }
                match deltas.get(axis).copied().unwrap_or(0) {
                    0 => MirOperand::Temp(coords[axis]),
                    delta => {
                        let offset = i64::try_from(delta.unsigned_abs()).expect("small delta");
                        let op = if delta > 0 {
                            MirBinOp::Add
                        } else {
                            MirBinOp::Sub
                        };
                        MirOperand::Temp(builder.binary(
                            op,
                            MirOperand::Temp(coords[axis]),
                            MirOperand::Constant(MirConstant::Int(offset)),
                        ))
                    }
                }
            };
            let mut acc = coordinate(self, 0);
            for (axis, dim) in dims.iter().enumerate().skip(1) {
                let extent = i64::try_from(*dim).expect("small extent");
                let next = coordinate(self, axis);
                let scaled = self.binary(
                    MirBinOp::Mul,
                    acc,
                    MirOperand::Constant(MirConstant::Int(extent)),
                );
                acc = MirOperand::Temp(self.binary(MirBinOp::Add, MirOperand::Temp(scaled), next));
            }
            acc
        }
    }

    let mut types = TypeTable::new();
    let scalar = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let scalar_ty = MirType::semantic(scalar);
    let span = Span::default();
    let rank = dims.len();
    let mut dim_ids = Vec::with_capacity(rank);
    for (axis, extent) in dims.iter().enumerate() {
        let id = if generic_axis == Some(axis) {
            types.intern_index(IndexExpr::Param(radix_lexer::Symbol(
                200 + u32::try_from(axis).expect("small axis"),
            )))
        } else {
            types.intern_index(IndexExpr::Literal(*extent))
        };
        dim_ids.push(id);
    }
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(scalar, shape));
    let input = MirLocalId(0);
    let output = MirLocalId(1);
    let lane = MirLocalId(2);
    let lane_operand = MirOperand::Place(MirPlace::local(lane));
    let product: u64 = dims.iter().product();

    let mut builder = Builder {
        temps: Vec::new(),
        body: Vec::new(),
        next_temp: 0,
        next_value: 0,
        scalar_ty,
        span,
    };

    // Canonical per-axis coordinates, built in the lowering's division order.
    let mut coords: Vec<MirTempId> = Vec::new();
    for axis in 0..rank {
        let mut base = lane_operand.clone();
        for later in (axis + 1..rank).rev() {
            let extent = i64::try_from(dims[later]).expect("small extent");
            base = MirOperand::Temp(builder.binary(
                MirBinOp::Div,
                base,
                MirOperand::Constant(MirConstant::Int(extent)),
            ));
        }
        if axis > 0 {
            let extent = i64::try_from(dims[axis]).expect("small extent");
            base = MirOperand::Temp(builder.binary(
                MirBinOp::Mod,
                base,
                MirOperand::Constant(MirConstant::Int(extent)),
            ));
        }
        let coord = match base {
            MirOperand::Temp(temp) => temp,
            other => builder.temp(MirValueKind::Operand(other)),
        };
        coords.push(coord);
    }

    for deltas in read_deltas {
        let tuple = [deltas.0, deltas.1, deltas.2];
        let acc = builder.composite(dims, &coords, &tuple, literal_axis);
        builder.temp(MirValueKind::Operand(MirOperand::Place(indexed(
            input, acc,
        ))));
    }
    builder.temp(MirValueKind::Operand(MirOperand::Place(indexed(
        input,
        lane_operand.clone(),
    ))));
    let write_index = builder.composite(dims, &coords, &[], None);
    let value_id = MirValueId(builder.next_value);
    builder.next_value += 1;
    builder.body.push(assign(
        MirPlace {
            base: MirPlaceBase::Local(output),
            projections: vec![MirProjection::ProvenIndex(write_index)],
        },
        value_id,
        scalar_ty,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
    ));

    let total = i64::try_from(product).expect("small extent product");
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: input,
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: output,
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: lane,
                name: None,
                ty: scalar_ty,
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: Vec::new(),
        temps: builder.temps,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![assign(
                    MirPlace::temp(MirTempId(u32::MAX - 1)),
                    MirValueId(builder.next_value),
                    scalar_ty,
                    MirValueKind::Binary {
                        op: MirBinOp::GtEq,
                        lhs: lane_operand,
                        rhs: MirOperand::Constant(MirConstant::Int(total)),
                    },
                )],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(u32::MAX - 1)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: builder.body,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
        ],
        return_ty: scalar_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: scalar_ty,
            element_count: product,
            source_local: Some(input),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty: scalar_ty,
            element_count: product,
            source_local: Some(output),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    RankNFixture {
        types,
        function,
        signature,
    }
}

fn analyze_rank_n(fixture: &RankNFixture) -> Option<Vec<LaneReadMap>> {
    let validation = MirValidationContext::new(&fixture.types);
    lane_read_maps(
        &fixture.function,
        &validation,
        &fixture.signature,
        MirLocalId(1),
    )
}

#[test]
fn rank_two_stencil_offsets_form_the_linear_envelope() {
    let fixture = rank_n_fixture(
        &[9, 13],
        None,
        None,
        &[(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0)],
    );
    let maps = analyze_rank_n(&fixture).expect("rank-two stencil reduces to linear offsets");
    let input = maps.iter().find(|map| map.binding == 0).expect("input map");
    assert_eq!(input.min_offset, Some(-13));
    assert_eq!(input.max_offset, Some(13));
    let output = maps
        .iter()
        .find(|map| map.binding == 1)
        .expect("output map");
    assert_eq!(output.min_offset, None);
    assert_eq!(output.max_offset, None);
    assert!(output.writes_full_lane_domain);
}

#[test]
fn rank_three_stencil_offsets_combine_axis_strides() {
    // [r + 1, c - 1, d + 2] over [2, 3, 5] is +15 - 5 + 2 = +12; the mirrored
    // read is -12.
    let fixture = rank_n_fixture(&[2, 3, 5], None, None, &[(1, -1, 2), (-1, 1, -2)]);
    let maps = analyze_rank_n(&fixture).expect("rank-three stencil reduces to linear offsets");
    let input = maps.iter().find(|map| map.binding == 0).expect("input map");
    assert_eq!(input.min_offset, Some(-12));
    assert_eq!(input.max_offset, Some(12));
}

#[test]
fn a_flat_lane_iteration_read_is_offset_zero_at_any_rank() {
    let fixture = rank_n_fixture(&[9, 13], None, None, &[]);
    let maps = analyze_rank_n(&fixture).expect("the iteration read alone is a footprint");
    let input = maps.iter().find(|map| map.binding == 0).expect("input map");
    assert_eq!(input.min_offset, Some(0));
    assert_eq!(input.max_offset, Some(0));
}

#[test]
fn literal_axis_coordinates_are_absolute_positions_and_refuse_the_result() {
    for literal_axis in [Some(0), Some(1)] {
        let fixture = rank_n_fixture(&[9, 13], None, literal_axis, &[(0, 0, 0)]);
        assert!(
            analyze_rank_n(&fixture).is_none(),
            "a literal coordinate on axis {literal_axis:?} is not a lane-relative offset"
        );
    }
}

#[test]
fn a_generic_extent_cannot_form_a_constant_envelope() {
    let fixture = rank_n_fixture(&[9, 13], Some(1), None, &[(-1, 0, 0)]);
    assert!(analyze_rank_n(&fixture).is_none(), "generic extents refuse");
}
