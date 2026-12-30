//! Unit tests for `kernel_shift_view`: whole-tensor elementwise shift-view
//! admission, `device::safe` integration, and named refusals for unsupported
//! policies, unbounded shifts (`coalesce`), non-constant offsets, non-elementwise
//! consumers, and lane-kernel whole-view reads.

use crate::kernel_shift_view::{
    ShiftViewEdge, ShiftViewErrorKind, resolve_kernel_shift_views, whole_tensor_shift_views,
};
use crate::shape_fold_error::{ShapeFoldError, ShapeFoldKind};
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirBuiltinEdgePolicy, MirCollectionOp, MirConstant, MirDeviceContext,
    MirDeviceRole, MirEdgePolicy, MirFunction, MirFunctionId, MirIntrinsic, MirKernelShaderStage,
    MirLiftOp, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirUnOp, MirValidationContext, MirValue, MirValueId,
    MirValueKind, ValidatedMir, classify_device_safe_for_target_entry,
};
use radix_lexer::Span;
use radix_types::{IndexExpr, IntPolicy, Lowerability, NumericWidth, Primitive, TypeTable};

fn tensor_f32(types: &mut TypeTable, dims: &[u64]) -> MirType {
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim_ids: Vec<_> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.tensor_with_shape(elem, shape))
}

fn shifted_tensor_f32(types: &mut TypeTable, dims: &[u64]) -> MirType {
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let opt = types.option(elem);
    let dim_ids: Vec<_> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.tensor_with_shape(opt, shape))
}

fn int_list(types: &mut TypeTable) -> MirType {
    let int_ty = types.primitive(Primitive::Int);
    MirType::semantic(types.array(int_ty))
}

fn make_param(id: u32, ty: MirType, mode: MirParamMode) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode,
        span: Span::default(),
    }
}

fn make_local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: Span::default(),
    }
}

fn make_temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: Span::default(),
    }
}

fn construct_offsets(dest: u32, list_ty: MirType, offsets: &[MirOperand]) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(dest)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list_ty,
                fields: MirAggregateFields::Ordered(
                    offsets
                        .iter()
                        .cloned()
                        .map(MirAggregateItem::Operand)
                        .collect(),
                ),
            },
        },
        span: Span::default(),
    }
}

fn shift_call(dest: u32, src: MirOperand, offsets: MirOperand, tensor: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(dest))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorShift),
                args: vec![src, offsets],
                return_ty: tensor,
            },
        },
        span: Span::default(),
    }
}

fn edge_call(
    dest: u32,
    shifted: MirOperand,
    policy: MirEdgePolicy,
    tensor: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(dest))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TensorEdgePolicy(policy),
                args: vec![shifted],
                return_ty: tensor,
            },
        },
        span: Span::default(),
    }
}

fn lift_call(dest: u32, op: MirLiftOp, args: Vec<MirOperand>, return_ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(dest))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TensorLift(op),
                args,
                return_ty,
            },
        },
        span: Span::default(),
    }
}

fn assign_operand(
    place: MirPlace,
    operand: MirOperand,
    ty: MirType,
    value_id: u32,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(value_id),
                kind: MirValueKind::Operand(operand),
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn base_kernel(
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    statements: Vec<MirStatement>,
    return_ty: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: Span::default(),
    }
}

/// Build the prior work repro:
/// `dst ⇇ (src.shift([0, 1]).edge<via policy>() - src.shift([0, -1]).edge<via policy>()) * 0.5`.
fn diff_stencil_fixture(policy: MirEdgePolicy) -> (MirFunction, TypeTable) {
    let mut types = TypeTable::new();
    let tensor = tensor_f32(&mut types, &[4, 6]);
    let shifted_tensor = shifted_tensor_f32(&mut types, &[4, 6]);
    let list_ty = int_list(&mut types);
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let neg_one = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(3)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Unary {
                    op: MirUnOp::Neg,
                    operand: MirOperand::Constant(MirConstant::Int(1)),
                },
                ty: int_ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };

    let statements = vec![
        construct_offsets(
            0,
            list_ty,
            &[
                MirOperand::Constant(MirConstant::Int(0)),
                MirOperand::Constant(MirConstant::Int(1)),
            ],
        ),
        shift_call(
            1,
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Temp(MirTempId(0)),
            shifted_tensor,
        ),
        edge_call(2, MirOperand::Temp(MirTempId(1)), policy.clone(), tensor),
        neg_one,
        construct_offsets(
            4,
            list_ty,
            &[
                MirOperand::Constant(MirConstant::Int(0)),
                MirOperand::Temp(MirTempId(3)),
            ],
        ),
        shift_call(
            5,
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Temp(MirTempId(4)),
            shifted_tensor,
        ),
        edge_call(6, MirOperand::Temp(MirTempId(5)), policy, tensor),
        lift_call(
            7,
            MirLiftOp::Sub,
            vec![
                MirOperand::Temp(MirTempId(2)),
                MirOperand::Temp(MirTempId(6)),
            ],
            tensor,
        ),
        lift_call(
            8,
            MirLiftOp::Mul,
            vec![
                MirOperand::Temp(MirTempId(7)),
                MirOperand::Constant(MirConstant::Float(0.5)),
            ],
            tensor,
        ),
        assign_operand(
            MirPlace::local(MirLocalId(1)),
            MirOperand::Temp(MirTempId(8)),
            tensor,
            1,
        ),
    ];

    let function = base_kernel(
        vec![
            make_param(0, tensor, MirParamMode::Owned),
            make_param(1, tensor, MirParamMode::MutRef),
        ],
        vec![make_local(0, tensor), make_local(1, tensor)],
        vec![
            make_temp(0, list_ty),
            make_temp(1, shifted_tensor),
            make_temp(2, tensor),
            make_temp(3, int_ty),
            make_temp(4, list_ty),
            make_temp(5, shifted_tensor),
            make_temp(6, tensor),
            make_temp(7, tensor),
            make_temp(8, tensor),
        ],
        statements,
        vacuum,
    );
    (function, types)
}

#[test]
fn whole_tensor_shift_view_clamp_and_wrap_accepted_and_device_safe() {
    for (policy, expected_edge) in [
        (
            MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
            ShiftViewEdge::Clamp,
        ),
        (
            MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Wrap),
            ShiftViewEdge::Wrap,
        ),
    ] {
        let (mut function, types) = diff_stencil_fixture(policy);
        function.source = Some(radix_types::DefId(0));
        let validation = MirValidationContext::new(&types);
        let resolved = resolve_kernel_shift_views(&function, &validation)
            .expect("clamp/wrap whole-tensor shift stencil resolves cleanly");
        assert!(
            resolved.is_none(),
            "whole-tensor shift stencil with no view extents keeps its MIR for elementwise lowering"
        );
        let views = whole_tensor_shift_views(&function, &validation)
            .expect("whole_tensor_shift_views succeeds")
            .expect("two shift views found");
        assert_eq!(views.len(), 2);
        assert_eq!(views[0].base, MirLocalId(0));
        assert_eq!(views[0].offsets, vec![0, 1]);
        assert_eq!(views[0].edge, expected_edge);
        assert_eq!(views[0].result, MirPlaceBase::Temp(MirTempId(2)));
        assert_eq!(views[0].shifted, MirPlaceBase::Temp(MirTempId(1)));
        assert_eq!(
            views[0].offset_storage,
            vec![MirPlaceBase::Temp(MirTempId(0))]
        );
        assert_eq!(views[1].offsets, vec![0, -1]);
        assert_eq!(views[1].edge, expected_edge);
        assert_eq!(views[1].result, MirPlaceBase::Temp(MirTempId(6)));
        assert_eq!(
            views[1].offset_storage,
            vec![
                MirPlaceBase::Temp(MirTempId(4)),
                MirPlaceBase::Temp(MirTempId(3)),
            ]
        );

        let program = MirProgram {
            functions: vec![function],
        };
        let validated =
            ValidatedMir::new(program, validation).expect("whole-tensor shift stencil validates");
        let mut roles = handroll::FxHashMap::default();
        roles.insert(radix_types::DefId(0), MirDeviceRole::Kernel);
        let mut device = MirDeviceContext::from_hir_roles(roles);
        device.attach_program(validated.program());
        assert_eq!(
            classify_device_safe_for_target_entry(&validated, &device),
            Lowerability::Capable,
            "validated whole-tensor shift stencil passes classify_device_safe"
        );
    }
}

#[test]
fn whole_tensor_direct_shift_view_copy_into_accepted() {
    let mut types = TypeTable::new();
    let tensor = tensor_f32(&mut types, &[4, 6]);
    let list_ty = int_list(&mut types);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let function = base_kernel(
        vec![
            make_param(0, tensor, MirParamMode::Owned),
            make_param(1, tensor, MirParamMode::MutRef),
        ],
        vec![make_local(0, tensor), make_local(1, tensor)],
        vec![
            make_temp(0, list_ty),
            make_temp(1, tensor),
            make_temp(2, tensor),
        ],
        vec![
            construct_offsets(
                0,
                list_ty,
                &[
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
            ),
            shift_call(
                1,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Temp(MirTempId(0)),
                tensor,
            ),
            edge_call(
                2,
                MirOperand::Temp(MirTempId(1)),
                MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
                tensor,
            ),
            assign_operand(
                MirPlace::local(MirLocalId(1)),
                MirOperand::Temp(MirTempId(2)),
                tensor,
                0,
            ),
        ],
        vacuum,
    );
    let validation = MirValidationContext::new(&types);
    assert!(resolve_kernel_shift_views(&function, &validation).is_ok());
    let views = whole_tensor_shift_views(&function, &validation)
        .expect("direct copy-into shift view validates")
        .expect("one shift view found");
    assert_eq!(views.len(), 1);
    assert_eq!(views[0].offsets, vec![0, 1]);
}

#[test]
fn whole_tensor_shift_view_refuses_reflect_and_custom_policies() {
    let (reflect_fn, types) =
        diff_stencil_fixture(MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Reflect));
    let validation = MirValidationContext::new(&types);
    let err = resolve_kernel_shift_views(&reflect_fn, &validation)
        .expect_err("reflect edge policy must stay refused");
    assert_eq!(err.kind, ShiftViewErrorKind::UnsupportedPolicy);
    assert_eq!(
        ShapeFoldError::from(err).kind,
        ShapeFoldKind::NotDeviceMaterializable
    );

    let (custom_fn, types) = diff_stencil_fixture(MirEdgePolicy::Custom {
        policy_def: radix_types::DefId(1),
        remap: MirFunctionId(1),
        transform: None,
    });
    let validation = MirValidationContext::new(&types);
    let err = resolve_kernel_shift_views(&custom_fn, &validation)
        .expect_err("custom edge policy must stay refused");
    assert_eq!(err.kind, ShiftViewErrorKind::UnsupportedPolicy);
}

#[test]
fn whole_tensor_shift_view_refuses_unbounded_coalesce() {
    let mut types = TypeTable::new();
    let tensor = tensor_f32(&mut types, &[4, 6]);
    let list_ty = int_list(&mut types);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let function = base_kernel(
        vec![
            make_param(0, tensor, MirParamMode::Owned),
            make_param(1, tensor, MirParamMode::MutRef),
        ],
        vec![make_local(0, tensor), make_local(1, tensor)],
        vec![
            make_temp(0, list_ty),
            make_temp(1, tensor),
            make_temp(2, tensor),
        ],
        vec![
            construct_offsets(
                0,
                list_ty,
                &[
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
            ),
            shift_call(
                1,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Temp(MirTempId(0)),
                tensor,
            ),
            lift_call(
                2,
                MirLiftOp::Coalesce,
                vec![
                    MirOperand::Temp(MirTempId(1)),
                    MirOperand::Constant(MirConstant::Float(0.0)),
                ],
                tensor,
            ),
            assign_operand(
                MirPlace::local(MirLocalId(1)),
                MirOperand::Temp(MirTempId(2)),
                tensor,
                0,
            ),
        ],
        vacuum,
    );
    let validation = MirValidationContext::new(&types);
    let err = resolve_kernel_shift_views(&function, &validation)
        .expect_err("unbounded coalesce shift must stay refused");
    assert_eq!(err.kind, ShiftViewErrorKind::UnboundedShift);
}

#[test]
fn whole_tensor_shift_view_refuses_non_constant_offsets() {
    let mut types = TypeTable::new();
    let tensor = tensor_f32(&mut types, &[4, 6]);
    let list_ty = int_list(&mut types);
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let function = base_kernel(
        vec![
            make_param(0, tensor, MirParamMode::Owned),
            make_param(1, int_ty, MirParamMode::Owned),
            make_param(2, tensor, MirParamMode::MutRef),
        ],
        vec![
            make_local(0, tensor),
            make_local(1, int_ty),
            make_local(2, tensor),
        ],
        vec![
            make_temp(0, list_ty),
            make_temp(1, tensor),
            make_temp(2, tensor),
        ],
        vec![
            construct_offsets(
                0,
                list_ty,
                &[
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
            ),
            shift_call(
                1,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Temp(MirTempId(0)),
                tensor,
            ),
            edge_call(
                2,
                MirOperand::Temp(MirTempId(1)),
                MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
                tensor,
            ),
            assign_operand(
                MirPlace::local(MirLocalId(2)),
                MirOperand::Temp(MirTempId(2)),
                tensor,
                0,
            ),
        ],
        vacuum,
    );
    let validation = MirValidationContext::new(&types);
    let err = resolve_kernel_shift_views(&function, &validation)
        .expect_err("non-constant shift offsets must stay refused");
    assert_eq!(err.kind, ShiftViewErrorKind::InvalidShape);
}

#[test]
fn whole_tensor_shift_view_refuses_recipe_consumer_and_lane_whole_read() {
    let mut types = TypeTable::new();
    let tensor = tensor_f32(&mut types, &[4, 4]);
    let list_ty = int_list(&mut types);
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    // Recipe op (TensorTranspose) consuming a shift view must stay refused.
    let transpose_fn = base_kernel(
        vec![
            make_param(0, tensor, MirParamMode::Owned),
            make_param(1, tensor, MirParamMode::MutRef),
        ],
        vec![make_local(0, tensor), make_local(1, tensor)],
        vec![
            make_temp(0, list_ty),
            make_temp(1, tensor),
            make_temp(2, tensor),
            make_temp(3, tensor),
        ],
        vec![
            construct_offsets(
                0,
                list_ty,
                &[
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
            ),
            shift_call(
                1,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Temp(MirTempId(0)),
                tensor,
            ),
            edge_call(
                2,
                MirOperand::Temp(MirTempId(1)),
                MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
                tensor,
            ),
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(3))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                        args: vec![MirOperand::Temp(MirTempId(2))],
                        return_ty: tensor,
                    },
                },
                span: Span::default(),
            },
            assign_operand(
                MirPlace::local(MirLocalId(1)),
                MirOperand::Temp(MirTempId(3)),
                tensor,
                0,
            ),
        ],
        vacuum,
    );
    let validation = MirValidationContext::new(&types);
    let err = resolve_kernel_shift_views(&transpose_fn, &validation)
        .expect_err("recipe consumer of a shift view must stay refused");
    assert_eq!(err.kind, ShiftViewErrorKind::UnsupportedUse);

    // Lane kernel doing a whole-view write into dst must stay refused.
    let lane_fn = base_kernel(
        vec![
            make_param(0, tensor, MirParamMode::Owned),
            make_param(1, tensor, MirParamMode::MutRef),
            make_param(2, u32_ty, MirParamMode::Lane),
        ],
        vec![
            make_local(0, tensor),
            make_local(1, tensor),
            make_local(2, u32_ty),
        ],
        vec![
            make_temp(0, list_ty),
            make_temp(1, tensor),
            make_temp(2, tensor),
        ],
        vec![
            construct_offsets(
                0,
                list_ty,
                &[
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
            ),
            shift_call(
                1,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Temp(MirTempId(0)),
                tensor,
            ),
            edge_call(
                2,
                MirOperand::Temp(MirTempId(1)),
                MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
                tensor,
            ),
            assign_operand(
                MirPlace::local(MirLocalId(1)),
                MirOperand::Temp(MirTempId(2)),
                tensor,
                0,
            ),
        ],
        vacuum,
    );
    let err = resolve_kernel_shift_views(&lane_fn, &validation)
        .expect_err("whole-view read inside a lane kernel must stay refused");
    assert_eq!(err.kind, ShiftViewErrorKind::UnsupportedUse);
}

/// The `MirConstant::Int` payloads minted as plain operand assignments.
fn minted_constants(statements: &[MirStatement]) -> Vec<i64> {
    statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign {
                value:
                    MirValue {
                        kind: MirValueKind::Operand(operand),
                        ..
                    },
                ..
            } => match operand {
                MirOperand::Constant(MirConstant::Int(value)) => Some(*value),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn clamp_offset_magnitude_survives_to_the_index_arithmetic_constant() {
    let offset: i64 = 2_500_000_000;
    let extent = MirOperand::Constant(MirConstant::Int(3_000_000_000));
    let coordinate = MirOperand::Constant(MirConstant::Int(7));

    // A machine-width index carries the full magnitude up to the u32 extent
    // range: capping at the old 32-bit-signed limit truncated the coordinate
    // whenever the axis extent exceeded 2^31-1.
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    for edge in [ShiftViewEdge::Clamp] {
        let mut rewriter = super::Rewriter {
            coordinates: Vec::new(),
            next_temp: 0,
            next_value: 0,
            new_temps: Vec::new(),
            validation: &MirValidationContext::new(&types),
        };
        let mut out = Vec::new();
        let _moved = rewriter.moved_coordinate(
            &mut out,
            edge,
            coordinate.clone(),
            &extent,
            offset,
            int_ty.clone(),
            Span::default(),
        );
        assert!(minted_constants(&out).contains(&offset));
    }

    // A magnitude above the u32 extent range clamps to u32::MAX: the shapes
    // saturate against the extent, so the moved coordinate is unchanged.
    let mut rewriter = super::Rewriter {
        coordinates: Vec::new(),
        next_temp: 0,
        next_value: 0,
        new_temps: Vec::new(),
        validation: &MirValidationContext::new(&types),
    };
    let mut out = Vec::new();
    let _moved = rewriter.moved_coordinate(
        &mut out,
        ShiftViewEdge::Clamp,
        coordinate,
        &extent,
        9_000_000_000,
        int_ty,
        Span::default(),
    );
    assert!(minted_constants(&out).contains(&i64::from(u32::MAX)));

    // A 32-bit index arithmetic type caps at its own bound: its representable
    // extents cap there too, so the saturation lands on the same element.
    let mut types = TypeTable::new();
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let mut rewriter = super::Rewriter {
        coordinates: Vec::new(),
        next_temp: 0,
        next_value: 0,
        new_temps: Vec::new(),
        validation: &MirValidationContext::new(&types),
    };
    let mut out = Vec::new();
    let _moved = rewriter.moved_coordinate(
        &mut out,
        ShiftViewEdge::Clamp,
        MirOperand::Constant(MirConstant::Int(0)),
        &MirOperand::Constant(MirConstant::Int(100)),
        offset,
        i32_ty,
        Span::default(),
    );
    assert!(minted_constants(&out).contains(&i64::from(i32::MAX)));
}

/// Build the lane-kernel form of the rank-1 literal-extent repro:
/// `for from src at [i] thread lane let center { dst[[i]] ← left[[i]] + center }`
/// with `left ← src.shift([-1]).edge<via policy>()` over `tensor<f32, [4]>`.
/// The lane coordinate `i` is presented as a ranged `i32` view
/// (`trapping<i32, 0…3>`), as lowering presents a coordinate over a literal
/// extent; the entry block carries the canonical `lane >= 4` guard whose
/// total covers the grid, so the lane index proof admits the view read.
fn rank1_literal_lane_shift_fixture(policy: MirEdgePolicy) -> (MirFunction, TypeTable) {
    let mut types = TypeTable::new();
    let tensor = tensor_f32(&mut types, &[4]);
    let shifted_tensor = shifted_tensor_f32(&mut types, &[4]);
    let list_ty = int_list(&mut types);
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let ranged_ty =
        MirType::semantic(types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, 0, 3));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let indexed = |base: MirPlaceBase| MirPlace {
        base,
        projections: vec![MirProjection::Index(MirOperand::Temp(MirTempId(3)))],
    };
    let guard = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(6)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op: MirBinOp::GtEq,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    rhs: MirOperand::Constant(MirConstant::Int(4)),
                },
                ty: bool_ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let entry = MirBlock {
        id: MirBlockId(0),
        statements: vec![guard],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Branch {
                condition: MirOperand::Temp(MirTempId(6)),
                then_block: MirBlockId(1),
                else_block: MirBlockId(2),
            },
            span: Span::default(),
        },
        span: Span::default(),
    };
    let exit = MirBlock {
        id: MirBlockId(1),
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    };
    let body = MirBlock {
        id: MirBlockId(2),
        statements: vec![
            construct_offsets(0, list_ty, &[MirOperand::Constant(MirConstant::Int(-1))]),
            shift_call(
                1,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Temp(MirTempId(0)),
                shifted_tensor,
            ),
            edge_call(2, MirOperand::Temp(MirTempId(1)), policy, tensor),
            // The typed lane-coordinate view the read indexes with.
            assign_operand(
                MirPlace::temp(MirTempId(3)),
                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ranged_ty,
                1,
            ),
            assign_operand(
                MirPlace::temp(MirTempId(4)),
                MirOperand::Place(indexed(MirPlaceBase::Local(MirLocalId(0)))),
                f32_ty,
                2,
            ),
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(5)),
                    value: MirValue {
                        id: MirValueId(3),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(indexed(MirPlaceBase::Temp(MirTempId(2)))),
                            rhs: MirOperand::Temp(MirTempId(4)),
                        },
                        ty: f32_ty,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            },
            assign_operand(
                indexed(MirPlaceBase::Local(MirLocalId(1))),
                MirOperand::Temp(MirTempId(5)),
                f32_ty,
                4,
            ),
        ],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    };

    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            make_param(0, tensor, MirParamMode::Owned),
            make_param(1, tensor, MirParamMode::MutRef),
            make_param(2, u32_ty, MirParamMode::Lane),
        ],
        locals: vec![
            make_local(0, tensor),
            make_local(1, tensor),
            make_local(2, u32_ty),
        ],
        temps: vec![
            make_temp(0, list_ty),
            make_temp(1, shifted_tensor),
            make_temp(2, tensor),
            make_temp(3, ranged_ty),
            make_temp(4, f32_ty),
            make_temp(5, f32_ty),
            make_temp(6, bool_ty),
        ],
        blocks: vec![entry, exit, body],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: Span::default(),
    };
    (function, types)
}

#[test]
fn rank1_literal_lane_shift_clamp_and_wrap_revalidate_after_rewrite() {
    for policy in [
        MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Clamp),
        MirEdgePolicy::Builtin(MirBuiltinEdgePolicy::Wrap),
    ] {
        let (function, types) = rank1_literal_lane_shift_fixture(policy);
        let validation = MirValidationContext::new(&types);
        ValidatedMir::new(
            MirProgram {
                functions: vec![function.clone()],
            },
            validation.clone(),
        )
        .expect("the lowered literal-extent lane kernel validates before the rewrite");

        let resolved = resolve_kernel_shift_views(&function, &validation)
            .expect("rank-1 literal lane shift view resolves")
            .expect("the view read is rewritten onto the base parameter");
        ValidatedMir::new(
            MirProgram {
                functions: vec![resolved.clone()],
            },
            validation,
        )
        .expect("rewritten rank-1 literal lane shift revalidates clean");

        // The view read now reads the base parameter at a proven index.
        let retargeted = resolved.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { value, .. }
                        if matches!(
                            &value.kind,
                            MirValueKind::Binary {
                                lhs: MirOperand::Place(place),
                                ..
                            } if place.base == MirPlaceBase::Local(MirLocalId(0))
                                && matches!(
                                    place.projections.first(),
                                    Some(MirProjection::ProvenIndex(_))
                                )
                        )
                )
            })
        });
        assert!(retargeted, "view read must be retargeted onto the base");
    }
}
