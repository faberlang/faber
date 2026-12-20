use crate::AirToMirContext;
use crate::to_mir_program;
use handroll::FxHashMap;
use radix_air::reverse_ad::transform_reverse_ad;
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator,
    AirOriginRole, AirParam, AirProgram, AirTensorOp, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirCollectionOp, MirConstant, MirIntrinsic, MirOperand,
    MirPlaceBase, MirRuntimeCall, MirStatementKind, MirType, MirValidationContext,
    validate_program as validate_mir_program,
};
use radix_types::{
    IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable, i64s_from_literal_index,
};

const GATHER_IDS: [i64; 5] = [2, 0, 2, 1, 2];

fn gather_primal() -> (TypeTable, AirFunction) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let id_ty = types.primitive(Primitive::Int);
    let ids_ty = types.array(id_ty);
    let dim_three = types.intern_index(IndexExpr::Literal(3));
    let dim_two = types.intern_index(IndexExpr::Literal(2));
    let dim_five = types.intern_index(IndexExpr::Literal(5));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![dim_three, dim_two]));
    let gather_shape = types.intern_index(IndexExpr::Tuple(vec![dim_five, dim_two]));
    let table_ty = types.tensor_with_shape(value_ty, table_shape);
    let gather_ty = types.tensor_with_shape(value_ty, gather_shape);
    types.unit();
    types.tuple(vec![table_ty]);

    let mut bindings = Vec::with_capacity(GATHER_IDS.len() + 2);
    let mut id_values = Vec::with_capacity(GATHER_IDS.len());
    for (index, &id) in GATHER_IDS.iter().enumerate() {
        let value = AirValueId(10 + u32::try_from(index).expect("small fixture index"));
        id_values.push(value);
        bindings.push(AirBinding {
            value,
            expr: AirExpr::Literal(AirLiteral::Int(id)),
            ty: id_ty,
            span: crate::test_support::make_span(),
            role: AirOriginRole::Primal,
        });
    }
    let ids_value = AirValueId(100);
    bindings.push(AirBinding {
        value: ids_value,
        expr: AirExpr::Array(id_values),
        ty: ids_ty,
        span: crate::test_support::make_span(),
        role: AirOriginRole::Primal,
    });
    let result_value = AirValueId(101);
    bindings.push(AirBinding {
        value: result_value,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Gather,
            args: vec![AirValueId(0), ids_value],
        },
        ty: gather_ty,
        span: crate::test_support::make_span(),
        role: AirOriginRole::Primal,
    });
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(42),
        name: Symbol(0),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(42),
            name: Some(Symbol(0)),
            ty: table_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: crate::test_support::make_span(),
        }],
        body: AirBlock::new(
            bindings,
            Some(result_value),
            crate::test_support::make_span(),
        ),
        return_ty: gather_ty,
        span: crate::test_support::make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal)
}

fn scatter_add_primal() -> (TypeTable, AirFunction, TypeId) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let id_ty = types.primitive(Primitive::Int);
    let ids_ty = types.array(id_ty);
    let dim_two = types.intern_index(IndexExpr::Literal(2));
    let dim_five = types.intern_index(IndexExpr::Literal(5));
    let destination_shape = types.intern_index(IndexExpr::Tuple(vec![dim_five, dim_two]));
    let updates_shape = types.intern_index(IndexExpr::Tuple(vec![dim_five, dim_two]));
    let destination_ty = types.tensor_with_shape(value_ty, destination_shape);
    let updates_ty = types.tensor_with_shape(value_ty, updates_shape);
    types.unit();
    types.tuple(vec![updates_ty]);

    let mut bindings = Vec::with_capacity(GATHER_IDS.len() + 2);
    let mut id_values = Vec::with_capacity(GATHER_IDS.len());
    for (index, &id) in GATHER_IDS.iter().enumerate() {
        let value = AirValueId(10 + u32::try_from(index).expect("small fixture index"));
        id_values.push(value);
        bindings.push(AirBinding {
            value,
            expr: AirExpr::Literal(AirLiteral::Int(id)),
            ty: id_ty,
            span: crate::test_support::make_span(),
            role: AirOriginRole::Primal,
        });
    }
    let ids_value = AirValueId(100);
    bindings.push(AirBinding {
        value: ids_value,
        expr: AirExpr::Array(id_values),
        ty: ids_ty,
        span: crate::test_support::make_span(),
        role: AirOriginRole::Primal,
    });
    let result_value = AirValueId(101);
    bindings.push(AirBinding {
        value: result_value,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::ScatterAdd,
            args: vec![ids_value, AirValueId(0)],
        },
        ty: destination_ty,
        span: crate::test_support::make_span(),
        role: AirOriginRole::Primal,
    });
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(42),
        name: Symbol(0),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(42),
            name: Some(Symbol(0)),
            ty: updates_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: crate::test_support::make_span(),
        }],
        body: AirBlock::new(
            bindings,
            Some(result_value),
            crate::test_support::make_span(),
        ),
        return_ty: destination_ty,
        span: crate::test_support::make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal, updates_ty)
}

fn intern_u32_id_carriers(types: &mut TypeTable) {
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let dim_five = types.intern_index(IndexExpr::Literal(5));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![dim_five]));
    types.array(u32_ty);
    types.tensor_with_shape(u32_ty, ids_shape);
}

fn scatter_companion(types: &TypeTable, primal: &AirFunction) -> AirFunction {
    let mut names = AirNameAllocator::new();
    transform_reverse_ad(
        primal,
        &mut names,
        types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("Gather reverse-ad transform")
}

fn runtime_calls(function: &radix_mir::MirFunction) -> Vec<&MirRuntimeCall> {
    function.blocks[0]
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call),
            _ => None,
        })
        .collect()
}

#[test]
fn to_mir_gather_materializes_scatter_add_vjp_ids_and_validates() {
    let (mut types, primal, updates_ty) = scatter_add_primal();
    let companion = scatter_companion(&types, &primal);
    let gather = companion
        .body
        .bindings
        .iter()
        .find(|binding| {
            matches!(
                &binding.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Gather,
                    ..
                }
            )
        })
        .expect("ScatterAdd updates VJP Gather binding");
    let AirExpr::TensorOp { args, .. } = &gather.expr else {
        unreachable!("selected Gather binding")
    };
    assert_eq!(args.len(), 2);
    assert!(
        companion.body.bindings.iter().any(|binding| {
            binding.value == args[1] && matches!(&binding.expr, AirExpr::Array(_))
        })
    );
    assert_eq!(gather.ty, updates_ty);
    intern_u32_id_carriers(&mut types);

    let program = AirProgram {
        functions: vec![companion],
    };
    let context = AirToMirContext {
        interner: None,
        types: Some(&types),
        fusion_table: None,
    };
    let mir = to_mir_program(&program, &context).expect("ScatterAdd companion should lower to MIR");
    validate_mir_program(&mir, &MirValidationContext::new(&types))
        .expect("lowered ScatterAdd companion should validate");

    let function = &mir.functions[0];
    let calls = runtime_calls(function);
    let gather_calls: Vec<_> = calls
        .iter()
        .filter(|call| call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGather))
        .collect();
    assert_eq!(gather_calls.len(), 1);
    assert_eq!(gather_calls[0].args.len(), 2);
    assert_eq!(gather_calls[0].return_ty, MirType::semantic(updates_ty));

    let ids_local = match &gather_calls[0].args[1] {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(local) => local,
            _ => panic!("Gather ids operand must be a local"),
        },
        _ => panic!("Gather ids operand must be a local"),
    };
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let ids_mir_local = function
        .locals
        .iter()
        .find(|local| local.id == ids_local)
        .expect("materialized Gather ids local");
    let Type::Tensor(element_ty, ids_shape) = types.get(ids_mir_local.ty.semantic_id()) else {
        panic!("Gather ids local must have tensor type");
    };
    assert_eq!(*element_ty, u32_ty);
    assert_eq!(i64s_from_literal_index(*ids_shape, &types), Some(vec![5]));

    let from_flat: Vec<_> = calls
        .iter()
        .filter(|call| call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat))
        .collect();
    assert_eq!(from_flat.len(), 1);
    assert!(
        function.blocks[0]
            .statements
            .iter()
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall {
                    destination: Some(destination),
                    call,
                } if destination.base == MirPlaceBase::Local(ids_local)
                    && call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)
            ))
    );
}

#[test]
fn to_mir_gather_unresolved_ids_fail_closed_with_named_issue() {
    let (mut types, primal, _) = scatter_add_primal();
    let mut companion = scatter_companion(&types, &primal);
    intern_u32_id_carriers(&mut types);
    let gather = companion
        .body
        .bindings
        .iter_mut()
        .find(|binding| {
            matches!(
                &binding.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Gather,
                    ..
                }
            )
        })
        .expect("generated Gather binding");
    if let AirExpr::TensorOp { args, .. } = &mut gather.expr {
        args[1] = AirValueId(u32::MAX);
    }

    let program = AirProgram {
        functions: vec![companion],
    };
    let context = AirToMirContext {
        interner: None,
        types: Some(&types),
        fusion_table: None,
    };
    let errors = to_mir_program(&program, &context).expect_err("unresolved ids must fail closed");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "air_to_mir_gather_ids_unresolved")
    );
}

#[test]
fn to_mir_scatter_add_materializes_gather_vjp_ids_and_validates() {
    let (mut types, primal) = gather_primal();
    let companion = scatter_companion(&types, &primal);
    assert!(companion.body.bindings.iter().any(|binding| matches!(
        &binding.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::ScatterAdd,
            ..
        }
    )));
    intern_u32_id_carriers(&mut types);

    let program = AirProgram {
        functions: vec![companion],
    };
    let context = AirToMirContext {
        interner: None,
        types: Some(&types),
        fusion_table: None,
    };
    let mir = to_mir_program(&program, &context).expect("Gather companion should lower to MIR");
    validate_mir_program(&mir, &MirValidationContext::new(&types))
        .expect("lowered Gather companion should validate");

    let function = &mir.functions[0];
    let calls = runtime_calls(function);
    let scatter_calls: Vec<_> = calls
        .iter()
        .filter(|call| {
            call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd)
        })
        .collect();
    assert_eq!(scatter_calls.len(), 1);
    assert_eq!(scatter_calls[0].args.len(), 2);

    let from_flat: Vec<_> = calls
        .iter()
        .filter(|call| call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat))
        .collect();
    assert_eq!(from_flat.len(), 1);
    assert_eq!(from_flat[0].args.len(), 3);
    let flat_local = match &from_flat[0].args[1] {
        MirOperand::Place(place) => match place.base {
            MirPlaceBase::Local(local) if place.projections.is_empty() => local,
            _ => panic!("TensorFromFlat flat input must be a local"),
        },
        _ => panic!("TensorFromFlat flat input must be a local"),
    };
    let ids = function.blocks[0]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct {
                destination,
                aggregate,
            } if destination.base == MirPlaceBase::Local(flat_local) => match &aggregate.fields {
                MirAggregateFields::Ordered(items)
                    if aggregate.kind == radix_mir::MirAggregateKind::Array =>
                {
                    Some(
                        items
                            .iter()
                            .map(|item| match item {
                                MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::UInt(value),
                                )) => *value,
                                _ => panic!("ids flat list must contain u32 constants"),
                            })
                            .collect::<Vec<_>>(),
                    )
                }
                _ => None,
            },
            _ => None,
        })
        .expect("TensorFromFlat flat ids construction");
    assert_eq!(ids, vec![2, 0, 2, 1, 2]);
}

#[test]
fn to_mir_scatter_add_unresolved_ids_fail_closed_with_named_issue() {
    let (mut types, primal) = gather_primal();
    let mut companion = scatter_companion(&types, &primal);
    intern_u32_id_carriers(&mut types);
    let scatter = companion
        .body
        .bindings
        .iter_mut()
        .find(|binding| {
            matches!(
                &binding.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::ScatterAdd,
                    ..
                }
            )
        })
        .expect("generated ScatterAdd binding");
    if let AirExpr::TensorOp { args, .. } = &mut scatter.expr {
        args[0] = AirValueId(u32::MAX);
    }

    let program = AirProgram {
        functions: vec![companion],
    };
    let context = AirToMirContext {
        interner: None,
        types: Some(&types),
        fusion_table: None,
    };
    let errors = to_mir_program(&program, &context).expect_err("unresolved ids must fail closed");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "air_to_mir_scatter_add_ids_unresolved")
    );
}

#[test]
fn to_mir_indexed_gather_and_scatter_emit_constants() {
    use radix_air::IndexedScatterPolicy;
    let (types, mut primal) = signed_ids_gather_primal();
    let AirExpr::TensorOp { op, .. } = &mut primal.body.bindings[0].expr else {
        panic!("fixture")
    };
    *op = AirTensorOp::IndexedGather { axis: 0 };
    let mir = lower_and_validate(&types, primal);
    let calls = runtime_calls(&mir.functions[0]);
    let call = calls
        .iter()
        .find(|c| c.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather))
        .unwrap();
    assert!(matches!(
        call.args[2],
        MirOperand::Constant(MirConstant::Int(0))
    ));
    assert_eq!(local_operand(call, 1), 1);

    for (policy, expected) in [
        (IndexedScatterPolicy::Overwrite, 0),
        (IndexedScatterPolicy::Sum, 1),
        (IndexedScatterPolicy::Product, 2),
        (IndexedScatterPolicy::Max, 3),
        (IndexedScatterPolicy::Min, 4),
    ] {
        let (types, mut primal) = signed_ids_gather_primal();
        let destination = primal.params[0].clone();
        let updates_ty = primal.return_ty;
        let mut updates = destination.clone();
        updates.value = AirValueId(2);
        updates.ty = updates_ty;
        primal.params.push(updates);
        primal.return_ty = destination.ty;
        let binding = &mut primal.body.bindings[0];
        binding.ty = destination.ty;
        binding.expr = AirExpr::TensorOp {
            op: AirTensorOp::IndexedScatter { axis: 0, policy },
            args: vec![AirValueId(0), AirValueId(1), AirValueId(2)],
        };
        let mir = lower_and_validate(&types, primal);
        let calls = runtime_calls(&mir.functions[0]);
        let call = calls
            .iter()
            .find(|c| {
                c.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter)
            })
            .unwrap();
        assert!(matches!(
            call.args[3],
            MirOperand::Constant(MirConstant::Int(0))
        ));
        assert!(
            matches!(call.args[4], MirOperand::Constant(MirConstant::Int(value)) if value == expected)
        );
        assert_eq!(local_operand(call, 2), 2);
    }
}

#[test]
fn to_mir_indexed_axis_one_gather_vjp_is_scatter_sum() {
    let (mut types, mut primal) = signed_ids_gather_primal();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let five = types.intern_index(IndexExpr::Literal(5));
    let source_shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let output_shape = types.intern_index(IndexExpr::Tuple(vec![two, five]));
    let source_ty = types.tensor_with_shape(element, source_shape);
    let output_ty = types.tensor_with_shape(element, output_shape);
    types.unit();
    types.tuple(vec![source_ty, primal.params[1].ty]);
    primal.params[0].ty = source_ty;
    primal.return_ty = output_ty;
    primal.body.bindings[0].ty = output_ty;
    let AirExpr::TensorOp { op, .. } = &mut primal.body.bindings[0].expr else {
        panic!("fixture")
    };
    *op = AirTensorOp::IndexedGather { axis: 1 };
    let companion = scatter_companion(&types, &primal);
    let mir = lower_and_validate(&types, companion);
    let calls = runtime_calls(&mir.functions[0]);
    let gather = calls
        .iter()
        .find(|c| c.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedGather))
        .unwrap();
    assert!(matches!(
        gather.args[2],
        MirOperand::Constant(MirConstant::Int(1))
    ));
    let scatter = calls
        .iter()
        .find(|c| c.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter))
        .unwrap();
    assert!(matches!(
        scatter.args[3],
        MirOperand::Constant(MirConstant::Int(1))
    ));
    assert!(matches!(
        scatter.args[4],
        MirOperand::Constant(MirConstant::Int(1))
    ));
}

#[test]
fn to_mir_indexed_invalid_axis_still_fails_mir_validation() {
    let (types, mut primal) = signed_ids_gather_primal();
    let AirExpr::TensorOp { op, .. } = &mut primal.body.bindings[0].expr else {
        panic!("fixture")
    };
    *op = AirTensorOp::IndexedGather { axis: 2 };
    let context = AirToMirContext {
        interner: None,
        types: Some(&types),
        fusion_table: None,
    };
    let mir = to_mir_program(
        &AirProgram {
            functions: vec![primal],
        },
        &context,
    )
    .unwrap();
    assert!(validate_mir_program(&mir, &MirValidationContext::new(&types)).is_err());
}

fn signed_ids_gather_primal() -> (TypeTable, AirFunction) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let id_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let dim_three = types.intern_index(IndexExpr::Literal(3));
    let dim_two = types.intern_index(IndexExpr::Literal(2));
    let dim_five = types.intern_index(IndexExpr::Literal(5));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![dim_three, dim_two]));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![dim_five]));
    let gather_shape = types.intern_index(IndexExpr::Tuple(vec![dim_five, dim_two]));
    let table_ty = types.tensor_with_shape(value_ty, table_shape);
    let ids_ty = types.tensor_with_shape(id_ty, ids_shape);
    let gather_ty = types.tensor_with_shape(value_ty, gather_shape);
    let result_value = AirValueId(100);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(42),
        name: Symbol(0),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(42),
                name: Some(Symbol(0)),
                ty: table_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: crate::test_support::make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(43),
                name: Some(Symbol(1)),
                ty: ids_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: crate::test_support::make_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: result_value,
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Gather,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: gather_ty,
                span: crate::test_support::make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(result_value),
            crate::test_support::make_span(),
        ),
        return_ty: gather_ty,
        span: crate::test_support::make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal)
}

fn signed_ids_scatter_add_primal() -> (TypeTable, AirFunction) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let id_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let dim_three = types.intern_index(IndexExpr::Literal(3));
    let dim_two = types.intern_index(IndexExpr::Literal(2));
    let dim_five = types.intern_index(IndexExpr::Literal(5));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![dim_five]));
    let updates_shape = types.intern_index(IndexExpr::Tuple(vec![dim_five, dim_two]));
    let destination_shape = types.intern_index(IndexExpr::Tuple(vec![dim_three, dim_two]));
    let ids_ty = types.tensor_with_shape(id_ty, ids_shape);
    let updates_ty = types.tensor_with_shape(value_ty, updates_shape);
    let destination_ty = types.tensor_with_shape(value_ty, destination_shape);
    let result_value = AirValueId(100);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(42),
        name: Symbol(0),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(42),
                name: Some(Symbol(0)),
                ty: ids_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: crate::test_support::make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(43),
                name: Some(Symbol(1)),
                ty: updates_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: crate::test_support::make_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: result_value,
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::ScatterAdd,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: destination_ty,
                span: crate::test_support::make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(result_value),
            crate::test_support::make_span(),
        ),
        return_ty: destination_ty,
        span: crate::test_support::make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal)
}

fn lower_and_validate(types: &TypeTable, primal: AirFunction) -> radix_mir::MirProgram {
    let program = AirProgram {
        functions: vec![primal],
    };
    let context = AirToMirContext {
        interner: None,
        types: Some(types),
        fusion_table: None,
    };
    let mir = to_mir_program(&program, &context).expect("signed-ids program should lower to MIR");
    validate_mir_program(&mir, &MirValidationContext::new(types))
        .expect("lowered signed-ids program should validate");
    mir
}

fn local_operand(call: &MirRuntimeCall, index: usize) -> u32 {
    match &call.args[index] {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(local) => local.0,
            _ => panic!("ids operand must be a local"),
        },
        _ => panic!("ids operand must be a local"),
    }
}

#[test]
fn to_mir_signed_ids_lower_without_literal_materialization() {
    let (types, primal) = signed_ids_gather_primal();
    let mir = lower_and_validate(&types, primal);
    let function = &mir.functions[0];
    let calls = runtime_calls(function);
    let gather_calls: Vec<_> = calls
        .iter()
        .filter(|call| call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorGather))
        .collect();
    assert_eq!(gather_calls.len(), 1);
    assert_eq!(local_operand(gather_calls[0], 1), 1);
    assert!(
        calls
            .iter()
            .all(|call| call.intrinsic
                != MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat))
    );

    let (types, primal) = signed_ids_scatter_add_primal();
    let mir = lower_and_validate(&types, primal);
    let function = &mir.functions[0];
    let calls = runtime_calls(function);
    let scatter_calls: Vec<_> = calls
        .iter()
        .filter(|call| {
            call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd)
        })
        .collect();
    assert_eq!(scatter_calls.len(), 1);
    assert_eq!(local_operand(scatter_calls[0], 0), 0);
    assert!(
        calls
            .iter()
            .all(|call| call.intrinsic
                != MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat))
    );
}
