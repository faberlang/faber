//! Materialization of compiler-owned tensor constants at the AIR/MIR boundary.
//!
//! Tensor-typed flat arrays must become real tensors, while ordinary AIR lists
//! remain lists. Malformed constant shapes fail before reaching the runner.

use crate::{AirToMirContext, to_mir_program};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirOriginRole,
    AirProgram, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCollectionOp, MirConstant,
    MirIntrinsic, MirOperand, MirPlaceBase, MirStatementKind, MirType, MirValidationContext,
    validate_program,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};

fn tensor_constant_fixture(
    element_count: u32,
    intern_list: bool,
) -> (TypeTable, AirProgram, TypeId) {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let index = types.primitive(Primitive::Int);
    types.array(index);
    if intern_list {
        types.array(element);
    }
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let tensor_ty = types.tensor_with_shape(element, shape);
    let span = Span::new(0, 10);
    let mut bindings: Vec<AirBinding> = (0..element_count)
        .map(|index| AirBinding {
            value: AirValueId(index),
            expr: AirExpr::Literal(AirLiteral::Float(if index % 2 == 0 { 1.0 } else { -1.0 })),
            ty: element,
            span,
            role: AirOriginRole::Primal,
        })
        .collect();
    let result = AirValueId(element_count);
    bindings.push(AirBinding {
        value: result,
        expr: AirExpr::Array((0..element_count).map(AirValueId).collect()),
        ty: tensor_ty,
        span,
        role: AirOriginRole::Primal,
    });
    let function = AirFunction {
        id: AirFunctionId(0),
        source: DefId(0),
        name: Symbol(0),
        params: Vec::new(),
        body: AirBlock::new(bindings, Some(result), span),
        return_ty: tensor_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    };
    (
        types,
        AirProgram {
            functions: vec![function],
        },
        tensor_ty,
    )
}

#[test]
fn tensor_constant_materializes_with_its_declared_shape() {
    let (types, air, tensor_ty) = tensor_constant_fixture(6, true);
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("tensor constant should lower");
    validate_program(&mir, &MirValidationContext::new(&types))
        .expect("tensor constant MIR should validate");
    let function = &mir.functions[0];
    let calls: Vec<_> = function.blocks[0]
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1, "one list-to-tensor materialization");
    assert_eq!(
        calls[0].intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)
    );
    assert_eq!(calls[0].args.len(), 3);
    assert_eq!(calls[0].return_ty, MirType::semantic(tensor_ty));
    let MirOperand::Place(shape) = &calls[0].args[2] else {
        panic!("shape operand must be materialized");
    };
    let MirPlaceBase::Local(shape) = shape.base else {
        panic!("shape operand must be a local");
    };
    let fields = function.blocks[0]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct {
                destination,
                aggregate,
            } if destination.base == MirPlaceBase::Local(shape) => Some(&aggregate.fields),
            _ => None,
        })
        .expect("shape list construction");
    assert_eq!(
        fields,
        &MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(3))),
        ])
    );
}

#[test]
fn tensor_constant_rejects_mismatched_counts_and_missing_list_types() {
    for (count, intern_list) in [(5, true), (7, true), (6, false)] {
        let (types, air, _) = tensor_constant_fixture(count, intern_list);
        let context = AirToMirContext {
            types: Some(&types),
            ..AirToMirContext::new()
        };
        let errors = to_mir_program(&air, &context).expect_err("unmaterializable tensor constant");
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].issue, "air_to_mir_unsupported");
        assert_eq!(errors[0].span, air.functions[0].span);
    }
}

#[test]
fn scalar_array_constants_remain_lists() {
    let (mut types, mut air, _) = tensor_constant_fixture(6, true);
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list_ty = types.array(element);
    air.functions[0]
        .body
        .bindings
        .last_mut()
        .expect("array binding")
        .ty = list_ty;
    air.functions[0].return_ty = list_ty;
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("list constant should lower");
    validate_program(&mir, &MirValidationContext::new(&types))
        .expect("list constant MIR should validate");
    assert!(
        mir.functions[0].blocks[0]
            .statements
            .iter()
            .all(|statement| { !matches!(statement.kind, MirStatementKind::RuntimeCall { .. }) })
    );
    assert!(matches!(
        &mir.functions[0].blocks[0].statements.last().expect("list construction").kind,
        MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Array
    ));
}

#[test]
fn tensor_tanh_lowers_to_declared_width_math() {
    use radix_air::{AirParam, AirTensorOp};
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let n = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![n]));
    let tensor = types.tensor_with_shape(element, shape);
    let span = Span::new(0, 1);
    let air = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(0),
            name: Symbol(0),
            params: vec![AirParam {
                value: AirValueId(0),
                source: DefId(1),
                name: None,
                ty: tensor,
                mode: radix_hir::HirParamMode::Owned,
                span,
            }],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Tanh,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor,
                    span,
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(1)),
                span,
            ),
            return_ty: tensor,
            span,
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).unwrap();
    validate_program(&mir, &MirValidationContext::new(&types)).unwrap();
    assert!(mir.functions[0].blocks.iter().flat_map(|b| &b.statements).any(|s| {
        matches!(&s.kind, MirStatementKind::RuntimeCall { call, .. }
            if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorMath(radix_types::MirMathFunction::Tanh)))
    }));
}
