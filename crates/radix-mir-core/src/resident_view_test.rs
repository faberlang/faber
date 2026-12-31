use crate::resident_view::{ResidentView, resident_views};
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_lexer::Span;
use radix_types::{Primitive, TypeTable};

fn fixture() -> MirFunction {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let call = |op, args, destination| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty: ty,
            },
        },
        span,
    };
    let view = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: (0..2)
            .map(|id| MirLocal {
                id: MirLocalId(id),
                ty,
                name: None,
                mutable: false,
                span,
            })
            .collect(),
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                call(
                    MirCollectionOp::TensorReshape,
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::temp(MirTempId(0))),
                ),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            ty,
                            span,
                        },
                    },
                    span,
                },
                call(MirCollectionOp::TensorMul, vec![view], None),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn resident_view_census_and_runtime_reshape_refusal() {
    let function = fixture();
    assert_eq!(
        resident_views(&function),
        vec![ResidentView {
            source: MirLocalId(0),
            temp: MirTempId(0),
            local: Some(MirLocalId(1))
        }]
    );
    let mut runtime = function.clone();
    let MirStatementKind::RuntimeCall { call, .. } = &mut runtime.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args
        .push(MirOperand::Place(MirPlace::local(MirLocalId(0))));
    assert!(resident_views(&runtime).is_empty());
    let mut twice = function;
    let second = twice.blocks[0].statements[2].clone();
    twice.blocks[0].statements.push(second);
    assert!(resident_views(&twice).is_empty());
}

#[test]
fn resident_view_rejects_temp_redefinition_and_direct_plus_forward() {
    let mut redefined = fixture();
    let reshape = redefined.blocks[0].statements[0].clone();
    redefined.blocks[0].statements.push(reshape);
    assert!(resident_views(&redefined).is_empty());

    let mut escaped = fixture();
    let MirStatementKind::RuntimeCall { call, .. } = &mut escaped.blocks[0].statements[2].kind
    else {
        unreachable!()
    };
    call.args = vec![MirOperand::Temp(MirTempId(0))];
    assert!(resident_views(&escaped).is_empty());
}

#[test]
fn resident_view_rejects_try_call_writes() {
    let try_call = |destination, error_place| MirTerminatorKind::TryCall {
        destination,
        callee: crate::MirCallee::Function(MirFunctionId(1)),
        args: vec![],
        ok_block: MirBlockId(1),
        error_place,
        error_block: MirBlockId(1),
    };
    for place in [
        MirPlace::temp(MirTempId(0)),
        MirPlace::local(MirLocalId(1)),
        MirPlace::local(MirLocalId(0)),
    ] {
        let mut function = fixture();
        function.blocks[0].terminator.kind = try_call(None, place);
        assert!(resident_views(&function).is_empty());
    }
    let mut unrelated = fixture();
    unrelated.blocks[0].terminator.kind = try_call(None, MirPlace::local(MirLocalId(9)));
    assert_eq!(resident_views(&unrelated).len(), 1);
    unrelated.blocks[0].terminator.kind = try_call(
        Some(MirPlace::temp(MirTempId(0))),
        MirPlace::local(MirLocalId(9)),
    );
    assert!(resident_views(&unrelated).is_empty());
}

#[test]
fn static_resident_view_requires_provably_equal_counts() {
    use crate::resident_view::static_resident_views;
    use radix_types::{IndexExpr, NumericWidth, Type};
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let mut tensor = |dims: &[u64]| {
        let dims = dims
            .iter()
            .map(|&n| types.intern_index(IndexExpr::Literal(n)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        MirType::semantic(types.intern(Type::Tensor(element, shape)))
    };
    let source = tensor(&[4]);
    let equal = tensor(&[1, 4]);
    let unequal = tensor(&[2, 4]);
    let overflow = tensor(&[i64::MAX as u64, 3]);
    let dynamic_shape = types.intern_index(IndexExpr::Infer(radix_types::IndexVar(0)));
    let dynamic = MirType::semantic(types.intern(Type::Tensor(element, dynamic_shape)));
    let d = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let e = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(2)));
    let one = types.intern_index(IndexExpr::Literal(1));
    let source_shape = types.intern_index(IndexExpr::Tuple(vec![d]));
    let same_shape = types.intern_index(IndexExpr::Tuple(vec![one, d]));
    let other_shape = types.intern_index(IndexExpr::Tuple(vec![one, e]));
    let symbolic_source = MirType::semantic(types.intern(Type::Tensor(element, source_shape)));
    let symbolic_same = MirType::semantic(types.intern(Type::Tensor(element, same_shape)));
    let symbolic_other = MirType::semantic(types.intern(Type::Tensor(element, other_shape)));
    let mut function = fixture();
    function.params[0].ty = source;
    let set_result = |function: &mut MirFunction, ty| {
        let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.return_ty = ty;
    };
    let validation = crate::MirValidationContext::new(&types);
    set_result(&mut function, equal);
    assert_eq!(static_resident_views(&function, &validation).len(), 1);
    set_result(&mut function, unequal);
    assert!(static_resident_views(&function, &validation).is_empty());
    set_result(&mut function, overflow);
    assert!(static_resident_views(&function, &validation).is_empty());
    set_result(&mut function, dynamic);
    assert!(static_resident_views(&function, &validation).is_empty());
    set_result(&mut function, equal);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args
        .push(MirOperand::Place(MirPlace::local(MirLocalId(0))));
    assert!(static_resident_views(&function, &validation).is_empty());

    // Matching symbolic factors prove the count, but different symbols do not.
    let mut symbolic = fixture();
    symbolic.params[0].ty = symbolic_source;
    set_result(&mut symbolic, symbolic_same);
    assert_eq!(static_resident_views(&symbolic, &validation).len(), 1);
    set_result(&mut symbolic, symbolic_other);
    assert!(static_resident_views(&symbolic, &validation).is_empty());
    // Even a provably equal count does not admit an explicit runtime shape operand.
    set_result(&mut symbolic, symbolic_same);
    let MirStatementKind::RuntimeCall { call, .. } = &mut symbolic.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args
        .push(MirOperand::Place(MirPlace::local(MirLocalId(0))));
    assert!(static_resident_views(&symbolic, &validation).is_empty());
}

#[test]
fn static_resident_view_accepts_literal_shape_operand_and_refuses_runtime_shape() {
    use crate::resident_view::static_resident_views;
    use radix_types::{IndexExpr, NumericWidth, Type};
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let mut tensor = |dims: &[u64]| {
        let dims = dims
            .iter()
            .map(|&n| types.intern_index(IndexExpr::Literal(n)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        MirType::semantic(types.intern(Type::Tensor(element, shape)))
    };
    let source = tensor(&[4]);
    let view = tensor(&[1, 4]);
    let list = MirType::semantic(types.array(types.primitive(Primitive::Int)));
    let mut function = fixture();
    function.params[0].ty = source;
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.return_ty = view;
    // `formata`/`view` synthesizes a literal shape list; the reshape has two operands.
    function.temps.push(MirTemp {
        id: MirTempId(7),
        ty: list,
        span: Span::default(),
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(7)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(4))),
                    ]),
                },
            },
            span: Span::default(),
        },
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind
    else {
        unreachable!()
    };
    call.args.push(MirOperand::Temp(MirTempId(7)));
    let validation = crate::MirValidationContext::new(&types);
    assert_eq!(static_resident_views(&function, &validation).len(), 1);
    let mut projected = function.clone();
    let MirStatementKind::RuntimeCall { call, .. } = &mut projected.blocks[0].statements[3].kind
    else {
        unreachable!()
    };
    call.args.push(MirOperand::Place(MirPlace {
        base: crate::MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![crate::MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    }));
    assert!(static_resident_views(&projected, &validation).is_empty());
    let mut before_definition = function.clone();
    before_definition.blocks[0].statements.swap(0, 1);
    assert!(static_resident_views(&before_definition, &validation).is_empty());

    // The array can be mutated through another reader without a slot write.
    let mut shared = function.clone();
    let MirStatementKind::RuntimeCall { call, .. } = &mut shared.blocks[0].statements[3].kind
    else {
        unreachable!()
    };
    call.args.push(MirOperand::Temp(MirTempId(7)));
    assert!(static_resident_views(&shared, &validation).is_empty());

    // A literal list with a different shape is not a proof of the result shape.
    let MirStatementKind::Construct { aggregate, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirAggregateFields::Ordered(items) = &mut aggregate.fields else {
        unreachable!()
    };
    items[1] = MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2)));
    assert!(static_resident_views(&function, &validation).is_empty());

    // A runtime shape operand is still refused, even when its list could be constant.
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind
    else {
        unreachable!()
    };
    call.args[1] = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    assert!(static_resident_views(&function, &validation).is_empty());

    // A literal list a runtime `forma`/`reshape` lowers keeps its own span; only the
    // call-span array synthesized for `formata`/`view` is static provenance.
    let mut runtime_literal = function.clone();
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut runtime_literal.blocks[0].statements[1].kind
    else {
        unreachable!()
    };
    call.args[1] = MirOperand::Temp(MirTempId(7));
    runtime_literal.blocks[0].statements[0].span = Span::new(4, 5);
    assert!(static_resident_views(&runtime_literal, &validation).is_empty());
}

#[test]
fn symbolic_shape_count_proof_is_conservative() {
    use crate::resident_view::symbolic_shape_counts_equal;
    use radix_lexer::Symbol;
    use radix_types::{IndexExpr, IndexVar, RuntimeExtentId};

    let mut types = TypeTable::new();
    let d = types.intern_index(IndexExpr::Param(Symbol(1)));
    let e = types.intern_index(IndexExpr::Param(Symbol(2)));
    let one = types.intern_index(IndexExpr::Literal(1));
    let zero = types.intern_index(IndexExpr::Literal(0));
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let too_wide = types.intern_index(IndexExpr::Literal(i64::MAX as u64 + 1));
    let largest_axis = types.intern_index(IndexExpr::Literal(i64::MAX as u64));
    let infer = types.intern_index(IndexExpr::Infer(IndexVar(0)));
    let runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
        parameter: 0,
    }));
    let other_runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
        parameter: 1,
    }));
    let affine = types.intern_index(IndexExpr::Affine { base: d, offset: 0 });
    let src = types.intern_index(IndexExpr::Tuple(vec![d]));
    let equal = types.intern_index(IndexExpr::Tuple(vec![one, d]));
    let other = types.intern_index(IndexExpr::Tuple(vec![one, e]));
    let repeated = types.intern_index(IndexExpr::Tuple(vec![d, d]));
    let mixed = types.intern_index(IndexExpr::Tuple(vec![d, e]));
    let overflow = types.intern_index(IndexExpr::Tuple(vec![largest_axis, three]));
    let large_product = types.intern_index(IndexExpr::Tuple(vec![largest_axis, two]));
    let zero_with_wide_axis = types.intern_index(IndexExpr::Tuple(vec![zero, too_wide]));
    let runtime_view = types.intern_index(IndexExpr::Tuple(vec![one, runtime]));
    let reordered = types.intern_index(IndexExpr::Tuple(vec![e, d]));
    assert!(symbolic_shape_counts_equal(src, equal, &types));
    assert!(!symbolic_shape_counts_equal(src, other, &types));
    assert!(!symbolic_shape_counts_equal(repeated, mixed, &types));
    assert!(!symbolic_shape_counts_equal(infer, infer, &types));
    assert!(!symbolic_shape_counts_equal(overflow, overflow, &types));
    assert!(symbolic_shape_counts_equal(
        large_product,
        large_product,
        &types
    ));
    assert!(!symbolic_shape_counts_equal(too_wide, too_wide, &types));
    assert!(!symbolic_shape_counts_equal(
        zero_with_wide_axis,
        zero_with_wide_axis,
        &types
    ));
    assert!(symbolic_shape_counts_equal(
        largest_axis,
        largest_axis,
        &types
    ));
    assert!(symbolic_shape_counts_equal(runtime, runtime_view, &types));
    assert!(!symbolic_shape_counts_equal(runtime, other_runtime, &types));
    assert!(symbolic_shape_counts_equal(mixed, reordered, &types));
    assert!(!symbolic_shape_counts_equal(affine, affine, &types));
}
