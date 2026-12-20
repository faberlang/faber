use super::*;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

fn shape_tuple(types: &mut TypeTable, dims: &[IndexExpr]) -> radix_types::IndexId {
    let ids = dims
        .iter()
        .cloned()
        .map(|d| types.intern_index(d))
        .collect();
    types.intern_index(IndexExpr::Tuple(ids))
}

fn tensor_type(
    types: &mut TypeTable,
    elem: radix_types::TypeId,
    dims: &[IndexExpr],
) -> radix_types::TypeId {
    let shape = shape_tuple(types, dims);
    types.tensor_with_shape(elem, shape)
}

fn topk_program(
    receiver_ty: MirType,
    args: Vec<MirOperand>,
    return_ty: MirType,
    extra_locals: Vec<MirLocal>,
) -> MirProgram {
    let mut locals = vec![MirLocal {
        id: MirLocalId(1),
        ty: return_ty,
        name: None,
        mutable: false,
        span: Span::default(),
    }];
    locals.extend(extra_locals);
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                ty: receiver_ty,
                name: None,
                mode: MirParamMode::Owned,
                span: Span::default(),
            }],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTopk),
                            args,
                            return_ty,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

#[test]
fn tensor_topk_accepts_valid_rank1_and_higher_rank_and_symbolic_unselected() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let m = radix_lexer::Symbol(42);

    // [2, 5, M] with k=2, axis=1 -> ([2, 2, M] f32, [2, 2, M] u32)
    let recv = tensor_type(
        &mut types,
        f32_ty,
        &[
            IndexExpr::Literal(2),
            IndexExpr::Literal(5),
            IndexExpr::Param(m),
        ],
    );
    let vals = tensor_type(
        &mut types,
        f32_ty,
        &[
            IndexExpr::Literal(2),
            IndexExpr::Literal(2),
            IndexExpr::Param(m),
        ],
    );
    let idxs = tensor_type(
        &mut types,
        u32_ty,
        &[
            IndexExpr::Literal(2),
            IndexExpr::Literal(2),
            IndexExpr::Param(m),
        ],
    );
    let ret = types.intern(Type::Tuple(vec![vals, idxs]));
    let program = topk_program(
        MirType::semantic(recv),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret),
        vec![],
    );
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "expected valid TensorTopk, got: {errors:?}"
    );

    // Symbolic selected extent with k=0: [M, 5] axis=0 k=0 -> ([0, 5], [0, 5])
    let recv_k0 = tensor_type(
        &mut types,
        f32_ty,
        &[IndexExpr::Param(m), IndexExpr::Literal(5)],
    );
    let vals_k0 = tensor_type(
        &mut types,
        f32_ty,
        &[IndexExpr::Literal(0), IndexExpr::Literal(5)],
    );
    let idxs_k0 = tensor_type(
        &mut types,
        u32_ty,
        &[IndexExpr::Literal(0), IndexExpr::Literal(5)],
    );
    let ret_k0 = types.intern(Type::Tuple(vec![vals_k0, idxs_k0]));
    let program_k0 = topk_program(
        MirType::semantic(recv_k0),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(false)),
        ],
        MirType::semantic(ret_k0),
        vec![],
    );
    let errors = validate(&program_k0, &types);
    assert!(
        errors.is_empty(),
        "expected valid k=0 symbolic TensorTopk, got: {errors:?}"
    );
}

#[test]
fn tensor_topk_rejects_malformed_arity_operands_types_and_bounds() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let bool_ty = types.primitive(Primitive::Bool);
    let int_ty = types.primitive(Primitive::Int);
    let m = radix_lexer::Symbol(7);

    let recv = tensor_type(&mut types, f32_ty, &[IndexExpr::Literal(4)]);
    let vals_2 = tensor_type(&mut types, f32_ty, &[IndexExpr::Literal(2)]);
    let idxs_2 = tensor_type(&mut types, u32_ty, &[IndexExpr::Literal(2)]);
    let ret_2 = types.intern(Type::Tuple(vec![vals_2, idxs_2]));

    // 1. Wrong arity (3 instead of 4)
    let bad_arity = topk_program(
        MirType::semantic(recv),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(0)),
        ],
        MirType::semantic(ret_2),
        vec![],
    );
    assert!(!validate(&bad_arity, &types).is_empty());

    // 2. Non-constant k operand
    let bad_dynamic_k = topk_program(
        MirType::semantic(recv),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret_2),
        vec![MirLocal {
            id: MirLocalId(2),
            ty: MirType::semantic(int_ty),
            name: None,
            mutable: false,
            span: Span::default(),
        }],
    );
    assert!(
        validate(&bad_dynamic_k, &types)
            .iter()
            .any(|e| e.contains("k operand")),
        "expected k operand error"
    );

    // 3. Non-ordered element type (bool tensor)
    let recv_bool = tensor_type(&mut types, bool_ty, &[IndexExpr::Literal(4)]);
    let vals_bool = tensor_type(&mut types, bool_ty, &[IndexExpr::Literal(2)]);
    let ret_bool = types.intern(Type::Tuple(vec![vals_bool, idxs_2]));
    let bad_elem = topk_program(
        MirType::semantic(recv_bool),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret_bool),
        vec![],
    );
    assert!(
        validate(&bad_elem, &types)
            .iter()
            .any(|e| e.contains("ordered real numeric")),
        "expected ordered real numeric error"
    );

    // 4. Wrong indices element type (i64 instead of u32)
    let idxs_i64 = tensor_type(&mut types, i64_ty, &[IndexExpr::Literal(2)]);
    let ret_wrong_idx = types.intern(Type::Tuple(vec![vals_2, idxs_i64]));
    let bad_idx_ty = topk_program(
        MirType::semantic(recv),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret_wrong_idx),
        vec![],
    );
    assert!(
        validate(&bad_idx_ty, &types)
            .iter()
            .any(|e| e.contains("must be u32")),
        "expected u32 indices error"
    );

    // 5. Swapped tuple order [indices, values]
    let ret_swapped = types.intern(Type::Tuple(vec![idxs_2, vals_2]));
    let bad_order = topk_program(
        MirType::semantic(recv),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret_swapped),
        vec![],
    );
    assert!(!validate(&bad_order, &types).is_empty());

    // 6. k > extent (k=5 for [4])
    let vals_5 = tensor_type(&mut types, f32_ty, &[IndexExpr::Literal(5)]);
    let idxs_5 = tensor_type(&mut types, u32_ty, &[IndexExpr::Literal(5)]);
    let ret_5 = types.intern(Type::Tuple(vec![vals_5, idxs_5]));
    let bad_k = topk_program(
        MirType::semantic(recv),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(5)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret_5),
        vec![],
    );
    assert!(
        validate(&bad_k, &types)
            .iter()
            .any(|e| e.contains("k exceeds")),
        "expected k exceeds error"
    );

    // 7. Symbolic selected extent with positive k
    let recv_sym = tensor_type(&mut types, f32_ty, &[IndexExpr::Param(m)]);
    let bad_sym = topk_program(
        MirType::semantic(recv_sym),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret_2),
        vec![],
    );
    assert!(
        validate(&bad_sym, &types)
            .iter()
            .any(|e| e.contains("static selected axis")),
        "expected static selected axis error"
    );

    // 8. Selected extent exceeding u32 coordinate domain (2^32 + 1)
    let huge = u64::from(u32::MAX) + 2;
    let recv_huge = tensor_type(&mut types, f32_ty, &[IndexExpr::Literal(huge)]);
    let bad_u32 = topk_program(
        MirType::semantic(recv_huge),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret_2),
        vec![],
    );
    assert!(
        validate(&bad_u32, &types)
            .iter()
            .any(|e| e.contains("exceeds u32 range")),
        "expected u32 overflow error"
    );

    // 9. Exact u32 boundary (2^32 has largest coordinate u32::MAX -> valid!)
    let exact_max = u64::from(u32::MAX) + 1;
    let recv_exact = tensor_type(&mut types, f32_ty, &[IndexExpr::Literal(exact_max)]);
    let ok_u32 = topk_program(
        MirType::semantic(recv_exact),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Bool(true)),
        ],
        MirType::semantic(ret_2),
        vec![],
    );
    let errors = validate(&ok_u32, &types);
    assert!(
        errors.is_empty(),
        "extent 2^32 has max coordinate u32::MAX and must be valid, got: {errors:?}"
    );
}
