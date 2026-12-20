//! MIR validation of the integer-target cross-entropy tensor contract:
//! rank-two floating `[batch, classes]` logits, rank-one `i32`/`u32 `[batch]`
//! IDs, optional rank-one weights of the logits element type with the same
//! batch, and a scalar float result.

use super::*;

/// A `tensor<i32 | u32, [dims]>` semantic type.
fn ids_semantic(types: &mut TypeTable, width: NumericWidth, dims: &[u64]) -> MirType {
    let element = types.sized_numeric(Primitive::Int, width);
    let dim_ids: Vec<_> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = if dim_ids.len() == 1 {
        dim_ids[0]
    } else {
        types.intern_index(IndexExpr::Tuple(dim_ids))
    };
    MirType::semantic(types.tensor_with_shape(element, shape))
}

/// A floating tensor with an explicit element type.
fn float_tensor_semantic(types: &mut TypeTable, element: TypeId, dims: &[u64]) -> MirType {
    let dim_ids: Vec<_> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = if dim_ids.len() == 1 {
        dim_ids[0]
    } else {
        types.intern_index(IndexExpr::Tuple(dim_ids))
    };
    MirType::semantic(types.tensor_with_shape(element, shape))
}

fn local(id: usize, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id as u32),
        ty,
        name: None,
        mutable: false,
        span: Span::default(),
    }
}

fn operand(id: usize) -> MirOperand {
    MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(id as u32)),
        projections: vec![],
    })
}

/// One `TensorCruxEntropiaInteger` call over locals `[logits, ids, weights?]`
/// with its result in local 3.
fn integer_cross_entropy_program(
    types: &mut TypeTable,
    logits: MirType,
    ids: MirType,
    weights: Option<MirType>,
    result: MirType,
) -> MirProgram {
    let mut locals = vec![local(0, logits), local(1, ids)];
    let mut args = vec![operand(0), operand(1)];
    if let Some(weights) = weights {
        locals.push(local(2, weights));
        args.push(operand(2));
    }
    locals.push(local(3, result));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(3)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(
                                MirCollectionOp::TensorCruxEntropiaInteger,
                            ),
                            args,
                            return_ty: result,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

fn scalar_float(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Float))
}

fn f32_tensor(types: &mut TypeTable, dims: &[u64]) -> MirType {
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    float_tensor_semantic(types, element, dims)
}

#[test]
fn integer_cross_entropy_accepts_signed_unsigned_and_weighted_forms() {
    for width in [NumericWidth::I32, NumericWidth::U32] {
        for weighted in [false, true] {
            let mut types = TypeTable::new();
            let logits = f32_tensor(&mut types, &[4, 3]);
            let ids = ids_semantic(&mut types, width, &[4]);
            let weights = weighted.then(|| f32_tensor(&mut types, &[4]));
            let result = scalar_float(&mut types);
            let program = integer_cross_entropy_program(&mut types, logits, ids, weights, result);
            let errors = validate(&program, &types);
            assert!(
                errors.is_empty(),
                "expected {width:?} weighted={weighted} to validate, got: {errors:?}"
            );
        }
    }
}

#[test]
fn integer_cross_entropy_rejects_rank_one_and_rank_three_logits() {
    for dims in [&[4][..], &[4, 3, 2][..]] {
        let mut types = TypeTable::new();
        let logits = f32_tensor(&mut types, dims);
        let ids = ids_semantic(&mut types, NumericWidth::I32, &[4]);
        let result = scalar_float(&mut types);
        let program = integer_cross_entropy_program(&mut types, logits, ids, None, result);
        let errors = validate(&program, &types);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("receiver must be a rank-2 tensor")),
            "expected the rank error for {dims:?}, got: {errors:?}"
        );
    }
}

#[test]
fn integer_cross_entropy_rejects_integer_logits_and_non_float_result() {
    let mut types = TypeTable::new();
    let int_element = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let logits = float_tensor_semantic(&mut types, int_element, &[4, 3]);
    let ids = ids_semantic(&mut types, NumericWidth::I32, &[4]);
    let int_result = MirType::semantic(types.primitive(Primitive::Int));
    let program = integer_cross_entropy_program(&mut types, logits, ids, None, int_result);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("receiver is not a floating tensor")),
        "expected the floating receiver error, got: {errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("result is not a scalar float")),
        "expected the scalar float result error, got: {errors:?}"
    );
}

#[test]
fn integer_cross_entropy_rejects_64_bit_and_rank_two_ids() {
    let mut types = TypeTable::new();
    let logits = f32_tensor(&mut types, &[4, 3]);
    let wide = ids_semantic(&mut types, NumericWidth::U64, &[4]);
    let result = scalar_float(&mut types);
    let program = integer_cross_entropy_program(&mut types, logits, wide, None, result);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("ids is not a tensor<i32 | u32, [n]>")),
        "expected the ids element error, got: {errors:?}"
    );

    let mut types = TypeTable::new();
    let logits = f32_tensor(&mut types, &[4, 3]);
    let matrix_ids = ids_semantic(&mut types, NumericWidth::I32, &[4, 3]);
    let result = scalar_float(&mut types);
    let program = integer_cross_entropy_program(&mut types, logits, matrix_ids, None, result);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("ids must be a rank-1 tensor")),
        "expected the ids rank error, got: {errors:?}"
    );
}

#[test]
fn integer_cross_entropy_rejects_ids_and_weights_batch_mismatch() {
    let mut types = TypeTable::new();
    let logits = f32_tensor(&mut types, &[4, 3]);
    let ids = ids_semantic(&mut types, NumericWidth::I32, &[5]);
    let result = scalar_float(&mut types);
    let program = integer_cross_entropy_program(&mut types, logits, ids, None, result);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("ids batch differs from the logits batch")),
        "expected the ids batch error, got: {errors:?}"
    );

    let mut types = TypeTable::new();
    let logits = f32_tensor(&mut types, &[4, 3]);
    let ids = ids_semantic(&mut types, NumericWidth::I32, &[4]);
    let weights = f32_tensor(&mut types, &[5]);
    let result = scalar_float(&mut types);
    let program = integer_cross_entropy_program(&mut types, logits, ids, Some(weights), result);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("weights batch differs from the logits batch")),
        "expected the weights batch error, got: {errors:?}"
    );
}

#[test]
fn integer_cross_entropy_rejects_rank_two_and_mismatched_element_weights() {
    let mut types = TypeTable::new();
    let logits = f32_tensor(&mut types, &[4, 3]);
    let ids = ids_semantic(&mut types, NumericWidth::I32, &[4]);
    let wide_weights = f32_tensor(&mut types, &[4, 3]);
    let result = scalar_float(&mut types);
    let program =
        integer_cross_entropy_program(&mut types, logits, ids, Some(wide_weights), result);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("weights must be a rank-1 tensor")),
        "expected the weights rank error, got: {errors:?}"
    );

    let mut types = TypeTable::new();
    let logits = f32_tensor(&mut types, &[4, 3]);
    let ids = ids_semantic(&mut types, NumericWidth::I32, &[4]);
    let f64_element = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let f64_weights = float_tensor_semantic(&mut types, f64_element, &[4]);
    let result = scalar_float(&mut types);
    let program = integer_cross_entropy_program(&mut types, logits, ids, Some(f64_weights), result);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("weights element differs from the logits element")),
        "expected the weights element error, got: {errors:?}"
    );
}

#[test]
fn integer_cross_entropy_accepts_agreeing_symbolic_batches() {
    let mut types = TypeTable::new();
    let batch = types.intern_index(IndexExpr::Param(Symbol(900)));
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let classes = types.intern_index(IndexExpr::Literal(8));
    let logits_shape = types.intern_index(IndexExpr::Tuple(vec![batch, classes]));
    let logits = MirType::semantic(types.tensor_with_shape(f32, logits_shape));
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let ids = MirType::semantic(types.tensor_with_shape(i32, batch));
    let weights = MirType::semantic(types.tensor_with_shape(f32, batch));
    let result = scalar_float(&mut types);
    let program = integer_cross_entropy_program(&mut types, logits, ids, Some(weights), result);
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "got: {errors:?}");
}

#[test]
fn integer_cross_entropy_vjp_checks_upstream_and_logits_result() {
    let mut types = TypeTable::new();
    let logits = f32_tensor(&mut types, &[4, 3]);
    let ids = ids_semantic(&mut types, NumericWidth::U32, &[4]);
    let weights = f32_tensor(&mut types, &[4]);
    let seed = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let f64_seed = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F64));
    let wrong_shape = f32_tensor(&mut types, &[4, 2]);
    for (weights, upstream, result, error) in [
        (None, seed, logits, None),
        (Some(weights), seed, logits, None),
        (Some(weights), weights, logits, Some("VJP upstream")),
        (None, f64_seed, logits, Some("VJP upstream")),
        (None, seed, wrong_shape, Some("VJP result")),
        (None, seed, seed, Some("VJP result")),
    ] {
        let mut program = integer_cross_entropy_program(&mut types, logits, ids, weights, result);
        let function = &mut program.functions[0];
        function.locals.push(local(4, upstream));
        let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
        else {
            panic!("expected integer cross-entropy call")
        };
        call.intrinsic = MirIntrinsic::Collection(MirCollectionOp::TensorCruxEntropiaIntegerVjp);
        call.args.push(operand(4));
        let errors = validate(&program, &types);
        if let Some(error) = error {
            assert!(errors.iter().any(|e| e.contains(error)), "{errors:?}");
        } else {
            assert!(errors.is_empty(), "{errors:?}");
        }
    }
}
