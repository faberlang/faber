//! Executable host Cranelift tests for `MirCollectionOp::TensorTopk`.

use super::*;

fn tensor_ty(types: &mut TypeTable, elem: radix_types::TypeId, dims: &[u64]) -> MirType {
    let ids = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(ids));
    MirType::semantic(types.tensor_with_shape(elem, shape))
}

fn push_tensor_from_flat(
    program: &mut MirProgram,
    types: &mut TypeTable,
    next_temp: &mut u32,
    elem_ty: radix_types::TypeId,
    dims: &[u64],
    flat_constants: Vec<MirConstant>,
) -> (u32, MirType) {
    let list_elem_ty = MirType::semantic(types.array(elem_ty));
    let int_ty = types.primitive(Primitive::Int);
    let shape_list_ty = MirType::semantic(types.array(int_ty));
    let t_ty = tensor_ty(types, elem_ty, dims);

    let flat_id = *next_temp;
    *next_temp += 1;
    let shape_id = *next_temp;
    *next_temp += 1;
    let tensor_id = *next_temp;
    *next_temp += 1;

    program.functions[1].temps.extend([
        temp(flat_id, list_elem_ty),
        temp(shape_id, shape_list_ty),
        temp(tensor_id, t_ty),
    ]);
    let seed = flat_constants
        .first()
        .cloned()
        .unwrap_or(match types.get(elem_ty) {
            Type::SizedNumeric(Primitive::Float, _) | Type::Primitive(Primitive::Float) => {
                MirConstant::Float(0.0)
            }
            Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 | NumericWidth::U64,
            ) => MirConstant::UInt(0),
            _ => MirConstant::Int(0),
        });
    program.functions[1].blocks[0].statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(flat_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list_elem_ty,
                fields: MirAggregateFields::Ordered(
                    flat_constants
                        .into_iter()
                        .map(|c| MirAggregateItem::Operand(MirOperand::Constant(c)))
                        .collect(),
                ),
            },
        }),
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(shape_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: shape_list_ty,
                fields: MirAggregateFields::Ordered(
                    dims.iter()
                        .map(|&d| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::try_from(d).expect("dim"),
                            )))
                        })
                        .collect(),
                ),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(tensor_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                args: vec![
                    MirOperand::Constant(seed),
                    MirOperand::Temp(MirTempId(flat_id)),
                    MirOperand::Temp(MirTempId(shape_id)),
                ],
                return_ty: t_ty,
            },
        }),
    ]);
    (tensor_id, t_ty)
}

fn push_topk_and_print(
    program: &mut MirProgram,
    types: &mut TypeTable,
    next_temp: &mut u32,
    input_id: u32,
    elem_ty: radix_types::TypeId,
    out_dims: &[u64],
    k: i64,
    axis: i64,
    descending: bool,
) {
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let int_ty = types.primitive(Primitive::Int);
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let vals_ty = tensor_ty(types, elem_ty, out_dims);
    let idxs_ty = tensor_ty(types, u32_ty, out_dims);
    let pair_ty = MirType::semantic(types.intern(Type::Tuple(vec![
        vals_ty.semantic_id(),
        idxs_ty.semantic_id(),
    ])));
    let vals_list_ty = MirType::semantic(types.array(elem_ty));
    let idxs_list_ty = MirType::semantic(types.array(u32_ty));
    let shape_list_ty = MirType::semantic(types.array(int_ty));

    let pair_id = *next_temp;
    let v_id = pair_id + 1;
    let i_id = pair_id + 2;
    let vs_id = pair_id + 3;
    let is_id = pair_id + 4;
    let vf_id = pair_id + 5;
    let if_id = pair_id + 6;
    *next_temp += 7;

    program.functions[1].temps.extend([
        temp(pair_id, pair_ty),
        temp(v_id, vals_ty),
        temp(i_id, idxs_ty),
        temp(vs_id, shape_list_ty),
        temp(is_id, shape_list_ty),
        temp(vf_id, vals_list_ty),
        temp(if_id, idxs_list_ty),
    ]);
    program.functions[1].blocks[0].statements.extend([
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(pair_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTopk),
                args: vec![
                    MirOperand::Temp(MirTempId(input_id)),
                    MirOperand::Constant(MirConstant::Int(k)),
                    MirOperand::Constant(MirConstant::Int(axis)),
                    MirOperand::Constant(MirConstant::Bool(descending)),
                ],
                return_ty: pair_ty,
            },
        }),
        statement(MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(v_id)),
            value: MirValue {
                id: MirValueId(v_id),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Temp(MirTempId(pair_id)),
                    projections: vec![MirProjection::Index(MirOperand::Constant(
                        MirConstant::Int(0),
                    ))],
                })),
                ty: vals_ty,
                span: Span::default(),
            },
        }),
        statement(MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(i_id)),
            value: MirValue {
                id: MirValueId(i_id),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Temp(MirTempId(pair_id)),
                    projections: vec![MirProjection::Index(MirOperand::Constant(
                        MirConstant::Int(1),
                    ))],
                })),
                ty: idxs_ty,
                span: Span::default(),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(vs_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorShape),
                args: vec![MirOperand::Temp(MirTempId(v_id))],
                return_ty: shape_list_ty,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(is_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorShape),
                args: vec![MirOperand::Temp(MirTempId(i_id))],
                return_ty: shape_list_ty,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(vf_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                args: vec![MirOperand::Temp(MirTempId(v_id))],
                return_ty: vals_list_ty,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(if_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFlatten),
                args: vec![MirOperand::Temp(MirTempId(i_id))],
                return_ty: idxs_list_ty,
            },
        }),
        nota(MirOperand::Temp(MirTempId(vs_id)), unit),
        nota(MirOperand::Temp(MirTempId(is_id)), unit),
        nota(MirOperand::Temp(MirTempId(vf_id)), unit),
        nota(MirOperand::Temp(MirTempId(if_id)), unit),
    ]);
}

#[test]
fn tensor_topk_host_directions_ties_signed_zeros_nans_and_k0_full() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let mut next_temp = 1;

    // Input: [NaN, -0.0, -inf, +0.0, +inf, NaN, 5.0, 5.0]
    let (in_id, _) = push_tensor_from_flat(
        &mut program,
        &mut types,
        &mut next_temp,
        f64_ty,
        &[8],
        vec![
            MirConstant::Float(f64::NAN),
            MirConstant::Float(-0.0),
            MirConstant::Float(f64::NEG_INFINITY),
            MirConstant::Float(0.0),
            MirConstant::Float(f64::INFINITY),
            MirConstant::Float(f64::NAN),
            MirConstant::Float(5.0),
            MirConstant::Float(5.0),
        ],
    );
    // Full descending: +inf(4), 5.0(6), 5.0(7), -0.0(1), 0.0(3), -inf(2), NaN(0), NaN(5)
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        in_id,
        f64_ty,
        &[8],
        8,
        0,
        true,
    );
    // Full ascending: -inf(2), -0.0(1), 0.0(3), 5.0(6), 5.0(7), +inf(4), NaN(0), NaN(5)
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        in_id,
        f64_ty,
        &[8],
        8,
        0,
        false,
    );
    // K = 0 empty result
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        in_id,
        f64_ty,
        &[0],
        0,
        0,
        true,
    );

    // All-NaN slice [NaN, NaN, NaN] in both directions -> indices [0, 1, 2]
    let (nan_id, _) = push_tensor_from_flat(
        &mut program,
        &mut types,
        &mut next_temp,
        f64_ty,
        &[3],
        vec![
            MirConstant::Float(f64::NAN),
            MirConstant::Float(f64::NAN),
            MirConstant::Float(f64::NAN),
        ],
    );
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        nan_id,
        f64_ty,
        &[2],
        2,
        0,
        true,
    );
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        nan_id,
        f64_ty,
        &[2],
        2,
        0,
        false,
    );

    let run = build_and_run(
        "tensor-topk-host-float",
        &program,
        &types,
        &mut Interner::new(),
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    let lines: Vec<&str> = stdout.lines().skip(3).collect();
    // Desc full
    assert_eq!(lines[0], "[8]");
    assert_eq!(lines[1], "[8]");
    assert_eq!(lines[2], "[inf, 5.0, 5.0, -0.0, 0.0, -inf, NaN, NaN]");
    assert_eq!(lines[3], "[4, 6, 7, 1, 3, 2, 0, 5]");
    // Asc full
    assert_eq!(lines[4], "[8]");
    assert_eq!(lines[5], "[8]");
    assert_eq!(lines[6], "[-inf, -0.0, 0.0, 5.0, 5.0, inf, NaN, NaN]");
    assert_eq!(lines[7], "[2, 1, 3, 6, 7, 4, 0, 5]");
    // K = 0
    assert_eq!(lines[8], "[0]");
    assert_eq!(lines[9], "[0]");
    assert_eq!(lines[10], "[]");
    assert_eq!(lines[11], "[]");
    // All-NaN desc & asc
    assert_eq!(lines[15], "[0, 1]");
    assert_eq!(lines[19], "[0, 1]");
}

#[test]
fn tensor_topk_host_non_innermost_axes_zero_unselected_and_exact_i64_u64() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let mut next_temp = 1;

    // Shape [2, 3, 2] i64: test axis 1 (middle) with k = 2 descending and axis 0 (leading) with k = 1 ascending.
    // outer 0: [[10, 5], [30, 5], [20, 1]]
    // outer 1: [[4, 9], [4, 2], [7, 9]]
    let (in3d, _) = push_tensor_from_flat(
        &mut program,
        &mut types,
        &mut next_temp,
        i64_ty,
        &[2, 3, 2],
        vec![
            MirConstant::Int(10),
            MirConstant::Int(5),
            MirConstant::Int(30),
            MirConstant::Int(5),
            MirConstant::Int(20),
            MirConstant::Int(1),
            MirConstant::Int(4),
            MirConstant::Int(9),
            MirConstant::Int(4),
            MirConstant::Int(2),
            MirConstant::Int(7),
            MirConstant::Int(9),
        ],
    );
    // Axis 1, k=2, desc -> shape [2, 2, 2]
    // outer 0, inner 0: [10, 30, 20] -> (30,1), (20,2)
    // outer 0, inner 1: [5, 5, 1] -> (5,0), (5,1)
    // outer 1, inner 0: [4, 4, 7] -> (7,2), (4,0)
    // outer 1, inner 1: [9, 2, 9] -> (9,0), (9,2)
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        in3d,
        i64_ty,
        &[2, 2, 2],
        2,
        1,
        true,
    );
    // Axis 0, k=1, asc -> shape [1, 3, 2]
    // (0,0): min(10,4)=4@1; (0,1): min(5,9)=5@0; (1,0): min(30,4)=4@1;
    // (1,1): min(5,2)=2@1; (2,0): min(20,7)=7@1; (2,1): min(1,9)=1@0
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        in3d,
        i64_ty,
        &[1, 3, 2],
        1,
        0,
        false,
    );

    // Zero unselected extent [0, 4], axis 1, k = 2 -> shape [0, 2] empty
    let (empty_outer, _) = push_tensor_from_flat(
        &mut program,
        &mut types,
        &mut next_temp,
        i64_ty,
        &[0, 4],
        vec![],
    );
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        empty_outer,
        i64_ty,
        &[0, 2],
        2,
        1,
        true,
    );

    // Exact i64 & u64 ordering beyond f64 53-bit precision
    let big_i64: i64 = 1_i64 << 55;
    let (in_i64, _) = push_tensor_from_flat(
        &mut program,
        &mut types,
        &mut next_temp,
        i64_ty,
        &[4],
        vec![
            MirConstant::Int(big_i64),
            MirConstant::Int(big_i64 + 1),
            MirConstant::Int(i64::MIN),
            MirConstant::Int(big_i64 + 2),
        ],
    );
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        in_i64,
        i64_ty,
        &[3],
        3,
        0,
        true,
    );

    let big_u64: u64 = 1_u64 << 55;
    let (in_u64, _) = push_tensor_from_flat(
        &mut program,
        &mut types,
        &mut next_temp,
        u64_ty,
        &[3],
        vec![
            MirConstant::UInt(big_u64),
            MirConstant::UInt(u64::MAX),
            MirConstant::UInt(big_u64 + 1),
        ],
    );
    push_topk_and_print(
        &mut program,
        &mut types,
        &mut next_temp,
        in_u64,
        u64_ty,
        &[3],
        3,
        0,
        true,
    );

    let run = build_and_run(
        "tensor-topk-host-nd-int",
        &program,
        &types,
        &mut Interner::new(),
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    let lines: Vec<&str> = stdout.lines().skip(3).collect();
    // Axis 1, k=2, desc
    assert_eq!(lines[0], "[2, 2, 2]");
    assert_eq!(lines[1], "[2, 2, 2]");
    assert_eq!(lines[2], "[30, 5, 20, 5, 7, 9, 4, 9]");
    assert_eq!(lines[3], "[1, 0, 2, 1, 2, 0, 0, 2]");
    // Axis 0, k=1, asc
    assert_eq!(lines[4], "[1, 3, 2]");
    assert_eq!(lines[5], "[1, 3, 2]");
    assert_eq!(lines[6], "[4, 5, 4, 2, 7, 1]");
    assert_eq!(lines[7], "[1, 0, 1, 1, 1, 0]");
    // Zero unselected extent
    assert_eq!(lines[8], "[0, 2]");
    assert_eq!(lines[9], "[0, 2]");
    assert_eq!(lines[10], "[]");
    assert_eq!(lines[11], "[]");
    // Exact i64 > 2^53
    assert_eq!(lines[15], "[3, 1, 0]");
    // Exact u64 > 2^53 + u64::MAX
    assert_eq!(lines[19], "[1, 2, 0]");
}
