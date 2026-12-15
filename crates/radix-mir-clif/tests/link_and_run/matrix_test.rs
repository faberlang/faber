//! Executable matrix dynamic indexing regressions.

use super::*;

#[test]
fn matrix_optional_read_preserves_unsigned_payload_tag() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let element = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let axis = types.intern_index(IndexExpr::Literal(1));
    let shape = types.intern_index(IndexExpr::Tuple(vec![axis, axis]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(element.semantic_id(), shape)));
    let index = MirType::semantic(types.array(types.primitive(Primitive::Int)));
    let optional = MirType::semantic(types.option(element.semantic_id()));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let place = |id| MirPlace::temp(MirTempId(id));
    let operand = |id| MirOperand::Temp(MirTempId(id));
    program.functions[1]
        .temps
        .extend([temp(1, matrix), temp(2, index), temp(3, optional)]);
    program.functions[1].blocks[0].statements.extend([
        statement(MirStatementKind::Construct {
            destination: place(1),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Matrix,
                ty: matrix,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                )]),
            },
        }),
        statement(MirStatementKind::Construct {
            destination: place(2),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: index,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                ]),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(place(3)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                args: vec![operand(1), operand(2)],
                return_ty: optional,
            },
        }),
        nota(operand(3), unit),
    ]);
    let run = build_and_run(
        "matrix-optional-u64",
        &program,
        &types,
        &mut Interner::new(),
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n18446744073709551615\n"
    );
}

#[test]
fn matrix_length_counts_cells_including_empty_axes() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let element = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    for (id, rows, columns) in [
        (1, 2, 3),
        (3, 0, 255),
        (5, 255, 0),
        (7, 5, 4),
        (9, 255, 1),
        (11, 1, 255),
    ] {
        let r = types.intern_index(IndexExpr::Literal(rows));
        let c = types.intern_index(IndexExpr::Literal(columns));
        let shape = types.intern_index(IndexExpr::Tuple(vec![r, c]));
        let matrix = MirType::semantic(types.intern(Type::Matrix(element.semantic_id(), shape)));
        let matrix_place = MirPlace::temp(MirTempId(id));
        let length_place = MirPlace::temp(MirTempId(id + 1));
        program.functions[1]
            .temps
            .extend([temp(id, matrix), temp(id + 1, element)]);
        program.functions[1].blocks[0].statements.extend([
            statement(MirStatementKind::Construct {
                destination: matrix_place,
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Matrix,
                    ty: matrix,
                    fields: MirAggregateFields::Ordered(
                        (0..rows * columns)
                            .map(|_| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1)))
                            })
                            .collect(),
                    ),
                },
            }),
            statement(MirStatementKind::RuntimeCall {
                destination: Some(length_place),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                    args: vec![MirOperand::Temp(MirTempId(id))],
                    return_ty: element,
                },
            }),
            nota(MirOperand::Temp(MirTempId(id + 1)), unit),
        ]);
    }
    let run = build_and_run("matrix-length", &program, &types, &mut Interner::new());
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n6\n0\n0\n20\n255\n255\n"
    );
}

#[test]
fn matrix_dynamic_index_errors_precede_rank_and_optional_misses() {
    for (coordinates, store, optional, expected) in [
        (
            vec![0, 0, -1],
            false,
            true,
            Some("tensor get invalid index"),
        ),
        (vec![-1], true, false, Some("tensor set invalid index")),
        (vec![2, 0], false, true, None),
        (vec![0, 0, 0], false, true, None),
        (vec![0, 2], true, false, Some("tensor set invalid index")),
    ] {
        let (mut program, mut types) = fixture(vec![], vec![]);
        let element = MirType::semantic(types.primitive(Primitive::Int));
        let axis = types.intern_index(IndexExpr::Literal(1));
        let shape = types.intern_index(IndexExpr::Tuple(vec![axis, axis]));
        let matrix = MirType::semantic(types.intern(Type::Matrix(element.semantic_id(), shape)));
        let index = MirType::semantic(types.array(element.semantic_id()));
        let output = if optional {
            MirType::semantic(types.option(element.semantic_id()))
        } else {
            element
        };
        let unit = MirType::semantic(types.primitive(Primitive::Void));
        let place = |id| MirPlace::temp(MirTempId(id));
        program.functions[1]
            .temps
            .extend([temp(1, matrix), temp(2, index), temp(3, output)]);
        let mut args = vec![
            MirOperand::Temp(MirTempId(1)),
            MirOperand::Temp(MirTempId(2)),
        ];
        if store {
            args.push(MirOperand::Constant(MirConstant::Int(5)));
        }
        let statements = &mut program.functions[1].blocks[0].statements;
        statements.extend([
            statement(MirStatementKind::Construct {
                destination: place(1),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Matrix,
                    ty: matrix,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Constant(MirConstant::Int(7)),
                    )]),
                },
            }),
            statement(MirStatementKind::Construct {
                destination: place(2),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: index,
                    fields: MirAggregateFields::Ordered(
                        coordinates
                            .iter()
                            .map(|&n| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n)))
                            })
                            .collect(),
                    ),
                },
            }),
            statement(MirStatementKind::RuntimeCall {
                destination: (!store).then(|| place(3)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(if store {
                        MirCollectionOp::TensorSet
                    } else {
                        MirCollectionOp::TensorGet
                    }),
                    args,
                    return_ty: if store { unit } else { output },
                },
            }),
        ]);
        if !store {
            statements.push(nota(MirOperand::Temp(MirTempId(3)), unit));
        }
        let run = build_and_run(
            "matrix-dynamic-index",
            &program,
            &types,
            &mut Interner::new(),
        );
        if let Some(message) = expected {
            assert!(!run.status.success(), "{coordinates:?}");
            assert!(
                String::from_utf8_lossy(&run.stderr).contains(message),
                "{coordinates:?}: {}",
                String::from_utf8_lossy(&run.stderr)
            );
        } else {
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&run.stdout),
                "3628800\n1.5\ntrue\nnone\n"
            );
        }
    }
}

#[test]
fn matrix_shaped_numeric_cast_keeps_rectangular_and_empty_shapes() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let integer = types.primitive(Primitive::Int);
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    for (id, rows, columns) in [(1, 2, 3), (3, 2, 0), (5, 0, 2)] {
        let r = types.intern_index(IndexExpr::Literal(rows));
        let c = types.intern_index(IndexExpr::Literal(columns));
        let shape = types.intern_index(IndexExpr::Tuple(vec![r, c]));
        let source = MirType::semantic(types.intern(Type::Matrix(integer, shape)));
        let target = MirType::semantic(types.intern(Type::Matrix(float, shape)));
        program.functions[1]
            .temps
            .extend([temp(id, source), temp(id + 1, target)]);
        program.functions[1].blocks[0].statements.extend([
            statement(MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(id)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Matrix,
                    ty: source,
                    fields: MirAggregateFields::Ordered(
                        (0..rows * columns)
                            .map(|n| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    i64::try_from(n + 1).unwrap(),
                                )))
                            })
                            .collect(),
                    ),
                },
            }),
            statement(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(id + 1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Shaped,
                        source_ty: source,
                        target_ty: target,
                        params: vec![],
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: vec![],
                    }),
                    args: vec![MirOperand::Temp(MirTempId(id))],
                    return_ty: target,
                },
            }),
            nota(MirOperand::Temp(MirTempId(id + 1)), unit),
        ]);
    }
    let (program, types, interner) =
        super::console_fixture_test::finish(&program, &types, &Interner::new(), true);
    let object = radix_mir_clif::emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(1)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &radix_mir_clif::StructMeta::default(),
    )
    .expect("matrix cast lowers");
    let name = radix_mir_clif::abi::LIST_LEN.name.as_bytes();
    assert!(
        !object
            .bytes
            .windows(name.len())
            .any(|window| window == name)
    );
    let run = build_and_run("matrix-shaped-cast", &program, &types, &mut Interner::new());
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\n[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n[[], []]\n[]\n"
    );
}

#[test]
fn matrix_shaped_compare_broadcasts_and_empty_shapes() {
    use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
    let (mut program, mut types) = fixture(vec![], vec![]);
    let integer = types.primitive(Primitive::Int);
    let element = MirType::semantic(integer);
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    for (id, rows, columns) in [(1, 2, 2), (5, 2, 0)] {
        let r = types.intern_index(IndexExpr::Literal(rows));
        let c = types.intern_index(IndexExpr::Literal(columns));
        let shape = types.intern_index(IndexExpr::Tuple(vec![r, c]));
        let matrix = MirType::semantic(types.intern(Type::Matrix(integer, shape)));
        program.functions[1].temps.extend([
            temp(id, matrix),
            temp(id + 1, boolean),
            temp(id + 2, boolean),
            temp(id + 3, boolean),
        ]);
        let statements = &mut program.functions[1].blocks[0].statements;
        statements.push(statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Matrix,
                ty: matrix,
                fields: MirAggregateFields::Ordered(
                    (0..rows * columns)
                        .map(|n| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::try_from(n + 1).unwrap(),
                            )))
                        })
                        .collect(),
                ),
            },
        }));
        for (offset, broadcast, args) in [
            (
                1,
                ShapedCompareBroadcast::ShapeScalar,
                vec![
                    MirOperand::Temp(MirTempId(id)),
                    MirOperand::Constant(MirConstant::Int(3)),
                ],
            ),
            (
                2,
                ShapedCompareBroadcast::ScalarShape,
                vec![
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Temp(MirTempId(id)),
                ],
            ),
            (
                3,
                ShapedCompareBroadcast::Shapes,
                vec![
                    MirOperand::Temp(MirTempId(id)),
                    MirOperand::Temp(MirTempId(id)),
                ],
            ),
        ] {
            statements.push(statement(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(id + offset))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ShapedCompare(MirShapedCompare {
                        op: ShapedCompareOp::Below,
                        family: ShapedFamily::Matrix,
                        broadcast,
                        element,
                        shape,
                    }),
                    args,
                    return_ty: boolean,
                },
            }));
            statements.push(nota(MirOperand::Temp(MirTempId(id + offset)), unit));
        }
    }
    let run = build_and_run(
        "matrix-compare-broadcast",
        &program,
        &types,
        &mut Interner::new(),
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\nfalse\ntrue\nfalse\ntrue\ntrue\ntrue\n"
    );
}
