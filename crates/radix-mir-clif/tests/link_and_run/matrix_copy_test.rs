//! Executable matrix copy, projected-store and nested-operand regressions. The
//! oracles are register-value semantics: a whole-value assignment or a repeated
//! nested operand owns independent storage, while a projected store mutates only
//! its receiver.

use super::*;

fn matrix_type(types: &mut TypeTable, rows: u8, columns: u8) -> MirType {
    let element = types.primitive(Primitive::Int);
    let rows = types.intern_index(IndexExpr::Literal(u64::from(rows)));
    let columns = types.intern_index(IndexExpr::Literal(u64::from(columns)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, columns]));
    MirType::semantic(types.intern(Type::Matrix(element, shape)))
}

fn cell_matrix(types: &mut TypeTable, cells: &[i64]) -> (MirType, Vec<MirAggregateItem>) {
    let matrix = matrix_type(types, 1, cells.len() as u8);
    let items = cells
        .iter()
        .map(|cell| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(*cell))))
        .collect();
    (matrix, items)
}

/// Build a coordinate-list temp and a `TensorGet` of `receiver` at those axes.
fn get_at(
    types: &mut TypeTable,
    temps: &mut Vec<MirTemp>,
    statements: &mut Vec<MirStatement>,
    receiver: u32,
    result_ty: MirType,
    axis: &[i64],
    id: u32,
) -> u32 {
    let element = MirType::semantic(types.primitive(Primitive::Int));
    let list = MirType::semantic(types.array(element.semantic_id()));
    let items = axis
        .iter()
        .map(|value| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(*value))))
        .collect();
    temps.push(temp(id, list));
    temps.push(temp(id + 1, result_ty.clone()));
    statements.push(statement(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(id)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: list,
            fields: MirAggregateFields::Ordered(items),
        },
    }));
    statements.push(statement(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::temp(MirTempId(id + 1))),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
            args: vec![
                MirOperand::Temp(MirTempId(receiver)),
                MirOperand::Temp(MirTempId(id)),
            ],
            return_ty: result_ty,
        },
    }));
    id + 1
}

#[test]
fn matrix_assignment_copies_while_projected_stores_mutate_the_receiver() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let (matrix, cells) = cell_matrix(&mut types, &[7, 8]);
    let entry = &mut program.functions[1];
    entry.temps.push(temp(1, matrix.clone()));
    entry.temps.push(temp(2, matrix.clone()));
    let place = |id| MirPlace::temp(MirTempId(id));
    let statements = &mut entry.blocks[0].statements;
    statements.push(statement(MirStatementKind::Construct {
        destination: place(1),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Matrix,
            ty: matrix.clone(),
            fields: MirAggregateFields::Ordered(cells),
        },
    }));
    // Whole-value assignment: the destination owns independent storage.
    statements.push(assign(
        place(2),
        0,
        matrix.clone(),
        MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
    ));
    // Projected store: only the receiver's cell changes.
    let index = temp(3, MirType::semantic(types.array(number.semantic_id())));
    entry.temps.push(index);
    statements.push(statement(MirStatementKind::Construct {
        destination: place(3),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: MirType::semantic(types.array(number.semantic_id())),
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
            ]),
        },
    }));
    statements.push(statement(MirStatementKind::RuntimeCall {
        destination: None,
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            args: vec![
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Temp(MirTempId(3)),
                MirOperand::Constant(MirConstant::Int(99)),
            ],
            return_ty: unit.clone(),
        },
    }));
    let mut next = 4;
    for (receiver, axis) in [(1, [0, 0]), (2, [0, 0]), (2, [0, 1])] {
        next = get_at(
            &mut types,
            &mut entry.temps,
            statements,
            receiver,
            number.clone(),
            &axis,
            next,
        );
        statements.push(nota(MirOperand::Temp(MirTempId(next)), unit.clone()));
        next += 1;
    }
    let run = build_and_run(
        "matrix-assignment-copy",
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
        "3628800\n1.5\ntrue\n99\n7\n8\n"
    );
}

#[test]
fn matrix_repeated_nested_operands_own_independent_cells() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let (matrix, cells) = cell_matrix(&mut types, &[7, 8]);
    let rows = types.intern_index(IndexExpr::Literal(2));
    let one = types.intern_index(IndexExpr::Literal(1));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, one]));
    let outer = MirType::semantic(types.intern(Type::Matrix(matrix.semantic_id(), shape)));
    let entry = &mut program.functions[1];
    entry.temps.push(temp(1, matrix.clone()));
    entry.temps.push(temp(2, outer.clone()));
    let place = |id| MirPlace::temp(MirTempId(id));
    let statements = &mut entry.blocks[0].statements;
    statements.push(statement(MirStatementKind::Construct {
        destination: place(1),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Matrix,
            ty: matrix.clone(),
            fields: MirAggregateFields::Ordered(cells),
        },
    }));
    // The same matrix temp feeds both outer cells.
    statements.push(statement(MirStatementKind::Construct {
        destination: place(2),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Matrix,
            ty: outer.clone(),
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Temp(MirTempId(1))),
                MirAggregateItem::Operand(MirOperand::Temp(MirTempId(1))),
            ]),
        },
    }));
    let list = MirType::semantic(types.array(number.semantic_id()));
    entry.temps.push(temp(3, list.clone()));
    statements.push(statement(MirStatementKind::Construct {
        destination: place(3),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: list.clone(),
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
            ]),
        },
    }));
    statements.push(statement(MirStatementKind::RuntimeCall {
        destination: None,
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            args: vec![
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Temp(MirTempId(3)),
                MirOperand::Constant(MirConstant::Int(99)),
            ],
            return_ty: unit.clone(),
        },
    }));
    let mut next = 4;
    for row in 0..2 {
        // Literal projection of the outer cell: a read, not a copy.
        entry.temps.push(temp(next, matrix.clone()));
        statements.push(assign(
            place(next),
            0,
            matrix.clone(),
            MirValueKind::Operand(MirOperand::Place(MirPlace {
                base: MirPlaceBase::Temp(MirTempId(2)),
                projections: vec![MirProjection::MatrixCell { row, column: 0 }],
            })),
        ));
        let element = next;
        next += 1;
        let value = get_at(
            &mut types,
            &mut entry.temps,
            statements,
            element,
            number.clone(),
            &[0, 0],
            next,
        );
        statements.push(nota(MirOperand::Temp(MirTempId(value)), unit.clone()));
        next = value + 1;
    }
    let value = get_at(
        &mut types,
        &mut entry.temps,
        statements,
        1,
        number.clone(),
        &[0, 0],
        next,
    );
    statements.push(nota(MirOperand::Temp(MirTempId(value)), unit.clone()));
    let run = build_and_run(
        "matrix-nested-operands",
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
        "3628800\n1.5\ntrue\n7\n7\n99\n"
    );
}

#[test]
fn matrix_owned_parameter_crosses_the_host_call_boundary_without_a_copy() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let list = MirType::semantic(types.array(number.semantic_id()));
    let (matrix, _) = cell_matrix(&mut types, &[7, 8]);
    // An owned parameter crosses the call as one handle, without a copy: the callee's
    // projected store is visible through the caller's temp and through the return.
    // A caller that keeps its value duplicates it before the call.
    let parameter = MirLocalId(0);
    program.functions.push(function(
        2,
        vec![MirParam {
            local: parameter,
            name: None,
            ty: matrix.clone(),
            mode: MirParamMode::Owned,
            span: span(),
        }],
        vec![MirLocal {
            id: parameter,
            name: None,
            ty: matrix.clone(),
            mutable: true,
            span: span(),
        }],
        vec![temp(1, list.clone())],
        vec![block(
            0,
            vec![
                statement(MirStatementKind::Construct {
                    destination: MirPlace::temp(MirTempId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list.clone(),
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                        ]),
                    },
                }),
                statement(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                        args: vec![
                            MirOperand::Place(MirPlace::local(parameter)),
                            MirOperand::Temp(MirTempId(1)),
                            MirOperand::Constant(MirConstant::Int(40)),
                        ],
                        return_ty: unit.clone(),
                    },
                }),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(parameter)))),
        )],
        matrix.clone(),
    ));
    let entry = &mut program.functions[1];
    entry.temps.push(temp(1, matrix.clone()));
    entry.temps.push(temp(2, matrix.clone()));
    let statements = &mut entry.blocks[0].statements;
    statements.push(statement(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(1)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Matrix,
            ty: matrix.clone(),
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(7))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(8))),
            ]),
        },
    }));
    statements.push(statement(MirStatementKind::Call {
        destination: Some(MirPlace::temp(MirTempId(2))),
        callee: MirCallee::Function(MirFunctionId(2)),
        args: vec![MirOperand::Temp(MirTempId(1))],
    }));
    let mut next = 3;
    for receiver in [1, 2] {
        next = get_at(
            &mut types,
            &mut entry.temps,
            statements,
            receiver,
            number.clone(),
            &[0, 0],
            next,
        );
        statements.push(nota(MirOperand::Temp(MirTempId(next)), unit.clone()));
        next += 1;
    }
    let run = build_and_run(
        "matrix-owned-parameter",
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
        "3628800\n1.5\ntrue\n40\n40\n"
    );
}

#[test]
fn matrix_wide_bits_cells_own_arena_storage_after_source_frame_reuse() {
    let (mut program, mut types) = fixture(vec![], vec![]);
    let bits128 = MirType::semantic(types.intern(Type::Bits(radix_types::BitsWidth::Width(128))));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let rows = types.intern_index(IndexExpr::Literal(1));
    let columns = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, columns]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(bits128.semantic_id(), shape)));
    let index_element = MirType::semantic(types.primitive(Primitive::Int));
    let index_list = MirType::semantic(types.array(index_element.semantic_id()));

    // Function 2 constructs a 1x2 matrix of bits[128] from stack-allocated
    // constants and returns the matrix handle so its stack frame is popped.
    let mut interner = Interner::new();
    program.functions.push(function(
        2,
        vec![],
        vec![],
        vec![
            temp(1, matrix.clone()),
            temp(2, bits128.clone()),
            temp(3, bits128.clone()),
        ],
        vec![block(
            0,
            vec![
                statement(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(2)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(17))),
                        ty: bits128.clone(),
                        span: span(),
                    },
                }),
                statement(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(3)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(42))),
                        ty: bits128.clone(),
                        span: span(),
                    },
                }),
                statement(MirStatementKind::Construct {
                    destination: MirPlace::temp(MirTempId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Matrix,
                        ty: matrix.clone(),
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Temp(MirTempId(2))),
                            MirAggregateItem::Operand(MirOperand::Temp(MirTempId(3))),
                        ]),
                    },
                }),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
        )],
        matrix.clone(),
    ));

    // Function 3 overwrites the same stack depth with different wide bits values.
    program.functions.push(function(
        3,
        vec![],
        vec![],
        vec![temp(1, bits128.clone())],
        vec![block(
            0,
            vec![statement(MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(99))),
                    ty: bits128.clone(),
                    span: span(),
                },
            })],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
        )],
        bits128.clone(),
    ));

    let entry = &mut program.functions[1];
    entry.temps.push(temp(1, matrix.clone()));
    entry.temps.push(temp(2, bits128.clone()));
    entry.temps.push(temp(3, index_list.clone()));
    entry.temps.push(temp(4, bits128.clone()));
    entry.temps.push(temp(5, index_list));
    entry.temps.push(temp(6, bits128.clone()));
    let statements = &mut entry.blocks[0].statements;
    statements.push(statement(MirStatementKind::Call {
        destination: Some(MirPlace::temp(MirTempId(1))),
        callee: MirCallee::Function(MirFunctionId(2)),
        args: vec![],
    }));
    statements.push(statement(MirStatementKind::Call {
        destination: Some(MirPlace::temp(MirTempId(2))),
        callee: MirCallee::Function(MirFunctionId(3)),
        args: vec![],
    }));
    // Read both cells back after the producing frame's stack slots were reused.
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let mut next = 7;
    for (col, expected) in [(0, 17u64), (1, 42u64)] {
        next = get_at(
            &mut types,
            &mut entry.temps,
            statements,
            1,
            bits128.clone(),
            &[0, col],
            next,
        );
        let expected_temp = next + 1;
        let eq_temp = next + 2;
        entry.temps.push(temp(expected_temp, bits128.clone()));
        entry.temps.push(temp(eq_temp, bool_ty.clone()));
        statements.push(statement(MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(expected_temp)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(expected))),
                ty: bits128.clone(),
                span: span(),
            },
        }));
        statements.push(statement(MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(eq_temp)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs: MirOperand::Temp(MirTempId(next)),
                    rhs: MirOperand::Temp(MirTempId(expected_temp)),
                },
                ty: bool_ty.clone(),
                span: span(),
            },
        }));
        statements.push(nota(MirOperand::Temp(MirTempId(eq_temp)), unit.clone()));
        next += 3;
    }

    let run = build_and_run("matrix-wide-bits-cells", &program, &types, &mut interner);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "3628800\n1.5\ntrue\ntrue\ntrue\n"
    );
}
