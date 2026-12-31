//! Executable host Cranelift tests for zero-copy compact scalar fields (`#4442`).
//!
//! Uses a standalone `MirProgram` without `fixture()`'s `nota(...)` helpers so the
//! compiled object directly validates compact field view formation, valid zeros,
//! backing reuse, empty domains, and runtime length rejection against `runtime/clif`.

use super::*;
use radix_types::{
    FieldLayout, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateBinOp, SpacePredicateExpr, SpaceRef,
};

fn tensor_1d_ty(types: &mut TypeTable, elem: radix_types::TypeId, len: u64) -> MirType {
    let dim = types.intern_index(IndexExpr::Literal(len));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    MirType::semantic(types.tensor_with_shape(elem, shape))
}

fn register_filtered_row_space(types: &mut TypeTable, interner: &mut Interner, id: DefId) {
    let int_ty = types.primitive(Primitive::Int);
    let extent = types.intern_index(IndexExpr::Literal(3));
    let axis = SpaceAxisSpec {
        name: interner.intern("id"),
        def_id: DefId(id.0 + 100),
        origin: None,
        order: 0,
        ty: int_ty,
        domain: SpaceAxisDomain::Values(vec![
            SpaceAxisValue::Int(10),
            SpaceAxisValue::Int(20),
            SpaceAxisValue::Int(30),
        ]),
        extent,
        requires_runtime_uniqueness_check: false,
    };
    let pred = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::NotEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(20))),
    };
    types.register_space_domain(
        id,
        SpaceDomainSpec {
            space_def_id: id,
            type_param_names: vec![],
            axes: vec![axis],
            predicate: pred,
            methods: vec![],
        },
    );
}

fn register_empty_space(types: &mut TypeTable, interner: &mut Interner, id: DefId) {
    let int_ty = types.primitive(Primitive::Int);
    let extent = types.intern_index(IndexExpr::Literal(2));
    let axis = SpaceAxisSpec {
        name: interner.intern("id"),
        def_id: DefId(id.0 + 100),
        origin: None,
        order: 0,
        ty: int_ty,
        domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(1), SpaceAxisValue::Int(2)]),
        extent,
        requires_runtime_uniqueness_check: false,
    };
    types.register_space_domain(
        id,
        SpaceDomainSpec {
            space_def_id: id,
            type_param_names: vec![],
            axes: vec![axis],
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(false)),
            methods: vec![],
        },
    );
}

fn standalone_program(types: &TypeTable, temps: Vec<MirTemp>, blocks: Vec<MirBlock>) -> MirProgram {
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let dummy = function(
        0,
        vec![],
        vec![],
        vec![],
        vec![block(0, vec![], MirTerminatorKind::Return(None))],
        vacuum,
    );
    let entry = function(1, vec![], vec![], temps, blocks, vacuum);
    MirProgram {
        functions: vec![dummy, entry],
    }
}

fn push_tensor_from_flat_f32(
    statements: &mut Vec<MirStatement>,
    temps: &mut Vec<MirTemp>,
    types: &mut TypeTable,
    next_temp: &mut u32,
    values: &[f32],
) -> (u32, MirType) {
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list_elem_ty = MirType::semantic(types.array(f32_ty));
    let int_ty = types.primitive(Primitive::Int);
    let shape_list_ty = MirType::semantic(types.array(int_ty));
    let t_ty = tensor_1d_ty(types, f32_ty, values.len() as u64);

    let flat_id = *next_temp;
    *next_temp += 1;
    let shape_id = *next_temp;
    *next_temp += 1;
    let tensor_id = *next_temp;
    *next_temp += 1;

    temps.extend([
        temp(flat_id, list_elem_ty),
        temp(shape_id, shape_list_ty),
        temp(tensor_id, t_ty),
    ]);
    statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(flat_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list_elem_ty,
                fields: MirAggregateFields::Ordered(
                    values
                        .iter()
                        .map(|&v| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(
                                f64::from(v),
                            )))
                        })
                        .collect(),
                ),
            },
        }),
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(shape_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: shape_list_ty,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Constant(MirConstant::Int(values.len() as i64)),
                )]),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(tensor_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                args: vec![
                    MirOperand::Constant(MirConstant::Float(0.0)),
                    MirOperand::Temp(MirTempId(flat_id)),
                    MirOperand::Temp(MirTempId(shape_id)),
                ],
                return_ty: t_ty,
            },
        }),
    ]);
    (tensor_id, t_ty)
}

fn push_coord_get(
    statements: &mut Vec<MirStatement>,
    temps: &mut Vec<MirTemp>,
    types: &mut TypeTable,
    next_temp: &mut u32,
    receiver_id: u32,
    ordinal: i64,
    elem_ty: MirType,
) -> u32 {
    let int_ty = types.primitive(Primitive::Int);
    let coord_list_ty = MirType::semantic(types.array(int_ty));
    let coord_id = *next_temp;
    *next_temp += 1;
    let val_id = *next_temp;
    *next_temp += 1;
    temps.extend([temp(coord_id, coord_list_ty), temp(val_id, elem_ty)]);
    statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(coord_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: coord_list_ty,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Constant(MirConstant::Int(ordinal)),
                )]),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(val_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                args: vec![
                    MirOperand::Temp(MirTempId(receiver_id)),
                    MirOperand::Temp(MirTempId(coord_id)),
                ],
                return_ty: elem_ty,
            },
        }),
    ]);
    val_id
}

fn emit_assert_f32_eq(
    blocks: &mut Vec<MirBlock>,
    statements: Vec<MirStatement>,
    temps: &mut Vec<MirTemp>,
    types: &TypeTable,
    interner: &mut Interner,
    next_temp: &mut u32,
    cur_block: u32,
    next_block: &mut u32,
    actual_id: u32,
    expected: f64,
    msg: &str,
) -> u32 {
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let eq_id = *next_temp;
    *next_temp += 1;
    temps.push(temp(eq_id, bool_ty));
    let mut stmts = statements;
    stmts.push(assign(
        MirPlace::temp(MirTempId(eq_id)),
        eq_id,
        bool_ty,
        binary(
            MirBinOp::Eq,
            MirOperand::Temp(MirTempId(actual_id)),
            MirOperand::Constant(MirConstant::Float(expected)),
        ),
    ));
    let ok_block = *next_block;
    let fail_block = ok_block + 1;
    *next_block = fail_block + 1;
    blocks.push(block(
        cur_block,
        stmts,
        MirTerminatorKind::Branch {
            condition: MirOperand::Temp(MirTempId(eq_id)),
            then_block: MirBlockId(ok_block),
            else_block: MirBlockId(fail_block),
        },
    ));
    let sym = interner.intern(msg);
    blocks.push(block(
        fail_block,
        vec![statement(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Panic,
                args: vec![MirOperand::Constant(MirConstant::String(sym))],
                return_ty: never_ty,
            },
        })],
        MirTerminatorKind::Unreachable,
    ));
    ok_block
}

#[test]
fn compact_scalar_field_filtered_empty_zero_and_backing_reuse_execute_on_clif() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let row_id = DefId(500);
    let empty_id = DefId(501);
    register_filtered_row_space(&mut types, &mut interner, row_id);
    register_empty_space(&mut types, &mut interner, empty_id);

    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let int_ty = types.primitive(Primitive::Int);
    let coord_list_ty = MirType::semantic(types.array(int_ty));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let row_field_ty = MirType::semantic(types.intern(Type::Field {
        domain: SpaceRef::Named(row_id),
        element: f32_id,
        layout: FieldLayout::Compact,
    }));
    let empty_field_ty = MirType::semantic(types.intern(Type::Field {
        domain: SpaceRef::Named(empty_id),
        element: f32_id,
        layout: FieldLayout::Compact,
    }));

    let mut temps = Vec::new();
    let mut blocks = Vec::new();
    let mut stmts = Vec::new();
    let mut next_temp = 1;
    let mut cur_block = 0;
    let mut next_block = 1;

    // Filtered domain [10, 20, 30] without 20 -> 2 compact slots: [0.0 (valid zero), 30.5].
    let (buf_id, buf_ty) = push_tensor_from_flat_f32(
        &mut stmts,
        &mut temps,
        &mut types,
        &mut next_temp,
        &[0.0, 30.5],
    );
    let (empty_buf_id, empty_buf_ty) =
        push_tensor_from_flat_f32(&mut stmts, &mut temps, &mut types, &mut next_temp, &[]);

    let view_id = next_temp;
    next_temp += 1;
    let empty_view_id = next_temp;
    next_temp += 1;
    let write_coord_id = next_temp;
    next_temp += 1;
    temps.extend([
        temp(view_id, row_field_ty),
        temp(empty_view_id, empty_field_ty),
        temp(write_coord_id, coord_list_ty),
    ]);
    stmts.extend([
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(view_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: buf_ty,
                    target_ty: row_field_ty,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Temp(MirTempId(buf_id))],
                return_ty: row_field_ty,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(empty_view_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: empty_buf_ty,
                    target_ty: empty_field_ty,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Temp(MirTempId(empty_buf_id))],
                return_ty: empty_field_ty,
            },
        }),
    ]);

    // Check slot 0 (valid zero) and slot 1 (30.5) through the compact field view.
    let v0 = push_coord_get(
        &mut stmts,
        &mut temps,
        &mut types,
        &mut next_temp,
        view_id,
        0,
        f32_ty,
    );
    cur_block = emit_assert_f32_eq(
        &mut blocks,
        stmts,
        &mut temps,
        &types,
        &mut interner,
        &mut next_temp,
        cur_block,
        &mut next_block,
        v0,
        0.0,
        "slot 0 must be valid zero",
    );

    let mut stmts2 = Vec::new();
    let v1 = push_coord_get(
        &mut stmts2,
        &mut temps,
        &mut types,
        &mut next_temp,
        view_id,
        1,
        f32_ty,
    );
    cur_block = emit_assert_f32_eq(
        &mut blocks,
        stmts2,
        &mut temps,
        &types,
        &mut interner,
        &mut next_temp,
        cur_block,
        &mut next_block,
        v1,
        30.5,
        "slot 1 must be 30.5",
    );

    // Write 99.25 through the compact field view at slot 1, then verify backing reuse via `buf`.
    let mut stmts3 = vec![
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(write_coord_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: coord_list_ty,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Constant(MirConstant::Int(1)),
                )]),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                args: vec![
                    MirOperand::Temp(MirTempId(view_id)),
                    MirOperand::Temp(MirTempId(write_coord_id)),
                    MirOperand::Constant(MirConstant::Float(99.25)),
                ],
                return_ty: unit,
            },
        }),
    ];
    let b0 = push_coord_get(
        &mut stmts3,
        &mut temps,
        &mut types,
        &mut next_temp,
        buf_id,
        0,
        f32_ty,
    );
    cur_block = emit_assert_f32_eq(
        &mut blocks,
        stmts3,
        &mut temps,
        &types,
        &mut interner,
        &mut next_temp,
        cur_block,
        &mut next_block,
        b0,
        0.0,
        "backing slot 0 must stay 0.0",
    );

    let mut stmts4 = Vec::new();
    let b1 = push_coord_get(
        &mut stmts4,
        &mut temps,
        &mut types,
        &mut next_temp,
        buf_id,
        1,
        f32_ty,
    );
    cur_block = emit_assert_f32_eq(
        &mut blocks,
        stmts4,
        &mut temps,
        &types,
        &mut interner,
        &mut next_temp,
        cur_block,
        &mut next_block,
        b1,
        99.25,
        "backing slot 1 must reflect write through view",
    );
    blocks.push(block(cur_block, vec![], MirTerminatorKind::Return(None)));

    let program = standalone_program(&types, temps, blocks);
    let run = build_and_run("compact-field-host", &program, &types, &mut interner);
    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn compact_scalar_field_mismatched_length_fails_on_clif_runtime() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let row_id = DefId(502);
    register_filtered_row_space(&mut types, &mut interner, row_id);

    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let row_field_ty = MirType::semantic(types.intern(Type::Field {
        domain: SpaceRef::Named(row_id),
        element: f32_id,
        layout: FieldLayout::Compact,
    }));

    let mut temps = Vec::new();
    let mut stmts = Vec::new();
    let mut next_temp = 1;
    // Wrong length: 3 elements for a 2-member filtered domain.
    let (bad_buf_id, bad_buf_ty) = push_tensor_from_flat_f32(
        &mut stmts,
        &mut temps,
        &mut types,
        &mut next_temp,
        &[1.0, 2.0, 3.0],
    );
    let view_id = next_temp;
    temps.push(temp(view_id, row_field_ty));
    stmts.push(statement(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::temp(MirTempId(view_id))),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: bad_buf_ty,
                target_ty: row_field_ty,
                params: vec![],
                recovery: None,
                recovery_block: None,
                struct_defaults: vec![],
            }),
            args: vec![MirOperand::Temp(MirTempId(bad_buf_id))],
            return_ty: row_field_ty,
        },
    }));

    let program = standalone_program(
        &types,
        temps,
        vec![block(0, stmts, MirTerminatorKind::Return(None))],
    );
    let run = build_and_run("compact-field-bad-len", &program, &types, &mut interner);
    assert!(
        !run.status.success(),
        "mismatched backing length must fail at runtime; stdout={}",
        String::from_utf8_lossy(&run.stdout)
    );
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("compact field backing tensor extent or stride mismatch"),
        "unexpected stderr: {stderr}"
    );
}

fn register_exclusive_axis_space(
    types: &mut TypeTable,
    interner: &mut Interner,
    id: DefId,
    axis_name: &str,
    count: u64,
) -> SpaceRef {
    let int_ty = types.primitive(Primitive::Int);
    let extent = types.intern_index(IndexExpr::Literal(count));
    types.register_space_domain(
        id,
        SpaceDomainSpec {
            space_def_id: id,
            type_param_names: vec![],
            axes: vec![SpaceAxisSpec {
                name: interner.intern(axis_name),
                def_id: DefId(id.0 + 100),
                origin: None,
                order: 0,
                ty: int_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(i128::from(count)),
                    inclusive: false,
                    step: 1,
                },
                extent,
                requires_runtime_uniqueness_check: false,
            }],
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
            methods: vec![],
        },
    );
    SpaceRef::Named(id)
}

fn register_mapping_space(
    types: &mut TypeTable,
    id: DefId,
    domain: SpaceRef,
    codomain: SpaceRef,
) -> radix_types::TypeId {
    types.register_space_mapping(
        id,
        radix_types::space::SpaceMappingSpec {
            type_param_names: vec![],
            domain,
            codomain,
            alias: None,
        },
    );
    types.intern(Type::Point(SpaceRef::Named(id)))
}

fn push_tensor_from_flat_u8(
    statements: &mut Vec<MirStatement>,
    temps: &mut Vec<MirTemp>,
    types: &mut TypeTable,
    next_temp: &mut u32,
    values: &[u8],
) -> (u32, MirType) {
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let list_elem_ty = MirType::semantic(types.array(u8_ty));
    let int_ty = types.primitive(Primitive::Int);
    let shape_list_ty = MirType::semantic(types.array(int_ty));
    let t_ty = tensor_1d_ty(types, u8_ty, values.len() as u64);

    let flat_id = *next_temp;
    *next_temp += 1;
    let shape_id = *next_temp;
    *next_temp += 1;
    let tensor_id = *next_temp;
    *next_temp += 1;

    temps.extend([
        temp(flat_id, list_elem_ty),
        temp(shape_id, shape_list_ty),
        temp(tensor_id, t_ty),
    ]);
    statements.extend([
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(flat_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list_elem_ty,
                fields: MirAggregateFields::Ordered(
                    values
                        .iter()
                        .map(|&v| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                i64::from(v),
                            )))
                        })
                        .collect(),
                ),
            },
        }),
        statement(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(shape_id)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: shape_list_ty,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Constant(MirConstant::Int(values.len() as i64)),
                )]),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(tensor_id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                args: vec![
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Temp(MirTempId(flat_id)),
                    MirOperand::Temp(MirTempId(shape_id)),
                ],
                return_ty: t_ty,
            },
        }),
    ]);
    (tensor_id, t_ty)
}

fn emit_assert_int_eq(
    blocks: &mut Vec<MirBlock>,
    mut stmts: Vec<MirStatement>,
    temps: &mut Vec<MirTemp>,
    types: &TypeTable,
    interner: &mut Interner,
    next_temp: &mut u32,
    cur_block: u32,
    next_block: &mut u32,
    actual_id: u32,
    expected: i64,
    msg: &str,
) -> u32 {
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let eq_id = *next_temp;
    *next_temp += 1;
    temps.push(temp(eq_id, bool_ty));
    stmts.push(assign(
        MirPlace::temp(MirTempId(eq_id)),
        eq_id,
        bool_ty,
        binary(
            MirBinOp::Eq,
            MirOperand::Temp(MirTempId(actual_id)),
            MirOperand::Constant(MirConstant::Int(expected)),
        ),
    ));
    let ok_block = *next_block;
    let fail_block = ok_block + 1;
    *next_block = fail_block + 1;
    blocks.push(block(
        cur_block,
        stmts,
        MirTerminatorKind::Branch {
            condition: MirOperand::Temp(MirTempId(eq_id)),
            then_block: MirBlockId(ok_block),
            else_block: MirBlockId(fail_block),
        },
    ));
    let sym = interner.intern(msg);
    blocks.push(block(
        fail_block,
        vec![statement(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Panic,
                args: vec![MirOperand::Constant(MirConstant::String(sym))],
                return_ty: never_ty,
            },
        })],
        MirTerminatorKind::Unreachable,
    ));
    ok_block
}

#[test]
fn compact_mapping_point_field_roundtrips_boards_rules_and_partial_domain_on_clif() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let _inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let u8_id = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u8_ty = MirType::semantic(u8_id);

    let cell = register_exclusive_axis_space(&mut types, &mut interner, DefId(600), "cell", 8);
    let bit = register_exclusive_axis_space(&mut types, &mut interner, DefId(601), "bit", 2);
    let nbhd = register_exclusive_axis_space(&mut types, &mut interner, DefId(602), "nbhd", 8);
    let tri = register_exclusive_axis_space(&mut types, &mut interner, DefId(603), "tri", 3);
    let board_slot =
        register_exclusive_axis_space(&mut types, &mut interner, DefId(604), "slot", 256);
    let rule_slot =
        register_exclusive_axis_space(&mut types, &mut interner, DefId(605), "rslot", 2);
    let tri_slot =
        register_exclusive_axis_space(&mut types, &mut interner, DefId(606), "tslot", 27);

    let board_pt = register_mapping_space(&mut types, DefId(610), cell, bit.clone());
    let rule_pt = register_mapping_space(&mut types, DefId(611), nbhd, bit);
    let tri_pt = register_mapping_space(&mut types, DefId(612), tri.clone(), tri);

    let board_field_ty = MirType::semantic(types.intern(Type::Field {
        domain: board_slot,
        element: board_pt,
        layout: FieldLayout::Compact,
    }));
    let rule_field_ty = MirType::semantic(types.intern(Type::Field {
        domain: rule_slot,
        element: rule_pt,
        layout: FieldLayout::Compact,
    }));
    let tri_field_ty = MirType::semantic(types.intern(Type::Field {
        domain: tri_slot,
        element: tri_pt,
        layout: FieldLayout::Compact,
    }));

    let mut temps = Vec::new();
    let mut blocks = Vec::new();
    let mut stmts = Vec::new();
    let mut next_temp = 1;
    let mut cur_block = 0;
    let mut next_block = 1;

    let all_boards: Vec<u8> = (0..=255).collect();
    let (board_buf_id, board_buf_ty) = push_tensor_from_flat_u8(
        &mut stmts,
        &mut temps,
        &mut types,
        &mut next_temp,
        &all_boards,
    );
    let (rule_buf_id, rule_buf_ty) = push_tensor_from_flat_u8(
        &mut stmts,
        &mut temps,
        &mut types,
        &mut next_temp,
        &[0, 255],
    );
    let all_tris: Vec<u8> = (0..27).collect();
    let (tri_buf_id, tri_buf_ty) = push_tensor_from_flat_u8(
        &mut stmts,
        &mut temps,
        &mut types,
        &mut next_temp,
        &all_tris,
    );

    let board_view_id = next_temp;
    next_temp += 1;
    let rule_view_id = next_temp;
    next_temp += 1;
    let tri_view_id = next_temp;
    next_temp += 1;
    temps.extend([
        temp(board_view_id, board_field_ty),
        temp(rule_view_id, rule_field_ty),
        temp(tri_view_id, tri_field_ty),
    ]);

    for (dst, dst_ty, src, src_ty) in [
        (board_view_id, board_field_ty, board_buf_id, board_buf_ty),
        (rule_view_id, rule_field_ty, rule_buf_id, rule_buf_ty),
        (tri_view_id, tri_field_ty, tri_buf_id, tri_buf_ty),
    ] {
        stmts.push(statement(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(dst))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: src_ty,
                    target_ty: dst_ty,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Temp(MirTempId(src))],
                return_ty: dst_ty,
            },
        }));
    }

    // Verify all 256 boards read back identically.
    for ordinal in 0..256_i64 {
        let got = push_coord_get(
            &mut stmts,
            &mut temps,
            &mut types,
            &mut next_temp,
            board_view_id,
            ordinal,
            u8_ty,
        );
        cur_block = emit_assert_int_eq(
            &mut blocks,
            stmts,
            &mut temps,
            &types,
            &mut interner,
            &mut next_temp,
            cur_block,
            &mut next_block,
            got,
            ordinal,
            "board ordinal mismatch",
        );
        stmts = Vec::new();
    }

    // Verify rule 0 (first) and rule 255 (last).
    for (slot, expected) in [(0_i64, 0_i64), (1_i64, 255_i64)] {
        let got = push_coord_get(
            &mut stmts,
            &mut temps,
            &mut types,
            &mut next_temp,
            rule_view_id,
            slot,
            u8_ty,
        );
        cur_block = emit_assert_int_eq(
            &mut blocks,
            stmts,
            &mut temps,
            &types,
            &mut interner,
            &mut next_temp,
            cur_block,
            &mut next_block,
            got,
            expected,
            "rule ordinal mismatch",
        );
        stmts = Vec::new();
    }

    // Verify all 27 canonical TriMap ordinals (0..=26 in u8 with 27..=255 unused).
    for ordinal in 0..27_i64 {
        let got = push_coord_get(
            &mut stmts,
            &mut temps,
            &mut types,
            &mut next_temp,
            tri_view_id,
            ordinal,
            u8_ty,
        );
        cur_block = emit_assert_int_eq(
            &mut blocks,
            stmts,
            &mut temps,
            &types,
            &mut interner,
            &mut next_temp,
            cur_block,
            &mut next_block,
            got,
            ordinal,
            "tri ordinal mismatch",
        );
        stmts = Vec::new();
    }

    blocks.push(block(cur_block, stmts, MirTerminatorKind::Return(None)));
    let program = standalone_program(&types, temps, blocks);
    let run = build_and_run(
        "compact-mapping-field-host",
        &program,
        &types,
        &mut interner,
    );
    assert!(
        run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn compact_mapping_point_field_rejects_noncanonical_payload_on_clif_runtime() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let _inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);

    let tri = register_exclusive_axis_space(&mut types, &mut interner, DefId(620), "tri", 3);
    let tri_slot = register_exclusive_axis_space(&mut types, &mut interner, DefId(621), "tslot", 3);
    let tri_pt = register_mapping_space(&mut types, DefId(622), tri.clone(), tri);
    let tri_field_ty = MirType::semantic(types.intern(Type::Field {
        domain: tri_slot,
        element: tri_pt,
        layout: FieldLayout::Compact,
    }));

    let mut temps = Vec::new();
    let mut stmts = Vec::new();
    let mut next_temp = 1;
    // 27 is the first unused/noncanonical bit pattern for a 27-member mapping in u8.
    let (bad_buf_id, bad_buf_ty) = push_tensor_from_flat_u8(
        &mut stmts,
        &mut temps,
        &mut types,
        &mut next_temp,
        &[0, 26, 27],
    );
    let view_id = next_temp;
    temps.push(temp(view_id, tri_field_ty));
    stmts.push(statement(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::temp(MirTempId(view_id))),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: bad_buf_ty,
                target_ty: tri_field_ty,
                params: vec![],
                recovery: None,
                recovery_block: None,
                struct_defaults: vec![],
            }),
            args: vec![MirOperand::Temp(MirTempId(bad_buf_id))],
            return_ty: tri_field_ty,
        },
    }));

    let program = standalone_program(
        &types,
        temps,
        vec![block(0, stmts, MirTerminatorKind::Return(None))],
    );
    let run = build_and_run(
        "compact-mapping-field-noncanonical",
        &program,
        &types,
        &mut interner,
    );
    assert!(
        !run.status.success(),
        "noncanonical mapping ordinal 27 must fail at runtime; stdout={}",
        String::from_utf8_lossy(&run.stdout)
    );
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(
        stderr.contains("compact field backing storage failed length, alignment, or value check"),
        "unexpected stderr: {stderr}"
    );
}
