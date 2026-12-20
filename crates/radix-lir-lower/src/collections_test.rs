//! Tests for extended collection, non-scalar `RuntimeArray`, `FormatValue` specs,
//! `Convert` recovery, spreads, and text/char/word-bit/pow/read-all/duplicate lowering.

use crate::{LowerConfig, lower_program_with_config};
use radix_lexer::{Interner, Span};
use radix_lir::validate;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirConstant, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, ValidatedMir,
};
use radix_types::{CharClassification, MirCollectionOp, Primitive, Type, TypeTable, WordBitOp};
use std::collections::HashMap;

fn make_program(
    types: TypeTable,
    interner: Interner,
    struct_fields: HashMap<radix_hir::DefId, HashMap<radix_lexer::Symbol, MirType>>,
    struct_field_order: HashMap<radix_hir::DefId, Vec<radix_lexer::Symbol>>,
    func: MirFunction,
) -> (radix_lir::Program, Interner) {
    let program = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    for (def, fields) in struct_fields {
        ctx.struct_fields.insert(def, fields.into_iter().collect());
    }
    for (def, order) in struct_field_order {
        ctx.struct_field_order.insert(def, order);
    }
    let validated =
        ValidatedMir::new(program, ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .unwrap_or_else(|e| panic!("LIR lowering failed: {e}"));
    validate(&lir).unwrap_or_else(|errs| panic!("LIR validation errors: {errs:?}"));
    (lir, interner)
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn local(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: Span::default(),
    }
}

fn ret_fn(
    locals: Vec<MirLocal>,
    ret_ty: MirType,
    stmts: Vec<MirStatement>,
    ret_local: Option<u32>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals,
        temps: vec![],
        return_ty: ret_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: stmts,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(
                    ret_local.map(|i| MirOperand::Place(MirPlace::local(MirLocalId(i)))),
                ),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

#[test]
fn lowers_list_of_strings_split_join_slice_and_replace() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let list_str_id = types.intern(Type::Array(str_id));
    let str_ty = MirType::semantic(str_id);
    let int_ty = MirType::semantic(int_id);
    let list_str_ty = MirType::semantic(list_str_id);
    let src_sym = interner.intern("\"a,b,c\"");
    let comma_sym = interner.intern("\",\"");
    let dash_sym = interner.intern("\"-\"");
    let b_sym = interner.intern("\"b\"");
    let z_sym = interner.intern("\"z\"");

    let func = ret_fn(
        vec![
            local(0, str_ty, true),
            local(1, list_str_ty, true),
            local(2, str_ty, true),
            local(3, str_ty, true),
        ],
        str_ty,
        vec![
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                        MirConstant::String(src_sym),
                    )),
                    ty: str_ty,
                    span: Span::default(),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Split),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::String(comma_sym)),
                    ],
                    return_ty: list_str_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Join),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Constant(MirConstant::String(dash_sym)),
                    ],
                    return_ty: str_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Replace),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        MirOperand::Constant(MirConstant::String(b_sym)),
                        MirOperand::Constant(MirConstant::String(z_sym)),
                    ],
                    return_ty: str_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Slice),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        MirOperand::Constant(MirConstant::Int(0)),
                        MirOperand::Constant(MirConstant::Int(3)),
                    ],
                    return_ty: str_ty,
                },
            }),
        ],
        Some(3),
    );
    let _ = int_ty;
    let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_text_split")
    );
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_text_join_list")
    );
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_text_replace")
    );
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_text_slice")
    );
}

#[test]
fn lowers_non_scalar_list_of_structs_and_nested_lists() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let int_ty = MirType::semantic(int_id);
    let str_ty = MirType::semantic(str_id);
    let def = radix_hir::DefId(42);
    let f_x = interner.intern("x");
    let f_name = interner.intern("name");
    let s_id = types.intern(Type::Struct(def));
    let s_ty = MirType::semantic(s_id);
    let list_s_id = types.intern(Type::Array(s_id));
    let list_s_ty = MirType::semantic(list_s_id);
    let list_int_id = types.intern(Type::Array(int_id));
    let list_list_int_id = types.intern(Type::Array(list_int_id));
    let list_int_ty = MirType::semantic(list_int_id);
    let list_list_int_ty = MirType::semantic(list_list_int_id);
    let hi_sym = interner.intern("\"hi\"");

    let mut fields = HashMap::new();
    fields.insert(f_x, int_ty);
    fields.insert(f_name, str_ty);
    let mut sf = HashMap::new();
    sf.insert(def, fields);
    let mut sfo = HashMap::new();
    sfo.insert(def, vec![f_x, f_name]);

    let func = ret_fn(
        vec![
            local(0, s_ty, true),
            local(1, list_s_ty, true),
            local(2, list_int_ty, true),
            local(3, list_list_int_ty, true),
            local(4, int_ty, true),
        ],
        int_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Struct(def),
                    ty: s_ty,
                    fields: MirAggregateFields::Named(vec![
                        radix_mir::MirNamedOperand {
                            name: f_x,
                            value: MirOperand::Constant(MirConstant::Int(7)),
                        },
                        radix_mir::MirNamedOperand {
                            name: f_name,
                            value: MirOperand::Constant(MirConstant::String(hi_sym)),
                        },
                    ]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(1)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_s_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    )]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(2)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_int_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Constant(MirConstant::Int(9)),
                    )]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(3)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_list_int_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    )]),
                },
            }),
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(4)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: radix_mir::MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![
                            radix_mir::MirProjection::Index(MirOperand::Constant(
                                MirConstant::Int(0),
                            )),
                            radix_mir::MirProjection::Field(f_x),
                        ],
                    })),
                    ty: int_ty,
                    span: Span::default(),
                },
            }),
        ],
        Some(4),
    );
    let (lir, _) = make_program(types, interner, sf, sfo, func);
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_arena_alloc")
    );
}

#[test]
fn lowers_format_spec_convert_recovery_char_class_pow_and_word_bit() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let bool_id = types.intern(Type::Primitive(Primitive::Bool));
    let f64_id = types.intern(Type::Primitive(Primitive::Float));
    let int_ty = MirType::semantic(int_id);
    let str_ty = MirType::semantic(str_id);
    let bool_ty = MirType::semantic(bool_id);
    let f64_ty = MirType::semantic(f64_id);
    let one_idx = types.intern_index(radix_types::IndexExpr::Literal(1));
    let char_id = types.intern(Type::BoundedString { capacity: one_idx });
    let char_ty = MirType::semantic(char_id);
    let spec_sym = interner.intern("\"05\"");
    let ch_sym = interner.intern("\"7\"");
    let num_sym = interner.intern("\"42\"");

    let func = ret_fn(
        vec![
            local(0, str_ty, true),
            local(1, int_ty, true),
            local(2, bool_ty, true),
            local(3, f64_ty, true),
            local(4, int_ty, true),
            local(5, char_ty, true),
        ],
        int_ty,
        vec![
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(5)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                        MirConstant::String(ch_sym),
                    )),
                    ty: char_ty,
                    span: Span::default(),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::FormatValue { spec: spec_sym },
                    args: vec![MirOperand::Constant(MirConstant::Int(7))],
                    return_ty: str_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: str_ty,
                        target_ty: int_ty,
                        params: vec![],
                        recovery: Some(MirOperand::Constant(MirConstant::Int(0))),
                        recovery_block: None,
                        struct_defaults: vec![],
                    }),
                    args: vec![MirOperand::Constant(MirConstant::String(num_sym))],
                    return_ty: int_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::CharClassification(CharClassification::Digit),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(5)))],
                    return_ty: bool_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Pow,
                    args: vec![
                        MirOperand::Constant(MirConstant::Float(2.0)),
                        MirOperand::Constant(MirConstant::Float(8.0)),
                    ],
                    return_ty: f64_ty,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(4))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::WordBit(WordBitOp::Ones),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    return_ty: int_ty,
                },
            }),
        ],
        Some(4),
    );
    let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_format_int_spec")
    );
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_text_parse_i64_status")
    );
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_char_class")
    );
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_pow_f64")
    );
}

#[test]
fn text_to_narrow_unsigned_recovery_checks_range_without_trapping() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let u8_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let str_ty = MirType::semantic(str_id);
    let u8_ty = MirType::semantic(u8_id);
    let val_sym = interner.intern("\"300\"");

    let func = ret_fn(
        vec![local(0, u8_ty, true)],
        u8_ty,
        vec![stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: str_ty,
                    target_ty: u8_ty,
                    params: vec![],
                    recovery: Some(MirOperand::Constant(MirConstant::UInt(0))),
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Constant(MirConstant::String(val_sym))],
                return_ty: u8_ty,
            },
        })],
        Some(0),
    );
    let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_text_parse_u64_status")
    );
    let f = &lir.functions[0];
    assert!(
        f.blocks
            .iter()
            .all(|b| !matches!(b.term, radix_lir::Term::Trap { .. })),
        "recoverable text -> u8 must not emit Trap terminator: {f:?}"
    );
    assert!(
        f.blocks.iter().any(|b| b.insts.iter().any(|inst| matches!(
            inst.op,
            radix_lir::Op::Cmp {
                op: radix_lir::CmpOp::ULe,
                ..
            }
        ))),
        "expected ULe range check before ok block: {f:?}"
    );
}

#[test]
fn lowers_map_construct_with_struct_and_list_values() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let int_ty = MirType::semantic(int_id);
    let def = radix_hir::DefId(77);
    let f_x = interner.intern("x");
    let s_id = types.intern(Type::Struct(def));
    let s_ty = MirType::semantic(s_id);
    let map_s_id = types.intern(Type::Map(str_id, s_id));
    let map_s_ty = MirType::semantic(map_s_id);
    let list_int_id = types.intern(Type::Array(int_id));
    let list_int_ty = MirType::semantic(list_int_id);
    let map_l_id = types.intern(Type::Map(str_id, list_int_id));
    let map_l_ty = MirType::semantic(map_l_id);
    let k_sym = interner.intern("\"k\"");

    let mut fields = HashMap::new();
    fields.insert(f_x, int_ty);
    let mut sf = HashMap::new();
    sf.insert(def, fields);
    let mut sfo = HashMap::new();
    sfo.insert(def, vec![f_x]);

    let func = ret_fn(
        vec![
            local(0, s_ty, true),
            local(1, map_s_ty, true),
            local(2, list_int_ty, true),
            local(3, map_l_ty, true),
        ],
        map_s_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Struct(def),
                    ty: s_ty,
                    fields: MirAggregateFields::Named(vec![radix_mir::MirNamedOperand {
                        name: f_x,
                        value: MirOperand::Constant(MirConstant::Int(42)),
                    }]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(1)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Map,
                    ty: map_s_ty,
                    fields: MirAggregateFields::Keyed(vec![radix_mir::MirKeyValueOperand {
                        key: MirOperand::Constant(MirConstant::String(k_sym)),
                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    }]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(2)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_int_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Constant(MirConstant::Int(1)),
                    )]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(3)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Map,
                    ty: map_l_ty,
                    fields: MirAggregateFields::Keyed(vec![radix_mir::MirKeyValueOperand {
                        key: MirOperand::Constant(MirConstant::String(k_sym)),
                        value: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    }]),
                },
            }),
        ],
        Some(1),
    );
    let (lir, _) = make_program(types, interner, sf, sfo, func);
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_arena_alloc")
    );
    assert!(
        lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_map_put")
    );
}

#[test]
fn refuses_value_kind_ptr_contains_and_struct_panic() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let bool_id = types.intern(Type::Primitive(Primitive::Bool));
    let never_id = types.intern(Type::Primitive(Primitive::Never));
    let int_ty = MirType::semantic(int_id);
    let bool_ty = MirType::semantic(bool_id);
    let never_ty = MirType::semantic(never_id);
    let def = radix_hir::DefId(88);
    let f_x = interner.intern("x");
    let s_id = types.intern(Type::Struct(def));
    let s_ty = MirType::semantic(s_id);
    let list_s_id = types.intern(Type::Array(s_id));
    let list_s_ty = MirType::semantic(list_s_id);

    let mut fields = HashMap::new();
    fields.insert(f_x, int_ty);
    let mut sf = HashMap::new();
    sf.insert(def, fields);
    let mut sfo = HashMap::new();
    sfo.insert(def, vec![f_x]);

    // 1. list<Struct>.contains(s) refuses cleanly instead of comparing pointers.
    let contains_fn = ret_fn(
        vec![
            local(0, s_ty, true),
            local(1, list_s_ty, true),
            local(2, bool_ty, true),
        ],
        bool_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Struct(def),
                    ty: s_ty,
                    fields: MirAggregateFields::Named(vec![radix_mir::MirNamedOperand {
                        name: f_x,
                        value: MirOperand::Constant(MirConstant::Int(1)),
                    }]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(1)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_s_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    )]),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Contains),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    ],
                    return_ty: bool_ty,
                },
            }),
        ],
        Some(2),
    );
    let prog = MirProgram {
        functions: vec![contains_fn],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    for (d, fs) in &sf {
        ctx.struct_fields
            .insert(*d, fs.iter().map(|(k, v)| (*k, *v)).collect());
    }
    for (d, ord) in &sfo {
        ctx.struct_field_order.insert(*d, ord.clone());
    }
    let validated = ValidatedMir::new(prog, ctx).expect("valid contains MIR");
    let err = lower_program_with_config(&validated, LowerConfig::canonical())
        .expect_err("list<Struct>.contains must refuse pointer-word comparison");
    assert!(
        matches!(
            err,
            crate::LowerError::Unsupported {
                feature: "runtime-call-collection",
                ..
            }
        ),
        "expected runtime-call-collection refusal, got {err:?}"
    );

    // 2. panic(struct) refuses cleanly instead of substituting placeholder text.
    let mut panic_fn = ret_fn(
        vec![local(0, s_ty, true)],
        never_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Struct(def),
                    ty: s_ty,
                    fields: MirAggregateFields::Named(vec![radix_mir::MirNamedOperand {
                        name: f_x,
                        value: MirOperand::Constant(MirConstant::Int(1)),
                    }]),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Panic,
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: never_ty,
                },
            }),
        ],
        None,
    );
    panic_fn.blocks[0].terminator.kind = MirTerminatorKind::Unreachable;
    let prog = MirProgram {
        functions: vec![panic_fn],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    for (d, fs) in &sf {
        ctx.struct_fields
            .insert(*d, fs.iter().map(|(k, v)| (*k, *v)).collect());
    }
    for (d, ord) in &sfo {
        ctx.struct_field_order.insert(*d, ord.clone());
    }
    let validated = ValidatedMir::new(prog, ctx).expect("valid panic MIR");
    let err = lower_program_with_config(&validated, LowerConfig::canonical())
        .expect_err("panic(struct) must refuse placeholder formatting");
    assert!(
        matches!(
            err,
            crate::LowerError::Unsupported {
                feature: "runtime-call-panic-format",
                ..
            }
        ),
        "expected runtime-call-panic-format refusal, got {err:?}"
    );

    // 3. list<i128>.sum() refuses cleanly instead of summing pointer words.
    let i128_id = types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::SignedBits(128),
    ));
    let i128_ty = MirType::semantic(i128_id);
    let list_i128_id = types.intern(Type::Array(i128_id));
    let list_i128_ty = MirType::semantic(list_i128_id);
    let sum_fn = ret_fn(
        vec![local(0, list_i128_ty, true), local(1, i128_ty, true)],
        i128_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_i128_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Constant(MirConstant::Int(7)),
                    )]),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Sum),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: i128_ty,
                },
            }),
        ],
        Some(1),
    );
    let prog = MirProgram {
        functions: vec![sum_fn],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(prog, ctx).expect("valid sum MIR");
    let err = lower_program_with_config(&validated, LowerConfig::canonical())
        .expect_err("list<i128>.sum must refuse pointer-word summation");
    assert!(
        matches!(
            err,
            crate::LowerError::Unsupported {
                feature: "runtime-call-collection",
                ..
            }
        ),
        "expected runtime-call-collection refusal, got {err:?}"
    );

    // 4. list<i128>.arg_max() refuses cleanly instead of ordering pointer words.
    let opt_int_id = types.intern(Type::Option(int_id));
    let opt_int_ty = MirType::semantic(opt_int_id);
    let arg_max_fn = ret_fn(
        vec![local(0, list_i128_ty, true), local(1, opt_int_ty, true)],
        opt_int_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_i128_ty,
                    fields: MirAggregateFields::Ordered(vec![]),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::ArgMax),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: opt_int_ty,
                },
            }),
        ],
        Some(1),
    );
    let prog = MirProgram {
        functions: vec![arg_max_fn],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(prog, ctx).expect("valid arg_max MIR");
    let err = lower_program_with_config(&validated, LowerConfig::canonical())
        .expect_err("list<i128>.arg_max must refuse pointer-word ordering");
    assert!(
        matches!(
            err,
            crate::LowerError::Unsupported {
                feature: "runtime-call-collection",
                ..
            }
        ),
        "expected runtime-call-collection refusal, got {err:?}"
    );
}
