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
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .expect("list<Struct>.contains lowers structurally via emit_values_equal");
    validate(&lir).expect("valid LIR");
    assert!(
        !lir.imports
            .iter()
            .any(|i| i.name == radix_abi::SYMBOL_ARRAY_CONTAINS),
        "must not compare struct pointers via SYMBOL_ARRAY_CONTAINS"
    );
    assert!(
        lir.functions
            .iter()
            .any(|f| f.name.starts_with("__faber_struct_eq_")),
        "expected structural eq helper for list<Struct>.contains"
    );

    // 2. panic(list<Struct>) refuses cleanly instead of substituting placeholder text.
    // (`main`'s #910 handles `Physical` panic display via `render_physical_panic_text`.)
    let mut panic_fn = ret_fn(
        vec![local(0, list_s_ty, true)],
        never_ty,
        vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_s_ty,
                    fields: MirAggregateFields::Ordered(vec![]),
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
        .expect_err("panic(list<Struct>) must refuse placeholder formatting");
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
#[test]
fn refuses_collection_value_operand_matrix() {
    #[derive(Clone, Copy)]
    enum ElemKind {
        I128,
        Struct,
    }

    #[derive(Clone, Copy)]
    enum CallShape {
        Unary,
        Compare,
        SortByKeys,
    }

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let int_ty = MirType::semantic(int_id);
    let list_int_id = types.intern(Type::Array(int_id));
    let list_int_ty = MirType::semantic(list_int_id);
    let opt_int_id = types.intern(Type::Option(int_id));
    let opt_int_ty = MirType::semantic(opt_int_id);

    let i128_id = types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::SignedBits(128),
    ));
    let i128_ty = MirType::semantic(i128_id);
    let list_i128_id = types.intern(Type::Array(i128_id));
    let list_i128_ty = MirType::semantic(list_i128_id);

    let def = radix_hir::DefId(88);
    let f_x = interner.intern("x");
    let s_id = types.intern(Type::Struct(def));
    let list_s_id = types.intern(Type::Array(s_id));
    let list_s_ty = MirType::semantic(list_s_id);

    let cases: &[(&str, ElemKind, MirCollectionOp, CallShape, MirType)] = &[
        (
            "list<i128>.sort",
            ElemKind::I128,
            MirCollectionOp::Sort,
            CallShape::Unary,
            list_i128_ty,
        ),
        (
            "list<i128> sort_by_keys keys",
            ElemKind::I128,
            MirCollectionOp::SortByKeys,
            CallShape::SortByKeys,
            list_int_ty,
        ),
        (
            "list<i128>.compare",
            ElemKind::I128,
            MirCollectionOp::Compare,
            CallShape::Compare,
            int_ty,
        ),
        (
            "list<i128>.sum",
            ElemKind::I128,
            MirCollectionOp::Sum,
            CallShape::Unary,
            i128_ty,
        ),
        (
            "list<i128>.arg_max",
            ElemKind::I128,
            MirCollectionOp::ArgMax,
            CallShape::Unary,
            opt_int_ty,
        ),
        (
            "list<i128>.arg_min",
            ElemKind::I128,
            MirCollectionOp::ArgMin,
            CallShape::Unary,
            opt_int_ty,
        ),
        (
            "list<Struct>.sort",
            ElemKind::Struct,
            MirCollectionOp::Sort,
            CallShape::Unary,
            list_s_ty,
        ),
        (
            "list<Struct>.compare",
            ElemKind::Struct,
            MirCollectionOp::Compare,
            CallShape::Compare,
            int_ty,
        ),
        (
            "list<Struct> sort_by_keys keys",
            ElemKind::Struct,
            MirCollectionOp::SortByKeys,
            CallShape::SortByKeys,
            list_int_ty,
        ),
    ];

    for &(label, elem_kind, op, shape, return_ty) in cases {
        let val_list_ty = match elem_kind {
            ElemKind::I128 => list_i128_ty,
            ElemKind::Struct => list_s_ty,
        };
        let mut locals = vec![local(0, val_list_ty, true), local(1, return_ty, true)];
        let mut stmts = vec![
            stmt(MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: val_list_ty,
                    fields: MirAggregateFields::Ordered(vec![]),
                },
            }),
            stmt(MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    ))),
                    ty: val_list_ty,
                    span: Span::default(),
                },
            }),
        ];
        let args = match shape {
            CallShape::Unary => vec![MirOperand::Value(MirValueId(0))],
            CallShape::Compare => {
                locals.push(local(2, val_list_ty, true));
                stmts.push(stmt(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(2)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: val_list_ty,
                        fields: MirAggregateFields::Ordered(vec![]),
                    },
                }));
                stmts.push(stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                            MirLocalId(2),
                        ))),
                        ty: val_list_ty,
                        span: Span::default(),
                    },
                }));
                vec![
                    MirOperand::Value(MirValueId(0)),
                    MirOperand::Value(MirValueId(1)),
                ]
            }
            CallShape::SortByKeys => {
                locals.push(local(2, list_int_ty, true));
                stmts.push(stmt(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(2)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list_int_ty,
                        fields: MirAggregateFields::Ordered(vec![]),
                    },
                }));
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Value(MirValueId(0)),
                ]
            }
        };
        stmts.push(stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty,
            },
        }));

        let prog = MirProgram {
            functions: vec![ret_fn(locals, return_ty, stmts, Some(1))],
            ..MirProgram::default()
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
        if matches!(elem_kind, ElemKind::Struct) {
            ctx.struct_fields
                .insert(def, [(f_x, int_ty)].into_iter().collect());
            ctx.struct_field_order.insert(def, vec![f_x]);
        }
        let validated =
            ValidatedMir::new(prog, ctx).unwrap_or_else(|e| panic!("{label}: invalid MIR: {e:?}"));
        let Err(err) = lower_program_with_config(&validated, LowerConfig::canonical()) else {
            panic!("{label}: expected runtime-call-collection refusal");
        };
        assert!(
            matches!(
                err,
                crate::LowerError::Unsupported {
                    feature: "runtime-call-collection",
                    ..
                }
            ),
            "{label}: expected runtime-call-collection refusal, got {err:?}"
        );
    }
}

#[test]
fn recovery_block_takes_priority_over_inline_recovery_in_collections() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};

    struct ParseHost {
        ok: bool,
    }
    impl RuntimeHost for ParseHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, radix_lir::TrapKind> {
            match import.name.as_str() {
                "__faber_rt_v1_text_parse_i64_status" => {
                    if self.ok {
                        let Scalar::Ptr(out_addr) = args[3] else {
                            panic!("expected ptr");
                        };
                        mem.write(out_addr, &77_i64.to_le_bytes())
                            .expect("write parsed i64");
                        Ok(Some(Scalar::I8(1)))
                    } else {
                        Ok(Some(Scalar::I8(0)))
                    }
                }
                "__faber_rt_v1_numeric_parse_status" | "__faber_rt_v1_parse_status" => {
                    Ok(Some(Scalar::I32(1)))
                }
                other => panic!("unexpected import `{other}`"),
            }
        }
    }

    // 1. text -> i64 with both `recovery` (-1) and `recovery_block` (bb1 -> 555).
    {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let str_id = types.intern(Type::Primitive(Primitive::String));
        let i64_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
        let str_ty = MirType::semantic(str_id);
        let i64_ty = MirType::semantic(i64_id);
        let bad_sym = interner.intern("\"xx\"");
        let conv = MirConversion {
            source_ty: str_ty,
            target_ty: i64_ty,
            flavor: MirConversionFlavor::Runtime,
            params: vec![],
            store: None,
            recovery: Some(MirOperand::Constant(MirConstant::Int(-1))),
            recovery_block: Some(MirBlockId(1)),
            struct_defaults: vec![],
        };
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, str_ty, true), local(1, i64_ty, true)],
            temps: vec![],
            return_ty: i64_ty,
            error_ty: None,
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        stmt(MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::String(bad_sym),
                                )),
                                ty: str_ty,
                                span: Span::default(),
                            },
                        }),
                        stmt(MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(conv),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: i64_ty,
                            },
                        }),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                                MirConstant::Int(555),
                            )),
                            ty: i64_ty,
                            span: Span::default(),
                        },
                    })],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
            is_async: false,
            is_arena: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        };
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        let checked = validate(&lir).expect("validate text recovery_block");
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0)],
                &mut ParseHost { ok: false }
            )
            .expect("run failure"),
            Outcome::Returned(vec![Scalar::I64(555)])
        );
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0)],
                &mut ParseHost { ok: true }
            )
            .expect("run success"),
            Outcome::Returned(vec![Scalar::I64(77)])
        );
    }

    // 2. scalar narrowing i64 -> i8 with both `recovery` (-1) and `recovery_block` (bb1 -> 42).
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let i64_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
        let i8_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I8);
        let i64_ty = MirType::semantic(i64_id);
        let i8_ty = MirType::semantic(i8_id);
        let conv = MirConversion {
            source_ty: i64_ty,
            target_ty: i8_ty,
            flavor: MirConversionFlavor::Runtime,
            params: vec![],
            store: None,
            recovery: Some(MirOperand::Constant(MirConstant::Int(-1))),
            recovery_block: Some(MirBlockId(1)),
            struct_defaults: vec![],
        };
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![radix_mir::MirParam {
                local: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mode: radix_mir::MirParamMode::Owned,
                span: Span::default(),
            }],
            locals: vec![local(0, i64_ty, false), local(1, i8_ty, true)],
            temps: vec![],
            return_ty: i8_ty,
            error_ty: None,
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(conv),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: i8_ty,
                        },
                    })],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                                MirConstant::Int(42),
                            )),
                            ty: i8_ty,
                            span: Span::default(),
                        },
                    })],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
            is_async: false,
            is_arena: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        };
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        let checked = validate(&lir).expect("validate scalar narrowing recovery_block");
        let mut host = ParseHost { ok: false };
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0), Scalar::I64(999)],
                &mut host
            )
            .expect("run out-of-range"),
            Outcome::Returned(vec![Scalar::I8(42)])
        );
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0), Scalar::I64(12)],
                &mut host
            )
            .expect("run in-range"),
            Outcome::Returned(vec![Scalar::I8(12)])
        );
    }

    // 3. Option<i64> extraction with both `recovery` (-1) and `recovery_block` (bb1 -> 88).
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let i64_id = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
        let opt_id = types.intern(Type::Option(i64_id));
        let i64_ty = MirType::semantic(i64_id);
        let opt_ty = MirType::semantic(opt_id);
        let conv = MirConversion {
            source_ty: opt_ty,
            target_ty: i64_ty,
            flavor: MirConversionFlavor::Runtime,
            params: vec![],
            store: None,
            recovery: Some(MirOperand::Constant(MirConstant::Int(-1))),
            recovery_block: Some(MirBlockId(1)),
            struct_defaults: vec![],
        };
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, opt_ty, true), local(1, i64_ty, true)],
            temps: vec![],
            return_ty: i64_ty,
            error_ty: None,
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        stmt(MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Nil,
                                )),
                                ty: opt_ty,
                                span: Span::default(),
                            },
                        }),
                        stmt(MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(conv),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: i64_ty,
                            },
                        }),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![stmt(MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                                MirConstant::Int(88),
                            )),
                            ty: i64_ty,
                            span: Span::default(),
                        },
                    })],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
            is_async: false,
            is_arena: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        };
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        let checked = validate(&lir).expect("validate option recovery_block");
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0)],
                &mut ParseHost { ok: false }
            )
            .expect("run none"),
            Outcome::Returned(vec![Scalar::I64(88)])
        );
    }
}

#[test]
fn scalar_math_abs_signum_rounding_multi_arg_and_approximate_oracle() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_types::{FloatFormat, MirMathFunction, NumericWidth};

    struct MathHost {
        opcodes: Vec<i32>,
    }
    impl MathHost {
        fn new() -> Self {
            Self { opcodes: vec![] }
        }
    }
    impl RuntimeHost for MathHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, radix_lir::TrapKind> {
            match import.name.as_str() {
                "__faber_rt_v1_math_f64" => {
                    let [Scalar::Ptr(_), Scalar::I32(op), Scalar::F64(x)] = args else {
                        panic!("unexpected math_f64 args: {args:?}");
                    };
                    self.opcodes.push(*op);
                    let res = match op {
                        0 => x.exp(),
                        1 => x.ln(),
                        2 => x.log10(),
                        3 => x.sin(),
                        4 => x.cos(),
                        5 => x.tan(),
                        6 => x.cbrt(),
                        7 => x.asin(),
                        8 => x.acos(),
                        9 => x.atan(),
                        10 => x.sinh(),
                        11 => x.cosh(),
                        12 => x.tanh(),
                        13 => x.asinh(),
                        14 => x.acosh(),
                        15 => x.atanh(),
                        16 => x.exp2(),
                        17 => x.log2(),
                        18 => x.exp_m1(),
                        19 => x.ln_1p(),
                        20 => x.sqrt(),
                        21 => 1.0 / x.sqrt(),
                        22 => x.signum(),
                        23 => x.floor(),
                        24 => x.ceil(),
                        25 => x.round_ties_even(),
                        26 => x.trunc(),
                        _ => f64::NAN,
                    };
                    Ok(Some(Scalar::F64(res)))
                }
                "__faber_rt_v1_float_atan2" => {
                    let [Scalar::Ptr(_), Scalar::F64(y), Scalar::F64(x)] = args else {
                        panic!("unexpected atan2 args: {args:?}");
                    };
                    Ok(Some(Scalar::F64(y.atan2(*x))))
                }
                "__faber_rt_v1_float_hypot" => {
                    let [Scalar::Ptr(_), Scalar::F64(y), Scalar::F64(x)] = args else {
                        panic!("unexpected hypot args: {args:?}");
                    };
                    Ok(Some(Scalar::F64(y.hypot(*x))))
                }
                "__faber_rt_v1_float_ldexp" => {
                    let [Scalar::Ptr(_), Scalar::F64(x), Scalar::I64(k), _, _] = args else {
                        panic!("unexpected ldexp args: {args:?}");
                    };
                    Ok(Some(Scalar::F64(x * 2.0_f64.powi(*k as i32))))
                }
                "__faber_rt_v1_float_fma" => {
                    let [
                        Scalar::Ptr(_),
                        Scalar::F64(a),
                        Scalar::F64(b),
                        Scalar::F64(c),
                        _,
                    ] = args
                    else {
                        panic!("unexpected fma args: {args:?}");
                    };
                    Ok(Some(Scalar::F64(a.mul_add(*b, *c))))
                }
                "__faber_rt_v1_float_sincos" => {
                    let [Scalar::Ptr(_), Scalar::F64(x), Scalar::Ptr(out_cos)] = args else {
                        panic!("unexpected sincos args: {args:?}");
                    };
                    let (s, c) = x.sin_cos();
                    mem.write(*out_cos, &c.to_le_bytes()).expect("write cos");
                    Ok(Some(Scalar::F64(s)))
                }
                "__faber_rt_v1_approx_int" => {
                    let [Scalar::Ptr(_), Scalar::I64(a), Scalar::I64(b)] = args else {
                        panic!("unexpected approx_int args: {args:?}");
                    };
                    let diff = (i128::from(*a) - i128::from(*b)).abs();
                    let larger = i128::from(*a).abs().max(i128::from(*b).abs());
                    Ok(Some(Scalar::I8(i8::from(diff * 1_000_000_000 <= larger))))
                }
                "__faber_rt_v1_param_float_round" => {
                    let [Scalar::Ptr(_), Scalar::F64(v), Scalar::I32(packed)] = args else {
                        panic!("unexpected param_float_round args: {args:?}");
                    };
                    let signed = ((packed >> 16) & 1) != 0;
                    let exp = ((packed >> 8) & 0xff) as u8;
                    let mant = (packed & 0xff) as u8;
                    let fmt = FloatFormat::new(signed, exp, mant).expect("valid fmt");
                    Ok(Some(Scalar::F64(fmt.round_f64(*v))))
                }
                other => panic!("unexpected import `{other}`"),
            }
        }
    }

    // 1. Verify ALL 28 MirMathFunction opcodes map accurately (+ Abs is inline without math_f64).
    let expected: &[(MirMathFunction, Option<i32>)] = &[
        (MirMathFunction::Abs, None),
        (MirMathFunction::Exp, Some(0)),
        (MirMathFunction::Ln, Some(1)),
        (MirMathFunction::Log10, Some(2)),
        (MirMathFunction::Sin, Some(3)),
        (MirMathFunction::Cos, Some(4)),
        (MirMathFunction::Tan, Some(5)),
        (MirMathFunction::Cbrt, Some(6)),
        (MirMathFunction::Asin, Some(7)),
        (MirMathFunction::Acos, Some(8)),
        (MirMathFunction::Atan, Some(9)),
        (MirMathFunction::Sinh, Some(10)),
        (MirMathFunction::Cosh, Some(11)),
        (MirMathFunction::Tanh, Some(12)),
        (MirMathFunction::Asinh, Some(13)),
        (MirMathFunction::Acosh, Some(14)),
        (MirMathFunction::Atanh, Some(15)),
        (MirMathFunction::Exp2, Some(16)),
        (MirMathFunction::Log2, Some(17)),
        (MirMathFunction::Expm1, Some(18)),
        (MirMathFunction::Log1p, Some(19)),
        (MirMathFunction::Sqrt, Some(20)),
        (MirMathFunction::Rsqrt, Some(21)),
        (MirMathFunction::Sign, Some(22)),
        (MirMathFunction::Floor, Some(23)),
        (MirMathFunction::Ceiling, Some(24)),
        (MirMathFunction::Round, Some(25)),
        (MirMathFunction::Truncate, Some(26)),
    ];
    for &(func_kind, want_op) in expected {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let f64_id = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let f64_ty = MirType::semantic(f64_id);
        let mut func = ret_fn(
            vec![local(0, f64_ty, false), local(1, f64_ty, true)],
            f64_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::ScalarMath(func_kind)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: f64_ty,
                },
            })],
            Some(1),
        );
        func.params = vec![radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f64_ty,
            mode: radix_mir::MirParamMode::Owned,
            span: Span::default(),
        }];
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        let checked = validate(&lir).expect("validate ScalarMath");
        let mut host = MathHost::new();
        let out = run(
            &checked,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(0.5)],
            &mut host,
        )
        .expect("run ScalarMath");
        assert!(matches!(out, Outcome::Returned(_)));
        assert_eq!(host.opcodes, want_op.into_iter().collect::<Vec<_>>());
    }

    // 2. Float Absolute (inline sign-bit clear on f32 & f64) and Signum (opcode 22).
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let f32_ty = MirType::semantic(f32_id);
        let mut func = ret_fn(
            vec![local(0, f32_ty, false), local(1, f32_ty, true)],
            f32_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Absolute),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: f32_ty,
                },
            })],
            Some(1),
        );
        func.params = vec![radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f32_ty,
            mode: radix_mir::MirParamMode::Owned,
            span: Span::default(),
        }];
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        assert!(lir.imports.is_empty(), "f32 abs should be pure inline");
        let checked = validate(&lir).expect("validate f32 abs");
        let mut host = MathHost::new();
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0), Scalar::F32(-3.5)],
                &mut host
            )
            .expect("run f32 abs"),
            Outcome::Returned(vec![Scalar::F32(3.5)])
        );
    }

    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let f64_id = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let f64_ty = MirType::semantic(f64_id);
        let mut func = ret_fn(
            vec![local(0, f64_ty, false), local(1, f64_ty, true)],
            f64_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Signum),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: f64_ty,
                },
            })],
            Some(1),
        );
        func.params = vec![radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f64_ty,
            mode: radix_mir::MirParamMode::Owned,
            span: Span::default(),
        }];
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        let checked = validate(&lir).expect("validate f64 signum");
        let mut host = MathHost::new();
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(-0.0)],
                &mut host
            )
            .expect("run f64 signum"),
            Outcome::Returned(vec![Scalar::F64(-1.0)])
        );
        assert_eq!(host.opcodes, vec![22]);
    }

    // 3. Floor to i64 traps on NaN and overflow, succeeds in bounds; Floor to f64 keeps float.
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let f64_id = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
        let f64_ty = MirType::semantic(f64_id);
        let i64_ty = MirType::semantic(i64_id);
        let mut func = ret_fn(
            vec![local(0, f64_ty, false), local(1, i64_ty, true)],
            i64_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Floor),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: i64_ty,
                },
            })],
            Some(1),
        );
        func.params = vec![radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f64_ty,
            mode: radix_mir::MirParamMode::Owned,
            span: Span::default(),
        }];
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        let checked = validate(&lir).expect("validate floor->i64");
        let mut host = MathHost::new();
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(-1.2)],
                &mut host
            )
            .expect("run floor ok"),
            Outcome::Returned(vec![Scalar::I64(-2)])
        );
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(f64::NAN)],
                &mut host
            )
            .expect("run floor nan"),
            Outcome::Trapped {
                kind: radix_lir::TrapKind::ConversionFailed,
                site: 0,
            }
        );
        assert_eq!(
            run(
                &checked,
                radix_lir::FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(9_223_372_036_854_775_808.0)],
                &mut host
            )
            .expect("run floor overflow"),
            Outcome::Trapped {
                kind: radix_lir::TrapKind::ConversionFailed,
                site: 0,
            }
        );
    }

    // 4. Atan2, Hypot, Ldexp, Fma, SinCos.
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let f64_id = types.intern(Type::Primitive(Primitive::Float));
        let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
        let tup_id = types.intern(Type::Tuple(vec![f64_id, f64_id]));
        let f64_ty = MirType::semantic(f64_id);
        let i64_ty = MirType::semantic(i64_id);
        let tup_ty = MirType::semantic(tup_id);
        let func = ret_fn(
            vec![
                local(0, f64_ty, true),
                local(1, f64_ty, true),
                local(2, f64_ty, true),
                local(3, f64_ty, true),
                local(4, tup_ty, true),
                local(5, f64_ty, true),
            ],
            f64_ty,
            vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Atan2),
                        args: vec![
                            MirOperand::Constant(MirConstant::Float(1.0)),
                            MirOperand::Constant(MirConstant::Float(1.0)),
                        ],
                        return_ty: f64_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Hypot),
                        args: vec![
                            MirOperand::Constant(MirConstant::Float(3.0)),
                            MirOperand::Constant(MirConstant::Float(4.0)),
                        ],
                        return_ty: f64_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Ldexp),
                        args: vec![
                            MirOperand::Constant(MirConstant::Float(1.5)),
                            MirOperand::Constant(MirConstant::Int(3)),
                        ],
                        return_ty: f64_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(3))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Fma),
                        args: vec![
                            MirOperand::Constant(MirConstant::Float(2.0)),
                            MirOperand::Constant(MirConstant::Float(3.0)),
                            MirOperand::Constant(MirConstant::Float(4.0)),
                        ],
                        return_ty: f64_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(4))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::SinCos),
                        args: vec![MirOperand::Constant(MirConstant::Float(0.0))],
                        return_ty: tup_ty,
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(5)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(4)),
                            projections: vec![radix_mir::MirProjection::Index(
                                MirOperand::Constant(MirConstant::Int(1)),
                            )],
                        })),
                        ty: f64_ty,
                        span: Span::default(),
                    },
                }),
            ],
            Some(5),
        );
        let _ = i64_ty;
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        let checked = validate(&lir).expect("validate multi-arg math");
        let mut host = MathHost::new();
        assert_eq!(
            run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
                .expect("run sincos cos(0)"),
            Outcome::Returned(vec![Scalar::F64(1.0)])
        );
    }

    // 5. Approximate (3-arg float, 5-arg default int, 5-arg negated float).
    {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
        let f64_id = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let bool_id = types.intern(Type::Primitive(Primitive::Bool));
        let i64_ty = MirType::semantic(i64_id);
        let f64_ty = MirType::semantic(f64_id);
        let bool_ty = MirType::semantic(bool_id);
        let func = ret_fn(
            vec![
                local(0, bool_ty, true),
                local(1, bool_ty, true),
                local(2, bool_ty, true),
            ],
            bool_ty,
            vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Approximate),
                        args: vec![
                            MirOperand::Constant(MirConstant::Float(1.0)),
                            MirOperand::Constant(MirConstant::Float(1.001)),
                            MirOperand::Constant(MirConstant::Float(0.01)),
                        ],
                        return_ty: bool_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Approximate),
                        args: vec![
                            MirOperand::Constant(MirConstant::Int(1_000_000_000)),
                            MirOperand::Constant(MirConstant::Int(1_000_000_001)),
                            MirOperand::Constant(MirConstant::Float(1e-9)),
                            MirOperand::Constant(MirConstant::Float(0.0)),
                            MirOperand::Constant(MirConstant::Bool(false)),
                        ],
                        return_ty: bool_ty,
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Approximate),
                        args: vec![
                            MirOperand::Constant(MirConstant::Float(1.0)),
                            MirOperand::Constant(MirConstant::Float(2.0)),
                            MirOperand::Constant(MirConstant::Float(1e-9)),
                            MirOperand::Constant(MirConstant::Float(0.0)),
                            MirOperand::Constant(MirConstant::Bool(true)),
                        ],
                        return_ty: bool_ty,
                    },
                }),
            ],
            Some(2),
        );
        let _ = (i64_ty, f64_ty);
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        assert!(
            lir.imports
                .iter()
                .any(|imp| imp.name == "__faber_rt_v1_approx_int")
        );
        let checked = validate(&lir).expect("validate approximate");
        let mut host = MathHost::new();
        assert_eq!(
            run(&checked, radix_lir::FuncId(0), &[Scalar::Ptr(0)], &mut host)
                .expect("run approximate"),
            Outcome::Returned(vec![Scalar::I8(1)])
        );
    }
}

#[test]
fn ldexp_clamps_i128_and_u128_exponents_to_i64() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_mir::{MirParam, MirParamMode};
    use radix_types::NumericWidth;

    struct LdexpHost {
        seen: Vec<(f64, i64, i8)>,
    }
    impl RuntimeHost for LdexpHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, radix_lir::TrapKind> {
            match import.name.as_str() {
                "__faber_rt_v1_float_ldexp" => {
                    let [
                        Scalar::Ptr(_),
                        Scalar::F64(x),
                        Scalar::I64(k),
                        Scalar::I8(unsigned_exp),
                        Scalar::I32(_),
                    ] = args
                    else {
                        panic!("unexpected ldexp args: {args:?}");
                    };
                    self.seen.push((*x, *k, *unsigned_exp));
                    let out = if *unsigned_exp != 0 {
                        let ku = *k as u64;
                        if ku > 2048 {
                            f64::INFINITY
                        } else {
                            x * 2.0_f64.powi(ku as i32)
                        }
                    } else if *k > 2048 {
                        f64::INFINITY
                    } else if *k < -2048 {
                        0.0
                    } else {
                        x * 2.0_f64.powi(*k as i32)
                    };
                    Ok(Some(Scalar::F64(out)))
                }
                other => panic!("unexpected import `{other}`"),
            }
        }
    }

    let make_ldexp_lir = |exp_width: NumericWidth| -> radix_lir::Program {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let f64_id = types.intern(Type::Primitive(Primitive::Float));
        let exp_id = types.sized_numeric(Primitive::Int, exp_width);
        let f64_ty = MirType::semantic(f64_id);
        let exp_ty = MirType::semantic(exp_id);
        let mut func = ret_fn(
            vec![
                local(0, f64_ty, false),
                local(1, exp_ty, false),
                local(2, f64_ty, true),
            ],
            f64_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Ldexp),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: f64_ty,
                },
            })],
            Some(2),
        );
        func.params = vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: f64_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: exp_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ];
        let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
        lir
    };

    // Signed i128 exponents: below i64::MIN, above i64::MAX, and in-range.
    let lir_i128 = make_ldexp_lir(NumericWidth::SignedBits(128));
    let checked_i128 = validate(&lir_i128).expect("validate ldexp i128");
    let mut host = LdexpHost { seen: vec![] };
    assert_eq!(
        run(
            &checked_i128,
            radix_lir::FuncId(0),
            &[
                Scalar::Ptr(0),
                Scalar::F64(1.5),
                Scalar::I128(-1_000_000_000_000_000_000_000_i128),
            ],
            &mut host,
        )
        .expect("run i128 underflow"),
        Outcome::Returned(vec![Scalar::F64(0.0)])
    );
    assert_eq!(
        run(
            &checked_i128,
            radix_lir::FuncId(0),
            &[
                Scalar::Ptr(0),
                Scalar::F64(1.5),
                Scalar::I128(1_000_000_000_000_000_000_000_i128),
            ],
            &mut host,
        )
        .expect("run i128 overflow"),
        Outcome::Returned(vec![Scalar::F64(f64::INFINITY)])
    );
    assert_eq!(
        run(
            &checked_i128,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(1.5), Scalar::I128(3_i128)],
            &mut host,
        )
        .expect("run i128 in-range"),
        Outcome::Returned(vec![Scalar::F64(12.0)])
    );
    assert_eq!(
        host.seen,
        vec![(1.5, i64::MIN, 0), (1.5, i64::MAX, 0), (1.5, 3, 0)]
    );

    // Unsigned u128 exponents: u128::MAX clamps to u64::MAX (unsigned_exp = 1), 2 passes through.
    let lir_u128 = make_ldexp_lir(NumericWidth::UnsignedBits(128));
    let checked_u128 = validate(&lir_u128).expect("validate ldexp u128");
    let mut uhost = LdexpHost { seen: vec![] };
    assert_eq!(
        run(
            &checked_u128,
            radix_lir::FuncId(0),
            &[
                Scalar::Ptr(0),
                Scalar::F64(1.5),
                Scalar::I128(u128::MAX as i128),
            ],
            &mut uhost,
        )
        .expect("run u128 max"),
        Outcome::Returned(vec![Scalar::F64(f64::INFINITY)])
    );
    assert_eq!(
        run(
            &checked_u128,
            radix_lir::FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(1.5), Scalar::I128(2_i128)],
            &mut uhost,
        )
        .expect("run u128 in-range"),
        Outcome::Returned(vec![Scalar::F64(6.0)])
    );
    assert_eq!(uhost.seen, vec![(1.5, u64::MAX as i64, 1), (1.5, 2, 1)]);
}

#[test]
fn runtime_array_spread_deep_copies_nested_bounded_arrays() {
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
        MirFunction, MirFunctionId, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
        MirPlace, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    };
    use radix_types::{IndexExpr, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let cap = types.intern_index(IndexExpr::Literal(4));
    let inner_ty = MirType::semantic(types.intern(Type::BoundedArray {
        element: int_id,
        capacity: cap,
    }));
    let list_ty = MirType::semantic(types.intern(Type::Array(inner_ty.semantic_id())));
    let span = Span::default();
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: list_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: list_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: list_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list_ty,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        )]),
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: list_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };
    let (lir, _) = make_program(types, Interner::new(), HashMap::new(), HashMap::new(), func);
    assert!(
        !lir.imports
            .iter()
            .any(|i| i.name == "__faber_rt_v1_array_extend"),
        "nested BoundedArray spread must deep-copy elements, not shallow array_extend"
    );
    let decoded =
        radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir).to_string_pretty()).expect("decode");
    let checked = validate(&decoded).expect("validate decoded");
    let imports: Vec<&str> = checked
        .program()
        .imports
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert!(imports.contains(&"__faber_rt_v1_arena_alloc"));
    assert!(imports.contains(&"__faber_rt_v1_array_get"));
    assert!(imports.contains(&"__faber_rt_v1_array_push"));
    assert!(checked.program().functions[0].blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i.op, radix_lir::Op::MemCopy { .. }))
    }));
}

#[test]
fn runtime_array_spread_deep_copies_nested_runtime_arrays() {
    use radix_abi::{
        SYMBOL_ARRAY_DUPLICATE, SYMBOL_ARRAY_EXTEND, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH,
        SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH, SYMBOL_MAP_CONTAINS, SYMBOL_MAP_GET, SYMBOL_MAP_NEW,
        SYMBOL_MAP_PUT,
    };
    use radix_lir::TrapKind;
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
        MirFunction, MirFunctionId, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
        MirPlace, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    };
    use radix_types::{Primitive, Type, TypeTable};
    use std::collections::BTreeMap;

    let mut types = TypeTable::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let inner_ty = MirType::semantic(types.intern(Type::Array(int_id)));
    let list_ty = MirType::semantic(types.intern(Type::Array(inner_ty.semantic_id())));
    let span = Span::default();
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: list_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: list_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: list_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: list_ty,
                        fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Spread(
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        )]),
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: list_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };

    let (lir, _) = make_program(types, Interner::new(), HashMap::new(), HashMap::new(), func);
    assert!(
        !lir.imports.iter().any(|i| i.name == SYMBOL_ARRAY_EXTEND),
        "nested list<list<T>> spread must deep-copy inner lists, not shallow array_extend"
    );
    let decoded =
        radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir).to_string_pretty()).expect("decode");
    let checked = validate(&decoded).expect("validate decoded");
    let imports: Vec<&str> = checked
        .program()
        .imports
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    for expected in [
        SYMBOL_ARRAY_NEW,
        SYMBOL_ARRAY_LENGTH,
        SYMBOL_ARRAY_GET,
        SYMBOL_ARRAY_PUSH,
        SYMBOL_ARRAY_DUPLICATE,
    ] {
        assert!(
            imports.contains(&expected),
            "expected import {expected}, got {imports:?}"
        );
    }

    struct SpreadHost {
        next_array: u64,
        next_map: u64,
        arrays: HashMap<u64, Vec<i64>>,
        maps: HashMap<u64, BTreeMap<i64, i64>>,
        dup_calls: usize,
    }
    impl RuntimeHost for SpreadHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            let as_ptr = |s: Scalar| match s {
                Scalar::Ptr(p) => p,
                other => panic!("expected Ptr, got {other:?}"),
            };
            let as_i64 = |s: Scalar| match s {
                Scalar::I64(v) => v,
                other => panic!("expected I64, got {other:?}"),
            };
            match import.name.as_str() {
                SYMBOL_ARRAY_NEW => {
                    let id = self.next_array;
                    self.next_array += 0x10;
                    self.arrays.insert(id, Vec::new());
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_ARRAY_LENGTH => {
                    let len = self
                        .arrays
                        .get(&as_ptr(args[1]))
                        .map_or(0, |v| v.len() as i64);
                    Ok(Some(Scalar::I64(len)))
                }
                SYMBOL_ARRAY_GET => {
                    let arr = self
                        .arrays
                        .get(&as_ptr(args[1]))
                        .ok_or(TrapKind::ProgramLogic)?;
                    let idx =
                        usize::try_from(as_i64(args[2])).map_err(|_| TrapKind::IndexOutOfBounds)?;
                    arr.get(idx)
                        .copied()
                        .map(|v| Some(Scalar::I64(v)))
                        .ok_or(TrapKind::IndexOutOfBounds)
                }
                SYMBOL_ARRAY_PUSH => {
                    let h = as_ptr(args[1]);
                    self.arrays.entry(h).or_default().push(as_i64(args[2]));
                    Ok(Some(Scalar::Ptr(h)))
                }
                SYMBOL_ARRAY_DUPLICATE => {
                    self.dup_calls += 1;
                    let src = self
                        .arrays
                        .get(&as_ptr(args[1]))
                        .cloned()
                        .ok_or(TrapKind::ProgramLogic)?;
                    let id = self.next_array;
                    self.next_array += 0x10;
                    self.arrays.insert(id, src);
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_MAP_NEW => {
                    let id = self.next_map;
                    self.next_map += 0x10;
                    self.maps.insert(id, BTreeMap::new());
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_MAP_CONTAINS => {
                    let hit = self
                        .maps
                        .get(&as_ptr(args[1]))
                        .is_some_and(|m| m.contains_key(&as_i64(args[2])));
                    Ok(Some(Scalar::I8(i8::from(hit))))
                }
                SYMBOL_MAP_GET => self
                    .maps
                    .get(&as_ptr(args[1]))
                    .and_then(|m| m.get(&as_i64(args[2])))
                    .copied()
                    .map(|v| Some(Scalar::I64(v)))
                    .ok_or(TrapKind::ProgramLogic),
                SYMBOL_MAP_PUT => {
                    let h = as_ptr(args[1]);
                    self.maps
                        .entry(h)
                        .or_default()
                        .insert(as_i64(args[2]), as_i64(args[3]));
                    Ok(Some(Scalar::Ptr(h)))
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }

    let (src_a, src_b, src_outer) = (0x1000_u64, 0x1010_u64, 0x1020_u64);
    let mut host = SpreadHost {
        next_array: 0x2000,
        next_map: 0x3000,
        arrays: HashMap::from([
            (src_a, vec![1, 2]),
            (src_b, vec![3, 4]),
            (src_outer, vec![src_a as i64, src_b as i64]),
        ]),
        maps: HashMap::new(),
        dup_calls: 0,
    };
    let outcome = run(
        &checked,
        radix_lir::FuncId(0),
        &[Scalar::Ptr(0), Scalar::Ptr(src_outer)],
        &mut host,
    )
    .expect("run nested list spread");
    let dst_outer = match outcome {
        Outcome::Returned(vals) => match vals.as_slice() {
            [Scalar::Ptr(p)] => *p,
            other => panic!("unexpected return values: {other:?}"),
        },
        other => panic!("expected return, got {other:?}"),
    };
    assert_ne!(dst_outer, src_outer);
    assert_eq!(host.dup_calls, 2);
    let dst_elems = host.arrays[&dst_outer].clone();
    assert_eq!(dst_elems.len(), 2);
    let (dst_a, dst_b) = (dst_elems[0] as u64, dst_elems[1] as u64);
    assert_ne!(dst_a, src_a);
    assert_ne!(dst_b, src_b);
    host.arrays.get_mut(&dst_a).unwrap().push(99);
    assert_eq!(host.arrays[&src_a], vec![1, 2]);
    assert_eq!(host.arrays[&src_b], vec![3, 4]);
    assert_eq!(host.arrays[&dst_a], vec![1, 2, 99]);
    assert_eq!(host.arrays[&dst_b], vec![3, 4]);
}

#[test]
fn text_to_ranged_float_error_channel_returns_float_out_of_range() {
    use radix_abi::SYMBOL_TEXT_PARSE_F64_STATUS;
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_mir::{
        MirBlock, MirBlockId, MirCallee, MirConversion, MirConversionFlavor, MirFunction,
        MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
        MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
        MirTerminatorKind, MirType, MirValidationContext, ValidatedMir,
    };
    use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeTable};

    struct ParseHost;

    impl RuntimeHost for ParseHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, radix_lir::TrapKind> {
            match import.name.as_str() {
                SYMBOL_TEXT_PARSE_F64_STATUS => {
                    let Scalar::Ptr(out_addr) = args[2] else {
                        panic!("bad out_addr: {args:?}");
                    };
                    mem.write(out_addr, &3.0_f64.to_le_bytes())
                        .expect("write f64");
                    Ok(Some(Scalar::I8(1)))
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }

    let mut types = TypeTable::new();
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let ranged_f32 = MirType::semantic(types.intern(Type::RangedFloat {
        policy: FloatPolicy::Trapping,
        width: NumericWidth::F32,
        lo: 0.0_f64.to_bits(),
        hi: 1.0_f64.to_bits(),
        hi_inclusive: true,
    }));
    let mut interner = Interner::new();
    let ok_sym = interner.intern("ok");
    let span = Span::default();
    let callee = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: text_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: text_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: ranged_f32,
                mutable: false,
                span,
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            source_ty: text_ty,
                            target_ty: ranged_f32,
                            flavor: MirConversionFlavor::Runtime,
                            params: vec![],
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: vec![],
                            store: None,
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: ranged_f32,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: ranged_f32,
        error_ty: Some(text_ty),
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };
    let caller = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: text_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: text_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: ranged_f32,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: text_ty,
                mutable: true,
                span,
            },
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        error_place: MirPlace::local(MirLocalId(2)),
                        ok_block: MirBlockId(1),
                        error_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                        MirConstant::String(ok_sym),
                    ))),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span,
                },
                span,
            },
        ],
        return_ty: text_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };
    let program = MirProgram {
        functions: vec![callee, caller],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, ctx).expect("MIR valid");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower");
    let decoded =
        radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir).to_string_pretty()).expect("decode");
    let checked = validate(&decoded).expect("validate");
    let mut host = ParseHost;
    let out = run(
        &checked,
        decoded.functions[1].id,
        &[Scalar::Ptr(0), Scalar::Ptr(0x100)],
        &mut host,
    )
    .expect("run");
    let Outcome::Returned(vals) = out else {
        panic!("expected error-channel return, got {out:?}");
    };
    assert_eq!(vals.len(), 1);
    let Scalar::Ptr(msg_ptr) = vals[0] else {
        panic!("expected text ptr in error slot, got {:?}", vals[0]);
    };
    assert_ne!(msg_ptr, 0);
    assert!(checked.program().data.iter().any(|d| {
        std::str::from_utf8(&d.bytes).is_ok_and(|s| s.contains("float conversion out of range"))
    }));
}

#[test]
fn wave_8d_witness_ranged_int_scalar_and_trap_marker() {
    use radix_types::{IntPolicy, NumericWidth};
    let mut types = TypeTable::new();
    let lo = types.intern_index(radix_types::IndexExpr::Literal(0));
    let hi = types.intern_index(radix_types::IndexExpr::Literal(10));
    let witness_ty = types.intern(Type::WitnessRangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::UnsignedBits(6),
        lo,
        hi,
    });
    let info = crate::classify_scalar_type(&types, witness_ty, "wave8d").expect("witness scalar");
    assert_eq!(info.bit_width, 6);
    assert_eq!(info.policy, crate::ScalarPolicy::TrappingUnsigned);

    let ranged_ty = types.intern(Type::RangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::UnsignedBits(6),
        lo: 0,
        hi: 9,
    });
    let marker = NumericWidth::UnsignedBits(6).faber_marker();
    assert_eq!(marker, "unsigned[6]");
    assert!(matches!(types.get(ranged_ty), Type::RangedInt { .. }));
    assert_eq!(
        format!("trapping<{marker}, 0‥10>"),
        "trapping<unsigned[6], 0‥10>"
    );
}

#[test]
fn wave_8d_wide_int_switch_executes_u128_and_i128_cases() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{NoopHost, Outcome, run};
    use radix_mir::{MirParam, MirSwitchCase};
    use radix_types::NumericWidth;
    let span = Span::default();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let u128_id = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(128),
    ));
    let u128_ty = MirType::semantic(u128_id);
    let i128_id = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    ));
    let i128_ty = MirType::semantic(i128_id);
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));

    let neg_small = "-18446744073709551615".to_owned();
    let neg_huge = "-340282366920938463463374607431768211456".to_owned();
    let u128_max = "340282366920938463463374607431768211455".to_owned();

    let mk_switch_fn = |id: u32,
                        name: radix_lexer::Symbol,
                        v_name: radix_lexer::Symbol,
                        param_ty: MirType,
                        cases: Vec<(MirConstant, MirBlockId)>| {
        let mut blocks = vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Switch {
                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    cases: cases
                        .iter()
                        .map(|(value, target)| MirSwitchCase {
                            value: value.clone(),
                            target: *target,
                        })
                        .collect(),
                    default: MirBlockId(1),
                },
                span,
            },
            span,
        }];
        blocks.push(MirBlock {
            id: MirBlockId(1),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(99)))),
                span,
            },
            span,
        });
        for (idx, (_, target)) in cases.iter().enumerate() {
            blocks.push(MirBlock {
                id: *target,
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        (idx + 1) as i64,
                    )))),
                    span,
                },
                span,
            });
        }
        MirFunction {
            id: MirFunctionId(id),
            source: None,
            name: Some(name),
            params: vec![MirParam {
                local: MirLocalId(0),
                name: Some(v_name),
                ty: param_ty,
                mode: radix_mir::MirParamMode::Owned,
                span,
            }],
            locals: vec![],
            temps: vec![],
            blocks,
            return_ty: i64_ty,
            error_ty: None,
            is_async: false,
            is_arena: false,
            shader_stage: None,
            is_generator: false,
            span,
        }
    };

    let n0 = interner.intern("sw_u");
    let n1 = interner.intern("sw_s");
    let v_name = interner.intern("v");
    let f_u = mk_switch_fn(
        0,
        n0,
        v_name,
        u128_ty,
        vec![
            (MirConstant::Magnus(neg_small.clone()), MirBlockId(2)),
            (MirConstant::Magnus(neg_huge), MirBlockId(3)),
            (MirConstant::Magnus(u128_max), MirBlockId(4)),
        ],
    );
    let f_s = mk_switch_fn(
        1,
        n1,
        v_name,
        i128_ty,
        vec![(MirConstant::Magnus(neg_small), MirBlockId(2))],
    );
    let program = MirProgram {
        functions: vec![f_u, f_s],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, ctx).expect("MIR valid");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower");
    let decoded =
        radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir).to_string_pretty()).expect("decode");
    let checked = validate(&decoded).expect("validate");
    let mut host = NoopHost;

    let out_u = run(
        &checked,
        decoded.functions[0].id,
        &[Scalar::Ptr(0), Scalar::I128(u128::MAX.cast_signed())],
        &mut host,
    )
    .expect("run u128");
    assert_eq!(out_u, Outcome::Returned(vec![Scalar::I64(3)]));

    let out_u_def = run(
        &checked,
        decoded.functions[0].id,
        &[Scalar::Ptr(0), Scalar::I128(7)],
        &mut host,
    )
    .expect("run u128 default");
    assert_eq!(out_u_def, Outcome::Returned(vec![Scalar::I64(99)]));

    let out_s = run(
        &checked,
        decoded.functions[1].id,
        &[Scalar::Ptr(0), Scalar::I128(-18_446_744_073_709_551_615)],
        &mut host,
    )
    .expect("run i128");
    assert_eq!(out_s, Outcome::Returned(vec![Scalar::I64(1)]));
}

#[test]
fn wave_8d_drain_cursor_and_bounded_bytes_append_lower() {
    use radix_mir::MirParam;
    let span = Span::default();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.intern(Type::Primitive(Primitive::String));
    let cursor_ty = MirType::semantic(types.intern(Type::Cursor(str_ty)));
    let list_ty = MirType::semantic(types.intern(Type::Array(str_ty)));
    let b8_ty = MirType::semantic(types.intern(Type::Bits(radix_types::BitsWidth::B8)));
    let cap2 = types.intern_index(radix_types::IndexExpr::Literal(2));
    let bb2_ty = MirType::semantic(types.intern(Type::BoundedBytes { capacity: cap2 }));
    let void_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Void)));

    let drain_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("drain")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: Some(interner.intern("cur")),
            ty: cursor_ty,
            mode: radix_mir::MirParamMode::Owned,
            span,
        }],
        locals: vec![local(1, list_ty, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Channel(radix_mir::MirSermoOp::DrainCursor),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: list_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: list_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };

    let append_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(interner.intern("bappend")),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(interner.intern("buf")),
                ty: bb2_ty,
                mode: radix_mir::MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(interner.intern("b")),
                ty: b8_ty,
                mode: radix_mir::MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: void_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };

    let program = MirProgram {
        functions: vec![drain_fn, append_fn],
        ..MirProgram::default()
    };
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, ctx).expect("MIR valid");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower");
    let decoded =
        radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir).to_string_pretty()).expect("decode");
    validate(&decoded).expect("validate");
    assert!(
        decoded
            .imports
            .iter()
            .any(|i| i.name == radix_abi::SYMBOL_ARRAY_RANGE)
    );
    assert!(decoded.data.iter().any(|d| {
        std::str::from_utf8(&d.bytes)
            .is_ok_and(|s| s.contains("bounded collection push at capacity"))
    }));
}

#[test]
fn wave_8d_inf_set_and_struct_option_map_keys_emit_descriptors() {
    use radix_hir::DefId;
    use radix_mir::MirParam;
    use radix_types::NumericWidth;
    let span = Span::default();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inf_id = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let str_id = types.intern(Type::Primitive(Primitive::String));
    let opt_int_id = types.intern(Type::Option(int_id));
    let set_inf_ty = MirType::semantic(types.intern(Type::Set(inf_id)));
    let map_opt_ty = MirType::semantic(types.intern(Type::Map(opt_int_id, str_id)));
    let void_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Void)));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));

    let key_def = DefId(910);
    let key_id = types.intern(Type::Struct(key_def));
    let map_struct_ty = MirType::semantic(types.intern(Type::Map(key_id, int_id)));

    let set_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("inf_set")),
        params: vec![MirParam {
            local: MirLocalId(0),
            name: Some(interner.intern("x")),
            ty: MirType::semantic(int_id),
            mode: radix_mir::MirParamMode::Owned,
            span,
        }],
        locals: vec![local(1, set_inf_ty, true)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                stmt(MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(1)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Set,
                        ty: set_inf_ty,
                        fields: MirAggregateFields::Ordered(vec![]),
                    },
                }),
                stmt(MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ],
                        return_ty: void_ty,
                    },
                }),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        return_ty: set_inf_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };

    let map_opt_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(interner.intern("map_opt")),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(interner.intern("m")),
                ty: map_opt_ty,
                mode: radix_mir::MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(interner.intern("k")),
                ty: MirType::semantic(opt_int_id),
                mode: radix_mir::MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![local(2, bool_ty, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Contains),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: bool_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };

    let map_struct_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: Some(interner.intern("map_struct")),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(interner.intern("m")),
                ty: map_struct_ty,
                mode: radix_mir::MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(interner.intern("k")),
                ty: MirType::semantic(key_id),
                mode: radix_mir::MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![local(2, bool_ty, false)],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Contains),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: bool_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_arena: false,
        shader_stage: None,
        is_generator: false,
        span,
    };

    let program = MirProgram {
        functions: vec![set_fn, map_opt_fn, map_struct_fn],
        ..MirProgram::default()
    };
    let field_name = interner.intern("name");
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    ctx.struct_fields.insert(
        key_def,
        [(field_name, MirType::semantic(str_id))]
            .into_iter()
            .collect(),
    );
    ctx.struct_field_order.insert(key_def, vec![field_name]);
    let validated = ValidatedMir::new(program, ctx).expect("MIR valid");
    let lir = lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower");
    let decoded =
        radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir).to_string_pretty()).expect("decode");
    validate(&decoded).expect("validate");
    assert!(
        decoded
            .imports
            .iter()
            .any(|i| i.name == radix_abi::SYMBOL_MAP_SET_KEY_DESC)
    );
    assert!(
        decoded
            .imports
            .iter()
            .any(|i| i.name == radix_abi::SYMBOL_INF_INT)
    );
}

#[test]
fn wave_8d_ranged_float_recovery_returns_fallback() {
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{NoopHost, Outcome, run};
    use radix_types::{FloatPolicy, NumericWidth};

    let span = Span::default();
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let f64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)));
    let ranged_f32 = MirType::semantic(types.intern(Type::RangedFloat {
        policy: FloatPolicy::Trapping,
        width: NumericWidth::F32,
        lo: 0.0_f64.to_bits(),
        hi: 1.0_f64.to_bits(),
        hi_inclusive: true,
    }));
    let func = ret_fn(
        vec![local(0, ranged_f32, false)],
        ranged_f32,
        vec![stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: f64_ty,
                    target_ty: ranged_f32,
                    params: vec![],
                    recovery: Some(MirOperand::Constant(MirConstant::Float(0.5))),
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Constant(MirConstant::Float(3.0))],
                return_ty: ranged_f32,
            },
        })],
        Some(0),
    );
    let _ = span;
    let (lir, _) = make_program(types, interner, HashMap::new(), HashMap::new(), func);
    let decoded =
        radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir).to_string_pretty()).expect("decode");
    let checked = validate(&decoded).expect("validate");
    let mut host = NoopHost;
    let out = run(
        &checked,
        decoded.functions[0].id,
        &[Scalar::Ptr(0)],
        &mut host,
    )
    .expect("run");
    assert_eq!(out, Outcome::Returned(vec![Scalar::F32(0.5)]));
}

#[test]
fn wave_9d_list_value_get_narrowed_option_and_ranged_remove() {
    use radix_abi::{
        ARRAY_OPTION_INDEX, ARRAY_OPTION_REMOVE_LAST, SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH,
        SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_OPT_OUT, SYMBOL_ARRAY_PUSH, SYMBOL_TEXT_LENGTH, SYMBOL_TRAP,
        SYMBOL_VALOR_NIHIL,
    };
    use radix_lir::TrapKind;
    use radix_lir::semantics::Scalar;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};

    #[derive(Default)]
    struct W9Host {
        next_id: u64,
        arrays: HashMap<u64, Vec<i64>>,
        nil_ptr: u64,
        traps: Vec<(String, i32)>,
    }
    impl W9Host {
        fn new_arr(&mut self, items: Vec<i64>) -> u64 {
            self.next_id += 0x100;
            let id = 0x2000 + self.next_id;
            self.arrays.insert(id, items);
            id
        }
    }
    impl RuntimeHost for W9Host {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                SYMBOL_ARRAY_NEW => Ok(Some(Scalar::Ptr(self.new_arr(vec![])))),
                SYMBOL_ARRAY_PUSH => {
                    let (Scalar::Ptr(id), Scalar::I64(v)) = (args[1], args[2]) else {
                        panic!()
                    };
                    self.arrays.get_mut(&id).unwrap().push(v);
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_ARRAY_LENGTH => {
                    let Scalar::Ptr(id) = args[1] else { panic!() };
                    Ok(Some(Scalar::I64(self.arrays[&id].len() as i64)))
                }
                SYMBOL_ARRAY_GET => {
                    let (Scalar::Ptr(id), Scalar::I64(idx)) = (args[1], args[2]) else {
                        panic!()
                    };
                    Ok(Some(Scalar::I64(self.arrays[&id][idx as usize])))
                }
                SYMBOL_TEXT_LENGTH => {
                    let Scalar::Ptr(ptr) = args[1] else { panic!() };
                    let bytes = mem.read(ptr, 8).expect("text len");
                    let len = i64::from_le_bytes(bytes.try_into().unwrap());
                    Ok(Some(Scalar::I64(len)))
                }
                SYMBOL_TRAP => {
                    let (Scalar::Ptr(msg_ptr), Scalar::I32(kind)) = (args[1], args[2]) else {
                        panic!()
                    };
                    let bytes = mem.read(msg_ptr, 8).expect("trap msg len");
                    let len = i64::from_le_bytes(bytes.try_into().unwrap()) as usize;
                    let msg = String::from_utf8(mem.read(msg_ptr + 8, len).unwrap().to_vec())
                        .expect("utf8");
                    self.traps.push((msg, kind));
                    Ok(None)
                }
                SYMBOL_VALOR_NIHIL => Ok(Some(Scalar::Ptr(self.nil_ptr))),
                SYMBOL_ARRAY_OPT_OUT => {
                    let (Scalar::Ptr(id), Scalar::I32(mode), Scalar::I64(idx), Scalar::Ptr(out)) =
                        (args[1], args[2], args[3], args[4])
                    else {
                        panic!()
                    };
                    let found = match mode {
                        m if m == ARRAY_OPTION_INDEX as i32 => usize::try_from(idx)
                            .ok()
                            .and_then(|i| self.arrays[&id].get(i).copied()),
                        m if m == ARRAY_OPTION_REMOVE_LAST as i32 => {
                            self.arrays.get_mut(&id).unwrap().pop()
                        }
                        _ => None,
                    };
                    if let Some(word) = found {
                        mem.write(out, &word.to_le_bytes()).expect("write out");
                        Ok(Some(Scalar::I8(1)))
                    } else {
                        Ok(Some(Scalar::I8(0)))
                    }
                }
                other => panic!("unexpected import: {other}"),
            }
        }
    }

    // 1. list<value>.get(i) returns null for empty, negative, and OOB, and exact ptr in-bounds.
    let mut types = TypeTable::new();
    let val_id = types.primitive(Primitive::Value);
    let int_id = types.primitive(Primitive::Int);
    let str_id = types.primitive(Primitive::String);
    let list_val_ty = MirType::semantic(types.array(val_id));
    let val_ty = MirType::semantic(val_id);
    let int_ty = MirType::semantic(int_id);
    let opt_str_ty = MirType::semantic(types.intern(Type::Option(str_id)));
    let ranged_int_ty = MirType::semantic(types.ranged_array(int_id, 2, Some(4)));

    let get_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            radix_mir::MirParam {
                local: MirLocalId(0),
                name: None,
                mode: radix_mir::MirParamMode::Owned,
                ty: list_val_ty,
                span: Span::default(),
            },
            radix_mir::MirParam {
                local: MirLocalId(1),
                name: None,
                mode: radix_mir::MirParamMode::Owned,
                ty: int_ty,
                span: Span::default(),
            },
        ],
        locals: vec![
            local(0, list_val_ty, false),
            local(1, int_ty, false),
            local(2, val_ty, false),
        ],
        temps: vec![],
        return_ty: val_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: val_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let (lir_get, _) = make_program(
        types.clone(),
        Interner::new(),
        HashMap::new(),
        HashMap::new(),
        get_fn,
    );
    let dec_get = radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir_get).to_string_pretty())
        .expect("decode");
    let chk_get = validate(&dec_get).expect("validate");
    let mut host = W9Host {
        nil_ptr: 0x9999,
        ..Default::default()
    };
    let empty = host.new_arr(vec![]);
    let items = host.new_arr(vec![0x4200, 0x8888]);
    assert_eq!(
        run(
            &chk_get,
            dec_get.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(empty), Scalar::I64(0)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::Ptr(0x9999)])
    );
    assert_eq!(
        run(
            &chk_get,
            dec_get.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(items), Scalar::I64(-1)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::Ptr(0x9999)])
    );
    assert_eq!(
        run(
            &chk_get,
            dec_get.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(items), Scalar::I64(2)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::Ptr(0x9999)])
    );
    assert_eq!(
        run(
            &chk_get,
            dec_get.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(items), Scalar::I64(0)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::Ptr(0x4200)])
    );
    assert_eq!(
        run(
            &chk_get,
            dec_get.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(items), Scalar::I64(1)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::Ptr(0x8888)])
    );

    // 2. Narrowed Option<string>.length() unwraps `Some("hi") -> 2` and traps on `None`.
    let mut opt_interner = Interner::new();
    let hi_sym = opt_interner.intern("hi");
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let str_ty = MirType::semantic(str_id);
    let opt_len_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            mode: radix_mir::MirParamMode::Owned,
            ty: bool_ty,
            span: Span::default(),
        }],
        locals: vec![
            local(0, bool_ty, false),
            local(1, opt_str_ty, true),
            local(2, int_ty, false),
        ],
        temps: vec![],
        return_ty: int_ty,
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                            MirConstant::String(hi_sym),
                        )),
                        ty: str_ty,
                        span: Span::default(),
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                            MirConstant::Nil,
                        )),
                        ty: opt_str_ty,
                        span: Span::default(),
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(3)),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: int_ty,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let (lir_opt, _) = make_program(
        types.clone(),
        opt_interner,
        HashMap::new(),
        HashMap::new(),
        opt_len_fn,
    );
    let dec_opt = radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir_opt).to_string_pretty())
        .expect("decode");
    let chk_opt = validate(&dec_opt).expect("validate");
    assert_eq!(
        run(
            &chk_opt,
            dec_opt.functions[0].id,
            &[Scalar::Ptr(0), Scalar::I8(1)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(2)])
    );
    assert!(matches!(
        run(
            &chk_opt,
            dec_opt.functions[0].id,
            &[Scalar::Ptr(0), Scalar::I8(0)],
            &mut host
        )
        .unwrap(),
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            ..
        }
    ));
    assert_eq!(
        host.traps.pop(),
        Some((
            radix_runtime_contract::trap::text::UNWRAP_OF_NIHIL.to_owned(),
            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
        ))
    );

    // 2b. `list<unknown>` Index must still trap `IndexOutOfBounds` on OOB (not return `nil`).
    let unk_id = types.primitive(Primitive::Unknown);
    let unk_ty = MirType::semantic(unk_id);
    let list_unk_ty = MirType::semantic(types.array(unk_id));
    let unk_get_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            radix_mir::MirParam {
                local: MirLocalId(0),
                name: None,
                mode: radix_mir::MirParamMode::Owned,
                ty: list_unk_ty,
                span: Span::default(),
            },
            radix_mir::MirParam {
                local: MirLocalId(1),
                name: None,
                mode: radix_mir::MirParamMode::Owned,
                ty: int_ty,
                span: Span::default(),
            },
        ],
        locals: vec![
            local(0, list_unk_ty, false),
            local(1, int_ty, false),
            local(2, unk_ty, false),
        ],
        temps: vec![],
        return_ty: unk_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: unk_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let (lir_unk, _) = make_program(
        types.clone(),
        Interner::new(),
        HashMap::new(),
        HashMap::new(),
        unk_get_fn,
    );
    let dec_unk = radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir_unk).to_string_pretty())
        .expect("decode");
    let chk_unk = validate(&dec_unk).expect("validate");
    assert!(matches!(
        run(
            &chk_unk,
            dec_unk.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(empty), Scalar::I64(0)],
            &mut host
        )
        .unwrap(),
        Outcome::Trapped {
            kind: TrapKind::IndexOutOfBounds,
            ..
        }
    ));

    // 3. Guarded RangedArray remove_last returning `int` directly (non-Option).
    let rem_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![radix_mir::MirParam {
            local: MirLocalId(0),
            name: None,
            mode: radix_mir::MirParamMode::Owned,
            ty: ranged_int_ty,
            span: Span::default(),
        }],
        locals: vec![local(0, ranged_int_ty, true), local(1, int_ty, false)],
        temps: vec![],
        return_ty: int_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::RemoveLast),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: int_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let (lir_rem, _) = make_program(
        types,
        Interner::new(),
        HashMap::new(),
        HashMap::new(),
        rem_fn,
    );
    let dec_rem = radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir_rem).to_string_pretty())
        .expect("decode");
    let chk_rem = validate(&dec_rem).expect("validate");
    let ys = host.new_arr(vec![10, 20, 30]);
    assert_eq!(
        run(
            &chk_rem,
            dec_rem.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(ys)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I64(30)])
    );
    assert_eq!(host.arrays[&ys], vec![10, 20]);
    assert!(matches!(
        run(
            &chk_rem,
            dec_rem.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(empty)],
            &mut host
        )
        .unwrap(),
        Outcome::Trapped {
            kind: TrapKind::IndexOutOfBounds,
            ..
        }
    ));
}

#[test]
fn list_value_get_option_flattens_valor_nihil_to_none() {
    use radix_abi::{SYMBOL_ARRAY_OPT_OUT, SYMBOL_VALOR_IS, VALOR_CLASS_NIHIL};
    use radix_lir::semantics::Scalar;
    use radix_lir::{TrapKind, validate::validate};
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_mir::{MirParam, MirParamMode};

    const RT_ARRAY_OPT_INDEX: i32 = crate::layout::RT_ARRAY_OPT_INDEX as i32;

    struct Host {
        arr: Vec<u64>,
        nil_ptr: u64,
    }
    impl RuntimeHost for Host {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                SYMBOL_ARRAY_OPT_OUT => {
                    let (Scalar::I32(mode), Scalar::I64(idx), Scalar::Ptr(out)) =
                        (args[2], args[3], args[4])
                    else {
                        panic!()
                    };
                    if mode == RT_ARRAY_OPT_INDEX
                        && let Some(&word) = usize::try_from(idx).ok().and_then(|i| self.arr.get(i))
                    {
                        mem.write(out, &word.to_le_bytes()).unwrap();
                        Ok(Some(Scalar::I8(1)))
                    } else {
                        Ok(Some(Scalar::I8(0)))
                    }
                }
                SYMBOL_VALOR_IS => {
                    let (Scalar::Ptr(p), Scalar::I32(cls)) = (args[1], args[2]) else {
                        panic!()
                    };
                    let is_nil = cls as u32 == VALOR_CLASS_NIHIL && p == self.nil_ptr;
                    Ok(Some(Scalar::I8(i8::from(is_nil))))
                }
                other => panic!("unexpected import: {other}"),
            }
        }
    }

    let mut types = TypeTable::new();
    let val_id = types.primitive(Primitive::Value);
    let int_id = types.primitive(Primitive::Int);
    let list_val_ty = MirType::semantic(types.array(val_id));
    let int_ty = MirType::semantic(int_id);
    let opt_val_ty = MirType::semantic(types.intern(Type::Option(val_id)));

    let f = MirFunction {
        id: MirFunctionId(0),
        name: None,
        source: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: list_val_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: list_val_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: int_ty,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: opt_val_ty,
                mutable: true,
                span: Span::default(),
            },
        ],
        temps: vec![],
        return_ty: opt_val_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: opt_val_ty,
                },
            })],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let (lir, _) = make_program(types, Interner::new(), HashMap::new(), HashMap::new(), f);
    let mut dec =
        radix_lir::sexp::decode(&radix_lir::sexp::encode(&lir).to_string_pretty()).expect("decode");
    let target_id = dec.functions[0].id;
    let caller_id = radix_lir::FuncId(target_id.0 + 1);
    let (va, vl, vi, out_a, r_tag, r_val) = (
        radix_lir::ValId(0),
        radix_lir::ValId(1),
        radix_lir::ValId(2),
        radix_lir::ValId(3),
        radix_lir::ValId(4),
        radix_lir::ValId(5),
    );
    let out_s = radix_lir::SlotId(0);
    let ret_ptr_mode = !dec.functions[0].sig.rets.is_empty();
    let mut insts = Vec::new();
    let (call_res, call_args) = if ret_ptr_mode {
        (vec![(out_a, radix_lir::Ty::Ptr)], vec![va, vl, vi])
    } else {
        insts.push(radix_lir::Inst {
            results: vec![(out_a, radix_lir::Ty::Ptr)],
            op: radix_lir::Op::StackAddr(out_s),
        });
        (vec![], vec![va, vl, vi, out_a])
    };
    insts.extend([
        radix_lir::Inst {
            results: call_res,
            op: radix_lir::Op::Call {
                func: target_id,
                args: call_args,
            },
        },
        radix_lir::Inst {
            results: vec![(r_tag, radix_lir::Ty::I8)],
            op: radix_lir::Op::Load {
                addr: out_a,
                offset: 0,
                ty: radix_lir::Ty::I8,
                flags: radix_lir::MemFlags::natural(),
            },
        },
        radix_lir::Inst {
            results: vec![(r_val, radix_lir::Ty::I64)],
            op: radix_lir::Op::Load {
                addr: out_a,
                offset: 8,
                ty: radix_lir::Ty::I64,
                flags: radix_lir::MemFlags::natural(),
            },
        },
    ]);
    dec.functions.push(radix_lir::Function {
        id: caller_id,
        name: "wrap_val_get".to_owned(),
        sig: radix_lir::Sig {
            cc: radix_lir::CallConv::FaberFast,
            params: vec![radix_lir::Ty::Ptr, radix_lir::Ty::Ptr, radix_lir::Ty::I64],
            rets: vec![radix_lir::Ty::I8, radix_lir::Ty::I64],
        },
        section: None,
        slots: vec![radix_lir::StackSlot {
            id: out_s,
            kind: radix_lir::SlotKind::Local,
            size: 16,
            align: 8,
        }],
        blocks: vec![radix_lir::Block {
            id: radix_lir::BlockId(0),
            hint: radix_lir::BlockHint::Normal,
            params: vec![
                (va, radix_lir::Ty::Ptr),
                (vl, radix_lir::Ty::Ptr),
                (vi, radix_lir::Ty::I64),
            ],
            insts,
            term: radix_lir::Term::Return {
                vals: vec![r_tag, r_val],
            },
        }],
    });
    let chk = validate(&dec).expect("validate");
    let mut host = Host {
        arr: vec![0x4200, 0x9999],
        nil_ptr: 0x9999,
    };
    assert_eq!(
        run(
            &chk,
            caller_id,
            &[Scalar::Ptr(0), Scalar::Ptr(0x1000), Scalar::I64(0)],
            &mut host
        )
        .unwrap(),
        Outcome::Returned(vec![Scalar::I8(1), Scalar::I64(0x4200)])
    );
    let Outcome::Returned(got_nil) = run(
        &chk,
        caller_id,
        &[Scalar::Ptr(0), Scalar::Ptr(0x1000), Scalar::I64(1)],
        &mut host,
    )
    .unwrap() else {
        panic!("expected Returned");
    };
    assert_eq!(
        got_nil[0],
        Scalar::I8(0),
        "valor_nihil must flatten to Option::None"
    );
}

#[test]
fn inline_host_rt_array_length_and_index_canonical_vs_native() {
    use radix_abi::{SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, VALUE_KIND_I64};
    use radix_lir::semantics::Scalar;
    use radix_lir::{
        Block, BlockHint, BlockId, CallConv, FuncId, Function, Import, ImportId, Inst, Op, Sig,
        Term, TrapKind, Ty, ValId,
    };
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_mir::{MirParam, MirParamMode, MirProjection};
    use radix_runtime_contract::clif_shapes::{
        FaberClifListCell, FaberClifListHeader, FaberRtV1ArrayHeader,
    };

    fn make_arr_len_mir() -> (TypeTable, MirFunction) {
        let mut types = TypeTable::new();
        let i64_ty = types.intern(Type::Primitive(Primitive::Int));
        let arr_ty = types.intern(Type::Array(i64_ty));
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: MirType::semantic(arr_ty),
                mode: MirParamMode::Owned,
                span: Span::default(),
            }],
            locals: vec![
                local(0, MirType::semantic(arr_ty), false),
                local(1, MirType::semantic(i64_ty), true),
            ],
            temps: vec![],
            return_ty: MirType::semantic(i64_ty),
            error_ty: None,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: MirType::semantic(i64_ty),
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            is_async: false,
            is_arena: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        };
        (types, func)
    }

    fn make_arr_get_mir() -> (TypeTable, MirFunction) {
        let mut types = TypeTable::new();
        let i64_ty = types.intern(Type::Primitive(Primitive::Int));
        let arr_ty = types.intern(Type::Array(i64_ty));
        let indexed_place = MirPlace {
            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
                MirLocalId(1),
            )))],
        };
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(arr_ty),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: MirType::semantic(i64_ty),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                },
            ],
            locals: vec![
                local(0, MirType::semantic(arr_ty), false),
                local(1, MirType::semantic(i64_ty), false),
                local(2, MirType::semantic(i64_ty), true),
            ],
            temps: vec![],
            return_ty: MirType::semantic(i64_ty),
            error_ty: None,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: radix_mir::MirValueKind::Operand(MirOperand::Place(indexed_place)),
                        ty: MirType::semantic(i64_ty),
                        span: Span::default(),
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            is_async: false,
            is_arena: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        };
        (types, func)
    }

    struct ArrayHost {
        items: Vec<i64>,
    }

    impl RuntimeHost for ArrayHost {
        fn call_import(
            &mut self,
            import: &Import,
            _args: &[Scalar],
            memory: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                "__test_alloc_array" => {
                    let cell_size = std::mem::size_of::<FaberClifListCell>();
                    let items_bytes = self.items.len() * cell_size;
                    let items_ptr = if items_bytes == 0 {
                        0u64
                    } else {
                        let ptr = memory.alloc_bytes(items_bytes, 8);
                        for (i, &val) in self.items.iter().enumerate() {
                            let base = ptr + (i * cell_size) as u64;
                            memory
                                .write(
                                    base + std::mem::offset_of!(FaberClifListCell, tag) as u64,
                                    &(VALUE_KIND_I64 as i32).to_le_bytes(),
                                )
                                .expect("write cell tag");
                            memory
                                .write(
                                    base + std::mem::offset_of!(FaberClifListCell, _pad) as u64,
                                    &0i32.to_le_bytes(),
                                )
                                .expect("write cell pad");
                            memory
                                .write(
                                    base + std::mem::offset_of!(FaberClifListCell, bits) as u64,
                                    &val.to_le_bytes(),
                                )
                                .expect("write cell bits");
                        }
                        ptr
                    };

                    let list_ptr =
                        memory.alloc_bytes(std::mem::size_of::<FaberClifListHeader>(), 8);
                    memory
                        .write(
                            list_ptr + std::mem::offset_of!(FaberClifListHeader, items) as u64,
                            &items_ptr.to_le_bytes(),
                        )
                        .expect("write list items");
                    let len_u64 = self.items.len() as u64;
                    memory
                        .write(
                            list_ptr + std::mem::offset_of!(FaberClifListHeader, len) as u64,
                            &len_u64.to_le_bytes(),
                        )
                        .expect("write list len");
                    memory
                        .write(
                            list_ptr + std::mem::offset_of!(FaberClifListHeader, capacity) as u64,
                            &len_u64.to_le_bytes(),
                        )
                        .expect("write list cap");

                    let arr_ptr =
                        memory.alloc_bytes(std::mem::size_of::<FaberRtV1ArrayHeader>(), 8);
                    memory
                        .write(
                            arr_ptr + std::mem::offset_of!(FaberRtV1ArrayHeader, elem_tag) as u64,
                            &(VALUE_KIND_I64 as i32).to_le_bytes(),
                        )
                        .expect("write arr elem_tag");
                    memory
                        .write(
                            arr_ptr + std::mem::offset_of!(FaberRtV1ArrayHeader, _pad) as u64,
                            &0i32.to_le_bytes(),
                        )
                        .expect("write arr pad");
                    memory
                        .write(
                            arr_ptr + std::mem::offset_of!(FaberRtV1ArrayHeader, list) as u64,
                            &list_ptr.to_le_bytes(),
                        )
                        .expect("write arr list");
                    Ok(Some(Scalar::Ptr(arr_ptr)))
                }
                _ => Err(TrapKind::ProgramLogic),
            }
        }
    }

    // 1. Canonical mode keeps both opaque imports.
    {
        let (types, func) = make_arr_len_mir();
        let ctx = MirValidationContext::new(&types);
        let mir = ValidatedMir::new(
            MirProgram {
                functions: vec![func],
            },
            ctx,
        )
        .expect("mir");
        let lir = lower_program_with_config(&mir, LowerConfig::canonical()).expect("lower");
        validate(&lir).expect("validate canonical arr_len");
        assert!(lir.imports.iter().any(|i| i.name == SYMBOL_ARRAY_LENGTH));
    }
    {
        let (types, func) = make_arr_get_mir();
        let ctx = MirValidationContext::new(&types);
        let mir = ValidatedMir::new(
            MirProgram {
                functions: vec![func],
            },
            ctx,
        )
        .expect("mir");
        let lir = lower_program_with_config(&mir, LowerConfig::canonical()).expect("lower");
        validate(&lir).expect("validate canonical arr_get");
        assert!(lir.imports.iter().any(|i| i.name == SYMBOL_ARRAY_LENGTH));
        assert!(lir.imports.iter().any(|i| i.name == SYMBOL_ARRAY_GET));
    }

    // 2. Native host mode eliminates array_length & array_get imports and executes via OracleMemory.
    {
        let (types, func) = make_arr_len_mir();
        let ctx = MirValidationContext::new(&types);
        let mir = ValidatedMir::new(
            MirProgram {
                functions: vec![func],
            },
            ctx,
        )
        .expect("mir");
        let mut lir = lower_program_with_config(&mir, LowerConfig::native_host()).expect("lower");
        assert!(lir.imports.iter().all(|i| i.name != SYMBOL_ARRAY_LENGTH));
        assert!(lir.imports.iter().all(|i| i.name != SYMBOL_ARRAY_GET));
        validate(&lir).expect("validate native arr_len");

        let alloc_imp = ImportId(u32::try_from(lir.imports.len()).expect("imp id"));
        lir.imports.push(Import {
            id: alloc_imp,
            name: "__test_alloc_array".to_owned(),
            sig: Sig {
                params: vec![],
                rets: vec![Ty::Ptr],
                cc: CallConv::PlatformC,
            },
        });
        let driver_id = FuncId(u32::try_from(lir.functions.len()).expect("func id"));
        lir.functions.push(Function {
            id: driver_id,
            name: "__test_len_driver".to_owned(),
            sig: Sig {
                params: vec![],
                rets: vec![Ty::I64],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![],
                insts: vec![
                    Inst {
                        results: vec![(ValId(0), Ty::Ptr)],
                        op: Op::CallImport {
                            import: alloc_imp,
                            args: vec![],
                        },
                    },
                    Inst {
                        results: vec![(ValId(1), Ty::I64)],
                        op: Op::Call {
                            func: FuncId(0),
                            args: vec![ValId(0), ValId(0)],
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(1)],
                },
            }],
        });
        let checked = validate(&lir).expect("validate native arr_len driver");
        assert_eq!(
            run(
                &checked,
                driver_id,
                &[],
                &mut ArrayHost {
                    items: vec![10, 20, 30]
                }
            )
            .unwrap(),
            Outcome::Returned(vec![Scalar::I64(3)])
        );
        assert_eq!(
            run(&checked, driver_id, &[], &mut ArrayHost { items: vec![] }).unwrap(),
            Outcome::Returned(vec![Scalar::I64(0)])
        );
    }

    {
        let (types, func) = make_arr_get_mir();
        let ctx = MirValidationContext::new(&types);
        let mir = ValidatedMir::new(
            MirProgram {
                functions: vec![func],
            },
            ctx,
        )
        .expect("mir");
        let mut lir = lower_program_with_config(&mir, LowerConfig::native_host()).expect("lower");
        assert!(lir.imports.iter().all(|i| i.name != SYMBOL_ARRAY_LENGTH));
        assert!(lir.imports.iter().all(|i| i.name != SYMBOL_ARRAY_GET));
        validate(&lir).expect("validate native arr_get");
        assert!(lir.functions[0].blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i.op,
                    Op::Cmp {
                        op: radix_lir::CmpOp::UGe,
                        ..
                    }
                )
            })
        }));

        let alloc_imp = ImportId(u32::try_from(lir.imports.len()).expect("imp id"));
        lir.imports.push(Import {
            id: alloc_imp,
            name: "__test_alloc_array".to_owned(),
            sig: Sig {
                params: vec![],
                rets: vec![Ty::Ptr],
                cc: CallConv::PlatformC,
            },
        });
        let driver_id = FuncId(u32::try_from(lir.functions.len()).expect("func id"));
        lir.functions.push(Function {
            id: driver_id,
            name: "__test_get_driver".to_owned(),
            sig: Sig {
                params: vec![Ty::I64],
                rets: vec![Ty::I64],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), Ty::I64)],
                insts: vec![
                    Inst {
                        results: vec![(ValId(1), Ty::Ptr)],
                        op: Op::CallImport {
                            import: alloc_imp,
                            args: vec![],
                        },
                    },
                    Inst {
                        results: vec![(ValId(2), Ty::I64)],
                        op: Op::Call {
                            func: FuncId(0),
                            args: vec![ValId(1), ValId(1), ValId(0)],
                        },
                    },
                ],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        });
        let checked = validate(&lir).expect("validate native arr_get driver");
        for (idx, expected) in [(0, 10), (1, 20), (2, 30)] {
            assert_eq!(
                run(
                    &checked,
                    driver_id,
                    &[Scalar::I64(idx)],
                    &mut ArrayHost {
                        items: vec![10, 20, 30]
                    }
                )
                .unwrap(),
                Outcome::Returned(vec![Scalar::I64(expected)])
            );
        }
        assert!(matches!(
            run(
                &checked,
                driver_id,
                &[Scalar::I64(-1)],
                &mut ArrayHost {
                    items: vec![10, 20, 30]
                }
            )
            .unwrap(),
            Outcome::Trapped {
                kind: TrapKind::IndexOutOfBounds,
                ..
            }
        ));
        assert!(matches!(
            run(
                &checked,
                driver_id,
                &[Scalar::I64(3)],
                &mut ArrayHost {
                    items: vec![10, 20, 30]
                }
            )
            .unwrap(),
            Outcome::Trapped {
                kind: TrapKind::IndexOutOfBounds,
                ..
            }
        ));
        assert!(matches!(
            run(
                &checked,
                driver_id,
                &[Scalar::I64(0)],
                &mut ArrayHost { items: vec![] }
            )
            .unwrap(),
            Outcome::Trapped {
                kind: TrapKind::IndexOutOfBounds,
                ..
            }
        ));
    }
}
