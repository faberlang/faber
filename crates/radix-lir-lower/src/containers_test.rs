//! Unit & LIR-validation tests for `regex`, `match`, `Set<T>`, `Ledger<K, V>`,
//! `RangedArray`, `BoundedString`/`BoundedAscii`, opaque structs, and recursive structs/enums.

use crate::layout::classify_repr;
use crate::{LowerConfig, lower_program_with_config};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::{Ty, validate};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId,
    MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
    ValidatedMir,
};
use radix_types::{IndexExpr, MirCollectionOp, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: span(),
    }
}

fn place(id: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(id)),
        projections: vec![],
    }
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement { kind, span: span() }
}

fn single_fn(
    locals: Vec<MirLocal>,
    statements: Vec<MirStatement>,
    return_ty: MirType,
) -> MirProgram {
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
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
                span: span(),
            }],
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        }],
        ..MirProgram::default()
    }
}

fn lower_and_validate(program: MirProgram, ctx: MirValidationContext<'_>) -> radix_lir::Program {
    let mir = ValidatedMir::new(program, ctx).expect("validated mir");
    let lir = lower_program_with_config(&mir, LowerConfig::canonical()).expect("lower succeeds");
    validate(&lir).expect("LIR validates cleanly");
    lir
}

#[test]
fn regex_literal_and_operations_lower_and_validate() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let pat = interner.intern("(?P<w>[a-z]+)-([0-9]+)");
    let flags = interner.intern("i");
    let text_lit = interner.intern("abc-12");
    let repl_lit = interner.intern("X");
    let group_name = interner.intern("w");

    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let str_t = MirType::semantic(types.primitive(Primitive::String));
    let regex_t = MirType::semantic(types.primitive(Primitive::Regex));
    let match_t = MirType::semantic(types.primitive(Primitive::Match));
    let opt_match_t = MirType::semantic(types.intern(Type::Option(match_t.semantic_id())));
    let opt_str_t = MirType::semantic(types.intern(Type::Option(str_t.semantic_id())));
    let list_match_t = MirType::semantic(types.intern(Type::Array(match_t.semantic_id())));
    let list_str_t = MirType::semantic(types.intern(Type::Array(str_t.semantic_id())));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);

    let prog = single_fn(
        vec![
            local(0, regex_t),
            local(1, bool_t),
            local(2, opt_match_t),
            local(3, list_match_t),
            local(4, list_str_t),
            local(5, str_t),
            local(6, match_t),
            local(7, i64_t),
            local(8, opt_str_t),
        ],
        vec![
            stmt(MirStatementKind::Assign {
                place: place(0),
                value: MirValue {
                    id: MirValueId(0),
                    ty: regex_t,
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Regex {
                        pattern: pat,
                        flags: Some(flags),
                    })),
                    span: span(),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(1)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::RegexMatches),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::String(text_lit)),
                    ],
                    return_ty: bool_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(2)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::RegexFind),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::String(text_lit)),
                    ],
                    return_ty: opt_match_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(3)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::RegexFindAll),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::String(text_lit)),
                    ],
                    return_ty: list_match_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(4)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::RegexSplit),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::String(text_lit)),
                    ],
                    return_ty: list_str_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(5)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::RegexReplace),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::String(text_lit)),
                        MirOperand::Constant(MirConstant::String(repl_lit)),
                    ],
                    return_ty: str_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(5)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::RegexReplaceEach),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::String(text_lit)),
                        MirOperand::Place(place(4)),
                    ],
                    return_ty: str_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(5)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::MatchText),
                    args: vec![MirOperand::Place(place(6))],
                    return_ty: str_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(7)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::MatchStart),
                    args: vec![MirOperand::Place(place(6))],
                    return_ty: i64_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(7)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::MatchEnd),
                    args: vec![MirOperand::Place(place(6))],
                    return_ty: i64_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(8)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::MatchGroup),
                    args: vec![
                        MirOperand::Place(place(6)),
                        MirOperand::Constant(MirConstant::Int(1)),
                    ],
                    return_ty: opt_str_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(8)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::MatchNamed),
                    args: vec![
                        MirOperand::Place(place(6)),
                        MirOperand::Constant(MirConstant::String(group_name)),
                    ],
                    return_ty: opt_str_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(5)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TextEscape),
                    args: vec![MirOperand::Constant(MirConstant::String(text_lit))],
                    return_ty: str_t,
                },
            }),
        ],
        void_t,
    );

    let lir = lower_and_validate(prog, ctx);
    let imports: Vec<&str> = lir.imports.iter().map(|i| i.name.as_str()).collect();
    for expected in [
        "__faber_rt_v1_regex_literal_1_ptr_to_ptr",
        "__faber_rt_v1_regex_matches",
        "__faber_rt_v1_regex_find",
        "__faber_rt_v1_regex_find_all",
        "__faber_rt_v1_regex_split",
        "__faber_rt_v1_regex_replace",
        "__faber_rt_v1_regex_replace_each",
        "__faber_rt_v1_match_text",
        "__faber_rt_v1_match_start",
        "__faber_rt_v1_match_end",
        "__faber_rt_v1_match_group",
        "__faber_rt_v1_match_named",
        "__faber_rt_v1_text_escape",
    ] {
        assert!(imports.contains(&expected), "missing import {expected}");
    }
}

#[test]
fn set_construction_algebra_relations_and_conversion_lower() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let set_t = MirType::semantic(types.intern(Type::Set(i64_t.semantic_id())));
    let list_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);

    let prog = single_fn(
        vec![
            local(0, set_t),
            local(1, set_t),
            local(2, set_t),
            local(3, bool_t),
            local(4, list_t),
        ],
        vec![
            stmt(MirStatementKind::Construct {
                destination: place(0),
                aggregate: MirAggregate {
                    ty: set_t,
                    kind: MirAggregateKind::Set,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                    ]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: place(1),
                aggregate: MirAggregate {
                    ty: set_t,
                    kind: MirAggregateKind::Set,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Constant(MirConstant::Int(2)),
                    )]),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::Int(3)),
                    ],
                    return_ty: void_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(3)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Contains),
                    args: vec![
                        MirOperand::Place(place(0)),
                        MirOperand::Constant(MirConstant::Int(2)),
                    ],
                    return_ty: bool_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(2)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Union),
                    args: vec![MirOperand::Place(place(0)), MirOperand::Place(place(1))],
                    return_ty: set_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(3)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::IsSuperset),
                    args: vec![MirOperand::Place(place(0)), MirOperand::Place(place(1))],
                    return_ty: bool_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(4)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: set_t,
                        target_ty: list_t,
                        params: vec![],
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: vec![],
                    }),
                    args: vec![MirOperand::Place(place(2))],
                    return_ty: list_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(2)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: list_t,
                        target_ty: set_t,
                        params: vec![],
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: vec![],
                    }),
                    args: vec![MirOperand::Place(place(4))],
                    return_ty: set_t,
                },
            }),
        ],
        void_t,
    );

    let lir = lower_and_validate(prog, ctx);
    let imports: Vec<&str> = lir.imports.iter().map(|i| i.name.as_str()).collect();
    for expected in [
        "__faber_rt_v1_set_new",
        "__faber_rt_v1_set_add",
        "__faber_rt_v1_set_contains",
        "__faber_rt_v1_set_algebra",
        "__faber_rt_v1_set_subset",
        "__faber_rt_v1_list_to_set",
        "__faber_rt_v1_map_keys",
    ] {
        assert!(imports.contains(&expected), "missing import {expected}");
    }
}

#[test]
fn ledger_construction_and_order_sensitive_equality_lower() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let ledger_t =
        MirType::semantic(types.intern(Type::Ledger(i64_t.semantic_id(), i64_t.semantic_id())));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);

    let prog = single_fn(
        vec![local(0, ledger_t), local(1, ledger_t), local(2, bool_t)],
        vec![
            stmt(MirStatementKind::Construct {
                destination: place(0),
                aggregate: MirAggregate {
                    ty: ledger_t,
                    kind: MirAggregateKind::Map,
                    fields: MirAggregateFields::Keyed(vec![]),
                },
            }),
            stmt(MirStatementKind::Construct {
                destination: place(1),
                aggregate: MirAggregate {
                    ty: ledger_t,
                    kind: MirAggregateKind::Map,
                    fields: MirAggregateFields::Keyed(vec![]),
                },
            }),
            stmt(MirStatementKind::Assign {
                place: place(2),
                value: MirValue {
                    id: MirValueId(0),
                    ty: bool_t,
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Eq,
                        lhs: MirOperand::Place(place(0)),
                        rhs: MirOperand::Place(place(1)),
                    },
                    span: span(),
                },
            }),
        ],
        void_t,
    );

    let lir = lower_and_validate(prog, ctx);
    let imports: Vec<&str> = lir.imports.iter().map(|i| i.name.as_str()).collect();
    assert!(imports.contains(&"__faber_rt_v1_ledger_new"));
    assert!(imports.contains(&"__faber_rt_v1_ledger_eq"));
}

#[test]
fn ranged_array_and_bounded_text_conversions_emit_bounds_traps() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let hi = interner.intern("hello");
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let str_t = MirType::semantic(types.primitive(Primitive::String));
    let cap_id = types.intern_index(IndexExpr::Literal(3));
    let bstr_t = MirType::semantic(types.intern(Type::BoundedString { capacity: cap_id }));
    let list_t = MirType::semantic(types.intern(Type::Array(i64_t.semantic_id())));
    let ranged_t = MirType::semantic(types.intern(Type::RangedArray {
        element: i64_t.semantic_id(),
        min: 1,
        max: Some(4),
    }));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);

    let prog = single_fn(
        vec![
            local(0, list_t),
            local(1, ranged_t),
            local(2, bstr_t),
            local(3, i64_t),
        ],
        vec![
            stmt(MirStatementKind::Construct {
                destination: place(0),
                aggregate: MirAggregate {
                    ty: list_t,
                    kind: MirAggregateKind::Array,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Constant(MirConstant::Int(42)),
                    )]),
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(1)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: list_t,
                        target_ty: ranged_t,
                        params: vec![],
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: vec![],
                    }),
                    args: vec![MirOperand::Place(place(0))],
                    return_ty: ranged_t,
                },
            }),
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(3)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::First),
                    args: vec![MirOperand::Place(place(1))],
                    return_ty: i64_t,
                },
            }),
            // Lowering-only check: `"hi"` (len 2) into exact-length `string[3]` emits the
            // bounded text failure trap (`TEXTUS_TO_BOUNDED_TEXTUS_FAILED`).
            stmt(MirStatementKind::RuntimeCall {
                destination: Some(place(2)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: str_t,
                        target_ty: bstr_t,
                        params: vec![],
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: vec![],
                    }),
                    args: vec![MirOperand::Constant(MirConstant::String(hi))],
                    return_ty: bstr_t,
                },
            }),
        ],
        void_t,
    );

    let lir = lower_and_validate(prog, ctx);
    let imports: Vec<&str> = lir.imports.iter().map(|i| i.name.as_str()).collect();
    assert!(imports.contains(&"__faber_rt_v1_bounded_range_trap"));
    let data_texts: Vec<String> = lir
        .data
        .iter()
        .filter_map(|d| {
            d.bytes
                .get(8..)
                .map(|b| String::from_utf8_lossy(b).into_owned())
        })
        .collect();
    assert!(
        data_texts.contains(
            &radix_runtime_contract::trap::text::TEXTUS_TO_BOUNDED_TEXTUS_FAILED.to_owned()
        ),
        "missing bounded text trap wording in {data_texts:?}"
    );
}

#[test]
fn recursive_and_mutual_structs_box_order_independently() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f_val = interner.intern("value");
    let f_forest = interner.intern("forest");
    let f_first = interner.intern("first");
    let f_rest = interner.intern("rest");

    let i64_t = MirType::semantic(types.primitive(Primitive::Int));
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let tree_def = DefId(700);
    let forest_def = DefId(701);
    let tree_t = MirType::semantic(types.intern(Type::Struct(tree_def)));
    let forest_t = MirType::semantic(types.intern(Type::Struct(forest_def)));
    let opt_forest_t = MirType::semantic(types.intern(Type::Option(forest_t.semantic_id())));
    let list_tree_t = MirType::semantic(types.intern(Type::Array(tree_t.semantic_id())));

    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    ctx.struct_fields
        .entry(tree_def)
        .or_default()
        .insert(f_val, i64_t);
    ctx.struct_fields
        .entry(tree_def)
        .or_default()
        .insert(f_forest, opt_forest_t);
    ctx.struct_field_order
        .insert(tree_def, vec![f_val, f_forest]);
    ctx.struct_fields
        .entry(forest_def)
        .or_default()
        .insert(f_first, tree_t);
    ctx.struct_fields
        .entry(forest_def)
        .or_default()
        .insert(f_rest, list_tree_t);
    ctx.struct_field_order
        .insert(forest_def, vec![f_first, f_rest]);

    // Classify in both orders to prove order independence.
    let tree_repr = classify_repr(&ctx, tree_t, "t").expect("tree repr");
    let forest_repr = classify_repr(&ctx, forest_t, "f").expect("forest repr");
    assert_eq!(tree_repr.storage_size(), 8);
    assert_eq!(forest_repr.storage_size(), 8);
    let tree_unboxed = crate::layout::classify_struct_unboxed(
        &ctx,
        tree_def,
        "t",
        &std::collections::HashSet::new(),
    )
    .expect("tree unboxed");
    let forest_unboxed = crate::layout::classify_struct_unboxed(
        &ctx,
        forest_def,
        "f",
        &std::collections::HashSet::new(),
    )
    .expect("forest unboxed");
    assert_eq!(tree_unboxed.storage_size(), 24);
    assert_eq!(forest_unboxed.storage_size(), 16);

    let prog = single_fn(
        vec![local(0, tree_t), local(1, forest_t), local(2, i64_t)],
        vec![stmt(MirStatementKind::Assign {
            place: place(2),
            value: MirValue {
                id: MirValueId(0),
                ty: i64_t,
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(1)),
                    projections: vec![MirProjection::Field(f_first), MirProjection::Field(f_val)],
                })),
                span: span(),
            },
        })],
        void_t,
    );

    let lir = lower_and_validate(prog, ctx);
    assert_eq!(lir.functions[0].sig.params.len(), 1);
    assert_eq!(lir.functions[0].sig.params[0], Ty::Ptr);
}

#[test]
fn regex_compile_null_routes_to_error_channel_or_traps() {
    use radix_abi::{SYMBOL_BOUNDED_ARRAY_TRAP, SYMBOL_LAST_REGEX_ERROR, SYMBOL_VALOR_TEXT};

    let types = TypeTable::new();
    let mut interner = Interner::new();
    let pat = interner.intern("(abc)\\1");
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let val_ty = MirType::semantic(types.primitive(Primitive::Value));
    let regex_ty = MirType::semantic(types.primitive(Primitive::Regex));

    let lower_regex_conv = |error_ty: Option<MirType>| {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        let func = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, regex_ty)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![stmt(MirStatementKind::RuntimeCall {
                    destination: Some(place(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            source_ty: text_ty,
                            target_ty: regex_ty,
                            flavor: radix_mir::MirConversionFlavor::Runtime,
                            recovery: None,
                            recovery_block: None,
                            params: vec![],
                            struct_defaults: vec![],
                            store: None,
                        }),
                        args: vec![MirOperand::Constant(MirConstant::String(pat))],
                        return_ty: regex_ty,
                    },
                })],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(0)))),
                    span: span(),
                },
                span: span(),
            }],
            return_ty: regex_ty,
            error_ty,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: span(),
        };
        let validated = ValidatedMir::new(
            MirProgram {
                functions: vec![func],
            },
            ctx,
        )
        .expect("valid MIR");
        let lir = crate::lower_program(&validated).expect("lower regex convert");
        validate(&lir).expect("valid LIR");
        lir
    };

    // 1. Infallible -> traps via bounded_range_trap
    let lir_plain = lower_regex_conv(None);
    let plain_imports: std::collections::HashSet<&str> =
        lir_plain.imports.iter().map(|i| i.name.as_str()).collect();
    assert!(plain_imports.contains(SYMBOL_LAST_REGEX_ERROR));
    assert!(plain_imports.contains(SYMBOL_BOUNDED_ARRAY_TRAP));

    // 2. Text error channel -> returns regex_error without trapping
    let lir_text = lower_regex_conv(Some(text_ty));
    let text_imports: std::collections::HashSet<&str> =
        lir_text.imports.iter().map(|i| i.name.as_str()).collect();
    assert!(text_imports.contains(SYMBOL_LAST_REGEX_ERROR));
    assert!(!text_imports.contains(SYMBOL_BOUNDED_ARRAY_TRAP));

    // 3. Value error channel -> boxes regex_error via value_text without trapping
    let lir_val = lower_regex_conv(Some(val_ty));
    let val_imports: std::collections::HashSet<&str> =
        lir_val.imports.iter().map(|i| i.name.as_str()).collect();
    assert!(val_imports.contains(SYMBOL_LAST_REGEX_ERROR));
    assert!(val_imports.contains(SYMBOL_VALOR_TEXT));
    assert!(!val_imports.contains(SYMBOL_BOUNDED_ARRAY_TRAP));
}

#[test]
fn set_i128_elements_use_the_same_boxing_for_construction_and_methods() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let void_t = MirType::semantic(types.primitive(Primitive::Void));
    let bool_t = MirType::semantic(types.primitive(Primitive::Bool));
    let elem_t = MirType::semantic(
        types.sized_numeric(Primitive::Int, radix_types::NumericWidth::SignedBits(128)),
    );
    let set_t = MirType::semantic(types.intern(Type::Set(elem_t.semantic_id())));
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let item = || MirOperand::Constant(MirConstant::Int(7));
    let mut statements = vec![stmt(MirStatementKind::Construct {
        destination: place(0),
        aggregate: MirAggregate {
            ty: set_t,
            kind: MirAggregateKind::Set,
            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(item())]),
        },
    })];
    for (op, dest, ty) in [
        (MirCollectionOp::Append, None, void_t),
        (MirCollectionOp::Contains, Some(place(1)), bool_t),
        (MirCollectionOp::Delete, Some(place(1)), bool_t),
    ] {
        statements.push(stmt(MirStatementKind::RuntimeCall {
            destination: dest,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args: vec![MirOperand::Place(place(0)), item()],
                return_ty: ty,
            },
        }));
    }
    let lir = lower_and_validate(
        single_fn(vec![local(0, set_t), local(1, bool_t)], statements, void_t),
        ctx,
    );
    let insts: Vec<_> = lir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.insts)
        .collect();
    let defs: std::collections::HashMap<_, _> = insts
        .iter()
        .flat_map(|i| i.results.iter().map(move |(id, _)| (*id, &i.op)))
        .collect();
    let mut calls = Vec::new();
    for inst in &insts {
        if let radix_lir::Op::CallImport { import, args } = &inst.op {
            let name = &lir.import(*import).unwrap().name;
            if [
                "__faber_rt_v1_set_add",
                "__faber_rt_v1_set_contains",
                "__faber_rt_v1_set_delete",
            ]
            .contains(&name.as_str())
            {
                let word = args.last().unwrap();
                let Some(radix_lir::Op::Convert { src: val, .. }) = defs.get(word) else {
                    panic!("{name} element must be a boxed pointer")
                };
                assert!(
                    matches!(defs.get(val), Some(radix_lir::Op::CallImport { import, .. }) if lir.import(*import).unwrap().name == "__faber_rt_v1_arena_alloc")
                );
                assert!(
                    insts
                        .iter()
                        .any(|i| matches!(&i.op, radix_lir::Op::Store { addr, .. } if addr == val))
                );
                calls.push(name.as_str());
            }
        }
    }
    assert_eq!(
        calls,
        [
            "__faber_rt_v1_set_add",
            "__faber_rt_v1_set_add",
            "__faber_rt_v1_set_contains",
            "__faber_rt_v1_set_delete"
        ]
    );
}
