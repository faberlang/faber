//! Value-side `b ← copy c` on the Swift target: a genus value (bare or applied
//! generic) is rebuilt as a fresh instance, list/map/set values are Swift value
//! types, and unmarked assignment shares.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLocal, HirModule, HirParam, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, SemanticMutability, Type, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    }
}

/// One local `HirStatement` for the declaration-form fixtures.
fn decl_local(
    interner: &mut Interner,
    id: u32,
    def: u32,
    name: &str,
    ty: radix_types::TypeId,
    init: Option<HirExpression>,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def),
            name: interner.intern(name),
            ty: Some(ty),
            init,
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::new(0, 1),
    }
}

fn emit_collection_binding(
    types: &TypeTable,
    source_ty: radix_types::TypeId,
    target_ty: radix_types::TypeId,
    init: HirExpression,
    target_mutable: bool,
) -> String {
    let mut interner = Interner::new();
    let span = Span::new(0, 1);
    let source = decl_local(&mut interner, 1, 1, "a", source_ty, None);
    let target = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(2),
            name: interner.intern("b"),
            ty: Some(target_ty),
            init: Some(init),
            mutable: target_mutable,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![source, target], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(&hir, types, &interner)
        .generate(&hir, types, &interner)
        .expect("Swift emits the collection binding")
        .code
}

/// Swift text of `func mutate(c: param_ty) -> ret_ty { }` with the genus
/// `Holder` (`DefId` 9, no fields) declared. Shared by the parameter entry-copy
/// tests; the caller supplies the HIR type recorded for `c` and the return.
fn emit_param_function(
    param_ty: radix_types::TypeId,
    ret_ty: radix_types::TypeId,
    types: &TypeTable,
) -> String {
    let mut interner = Interner::new();
    let span = Span::new(0, 1);
    let holder = HirStruct {
        name: interner.intern("Holder"),
        type_params: Vec::new(),
        fields: Vec::new(),
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let func = HirFunction {
        name: interner.intern("mutate"),
        type_params: vec![],
        params: vec![HirParam {
            def_id: DefId(1),
            name: interner.intern("c"),
            ty: param_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(HirBlock {
            discipline: Default::default(),
            statements: vec![],
            expr: None,
            span,
            breakable: None,
            end: None,
        }),
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(10),
                def_id: DefId(9),
                kind: HirItemKind::Struct(holder),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(11),
                def_id: DefId(2),
                kind: HirItemKind::Function(Box::new(func)),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    SwiftCodegen::new(&hir, types, &interner)
        .generate(&hir, types, &interner)
        .expect("Swift emits the function")
        .code
}

/// Negative coverage: only `copy`/`own` over a genus (bare or applied) gets
/// the `var p_c = <copy>` entry prologue. A borrowed parameter (`Holder` or
/// `Ref(Immutable, Holder)`) shares the caller's instance. A `copy` over a
/// Swift value collection (`list<int>`) takes no genus rebuild; it gets the
/// writable `var p_c = p_c` carrier that a mutating body needs (BUG-25).
#[test]
fn borrowed_genus_param_emits_no_entry_copy() {
    let mut types = TypeTable::new();
    let genus = types.intern(Type::Struct(DefId(9)));

    let borrowed = emit_param_function(genus, genus, &types);
    assert!(borrowed.contains("func "), "{borrowed}");
    assert!(!borrowed.contains("var p_c = "), "{borrowed}");
    assert!(!borrowed.contains("return Holder("), "{borrowed}");

    let immutable = types.intern(Type::Ref(SemanticMutability::Immutable, genus));
    let immutable_out = emit_param_function(immutable, genus, &types);
    assert!(immutable_out.contains("func "), "{immutable_out}");
    assert!(!immutable_out.contains("var p_c = "), "{immutable_out}");
    assert!(!immutable_out.contains("return Holder("), "{immutable_out}");

    let number = types.intern(Type::Primitive(Primitive::Int));
    let list = types.array(number);
    let value = types.intern(Type::Ref(SemanticMutability::Copy, list));
    let value_out = emit_param_function(value, genus, &types);
    assert!(value_out.contains("func "), "{value_out}");
    assert!(
        value_out.contains("var p_c = p_c"),
        "a copy collection parameter takes a writable carrier: {value_out}"
    );
    assert!(
        !value_out.contains("return Holder("),
        "a copy collection parameter takes no genus rebuild: {value_out}"
    );
}

#[test]
fn immutable_collection_bind_captures_read_only_value_at_initialization() {
    let mut types = TypeTable::new();
    let number = types.intern(Type::Primitive(Primitive::Int));
    let list = types.array(number);
    let source_ty = types.intern(Type::Ref(SemanticMutability::Mutable, list));
    let target_ty = types.intern(Type::Ref(SemanticMutability::Immutable, list));
    let source = expr(3, HirExpressionKind::Path(DefId(1)), source_ty);
    let out = emit_collection_binding(&types, source_ty, target_ty, source, false);

    assert!(out.contains("let l_b: [Int] = l_a"), "{out}");
    assert!(
        !out.contains("{ get { l_a }"),
        "an immutable binding must not follow later source rebindings: {out}"
    );
    assert!(!out.contains("set {"), "{out}");
}

#[test]
fn ref_collection_local_emits_var_without_setter() {
    let mut types = TypeTable::new();
    let number = types.intern(Type::Primitive(Primitive::Int));
    let cap = types.intern_index(radix_types::IndexExpr::Literal(4));
    let bounded_list = types.intern(Type::BoundedArray {
        element: number,
        capacity: cap,
    });
    let target_ty = types.intern(Type::Ref(SemanticMutability::Immutable, bounded_list));
    let source = expr(3, HirExpressionKind::Path(DefId(1)), bounded_list);
    let out = emit_collection_binding(&types, bounded_list, target_ty, source, true);

    assert!(out.contains("var l_b: [Int] = l_a"), "{out}");
    assert!(!out.contains("get {"), "{out}");
    assert!(!out.contains("set {"), "{out}");
}

#[test]
fn copy_container_of_classes_deep_copies_in_locals_params_and_calls() {
    use radix_hir::{HirArgMarker, HirCallArg, HirField, HirObjectField, HirObjectKey, HirStruct};
    use radix_types::TypeId;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = Span::new(0, 1);

    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let box_def = DefId(10);
    let box_sym = interner.intern("Box");
    let v_sym = interner.intern("v");
    let box_ty = types.intern(Type::Struct(box_def));

    let list_box_ty = types.array(box_ty);
    let copy_list_box_ty = types.intern(Type::Ref(SemanticMutability::Copy, list_box_ty));
    let own_list_box_ty = types.intern(Type::Ref(SemanticMutability::Own, list_box_ty));
    let nested_list_box_ty = types.array(list_box_ty);
    let map_box_ty = types.map(str_ty, box_ty);
    let copy_map_box_ty = types.intern(Type::Ref(SemanticMutability::Copy, map_box_ty));
    let queue_box_ty = types.intern(Type::Queue(box_ty));
    let copy_queue_box_ty = types.intern(Type::Ref(SemanticMutability::Copy, queue_box_ty));
    let stack_box_ty = types.intern(Type::Stack(box_ty));
    let copy_stack_box_ty = types.intern(Type::Ref(SemanticMutability::Copy, stack_box_ty));
    let tup_box_ty = types.intern(Type::Tuple(vec![box_ty, int_ty]));
    let copy_tup_box_ty = types.intern(Type::Ref(SemanticMutability::Copy, tup_box_ty));
    let opt_list_box_ty = types.intern(Type::Option(list_box_ty));
    let copy_opt_list_box_ty = types.intern(Type::Ref(SemanticMutability::Copy, opt_list_box_ty));
    let union_box_ty = types.intern(Type::Union(vec![box_ty, int_ty]));
    let copy_union_box_ty = types.intern(Type::Ref(SemanticMutability::Copy, union_box_ty));

    let box_field_sym = interner.intern("box");
    let n_sym = interner.intern("n");
    let mut rec_fields = handroll::FxHashMap::default();
    rec_fields.insert(box_field_sym, box_ty);
    rec_fields.insert(n_sym, int_ty);
    let rec_box_ty = types.intern(Type::Record(rec_fields));
    let copy_rec_box_ty = types.intern(Type::Ref(SemanticMutability::Copy, rec_box_ty));

    let list_int_ty = types.array(int_ty);
    let copy_list_int_ty = types.intern(Type::Ref(SemanticMutability::Copy, list_int_ty));

    let box_struct = HirStruct {
        name: box_sym,
        type_params: vec![],
        fields: vec![HirField {
            def_id: DefId(11),
            name: v_sym,
            ty: int_ty,
            modifier: Some(radix_syntax::FieldModifier::Mut),
            sponte: false,
            annotations: vec![],
            init: None,
            span,
        }],
        methods: vec![],
        implements: vec![],
    };

    let make_fn = |def_id: u32,
                   name: &str,
                   param_def: u32,
                   param_ty: TypeId,
                   stmts: Vec<HirStatement>,
                   interner: &mut Interner| {
        HirItem {
            annotations: vec![],
            id: HirId(def_id),
            def_id: DefId(def_id),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: interner.intern(name),
                type_params: vec![],
                params: vec![HirParam {
                    def_id: DefId(param_def),
                    name: interner.intern("xs"),
                    ty: param_ty,
                    mode: radix_hir::HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span,
                }],
                cli_args: None,
                ret_ty: Some(int_ty),
                err_ty: None,
                body: Some(HirBlock::simple(stmts, None, span)),
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_async: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            span,
        }
    };

    let mut_elem_field = |base_def: u32, base_ty: TypeId, val: u64| HirStatement {
        id: HirId(900 + val as u32),
        kind: HirStatementKind::Expr(expr(
            950 + val as u32,
            HirExpressionKind::Assign(
                Box::new(expr(
                    960 + val as u32,
                    HirExpressionKind::Field(
                        Box::new(expr(
                            970 + val as u32,
                            HirExpressionKind::Index(
                                Box::new(expr(
                                    980 + val as u32,
                                    HirExpressionKind::Path(DefId(base_def)),
                                    base_ty,
                                )),
                                Box::new(expr(
                                    990 + val as u32,
                                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                                    int_ty,
                                )),
                            ),
                            box_ty,
                        )),
                        v_sym,
                    ),
                    int_ty,
                )),
                Box::new(expr(
                    1000 + val as u32,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(val)),
                    int_ty,
                )),
            ),
            int_ty,
        )),
        span,
    };

    let ret_first_v = |base_def: u32, base_ty: TypeId| HirStatement {
        id: HirId(1100 + base_def),
        kind: HirStatementKind::Return(Some(expr(
            1110 + base_def,
            HirExpressionKind::Field(
                Box::new(expr(
                    1120 + base_def,
                    HirExpressionKind::Index(
                        Box::new(expr(
                            1130 + base_def,
                            HirExpressionKind::Path(DefId(base_def)),
                            base_ty,
                        )),
                        Box::new(expr(
                            1140 + base_def,
                            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                            int_ty,
                        )),
                    ),
                    box_ty,
                )),
                v_sym,
            ),
            int_ty,
        ))),
        span,
    };

    // fn take_copy(copy list<Box> xs) -> int
    let fn_copy = make_fn(
        20,
        "take_copy",
        21,
        copy_list_box_ty,
        vec![
            mut_elem_field(21, list_box_ty, 91),
            ret_first_v(21, list_box_ty),
        ],
        &mut interner,
    );
    // fn take_aliased_copy(copy list<Box> xs) -> int {
    //     mut list<Box> alias = xs
    //     alias[0].v = 92
    //     return xs[0].v
    // }
    let fn_aliased_copy = make_fn(
        30,
        "take_aliased_copy",
        31,
        copy_list_box_ty,
        vec![
            decl_local(
                &mut interner,
                32,
                33,
                "alias",
                list_box_ty,
                Some(expr(34, HirExpressionKind::Path(DefId(31)), list_box_ty)),
            ),
            mut_elem_field(33, list_box_ty, 92),
            ret_first_v(31, list_box_ty),
        ],
        &mut interner,
    );
    // fn take_own(own list<Box> xs) -> int { xs[0].v = 93; return xs[0].v }
    let fn_own = make_fn(
        40,
        "take_own",
        41,
        own_list_box_ty,
        vec![
            mut_elem_field(41, list_box_ty, 93),
            ret_first_v(41, list_box_ty),
        ],
        &mut interner,
    );

    let box_ctor = |id: u32, v: u64| {
        expr(
            id,
            HirExpressionKind::Struct(
                box_def,
                vec![(
                    v_sym,
                    expr(
                        id + 1,
                        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(v)),
                        int_ty,
                    ),
                )],
            ),
            box_ty,
        )
    };

    let append_sym = interner.intern("appende");
    let stmts = vec![
        decl_local(
            &mut interner,
            100,
            100,
            "b",
            box_ty,
            Some(box_ctor(101, 10)),
        ),
        decl_local(
            &mut interner,
            102,
            102,
            "boxes",
            list_box_ty,
            Some(expr(
                103,
                HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(expr(
                    104,
                    HirExpressionKind::Path(DefId(100)),
                    box_ty,
                ))]),
                list_box_ty,
            )),
        ),
        decl_local(
            &mut interner,
            105,
            105,
            "boxes_copy",
            copy_list_box_ty,
            Some(expr(106, HirExpressionKind::Path(DefId(102)), list_box_ty)),
        ),
        decl_local(
            &mut interner,
            107,
            107,
            "nested",
            nested_list_box_ty,
            Some(expr(
                108,
                HirExpressionKind::Array(vec![]),
                nested_list_box_ty,
            )),
        ),
        HirStatement {
            id: HirId(109),
            kind: HirStatementKind::Expr(expr(
                110,
                HirExpressionKind::MethodCall(
                    Box::new(expr(
                        111,
                        HirExpressionKind::Path(DefId(107)),
                        nested_list_box_ty,
                    )),
                    append_sym,
                    vec![],
                    vec![HirCallArg {
                        name: None,
                        spread: false,
                        marker: None,
                        expr: expr(
                            112,
                            HirExpressionKind::Marked {
                                marker: HirArgMarker::Copy,
                                expr: Box::new(expr(
                                    113,
                                    HirExpressionKind::Path(DefId(102)),
                                    list_box_ty,
                                )),
                            },
                            list_box_ty,
                        ),
                        span,
                    }],
                    None,
                ),
                types.primitive(Primitive::Void),
            )),
            span,
        },
        decl_local(
            &mut interner,
            120,
            120,
            "m",
            map_box_ty,
            Some(expr(121, HirExpressionKind::Empty, map_box_ty)),
        ),
        decl_local(
            &mut interner,
            122,
            122,
            "m_copy",
            copy_map_box_ty,
            Some(expr(123, HirExpressionKind::Path(DefId(120)), map_box_ty)),
        ),
        decl_local(
            &mut interner,
            124,
            124,
            "q",
            queue_box_ty,
            Some(expr(125, HirExpressionKind::Empty, queue_box_ty)),
        ),
        decl_local(
            &mut interner,
            126,
            126,
            "q_copy",
            copy_queue_box_ty,
            Some(expr(127, HirExpressionKind::Path(DefId(124)), queue_box_ty)),
        ),
        decl_local(
            &mut interner,
            128,
            128,
            "s",
            stack_box_ty,
            Some(expr(129, HirExpressionKind::Empty, stack_box_ty)),
        ),
        decl_local(
            &mut interner,
            130,
            130,
            "s_copy",
            copy_stack_box_ty,
            Some(expr(131, HirExpressionKind::Path(DefId(128)), stack_box_ty)),
        ),
        decl_local(
            &mut interner,
            132,
            132,
            "tup",
            tup_box_ty,
            Some(expr(
                133,
                HirExpressionKind::Tuple(
                    vec![
                        expr(134, HirExpressionKind::Path(DefId(100)), box_ty),
                        expr(
                            135,
                            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
                            int_ty,
                        ),
                    ],
                    None,
                ),
                tup_box_ty,
            )),
        ),
        decl_local(
            &mut interner,
            136,
            136,
            "tup_copy",
            copy_tup_box_ty,
            Some(expr(137, HirExpressionKind::Path(DefId(132)), tup_box_ty)),
        ),
        decl_local(
            &mut interner,
            138,
            138,
            "rec",
            rec_box_ty,
            Some(expr(
                139,
                HirExpressionKind::Ascribe {
                    source: Box::new(expr(
                        140,
                        HirExpressionKind::Tuple(vec![], None),
                        rec_box_ty,
                    )),
                    target: rec_box_ty,
                    entries: Some(vec![
                        HirObjectField {
                            key: HirObjectKey::Ident(box_field_sym),
                            value: Some(expr(141, HirExpressionKind::Path(DefId(100)), box_ty)),
                        },
                        HirObjectField {
                            key: HirObjectKey::Ident(n_sym),
                            value: Some(expr(
                                142,
                                HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
                                int_ty,
                            )),
                        },
                    ]),
                },
                rec_box_ty,
            )),
        ),
        decl_local(
            &mut interner,
            143,
            143,
            "rec_copy",
            copy_rec_box_ty,
            Some(expr(144, HirExpressionKind::Path(DefId(138)), rec_box_ty)),
        ),
        decl_local(
            &mut interner,
            145,
            145,
            "opt_boxes",
            opt_list_box_ty,
            Some(expr(
                146,
                HirExpressionKind::Path(DefId(102)),
                opt_list_box_ty,
            )),
        ),
        decl_local(
            &mut interner,
            147,
            147,
            "opt_copy",
            copy_opt_list_box_ty,
            Some(expr(
                148,
                HirExpressionKind::Path(DefId(145)),
                opt_list_box_ty,
            )),
        ),
        decl_local(
            &mut interner,
            149,
            149,
            "u",
            union_box_ty,
            Some(expr(150, HirExpressionKind::Path(DefId(100)), box_ty)),
        ),
        decl_local(
            &mut interner,
            151,
            151,
            "u_copy",
            copy_union_box_ty,
            Some(expr(152, HirExpressionKind::Path(DefId(149)), union_box_ty)),
        ),
        decl_local(
            &mut interner,
            153,
            153,
            "nums",
            list_int_ty,
            Some(expr(
                154,
                HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(expr(
                    155,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
                    int_ty,
                ))]),
                list_int_ty,
            )),
        ),
        decl_local(
            &mut interner,
            156,
            156,
            "nums_copy",
            copy_list_int_ty,
            Some(expr(157, HirExpressionKind::Path(DefId(153)), list_int_ty)),
        ),
        decl_local(
            &mut interner,
            160,
            160,
            "r1",
            int_ty,
            Some(expr(
                161,
                HirExpressionKind::Call(
                    Box::new(expr(162, HirExpressionKind::Path(DefId(20)), int_ty)),
                    vec![],
                    vec![HirCallArg {
                        name: None,
                        spread: false,
                        marker: Some(HirArgMarker::Copy),
                        expr: expr(163, HirExpressionKind::Path(DefId(102)), list_box_ty),
                        span,
                    }],
                    None,
                ),
                int_ty,
            )),
        ),
        decl_local(
            &mut interner,
            164,
            164,
            "r2",
            int_ty,
            Some(expr(
                165,
                HirExpressionKind::Call(
                    Box::new(expr(166, HirExpressionKind::Path(DefId(30)), int_ty)),
                    vec![],
                    vec![HirCallArg {
                        name: None,
                        spread: false,
                        marker: Some(HirArgMarker::Copy),
                        expr: expr(167, HirExpressionKind::Path(DefId(102)), list_box_ty),
                        span,
                    }],
                    None,
                ),
                int_ty,
            )),
        ),
        decl_local(
            &mut interner,
            168,
            168,
            "reassigned",
            list_box_ty,
            Some(expr(169, HirExpressionKind::Array(vec![]), list_box_ty)),
        ),
        decl_local(
            &mut interner,
            170,
            170,
            "alias_of_reassigned",
            list_box_ty,
            Some(expr(171, HirExpressionKind::Path(DefId(168)), list_box_ty)),
        ),
        HirStatement {
            id: HirId(172),
            kind: HirStatementKind::Expr(expr(
                173,
                HirExpressionKind::Assign(
                    Box::new(expr(174, HirExpressionKind::Path(DefId(168)), list_box_ty)),
                    Box::new(expr(
                        175,
                        HirExpressionKind::Marked {
                            marker: HirArgMarker::Copy,
                            expr: Box::new(expr(
                                176,
                                HirExpressionKind::Path(DefId(102)),
                                list_box_ty,
                            )),
                        },
                        list_box_ty,
                    )),
                ),
                list_box_ty,
            )),
            span,
        },
        decl_local(
            &mut interner,
            180,
            180,
            "r3",
            int_ty,
            Some(expr(
                181,
                HirExpressionKind::Call(
                    Box::new(expr(182, HirExpressionKind::Path(DefId(40)), int_ty)),
                    vec![],
                    vec![HirCallArg {
                        name: None,
                        spread: false,
                        marker: Some(HirArgMarker::Own),
                        expr: expr(183, HirExpressionKind::Path(DefId(102)), list_box_ty),
                        span,
                    }],
                    None,
                ),
                int_ty,
            )),
        ),
    ];

    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: vec![],
                id: HirId(10),
                def_id: box_def,
                kind: HirItemKind::Struct(box_struct),
                span,
            },
            fn_copy,
            fn_aliased_copy,
            fn_own,
        ],
        entry: Some(HirBlock::simple(stmts, None, span)),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Swift emits deep copies for class-holding containers")
        .code;

    // 1. Copy param emits deep copy prologue and no duplicate `var p_xs = p_xs`.
    assert!(
        code.contains("func take_copy(") && code.contains("var p_xs = { () -> [Box] in"),
        "{code}"
    );
    assert!(
        !code.contains("var p_xs = p_xs\n    var p_xs ="),
        "copy param must not declare p_xs twice:\n{code}"
    );
    // 2. Boxed collection local reassigned with `copy` deep-copies inside `FaberRef(...)`.
    assert!(
        code.contains("_fabbox_l_reassigned = FaberRef({ () -> [Box] in"),
        "reassigned boxed collection local must deep-copy inside FaberRef:\n{code}"
    );
    // 3. `own list<Box>` param stays a shallow writable binding (does not clone elements).
    let own_fn = code
        .split("func take_own(")
        .nth(1)
        .expect("take_own emitted");
    let own_body = own_fn.split("\n}\n").next().unwrap_or(own_fn);
    assert!(own_body.contains("var p_xs = p_xs"), "{own_body}");
    assert!(
        !own_body.contains("__faber_copy_memo"),
        "`own` on list<Box> must not clone inner Box instances:\n{own_body}"
    );
    // 4. Local container copies emit deep-copy IIFEs; scalar list copy does not.
    assert!(
        code.contains("var l_boxes_copy: [Box] = { () -> [Box] in"),
        "{code}"
    );
    assert!(code.contains("l_nested.append({ () -> [Box] in"), "{code}");
    assert!(code.contains(".mapValues { __faber_val_"), "{code}");
    assert!(
        code.contains("var l_q_copy: [Box] = { () -> [Box] in"),
        "{code}"
    );
    assert!(
        code.contains("var l_s_copy: [Box] = { () -> [Box] in"),
        "{code}"
    );
    assert!(
        code.contains("var l_tup_copy: (Box, Int) = { () -> (Box, Int) in"),
        "{code}"
    );
    assert!(code.contains("var l_rec_copy: "), "{code}");
    assert!(
        code.contains("var l_opt_copy: [Box]? = { () -> [Box]? in"),
        "{code}"
    );
    assert!(code.contains("switch __faber_input {"), "{code}");
    assert!(
        code.contains("var l_nums_copy: [Int] = l_nums\n"),
        "scalar list copy must stay a plain value copy:\n{code}"
    );

    // 5. Compile and execute the emitted Swift when `swiftc` is installed to
    // prove syntax validity (including nested closures, mapValues, tuple/record
    // IIFEs, optional chaining, tagged-union switch, and boxed FaberRef locals)
    // and runtime non-aliasing across every copied container.
    let needle = "        var l_r3: Int = take_own(xs: l_boxes)";
    let checks = concat!(
        "        l_boxes_copy[0].v = 11\n",
        "        l_nested[0][0].v = 12\n",
        "        l_tup_copy.0.v = 16\n",
        "        l_rec_copy.box.v = 17\n",
        "        l_opt_copy![0].v = 19\n",
        "        if case .Box(let ub) = l_u_copy { ub.v = 20 }\n",
        "        l_reassigned[0].v = 22\n",
        "        precondition(l_alias_of_reassigned.count == 0)\n",
        "        precondition(l_b.v == 10, \"original Box mutated: \\(l_b.v)\")\n",
        "        precondition(l_r1 == 91 && l_r2 == 92)\n",
        "        var l_r3: Int = take_own(xs: l_boxes)\n",
        "        precondition(l_r3 == 93 && l_b.v == 93, \"own list<Box> must not clone inner Box: \\(l_b.v)\")\n",
        "        let l_pair: [Box] = [l_b, l_b]\n",
        "        let l_pair_copy: [Box] = { () -> [Box] in let __faber_input: [Box] = l_pair; var __faber_copy_memo: [ObjectIdentifier: AnyObject] = [:]; return __faber_input.map { __faber_elem_0 in { () -> Box in let __faber_source = __faber_elem_0; let __faber_id = ObjectIdentifier(__faber_source); if let __faber_cached = __faber_copy_memo[__faber_id] as? Box { return __faber_cached }; let __faber_result = Box(v: __faber_source.v); __faber_copy_memo[__faber_id] = __faber_result; return __faber_result }() } }()\n",
        "        l_pair_copy[0].v = 77\n",
        "        precondition(l_pair_copy[1].v == 77 && l_b.v == 93)\n",
    );
    assert!(code.contains(needle), "{code}");
    let instrumented = code.replacen(needle, checks, 1);
    match crate::build::build(instrumented) {
        Ok(artifact) => {
            let dir = tempfile::tempdir().expect("tempdir");
            let bin_path = dir.path().join("copy_containers");
            std::fs::write(&bin_path, artifact.bytes).expect("write swift binary");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
                    .expect("chmod swift binary");
            }
            let run = std::process::Command::new(&bin_path)
                .output()
                .expect("run compiled swift binary");
            assert!(
                run.status.success(),
                "compiled swift binary failed:\n{}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
        Err(crate::build::BuildError::ToolchainUnavailable(_)) => {}
        Err(other) => panic!("swift build failed: {other:?}"),
    }
}
