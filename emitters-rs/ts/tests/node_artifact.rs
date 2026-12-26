use faber_emit_ts::TsCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirEnum, HirExpression, HirExpressionKind, HirId, HirImport,
    HirImportItem, HirInterface, HirItem, HirItemKind, HirLiteral, HirLocal, HirMatchArm,
    HirModule, HirPattern, HirStatement, HirStatementKind, HirTypeAlias, HirVariant,
    HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::collections::BTreeMap;
use std::process::Command;

fn local_stmt(
    id: u32,
    def_id: DefId,
    name: radix_lexer::Symbol,
    ty: Option<TypeId>,
    init: Option<HirExpression>,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty,
            init,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::new(0, 1),
    }
}

#[test]
fn standalone_node_artifact_embeds_runtime() {
    let code = include_str!("portable/float-param-baseline.ts");
    let artifact = faber_emit_ts::node_artifact::build(code).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("node-artifact-test.mjs");
    std::fs::write(&path, artifact).unwrap();
    let out = Command::new("node").arg(&path).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"1.5\n2.5\n");
    assert!(out.stderr.is_empty());
}

#[test]
fn multi_module_colliding_enum_variants_and_type_only_exports_run_under_node() {
    let span = Span::new(0, 1);

    // Producer 1: `traits` with colliding unit + payload variants (`Set`, `Reset`),
    // plus `MyAlias` and `Showable`.
    let mut traits_interner = Interner::new();
    let traits_types = TypeTable::new();
    let string_ty = traits_types.primitive(Primitive::String);
    let traits_hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Enum(HirEnum {
                    name: traits_interner.intern("Action"),
                    type_params: Vec::new(),
                    commune_fields: Vec::new(),
                    variants: vec![
                        HirVariant {
                            def_id: DefId(2),
                            name: traits_interner.intern("Set"),
                            fields: Vec::new(),
                            span,
                        },
                        HirVariant {
                            def_id: DefId(3),
                            name: traits_interner.intern("Reset"),
                            fields: Vec::new(),
                            span,
                        },
                    ],
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(4),
                def_id: DefId(4),
                kind: HirItemKind::Enum(HirEnum {
                    name: traits_interner.intern("StringOp"),
                    type_params: Vec::new(),
                    commune_fields: Vec::new(),
                    variants: vec![
                        HirVariant {
                            def_id: DefId(5),
                            name: traits_interner.intern("Set"),
                            fields: vec![HirVariantField {
                                name: traits_interner.intern("value"),
                                ty: string_ty,
                                span,
                            }],
                            span,
                        },
                        HirVariant {
                            def_id: DefId(6),
                            name: traits_interner.intern("Reset"),
                            fields: Vec::new(),
                            span,
                        },
                    ],
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(7),
                def_id: DefId(7),
                kind: HirItemKind::TypeAlias(HirTypeAlias {
                    name: traits_interner.intern("MyAlias"),
                    type_params: Vec::new(),
                    ty: string_ty,
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(8),
                def_id: DefId(8),
                kind: HirItemKind::Interface(HirInterface {
                    name: traits_interner.intern("Showable"),
                    type_params: Vec::new(),
                    sizes: Vec::new(),
                    methods: Vec::new(),
                }),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let traits_ns = traits_interner.intern("traits");
    let traits_ts = TsCodegen::new_module(&traits_hir, &traits_types, &traits_interner, traits_ns)
        .generate(&traits_hir, &traits_types, &traits_interner)
        .expect("traits module emits")
        .code;

    // Producer 2: `types_only` containing strictly `TypeAlias` + `Interface`.
    let mut types_interner = Interner::new();
    let types_table = TypeTable::new();
    let types_string = types_table.primitive(Primitive::String);
    let types_only_hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::TypeAlias(HirTypeAlias {
                    name: types_interner.intern("AliasOnly"),
                    type_params: Vec::new(),
                    ty: types_string,
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(2),
                kind: HirItemKind::Interface(HirInterface {
                    name: types_interner.intern("IfaceOnly"),
                    type_params: Vec::new(),
                    sizes: Vec::new(),
                    methods: Vec::new(),
                }),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let types_ns = types_interner.intern("types_only");
    let types_only_ts =
        TsCodegen::new_module(&types_only_hir, &types_table, &types_interner, types_ns)
            .generate(&types_only_hir, &types_table, &types_interner)
            .expect("types_only module emits")
            .code;

    // Consumer entry module constructing and matching both `traits.Action.Set`
    // and `traits.StringOp.Set { value = "x" }`, plus using `traits.MyAlias`
    // and `types_only.AliasOnly`.
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let c_string = types.primitive(Primitive::String);
    let c_void = types.primitive(Primitive::Void);

    let c_traits_ns = interner.intern("traits");
    let c_types_only_ns = interner.intern("types_only");
    let c_action = interner.intern("Action");
    let c_string_op = interner.intern("StringOp");
    let c_set = interner.intern("Set");
    let c_reset = interner.intern("Reset");
    let c_value = interner.intern("value");
    let c_my_alias = interner.intern("MyAlias");
    let c_alias_only = interner.intern("AliasOnly");

    let action_def = DefId(101);
    let action_set_def = DefId(102);
    let action_reset_def = DefId(103);
    let string_op_def = DefId(104);
    let string_op_set_def = DefId(105);
    let string_op_reset_def = DefId(106);
    let my_alias_def = DefId(107);
    let alias_only_def = DefId(108);
    let console_def = DefId(300);

    let action_ty = types.intern(Type::Enum(action_def));
    let string_op_ty = types.intern(Type::Enum(string_op_def));
    let my_alias_ty = types.intern(Type::Alias(my_alias_def, c_string));
    let alias_only_ty = types.intern(Type::Alias(alias_only_def, c_string));

    let import_traits = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(1),
        kind: HirItemKind::Import(HirImport {
            path: interner.intern("./traits"),
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: DefId(100),
                name: c_traits_ns,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span,
    };
    let import_types_only = HirItem {
        annotations: Vec::new(),
        id: HirId(2),
        def_id: DefId(2),
        kind: HirItemKind::Import(HirImport {
            path: interner.intern("./types_only"),
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: DefId(109),
                name: c_types_only_ns,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span,
    };
    let import_console = HirItem {
        annotations: Vec::new(),
        id: HirId(3),
        def_id: DefId(3),
        kind: HirItemKind::Import(HirImport {
            path: interner.intern("norma:console"),
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: console_def,
                name: interner.intern("console"),
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span,
    };

    let write_line_sym = interner.intern("write_line");
    let write_line = |id: u32, arg: HirExpression| HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(id + 100),
            kind: HirExpressionKind::MethodCall(
                Box::new(HirExpression {
                    id: HirId(id + 200),
                    kind: HirExpressionKind::Path(console_def),
                    ty: None,
                    span,
                }),
                write_line_sym,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    marker: None,
                    spread: false,
                    span,
                    expr: arg,
                }],
                None,
            ),
            ty: Some(c_void),
            span,
        }),
        span,
    };

    let local_a_def = DefId(201);
    let local_b_def = DefId(202);
    let local_s1_def = DefId(203);
    let local_s2_def = DefId(204);
    let pat_v_def = DefId(205);

    let a_sym = interner.intern("a");
    let stmt_a = local_stmt(
        10,
        local_a_def,
        a_sym,
        Some(action_ty),
        Some(HirExpression {
            id: HirId(11),
            kind: HirExpressionKind::Path(action_set_def),
            ty: Some(action_ty),
            span,
        }),
    );
    let b_sym = interner.intern("b");
    let x_sym = interner.intern("x");
    let stmt_b = local_stmt(
        12,
        local_b_def,
        b_sym,
        Some(string_op_ty),
        Some(HirExpression {
            id: HirId(13),
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: HirId(14),
                    kind: HirExpressionKind::Path(string_op_set_def),
                    ty: None,
                    span,
                }),
                Vec::new(),
                vec![HirCallArg {
                    name: Some(c_value),
                    marker: None,
                    spread: false,
                    span,
                    expr: HirExpression {
                        id: HirId(15),
                        kind: HirExpressionKind::Literal(HirLiteral::String(x_sym)),
                        ty: Some(c_string),
                        span,
                    },
                }],
                None,
            ),
            ty: Some(string_op_ty),
            span,
        }),
    );
    let s1_sym = interner.intern("s1");
    let alias_ok_sym = interner.intern("alias-ok");
    let stmt_s1 = local_stmt(
        16,
        local_s1_def,
        s1_sym,
        Some(my_alias_ty),
        Some(HirExpression {
            id: HirId(17),
            kind: HirExpressionKind::Literal(HirLiteral::String(alias_ok_sym)),
            ty: Some(c_string),
            span,
        }),
    );
    let s2_sym = interner.intern("s2");
    let typeonly_ok_sym = interner.intern("typeonly-ok");
    let stmt_s2 = local_stmt(
        18,
        local_s2_def,
        s2_sym,
        Some(alias_only_ty),
        Some(HirExpression {
            id: HirId(19),
            kind: HirExpressionKind::Literal(HirLiteral::String(typeonly_ok_sym)),
            ty: Some(c_string),
            span,
        }),
    );

    let action_set_sym = interner.intern("action-set");
    let action_reset_sym = interner.intern("action-reset");
    let match_a = HirStatement {
        id: HirId(30),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(31),
            kind: HirExpressionKind::Match {
                scrutinees: vec![HirExpression {
                    id: HirId(32),
                    kind: HirExpressionKind::Path(local_a_def),
                    ty: Some(action_ty),
                    span,
                }],
                arms: vec![
                    HirMatchArm {
                        patterns: vec![HirPattern::Variant(action_set_def, Vec::new())],
                        body: HirExpression {
                            id: HirId(33),
                            kind: HirExpressionKind::Block(HirBlock::simple(
                                vec![write_line(
                                    34,
                                    HirExpression {
                                        id: HirId(35),
                                        kind: HirExpressionKind::Literal(HirLiteral::String(
                                            action_set_sym,
                                        )),
                                        ty: Some(c_string),
                                        span,
                                    },
                                )],
                                None,
                                span,
                            )),
                            ty: Some(c_void),
                            span,
                        },
                        span,
                    },
                    HirMatchArm {
                        patterns: vec![HirPattern::Variant(action_reset_def, Vec::new())],
                        body: HirExpression {
                            id: HirId(36),
                            kind: HirExpressionKind::Block(HirBlock::simple(
                                vec![write_line(
                                    37,
                                    HirExpression {
                                        id: HirId(38),
                                        kind: HirExpressionKind::Literal(HirLiteral::String(
                                            action_reset_sym,
                                        )),
                                        ty: Some(c_string),
                                        span,
                                    },
                                )],
                                None,
                                span,
                            )),
                            ty: Some(c_void),
                            span,
                        },
                        span,
                    },
                ],
                exhaustive: true,
            },
            ty: Some(c_void),
            span,
        }),
        span,
    };

    let pat_v_sym = interner.intern("v");
    let op_reset_sym = interner.intern("op-reset");
    let match_b = HirStatement {
        id: HirId(40),
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(41),
            kind: HirExpressionKind::Match {
                scrutinees: vec![HirExpression {
                    id: HirId(42),
                    kind: HirExpressionKind::Path(local_b_def),
                    ty: Some(string_op_ty),
                    span,
                }],
                arms: vec![
                    HirMatchArm {
                        patterns: vec![HirPattern::Variant(
                            string_op_set_def,
                            vec![HirPattern::Binding(pat_v_def, pat_v_sym)],
                        )],
                        body: HirExpression {
                            id: HirId(43),
                            kind: HirExpressionKind::Block(HirBlock::simple(
                                vec![write_line(
                                    44,
                                    HirExpression {
                                        id: HirId(45),
                                        kind: HirExpressionKind::Path(pat_v_def),
                                        ty: Some(c_string),
                                        span,
                                    },
                                )],
                                None,
                                span,
                            )),
                            ty: Some(c_void),
                            span,
                        },
                        span,
                    },
                    HirMatchArm {
                        patterns: vec![HirPattern::Variant(string_op_reset_def, Vec::new())],
                        body: HirExpression {
                            id: HirId(46),
                            kind: HirExpressionKind::Block(HirBlock::simple(
                                vec![write_line(
                                    47,
                                    HirExpression {
                                        id: HirId(48),
                                        kind: HirExpressionKind::Literal(HirLiteral::String(
                                            op_reset_sym,
                                        )),
                                        ty: Some(c_string),
                                        span,
                                    },
                                )],
                                None,
                                span,
                            )),
                            ty: Some(c_void),
                            span,
                        },
                        span,
                    },
                ],
                exhaustive: true,
            },
            ty: Some(c_void),
            span,
        }),
        span,
    };

    let print_s1 = write_line(
        50,
        HirExpression {
            id: HirId(51),
            kind: HirExpressionKind::Path(local_s1_def),
            ty: Some(my_alias_ty),
            span,
        },
    );
    let print_s2 = write_line(
        60,
        HirExpression {
            id: HirId(61),
            kind: HirExpressionKind::Path(local_s2_def),
            ty: Some(alias_only_ty),
            span,
        },
    );

    let entry_hir = HirModule {
        items: vec![import_traits, import_types_only, import_console],
        entry: Some(HirBlock::simple(
            vec![
                stmt_a, stmt_b, stmt_s1, stmt_s2, match_a, match_b, print_s1, print_s2,
            ],
            None,
            span,
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut consumer = TsCodegen::new(&entry_hir, &types, &interner);
    consumer.register_external_def(action_def, c_action, c_traits_ns);
    consumer.register_external_variant(
        action_def,
        None,
        action_set_def,
        c_set,
        Vec::new(),
        Some(c_traits_ns),
    );
    consumer.register_external_variant(
        action_def,
        None,
        action_reset_def,
        c_reset,
        Vec::new(),
        Some(c_traits_ns),
    );
    consumer.register_external_def(string_op_def, c_string_op, c_traits_ns);
    consumer.register_external_variant(
        string_op_def,
        None,
        string_op_set_def,
        c_set,
        vec![c_value],
        Some(c_traits_ns),
    );
    consumer.register_external_variant(
        string_op_def,
        None,
        string_op_reset_def,
        c_reset,
        Vec::new(),
        Some(c_traits_ns),
    );
    consumer.register_external_def(my_alias_def, c_my_alias, c_traits_ns);
    consumer.register_external_def(alias_only_def, c_alias_only, c_types_only_ns);

    let entry_ts = consumer
        .generate(&entry_hir, &types, &interner)
        .expect("entry module emits")
        .code;

    let mut modules = BTreeMap::new();
    modules.insert("faber:///pkg/traits.ts".to_owned(), traits_ts);
    modules.insert("faber:///pkg/types_only.ts".to_owned(), types_only_ts);
    modules.insert("faber:///pkg/entry.ts".to_owned(), entry_ts);

    let artifact = faber_emit_ts::node_artifact::build_modules("faber:///pkg/entry.ts", &modules)
        .expect("multi-module stripTypeScriptTypes artifact builds");
    let out_dir = tempfile::tempdir().unwrap();
    let out_path = out_dir.path().join("multi-enum-exports.mjs");
    std::fs::write(&out_path, artifact).unwrap();

    let run = Command::new("node").arg(&out_path).output().unwrap();
    assert!(
        run.status.success(),
        "node execution failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "action-set\nx\nalias-ok\ntypeonly-ok\n"
    );
    assert!(run.stderr.is_empty());
}
