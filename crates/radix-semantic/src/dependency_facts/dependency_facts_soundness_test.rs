//! Regression tests covering review soundness findings for dependency facts.

use super::*;
use crate::qualified_identity::{QualifiedDeclKind, QualifiedIdentity, QualifiedIdentityTable};
use crate::{Resolver, Symbol as ResolverSymbol, SymbolKind, TypeTable};
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirId, HirImport,
    HirImportItem, HirItem, HirItemKind, HirLiteral, HirModule, HirNonNullKind,
    HirOptionalChainKind, HirStatement, HirStatementKind, LibraryBinding, LibraryIdentity,
    LibraryItem, LibraryItemKind, LibraryProvider, LibraryRegistry,
};
use radix_lexer::{Interner, Span};
use radix_syntax::{CallablePosture, Visibility};
use std::collections::BTreeMap;

fn span() -> Span {
    Span::new(0, 0)
}

fn expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        span: span(),
        ty: None,
    }
}

fn expr_stmt(id: u32, e: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(e),
        span: span(),
    }
}

fn block(stmts: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock::simple(stmts, tail.map(Box::new), span())
}

fn fn_item(id: u32, def: u32, name: radix_lexer::Symbol, body: Option<HirBlock>) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name,
            type_params: vec![],
            params: vec![],
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body,
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: span(),
    }
}

fn make_module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn analyze(
    hir: &HirModule,
    types: &TypeTable,
    resolver: &Resolver,
    libraries: &LibraryRegistry,
    qualified_identities: &QualifiedIdentityTable,
    interner: &Interner,
) -> DependencyFactTable {
    analyze_dependency_facts(&DependencyAnalysisInput {
        hir,
        types,
        resolver,
        libraries,
        qualified_identities,
        package_import_identities: None,
        interner,
    })
}

fn lib_identity(provider: &str, module_path: &[&str]) -> LibraryIdentity {
    LibraryIdentity {
        provider: LibraryProvider::Builtin(provider.to_owned()),
        module_path: module_path.iter().map(|s| (*s).to_owned()).collect(),
    }
}

#[test]
fn optional_chain_and_non_null_calls_mark_indirect_call() {
    let mut interner = Interner::new();
    let opt_sym = interner.intern("opt_caller");
    let nn_sym = interner.intern("nn_caller");
    let opt_def = DefId(1);
    let nn_def = DefId(2);
    let arg_fn_def = DefId(3);
    let arg_sym = interner.intern("arg_fn");

    let arg = HirCallArg {
        expr: expr(10, HirExpressionKind::Path(arg_fn_def)),
        marker: None,
        name: None,
        spread: false,
        span: span(),
    };

    let opt_body = block(
        vec![expr_stmt(
            1,
            expr(
                2,
                HirExpressionKind::OptionalChain(
                    Box::new(expr(3, HirExpressionKind::Literal(HirLiteral::Int(0)))),
                    HirOptionalChainKind::Call(vec![arg.clone()]),
                ),
            ),
        )],
        None,
    );
    let nn_body = block(
        vec![expr_stmt(
            4,
            expr(
                5,
                HirExpressionKind::NonNull(
                    Box::new(expr(6, HirExpressionKind::Literal(HirLiteral::Int(0)))),
                    HirNonNullKind::Call(vec![arg]),
                ),
            ),
        )],
        None,
    );

    let hir = make_module(vec![
        fn_item(1, opt_def.0, opt_sym, Some(opt_body)),
        fn_item(2, nn_def.0, nn_sym, Some(nn_body)),
        fn_item(3, arg_fn_def.0, arg_sym, None),
    ]);
    let table = analyze(
        &hir,
        &TypeTable::new(),
        &Resolver::new(),
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );

    for def in [opt_def, nn_def] {
        let owner = DependencyOwner::Function(def);
        let row = table.get(&owner).expect("owner row");
        assert!(!table.is_verified_empty(&owner));
        match &row.status {
            EvidenceStatus::Incomplete(reasons) => {
                assert!(reasons.contains(&IncompleteEvidenceReason::IndirectCall));
            }
            EvidenceStatus::Complete => assert_eq!(format!("{:?}", row.status), "Incomplete"),
        }
        assert!(
            row.edges_of_kind(DependencyEdgeKind::ValueRef)
                .any(|(e, _)| e.target.local_def == Some(arg_fn_def))
        );
    }
}

#[test]
fn unused_imports_tracks_selective_const_reexport_and_distinct_aliases() {
    let mut interner = Interner::new();
    let mod_path = interner.intern("norma:math");
    let sel_path = interner.intern("norma:consts");
    let alias_a_sym = interner.intern("math_a");
    let alias_b_sym = interner.intern("math_b");
    let reexp_path = interner.intern("norma:hub");
    let hub_sym = interner.intern("hub");
    let reexp_member_sym = interner.intern("forwarded");
    let alpha_sym = interner.intern("alpha");
    let pi_sym = interner.intern("PI");
    let f_sym = interner.intern("user_fn");

    let ns_a = DefId(10);
    let ns_b = DefId(11);
    let ns_hub = DefId(12);
    let sel_const = DefId(13);
    let f_def = DefId(20);

    let mut libraries = LibraryRegistry::default();
    for (def, path) in [
        (ns_a, &["math"][..]),
        (ns_b, &["math"][..]),
        (ns_hub, &["hub"][..]),
    ] {
        libraries.bindings.insert(
            def,
            LibraryBinding {
                local_def_id: def,
                identity: lib_identity("norma", path),
                rust_runtime_module: None,
                rust_runtime_methods: BTreeMap::new(),
            },
        );
    }
    libraries.items.insert(
        sel_const,
        LibraryItem {
            def_id: sel_const,
            identity: lib_identity("norma", &["consts"]),
            exported_name: "PI".to_owned(),
            kind: LibraryItemKind::Const,
            is_failable: false,
            is_async: false,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
    libraries.reexports.insert(
        (ns_hub, "forwarded".to_owned()),
        "norma:target/mod".to_owned(),
    );

    let mut qualified = QualifiedIdentityTable::new();
    qualified.insert(
        sel_const,
        QualifiedIdentity::from_library_identity(
            &lib_identity("norma", &["consts"]),
            "PI",
            QualifiedDeclKind::Const,
        ),
    );

    let import_item = |id: u32, path, def_id, name, alias, selective| HirItem {
        id: HirId(id),
        def_id: DefId(id),
        annotations: vec![],
        kind: HirItemKind::Import(HirImport {
            path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id,
                name,
                alias,
            }],
            selective,
            target: None,
        }),
        span: span(),
    };

    // user_fn uses math_a.alpha, hub.forwarded (re-export only), and PI (selective const).
    // math_b (same module as math_a!) is never used.
    let body = block(
        vec![
            expr_stmt(
                100,
                expr(
                    101,
                    HirExpressionKind::Field(
                        Box::new(expr(102, HirExpressionKind::Path(ns_a))),
                        alpha_sym,
                    ),
                ),
            ),
            expr_stmt(
                103,
                expr(
                    104,
                    HirExpressionKind::Field(
                        Box::new(expr(105, HirExpressionKind::Path(ns_hub))),
                        reexp_member_sym,
                    ),
                ),
            ),
            expr_stmt(106, expr(107, HirExpressionKind::Path(sel_const))),
        ],
        None,
    );

    let hir = make_module(vec![
        import_item(1, mod_path, ns_a, alias_a_sym, Some(alias_a_sym), false),
        import_item(2, mod_path, ns_b, alias_b_sym, Some(alias_b_sym), false),
        import_item(3, reexp_path, ns_hub, hub_sym, Some(hub_sym), false),
        import_item(4, sel_path, sel_const, pi_sym, None, true),
        fn_item(5, f_def.0, f_sym, Some(body)),
    ]);

    let table = analyze(
        &hir,
        &TypeTable::new(),
        &Resolver::new(),
        &libraries,
        &qualified,
        &interner,
    );

    let row = table
        .get(&DependencyOwner::Function(f_def))
        .expect("fn row");
    // Selective imported constant emits BOTH ConstantRef and ImportedMemberUse.
    assert!(
        row.edges_of_kind(DependencyEdgeKind::ConstantRef)
            .any(|(e, _)| e.target.local_def == Some(sel_const))
    );
    assert!(
        row.edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
            .any(|(e, _)| e.target.local_def == Some(sel_const))
    );

    let unused = table.unused_imports();
    let unused_defs: Vec<_> = unused.iter().filter_map(|d| d.local_def).collect();
    // Only math_b is unused; math_a, hub (used solely via re-export), and PI are all used.
    assert_eq!(unused_defs, vec![ns_b]);
}

#[test]
fn local_callable_binding_call_marks_indirect_call() {
    let mut interner = Interner::new();
    let local_caller_sym = interner.intern("local_caller");
    let param_caller_sym = interner.intern("param_caller");
    let local_sym = interner.intern("cb_local");
    let param_sym = interner.intern("cb_param");
    let local_caller_def = DefId(1);
    let param_caller_def = DefId(2);

    let mut resolver = Resolver::new();
    let reg_local = resolver.register_unbound_symbol(ResolverSymbol {
        def_id: DefId(10),
        name: local_sym,
        kind: SymbolKind::Local,
        ty: None,
        mutable: false,
        span: span(),
    });
    let reg_param = resolver.register_unbound_symbol(ResolverSymbol {
        def_id: DefId(11),
        name: param_sym,
        kind: SymbolKind::Param,
        ty: None,
        mutable: false,
        span: span(),
    });

    let local_body = block(
        vec![expr_stmt(
            10,
            expr(
                11,
                HirExpressionKind::Call(
                    Box::new(expr(12, HirExpressionKind::Path(reg_local))),
                    vec![],
                    vec![],
                    None,
                ),
            ),
        )],
        None,
    );
    let param_body = block(
        vec![expr_stmt(
            13,
            expr(
                14,
                HirExpressionKind::Call(
                    Box::new(expr(15, HirExpressionKind::Path(reg_param))),
                    vec![],
                    vec![],
                    None,
                ),
            ),
        )],
        None,
    );

    let hir = make_module(vec![
        fn_item(1, local_caller_def.0, local_caller_sym, Some(local_body)),
        fn_item(2, param_caller_def.0, param_caller_sym, Some(param_body)),
    ]);
    let table = analyze(
        &hir,
        &TypeTable::new(),
        &resolver,
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );
    for def in [local_caller_def, param_caller_def] {
        let owner = DependencyOwner::Function(def);
        let row = table.get(&owner).expect("caller row");
        assert!(!table.is_verified_empty(&owner));
        match &row.status {
            EvidenceStatus::Incomplete(reasons) => {
                assert!(reasons.contains(&IncompleteEvidenceReason::IndirectCall));
            }
            EvidenceStatus::Complete => assert_eq!(format!("{:?}", row.status), "Incomplete"),
        }
    }
}

#[test]
fn aliased_namespace_member_edges_keep_distinct_local_bindings() {
    let mut interner = Interner::new();
    let mod_path = interner.intern("norma:math");
    let alias_a_sym = interner.intern("alias_a");
    let alias_b_sym = interner.intern("alias_b");
    let foo_sym = interner.intern("foo");
    let bar_sym = interner.intern("bar");
    let f_sym = interner.intern("caller");

    let ns_a = DefId(10);
    let ns_b = DefId(11);
    let f_def = DefId(20);

    let mut libraries = LibraryRegistry::default();
    for def in [ns_a, ns_b] {
        libraries.bindings.insert(
            def,
            LibraryBinding {
                local_def_id: def,
                identity: lib_identity("norma", &["math"]),
                rust_runtime_module: None,
                rust_runtime_methods: BTreeMap::new(),
            },
        );
    }

    let import_ns = |id: u32, def_id, alias| HirItem {
        id: HirId(id),
        def_id: DefId(id),
        annotations: vec![],
        kind: HirItemKind::Import(HirImport {
            path: mod_path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id,
                name: alias,
                alias: Some(alias),
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    };

    let body = block(
        vec![
            expr_stmt(
                100,
                expr(
                    101,
                    HirExpressionKind::MethodCall(
                        Box::new(expr(102, HirExpressionKind::Path(ns_a))),
                        foo_sym,
                        vec![],
                        vec![],
                        None,
                    ),
                ),
            ),
            expr_stmt(
                103,
                expr(
                    104,
                    HirExpressionKind::MethodCall(
                        Box::new(expr(105, HirExpressionKind::Path(ns_b))),
                        bar_sym,
                        vec![],
                        vec![],
                        None,
                    ),
                ),
            ),
            expr_stmt(
                106,
                expr(
                    107,
                    HirExpressionKind::MethodCall(
                        Box::new(expr(108, HirExpressionKind::Path(ns_b))),
                        foo_sym,
                        vec![],
                        vec![],
                        None,
                    ),
                ),
            ),
        ],
        None,
    );

    let hir = make_module(vec![
        import_ns(1, ns_a, alias_a_sym),
        import_ns(2, ns_b, alias_b_sym),
        fn_item(3, f_def.0, f_sym, Some(body)),
    ]);
    let table = analyze(
        &hir,
        &TypeTable::new(),
        &Resolver::new(),
        &libraries,
        &QualifiedIdentityTable::new(),
        &interner,
    );
    let row = table.get(&DependencyOwner::Function(f_def)).expect("row");
    let calls: Vec<_> = row
        .edges_of_kind(DependencyEdgeKind::DirectCall)
        .map(|(edge, _)| {
            (
                edge.target.member_name.as_deref(),
                edge.target.namespace_binding,
            )
        })
        .collect();
    assert_eq!(
        calls,
        vec![
            (Some("bar"), Some(ns_b)),
            (Some("foo"), Some(ns_a)),
            (Some("foo"), Some(ns_b)),
        ]
    );
}

#[test]
fn conversion_assign_records_registered_route_and_marks_untyped_incomplete() {
    let mut interner = Interner::new();
    let typed_sym = interner.intern("typed_assign");
    let recovered_sym = interner.intern("recovered_assign");
    let untyped_sym = interner.intern("untyped_assign");
    let conv_sym = interner.intern("convert_fn");
    let src_sym = interner.intern("src_call");
    let dst_sym = interner.intern("dst");

    let typed_def = DefId(1);
    let recovered_def = DefId(2);
    let untyped_def = DefId(3);
    let conv_def = DefId(4);
    let src_def = DefId(5);
    let dst_def = DefId(6);

    let src_ty = crate::TypeId(1);
    let dst_ty = crate::TypeId(2);
    let mut resolver = Resolver::new();
    assert!(
        resolver
            .register_user_conversion(crate::ConversionPair::new(src_ty, dst_ty), conv_def, span())
            .is_ok()
    );

    let typed_expr = |id: u32, kind, ty| HirExpression {
        id: HirId(id),
        kind,
        span: span(),
        ty,
    };

    let make_assign = |id: u32, src_t: Option<crate::TypeId>, dst_t: Option<crate::TypeId>, rec| {
        typed_expr(
            id,
            HirExpressionKind::ConversionAssign {
                target: Box::new(typed_expr(id + 1, HirExpressionKind::Path(dst_def), dst_t)),
                source: Box::new(typed_expr(
                    id + 2,
                    HirExpressionKind::Call(
                        Box::new(expr(id + 3, HirExpressionKind::Path(src_def))),
                        vec![],
                        vec![],
                        None,
                    ),
                    src_t,
                )),
                recovery: rec,
                params: vec![],
            },
            dst_t,
        )
    };

    let hir = make_module(vec![
        fn_item(
            1,
            typed_def.0,
            typed_sym,
            Some(block(
                vec![expr_stmt(
                    10,
                    make_assign(11, Some(src_ty), Some(dst_ty), None),
                )],
                None,
            )),
        ),
        fn_item(
            2,
            recovered_def.0,
            recovered_sym,
            Some(block(
                vec![expr_stmt(
                    20,
                    make_assign(
                        21,
                        Some(src_ty),
                        Some(dst_ty),
                        Some(Box::new(expr(
                            25,
                            HirExpressionKind::Literal(HirLiteral::Int(0)),
                        ))),
                    ),
                )],
                None,
            )),
        ),
        fn_item(
            3,
            untyped_def.0,
            untyped_sym,
            Some(block(
                vec![expr_stmt(30, make_assign(31, None, None, None))],
                None,
            )),
        ),
        fn_item(4, conv_def.0, conv_sym, None),
        fn_item(5, src_def.0, src_sym, None),
        fn_item(6, dst_def.0, dst_sym, None),
    ]);

    let table = analyze(
        &hir,
        &TypeTable::new(),
        &resolver,
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );

    let typed_row = table
        .get(&DependencyOwner::Function(typed_def))
        .expect("typed row");
    assert!(typed_row.is_complete());
    let (_, conv_prov) = typed_row
        .edges_of_kind(DependencyEdgeKind::ConversionCall)
        .find(|(e, _)| e.target.local_def == Some(conv_def))
        .expect("conversion call edge");
    assert!(conv_prov.outside_handled_region);
    assert!(!conv_prov.inside_handled_region);

    let rec_row = table
        .get(&DependencyOwner::Function(recovered_def))
        .expect("recovered row");
    assert!(rec_row.is_complete());
    let (_, rec_conv_prov) = rec_row
        .edges_of_kind(DependencyEdgeKind::ConversionCall)
        .find(|(e, _)| e.target.local_def == Some(conv_def))
        .expect("recovered conversion call edge");
    assert!(rec_conv_prov.inside_handled_region);
    assert!(!rec_conv_prov.outside_handled_region);
    let (_, src_prov) = rec_row
        .edges_of_kind(DependencyEdgeKind::DirectCall)
        .find(|(e, _)| e.target.local_def == Some(src_def))
        .expect("source call edge");
    assert!(src_prov.outside_handled_region);
    assert!(!src_prov.inside_handled_region);

    let untyped_row = table
        .get(&DependencyOwner::Function(untyped_def))
        .expect("untyped row");
    match &untyped_row.status {
        EvidenceStatus::Incomplete(reasons) => {
            assert!(reasons.contains(&IncompleteEvidenceReason::SkippedForm(
                "conversion_assign_route".to_owned(),
            )));
        }
        EvidenceStatus::Complete => assert_eq!(format!("{:?}", untyped_row.status), "Incomplete"),
    }
}

#[test]
fn unused_imports_distinguishes_two_selective_aliases_of_same_symbol() {
    let mut interner = Interner::new();
    let sel_path = interner.intern("norma:math");
    let orig_sym = interner.intern("sin");
    let used_alias_sym = interner.intern("sin_used");
    let unused_alias_sym = interner.intern("sin_unused");
    let f_sym = interner.intern("caller");

    let used_def = DefId(10);
    let unused_def = DefId(11);
    let f_def = DefId(20);

    let mut libraries = LibraryRegistry::default();
    let mut qualified = QualifiedIdentityTable::new();
    let identity = lib_identity("norma", &["math"]);
    for def in [used_def, unused_def] {
        libraries.items.insert(
            def,
            LibraryItem {
                def_id: def,
                identity: identity.clone(),
                exported_name: "sin".to_owned(),
                kind: LibraryItemKind::Function,
                is_failable: false,
                is_async: false,
                rust_runtime_type: None,
                elide_rust_decl: false,
            },
        );
        qualified.insert(
            def,
            QualifiedIdentity::from_library_identity(&identity, "sin", QualifiedDeclKind::Function),
        );
    }

    let import_decl = HirItem {
        id: HirId(1),
        def_id: DefId(1),
        annotations: vec![],
        kind: HirItemKind::Import(HirImport {
            path: sel_path,
            visibility: Visibility::Private,
            items: vec![
                HirImportItem {
                    def_id: used_def,
                    name: orig_sym,
                    alias: Some(used_alias_sym),
                },
                HirImportItem {
                    def_id: unused_def,
                    name: orig_sym,
                    alias: Some(unused_alias_sym),
                },
            ],
            selective: true,
            target: None,
        }),
        span: span(),
    };

    let body = block(
        vec![expr_stmt(
            10,
            expr(
                11,
                HirExpressionKind::Call(
                    Box::new(expr(12, HirExpressionKind::Path(used_def))),
                    vec![],
                    vec![],
                    None,
                ),
            ),
        )],
        None,
    );

    let hir = make_module(vec![import_decl, fn_item(2, f_def.0, f_sym, Some(body))]);
    let table = analyze(
        &hir,
        &TypeTable::new(),
        &Resolver::new(),
        &libraries,
        &qualified,
        &interner,
    );

    let unused_defs: Vec<_> = table
        .unused_imports()
        .into_iter()
        .filter_map(|d| d.local_def)
        .collect();
    assert_eq!(unused_defs, vec![unused_def]);
}
