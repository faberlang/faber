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
