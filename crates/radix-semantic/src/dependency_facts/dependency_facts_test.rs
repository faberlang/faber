//! Tests for owner-indexed direct dependency facts.

use super::*;
use crate::qualified_identity::{QualifiedDeclKind, QualifiedIdentity, QualifiedIdentityTable};
use crate::{Resolver, TypeTable};
use radix_hir::{
    DefId, HirBlock, HirCatch, HirConst, HirConversionRoute, HirConversionTarget, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirImport, HirImportItem, HirItem, HirItemKind,
    HirLiteral, HirMethod, HirModule, HirReceiver, HirStatement, HirStatementKind, HirStatic,
    HirStruct, LibraryBinding, LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider,
    LibraryRegistry,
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

fn block(_id: u32, stmts: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock::simple(stmts, tail.map(Box::new), span())
}

fn empty_func(name: radix_lexer::Symbol, body: Option<HirBlock>) -> HirFunction {
    HirFunction {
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
    }
}

fn make_module(items: Vec<HirItem>, entry: Option<HirBlock>) -> HirModule {
    HirModule {
        items,
        entry,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn fn_item(id: u32, def: u32, name: radix_lexer::Symbol, body: Option<HirBlock>) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(empty_func(name, body))),
        span: span(),
    }
}

fn const_item(
    id: u32,
    def: u32,
    name: radix_lexer::Symbol,
    value: HirExpression,
    authored: Option<HirExpression>,
) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![],
        kind: HirItemKind::Constant(HirConst {
            name,
            ty: None,
            value,
            mutable: false,
            is_await: false,
            statica: Some(HirStatic {
                authored: authored.map(Box::new),
                size_decl: false,
            }),
        }),
        span: span(),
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

fn pkg_identity(package: &str, module_path: &[&str]) -> LibraryIdentity {
    LibraryIdentity {
        provider: LibraryProvider::Package(package.to_owned()),
        module_path: module_path.iter().map(|s| (*s).to_owned()).collect(),
    }
}

fn sample_catch(binding_name: radix_lexer::Symbol, body: HirBlock) -> Box<HirCatch> {
    Box::new(HirCatch {
        binding_def_id: DefId(900),
        binding_name,
        binding_ty: None,
        body,
        span: span(),
    })
}

#[test]
fn disjoint_import_members_unused_imports_alias_reexport_and_entry_const() {
    let mut interner = Interner::new();
    let lib_path = interner.intern("norma:math");
    let lib_sym = interner.intern("math");
    let unused_path = interner.intern("norma:unused");
    let unused_sym = interner.intern("unused");
    let sel_path = interner.intern("norma:sel");
    let orig_sym = interner.intern("orig");
    let alias_sym = interner.intern("aliased_fn");
    let alpha_sym = interner.intern("alpha");
    let beta_sym = interner.intern("beta");
    let reexp_sym = interner.intern("reexp");
    let f1_sym = interner.intern("f1");
    let f2_sym = interner.intern("f2");
    let c_sym = interner.intern("ENTRY_CONST");
    let seed_sym = interner.intern("SEED_CONST");

    let ns_def = DefId(10);
    let unused_ns_def = DefId(11);
    let sel_def = DefId(12);
    let f1_def = DefId(20);
    let f2_def = DefId(21);
    let const_def = DefId(30);
    let seed_def = DefId(31);

    let mut libraries = LibraryRegistry::default();
    libraries.bindings.insert(
        ns_def,
        LibraryBinding {
            local_def_id: ns_def,
            identity: lib_identity("norma", &["math"]),
            rust_runtime_module: None,
            rust_runtime_methods: BTreeMap::new(),
        },
    );
    libraries.bindings.insert(
        unused_ns_def,
        LibraryBinding {
            local_def_id: unused_ns_def,
            identity: lib_identity("norma", &["unused"]),
            rust_runtime_module: None,
            rust_runtime_methods: BTreeMap::new(),
        },
    );
    libraries.items.insert(
        sel_def,
        LibraryItem {
            def_id: sel_def,
            identity: lib_identity("norma", &["sel"]),
            exported_name: "orig".to_owned(),
            kind: LibraryItemKind::Function,
            is_failable: false,
            is_async: false,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
    libraries.reexports.insert(
        (ns_def, "reexp".to_owned()),
        "norma:core/reexp_mod".to_owned(),
    );
    libraries.reexports.insert(
        (ns_def, "unused_reexp".to_owned()),
        "norma:core/unused_reexp_mod".to_owned(),
    );

    let mut qualified = QualifiedIdentityTable::new();
    qualified.insert(
        sel_def,
        QualifiedIdentity::from_library_identity(
            &lib_identity("norma", &["sel"]),
            "orig",
            QualifiedDeclKind::Function,
        ),
    );

    let imports = vec![
        HirItem {
            id: HirId(1),
            def_id: DefId(1),
            annotations: vec![],
            kind: HirItemKind::Import(HirImport {
                path: lib_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: ns_def,
                    name: lib_sym,
                    alias: Some(lib_sym),
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        },
        HirItem {
            id: HirId(2),
            def_id: DefId(2),
            annotations: vec![],
            kind: HirItemKind::Import(HirImport {
                path: unused_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: unused_ns_def,
                    name: unused_sym,
                    alias: Some(unused_sym),
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        },
        HirItem {
            id: HirId(3),
            def_id: DefId(3),
            annotations: vec![],
            kind: HirItemKind::Import(HirImport {
                path: sel_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: sel_def,
                    name: orig_sym,
                    alias: Some(alias_sym),
                }],
                selective: true,
                target: None,
            }),
            span: span(),
        },
    ];

    // f1 uses math.alpha() and the aliased selective import aliased_fn()
    let f1_body = block(
        100,
        vec![
            expr_stmt(
                101,
                expr(
                    102,
                    HirExpressionKind::MethodCall(
                        Box::new(expr(103, HirExpressionKind::Path(ns_def))),
                        alpha_sym,
                        vec![],
                        vec![],
                        None,
                    ),
                ),
            ),
            expr_stmt(
                104,
                expr(
                    105,
                    HirExpressionKind::Call(
                        Box::new(expr(106, HirExpressionKind::Path(sel_def))),
                        vec![],
                        vec![],
                        None,
                    ),
                ),
            ),
        ],
        None,
    );

    // f2 uses math.beta() and the re-exported member math.reexp()
    let f2_body = block(
        200,
        vec![
            expr_stmt(
                201,
                expr(
                    202,
                    HirExpressionKind::MethodCall(
                        Box::new(expr(203, HirExpressionKind::Path(ns_def))),
                        beta_sym,
                        vec![],
                        vec![],
                        None,
                    ),
                ),
            ),
            expr_stmt(
                204,
                expr(
                    205,
                    HirExpressionKind::Field(
                        Box::new(expr(206, HirExpressionKind::Path(ns_def))),
                        reexp_sym,
                    ),
                ),
            ),
        ],
        None,
    );

    // Constant initialized from SEED_CONST (authored expression kept after folding).
    let seed_const = const_item(
        300,
        seed_def.0,
        seed_sym,
        expr(301, HirExpressionKind::Literal(HirLiteral::Int(7))),
        None,
    );
    let entry_const = const_item(
        302,
        const_def.0,
        c_sym,
        expr(303, HirExpressionKind::Literal(HirLiteral::Int(8))),
        Some(expr(304, HirExpressionKind::Path(seed_def))),
    );

    // Entry alone references ENTRY_CONST.
    let entry = block(
        400,
        vec![expr_stmt(
            401,
            expr(402, HirExpressionKind::Path(const_def)),
        )],
        None,
    );

    let mut items = imports;
    items.push(seed_const);
    items.push(entry_const);
    items.push(fn_item(10, f1_def.0, f1_sym, Some(f1_body)));
    items.push(fn_item(11, f2_def.0, f2_sym, Some(f2_body)));

    let hir = make_module(items, Some(entry));
    let types = TypeTable::new();
    let resolver = Resolver::new();
    let table = analyze(&hir, &types, &resolver, &libraries, &qualified, &interner);

    let f1_row = table
        .get(&DependencyOwner::Function(f1_def))
        .expect("f1 row");
    let f2_row = table
        .get(&DependencyOwner::Function(f2_def))
        .expect("f2 row");
    let entry_row = table.get(&DependencyOwner::Entry).expect("entry row");
    let const_row = table
        .get(&DependencyOwner::Constant(const_def))
        .expect("const row");

    let f1_members: Vec<_> = f1_row
        .edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
        .filter_map(|(edge, _)| edge.target.member_name.as_deref())
        .collect();
    let f2_members: Vec<_> = f2_row
        .edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
        .filter_map(|(edge, _)| edge.target.member_name.as_deref())
        .collect();
    assert_eq!(f1_members, vec!["alpha", "orig"]);
    assert_eq!(f2_members, vec!["beta", "reexp"]);

    // Verify re-export edge carries the re-exported target module key.
    assert!(f2_row.iter_edges().any(|(edge, _)| {
        edge.target.member_name.as_deref() == Some("reexp")
            && edge.target.module
                == DependencyModuleKey::Specifier("norma:core/reexp_mod".to_owned())
    }));

    // Verify alias declaration keeps exported name and local alias separate.
    let sel_decl = table
        .imports()
        .find(|d| d.binding_kind == ImportBindingKind::Selective)
        .expect("selective import");
    assert_eq!(sel_decl.exported_name, "orig");
    assert_eq!(sel_decl.local_alias.as_deref(), Some("aliased_fn"));
    assert_eq!(sel_decl.local_def, Some(sel_def));

    // Unused imports and unused re-export stay declarations and never become owner uses.
    let unused = table.unused_imports();
    assert!(unused.iter().any(|d| d.exported_name == "unused"));
    assert!(unused.iter().any(|d| {
        d.binding_kind == ImportBindingKind::Reexport && d.exported_name == "unused_reexp"
    }));
    assert!(!unused.iter().any(|d| d.exported_name == "orig"));
    assert!(!unused.iter().any(|d| d.exported_name == "reexp"));

    // Constant used only by entry never migrates into f1 or f2.
    assert!(
        entry_row
            .edges_of_kind(DependencyEdgeKind::ConstantRef)
            .any(|(e, _)| e.target.local_def == Some(const_def)
                && e.phase == DependencyPhase::Runtime)
    );
    assert!(
        f1_row
            .edges_of_kind(DependencyEdgeKind::ConstantRef)
            .next()
            .is_none()
    );
    assert!(
        f2_row
            .edges_of_kind(DependencyEdgeKind::ConstantRef)
            .next()
            .is_none()
    );

    // Constant initializer retains pre-fold authored dependency at CompileTime phase.
    assert!(
        const_row
            .edges_of_kind(DependencyEdgeKind::ConstantRef)
            .any(|(e, _)| e.target.local_def == Some(seed_def)
                && e.phase == DependencyPhase::CompileTime)
    );
}

#[test]
fn handled_region_calls_recorded_even_when_suppressed_from_function_facts() {
    let mut interner = Interner::new();
    let caller_sym = interner.intern("caller");
    let c_handled = interner.intern("in_handled");
    let c_trap = interner.intern("in_trap");
    let c_default = interner.intern("in_default");
    let c_if_catch = interner.intern("in_if_catch");
    let c_conv = interner.intern("in_conv");
    let c_route = interner.intern("conv_fn");

    let caller_def = DefId(1);
    let handled_def = DefId(2);
    let trap_def = DefId(3);
    let default_def = DefId(4);
    let if_catch_def = DefId(5);
    let conv_def = DefId(6);
    let conv_route_def = DefId(7);

    let call = |id: u32, target: DefId| {
        expr(
            id,
            HirExpressionKind::Call(
                Box::new(expr(id + 1, HirExpressionKind::Path(target))),
                vec![],
                vec![],
                None,
            ),
        )
    };

    let body = block(
        10,
        vec![
            // fac/cape (Handled)
            expr_stmt(
                20,
                expr(
                    21,
                    HirExpressionKind::Handled {
                        body: block(22, vec![expr_stmt(23, call(24, handled_def))], None),
                        catch: sample_catch(caller_sym, block(27, vec![], None)),
                    },
                ),
            ),
            // capta (Trap)
            expr_stmt(
                30,
                expr(
                    31,
                    HirExpressionKind::Trap(Box::new(block(
                        32,
                        vec![expr_stmt(33, call(34, trap_def))],
                        None,
                    ))),
                ),
            ),
            // call ⊥ default (CallDefault)
            expr_stmt(
                40,
                expr(
                    41,
                    HirExpressionKind::CallDefault {
                        body: Box::new(block(42, vec![expr_stmt(43, call(44, default_def))], None)),
                        default: Box::new(expr(46, HirExpressionKind::Literal(HirLiteral::Int(0)))),
                        err_ty: None,
                    },
                ),
            ),
            // if ... catch
            expr_stmt(
                50,
                expr(
                    51,
                    HirExpressionKind::If {
                        cond: Box::new(expr(
                            52,
                            HirExpressionKind::Literal(HirLiteral::Bool(true)),
                        )),
                        then_block: block(53, vec![expr_stmt(54, call(55, if_catch_def))], None),
                        then_catch: Some(sample_catch(caller_sym, block(58, vec![], None))),
                        else_block: None,
                    },
                ),
            ),
            // conversion with recovery
            expr_stmt(
                60,
                expr(
                    61,
                    HirExpressionKind::Conversion {
                        source: Box::new(call(62, conv_def)),
                        target: HirConversionTarget::Type(crate::TypeId(0)),
                        params: vec![],
                        recovery: Some(Box::new(expr(
                            65,
                            HirExpressionKind::Literal(HirLiteral::Int(0)),
                        ))),
                        route: Some(HirConversionRoute::Function {
                            def_id: conv_route_def,
                            failable: false,
                        }),
                        implicit: None,
                    },
                ),
            ),
            // Second call to handled_def outside any handled region -> merges provenance.
            expr_stmt(70, call(71, handled_def)),
        ],
        None,
    );

    let hir = make_module(
        vec![
            fn_item(1, caller_def.0, caller_sym, Some(body)),
            fn_item(2, handled_def.0, c_handled, None),
            fn_item(3, trap_def.0, c_trap, None),
            fn_item(4, default_def.0, c_default, None),
            fn_item(5, if_catch_def.0, c_if_catch, None),
            fn_item(6, conv_def.0, c_conv, None),
            fn_item(7, conv_route_def.0, c_route, None),
        ],
        None,
    );

    let types = TypeTable::new();
    let resolver = Resolver::new();
    let libraries = LibraryRegistry::default();
    let qualified = QualifiedIdentityTable::new();

    // Existing FunctionFactTable keeps unsuppressed calls (including conversion
    // source expressions, whose own failure runs before conversion recovery)
    // and suppresses Trap/CallDefault/If-then-catch bodies.
    let fn_facts = crate::function_facts::analyze_function_facts(&hir, &types);
    let caller_fact = fn_facts.get(caller_def).expect("caller fact");
    assert!(caller_fact.call_edges.contains(&handled_def));
    assert!(!caller_fact.call_edges.contains(&trap_def));
    assert!(!caller_fact.call_edges.contains(&default_def));
    assert!(!caller_fact.call_edges.contains(&if_catch_def));
    assert!(caller_fact.call_edges.contains(&conv_def));

    // DependencyFactTable records ALL handled-region calls with provenance.
    let dep_table = analyze(&hir, &types, &resolver, &libraries, &qualified, &interner);
    let row = dep_table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller dep row");

    let prov_of = |def: DefId, kind: DependencyEdgeKind| {
        row.edges_of_kind(kind)
            .find(|(edge, _)| edge.target.local_def == Some(def))
            .map(|(_, prov)| prov)
            .expect("expected edge")
    };

    // Called both inside and outside -> single deduplicated edge with both flags.
    let handled_matches: Vec<_> = row
        .edges_of_kind(DependencyEdgeKind::DirectCall)
        .filter(|(edge, _)| edge.target.local_def == Some(handled_def))
        .collect();
    assert_eq!(handled_matches.len(), 1);
    assert!(handled_matches[0].1.inside_handled_region);
    assert!(handled_matches[0].1.outside_handled_region);

    for def in [trap_def, default_def, if_catch_def] {
        let prov = prov_of(def, DependencyEdgeKind::DirectCall);
        assert!(prov.inside_handled_region);
        assert!(!prov.outside_handled_region);
    }

    // Conversion source runs BEFORE conversion recovery, so it stays outside;
    // the conversion route function itself IS caught by recovery.
    let conv_source_prov = prov_of(conv_def, DependencyEdgeKind::DirectCall);
    assert!(conv_source_prov.outside_handled_region);
    assert!(!conv_source_prov.inside_handled_region);

    let conv_prov = prov_of(conv_route_def, DependencyEdgeKind::ConversionCall);
    assert!(conv_prov.inside_handled_region);
    assert!(!conv_prov.outside_handled_region);
}

#[test]
fn missing_vs_verified_empty_incomplete_dedup_determinism_and_colliding_def_ids() {
    let mut interner = Interner::new();
    let empty_sym = interner.intern("empty_fn");
    let dup_sym = interner.intern("dup_fn");
    let target_sym = interner.intern("target_fn");
    let method_sym = interner.intern("m");
    let struct_sym = interner.intern("S");
    let incomplete_sym = interner.intern("incomplete_fn");
    let c_sym = interner.intern("C");

    let empty_def = DefId(1);
    let dup_def = DefId(2);
    let target_def = DefId(3);
    let struct_def = DefId(4);
    let method_def = DefId(5);
    let incomplete_def = DefId(6);
    let const_def = DefId(7);

    let items = vec![
        fn_item(1, empty_def.0, empty_sym, Some(block(10, vec![], None))),
        fn_item(
            2,
            dup_def.0,
            dup_sym,
            Some(block(
                20,
                vec![
                    expr_stmt(21, expr(22, HirExpressionKind::Path(target_def))),
                    expr_stmt(23, expr(24, HirExpressionKind::Path(target_def))),
                ],
                None,
            )),
        ),
        fn_item(3, target_def.0, target_sym, None),
        HirItem {
            id: HirId(4),
            def_id: struct_def,
            annotations: vec![],
            kind: HirItemKind::Struct(HirStruct {
                name: struct_sym,
                type_params: vec![],
                fields: vec![],
                methods: vec![HirMethod {
                    def_id: method_def,
                    func: empty_func(method_sym, Some(block(30, vec![], None))),
                    annotations: vec![],
                    receiver: HirReceiver::None,
                    span: span(),
                }],
                implements: vec![],
            }),
            span: span(),
        },
        fn_item(
            5,
            incomplete_def.0,
            incomplete_sym,
            Some(block(
                40,
                vec![
                    expr_stmt(
                        41,
                        expr(
                            42,
                            HirExpressionKind::Call(
                                Box::new(expr(43, HirExpressionKind::Literal(HirLiteral::Int(1)))),
                                vec![],
                                vec![],
                                None,
                            ),
                        ),
                    ),
                    expr_stmt(
                        44,
                        expr(
                            45,
                            HirExpressionKind::MethodCall(
                                Box::new(expr(46, HirExpressionKind::Path(target_def))),
                                method_sym,
                                vec![],
                                vec![],
                                None,
                            ),
                        ),
                    ),
                ],
                None,
            )),
        ),
        const_item(
            6,
            const_def.0,
            c_sym,
            expr(50, HirExpressionKind::Literal(HirLiteral::Int(42))),
            None,
        ),
    ];

    let types = TypeTable::new();
    let resolver = Resolver::new();
    let libraries = LibraryRegistry::default();
    let qualified = QualifiedIdentityTable::new();

    let forward = analyze(
        &make_module(items.clone(), None),
        &types,
        &resolver,
        &libraries,
        &qualified,
        &interner,
    );
    let mut reversed_items = items;
    reversed_items.reverse();
    let reversed = analyze(
        &make_module(reversed_items, None),
        &types,
        &resolver,
        &libraries,
        &qualified,
        &interner,
    );

    // Deterministic regardless of item ordering.
    assert_eq!(forward, reversed);

    // Missing row vs verified-empty row.
    let missing = DependencyOwner::Function(DefId(999));
    assert!(forward.get(&missing).is_none());
    assert!(!forward.is_verified_empty(&missing));
    assert!(!forward.is_complete(&missing));
    assert!(forward.get(&DependencyOwner::Entry).is_none());
    assert!(!forward.is_verified_empty(&DependencyOwner::Entry));

    assert!(forward.is_verified_empty(&DependencyOwner::Function(empty_def)));
    assert!(forward.is_verified_empty(&DependencyOwner::Method {
        owner_type: struct_def,
        method: method_def,
    }));
    assert!(forward.is_verified_empty(&DependencyOwner::Constant(const_def)));

    // Duplicate references collapse to one edge.
    let dup_row = forward
        .get(&DependencyOwner::Function(dup_def))
        .expect("dup row");
    assert_eq!(dup_row.edges.len(), 1);

    // Incomplete row is marked with exact reasons and is never verified empty.
    let inc_owner = DependencyOwner::Function(incomplete_def);
    let inc_row = forward.get(&inc_owner).expect("incomplete row");
    assert!(!forward.is_verified_empty(&inc_owner));
    match &inc_row.status {
        EvidenceStatus::Incomplete(reasons) => {
            assert!(reasons.contains(&IncompleteEvidenceReason::IndirectCall));
            assert!(reasons.contains(&IncompleteEvidenceReason::UnresolvedMethodCall));
        }
        EvidenceStatus::Complete => assert_eq!(format!("{:?}", inc_row.status), "Incomplete"),
    }

    // Two modules with colliding local DefId(10) remain distinct targets.
    let target_a = DependencyTarget {
        module: DependencyModuleKey::from_library_identity(&pkg_identity("alpha", &["util"])),
        local_def: Some(DefId(10)),
        portable_key: Some("package::alpha::util::run".to_owned()),
        decl_kind: Some("function".to_owned()),
        member_name: Some("run".to_owned()),
        namespace_binding: None,
    };
    let target_b = DependencyTarget {
        module: DependencyModuleKey::from_library_identity(&pkg_identity("beta", &["util"])),
        local_def: Some(DefId(10)),
        portable_key: Some("package::beta::util::run".to_owned()),
        decl_kind: Some("function".to_owned()),
        member_name: Some("run".to_owned()),
        namespace_binding: None,
    };
    assert_ne!(target_a, target_b);
    assert_ne!(target_a.cmp(&target_b), std::cmp::Ordering::Equal);

    // NestedCallable owner variant is distinct and deterministically ordered.
    let nested = DependencyOwner::NestedCallable {
        parent: Box::new(DependencyOwner::Function(empty_def)),
        ordinal: 0,
    };
    assert_ne!(nested, DependencyOwner::Function(empty_def));
    assert!(DependencyOwner::Function(empty_def) < nested);
}

#[test]
fn real_hir_fac_cape_and_entry_const_isolation() {
    let fixture = crate::test_support::analyze_ok_la(
        r#"
fixum signatus BASE = 42

functio risky() → signatus ⇥ textus {
    iace "boom"
}

functio caller() → signatus {
    fac {
        redde risky()
    } cape err {
        redde 0
    }
}

functio pure_empty() → signatus {
    redde 1
}

incipit {
    sit _ x ← BASE
}
"#,
    );
    let hir = fixture.result.hir.as_ref().expect("typed HIR");
    let fn_def = |wanted: &str| {
        hir.items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(func) if fixture.interner.resolve(func.name) == wanted => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("function def")
    };
    let const_def = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(c) if fixture.interner.resolve(c.name) == "BASE" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("const def");
    let risky_def = fn_def("risky");
    let caller_def = fn_def("caller");
    let pure_def = fn_def("pure_empty");

    let libraries = LibraryRegistry::default();
    let qualified = QualifiedIdentityTable::new();
    let dep_table = analyze(
        hir,
        &fixture.result.types,
        &fixture.result.resolver,
        &libraries,
        &qualified,
        &fixture.interner,
    );
    let fn_facts = crate::function_facts::analyze_function_facts(hir, &fixture.result.types);

    // FunctionFact suppresses risky inside fac/cape; DependencyFactTable retains it.
    assert!(
        !fn_facts
            .get(caller_def)
            .expect("caller fact")
            .call_edges
            .contains(&risky_def)
    );
    let caller_row = dep_table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller dep row");
    let risky_prov = caller_row
        .edges_of_kind(DependencyEdgeKind::DirectCall)
        .find(|(e, _)| e.target.local_def == Some(risky_def))
        .map(|(_, prov)| prov)
        .expect("risky direct call edge");
    assert!(risky_prov.inside_handled_region);
    assert!(!risky_prov.outside_handled_region);

    // Entry alone references BASE; pure_empty stays verified empty.
    assert!(dep_table.is_verified_empty(&DependencyOwner::Function(pure_def)));
    assert!(dep_table.is_verified_empty(&DependencyOwner::Constant(const_def)));
    let entry_row = dep_table.get(&DependencyOwner::Entry).expect("entry row");
    assert!(
        entry_row
            .edges_of_kind(DependencyEdgeKind::ConstantRef)
            .any(|(e, _)| e.target.local_def == Some(const_def))
    );
    assert!(
        caller_row
            .edges_of_kind(DependencyEdgeKind::ConstantRef)
            .next()
            .is_none()
    );
}
