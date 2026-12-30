//! Tests for F04 direct route, handler declaration, host contract, and transport operand facts.

use super::*;
use crate::file_interface::RouteHandlerKind;
use crate::qualified_identity::QualifiedIdentityTable;
use crate::test_support::{analyze_ok_la, analyze_source_with_config_la};
use crate::{PassConfig, Resolver, TypeTable};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirItem, HirItemKind, HirLiteral, HirModule, HirStatement, HirStatementKind,
    LibraryRegistry,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::Primitive;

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

fn str_lit(id: u32, sym: Symbol) -> HirExpression {
    expr(id, HirExpressionKind::Literal(HirLiteral::String(sym)))
}

fn route_expr(id: u32, route: Symbol, opener: Option<HirExpression>) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Route {
            route,
            opener: opener.map(Box::new),
        },
    )
}

fn empty_func(name: Symbol, body: Option<HirBlock>) -> HirFunction {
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

fn fn_item(id: u32, def: u32, name: Symbol, body: Option<HirBlock>) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(empty_func(name, body))),
        span: span(),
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

fn analyze_synthetic(
    hir: &HirModule,
    resolver: &Resolver,
    interner: &Interner,
) -> DependencyFactTable {
    let types = TypeTable::new();
    let libraries = LibraryRegistry::default();
    let qualified = QualifiedIdentityTable::new();
    analyze_dependency_facts(&DependencyAnalysisInput {
        hir,
        types: &types,
        resolver,
        libraries: &libraries,
        qualified_identities: &qualified,
        package_import_identities: None,
        interner,
    })
}

fn has_dynamic_route_reason(row: &OwnerDependencyRow) -> bool {
    matches!(
        &row.status,
        EvidenceStatus::Incomplete(reasons)
            if reasons.contains(&IncompleteEvidenceReason::DynamicRoute)
    )
}

#[test]
fn compares_console_transport_static_lookup_and_plain_string_literals() {
    let mut interner = Interner::new();
    let console_fn = interner.intern("console_fn");
    let legacy_console_fn = interner.intern("legacy_console_fn");
    let channel_call_fn = interner.intern("channel_call_fn");
    let channel_open_fn = interner.intern("channel_open_fn");
    let mesh_fn = interner.intern("mesh_fn");
    let static_dyn_fn = interner.intern("static_dyn_fn");
    let static_lit_fn = interner.intern("static_lit_fn");
    let strings_only_fn = interner.intern("strings_only_fn");

    let r_console = interner.intern("faber:console/dic");
    let r_consolum = interner.intern("consolum:dic");
    let r_stdio = interner.intern("faber:stdio/dic");
    let r_ch_call = interner.intern("faber:channel/call");
    let r_ch_open = interner.intern("faber:channel/open");
    let r_mesh_call = interner.intern("faber:mesh/call_async");
    let r_invoke_static = interner.intern("runtime:invoke_static_route");
    let r_has_static = interner.intern("runtime:has_static_route");
    let s_hi = interner.intern("hi");
    let s_local_op = interner.intern("@acme/local:echo");
    let s_db_lookalike = interner.intern("faber:db/open");
    let s_ext_lookalike = interner.intern("@acme/svc:ping");
    let s_rt_lookalike = interner.intern("runtime:invoke_static_route");

    let peer_def = DefId(100);
    let route_def = DefId(101);
    let payload_def = DefId(102);
    let handle_def = DefId(103);
    let req_def = DefId(104);

    let dummy_ty = TypeTable::new().primitive(Primitive::Int);
    let wrapped_peer = expr(
        20,
        HirExpressionKind::Widen {
            operand: Box::new(expr(21, HirExpressionKind::Path(peer_def))),
            from: dummy_ty,
            to: dummy_ty,
        },
    );

    let items = vec![
        // (a) Literal console calls across canonical and legacy spellings.
        fn_item(
            1,
            1,
            console_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    10,
                    route_expr(11, r_console, Some(str_lit(12, s_hi))),
                )],
                None,
                span(),
            )),
        ),
        fn_item(
            2,
            2,
            legacy_console_fn,
            Some(HirBlock::simple(
                vec![
                    expr_stmt(13, route_expr(14, r_consolum, Some(str_lit(15, s_hi)))),
                    expr_stmt(16, route_expr(17, r_stdio, Some(str_lit(18, s_hi)))),
                ],
                None,
                span(),
            )),
        ),
        // (b) Runtime-selected peer/route passed to transport ops.
        fn_item(
            3,
            3,
            channel_call_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    19,
                    route_expr(
                        22,
                        r_ch_call,
                        Some(expr(
                            23,
                            HirExpressionKind::Array(vec![
                                HirArrayElement::Expr(wrapped_peer),
                                HirArrayElement::Expr(expr(24, HirExpressionKind::Path(route_def))),
                                HirArrayElement::Expr(expr(
                                    25,
                                    HirExpressionKind::Path(payload_def),
                                )),
                            ]),
                        )),
                    ),
                )],
                None,
                span(),
            )),
        ),
        fn_item(
            4,
            4,
            channel_open_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    26,
                    route_expr(
                        27,
                        r_ch_open,
                        Some(expr(
                            28,
                            HirExpressionKind::Array(vec![
                                HirArrayElement::Expr(expr(29, HirExpressionKind::Path(peer_def))),
                                HirArrayElement::Expr(expr(30, HirExpressionKind::Path(route_def))),
                            ]),
                        )),
                    ),
                )],
                None,
                span(),
            )),
        ),
        fn_item(
            5,
            5,
            mesh_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    31,
                    route_expr(
                        32,
                        r_mesh_call,
                        Some(expr(
                            33,
                            HirExpressionKind::Array(vec![
                                HirArrayElement::Expr(expr(
                                    34,
                                    HirExpressionKind::Path(handle_def),
                                )),
                                HirArrayElement::Expr(expr(35, HirExpressionKind::Path(req_def))),
                                HirArrayElement::Expr(expr(36, HirExpressionKind::Path(route_def))),
                                HirArrayElement::Expr(expr(
                                    37,
                                    HirExpressionKind::Path(payload_def),
                                )),
                            ]),
                        )),
                    ),
                )],
                None,
                span(),
            )),
        ),
        // (c) Dynamic and literal static-handler lookups.
        fn_item(
            6,
            6,
            static_dyn_fn,
            Some(HirBlock::simple(
                vec![
                    expr_stmt(
                        38,
                        route_expr(
                            39,
                            r_invoke_static,
                            Some(expr(
                                40,
                                HirExpressionKind::Array(vec![
                                    HirArrayElement::Expr(expr(
                                        41,
                                        HirExpressionKind::Path(route_def),
                                    )),
                                    HirArrayElement::Expr(expr(
                                        42,
                                        HirExpressionKind::Path(payload_def),
                                    )),
                                ]),
                            )),
                        ),
                    ),
                    expr_stmt(
                        43,
                        route_expr(
                            44,
                            r_has_static,
                            Some(expr(45, HirExpressionKind::Path(route_def))),
                        ),
                    ),
                ],
                None,
                span(),
            )),
        ),
        fn_item(
            7,
            7,
            static_lit_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    46,
                    route_expr(47, r_has_static, Some(str_lit(48, s_local_op))),
                )],
                None,
                span(),
            )),
        ),
        // (d) Ordinary route-shaped string literals MUST produce zero route evidence.
        fn_item(
            8,
            8,
            strings_only_fn,
            Some(HirBlock::simple(
                vec![
                    expr_stmt(49, str_lit(50, s_db_lookalike)),
                    expr_stmt(51, str_lit(52, s_ext_lookalike)),
                    expr_stmt(53, str_lit(54, s_rt_lookalike)),
                ],
                None,
                span(),
            )),
        ),
    ];

    let resolver = Resolver::new();
    let table = analyze_synthetic(&make_module(items, None), &resolver, &interner);

    // (a) Console built-in normalization preserves authored spelling.
    let console_row = table
        .get(&DependencyOwner::Function(DefId(1)))
        .expect("console row");
    assert!(console_row.is_complete());
    let (ev, _) = console_row.iter_routes().next().expect("console route");
    assert!(ev.is_builtin());
    assert!(!ev.is_transport_operation());
    assert!(!ev.is_static_handler_lookup());
    assert_eq!(ev.route.authored, "faber:console/dic");
    assert_eq!(ev.route.canonical, "faber:console/dic");
    assert_eq!(ev.route.leaf_family.as_deref(), Some("stdio"));

    let legacy_row = table
        .get(&DependencyOwner::Function(DefId(2)))
        .expect("legacy console row");
    assert!(legacy_row.is_complete());
    let legacy_routes: Vec<_> = legacy_row.iter_routes().map(|(e, _)| &e.route).collect();
    assert_eq!(legacy_routes.len(), 2);
    assert!(
        legacy_routes.iter().all(
            |r| r.canonical == "faber:console/dic" && r.leaf_family.as_deref() == Some("stdio")
        )
    );
    assert!(legacy_routes.iter().any(|r| r.authored == "consolum:dic"));
    assert!(
        legacy_routes
            .iter()
            .any(|r| r.authored == "faber:stdio/dic")
    );

    // (b) Transport ops classify runtime peers/routes as TransportDestinationPayload, NOT DynamicRoute.
    for def in [3, 4, 5] {
        let row = table
            .get(&DependencyOwner::Function(DefId(def)))
            .expect("transport row");
        assert!(
            row.is_complete(),
            "transport op def {def} must stay Complete: {:?}",
            row.status
        );
        assert!(!has_dynamic_route_reason(row));
        let (ev, _) = row.iter_routes().next().expect("transport route");
        assert!(ev.is_builtin());
        assert!(ev.is_transport_operation());
        assert!(ev.has_transport_destination_payload());
        assert!(!ev.is_static_handler_lookup());
        assert!(!ev.is_unresolved());
    }
    let mesh_ev = table
        .routes_for_owner(&DependencyOwner::Function(DefId(5)))
        .next()
        .expect("mesh ev")
        .0;
    assert_eq!(mesh_ev.operands[0].role, RouteOperandRole::OpenerPayload);
    assert_eq!(mesh_ev.operands[1].role, RouteOperandRole::OpenerPayload);
    assert_eq!(
        mesh_ev.operands[2].role,
        RouteOperandRole::TransportDestinationPayload
    );
    assert_eq!(mesh_ev.operands[2].value, RouteOperandValue::Dynamic);
    assert_eq!(mesh_ev.operands[3].role, RouteOperandRole::OpenerPayload);

    // (c) Static handler lookups distinguish dynamic vs literal local targets.
    let static_dyn_row = table
        .get(&DependencyOwner::Function(DefId(6)))
        .expect("static dyn row");
    assert!(static_dyn_row.is_complete());
    assert!(!has_dynamic_route_reason(static_dyn_row));
    let dyn_evs: Vec<_> = static_dyn_row.iter_routes().map(|(e, _)| e).collect();
    assert_eq!(dyn_evs.len(), 2);
    assert!(
        dyn_evs
            .iter()
            .all(|e| e.is_static_handler_lookup() && !e.is_builtin())
    );
    assert!(dyn_evs.iter().any(|e| matches!(
        e.kind,
        RouteEvidenceKind::StaticHandlerLookup {
            op: StaticHandlerOp::Invoke,
            dynamic_target: true
        }
    )));
    assert!(dyn_evs.iter().any(|e| matches!(
        e.kind,
        RouteEvidenceKind::StaticHandlerLookup {
            op: StaticHandlerOp::Has,
            dynamic_target: true
        }
    )));

    let lit_ev = table
        .routes_for_owner(&DependencyOwner::Function(DefId(7)))
        .next()
        .expect("static lit ev")
        .0;
    assert_eq!(
        lit_ev.kind,
        RouteEvidenceKind::StaticHandlerLookup {
            op: StaticHandlerOp::Has,
            dynamic_target: false
        }
    );
    assert_eq!(
        lit_ev.operands[0].value,
        RouteOperandValue::LiteralString("@acme/local:echo".to_owned())
    );

    // (d) Ordinary route-shaped strings produce zero route evidence.
    let strings_row = table
        .get(&DependencyOwner::Function(DefId(8)))
        .expect("strings row");
    assert!(strings_row.is_verified_empty());
    assert!(strings_row.routes.is_empty());
}

#[test]
fn owner_attribution_dead_helper_closures_and_handled_provenance() {
    let mut interner = Interner::new();
    let dead_helper = interner.intern("dead_helper");
    let closure_host = interner.intern("closure_host");
    let err_name = interner.intern("err");
    let r_db = interner.intern("faber:db/open");
    let r_ext = interner.intern("@acme/svc:ping");
    let r_console = interner.intern("faber:console/dic");
    let r_nested = interner.intern("@acme/nested:op");

    let items = vec![
        fn_item(
            1,
            10,
            dead_helper,
            Some(HirBlock::simple(
                vec![
                    expr_stmt(10, route_expr(11, r_db, None)),
                    expr_stmt(
                        12,
                        expr(
                            13,
                            HirExpressionKind::Handled {
                                body: HirBlock::simple(
                                    vec![expr_stmt(14, route_expr(15, r_ext, None))],
                                    None,
                                    span(),
                                ),
                                catch: Box::new(HirCatch {
                                    binding_def_id: DefId(900),
                                    binding_name: err_name,
                                    binding_ty: None,
                                    body: HirBlock::simple(vec![], None, span()),
                                    span: span(),
                                }),
                            },
                        ),
                    ),
                ],
                None,
                span(),
            )),
        ),
        fn_item(
            2,
            20,
            closure_host,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    20,
                    expr(
                        21,
                        HirExpressionKind::Closure(
                            vec![],
                            None,
                            None,
                            Box::new(expr(
                                22,
                                HirExpressionKind::Block(HirBlock::simple(
                                    vec![
                                        expr_stmt(23, route_expr(24, r_console, None)),
                                        expr_stmt(
                                            25,
                                            expr(
                                                26,
                                                HirExpressionKind::Closure(
                                                    vec![],
                                                    None,
                                                    None,
                                                    Box::new(route_expr(27, r_nested, None)),
                                                ),
                                            ),
                                        ),
                                    ],
                                    None,
                                    span(),
                                )),
                            )),
                        ),
                    ),
                )],
                None,
                span(),
            )),
        ),
    ];

    let entry = HirBlock::simple(vec![], None, span());
    let resolver = Resolver::new();
    let table = analyze_synthetic(&make_module(items, Some(entry)), &resolver, &interner);

    // Dead helper owns its routes; Entry stays verified empty.
    assert!(table.is_verified_empty(&DependencyOwner::Entry));
    let dead_row = table
        .get(&DependencyOwner::Function(DefId(10)))
        .expect("dead helper row");
    assert!(!table.is_verified_empty(&DependencyOwner::Function(DefId(10))));
    let dead_routes: Vec<_> = dead_row.iter_routes().collect();
    assert_eq!(dead_routes.len(), 2);
    let (_, db_prov) = dead_routes
        .iter()
        .find(|(e, _)| e.route.canonical == "faber:db/open")
        .expect("db route");
    assert!(db_prov.outside_handled_region);
    assert!(!db_prov.inside_handled_region);
    let (ext_ev, ext_prov) = dead_routes
        .iter()
        .find(|(e, _)| e.route.canonical == "@acme/svc:ping")
        .expect("ext route");
    assert!(ext_ev.is_scoped_external());
    assert!(!ext_prov.outside_handled_region);
    assert!(ext_prov.inside_handled_region);

    // Closure routes belong to exact NestedCallable owners, not directly to closure_host.
    let host_owner = DependencyOwner::Function(DefId(20));
    let host_row = table.get(&host_owner).expect("host row");
    assert!(host_row.routes.is_empty());

    let outer_closure = DependencyOwner::NestedCallable {
        parent: Box::new(host_owner),
        ordinal: 0,
    };
    let inner_closure = DependencyOwner::NestedCallable {
        parent: Box::new(outer_closure.clone()),
        ordinal: 0,
    };
    let outer_routes: Vec<_> = table
        .routes_for_owner(&outer_closure)
        .map(|(e, _)| e.route.canonical.as_str())
        .collect();
    assert_eq!(outer_routes, vec!["faber:console/dic"]);
    let inner_routes: Vec<_> = table
        .routes_for_owner(&inner_closure)
        .map(|(e, _)| e.route.canonical.as_str())
        .collect();
    assert_eq!(inner_routes, vec!["@acme/nested:op"]);
}

#[test]
fn answer_handlers_host_contracts_overrides_and_aliases() {
    let mut config = PassConfig::base();
    config
        .route_aliases
        .insert("ui".to_owned(), "@org/app/ui".to_owned());
    let fixture = analyze_source_with_config_la(
        "responsum '@demo/local:only' () → signatus { redde 1 }\n\
         responsum '@demo/host:contract' (textus tz) externa → signatus\n\
         responsum '@demo/host:override' (textus s) externa → signatus\n\
         responsum '@demo/host:override' (textus s) → signatus { redde 2 }\n\
         responsum 'ui:toggle' () → signatus { redde 3 }\n\
         incipit { sit _ ? ← ad 'ui:toggle' }",
        config,
    );
    assert!(fixture.result.success(), "{:?}", fixture.result.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("hir");
    let libraries = LibraryRegistry::default();
    let qualified = QualifiedIdentityTable::new();
    let table = analyze_dependency_facts_with_presentation(
        &DependencyAnalysisInput {
            hir,
            types: &fixture.result.types,
            resolver: &fixture.result.resolver,
            libraries: &libraries,
            qualified_identities: &qualified,
            package_import_identities: None,
            interner: &fixture.interner,
        },
        &fixture.result.presentation,
    );

    // Explicit local registration.
    let local_only: Vec<_> = table.handlers_for_route("@demo/local:only").collect();
    assert_eq!(local_only.len(), 1);
    assert_eq!(
        local_only[0].registration,
        LocalHandlerRegistration::ExplicitRegistration
    );
    assert!(local_only[0].head_form);
    assert!(!local_only[0].overrides_local_external);
    assert!(!local_only[0].implements_imported_external);
    assert_eq!(
        local_only[0].owner,
        DependencyOwner::Function(local_only[0].def_id)
    );

    // Unoverridden host contract stays strictly separate from local_handlers and executable calls.
    assert!(
        table
            .handlers_for_route("@demo/host:contract")
            .next()
            .is_none()
    );
    let contract: Vec<_> = table
        .host_contracts_for_route("@demo/host:contract")
        .collect();
    assert_eq!(contract.len(), 1);
    assert_eq!(
        contract[0].origin,
        HostContractOrigin::LocalExternalDeclaration
    );
    assert!(contract[0].declaring_def.is_some());
    assert!(!contract[0].overridden_locally);
    assert!(
        table
            .routes_for_owner(&DependencyOwner::Function(
                contract[0].declaring_def.expect("declaring def")
            ))
            .next()
            .is_none()
    );

    // Same-file external contract + bodied handler marks LocalOverride and overridden_locally.
    let overridden_h: Vec<_> = table.handlers_for_route("@demo/host:override").collect();
    assert_eq!(overridden_h.len(), 1);
    assert_eq!(
        overridden_h[0].registration,
        LocalHandlerRegistration::LocalOverride
    );
    assert!(overridden_h[0].overrides_local_external);
    let overridden_c: Vec<_> = table
        .host_contracts_for_route("@demo/host:override")
        .collect();
    assert_eq!(overridden_c.len(), 1);
    assert!(overridden_c[0].overridden_locally);

    // Aliased handler and route expression preserve both authored and canonical spellings.
    let ui_h: Vec<_> = table.handlers_for_route("@org/app/ui:toggle").collect();
    assert_eq!(ui_h.len(), 1);
    assert_eq!(ui_h[0].route.authored, "ui:toggle");
    assert_eq!(ui_h[0].route.canonical, "@org/app/ui:toggle");
    let entry_ev = table
        .routes_for_owner(&DependencyOwner::Entry)
        .next()
        .expect("entry route")
        .0;
    assert!(entry_ev.is_scoped_external());
    assert_eq!(entry_ev.route.authored, "ui:toggle");
    assert_eq!(entry_ev.route.canonical, "@org/app/ui:toggle");
}

#[test]
fn imported_external_contract_implementation_and_reverse_order_determinism() {
    let mut interner = Interner::new();
    let r_imp_ext = interner.intern("@demo/imp:ext");
    let r_imp_body = interner.intern("@demo/imp:body");
    let fn_impl = interner.intern("impl_ext");
    let fn_over = interner.intern("over_body");

    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let iface_ext = crate::file_interface::FileInterface {
        routes: std::collections::BTreeMap::from([
            (
                "@demo/imp:ext".to_owned(),
                crate::file_interface::RouteExport {
                    route: "@demo/imp:ext".to_owned(),
                    handler: "host_ext".to_owned(),
                    opener: None,
                    reply: None,
                    error: None,
                    kind: RouteHandlerKind::Sync,
                    failable: true,
                    external: true,
                    span: span(),
                },
            ),
            (
                "@demo/imp:body".to_owned(),
                crate::file_interface::RouteExport {
                    route: "@demo/imp:body".to_owned(),
                    handler: "lib_body".to_owned(),
                    opener: None,
                    reply: None,
                    error: None,
                    kind: RouteHandlerKind::Sync,
                    failable: false,
                    external: false,
                    span: span(),
                },
            ),
            (
                "@demo/imp:unimpl".to_owned(),
                crate::file_interface::RouteExport {
                    route: "@demo/imp:unimpl".to_owned(),
                    handler: "host_unimpl".to_owned(),
                    opener: None,
                    reply: None,
                    error: None,
                    kind: RouteHandlerKind::Async,
                    failable: true,
                    external: true,
                    span: span(),
                },
            ),
        ]),
        ..crate::file_interface::FileInterface::default()
    };
    let mut interfaces = std::collections::BTreeMap::new();
    interfaces.insert("dep".to_owned(), iface_ext);
    resolver
        .set_file_interfaces_from_snapshots(&interfaces, &mut interner, &mut types)
        .expect("install file interfaces");

    let mut make_ad_item = |id: u32, def: u32, name: Symbol, route: Symbol| HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![radix_hir::HirAnnotation::with_fields(
            interner.intern("ad"),
            vec![radix_hir::HirAnnotationField {
                name: interner.intern("route"),
                value: radix_hir::HirAnnotationValue::String(route),
                span: span(),
            }],
            span(),
        )],
        kind: HirItemKind::Function(Box::new(empty_func(
            name,
            Some(HirBlock::simple(vec![], None, span())),
        ))),
        span: span(),
    };

    let items_fwd = vec![
        make_ad_item(1, 10, fn_impl, r_imp_ext),
        make_ad_item(2, 20, fn_over, r_imp_body),
    ];
    let items_rev = vec![items_fwd[1].clone(), items_fwd[0].clone()];

    let t_fwd = analyze_synthetic(&make_module(items_fwd, None), &resolver, &interner);
    let t_rev = analyze_synthetic(&make_module(items_rev, None), &resolver, &interner);
    assert_eq!(t_fwd.local_handlers, t_rev.local_handlers);
    assert_eq!(t_fwd.host_contracts, t_rev.host_contracts);

    let imp_h = t_fwd
        .handlers_for_route("@demo/imp:ext")
        .next()
        .expect("imp ext handler");
    assert_eq!(
        imp_h.registration,
        LocalHandlerRegistration::ExternalContractImplementation
    );
    assert!(imp_h.implements_imported_external);
    assert!(!imp_h.overrides_local_external);

    let over_h = t_fwd
        .handlers_for_route("@demo/imp:body")
        .next()
        .expect("imp body override");
    assert_eq!(over_h.registration, LocalHandlerRegistration::LocalOverride);
    assert!(!over_h.implements_imported_external);

    let imp_c = t_fwd
        .host_contracts_for_route("@demo/imp:ext")
        .next()
        .expect("imp ext contract");
    assert_eq!(imp_c.origin, HostContractOrigin::ImportedExternalContract);
    assert!(imp_c.overridden_locally);
    assert_eq!(imp_c.declaring_def, None);

    let unimpl_c = t_fwd
        .host_contracts_for_route("@demo/imp:unimpl")
        .next()
        .expect("unimpl contract");
    assert!(!unimpl_c.overridden_locally);
    assert!(unimpl_c.is_async);
}

#[test]
fn synthetic_unsupported_route_targets_and_operands_fail_closed() {
    let mut interner = Interner::new();
    let bad_shape_fn = interner.intern("bad_shape");
    let unknown_fn = interner.intern("unknown_route");
    let spread_transport_fn = interner.intern("spread_transport");
    let non_array_transport_fn = interner.intern("non_array_transport");
    let infer_static_fn = interner.intern("infer_static");
    let error_opener_fn = interner.intern("error_opener");

    let r_bad = interner.intern("no_separator");
    let r_unknown = interner.intern("mystery:op");
    let r_ch_call = interner.intern("faber:channel/call");
    let r_invoke = interner.intern("runtime:invoke_static_route");
    let r_console = interner.intern("faber:console/dic");
    let s_peer = interner.intern("peer");

    let items = vec![
        fn_item(
            1,
            1,
            bad_shape_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(10, route_expr(11, r_bad, None))],
                None,
                span(),
            )),
        ),
        fn_item(
            2,
            2,
            unknown_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(12, route_expr(13, r_unknown, None))],
                None,
                span(),
            )),
        ),
        fn_item(
            3,
            3,
            spread_transport_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    14,
                    route_expr(
                        15,
                        r_ch_call,
                        Some(expr(
                            16,
                            HirExpressionKind::Array(vec![
                                HirArrayElement::Expr(str_lit(17, s_peer)),
                                HirArrayElement::Spread(expr(
                                    18,
                                    HirExpressionKind::Path(DefId(90)),
                                )),
                            ]),
                        )),
                    ),
                )],
                None,
                span(),
            )),
        ),
        fn_item(
            4,
            4,
            non_array_transport_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    19,
                    route_expr(
                        20,
                        r_ch_call,
                        Some(expr(21, HirExpressionKind::Path(DefId(91)))),
                    ),
                )],
                None,
                span(),
            )),
        ),
        fn_item(
            5,
            5,
            infer_static_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    22,
                    route_expr(
                        23,
                        r_invoke,
                        Some(expr(
                            24,
                            HirExpressionKind::Array(vec![HirArrayElement::Infer(span())]),
                        )),
                    ),
                )],
                None,
                span(),
            )),
        ),
        fn_item(
            6,
            6,
            error_opener_fn,
            Some(HirBlock::simple(
                vec![expr_stmt(
                    25,
                    route_expr(26, r_console, Some(expr(27, HirExpressionKind::Error))),
                )],
                None,
                span(),
            )),
        ),
    ];

    let resolver = Resolver::new();
    let table = analyze_synthetic(&make_module(items, None), &resolver, &interner);

    for def in 1..=6 {
        let row = table
            .get(&DependencyOwner::Function(DefId(def)))
            .expect("row");
        let expected_reason = if def <= 2 {
            IncompleteEvidenceReason::DynamicRoute
        } else {
            IncompleteEvidenceReason::UnresolvedRouteOperand
        };
        assert!(
            matches!(
                &row.status,
                EvidenceStatus::Incomplete(reasons) if reasons.contains(&expected_reason)
            ),
            "expected {expected_reason:?} on def {def}, got {:?}",
            row.status
        );
        if def > 2 {
            assert!(
                !has_dynamic_route_reason(row),
                "known route with unresolved operand on def {def} must not set DynamicRoute: {:?}",
                row.status
            );
        }
        assert!(
            row.iter_routes().any(|(ev, _)| ev.is_unresolved()),
            "expected Unresolved route evidence on def {def}, got {:?}",
            row.routes
        );
    }

    // Smoke-check real HIR ordinary string literal emits zero route evidence.
    let real = analyze_ok_la(
        r#"
functio strings_only() → textus {
    sit textus a ← "faber:db/open"
    sit textus b ← "@acme/svc:ping"
    redde a
}
incipit {
    sit _ ? ← strings_only()
}
"#,
    );
    let hir = real.result.hir.as_ref().expect("hir");
    let libraries = LibraryRegistry::default();
    let qualified = QualifiedIdentityTable::new();
    let real_table = analyze_dependency_facts(&DependencyAnalysisInput {
        hir,
        types: &real.result.types,
        resolver: &real.result.resolver,
        libraries: &libraries,
        qualified_identities: &qualified,
        package_import_identities: None,
        interner: &real.interner,
    });
    assert!(real_table.iter_routes().next().is_none());
    assert!(real_table.local_handlers.is_empty());
    assert!(real_table.host_contracts.is_empty());
}
