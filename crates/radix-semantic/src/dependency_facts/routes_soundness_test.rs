//! Soundness regression tests for F04 route, closure, conversion, and operand facts.

use super::*;
use crate::qualified_identity::QualifiedIdentityTable;
use crate::{Resolver, TypeTable};
use radix_hir::{
    DefId, HirBlock, HirCatch, HirConversionRoute, HirConversionTarget, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirModule,
    HirStatement, HirStatementKind, LibraryRegistry,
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

fn fn_item(id: u32, def: u32, name: Symbol, body: HirBlock) -> HirItem {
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
            body: Some(body),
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

fn analyze_hir(items: Vec<HirItem>, interner: &Interner) -> DependencyFactTable {
    let hir = HirModule {
        items,
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let resolver = Resolver::new();
    let libraries = LibraryRegistry::default();
    let qualified = QualifiedIdentityTable::new();
    analyze_dependency_facts(&DependencyAnalysisInput {
        hir: &hir,
        types: &types,
        resolver: &resolver,
        libraries: &libraries,
        qualified_identities: &qualified,
        package_import_identities: None,
        interner,
    })
}

#[test]
fn nested_closure_rows_analyze_completely_and_reset_enclosing_handled_region() {
    let mut interner = Interner::new();
    let host_sym = interner.intern("host");
    let err_sym = interner.intern("err");
    let r_outer = interner.intern("faber:console/dic");
    let r_inner_handled = interner.intern("@acme/svc:inside");

    let catch_body = HirBlock::simple(vec![], None, span());
    let inner_handled = expr(
        30,
        HirExpressionKind::Handled {
            body: HirBlock::simple(
                vec![expr_stmt(31, route_expr(32, r_inner_handled, None))],
                None,
                span(),
            ),
            catch: Box::new(HirCatch {
                binding_def_id: DefId(901),
                binding_name: err_sym,
                binding_ty: None,
                body: catch_body.clone(),
                span: span(),
            }),
        },
    );
    let closure = expr(
        20,
        HirExpressionKind::Closure(
            vec![],
            None,
            None,
            Box::new(expr(
                21,
                HirExpressionKind::Block(HirBlock::simple(
                    vec![
                        expr_stmt(22, route_expr(23, r_outer, None)),
                        expr_stmt(24, inner_handled),
                    ],
                    None,
                    span(),
                )),
            )),
        ),
    );
    let handled_host = expr(
        10,
        HirExpressionKind::Handled {
            body: HirBlock::simple(vec![expr_stmt(11, closure)], None, span()),
            catch: Box::new(HirCatch {
                binding_def_id: DefId(900),
                binding_name: err_sym,
                binding_ty: None,
                body: catch_body,
                span: span(),
            }),
        },
    );

    let table = analyze_hir(
        vec![fn_item(
            1,
            10,
            host_sym,
            HirBlock::simple(vec![expr_stmt(12, handled_host)], None, span()),
        )],
        &interner,
    );

    let closure_owner = DependencyOwner::NestedCallable {
        parent: Box::new(DependencyOwner::Function(DefId(10))),
        ordinal: 0,
    };
    let closure_row = table.get(&closure_owner).expect("closure row");
    // F03 analyzes nested closure bodies directly into their own `NestedCallable`
    // row (edges, types, and routes), so this literal-route closure is complete.
    assert!(closure_row.is_complete());

    let outer_prov = closure_row
        .iter_routes()
        .find(|(ev, _)| ev.route.canonical == "faber:console/dic")
        .expect("outer route")
        .1;
    assert!(outer_prov.outside_handled_region);
    assert!(!outer_prov.inside_handled_region);

    let inner_prov = closure_row
        .iter_routes()
        .find(|(ev, _)| ev.route.canonical == "@acme/svc:inside")
        .expect("inner route")
        .1;
    assert!(!inner_prov.outside_handled_region);
    assert!(inner_prov.inside_handled_region);
}

#[test]
fn conversion_unwrap_skips_recovery_and_custom_route_functions() {
    let mut interner = Interner::new();
    let r_invoke = interner.intern("runtime:invoke_static_route");
    let s_target = interner.intern("@a/b:op");
    let s_fallback = interner.intern("@a/b:fallback");
    let ty_val = TypeTable::new().primitive(Primitive::Value);

    let make_conversion = |id: u32,
                           src_id: u32,
                           route: Option<HirConversionRoute>,
                           recovery: Option<HirExpression>| {
        expr(
            id,
            HirExpressionKind::Conversion {
                source: Box::new(str_lit(src_id, s_target)),
                target: HirConversionTarget::Type(ty_val),
                route,
                recovery: recovery.map(Box::new),
                params: vec![],
                implicit: None,
            },
        )
    };

    let items = vec![
        // Recovered conversion MUST NOT claim LiteralString.
        fn_item(
            1,
            1,
            interner.intern("recovered_conv"),
            HirBlock::simple(
                vec![expr_stmt(
                    10,
                    route_expr(
                        11,
                        r_invoke,
                        Some(make_conversion(12, 13, None, Some(str_lit(14, s_fallback)))),
                    ),
                )],
                None,
                span(),
            ),
        ),
        // Custom conversion function MUST NOT claim LiteralString.
        fn_item(
            2,
            2,
            interner.intern("custom_fn_conv"),
            HirBlock::simple(
                vec![expr_stmt(
                    20,
                    route_expr(
                        21,
                        r_invoke,
                        Some(make_conversion(
                            22,
                            23,
                            Some(HirConversionRoute::Function {
                                def_id: DefId(77),
                                failable: false,
                            }),
                            None,
                        )),
                    ),
                )],
                None,
                span(),
            ),
        ),
        // Plain conversion (no route, no recovery) MAY unwrap to LiteralString.
        fn_item(
            3,
            3,
            interner.intern("plain_conv"),
            HirBlock::simple(
                vec![expr_stmt(
                    30,
                    route_expr(31, r_invoke, Some(make_conversion(32, 33, None, None))),
                )],
                None,
                span(),
            ),
        ),
    ];

    let table = analyze_hir(items, &interner);

    for def in [1, 2] {
        let ev = table
            .routes_for_owner(&DependencyOwner::Function(DefId(def)))
            .next()
            .expect("static lookup evidence")
            .0;
        assert_eq!(
            ev.kind,
            RouteEvidenceKind::StaticHandlerLookup {
                op: StaticHandlerOp::Invoke,
                dynamic_target: true,
            }
        );
        assert_eq!(ev.operands[0].value, RouteOperandValue::Dynamic);
    }

    let plain_ev = table
        .routes_for_owner(&DependencyOwner::Function(DefId(3)))
        .next()
        .expect("plain static lookup evidence")
        .0;
    assert_eq!(
        plain_ev.kind,
        RouteEvidenceKind::StaticHandlerLookup {
            op: StaticHandlerOp::Invoke,
            dynamic_target: false,
        }
    );
    assert_eq!(
        plain_ev.operands[0].value,
        RouteOperandValue::LiteralString("@a/b:op".to_owned())
    );
}

#[test]
fn transport_error_opener_records_dynamic_destination_placeholders_and_legacy_fs_family() {
    let mut interner = Interner::new();
    let r_ch_call = interner.intern("faber:channel/call");
    let r_mesh_call = interner.intern("faber:mesh/call_async");

    let items = vec![
        fn_item(
            1,
            1,
            interner.intern("ch_err"),
            HirBlock::simple(
                vec![expr_stmt(
                    10,
                    route_expr(11, r_ch_call, Some(expr(12, HirExpressionKind::Error))),
                )],
                None,
                span(),
            ),
        ),
        fn_item(
            2,
            2,
            interner.intern("mesh_err"),
            HirBlock::simple(
                vec![expr_stmt(
                    20,
                    route_expr(21, r_mesh_call, Some(expr(22, HirExpressionKind::Error))),
                )],
                None,
                span(),
            ),
        ),
    ];

    let table = analyze_hir(items, &interner);

    for (def, expected_slots) in [(1_u32, vec![0_u32, 1]), (2, vec![2])] {
        let row = table
            .get(&DependencyOwner::Function(DefId(def)))
            .expect("row");
        assert!(matches!(
            &row.status,
            EvidenceStatus::Incomplete(reasons)
                if reasons.contains(&IncompleteEvidenceReason::UnresolvedRouteOperand)
                    && !reasons.contains(&IncompleteEvidenceReason::DynamicRoute)
        ));
        let builtin = row
            .iter_routes()
            .find(|(ev, _)| ev.is_builtin())
            .expect("builtin transport op")
            .0;
        let slots: Vec<u32> = builtin
            .operands
            .iter()
            .filter(|op| {
                op.role == RouteOperandRole::TransportDestinationPayload
                    && op.value == RouteOperandValue::Dynamic
            })
            .map(|op| op.index)
            .collect();
        assert_eq!(slots, expected_slots);
        assert!(row.iter_routes().any(|(ev, _)| matches!(
            &ev.kind,
            RouteEvidenceKind::Unresolved { reason } if reason == "error_operand"
        )));
    }

    // Legacy filesystem families match ServiceFamily::Fs.legacy_prefixes().
    for (authored, expected_canonical) in [
        ("file_reader:open", "faber:file_reader/open"),
        ("faber:file_reader/open", "faber:file_reader/open"),
        ("seratura:acquire", "faber:lock/acquire"),
        ("package_fs:read", "faber:package_fs/read"),
    ] {
        let id = RouteIdentity::from_spellings(authored, authored);
        assert_eq!(id.canonical, expected_canonical, "authored={authored}");
        assert_eq!(id.leaf_family.as_deref(), Some("fs"), "authored={authored}");
    }
}

#[test]
fn recovered_conversion_route_source_contains_route_but_not_opener() {
    let mut interner = Interner::new();
    let caller_def = DefId(1);
    let opener_fn = DefId(2);
    let fallback_fn = DefId(3);
    let r_db = interner.intern("faber:db/open");
    let ty_val = TypeTable::new().primitive(Primitive::Value);

    let opener_call = expr(
        10,
        HirExpressionKind::Call(
            Box::new(expr(11, HirExpressionKind::Path(opener_fn))),
            vec![],
            vec![],
            None,
        ),
    );
    let fallback_call = expr(
        12,
        HirExpressionKind::Call(
            Box::new(expr(13, HirExpressionKind::Path(fallback_fn))),
            vec![],
            vec![],
            None,
        ),
    );
    let recovered_route_conv = expr(
        14,
        HirExpressionKind::Conversion {
            source: Box::new(route_expr(15, r_db, Some(opener_call))),
            target: HirConversionTarget::Type(ty_val),
            route: None,
            recovery: Some(Box::new(fallback_call)),
            params: vec![],
            implicit: None,
        },
    );

    let items = vec![
        fn_item(
            1,
            caller_def.0,
            interner.intern("caller"),
            HirBlock::simple(vec![expr_stmt(16, recovered_route_conv)], None, span()),
        ),
        fn_item(
            2,
            opener_fn.0,
            interner.intern("opener_fn"),
            HirBlock::simple(vec![], None, span()),
        ),
        fn_item(
            3,
            fallback_fn.0,
            interner.intern("fallback_fn"),
            HirBlock::simple(vec![], None, span()),
        ),
    ];

    let table = analyze_hir(items, &interner);
    let row = table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    assert!(row.is_complete());

    // The route itself is failure-contained by `recovery`.
    let (_, route_prov) = row
        .iter_routes()
        .find(|(ev, _)| ev.route.canonical == "faber:db/open")
        .expect("db route");
    assert!(route_prov.inside_handled_region);
    assert!(!route_prov.outside_handled_region);

    // Both the opener (evaluated before the route) and the recovery fallback remain outside.
    for target_def in [opener_fn, fallback_fn] {
        let (_, call_prov) = row
            .edges_of_kind(DependencyEdgeKind::DirectCall)
            .find(|(e, _)| e.target.local_def == Some(target_def))
            .expect("call edge");
        assert!(call_prov.outside_handled_region);
        assert!(!call_prov.inside_handled_region);
    }

    // ConversionAssign with recovery mirrors Conversion: route is inside handled region,
    // opener and recovery remain outside.
    let assign_caller = DefId(4);
    let target_local = DefId(5);
    let r_fs = interner.intern("faber:fs/lege");
    let assign_expr = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::ConversionAssign {
            target: Box::new(HirExpression {
                id: HirId(21),
                kind: HirExpressionKind::Path(target_local),
                span: span(),
                ty: Some(ty_val),
            }),
            source: Box::new(HirExpression {
                id: HirId(22),
                kind: HirExpressionKind::Route {
                    route: r_fs,
                    opener: Some(Box::new(expr(
                        23,
                        HirExpressionKind::Call(
                            Box::new(expr(24, HirExpressionKind::Path(opener_fn))),
                            vec![],
                            vec![],
                            None,
                        ),
                    ))),
                },
                span: span(),
                ty: Some(ty_val),
            }),
            recovery: Some(Box::new(expr(
                25,
                HirExpressionKind::Call(
                    Box::new(expr(26, HirExpressionKind::Path(fallback_fn))),
                    vec![],
                    vec![],
                    None,
                ),
            ))),
            params: vec![],
        },
        span: span(),
        ty: Some(ty_val),
    };
    let assign_table = analyze_hir(
        vec![
            fn_item(
                4,
                assign_caller.0,
                interner.intern("assign_caller"),
                HirBlock::simple(vec![expr_stmt(27, assign_expr)], None, span()),
            ),
            fn_item(
                2,
                opener_fn.0,
                interner.intern("opener_fn"),
                HirBlock::simple(vec![], None, span()),
            ),
            fn_item(
                3,
                fallback_fn.0,
                interner.intern("fallback_fn"),
                HirBlock::simple(vec![], None, span()),
            ),
        ],
        &interner,
    );
    let assign_row = assign_table
        .get(&DependencyOwner::Function(assign_caller))
        .expect("assign row");
    assert!(assign_row.is_complete());
    let (_, fs_prov) = assign_row
        .iter_routes()
        .find(|(ev, _)| ev.route.canonical == "faber:fs/lege")
        .expect("fs route");
    assert!(fs_prov.inside_handled_region);
    assert!(!fs_prov.outside_handled_region);
    for target_def in [opener_fn, fallback_fn] {
        let (_, call_prov) = assign_row
            .edges_of_kind(DependencyEdgeKind::DirectCall)
            .find(|(e, _)| e.target.local_def == Some(target_def))
            .expect("assign call edge");
        assert!(call_prov.outside_handled_region);
        assert!(!call_prov.inside_handled_region);
    }
}
