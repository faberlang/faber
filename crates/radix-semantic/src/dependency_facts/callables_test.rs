//! Tests for F03 callable dependency resolution: receiver methods, imported
//! methods, built-in intrinsics, implicit sinks, conversions, nested closures,
//! address-taken callbacks, and open/indirect callable dispatch.

use super::*;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceLibraryIdentity,
    InterfaceMethodExport, InterfaceStructExport, InterfaceTypeSnapshot,
};
use crate::function_facts::{CaptureMode, analyze_function_facts};
use crate::qualified_identity::QualifiedIdentityTable;
use crate::{Primitive, Resolver, SemanticMutability, SymbolKind, Type, TypeId, TypeTable};
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirConversionRoute, HirConversionTarget, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirLocal,
    HirLocalSize, HirMethod, HirModule, HirParam, HirParamMode, HirReceiver, HirStatement,
    HirStatementKind, HirStruct, LibraryRegistry,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{CallablePosture, MemberVisibility};
use radix_types::ContractRef;
use std::collections::BTreeMap;

fn span() -> Span {
    Span::new(0, 0)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        span: span(),
        ty,
    }
}

fn stmt(id: u32, e: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(e),
        span: span(),
    }
}

fn local_stmt(id: u32, def: DefId, name: Symbol, init: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name,
            ty: None,
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    }
}

fn block(stmts: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock::simple(stmts, tail.map(Box::new), span())
}

fn call_arg(id: u32, kind: HirExpressionKind) -> HirCallArg {
    HirCallArg {
        expr: expr(id, kind, None),
        marker: None,
        name: None,
        spread: false,
        span: span(),
    }
}

fn empty_func(name: Symbol, params: Vec<HirParam>, body: Option<HirBlock>) -> HirFunction {
    HirFunction {
        name,
        type_params: vec![],
        params,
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

fn fn_item(
    id: u32,
    def: u32,
    name: Symbol,
    params: Vec<HirParam>,
    body: Option<HirBlock>,
) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(empty_func(name, params, body))),
        span: span(),
    }
}

fn param(def: u32, name: Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id: DefId(def),
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }
}

fn struct_item(
    id: u32,
    def: u32,
    name: Symbol,
    methods: Vec<(u32, Symbol)>,
    implements: Vec<DefId>,
) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name,
            type_params: vec![],
            fields: vec![],
            methods: methods
                .into_iter()
                .map(|(m_def, m_name)| HirMethod {
                    def_id: DefId(m_def),
                    func: empty_func(m_name, vec![], None),
                    annotations: vec![],
                    receiver: HirReceiver::Ref,
                    span: span(),
                })
                .collect(),
            implements: implements
                .into_iter()
                .map(|contract| ContractRef {
                    contract,
                    args: vec![],
                })
                .collect(),
        }),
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

fn run_facts(
    hir: &HirModule,
    types: &TypeTable,
    resolver: &Resolver,
    interner: &Interner,
) -> DependencyFactTable {
    analyze_dependency_facts(&DependencyAnalysisInput {
        hir,
        types,
        resolver,
        libraries: &LibraryRegistry::default(),
        qualified_identities: &QualifiedIdentityTable::new(),
        package_import_identities: None,
        interner,
    })
}

#[test]
fn disambiguates_shared_method_name_peels_wrappers_and_excludes_dead_receiver() {
    let mut interner = Interner::new();
    let a_sym = interner.intern("Alpha");
    let b_sym = interner.intern("Beta");
    let compute_sym = interner.intern("compute");
    let caller_sym = interner.intern("caller");
    let recv_sym = interner.intern("a");

    let (a_def, a_method) = (DefId(10), DefId(11));
    let (b_def, b_method) = (DefId(20), DefId(21));
    let (caller_def, recv_def, alias_def) = (DefId(30), DefId(31), DefId(32));

    let mut types = TypeTable::new();
    let a_ty = types.intern(Type::Struct(a_def));
    let a_alias = types.intern(Type::Alias(alias_def, a_ty));
    let a_wrapped = types.intern(Type::Ref(SemanticMutability::Immutable, a_alias));
    let a_applied = types.intern(Type::Applied(a_wrapped, vec![]));

    let call = expr(
        10,
        HirExpressionKind::MethodCall(
            Box::new(expr(11, HirExpressionKind::Path(recv_def), Some(a_applied))),
            compute_sym,
            vec![],
            vec![],
            None,
        ),
        None,
    );
    let hir = make_module(vec![
        struct_item(1, a_def.0, a_sym, vec![(a_method.0, compute_sym)], vec![]),
        struct_item(2, b_def.0, b_sym, vec![(b_method.0, compute_sym)], vec![]),
        fn_item(
            3,
            caller_def.0,
            caller_sym,
            vec![param(recv_def.0, recv_sym, a_applied)],
            Some(block(vec![stmt(12, call)], None)),
        ),
    ]);

    let table = run_facts(&hir, &types, &Resolver::new(), &interner);
    let row = table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    assert!(row.is_complete());
    assert!(row.open_callables.is_empty());
    let called: Vec<_> = row
        .edges_of_kind(DependencyEdgeKind::DirectCall)
        .filter_map(|(e, _)| e.target.local_def)
        .collect();
    assert_eq!(called, vec![a_method]);
    assert!(!called.contains(&b_method));
}

#[test]
fn resolves_imported_struct_method_and_builtin_intrinsic_separately() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let list_ty = types.intern(Type::Array(int_ty));

    let mut iface = FileInterface::new();
    iface.identity = Some(InterfaceLibraryIdentity {
        provider: "builtin:norma".to_owned(),
        package: None,
        module_path: vec!["geo".to_owned()],
    });
    iface.insert(FileExport {
        name: "Point".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: vec![],
            name: "Point".to_owned(),
            params: vec![],
            fields: vec![],
            methods: vec![InterfaceMethodExport {
                name: "norm".to_owned(),
                callable: InterfaceCallable {
                    mutates_receiver: Some(false),
                    type_params: vec![],
                    tensor_edge_policy_requirements: vec![],
                    params: vec![],
                    ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                    err: None,
                    is_async: false,
                    is_generator: false,
                    is_capturing: false,
                    is_pure: true,
                    is_readonly: true,
                    is_static: false,
                    eligibility: None,
                    device: None,
                },
                visibility: MemberVisibility::Public,
                unavailable: vec![],
            }],
            annotation_contract: None,
        }),
    });

    let mut resolver = Resolver::new();
    resolver
        .set_file_interfaces_from_snapshots_with_locale(
            &BTreeMap::from([("geo".to_owned(), iface)]),
            &mut interner,
            &mut types,
            None,
        )
        .expect("import file interface");

    let geo_sym = interner.intern("geo");
    let point_sym = interner.intern("Point");
    let norm_sym = interner.intern("norm");
    let len_sym = interner.intern("longitudo");
    let caller_sym = interner.intern("caller");
    let p_sym = interner.intern("p");
    let xs_sym = interner.intern("xs");

    let point_def = resolver
        .imported_file_type_exports(geo_sym)
        .into_iter()
        .find(|e| e.member == point_sym)
        .expect("imported Point")
        .def_id;
    let point_ty = types.intern(Type::Struct(point_def));
    let expected_cb = resolver
        .imported_file_method_identities()
        .into_iter()
        .find(|(_, owner, _, _, m)| *owner == point_def && *m == norm_sym)
        .expect("imported norm method")
        .0;

    let (caller_def, p_def, xs_def) = (DefId(50), DefId(51), DefId(52));
    let mcall = |id: u32, r_def, r_ty, name| {
        stmt(
            id,
            expr(
                id + 1,
                HirExpressionKind::MethodCall(
                    Box::new(expr(id + 2, HirExpressionKind::Path(r_def), Some(r_ty))),
                    name,
                    vec![],
                    vec![],
                    None,
                ),
                Some(int_ty),
            ),
        )
    };
    let hir = make_module(vec![fn_item(
        1,
        caller_def.0,
        caller_sym,
        vec![
            param(p_def.0, p_sym, point_ty),
            param(xs_def.0, xs_sym, list_ty),
        ],
        Some(block(
            vec![
                mcall(10, p_def, point_ty, norm_sym),
                mcall(13, xs_def, list_ty, len_sym),
            ],
            None,
        )),
    )]);

    let table = run_facts(&hir, &types, &resolver, &interner);
    let row = table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    assert!(
        row.is_complete(),
        "intrinsic must not mark row incomplete: {:?}",
        row.status
    );
    assert!(row.open_callables.is_empty());
    assert!(
        row.edges_of_kind(DependencyEdgeKind::DirectCall)
            .any(|(e, _)| {
                e.target.local_def == Some(expected_cb)
                    && e.target.member_name.as_deref() == Some("norm")
                    && e.target.module
                        == DependencyModuleKey::Library {
                            provider: "builtin:norma".to_owned(),
                            package: None,
                            module_path: vec!["geo".to_owned()],
                        }
            })
    );
    assert!(
        row.edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
            .any(|(e, _)| e.target.local_def == Some(expected_cb))
    );
    assert!(
        row.intrinsic_calls
            .iter()
            .any(|i| i.family == "List" && i.method_name == "longitudo"),
        "expected built-in intrinsic call fact, got {:?}",
        row.intrinsic_calls
    );
}

#[test]
fn resolves_implicit_sink_and_marks_unresolved_sink_open() {
    let mut interner = Interner::new();
    let writer_sym = interner.intern("Writer");
    let sink_sym = interner.intern(crate::radix_contract::SINKING_METHOD);
    let caller_sym = interner.intern("write_all");
    let bad_sym = interner.intern("write_unknown");
    let conv_sym = interner.intern("conv_fn");
    let dead_sym = interner.intern("dead_fn");

    let (writer_def, sink_method, dead_def) = (DefId(10), DefId(11), DefId(12));
    let (caller_def, bad_def, conv_def) = (DefId(20), DefId(21), DefId(22));

    let mut types = TypeTable::new();
    let writer_ty = types.intern(Type::Struct(writer_def));
    let int_ty = types.intern(Type::Primitive(Primitive::Int));

    let sink_expr = expr(
        10,
        HirExpressionKind::SinkInto {
            sink: Box::new(expr(
                11,
                HirExpressionKind::Path(DefId(99)),
                Some(writer_ty),
            )),
            item: Box::new(expr(
                12,
                HirExpressionKind::Literal(HirLiteral::Int(1)),
                Some(int_ty),
            )),
        },
        None,
    );
    let conv_expr = expr(
        13,
        HirExpressionKind::Conversion {
            source: Box::new(expr(
                14,
                HirExpressionKind::Literal(HirLiteral::Int(2)),
                Some(int_ty),
            )),
            target: HirConversionTarget::Type(int_ty),
            params: vec![],
            recovery: Some(Box::new(expr(
                15,
                HirExpressionKind::Literal(HirLiteral::Int(0)),
                Some(int_ty),
            ))),
            route: Some(HirConversionRoute::Function {
                def_id: conv_def,
                failable: true,
            }),
            implicit: None,
        },
        Some(int_ty),
    );
    let trap_sink = expr(
        16,
        HirExpressionKind::Trap(Box::new(block(vec![stmt(17, sink_expr)], None))),
        None,
    );
    let bad_sink = expr(
        20,
        HirExpressionKind::SinkInto {
            sink: Box::new(expr(21, HirExpressionKind::Path(DefId(100)), None)),
            item: Box::new(expr(
                22,
                HirExpressionKind::Literal(HirLiteral::Int(3)),
                Some(int_ty),
            )),
        },
        None,
    );

    let hir = make_module(vec![
        struct_item(
            1,
            writer_def.0,
            writer_sym,
            vec![(sink_method.0, sink_sym)],
            vec![],
        ),
        fn_item(2, conv_def.0, conv_sym, vec![], None),
        fn_item(3, dead_def.0, dead_sym, vec![], None),
        fn_item(
            4,
            caller_def.0,
            caller_sym,
            vec![],
            Some(block(vec![stmt(18, trap_sink), stmt(19, conv_expr)], None)),
        ),
        fn_item(
            5,
            bad_def.0,
            bad_sym,
            vec![],
            Some(block(vec![stmt(23, bad_sink)], None)),
        ),
    ]);

    let table = run_facts(&hir, &types, &Resolver::new(), &interner);
    let row = table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    assert!(row.is_complete());
    let (_, sink_prov) = row
        .edges_of_kind(DependencyEdgeKind::ImplicitSinkCall)
        .find(|(e, _)| e.target.local_def == Some(sink_method))
        .expect("implicit sink edge");
    assert!(sink_prov.inside_handled_region);
    let (_, conv_prov) = row
        .edges_of_kind(DependencyEdgeKind::ConversionCall)
        .find(|(e, _)| e.target.local_def == Some(conv_def))
        .expect("conversion edge");
    assert!(conv_prov.inside_handled_region);
    assert!(
        row.iter_edges()
            .all(|(e, _)| e.target.local_def != Some(dead_def))
    );

    let bad_row = table
        .get(&DependencyOwner::Function(bad_def))
        .expect("bad row");
    assert!(!bad_row.is_complete());
    assert!(bad_row.open_callables.iter().any(|o| matches!(
        &o.kind,
        OpenCallableKind::UnresolvedSinkMethod { method_name, .. }
            if method_name == crate::radix_contract::SINKING_METHOD
    )));
}

#[test]
fn separates_escaping_closure_creation_from_invocation_and_tracks_callbacks() {
    let mut interner = Interner::new();
    let maker_sym = interner.intern("make_cb");
    let helper_sym = interner.intern("helper");
    let dead_sym = interner.intern("dead_target");
    let cb_sym = interner.intern("callback_fn");
    let take_cb_sym = interner.intern("take_cb");
    let base_sym = interner.intern("base");
    let offset_sym = interner.intern("offset");
    let x_sym = interner.intern("x");
    let local_fn_sym = interner.intern("local_clos");

    let (maker_def, helper_def, dead_def, cb_def, take_cb_def) =
        (DefId(1), DefId(2), DefId(3), DefId(4), DefId(5));
    let (base_def, offset_def, x_def, local_clos_def) =
        (DefId(10), DefId(11), DefId(12), DefId(13));
    let int_ty = TypeTable::new().intern(Type::Primitive(Primitive::Int));

    let escaping_body = expr(
        100,
        HirExpressionKind::Call(
            Box::new(expr(101, HirExpressionKind::Path(helper_def), None)),
            vec![],
            vec![
                call_arg(102, HirExpressionKind::Path(base_def)),
                call_arg(103, HirExpressionKind::Path(offset_def)),
                call_arg(104, HirExpressionKind::Path(x_def)),
            ],
            None,
        ),
        None,
    );
    let escaping_closure = expr(
        105,
        HirExpressionKind::Closure(
            vec![param(x_def.0, x_sym, int_ty)],
            None,
            None,
            Box::new(escaping_body),
        ),
        None,
    );
    let local_closure = expr(
        110,
        HirExpressionKind::Closure(
            vec![],
            None,
            None,
            Box::new(expr(
                111,
                HirExpressionKind::Literal(HirLiteral::Int(1)),
                None,
            )),
        ),
        None,
    );
    let invoke_local = stmt(
        113,
        expr(
            114,
            HirExpressionKind::Call(
                Box::new(expr(115, HirExpressionKind::Path(local_clos_def), None)),
                vec![],
                vec![],
                None,
            ),
            None,
        ),
    );
    let pass_cb = stmt(
        116,
        expr(
            117,
            HirExpressionKind::Call(
                Box::new(expr(118, HirExpressionKind::Path(take_cb_def), None)),
                vec![],
                vec![call_arg(119, HirExpressionKind::Path(cb_def))],
                None,
            ),
            None,
        ),
    );
    let offset_decl = local_stmt(
        120,
        offset_def,
        offset_sym,
        expr(121, HirExpressionKind::Literal(HirLiteral::Int(5)), None),
    );
    let local_decl = local_stmt(112, local_clos_def, local_fn_sym, local_closure);

    let hir = make_module(vec![
        fn_item(1, helper_def.0, helper_sym, vec![], None),
        fn_item(2, dead_def.0, dead_sym, vec![], None),
        fn_item(3, cb_def.0, cb_sym, vec![], None),
        fn_item(4, take_cb_def.0, take_cb_sym, vec![], None),
        fn_item(
            5,
            maker_def.0,
            maker_sym,
            vec![param(base_def.0, base_sym, int_ty)],
            Some(block(
                vec![offset_decl, local_decl, invoke_local, pass_cb],
                Some(escaping_closure),
            )),
        ),
    ]);

    let table = run_facts(&hir, &TypeTable::new(), &Resolver::new(), &interner);
    let maker_owner = DependencyOwner::Function(maker_def);
    let maker_row = table.get(&maker_owner).expect("maker row");
    assert!(
        maker_row.is_complete(),
        "nested closures must not mark parent incomplete"
    );
    assert!(
        maker_row
            .edges_of_kind(DependencyEdgeKind::DirectCall)
            .all(|(e, _)| {
                e.target.local_def != Some(helper_def)
                    && e.target.local_def != Some(cb_def)
                    && e.target.local_def != Some(dead_def)
            })
    );
    assert!(
        maker_row
            .callable_values
            .keys()
            .any(|t| t.local_def == Some(cb_def))
    );
    assert!(
        maker_row
            .callable_values
            .keys()
            .all(|t| t.local_def != Some(take_cb_def))
    );

    let local_nested = DependencyOwner::NestedCallable {
        parent: Box::new(maker_owner.clone()),
        ordinal: 0,
    };
    let escaping_nested = DependencyOwner::NestedCallable {
        parent: Box::new(maker_owner),
        ordinal: 1,
    };
    let constructed: Vec<_> = maker_row
        .edges_of_kind(DependencyEdgeKind::ClosureConstruct)
        .filter_map(|(e, _)| e.target.portable_key.as_deref())
        .collect();
    assert_eq!(constructed, vec!["fn:1::closure:0", "fn:1::closure:1"]);
    let invoked: Vec<_> = maker_row
        .edges_of_kind(DependencyEdgeKind::ClosureInvoke)
        .filter_map(|(e, _)| e.target.portable_key.as_deref())
        .collect();
    assert_eq!(invoked, vec!["fn:1::closure:0"]);

    assert!(
        !table
            .get(&local_nested)
            .expect("local closure")
            .nested_callable
            .as_ref()
            .expect("meta")
            .escapes_immediate_call
    );
    let esc_row = table.get(&escaping_nested).expect("escaping closure");
    assert!(esc_row.is_complete());
    let esc_meta = esc_row.nested_callable.as_ref().expect("meta");
    assert!(esc_meta.escapes_immediate_call);
    assert_eq!(esc_meta.captured_bindings, vec![base_def, offset_def]);
    assert!(
        esc_row
            .edges_of_kind(DependencyEdgeKind::DirectCall)
            .any(|(e, _)| e.target.local_def == Some(helper_def))
    );
}

#[test]
fn records_open_interface_union_param_and_dynamic_binding_dispatch() {
    let mut interner = Interner::new();
    let run_sym = interner.intern("run");
    let impl_a_sym = interner.intern("ImplA");
    let impl_b_sym = interner.intern("ImplB");
    let dead_sym = interner.intern("Dead");
    let param_sym = interner.intern("T");
    let cb_sym = interner.intern("cb");
    let caller_sym = interner.intern("dispatch");

    let (iface_def, a_def, a_run, b_def, b_run, dead_def, dead_run) = (
        DefId(1),
        DefId(2),
        DefId(3),
        DefId(4),
        DefId(5),
        DefId(6),
        DefId(7),
    );
    let (caller_def, closed_union_def, cb_def) = (DefId(20), DefId(21), DefId(22));

    let mut types = TypeTable::new();
    let iface_ty = types.intern(Type::Interface(iface_def));
    let a_ty = types.intern(Type::Struct(a_def));
    let b_ty = types.intern(Type::Struct(b_def));
    let union_closed = types.intern(Type::Union(vec![a_ty, b_ty]));
    let param_ty = types.intern(Type::Param(param_sym));

    let mut resolver = Resolver::new();
    let reg_cb = resolver.register_unbound_symbol(crate::Symbol {
        def_id: cb_def,
        name: cb_sym,
        kind: SymbolKind::Param,
        ty: None,
        mutable: false,
        span: span(),
    });

    let mcall = |id: u32, r_ty: TypeId| {
        stmt(
            id,
            expr(
                id + 1,
                HirExpressionKind::MethodCall(
                    Box::new(expr(
                        id + 2,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        Some(r_ty),
                    )),
                    run_sym,
                    vec![],
                    vec![],
                    None,
                ),
                None,
            ),
        )
    };
    let dyn_call = stmt(
        40,
        expr(
            41,
            HirExpressionKind::Call(
                Box::new(expr(42, HirExpressionKind::Path(reg_cb), None)),
                vec![],
                vec![],
                None,
            ),
            None,
        ),
    );
    let hir = make_module(vec![
        struct_item(
            1,
            a_def.0,
            impl_a_sym,
            vec![(a_run.0, run_sym)],
            vec![iface_def],
        ),
        struct_item(2, b_def.0, impl_b_sym, vec![(b_run.0, run_sym)], vec![]),
        struct_item(3, dead_def.0, dead_sym, vec![(dead_run.0, run_sym)], vec![]),
        fn_item(
            4,
            caller_def.0,
            caller_sym,
            vec![],
            Some(block(
                vec![mcall(10, iface_ty), mcall(20, param_ty), dyn_call],
                None,
            )),
        ),
        fn_item(
            5,
            closed_union_def.0,
            interner.intern("closed_union"),
            vec![],
            Some(block(vec![mcall(30, union_closed)], None)),
        ),
    ]);

    let table = run_facts(&hir, &types, &resolver, &interner);
    let row = table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    assert!(!row.is_complete());
    assert!(row.open_callables.iter().any(|o| {
        matches!(&o.kind, OpenCallableKind::InterfaceDispatch { interface_def, method_name }
            if *interface_def == iface_def && method_name == "run")
            && o.candidates.iter().any(|c| c.local_def == Some(a_run))
            && o.candidates.iter().all(|c| c.local_def != Some(dead_run))
            && !o.reason.is_empty()
    }));
    assert!(row.open_callables.iter().any(|o| matches!(
        &o.kind,
        OpenCallableKind::TypeParamDispatch { param_name, method_name }
            if param_name == "T" && method_name == "run"
    )));
    assert!(row.open_callables.iter().any(|o| matches!(
        &o.kind,
        OpenCallableKind::DynamicFunctionValue { binding } if *binding == Some(reg_cb)
    )));

    let union_row = table
        .get(&DependencyOwner::Function(closed_union_def))
        .expect("closed union row");
    assert!(union_row.is_complete());
    let targets: Vec<_> = union_row
        .edges_of_kind(DependencyEdgeKind::DirectCall)
        .filter_map(|(e, _)| e.target.local_def)
        .collect();
    assert_eq!(targets, vec![a_run, b_run]);
    assert!(!targets.contains(&dead_run));
}

#[test]
fn real_faber_analysis_preserves_function_facts_purity_and_diagnostics() {
    let fixture = crate::test_support::analyze_ok_la(
        r#"
functio failable_leaf() → signatus ⇥ textus {
    iace "boom"
}

functio make_adder(signatus base) → () captura → signatus {
    fixum signatus extra = 1
    redde functio () captura → signatus {
        redde base + extra
    }
}

functio caller(signatus x) → signatus {
    sit _ f ← make_adder(x)
    fac {
        failable_leaf()
    } cape err {
        redde f()
    }
    redde 0
}

incipit {
    caller(1)
}
"#,
    );
    assert!(
        fixture.result.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        fixture.result.diagnostics
    );
    let hir = fixture.result.hir.as_ref().expect("hir");
    let fn_facts = analyze_function_facts(hir, &fixture.result.types);
    let static_defs = crate::passes::callable_discipline::settled_static_defs(
        hir,
        &fixture.result.callable_discipline,
    );
    let deps = run_facts(
        hir,
        &fixture.result.types,
        &fixture.result.resolver,
        &fixture.interner,
    );

    let find_fn = |name: &str| {
        hir.items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if fixture.interner.resolve(f.name) == name => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .expect("function def")
    };
    let (leaf_def, maker_def, caller_def) = (
        find_fn("failable_leaf"),
        find_fn("make_adder"),
        find_fn("caller"),
    );

    assert!(fn_facts.get(leaf_def).expect("leaf fact").may_fail);
    let maker_fact = fn_facts.get(maker_def).expect("maker fact");
    assert!(!maker_fact.may_fail);
    assert_eq!(maker_fact.captures.len(), 2);
    assert!(
        maker_fact
            .captures
            .iter()
            .all(|c| c.mode == CaptureMode::Read)
    );
    assert!(static_defs.contains(&leaf_def));
    assert!(!static_defs.contains(&maker_def));

    let caller_fact = fn_facts.get(caller_def).expect("caller fact");
    assert!(!caller_fact.may_fail);
    assert!(caller_fact.call_edges.contains(&maker_def));

    let maker_row = deps
        .get(&DependencyOwner::Function(maker_def))
        .expect("maker row");
    assert!(maker_row.is_complete());
    let nested_owner = DependencyOwner::NestedCallable {
        parent: Box::new(DependencyOwner::Function(maker_def)),
        ordinal: 0,
    };
    let nested_row = deps.get(&nested_owner).expect("nested closure row");
    assert_eq!(
        nested_row
            .nested_callable
            .as_ref()
            .expect("meta")
            .captured_bindings
            .len(),
        2
    );

    let caller_row = deps
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    let (_, leaf_prov) = caller_row
        .edges_of_kind(DependencyEdgeKind::DirectCall)
        .find(|(e, _)| e.target.local_def == Some(leaf_def))
        .expect("handled call edge in dependency facts");
    assert!(leaf_prov.inside_handled_region);
}
