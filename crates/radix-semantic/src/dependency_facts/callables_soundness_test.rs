//! Soundness regression tests for F03 callable dependency resolution.

use super::*;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceLibraryIdentity,
    InterfaceMethodExport, InterfaceStructExport, InterfaceTypeSnapshot,
};
use crate::qualified_identity::QualifiedIdentityTable;
use crate::{ConversionPair, Primitive, Resolver, Type, TypeId, TypeTable};
use radix_hir::{
    DefId, HirBlock, HirConversionRoute, HirConversionTarget, HirExpression, HirExpressionKind,
    HirFunction, HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral, HirLocal,
    HirLocalSize, HirMethod, HirModule, HirParam, HirParamMode, HirReceiver, HirSpaceDecl,
    HirSpaceMethod, HirStatement, HirStatementKind, HirStruct, LibraryIdentity, LibraryItem,
    LibraryItemKind, LibraryProvider, LibraryRegistry,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{CallablePosture, MemberVisibility, Visibility};
use radix_types::space::SpaceMemberOrigin;
use radix_types::{SpaceDomainSpec, SpaceMethodSpec, SpacePredicateExpr, SpaceRef};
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

fn block(stmts: Vec<HirStatement>) -> HirBlock {
    HirBlock::simple(stmts, None, span())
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
        kind: HirItemKind::Function(Box::new(HirFunction {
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
        })),
        span: span(),
    }
}

fn run(
    hir: &HirModule,
    types: &TypeTable,
    resolver: &Resolver,
    libraries: &LibraryRegistry,
    interner: &Interner,
) -> DependencyFactTable {
    analyze_dependency_facts(&DependencyAnalysisInput {
        hir,
        types,
        resolver,
        libraries,
        qualified_identities: &QualifiedIdentityTable::new(),
        package_import_identities: None,
        interner,
    })
}

#[test]
fn cyclic_alias_union_receiver_fails_closed_without_overflow() {
    let mut interner = Interner::new();
    let method_sym = interner.intern("ping");
    let fn_cycle_def = DefId(1);
    let fn_oob_def = DefId(2);
    let fn_deep_def = DefId(3);

    // Construct a true Alias -> Union([Alias]) cycle via TypeTableSnapshot because
    // TypeTable::intern does not mutate already-interned slots directly.
    let mut types = TypeTable::new();
    let placeholder = types.intern(Type::Primitive(Primitive::Int));
    let alias_ty = types.intern(Type::Alias(DefId(50), placeholder));
    let union_ty = types.intern(Type::Union(vec![alias_ty]));
    let mut snap_json: serde_json::Value =
        serde_json::to_value(types.snapshot()).expect("serialize snapshot");
    snap_json["types"][alias_ty.0 as usize] =
        serde_json::to_value(Type::Alias(DefId(50), union_ty)).expect("alias json");
    let snapshot: crate::types::TypeTableSnapshot =
        serde_json::from_value(snap_json).expect("deserialize snapshot");
    let cyclic_types = TypeTable::from_snapshot(snapshot).expect("rebuild cyclic type table");

    // Deep non-union alias chain exceeding MAX_TYPE_PEEL_DEPTH (64).
    let mut deep_types = TypeTable::new();
    let mut cur = deep_types.intern(Type::Primitive(Primitive::Int));
    for idx in 0..70 {
        cur = deep_types.intern(Type::Alias(DefId(100 + idx), cur));
    }

    let make_call = |id: u32, r_ty: TypeId| {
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
                    method_sym,
                    vec![],
                    vec![],
                    None,
                ),
                None,
            ),
        )
    };

    let hir_cycle = HirModule {
        items: vec![fn_item(
            1,
            fn_cycle_def.0,
            interner.intern("cyc"),
            vec![],
            Some(block(vec![make_call(10, alias_ty)])),
        )],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let table_cycle = run(
        &hir_cycle,
        &cyclic_types,
        &Resolver::new(),
        &LibraryRegistry::default(),
        &interner,
    );
    let cyc_row = table_cycle
        .get(&DependencyOwner::Function(fn_cycle_def))
        .expect("cycle row");
    assert!(!cyc_row.is_complete());
    assert!(cyc_row.open_callables.iter().any(|o| {
        matches!(&o.kind, OpenCallableKind::UnresolvedReceiverMethod { method_name } if method_name == "ping")
            && o.reason.contains("cyclic")
    }));

    let hir_oob_deep = HirModule {
        items: vec![
            fn_item(
                2,
                fn_oob_def.0,
                interner.intern("oob"),
                vec![],
                Some(block(vec![make_call(20, TypeId(9999))])),
            ),
            fn_item(
                3,
                fn_deep_def.0,
                interner.intern("deep"),
                vec![],
                Some(block(vec![make_call(30, cur)])),
            ),
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let table_oob_deep = run(
        &hir_oob_deep,
        &deep_types,
        &Resolver::new(),
        &LibraryRegistry::default(),
        &interner,
    );
    let oob_row = table_oob_deep
        .get(&DependencyOwner::Function(fn_oob_def))
        .expect("oob row");
    assert!(
        oob_row
            .open_callables
            .iter()
            .any(|o| o.reason.contains("out of bounds"))
    );
    let deep_row = table_oob_deep
        .get(&DependencyOwner::Function(fn_deep_def))
        .expect("deep row");
    assert!(
        deep_row
            .open_callables
            .iter()
            .any(|o| o.reason.contains("depth limit"))
    );
}

#[test]
fn intersection_with_intrinsic_stays_open_and_union_preserves_imported_flag() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let list_ty = types.intern(Type::Array(int_ty));

    let mut iface = FileInterface::new();
    iface.identity = Some(InterfaceLibraryIdentity {
        provider: "builtin:norma".to_owned(),
        package: None,
        module_path: vec!["col".to_owned()],
    });
    iface.insert(FileExport {
        name: "Boxed".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: vec![],
            name: "Boxed".to_owned(),
            params: vec![],
            fields: vec![],
            methods: vec![InterfaceMethodExport {
                name: "longitudo".to_owned(),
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
            &BTreeMap::from([("col".to_owned(), iface)]),
            &mut interner,
            &mut types,
            None,
        )
        .expect("import interface");
    let col_sym = interner.intern("col");
    let boxed_sym = interner.intern("Boxed");
    let len_sym = interner.intern("longitudo");
    let boxed_def = resolver
        .imported_file_type_exports(col_sym)
        .into_iter()
        .find(|e| e.member == boxed_sym)
        .expect("Boxed")
        .def_id;
    let boxed_ty = types.intern(Type::Struct(boxed_def));
    let inter_ty = types.intern(Type::Intersection(vec![boxed_ty, list_ty]));
    let union_dup_ty = types.intern(Type::Union(vec![boxed_ty, boxed_ty]));

    let inter_fn = DefId(10);
    let union_fn = DefId(11);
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
                    len_sym,
                    vec![],
                    vec![],
                    None,
                ),
                Some(int_ty),
            ),
        )
    };
    let hir = HirModule {
        items: vec![
            fn_item(
                1,
                inter_fn.0,
                interner.intern("inter"),
                vec![],
                Some(block(vec![mcall(10, inter_ty)])),
            ),
            fn_item(
                2,
                union_fn.0,
                interner.intern("udup"),
                vec![],
                Some(block(vec![mcall(20, union_dup_ty)])),
            ),
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let table = run(
        &hir,
        &types,
        &resolver,
        &LibraryRegistry::default(),
        &interner,
    );

    let inter_row = table
        .get(&DependencyOwner::Function(inter_fn))
        .expect("inter row");
    assert!(
        !inter_row.is_complete(),
        "intersection mixing struct and intrinsic must stay open"
    );
    assert!(inter_row.open_callables.iter().any(|o| matches!(
        &o.kind,
        OpenCallableKind::AggregateReceiverDispatch { shape, .. } if shape == "intersection"
    )));

    let union_row = table
        .get(&DependencyOwner::Function(union_fn))
        .expect("union row");
    assert!(union_row.is_complete());
    assert!(
        union_row
            .edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
            .any(|(e, _)| e.target.member_name.as_deref() == Some("longitudo"))
    );
}

#[test]
fn declared_param_without_resolver_entry_fails_closed_as_indirect_call() {
    let mut interner = Interner::new();
    let caller_def = DefId(1);
    let cb_param = DefId(42);
    let int_ty = TypeTable::new().intern(Type::Primitive(Primitive::Int));
    let param = HirParam {
        def_id: cb_param,
        name: interner.intern("cb"),
        ty: int_ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    };
    let call = stmt(
        10,
        expr(
            11,
            HirExpressionKind::Call(
                Box::new(expr(12, HirExpressionKind::Path(cb_param), None)),
                vec![],
                vec![],
                None,
            ),
            None,
        ),
    );
    let hir = HirModule {
        items: vec![fn_item(
            1,
            caller_def.0,
            interner.intern("call_param"),
            vec![param],
            Some(block(vec![call])),
        )],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let table = run(
        &hir,
        &TypeTable::new(),
        &Resolver::new(),
        &LibraryRegistry::default(),
        &interner,
    );
    let row = table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    assert!(!row.is_complete());
    assert!(row.open_callables.iter().any(|o| matches!(
        &o.kind,
        OpenCallableKind::DynamicFunctionValue { binding } if *binding == Some(cb_param)
    )));
}

#[test]
fn imported_conversion_route_marks_import_used_across_all_sites() {
    let mut interner = Interner::new();
    let mod_path = interner.intern("norma:conv");
    let conv_a_sym = interner.intern("conv_a");
    let conv_b_sym = interner.intern("conv_b");
    let conv_c_sym = interner.intern("conv_c");
    let conv_a = DefId(10);
    let conv_b = DefId(11);
    let conv_c = DefId(12);
    let caller_def = DefId(20);
    let target_fn = DefId(21);
    let dummy_s = DefId(30);

    let mut types = TypeTable::new();
    let src_ty = types.intern(Type::Primitive(Primitive::Int));
    let dst_ty = types.intern(Type::Primitive(Primitive::Float));
    let mut resolver = Resolver::new();
    assert!(
        resolver
            .register_user_conversion(ConversionPair::new(src_ty, dst_ty), conv_c, span())
            .is_ok()
    );

    let mut libraries = LibraryRegistry::default();
    let identity = LibraryIdentity {
        provider: LibraryProvider::Builtin("norma".to_owned()),
        module_path: vec!["conv".to_owned()],
    };
    for (def, name) in [(conv_a, "conv_a"), (conv_b, "conv_b"), (conv_c, "conv_c")] {
        libraries.items.insert(
            def,
            LibraryItem {
                def_id: def,
                identity: identity.clone(),
                exported_name: name.to_owned(),
                kind: LibraryItemKind::Function,
                is_failable: false,
                is_async: false,
                rust_runtime_type: None,
                elide_rust_decl: false,
            },
        );
    }

    let import_decl = HirItem {
        id: HirId(1),
        def_id: DefId(1),
        annotations: vec![],
        kind: HirItemKind::Import(HirImport {
            path: mod_path,
            visibility: Visibility::Private,
            items: vec![
                HirImportItem {
                    def_id: conv_a,
                    name: conv_a_sym,
                    alias: None,
                },
                HirImportItem {
                    def_id: conv_b,
                    name: conv_b_sym,
                    alias: None,
                },
                HirImportItem {
                    def_id: conv_c,
                    name: conv_c_sym,
                    alias: None,
                },
            ],
            selective: true,
            target: None,
        }),
        span: span(),
    };
    let s1 = stmt(
        10,
        expr(
            11,
            HirExpressionKind::Conversion {
                source: Box::new(expr(
                    12,
                    HirExpressionKind::Literal(HirLiteral::Int(1)),
                    Some(src_ty),
                )),
                target: HirConversionTarget::Type(dst_ty),
                params: vec![],
                recovery: None,
                route: Some(HirConversionRoute::Function {
                    def_id: conv_a,
                    failable: false,
                }),
                implicit: None,
            },
            Some(dst_ty),
        ),
    );
    let s2 = stmt(
        13,
        expr(
            14,
            HirExpressionKind::Call(
                Box::new(expr(15, HirExpressionKind::Path(target_fn), None)),
                vec![],
                vec![],
                Some(conv_b),
            ),
            None,
        ),
    );
    let s3 = stmt(
        16,
        expr(
            17,
            HirExpressionKind::ConversionAssign {
                target: Box::new(expr(18, HirExpressionKind::Path(dummy_s), Some(dst_ty))),
                source: Box::new(expr(
                    19,
                    HirExpressionKind::Literal(HirLiteral::Int(2)),
                    Some(src_ty),
                )),
                recovery: None,
                params: vec![],
            },
            Some(dst_ty),
        ),
    );
    let struct_decl = HirItem {
        id: HirId(2),
        def_id: dummy_s,
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern("Dummy"),
            type_params: vec![],
            fields: vec![],
            methods: vec![HirMethod {
                def_id: DefId(31),
                func: HirFunction {
                    name: interner.intern("noop"),
                    type_params: vec![],
                    params: vec![],
                    cli_args: None,
                    ret_ty: None,
                    err_ty: None,
                    body: None,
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
                },
                annotations: vec![],
                receiver: HirReceiver::Ref,
                span: span(),
            }],
            implements: vec![],
        }),
        span: span(),
    };
    let hir = HirModule {
        items: vec![
            import_decl,
            struct_decl,
            fn_item(3, target_fn.0, interner.intern("t"), vec![], None),
            fn_item(
                4,
                caller_def.0,
                interner.intern("c"),
                vec![],
                Some(block(vec![s1, s2, s3])),
            ),
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let table = run(&hir, &types, &resolver, &libraries, &interner);
    let row = table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    for conv in [conv_a, conv_b, conv_c] {
        assert!(
            row.edges_of_kind(DependencyEdgeKind::ConversionCall)
                .any(|(e, _)| e.target.local_def == Some(conv))
        );
        assert!(
            row.edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
                .any(|(e, _)| e.target.local_def == Some(conv))
        );
    }
    assert!(
        table.unused_imports().is_empty(),
        "live imported conversions must not be unused: {:?}",
        table.unused_imports()
    );
}

#[test]
fn intrinsic_only_owner_is_not_verified_empty() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let list_ty = types.intern(Type::Array(int_ty));
    let len_sym = interner.intern("longitudo");
    let fn_def = DefId(1);

    let call = stmt(
        10,
        expr(
            11,
            HirExpressionKind::MethodCall(
                Box::new(expr(12, HirExpressionKind::Array(vec![]), Some(list_ty))),
                len_sym,
                vec![],
                vec![],
                None,
            ),
            Some(int_ty),
        ),
    );
    let hir = HirModule {
        items: vec![fn_item(
            1,
            fn_def.0,
            interner.intern("intrinsic_only"),
            vec![],
            Some(block(vec![call])),
        )],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let table = run(
        &hir,
        &types,
        &Resolver::new(),
        &LibraryRegistry::default(),
        &interner,
    );
    let owner = DependencyOwner::Function(fn_def);
    let row = table.get(&owner).expect("owner row");
    assert!(row.is_complete());
    assert!(row.edges.is_empty());
    assert!(row.type_demands.is_empty());
    assert_eq!(row.intrinsic_calls.len(), 1);
    assert!(!row.is_verified_empty());
    assert!(!table.is_verified_empty(&owner));
}

#[test]
fn space_methods_reset_type_projector_and_stay_off_space_declaration() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let shared_struct = DefId(50);
    let shared_ty = types.intern(Type::Struct(shared_struct));
    let space_def = DefId(60);
    let m1_def = DefId(61);
    let m2_def = DefId(62);
    let m1_sym = interner.intern("first_metric");
    let m2_sym = interner.intern("second_metric");

    let space_item = HirItem {
        id: HirId(1),
        def_id: space_def,
        annotations: vec![],
        kind: HirItemKind::Space(HirSpaceDecl {
            name: interner.intern("Grid"),
            type_params: vec![],
            witness_kinds: vec![],
            value_params: vec![],
            derived: None,
            axes: vec![],
            axis_lookup: Default::default(),
            constraints: vec![],
            methods: vec![
                HirSpaceMethod {
                    def_id: m1_def,
                    name: m1_sym,
                    annotations: vec![],
                    ret_ty: shared_ty,
                    body: expr(
                        10,
                        HirExpressionKind::Literal(HirLiteral::Int(1)),
                        Some(shared_ty),
                    ),
                    axis_deps: vec![],
                    span: span(),
                },
                HirSpaceMethod {
                    def_id: m2_def,
                    name: m2_sym,
                    annotations: vec![],
                    ret_ty: shared_ty,
                    body: expr(
                        11,
                        HirExpressionKind::Literal(HirLiteral::Int(2)),
                        Some(shared_ty),
                    ),
                    axis_deps: vec![],
                    span: span(),
                },
            ],
            method_lookup: [(m1_sym, m1_def), (m2_sym, m2_def)].into_iter().collect(),
        }),
        span: span(),
    };
    let hir = HirModule {
        items: vec![space_item],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let table = run(
        &hir,
        &types,
        &Resolver::new(),
        &LibraryRegistry::default(),
        &interner,
    );

    // Space declaration itself must not absorb method return or body type demands.
    let decl_row = table
        .get(&DependencyOwner::Declaration(space_def))
        .expect("space decl row");
    assert!(decl_row.is_verified_empty());

    // Both space methods must independently record signature and runtime layout demands
    // for the shared TypeId (proving projector reset between methods).
    for m_def in [m1_def, m2_def] {
        let row = table
            .get(&DependencyOwner::Method {
                owner_type: space_def,
                method: m_def,
            })
            .expect("space method row");
        assert!(row.is_complete());
        assert!(row.type_demands.iter().any(|f| {
            f.target.local_def == Some(shared_struct) && f.role == TypeDemandRole::TypeSignature
        }));
        assert!(row.type_demands.iter().any(|f| {
            f.target.local_def == Some(shared_struct) && f.role == TypeDemandRole::RuntimeLayout
        }));
    }
}

#[test]
fn short_circuit_closures_preserve_signature_and_expr_types_and_capture_escape() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (p1_d, r1_d, e1_d, f1_d) = (DefId(101), DefId(102), DefId(103), DefId(104));
    let (p2_d, r2_d, e2_d, f2_d) = (DefId(111), DefId(112), DefId(113), DefId(114));
    let p1_ty = types.intern(Type::Struct(p1_d));
    let r1_ty = types.intern(Type::Struct(r1_d));
    let e1_ty = types.intern(Type::Struct(e1_d));
    let f1_ty = types.intern(Type::Struct(f1_d));
    let p2_ty = types.intern(Type::Struct(p2_d));
    let r2_ty = types.intern(Type::Struct(r2_d));
    let e2_ty = types.intern(Type::Struct(e2_d));
    let f2_ty = types.intern(Type::Struct(f2_d));

    let fn_def = DefId(1);
    let local_f = DefId(20);
    let x_sym = interner.intern("x");
    let y_sym = interner.intern("y");

    let make_param = |def_id: DefId, name: Symbol, ty: TypeId| HirParam {
        def_id,
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    };

    // (1) Immutable local closure binding `let f = (x: P1) -> R1 ? E1 { 1 }`.
    let local_closure_stmt = HirStatement {
        id: HirId(10),
        kind: HirStatementKind::Local(HirLocal {
            def_id: local_f,
            name: interner.intern("f"),
            ty: None,
            init: Some(expr(
                11,
                HirExpressionKind::Closure(
                    vec![make_param(DefId(21), x_sym, p1_ty)],
                    Some(r1_ty),
                    Some(e1_ty),
                    Box::new(expr(
                        12,
                        HirExpressionKind::Literal(HirLiteral::Int(1)),
                        None,
                    )),
                ),
                Some(f1_ty),
            )),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    };

    // (2) Inner closure capturing `f` must flip `f.nested_callable.escapes_immediate_call`.
    let capturing_closure_stmt = stmt(
        20,
        expr(
            21,
            HirExpressionKind::Closure(
                vec![],
                None,
                None,
                Box::new(expr(22, HirExpressionKind::Path(local_f), None)),
            ),
            None,
        ),
    );

    // (3) Immediately-invoked closure `((y: P2) -> R2 ? E2 { 2 })()`.
    let iife_stmt = stmt(
        30,
        expr(
            31,
            HirExpressionKind::Call(
                Box::new(expr(
                    32,
                    HirExpressionKind::Closure(
                        vec![make_param(DefId(22), y_sym, p2_ty)],
                        Some(r2_ty),
                        Some(e2_ty),
                        Box::new(expr(
                            33,
                            HirExpressionKind::Literal(HirLiteral::Int(2)),
                            None,
                        )),
                    ),
                    Some(f2_ty),
                )),
                vec![],
                vec![],
                None,
            ),
            None,
        ),
    );

    let hir = HirModule {
        items: vec![fn_item(
            1,
            fn_def.0,
            interner.intern("host"),
            vec![],
            Some(block(vec![
                local_closure_stmt,
                capturing_closure_stmt,
                iife_stmt,
            ])),
        )],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let table = run(
        &hir,
        &types,
        &Resolver::new(),
        &LibraryRegistry::default(),
        &interner,
    );
    let host_owner = DependencyOwner::Function(fn_def);
    let host_row = table.get(&host_owner).expect("host row");

    // Parent keeps both closure expression types (RuntimeLayout) and signatures (TypeSignature).
    for expected in [f1_d, f2_d] {
        assert!(
            host_row.type_demands.iter().any(|f| {
                f.target.local_def == Some(expected) && f.role == TypeDemandRole::RuntimeLayout
            }),
            "missing closure expr.ty {expected:?} on parent"
        );
    }
    for expected in [p1_d, r1_d, e1_d, p2_d, r2_d, e2_d] {
        assert!(
            host_row.type_demands.iter().any(|f| {
                f.target.local_def == Some(expected) && f.role == TypeDemandRole::TypeSignature
            }),
            "missing closure signature type {expected:?} on parent"
        );
    }

    // Closure 0 (`f`) keeps its full signature and was marked escaping by closure 1's capture.
    let cl0 = table
        .get(&DependencyOwner::NestedCallable {
            parent: Box::new(host_owner.clone()),
            ordinal: 0,
        })
        .expect("closure 0");
    assert!(
        cl0.nested_callable
            .as_ref()
            .expect("cl0 meta")
            .escapes_immediate_call,
        "capturing a known local closure in an inner closure must mark it escaping"
    );
    for expected in [p1_d, r1_d, e1_d] {
        assert!(cl0.type_demands.iter().any(|f| {
            f.target.local_def == Some(expected) && f.role == TypeDemandRole::TypeSignature
        }));
    }

    // Closure 2 (IIFE) keeps its full signature and remains non-escaping.
    let cl2 = table
        .get(&DependencyOwner::NestedCallable {
            parent: Box::new(host_owner),
            ordinal: 2,
        })
        .expect("closure 2");
    assert!(
        !cl2.nested_callable
            .as_ref()
            .expect("cl2 meta")
            .escapes_immediate_call
    );
    for expected in [p2_d, r2_d, e2_d] {
        assert!(cl2.type_demands.iter().any(|f| {
            f.target.local_def == Some(expected) && f.role == TypeDemandRole::TypeSignature
        }));
    }
}

#[test]
fn imported_point_space_method_preserves_imported_provenance() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let space_def = DefId(70);
    let method_def = DefId(71);
    let area_sym = interner.intern("area");
    let caller_def = DefId(1);

    types.register_space_domain(
        space_def,
        SpaceDomainSpec {
            space_def_id: space_def,
            type_param_names: vec![],
            axes: vec![],
            methods: vec![SpaceMethodSpec {
                def_id: method_def,
                origin: Some(SpaceMemberOrigin {
                    provider: "builtin:norma".to_owned(),
                    package: None,
                    module_path: vec!["geo".to_owned()],
                    space: "Grid".to_owned(),
                    member: "area".to_owned(),
                }),
                name: area_sym,
                order: 0,
                return_ty: int_ty,
                axis_deps: vec![],
                size_bindings: vec![],
            }],
            predicate: SpacePredicateExpr::bool(true),
        },
    );
    let pt_ty = types.intern(Type::Point(SpaceRef::Named(space_def)));

    let call_stmt = stmt(
        10,
        expr(
            11,
            HirExpressionKind::MethodCall(
                Box::new(expr(
                    12,
                    HirExpressionKind::Literal(HirLiteral::Int(0)),
                    Some(pt_ty),
                )),
                area_sym,
                vec![],
                vec![],
                None,
            ),
            Some(int_ty),
        ),
    );
    let hir = HirModule {
        items: vec![fn_item(
            1,
            caller_def.0,
            interner.intern("caller"),
            vec![],
            Some(block(vec![call_stmt])),
        )],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let table = run(
        &hir,
        &types,
        &Resolver::new(),
        &LibraryRegistry::default(),
        &interner,
    );
    let row = table
        .get(&DependencyOwner::Function(caller_def))
        .expect("caller row");
    assert!(row.is_complete());

    let expected_module = DependencyModuleKey::Library {
        provider: "builtin:norma".to_owned(),
        package: None,
        module_path: vec!["geo".to_owned()],
    };
    assert!(
        row.edges_of_kind(DependencyEdgeKind::DirectCall)
            .any(|(e, _)| {
                e.target.module == expected_module
                    && e.target.local_def == Some(method_def)
                    && e.target.member_name.as_deref() == Some("area")
                    && e.target.decl_kind.as_deref() == Some("space_method")
            })
    );
    assert!(
        row.edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
            .any(|(e, _)| {
                e.target.module == expected_module && e.target.local_def == Some(method_def)
            })
    );
}
