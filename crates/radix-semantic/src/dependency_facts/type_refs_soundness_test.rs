//! Regression tests for review findings on per-owner type dependency facts.

use super::*;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceLibraryIdentity, InterfaceStructExport,
};
use crate::qualified_identity::{QualifiedDeclKind, QualifiedIdentity, QualifiedIdentityTable};
use crate::{Resolver, TypeTable};
use radix_hir::{
    DefId, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirField, HirFunction, HirId,
    HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirModule,
    HirParam, HirParamMode, HirShapedConversion, HirStatement, HirStatementKind, HirStruct,
    LibraryBinding, LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider,
    LibraryRegistry,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{CallablePosture, Visibility};
use radix_types::{
    ContractRef, FuncSig, GenericParamDescriptor, GenericParamSort, SemanticGenericParamDefault,
    Type, TypeId, TypeParamConstraint, TypeTableSnapshot,
};
use std::collections::{BTreeMap, BTreeSet};

fn s() -> Span {
    Span::new(0, 0)
}

fn ex(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        span: s(),
        ty,
    }
}

fn lit(id: u32, n: u64, ty: Option<TypeId>) -> HirExpression {
    ex(id, HirExpressionKind::Literal(HirLiteral::Int(n)), ty)
}

fn blk(stmts: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock::simple(stmts, tail.map(Box::new), s())
}

fn bfn(name: Symbol) -> HirFunction {
    HirFunction {
        name,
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
    }
}

fn fn_item(id: u32, def: u32, func: HirFunction) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(func)),
        span: s(),
    }
}

fn module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn lib_id(provider: &str, path: &[&str]) -> LibraryIdentity {
    LibraryIdentity {
        provider: LibraryProvider::Builtin(provider.to_owned()),
        module_path: path.iter().map(|p| (*p).to_owned()).collect(),
    }
}

fn reg_struct(
    libs: &mut LibraryRegistry,
    qual: &mut QualifiedIdentityTable,
    def: DefId,
    id: &LibraryIdentity,
    name: &str,
) {
    libs.items.insert(
        def,
        LibraryItem {
            def_id: def,
            identity: id.clone(),
            exported_name: name.to_owned(),
            kind: LibraryItemKind::Struct,
            is_failable: false,
            is_async: false,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
    qual.insert(
        def,
        QualifiedIdentity::from_library_identity(id, name, QualifiedDeclKind::Struct),
    );
}

fn run_with(
    hir: &HirModule,
    types: &TypeTable,
    resolver: &Resolver,
    libs: &LibraryRegistry,
    qual: &QualifiedIdentityTable,
    interner: &Interner,
) -> DependencyFactTable {
    analyze_dependency_facts(&DependencyAnalysisInput {
        hir,
        types,
        resolver,
        libraries: libs,
        qualified_identities: qual,
        package_import_identities: None,
        interner,
    })
}

fn role_defs(row: &OwnerDependencyRow, role: TypeDemandRole) -> BTreeSet<u32> {
    row.type_demands_with_role(role)
        .filter_map(|f| f.target.local_def.map(|d| d.0))
        .collect()
}

fn all_defs(row: &OwnerDependencyRow) -> BTreeSet<u32> {
    row.iter_type_demands()
        .filter_map(|f| f.target.local_def.map(|d| d.0))
        .collect()
}

#[test]
fn unused_imports_counts_type_only_selective_and_reexport_uses() {
    let mut interner = Interner::new();
    let mod_path = interner.intern("norma:types");
    let ns_path = interner.intern("norma:hub");
    let ns_sym = interner.intern("hub");
    let sig_sym = interner.intern("SigOnly");
    let body_sym = interner.intern("BodyOnly");
    let unused_sym = interner.intern("UnusedType");
    let reexp_sym = interner.intern("ReexpType");
    let f_sym = interner.intern("consumer");
    let p_sym = interner.intern("p");
    let v_sym = interner.intern("v");

    let (ns_def, sig_def, body_def, unused_def, reexp_def, f_def) = (
        DefId(10),
        DefId(11),
        DefId(12),
        DefId(13),
        DefId(14),
        DefId(20),
    );
    let mut types = TypeTable::new();
    let sig_ty = types.intern(Type::Struct(sig_def));
    let body_ty = types.intern(Type::Struct(body_def));

    let id = lib_id("norma", &["types"]);
    let hub_id = lib_id("norma", &["hub"]);
    let mut libs = LibraryRegistry::default();
    let mut qual = QualifiedIdentityTable::new();
    libs.bindings.insert(
        ns_def,
        LibraryBinding {
            local_def_id: ns_def,
            identity: hub_id,
            rust_runtime_module: None,
            rust_runtime_methods: BTreeMap::new(),
        },
    );
    libs.reexports
        .insert((ns_def, "ReexpType".to_owned()), "norma:target".to_owned());
    libs.reexports.insert(
        (ns_def, "UnusedReexp".to_owned()),
        "norma:unused_target".to_owned(),
    );
    reg_struct(&mut libs, &mut qual, sig_def, &id, "SigOnly");
    reg_struct(&mut libs, &mut qual, body_def, &id, "BodyOnly");
    reg_struct(&mut libs, &mut qual, unused_def, &id, "UnusedType");

    let mut f = bfn(f_sym);
    f.params.push(HirParam {
        def_id: DefId(30),
        name: p_sym,
        ty: sig_ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: s(),
    });
    f.body = Some(blk(
        vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(31),
                name: v_sym,
                ty: Some(body_ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: s(),
        }],
        None,
    ));

    let mut table = run_with(
        &module(vec![
            HirItem {
                id: HirId(2),
                def_id: DefId(2),
                annotations: vec![],
                kind: HirItemKind::Import(HirImport {
                    path: mod_path,
                    visibility: Visibility::Private,
                    items: vec![
                        HirImportItem {
                            def_id: sig_def,
                            name: sig_sym,
                            alias: None,
                        },
                        HirImportItem {
                            def_id: body_def,
                            name: body_sym,
                            alias: None,
                        },
                        HirImportItem {
                            def_id: unused_def,
                            name: unused_sym,
                            alias: None,
                        },
                    ],
                    selective: true,
                    target: None,
                }),
                span: s(),
            },
            HirItem {
                id: HirId(3),
                def_id: DefId(3),
                annotations: vec![],
                kind: HirItemKind::Import(HirImport {
                    path: ns_path,
                    visibility: Visibility::Private,
                    items: vec![HirImportItem {
                        def_id: ns_def,
                        name: ns_sym,
                        alias: Some(ns_sym),
                    }],
                    selective: false,
                    target: None,
                }),
                span: s(),
            },
            fn_item(4, f_def.0, f),
        ]),
        &types,
        &Resolver::new(),
        &libs,
        &qual,
        &interner,
    );

    // Inject a type-only re-export edge (no ImportedMemberUse) to verify re-export matching.
    let row = table.entry_row(DependencyOwner::Function(f_def));
    row.record_namespace_binding_use(ns_def);
    row.insert_edge(
        DependencyEdge {
            target: DependencyTarget {
                module: DependencyModuleKey::Specifier("norma:target".to_owned()),
                local_def: Some(reexp_def),
                portable_key: Some("spec::norma:target::ReexpType".to_owned()),
                decl_kind: Some("struct".to_owned()),
                member_name: Some("ReexpType".to_owned()),
                namespace_binding: Some(ns_def),
            },
            kind: DependencyEdgeKind::TypeRef,
            phase: DependencyPhase::CompileTime,
        },
        false,
    );

    let unused_names: BTreeSet<_> = table
        .unused_imports()
        .into_iter()
        .map(|d| d.exported_name.as_str())
        .collect();
    assert!(!unused_names.contains("SigOnly"));
    assert!(!unused_names.contains("BodyOnly"));
    assert!(!unused_names.contains("ReexpType"));
    assert!(unused_names.contains("UnusedType"));
    assert!(unused_names.contains("UnusedReexp"));
    let _ = reexp_sym;
    assert!(
        table
            .get(&DependencyOwner::Function(f_def))
            .expect("row")
            .edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
            .next()
            .is_none(),
        "type-only references must never emit ImportedMemberUse"
    );
}

#[test]
fn func_sig_type_params_are_traversed() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("takes_cb");
    let t_sym = interner.intern("T");
    let (default_d, oneof_d, contract_d, bound_arg_d, ret_d) =
        (DefId(10), DefId(11), DefId(12), DefId(13), DefId(14));
    let mut types = TypeTable::new();
    let default_ty = types.intern(Type::Struct(default_d));
    let oneof_ty = types.intern(Type::Struct(oneof_d));
    let bound_arg_ty = types.intern(Type::Struct(bound_arg_d));
    let ret_ty = types.intern(Type::Struct(ret_d));

    let fn_ty = types.intern(Type::Func(FuncSig {
        type_params: vec![
            GenericParamDescriptor {
                name: t_sym,
                sort: GenericParamSort::Type,
                constraint: TypeParamConstraint::Implements(vec![ContractRef {
                    contract: contract_d,
                    args: vec![bound_arg_ty],
                }]),
                default: Some(SemanticGenericParamDefault::Type(default_ty)),
                domain: None,
            },
            GenericParamDescriptor {
                name: t_sym,
                sort: GenericParamSort::Type,
                constraint: TypeParamConstraint::OneOf(vec![oneof_ty]),
                default: None,
                domain: None,
            },
        ],
        params: vec![],
        ret: ret_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    let mut f = bfn(f_sym);
    f.ret_ty = Some(fn_ty);
    let table = run_with(
        &module(vec![fn_item(1, 1, f)]),
        &types,
        &Resolver::new(),
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );
    let row = table
        .get(&DependencyOwner::Function(DefId(1)))
        .expect("row");
    assert_eq!(
        role_defs(row, TypeDemandRole::TypeSignature),
        BTreeSet::from([default_d.0, oneof_d.0, contract_d.0, bound_arg_d.0, ret_d.0])
    );
}

#[test]
fn remapped_file_interface_nominal_resolves_to_owning_module() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();

    let mut iface = FileInterface::new();
    iface.identity = Some(InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("acme".to_owned()),
        module_path: vec!["models".to_owned()],
    });
    iface.insert(FileExport {
        name: "Widget".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            name: "Widget".to_owned(),
            params: vec![],
            fields: vec![],
            methods: vec![],
            implements: vec![],
            is_json: false,
            annotation_contract: None,
        }),
    });

    let skipped = resolver
        .set_file_interfaces_from_snapshots(
            &BTreeMap::from([("models".to_owned(), iface)]),
            &mut interner,
            &mut types,
        )
        .expect("install file interface");
    assert!(skipped.is_empty());

    let ns_sym = interner.intern("models");
    let widget_sym = interner.intern("Widget");
    let widget_def = resolver
        .namespace_file_type_def(ns_sym, widget_sym)
        .expect("Widget installed");
    let widget_ty = types.intern(Type::Struct(widget_def));

    let f_sym = interner.intern("use_widget");
    let mut f = bfn(f_sym);
    f.ret_ty = Some(widget_ty);
    let table = run_with(
        &module(vec![fn_item(1, 50, f)]),
        &types,
        &resolver,
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );
    let fact = table
        .get(&DependencyOwner::Function(DefId(50)))
        .expect("row")
        .type_demands_with_role(TypeDemandRole::TypeSignature)
        .next()
        .expect("widget fact");
    assert_eq!(fact.target.local_def, Some(widget_def));
    assert_eq!(
        fact.target.module,
        DependencyModuleKey::Library {
            provider: "package".to_owned(),
            package: Some("acme".to_owned()),
            module_path: vec!["models".to_owned()],
        }
    );
    assert_eq!(
        fact.target.portable_key.as_deref(),
        Some("package::acme::models::Widget")
    );
    assert_eq!(fact.target.decl_kind.as_deref(), Some("struct"));
    assert_eq!(fact.target.member_name.as_deref(), Some("Widget"));
}

#[test]
fn shaped_conversion_handled_provenance_comptime_override_and_cycle_entry_order() {
    let mut interner = Interner::new();
    let (f_sym, s_sym, fld_sym) = (
        interner.intern("mix"),
        interner.intern("S"),
        interner.intern("f"),
    );
    let (elem_d, prov_d, ct_d, c1, c2, c3) = (
        DefId(100),
        DefId(101),
        DefId(102),
        DefId(110),
        DefId(111),
        DefId(112),
    );
    let mut t = TypeTable::new();
    let elem_ty = t.intern(Type::Struct(elem_d));
    let prov_ty = t.intern(Type::Struct(prov_d));
    let ct_ty = t.intern(Type::Struct(ct_d));
    let prim_i = t.intern(Type::Primitive(radix_types::Primitive::Int));

    // Build 3-node cycle: c1 -> c2 -> c3 -> c1.
    let base = t.type_count() as u32;
    let (t1, t2, t3) = (TypeId(base), TypeId(base + 1), TypeId(base + 2));
    let mut raw = t.types().to_vec();
    raw.extend([
        Type::Alias(c1, t2),
        Type::Alias(c2, t3),
        Type::Alias(c3, t1),
    ]);
    let types = TypeTable::from_snapshot(TypeTableSnapshot::from_parts(
        raw,
        vec![],
        None,
        0,
        0,
        false,
    ))
    .expect("cycle snapshot");

    // 1. ShapedConversion target_element + inside/outside handled provenance for same (ty, role).
    let mut f = bfn(f_sym);
    f.body = Some(blk(
        vec![
            HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(ex(
                    2,
                    HirExpressionKind::ShapedConversion(HirShapedConversion {
                        source: Box::new(lit(3, 0, None)),
                        target_element: elem_ty,
                        params: vec![],
                        recovery: None,
                        operator_span: s(),
                        span: s(),
                    }),
                    None,
                )),
                span: s(),
            },
            HirStatement {
                id: HirId(4),
                kind: HirStatementKind::Expr(ex(
                    5,
                    HirExpressionKind::Handled {
                        body: blk(vec![], Some(lit(6, 1, Some(prov_ty)))),
                        catch: Box::new(HirCatch {
                            binding_def_id: DefId(900),
                            binding_name: f_sym,
                            binding_ty: None,
                            body: blk(vec![], None),
                            span: s(),
                        }),
                    },
                    None,
                )),
                span: s(),
            },
            HirStatement {
                id: HirId(7),
                kind: HirStatementKind::Expr(lit(8, 2, Some(prov_ty))),
                span: s(),
            },
        ],
        None,
    ));

    // 2. Comptime inside struct field DefaultInit clears override to CompileTimeType.
    let s_item = HirItem {
        id: HirId(20),
        def_id: DefId(200),
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name: s_sym,
            type_params: vec![],
            fields: vec![HirField {
                def_id: DefId(201),
                name: fld_sym,
                ty: prim_i,
                modifier: None,
                sponte: true,
                annotations: vec![],
                init: Some(ex(
                    21,
                    HirExpressionKind::Comptime(Box::new(lit(22, 3, Some(ct_ty)))),
                    None,
                )),
                span: s(),
            }],
            methods: vec![],
            implements: vec![],
        }),
        span: s(),
    };

    let table = run_with(
        &module(vec![fn_item(1, 50, f), s_item]),
        &types,
        &Resolver::new(),
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );
    let f_row = table.get(&DependencyOwner::Function(DefId(50))).expect("f");
    assert!(
        role_defs(f_row, TypeDemandRole::RuntimeLayout).contains(&elem_d.0),
        "ShapedConversion target_element must be recorded"
    );
    let prov = f_row
        .edges_of_kind(DependencyEdgeKind::TypeLayout)
        .find(|(e, _)| e.target.local_def == Some(prov_d))
        .expect("prov edge")
        .1;
    assert!(prov.inside_handled_region && prov.outside_handled_region);

    let s_row = table
        .get(&DependencyOwner::Declaration(DefId(200)))
        .expect("s");
    assert_eq!(
        role_defs(s_row, TypeDemandRole::CompileTimeType),
        BTreeSet::from([ct_d.0])
    );
    assert!(!role_defs(s_row, TypeDemandRole::DefaultInit).contains(&ct_d.0));

    // 3. Query 3-node cycle from each entry node in separate runs/caches.
    let expected_cycle = BTreeSet::from([c1.0, c2.0, c3.0]);
    for entry_ty in [t1, t2, t3] {
        let mut cf = bfn(f_sym);
        cf.ret_ty = Some(entry_ty);
        let ctable = run_with(
            &module(vec![fn_item(1, 77, cf)]),
            &types,
            &Resolver::new(),
            &LibraryRegistry::default(),
            &QualifiedIdentityTable::new(),
            &interner,
        );
        let crow = ctable
            .get(&DependencyOwner::Function(DefId(77)))
            .expect("cycle row");
        assert!(crow.is_complete());
        assert_eq!(all_defs(crow), expected_cycle);
    }
}
