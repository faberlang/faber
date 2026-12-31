//! Tests for memoized per-owner type dependencies and demand-role distinctions.

use super::*;
use crate::qualified_identity::{QualifiedDeclKind, QualifiedIdentity, QualifiedIdentityTable};
use crate::{Resolver, TypeTable};
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirCatch, HirConversionRoute, HirConversionTarget, HirEnum,
    HirExpression, HirExpressionKind, HirField, HirFunction, HirId, HirImport, HirImportItem,
    HirInterface, HirInterfaceMethod, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize,
    HirMatchArm, HirMethod, HirModule, HirParam, HirParamMode, HirPattern, HirPatternFamily,
    HirReceiver, HirSchema, HirSchemaColumn, HirSpaceDecl, HirSpaceExpr, HirSpaceExprKind,
    HirStatement, HirStatementKind, HirStruct, HirTypeAlias, HirTypeParam, HirTypeParamConstraint,
    HirVariant, HirVariantField, LibraryBinding, LibraryIdentity, LibraryItem, LibraryItemKind,
    LibraryProvider, LibraryRegistry,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{CallablePosture, GenericParamKind, SpaceBinOp, Visibility};
use radix_types::{
    AppliedArg, ContractRef, FuncSig, ParamType, SemanticGenericParamDefault, SemanticParamMode,
    SpaceRef, Type, TypeId, TypeTableSnapshot,
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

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

fn arg(e: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: e,
        span: s(),
    }
}

fn prm(def: u32, name: Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id: DefId(def),
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: s(),
    }
}

fn loc(
    id: u32,
    def: u32,
    name: Symbol,
    ty: Option<TypeId>,
    init: Option<HirExpression>,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def),
            name,
            ty,
            init,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: s(),
    }
}

fn estmt(id: u32, e: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(e),
        span: s(),
    }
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

fn item(id: u32, def: u32, kind: HirItemKind) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id: DefId(def),
        annotations: vec![],
        kind,
        span: s(),
    }
}

fn fn_item(id: u32, def: u32, func: HirFunction) -> HirItem {
    item(id, def, HirItemKind::Function(Box::new(func)))
}

fn imp_item(id: u32, path: Symbol, items: Vec<HirImportItem>, selective: bool) -> HirItem {
    item(
        id,
        id,
        HirItemKind::Import(HirImport {
            path,
            visibility: Visibility::Private,
            items,
            selective,
            target: None,
        }),
    )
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

fn reg_item(
    libs: &mut LibraryRegistry,
    qual: &mut QualifiedIdentityTable,
    def: DefId,
    id: &LibraryIdentity,
    name: &str,
    lk: LibraryItemKind,
    qk: QualifiedDeclKind,
) {
    libs.items.insert(
        def,
        LibraryItem {
            def_id: def,
            identity: id.clone(),
            exported_name: name.to_owned(),
            kind: lk,
            is_failable: false,
            is_async: false,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
    qual.insert(def, QualifiedIdentity::from_library_identity(id, name, qk));
}

fn run(
    hir: &HirModule,
    types: &TypeTable,
    libs: &LibraryRegistry,
    qual: &QualifiedIdentityTable,
    interner: &Interner,
) -> DependencyFactTable {
    analyze_dependency_facts(&DependencyAnalysisInput {
        hir,
        types,
        resolver: &Resolver::new(),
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

fn arm(pattern: HirPattern, body_id: u32) -> HirMatchArm {
    HirMatchArm {
        patterns: vec![pattern],
        body: ex(body_id, HirExpressionKind::Block(blk(vec![], None)), None),
        span: s(),
    }
}

fn tp(
    def: u32,
    name: Symbol,
    constraint: HirTypeParamConstraint,
    default: Option<TypeId>,
) -> HirTypeParam {
    HirTypeParam {
        def_id: DefId(def),
        kind: GenericParamKind::Type,
        name,
        span: s(),
        constraint,
        default: default.map(SemanticGenericParamDefault::Type),
        domain: None,
    }
}

fn field(def: u32, name: Symbol, ty: TypeId, init: Option<HirExpression>) -> HirField {
    HirField {
        def_id: DefId(def),
        name,
        ty,
        modifier: None,
        sponte: init.is_some(),
        annotations: vec![],
        init,
        span: s(),
    }
}

#[test]
fn two_functions_keep_same_imported_types_in_forward_and_reversed_order() {
    let mut interner = Interner::new();
    let (f1_sym, f2_sym) = (interner.intern("f1"), interner.intern("f2"));
    let (p_sym, loc_sym) = (interner.intern("p"), interner.intern("v"));
    let mod_path = interner.intern("norma:types");
    let (sig_sym, body_sym) = (interner.intern("SigOnly"), interner.intern("BodyOnly"));
    let (sig_def, body_def, f1_def, f2_def) = (DefId(100), DefId(101), DefId(201), DefId(202));

    let mut types = TypeTable::new();
    let (sig_ty, body_ty) = (
        types.intern(Type::Struct(sig_def)),
        types.intern(Type::Struct(body_def)),
    );
    let id = lib_id("norma", &["types"]);
    let (mut libs, mut qual) = (LibraryRegistry::default(), QualifiedIdentityTable::new());
    reg_item(
        &mut libs,
        &mut qual,
        sig_def,
        &id,
        "SigOnly",
        LibraryItemKind::Struct,
        QualifiedDeclKind::Struct,
    );
    reg_item(
        &mut libs,
        &mut qual,
        body_def,
        &id,
        "BodyOnly",
        LibraryItemKind::Struct,
        QualifiedDeclKind::Struct,
    );

    let imp = imp_item(
        1,
        mod_path,
        vec![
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
        ],
        true,
    );
    let mk_fn = |base: u32, name: Symbol| {
        let mut f = bfn(name);
        f.params.push(prm(base + 1, p_sym, sig_ty));
        f.ret_ty = Some(sig_ty);
        f.body = Some(blk(
            vec![loc(
                base + 2,
                base + 3,
                loc_sym,
                Some(body_ty),
                Some(lit(base + 4, 1, Some(body_ty))),
            )],
            None,
        ));
        f
    };

    let fwd = run(
        &module(vec![
            imp.clone(),
            fn_item(10, f1_def.0, mk_fn(100, f1_sym)),
            fn_item(20, f2_def.0, mk_fn(200, f2_sym)),
        ]),
        &types,
        &libs,
        &qual,
        &interner,
    );
    let rev = run(
        &module(vec![
            fn_item(20, f2_def.0, mk_fn(200, f2_sym)),
            fn_item(10, f1_def.0, mk_fn(100, f1_sym)),
            imp,
        ]),
        &types,
        &libs,
        &qual,
        &interner,
    );
    assert_eq!(
        fwd.rows, rev.rows,
        "declaration order must not affect owner rows"
    );

    for table in [&fwd, &rev] {
        let (r1, r2) = (
            table.get(&DependencyOwner::Function(f1_def)).expect("f1"),
            table.get(&DependencyOwner::Function(f2_def)).expect("f2"),
        );
        assert_eq!(r1.type_demands, r2.type_demands);
        assert_eq!(r1.edges, r2.edges);
        assert_eq!(
            role_defs(r1, TypeDemandRole::TypeSignature),
            BTreeSet::from([sig_def.0])
        );
        assert_eq!(
            role_defs(r1, TypeDemandRole::RuntimeLayout),
            BTreeSet::from([body_def.0])
        );

        let sig_fact = r1
            .type_demands_with_role(TypeDemandRole::TypeSignature)
            .next()
            .expect("sig");
        assert_eq!(sig_fact.phase, DependencyPhase::CompileTime);
        assert_eq!(
            sig_fact.target.module,
            DependencyModuleKey::from_library_identity(&id)
        );
        assert_eq!(
            sig_fact.target.portable_key.as_deref(),
            Some("builtin:norma::types::SigOnly")
        );
        assert_eq!(sig_fact.target.decl_kind.as_deref(), Some("struct"));

        let body_fact = r1
            .type_demands_with_role(TypeDemandRole::RuntimeLayout)
            .next()
            .expect("body");
        assert_eq!(body_fact.phase, DependencyPhase::Runtime);
        assert_eq!(
            body_fact.target.portable_key.as_deref(),
            Some("builtin:norma::types::BodyOnly")
        );

        assert!(
            r1.edges_of_kind(DependencyEdgeKind::DirectCall)
                .next()
                .is_none()
        );
        assert!(
            r1.edges_of_kind(DependencyEdgeKind::ValueRef)
                .next()
                .is_none()
        );
        assert!(
            r1.edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
                .next()
                .is_none()
        );
    }
}

#[test]
fn nested_tuples_aliases_recursive_cycles_generics_and_explicit_type_args() {
    let mut interner = Interner::new();
    let names: Vec<_> = [
        "f_tup", "f_foo", "f_bar", "f_call", "f_meth", "f_cyc", "f_meta", "f_space", "pick", "r",
    ]
    .into_iter()
    .map(|n| interner.intern(n))
    .collect();
    let (alias_a, alias_b, target_a, box_d, foo_d, bar_d, baz_d, qux_d) = (
        DefId(10),
        DefId(11),
        DefId(12),
        DefId(13),
        DefId(14),
        DefId(15),
        DefId(16),
        DefId(17),
    );
    let (inner_d, cyc_a, cyc_b, meta_d, sp1, sp2, sp_arg, err_d) = (
        DefId(18),
        DefId(19),
        DefId(20),
        DefId(21),
        DefId(22),
        DefId(23),
        DefId(24),
        DefId(25),
    );
    let (exp_tup_d, asc_d, wid_d, conv_d, pat_m_d) =
        (DefId(26), DefId(27), DefId(28), DefId(29), DefId(30));

    let mut t = TypeTable::new();
    let (target_ty, box_ty, foo_ty, bar_ty, baz_ty, qux_ty) = (
        t.intern(Type::Struct(target_a)),
        t.intern(Type::Struct(box_d)),
        t.intern(Type::Struct(foo_d)),
        t.intern(Type::Struct(bar_d)),
        t.intern(Type::Struct(baz_d)),
        t.intern(Type::Struct(qux_d)),
    );
    let (inner_ty, meta_ty, err_ty, sp_arg_ty) = (
        t.intern(Type::Struct(inner_d)),
        t.intern(Type::Struct(meta_d)),
        t.intern(Type::Enum(err_d)),
        t.intern(Type::Struct(sp_arg)),
    );
    let (exp_tup_ty, asc_ty, wid_ty, conv_ty, pat_m_ty) = (
        t.intern(Type::Struct(exp_tup_d)),
        t.intern(Type::Struct(asc_d)),
        t.intern(Type::Struct(wid_d)),
        t.intern(Type::Struct(conv_d)),
        t.intern(Type::Struct(pat_m_d)),
    );
    let alias_b_ty = t.intern(Type::Alias(alias_b, target_ty));
    let alias_a_ty = t.intern(Type::Alias(alias_a, alias_b_ty));
    let box_foo = t.intern(Type::Applied(box_ty, vec![AppliedArg::Type(foo_ty)]));
    let box_bar = t.intern(Type::Applied(box_ty, vec![AppliedArg::Type(bar_ty)]));
    let inner_tup = t.intern(Type::Tuple(vec![alias_a_ty, box_foo]));
    let nested_tup = t.intern(Type::Tuple(vec![inner_tup, inner_ty]));
    let point_ty = t.intern(Type::Point(SpaceRef::Specialize {
        base: Box::new(SpaceRef::Binary {
            left: Box::new(SpaceRef::Named(sp1)),
            op: SpaceBinOp::Product,
            right: Box::new(SpaceRef::Named(sp2)),
        }),
        args: vec![AppliedArg::Type(sp_arg_ty)],
    }));

    let base_len = t.type_count() as u32;
    let (cyc_a_ty, cyc_b_ty, cyc_tup_ty) =
        (TypeId(base_len), TypeId(base_len + 1), TypeId(base_len + 2));
    let mut raw = t.types().to_vec();
    raw.extend([
        Type::Alias(cyc_a, cyc_tup_ty),
        Type::Alias(cyc_b, cyc_a_ty),
        Type::Tuple(vec![cyc_b_ty, inner_ty]),
    ]);
    let types = TypeTable::from_snapshot(TypeTableSnapshot::from_parts(
        raw,
        vec![],
        None,
        0,
        0,
        false,
    ))
    .expect("cyclic snapshot");

    let (mut libs, mut qual) = (LibraryRegistry::default(), QualifiedIdentityTable::new());
    let pkg = lib_id("norma", &["geom"]);
    for (d, n) in [
        (foo_d, "Foo"),
        (bar_d, "Bar"),
        (baz_d, "Baz"),
        (qux_d, "Qux"),
        (box_d, "Box"),
    ] {
        reg_item(
            &mut libs,
            &mut qual,
            d,
            &pkg,
            n,
            LibraryItemKind::Struct,
            QualifiedDeclKind::Struct,
        );
    }

    let mut f_tup = bfn(names[0]);
    f_tup.ret_ty = Some(nested_tup);
    f_tup.err_ty = Some(err_ty);
    f_tup.body = Some(blk(
        vec![],
        Some(ex(
            1,
            HirExpressionKind::Tuple(vec![], Some(vec![exp_tup_ty])),
            None,
        )),
    ));

    let mut f_foo = bfn(names[1]);
    f_foo.ret_ty = Some(box_foo);
    let mut f_bar = bfn(names[2]);
    f_bar.ret_ty = Some(box_bar);

    let mut f_call = bfn(names[3]);
    f_call.body = Some(blk(
        vec![],
        Some(ex(
            2,
            HirExpressionKind::Call(
                Box::new(ex(3, HirExpressionKind::Path(DefId(40)), None)),
                vec![baz_ty],
                vec![arg(ex(
                    4,
                    HirExpressionKind::Ascribe {
                        source: Box::new(lit(5, 0, None)),
                        target: asc_ty,
                        entries: None,
                    },
                    None,
                ))],
                None,
            ),
            None,
        )),
    ));

    let mut f_meth = bfn(names[4]);
    let conv_e = ex(
        9,
        HirExpressionKind::Conversion {
            source: Box::new(lit(10, 1, None)),
            target: HirConversionTarget::Type(conv_ty),
            params: vec![],
            recovery: None,
            route: Some(HirConversionRoute::Function {
                def_id: DefId(91),
                failable: false,
            }),
            implicit: None,
        },
        None,
    );
    f_meth.body = Some(blk(
        vec![],
        Some(ex(
            6,
            HirExpressionKind::MethodCall(
                Box::new(ex(7, HirExpressionKind::Path(DefId(90)), None)),
                names[8],
                vec![qux_ty],
                vec![arg(ex(
                    8,
                    HirExpressionKind::Widen {
                        operand: Box::new(conv_e),
                        from: wid_ty,
                        to: inner_ty,
                    },
                    None,
                ))],
                None,
            ),
            None,
        )),
    ));

    let mut f_cyc = bfn(names[5]);
    f_cyc.ret_ty = Some(cyc_a_ty);
    f_cyc.params.push(prm(92, names[9], cyc_b_ty));

    let mut f_meta = bfn(names[6]);
    f_meta.body = Some(blk(
        vec![estmt(
            20,
            ex(
                11,
                HirExpressionKind::Match {
                    scrutinees: vec![ex(
                        12,
                        HirExpressionKind::TypeCheck {
                            positive: true,
                            expr: Box::new(lit(13, 1, None)),
                            ty: meta_ty,
                        },
                        None,
                    )],
                    arms: vec![arm(
                        HirPattern::TypeTest {
                            ty: pat_m_ty,
                            candidate: None,
                            binding: None,
                        },
                        14,
                    )],
                    exhaustive: false,
                },
                None,
            ),
        )],
        None,
    ));

    let mut f_space = bfn(names[7]);
    f_space.ret_ty = Some(point_ty);

    let table = run(
        &module(vec![
            fn_item(1, 501, f_tup),
            fn_item(2, 502, f_foo),
            fn_item(3, 503, f_bar),
            fn_item(4, 504, f_call),
            fn_item(5, 505, f_meth),
            fn_item(6, 506, f_cyc),
            fn_item(7, 507, f_meta),
            fn_item(8, 508, f_space),
        ]),
        &types,
        &libs,
        &qual,
        &interner,
    );

    let r_tup = table
        .get(&DependencyOwner::Function(DefId(501)))
        .expect("f_tup");
    assert_eq!(
        role_defs(r_tup, TypeDemandRole::TypeSignature),
        BTreeSet::from([
            alias_a.0, alias_b.0, target_a.0, box_d.0, foo_d.0, inner_d.0, err_d.0
        ])
    );
    assert_eq!(
        role_defs(r_tup, TypeDemandRole::CompileTimeType),
        BTreeSet::from([exp_tup_d.0])
    );

    let (r_foo, r_bar) = (
        table
            .get(&DependencyOwner::Function(DefId(502)))
            .expect("foo"),
        table
            .get(&DependencyOwner::Function(DefId(503)))
            .expect("bar"),
    );
    assert_eq!(all_defs(r_foo), BTreeSet::from([box_d.0, foo_d.0]));
    assert_eq!(all_defs(r_bar), BTreeSet::from([box_d.0, bar_d.0]));
    assert!(
        r_foo
            .iter_type_demands()
            .any(|f| f.target.portable_key.as_deref() == Some("builtin:norma::geom::Foo"))
    );
    assert!(
        r_bar
            .iter_type_demands()
            .any(|f| f.target.portable_key.as_deref() == Some("builtin:norma::geom::Bar"))
    );

    let r_call = table
        .get(&DependencyOwner::Function(DefId(504)))
        .expect("call");
    assert_eq!(
        role_defs(r_call, TypeDemandRole::CompileTimeType),
        BTreeSet::from([baz_d.0, asc_d.0])
    );

    let r_meth = table
        .get(&DependencyOwner::Function(DefId(505)))
        .expect("meth");
    assert_eq!(
        role_defs(r_meth, TypeDemandRole::CompileTimeType),
        BTreeSet::from([qux_d.0, wid_d.0, inner_d.0])
    );
    assert_eq!(
        role_defs(r_meth, TypeDemandRole::RuntimeLayout),
        BTreeSet::from([conv_d.0])
    );

    let r_cyc = table
        .get(&DependencyOwner::Function(DefId(506)))
        .expect("cyc");
    assert_eq!(
        all_defs(r_cyc),
        BTreeSet::from([cyc_a.0, cyc_b.0, inner_d.0])
    );
    assert!(r_cyc.is_complete());

    let r_meta = table
        .get(&DependencyOwner::Function(DefId(507)))
        .expect("meta");
    assert_eq!(
        role_defs(r_meta, TypeDemandRole::RuntimeMetadata),
        BTreeSet::from([meta_d.0, pat_m_d.0])
    );
    assert_eq!(
        r_meta
            .edges_of_kind(DependencyEdgeKind::TypeMetadata)
            .count(),
        2
    );

    assert_eq!(
        all_defs(
            table
                .get(&DependencyOwner::Function(DefId(508)))
                .expect("space")
        ),
        BTreeSet::from([sp1.0, sp2.0, sp_arg.0])
    );
}

#[test]
fn type_only_service_import_emits_no_call_and_preserves_layout_defaults_and_decls() {
    let mut interner = Interner::new();
    let syms: Vec<_> = [
        "ClientConfig",
        "accept_cfg",
        "make_settings",
        "ServiceSettings",
        "cfg",
        "opts",
        "State",
        "Runner",
        "CfgAlias",
        "RowSchema",
        "Grid",
        "run",
        "x",
        "T",
        "norma:http",
        "http",
    ]
    .into_iter()
    .map(|n| interner.intern(n))
    .collect();
    let (http_ns_d, cfg_d, connect_d, opts_d, default_opts_fn, settings_d) = (
        DefId(10),
        DefId(11),
        DefId(12),
        DefId(13),
        DefId(14),
        DefId(15),
    );
    let (contract_d, bound_arg_d, default_tp_d, enum_d, commune_d, variant_d) = (
        DefId(16),
        DefId(17),
        DefId(18),
        DefId(19),
        DefId(20),
        DefId(21),
    );
    let (iface_d, alias_d, schema_d, space_d, base_space_d, cli_d, err_d) = (
        DefId(22),
        DefId(23),
        DefId(24),
        DefId(25),
        DefId(26),
        DefId(27),
        DefId(28),
    );

    let mut t = TypeTable::new();
    let (cfg_ty, opts_ty, bound_ty, def_tp_ty) = (
        t.intern(Type::Struct(cfg_d)),
        t.intern(Type::Struct(opts_d)),
        t.intern(Type::Struct(bound_arg_d)),
        t.intern(Type::Struct(default_tp_d)),
    );
    let (commune_ty, variant_ty, cli_ty, err_ty) = (
        t.intern(Type::Struct(commune_d)),
        t.intern(Type::Struct(variant_d)),
        t.intern(Type::Struct(cli_d)),
        t.intern(Type::Enum(err_d)),
    );
    let fn_ty = t.intern(Type::Func(FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: cfg_ty,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: opts_ty,
        err: Some(err_ty),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    let http_id = lib_id("norma", &["http"]);
    let mut libs = LibraryRegistry::default();
    libs.bindings.insert(
        http_ns_d,
        LibraryBinding {
            local_def_id: http_ns_d,
            identity: http_id.clone(),
            rust_runtime_module: None,
            rust_runtime_methods: BTreeMap::new(),
        },
    );
    let mut qual = QualifiedIdentityTable::new();
    reg_item(
        &mut libs,
        &mut qual,
        cfg_d,
        &http_id,
        "ClientConfig",
        LibraryItemKind::Struct,
        QualifiedDeclKind::Struct,
    );
    reg_item(
        &mut libs,
        &mut qual,
        connect_d,
        &http_id,
        "connect",
        LibraryItemKind::Function,
        QualifiedDeclKind::Function,
    );

    let mut accept = bfn(syms[1]);
    accept.type_params.push(tp(
        700,
        syms[13],
        HirTypeParamConstraint::Implements(vec![ContractRef {
            contract: contract_d,
            args: vec![bound_ty],
        }]),
        Some(def_tp_ty),
    ));
    accept.params.push(prm(701, syms[12], cfg_ty));
    accept.cli_args = Some(prm(702, syms[12], cli_ty));
    accept.ret_ty = Some(cfg_ty);

    let mut make_settings = bfn(syms[2]);
    make_settings.body = Some(blk(
        vec![],
        Some(ex(1, HirExpressionKind::Struct(settings_d, vec![]), None)),
    ));
    let mut unused_m = bfn(syms[11]);
    unused_m.ret_ty = Some(opts_ty);
    let init_call = ex(
        10,
        HirExpressionKind::Call(
            Box::new(ex(11, HirExpressionKind::Path(default_opts_fn), None)),
            vec![],
            vec![],
            None,
        ),
        Some(opts_ty),
    );

    let hir = module(vec![
        imp_item(
            1,
            syms[14],
            vec![
                HirImportItem {
                    def_id: http_ns_d,
                    name: syms[15],
                    alias: Some(syms[15]),
                },
                HirImportItem {
                    def_id: cfg_d,
                    name: syms[0],
                    alias: None,
                },
            ],
            false,
        ),
        fn_item(2, 601, accept),
        fn_item(3, 602, make_settings),
        item(
            4,
            settings_d.0,
            HirItemKind::Struct(HirStruct {
                name: syms[3],
                type_params: vec![],
                fields: vec![
                    field(801, syms[4], cfg_ty, None),
                    field(802, syms[5], opts_ty, Some(init_call)),
                ],
                methods: vec![HirMethod {
                    def_id: DefId(803),
                    func: unused_m,
                    annotations: vec![],
                    receiver: HirReceiver::Ref,
                    span: s(),
                }],
                implements: vec![ContractRef {
                    contract: contract_d,
                    args: vec![bound_ty],
                }],
            }),
        ),
        item(
            5,
            enum_d.0,
            HirItemKind::Enum(HirEnum {
                name: syms[6],
                type_params: vec![],
                commune_fields: vec![HirVariantField {
                    name: syms[4],
                    ty: commune_ty,
                    span: s(),
                }],
                variants: vec![HirVariant {
                    def_id: DefId(810),
                    name: syms[12],
                    fields: vec![HirVariantField {
                        name: syms[5],
                        ty: variant_ty,
                        span: s(),
                    }],
                    span: s(),
                }],
            }),
        ),
        item(
            6,
            iface_d.0,
            HirItemKind::Interface(HirInterface {
                name: syms[7],
                type_params: vec![],
                sizes: vec![],
                methods: vec![HirInterfaceMethod {
                    def_id: DefId(820),
                    availability: vec![],
                    name: syms[11],
                    params: vec![prm(821, syms[12], cfg_ty)],
                    ret_ty: Some(fn_ty),
                    err_ty: None,
                    posture: CallablePosture::SyncFinite,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                    span: s(),
                }],
            }),
        ),
        item(
            7,
            alias_d.0,
            HirItemKind::TypeAlias(HirTypeAlias {
                name: syms[8],
                type_params: vec![],
                ty: cfg_ty,
            }),
        ),
        item(
            8,
            schema_d.0,
            HirItemKind::Schema(HirSchema {
                name: syms[9],
                columns: vec![HirSchemaColumn {
                    name: syms[12],
                    source: syms[12],
                    ty: cfg_ty,
                    nullable: false,
                    order: 0,
                }],
            }),
        ),
        item(
            9,
            space_d.0,
            HirItemKind::Space(HirSpaceDecl {
                name: syms[10],
                type_params: vec![],
                witness_kinds: vec![],
                value_params: vec![],
                derived: Some(HirSpaceExpr {
                    id: HirId(99),
                    kind: HirSpaceExprKind::Named {
                        def_id: Some(base_space_d),
                        path: vec![syms[10]],
                    },
                    span: s(),
                }),
                axes: vec![],
                axis_lookup: Default::default(),
                constraints: vec![],
                methods: vec![],
                method_lookup: Default::default(),
            }),
        ),
    ]);

    let table = run(&hir, &t, &libs, &qual, &interner);
    let accept_r = table
        .get(&DependencyOwner::Function(DefId(601)))
        .expect("accept");
    assert_eq!(
        role_defs(accept_r, TypeDemandRole::TypeSignature),
        BTreeSet::from([cfg_d.0, cli_d.0])
    );
    assert_eq!(
        role_defs(accept_r, TypeDemandRole::CompileTimeType),
        BTreeSet::from([contract_d.0, bound_arg_d.0, default_tp_d.0])
    );
    assert!(
        accept_r
            .edges_of_kind(DependencyEdgeKind::DirectCall)
            .next()
            .is_none()
    );
    assert!(
        accept_r
            .edges_of_kind(DependencyEdgeKind::ValueRef)
            .next()
            .is_none()
    );
    assert!(
        accept_r
            .edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
            .next()
            .is_none()
    );
    assert!(
        accept_r
            .edges_of_phase(DependencyPhase::Runtime)
            .next()
            .is_none()
    );

    let decl_r = table
        .get(&DependencyOwner::Declaration(settings_d))
        .expect("decl");
    assert_eq!(
        role_defs(decl_r, TypeDemandRole::RuntimeLayout),
        BTreeSet::from([cfg_d.0, opts_d.0])
    );
    assert_eq!(
        role_defs(decl_r, TypeDemandRole::DefaultInit),
        BTreeSet::from([opts_d.0])
    );
    assert_eq!(
        role_defs(decl_r, TypeDemandRole::CompileTimeType),
        BTreeSet::from([contract_d.0, bound_arg_d.0])
    );
    assert!(
        decl_r
            .edges_of_kind(DependencyEdgeKind::DirectCall)
            .any(|(e, _)| e.target.local_def == Some(default_opts_fn))
    );

    let make_r = table
        .get(&DependencyOwner::Function(DefId(602)))
        .expect("make");
    assert!(
        make_r
            .edges_of_kind(DependencyEdgeKind::StructConstruct)
            .any(|(e, _)| e.target.local_def == Some(settings_d))
    );
    assert_eq!(
        role_defs(make_r, TypeDemandRole::RuntimeLayout),
        BTreeSet::from([settings_d.0])
    );
    assert_eq!(
        role_defs(
            table
                .get(&DependencyOwner::Declaration(enum_d))
                .expect("enum"),
            TypeDemandRole::RuntimeLayout
        ),
        BTreeSet::from([commune_d.0, variant_d.0])
    );
    assert_eq!(
        role_defs(
            table
                .get(&DependencyOwner::Declaration(iface_d))
                .expect("iface"),
            TypeDemandRole::TypeSignature
        ),
        BTreeSet::from([cfg_d.0, opts_d.0, err_d.0])
    );
    assert_eq!(
        role_defs(
            table
                .get(&DependencyOwner::Declaration(alias_d))
                .expect("alias"),
            TypeDemandRole::CompileTimeType
        ),
        BTreeSet::from([cfg_d.0])
    );
    assert_eq!(
        role_defs(
            table
                .get(&DependencyOwner::Declaration(schema_d))
                .expect("schema"),
            TypeDemandRole::TypeSignature
        ),
        BTreeSet::from([cfg_d.0])
    );
    assert_eq!(
        role_defs(
            table
                .get(&DependencyOwner::Declaration(space_d))
                .expect("space"),
            TypeDemandRole::CompileTimeType
        ),
        BTreeSet::from([base_space_d.0])
    );

    assert!(!TypeDemandRole::TypeSignature.requires_runtime_layout_or_metadata());
    assert!(!TypeDemandRole::CompileTimeType.requires_runtime_layout_or_metadata());
    assert!(TypeDemandRole::RuntimeLayout.requires_runtime_layout_or_metadata());
    assert!(TypeDemandRole::RuntimeMetadata.requires_runtime_layout_or_metadata());
    assert!(TypeDemandRole::DefaultInit.requires_runtime_layout_or_metadata());
}

#[test]
fn out_of_range_type_ids_fail_closed_with_missing_type_metadata() {
    let mut interner = Interner::new();
    let (f1_sym, f2_sym) = (interner.intern("direct_oob"), interner.intern("nested_oob"));
    let mut types = TypeTable::new();
    let (oob, inner_def) = (TypeId(99_999), DefId(50));
    let inner_ty = types.intern(Type::Struct(inner_def));

    let mut f1 = bfn(f1_sym);
    f1.ret_ty = Some(oob);
    let mut f2 = bfn(f2_sym);
    f2.ret_ty = Some(inner_ty);
    f2.body = Some(blk(
        vec![loc(1, 2, f2_sym, Some(oob), None)],
        Some(ex(
            3,
            HirExpressionKind::Call(
                Box::new(ex(4, HirExpressionKind::Path(DefId(9)), None)),
                vec![oob],
                vec![],
                None,
            ),
            None,
        )),
    ));

    let table = run(
        &module(vec![fn_item(1, 1, f1), fn_item(2, 2, f2)]),
        &types,
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );
    for def in [DefId(1), DefId(2)] {
        let row = table.get(&DependencyOwner::Function(def)).expect("row");
        assert!(!row.is_complete());
        assert_eq!(
            row.status,
            EvidenceStatus::Incomplete(BTreeSet::from([
                IncompleteEvidenceReason::MissingTypeMetadata
            ]))
        );
        assert!(!table.is_verified_empty(&DependencyOwner::Function(def)));
    }
    assert_eq!(
        role_defs(
            table.get(&DependencyOwner::Function(DefId(2))).expect("r2"),
            TypeDemandRole::TypeSignature
        ),
        BTreeSet::from([inner_def.0])
    );
}

#[test]
fn closure_catch_family_oneof_and_call_default_types_are_captured() {
    let mut interner = Interner::new();
    let (f_sym, p_sym, t_sym) = (
        interner.intern("misc"),
        interner.intern("p"),
        interner.intern("T"),
    );
    let (cl_p, cl_r, cl_e, catch_d, fam_d, oneof_d, err_d) = (
        DefId(301),
        DefId(302),
        DefId(303),
        DefId(304),
        DefId(305),
        DefId(306),
        DefId(307),
    );
    let mut t = TypeTable::new();
    let (cl_p_ty, cl_r_ty, cl_e_ty) = (
        t.intern(Type::Struct(cl_p)),
        t.intern(Type::Struct(cl_r)),
        t.intern(Type::Enum(cl_e)),
    );
    let (catch_ty, fam_ty, oneof_ty, err_ty) = (
        t.intern(Type::Struct(catch_d)),
        t.intern(Type::Struct(fam_d)),
        t.intern(Type::Struct(oneof_d)),
        t.intern(Type::Enum(err_d)),
    );

    let mut f = bfn(f_sym);
    f.type_params.push(tp(
        910,
        t_sym,
        HirTypeParamConstraint::OneOf(vec![oneof_ty]),
        None,
    ));
    f.body = Some(blk(
        vec![
            estmt(
                1,
                ex(
                    2,
                    HirExpressionKind::Closure(
                        vec![prm(911, p_sym, cl_p_ty)],
                        Some(cl_r_ty),
                        Some(cl_e_ty),
                        Box::new(lit(3, 1, None)),
                    ),
                    None,
                ),
            ),
            estmt(
                4,
                ex(
                    5,
                    HirExpressionKind::Handled {
                        body: blk(vec![], None),
                        catch: Box::new(HirCatch {
                            binding_def_id: DefId(912),
                            binding_name: p_sym,
                            binding_ty: Some(catch_ty),
                            body: blk(vec![], None),
                            span: s(),
                        }),
                    },
                    None,
                ),
            ),
            estmt(
                6,
                ex(
                    7,
                    HirExpressionKind::CallDefault {
                        body: Box::new(blk(vec![], None)),
                        default: Box::new(lit(8, 0, None)),
                        err_ty: Some(err_ty),
                    },
                    None,
                ),
            ),
            estmt(
                9,
                ex(
                    10,
                    HirExpressionKind::Match {
                        scrutinees: vec![lit(11, 0, None)],
                        arms: vec![arm(
                            HirPattern::Family {
                                family: HirPatternFamily::Record,
                                binding: None,
                                resolved: Some(fam_ty),
                            },
                            12,
                        )],
                        exhaustive: false,
                    },
                    None,
                ),
            ),
        ],
        None,
    ));

    let table = run(
        &module(vec![fn_item(1, 50, f)]),
        &t,
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );
    let row = table
        .get(&DependencyOwner::Function(DefId(50)))
        .expect("row");
    assert_eq!(
        role_defs(row, TypeDemandRole::CompileTimeType),
        BTreeSet::from([oneof_d.0])
    );
    assert_eq!(
        role_defs(row, TypeDemandRole::TypeSignature),
        BTreeSet::from([cl_p.0, cl_r.0, cl_e.0])
    );
    assert_eq!(
        role_defs(row, TypeDemandRole::RuntimeLayout),
        BTreeSet::from([catch_d.0, err_d.0])
    );
    assert_eq!(
        role_defs(row, TypeDemandRole::RuntimeMetadata),
        BTreeSet::from([fam_d.0])
    );
}

#[test]
fn memoized_repeated_complex_nested_types_scales_linearly() {
    let mut interner = Interner::new();
    let p_sym = interner.intern("x");
    let mut types = TypeTable::new();
    let mut expected_defs = BTreeSet::new();
    let leaves: Vec<_> = (0..16u32)
        .map(|i| {
            let def = DefId(1000 + i);
            expected_defs.insert(def.0);
            types.intern(Type::Struct(def))
        })
        .collect();

    let mut current = types.intern(Type::Tuple(leaves.clone()));
    for layer in 0..32usize {
        let opt = types.intern(Type::Option(current));
        let tup = types.intern(Type::Tuple(vec![
            current,
            opt,
            leaves[layer % leaves.len()],
        ]));
        current = types.intern(Type::Union(vec![current, tup]));
    }

    let fn_count = 250u32;
    let items: Vec<_> = (0..fn_count)
        .map(|i| {
            let mut func = bfn(interner.intern(&format!("fn_{i}")));
            func.params.push(prm(2000 + i, p_sym, current));
            func.ret_ty = Some(current);
            let stmts = (0..4u32)
                .map(|j| {
                    loc(
                        10_000 + i * 10 + j,
                        20_000 + i * 10 + j,
                        p_sym,
                        Some(current),
                        Some(lit(30_000 + i * 10 + j, u64::from(j), Some(current))),
                    )
                })
                .collect();
            func.body = Some(blk(stmts, None));
            fn_item(i + 1, 5000 + i, func)
        })
        .collect();

    let start = Instant::now();
    let table = run(
        &module(items),
        &types,
        &LibraryRegistry::default(),
        &QualifiedIdentityTable::new(),
        &interner,
    );
    let elapsed = start.elapsed();
    eprintln!("memoized type_refs: {fn_count} functions x 32-layer diamond DAG -> {elapsed:?}");

    for i in 0..fn_count {
        let row = table
            .get(&DependencyOwner::Function(DefId(5000 + i)))
            .expect("fn row");
        assert_eq!(all_defs(row), expected_defs);
        assert_eq!(role_defs(row, TypeDemandRole::TypeSignature), expected_defs);
        assert_eq!(role_defs(row, TypeDemandRole::RuntimeLayout), expected_defs);
    }
    assert!(
        elapsed.as_secs() < 5,
        "memoized repeated-type analysis took too long: {elapsed:?}"
    );
}
