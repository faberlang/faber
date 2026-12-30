use super::*;
use crate::loaded_adapter::EmitOptions;
use crate::package::emit_emitter_package;
use radix_hir::{
    HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize,
    HirModule, HirParam, HirParamMode, HirPresentation, HirStatement, HirStatementKind,
};
use radix_hir_fhir::artifact::{
    DisplayTokensWire, FileExportSnapshot, FileInterfaceSnapshot, FunctionFactTableWire,
    FunctionProvenanceTableWire, KernelEligibilityWire, KernelRequirementsWire, ResolverSnapshot,
    SourceIdentity,
};
use radix_hir_fhir::emitter_package::{EmitterModule, EmitterPackage, EmitterProvider};
use radix_hir_fhir::loaded::{
    LoadedProvider, LoadedProviderEntry, LoadedUnit, ProviderMetadata, UnitMetadata,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{CallablePosture, Visibility};
use radix_types::{
    AccessMarker, FuncSig, ParamType, Primitive, SemanticParamMode, Type, TypeId, TypeTable,
};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::process::Command;

struct Ids {
    next_hir: Cell<u32>,
    next_def: Cell<u32>,
}

impl Ids {
    fn new(start: u32) -> Self {
        Self {
            next_hir: Cell::new(start),
            next_def: Cell::new(start),
        }
    }

    fn hir(&self) -> HirId {
        let id = self.next_hir.get();
        self.next_hir.set(id + 1);
        HirId(id)
    }

    fn def(&self) -> DefId {
        let id = self.next_def.get();
        self.next_def.set(id + 1);
        DefId(id)
    }
}

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(ids: &Ids, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: ids.hir(),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn path_expr(ids: &Ids, def_id: DefId, ty: TypeId) -> HirExpression {
    expr(ids, HirExpressionKind::Path(def_id), ty)
}

fn int_lit(ids: &Ids, ty: TypeId, value: u64) -> HirExpression {
    expr(ids, HirExpressionKind::Literal(HirLiteral::Int(value)), ty)
}

fn str_lit(ids: &Ids, interner: &mut Interner, ty: TypeId, value: &str) -> HirExpression {
    let sym = interner.intern(value);
    expr(ids, HirExpressionKind::Literal(HirLiteral::String(sym)), ty)
}

fn assign_stmt(
    ids: &Ids,
    void_ty: TypeId,
    target: HirExpression,
    value: HirExpression,
) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            ids,
            HirExpressionKind::Assign(Box::new(target), Box::new(value)),
            void_ty,
        )),
        span: span(),
    }
}

fn local_stmt(
    ids: &Ids,
    def_id: DefId,
    name: Symbol,
    ty: TypeId,
    init: HirExpression,
    mutable: bool,
) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: Some(init),
            mutable,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    }
}

fn call_arg(expr: HirExpression, marker: Option<HirArgMarker>) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker,
        expr,
        span: span(),
    }
}

fn fn_item(
    ids: &Ids,
    name: Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    stmts: Vec<HirStatement>,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Function(Box::new(HirFunction {
            cli_args: None,
            name,
            type_params: Vec::new(),
            params,
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(HirBlock::simple(stmts, None, span())),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            is_arena: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })),
        span: span(),
    }
}

fn empty_resolver() -> ResolverSnapshot {
    ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    }
}

fn make_unit(
    relative_path: &str,
    hir: HirModule,
    types: TypeTable,
    interner: Interner,
    resolver: ResolverSnapshot,
    provider_units: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedUnit {
    LoadedUnit {
        artifact: UnitMetadata {
            schema_version: radix_hir_fhir::SCHEMA_VERSION,
            shape_hash: 0,
            source_identity: SourceIdentity {
                content_hash: "0".repeat(64),
                relative_path: relative_path.to_owned(),
            },
            hir,
            presentation: HirPresentation::empty(),
            local_constant_facts: Vec::new(),
            cli_program: None,
            radix_lanes: Vec::new(),
            resolver,
            libraries: radix_hir::LibraryRegistry::default(),
            function_facts: FunctionFactTableWire {
                entries: Vec::new(),
                entry: None,
            },
            callable_discipline: Vec::new(),
            resolved_uses: Vec::new(),
            analysis_stamp: 0,
            gpu_builtins: Vec::new(),
            capability_provenance: FunctionProvenanceTableWire::default(),
            kernel_requirements: KernelRequirementsWire::default(),
            kernel_eligibility: KernelEligibilityWire::default(),
            display_tokens: DisplayTokensWire {
                true_: "true".to_owned(),
                false_: "false".to_owned(),
                none: "none".to_owned(),
                tuple: "tuple".to_owned(),
            },
            conversation_constructor: None,
            discard_binding_exprs: Vec::new(),
            deprecations: radix_hir::HirDeprecationTable::default(),
        },
        types,
        interner,
        tensor_edge_policies: radix_hir::TensorEdgePolicyTable::default(),
        shape_obligations: radix_hir::shape_obligations::ShapeObligationTable::default(),
        provider_units,
        failable_facts: radix_hir::FailableFacts::default(),
        cli_program: None,
        display_tokens: radix_runtime_contract::display_tokens::DisplayTokens {
            true_: "true".to_owned(),
            false_: "false".to_owned(),
            none: "none".to_owned(),
            tuple: "tuple".to_owned(),
        },
    }
}

fn unit_into_provider(unit: LoadedUnit) -> LoadedProvider {
    LoadedProvider {
        artifact: ProviderMetadata {
            conversation_constructor: unit.artifact.conversation_constructor,
            hir: unit.artifact.hir,
            resolver: unit.artifact.resolver,
        },
        types: unit.types,
        interner: unit.interner,
        tensor_edge_policies: unit.tensor_edge_policies,
        shape_obligations: unit.shape_obligations,
        radix_lanes: unit.artifact.radix_lanes,
        kernel_eligibility: unit.artifact.kernel_eligibility,
        nested: unit.provider_units,
        local_constant_facts: unit.artifact.local_constant_facts,
    }
}

fn make_map_types(types: &mut TypeTable) -> (TypeId, TypeId, TypeId, TypeId, TypeId) {
    let string_ty = types.primitive(Primitive::String);
    let i64_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);
    let map_ty = types.intern(Type::Map(string_ty, i64_ty));
    let mut_map_ty = types.access_marker(AccessMarker::Mut, map_ty);
    (string_ty, i64_ty, void_ty, map_ty, mut_map_ty)
}

fn make_import(
    ids: &Ids,
    interner: &mut Interner,
    resolver: &mut ResolverSnapshot,
    import_path: &str,
    binding_name: &str,
    exports: Vec<(Symbol, FileExportSnapshot)>,
) -> (HirItem, DefId) {
    let path_sym = interner.intern(import_path);
    let binding_sym = interner.intern(binding_name);
    let def_id = ids.def();
    resolver.file_interfaces.push((
        binding_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports,
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: None,
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));
    let item = HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: ids.def(),
        kind: HirItemKind::Import(HirImport {
            path: path_sym,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id,
                name: binding_sym,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: span(),
    };
    (item, def_id)
}

fn fn_export(
    interner: &mut Interner,
    name: &str,
    params: Vec<ParamType>,
    ret: TypeId,
) -> (Symbol, FileExportSnapshot) {
    let sym = interner.intern(name);
    (
        sym,
        FileExportSnapshot::Function(FuncSig {
            type_params: Vec::new(),
            params,
            ret,
            err: None,
            is_async: false,
            is_generator: false,
            is_pure: false,
            is_capturing: false,
            is_readonly: false,
            is_static: false,
        }),
    )
}

fn provider_sig(map_ty: TypeId, string_ty: TypeId) -> Vec<ParamType> {
    vec![
        ParamType {
            ty: map_ty,
            mode: SemanticParamMode::MutRef,
            optional: false,
            sponte: false,
        },
        ParamType {
            ty: string_ty,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        },
    ]
}

fn plain_provider_unit(
    source: &str,
    nested: BTreeMap<String, LoadedProviderEntry>,
    forward_to: Option<(&str, &str, &str)>,
) -> LoadedUnit {
    let ids = Ids::new(100);
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (string_ty, i64_ty, void_ty, map_ty, mut_map_ty) = make_map_types(&mut types);
    let mut resolver = empty_resolver();
    let mut items = Vec::new();

    let fn_name = interner.intern("bump_and_return");
    let values_sym = interner.intern("values");
    let key_sym = interner.intern("key");
    let values_def = ids.def();
    let key_def = ids.def();
    let mut stmts = Vec::new();

    if let Some((dep_path, dep_binding, dep_fn)) = forward_to {
        let export = fn_export(
            &mut interner,
            dep_fn,
            provider_sig(mut_map_ty, string_ty),
            map_ty,
        );
        let (import_item, dep_def) = make_import(
            &ids,
            &mut interner,
            &mut resolver,
            dep_path,
            dep_binding,
            vec![export],
        );
        items.push(import_item);
        let dep_fn_sym = interner.intern(dep_fn);
        let call = expr(
            &ids,
            HirExpressionKind::MethodCall(
                Box::new(path_expr(&ids, dep_def, void_ty)),
                dep_fn_sym,
                Vec::new(),
                vec![
                    call_arg(
                        path_expr(&ids, values_def, mut_map_ty),
                        Some(HirArgMarker::Mut),
                    ),
                    call_arg(path_expr(&ids, key_def, string_ty), None),
                ],
                None,
            ),
            map_ty,
        );
        stmts.push(HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Return(Some(call)),
            span: span(),
        });
    } else {
        // Plain overwrite keeps the provider's intrinsic requirement `false`.
        stmts.push(assign_stmt(
            &ids,
            void_ty,
            expr(
                &ids,
                HirExpressionKind::Index(
                    Box::new(path_expr(&ids, values_def, mut_map_ty)),
                    Box::new(path_expr(&ids, key_def, string_ty)),
                ),
                i64_ty,
            ),
            int_lit(&ids, i64_ty, 9),
        ));
        stmts.push(HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Return(Some(path_expr(&ids, values_def, mut_map_ty))),
            span: span(),
        });
    }

    items.push(fn_item(
        &ids,
        fn_name,
        vec![
            HirParam {
                def_id: values_def,
                name: values_sym,
                ty: mut_map_ty,
                mode: HirParamMode::Mut,
                optional: false,
                sponte: false,
                default: None,
                span: span(),
            },
            HirParam {
                def_id: key_def,
                name: key_sym,
                ty: string_ty,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: span(),
            },
        ],
        map_ty,
        stmts,
    ));

    make_unit(
        source,
        HirModule {
            items,
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        types,
        interner,
        resolver,
        nested,
    )
}

fn shared_provider_unit(source: &str) -> LoadedUnit {
    let ids = Ids::new(200);
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (string_ty, i64_ty, void_ty, map_ty, mut_map_ty) = make_map_types(&mut types);
    let resolver = empty_resolver();

    let fn_name = interner.intern("bump_and_return");
    let values_sym = interner.intern("values");
    let alias_sym = interner.intern("alias");
    let key_sym = interner.intern("key");
    let values_def = ids.def();
    let alias_def = ids.def();
    let key_def = ids.def();

    // `mut alias = values` makes this provider intrinsically require shared storage.
    let read_val = expr(
        &ids,
        HirExpressionKind::Index(
            Box::new(path_expr(&ids, alias_def, map_ty)),
            Box::new(path_expr(&ids, key_def, string_ty)),
        ),
        i64_ty,
    );
    let bumped = expr(
        &ids,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(read_val),
            Box::new(int_lit(&ids, i64_ty, 1)),
        ),
        i64_ty,
    );
    let stmts = vec![
        local_stmt(
            &ids,
            alias_def,
            alias_sym,
            mut_map_ty,
            path_expr(&ids, values_def, map_ty),
            true,
        ),
        assign_stmt(
            &ids,
            void_ty,
            expr(
                &ids,
                HirExpressionKind::Index(
                    Box::new(path_expr(&ids, alias_def, map_ty)),
                    Box::new(path_expr(&ids, key_def, string_ty)),
                ),
                i64_ty,
            ),
            bumped,
        ),
        HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Return(Some(path_expr(&ids, values_def, map_ty))),
            span: span(),
        },
    ];

    let item = fn_item(
        &ids,
        fn_name,
        vec![
            HirParam {
                def_id: values_def,
                name: values_sym,
                ty: mut_map_ty,
                mode: HirParamMode::Mut,
                optional: false,
                sponte: false,
                default: None,
                span: span(),
            },
            HirParam {
                def_id: key_def,
                name: key_sym,
                ty: string_ty,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: span(),
            },
        ],
        map_ty,
        stmts,
    );

    make_unit(
        source,
        HirModule {
            items: vec![item],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        types,
        interner,
        resolver,
        BTreeMap::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn caller_unit(
    source: &str,
    name: &str,
    import_path: &str,
    binding_name: &str,
    provider_fn: &str,
    shared: bool,
    with_entry: bool,
    provider_units: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedUnit {
    let ids = Ids::new(300);
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (string_ty, i64_ty, void_ty, map_ty, mut_map_ty) = make_map_types(&mut types);
    let mut resolver = empty_resolver();

    let export = fn_export(
        &mut interner,
        provider_fn,
        provider_sig(mut_map_ty, string_ty),
        map_ty,
    );
    let (import_item, import_def) = make_import(
        &ids,
        &mut interner,
        &mut resolver,
        import_path,
        binding_name,
        vec![export],
    );

    let values_def = ids.def();
    let alias_def = ids.def();
    let key_def = ids.def();
    let returned_def = ids.def();
    let values_sym = interner.intern("values");
    let alias_sym = interner.intern("alias");
    let key_sym = interner.intern("key");
    let returned_sym = interner.intern("returned");
    let provider_fn_sym = interner.intern(provider_fn);
    let caller_fn_sym = interner.intern(name);

    let mut stmts = vec![
        local_stmt(
            &ids,
            values_def,
            values_sym,
            map_ty,
            expr(&ids, HirExpressionKind::Empty, map_ty),
            true,
        ),
        local_stmt(
            &ids,
            key_def,
            key_sym,
            string_ty,
            str_lit(&ids, &mut interner, string_ty, "x"),
            false,
        ),
        assign_stmt(
            &ids,
            void_ty,
            expr(
                &ids,
                HirExpressionKind::Index(
                    Box::new(path_expr(&ids, values_def, map_ty)),
                    Box::new(path_expr(&ids, key_def, string_ty)),
                ),
                i64_ty,
            ),
            int_lit(&ids, i64_ty, 1),
        ),
    ];

    if shared {
        stmts.push(local_stmt(
            &ids,
            alias_def,
            alias_sym,
            map_ty,
            path_expr(&ids, values_def, map_ty),
            true,
        ));
    }

    let call = expr(
        &ids,
        HirExpressionKind::MethodCall(
            Box::new(path_expr(&ids, import_def, void_ty)),
            provider_fn_sym,
            Vec::new(),
            vec![
                call_arg(
                    path_expr(&ids, values_def, mut_map_ty),
                    Some(HirArgMarker::Mut),
                ),
                call_arg(path_expr(&ids, key_def, string_ty), None),
            ],
            None,
        ),
        map_ty,
    );
    stmts.push(local_stmt(
        &ids,
        returned_def,
        returned_sym,
        map_ty,
        call,
        true,
    ));

    let before_def = ids.def();
    let before_sym = interner.intern("before");
    if shared {
        stmts.push(local_stmt(
            &ids,
            before_def,
            before_sym,
            i64_ty,
            expr(
                &ids,
                HirExpressionKind::Index(
                    Box::new(path_expr(&ids, alias_def, map_ty)),
                    Box::new(path_expr(&ids, key_def, string_ty)),
                ),
                i64_ty,
            ),
            false,
        ));
    }

    // Mutate through the returned handle and verify all aliases observe both
    // the provider's write (9) and this write (42).
    stmts.push(assign_stmt(
        &ids,
        void_ty,
        expr(
            &ids,
            HirExpressionKind::Index(
                Box::new(path_expr(&ids, returned_def, map_ty)),
                Box::new(path_expr(&ids, key_def, string_ty)),
            ),
            i64_ty,
        ),
        int_lit(&ids, i64_ty, 42),
    ));

    let ret_val = expr(
        &ids,
        HirExpressionKind::Index(
            Box::new(path_expr(&ids, values_def, map_ty)),
            Box::new(path_expr(&ids, key_def, string_ty)),
        ),
        i64_ty,
    );
    let ret_expr = if shared {
        let sum_after = expr(
            &ids,
            HirExpressionKind::Binary(
                HirBinOp::Add,
                Box::new(ret_val),
                Box::new(expr(
                    &ids,
                    HirExpressionKind::Index(
                        Box::new(path_expr(&ids, alias_def, map_ty)),
                        Box::new(path_expr(&ids, key_def, string_ty)),
                    ),
                    i64_ty,
                )),
            ),
            i64_ty,
        );
        let scaled_before = expr(
            &ids,
            HirExpressionKind::Binary(
                HirBinOp::Mul,
                Box::new(path_expr(&ids, before_def, i64_ty)),
                Box::new(int_lit(&ids, i64_ty, 100)),
            ),
            i64_ty,
        );
        expr(
            &ids,
            HirExpressionKind::Binary(HirBinOp::Add, Box::new(scaled_before), Box::new(sum_after)),
            i64_ty,
        )
    } else {
        ret_val
    };
    stmts.push(HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Return(Some(ret_expr)),
        span: span(),
    });

    let items = vec![
        import_item,
        fn_item(&ids, caller_fn_sym, Vec::new(), i64_ty, stmts),
    ];
    let entry = with_entry.then(|| HirBlock::simple(Vec::new(), None, span()));

    make_unit(
        source,
        HirModule {
            items,
            entry,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        types,
        interner,
        resolver,
        provider_units,
    )
}

fn disconnected_plain_unit(source: &str) -> LoadedUnit {
    let ids = Ids::new(500);
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (_string_ty, i64_ty, _void_ty, map_ty, _mut_map_ty) = make_map_types(&mut types);
    let values_def = ids.def();
    let values_sym = interner.intern("values");
    let fn_sym = interner.intern("unrelated");
    let item = fn_item(
        &ids,
        fn_sym,
        Vec::new(),
        i64_ty,
        vec![
            local_stmt(
                &ids,
                values_def,
                values_sym,
                map_ty,
                expr(&ids, HirExpressionKind::Empty, map_ty),
                false,
            ),
            HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Return(Some(int_lit(&ids, i64_ty, 7))),
                span: span(),
            },
        ],
    );
    make_unit(
        source,
        HirModule {
            items: vec![item],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        types,
        interner,
        empty_resolver(),
        BTreeMap::new(),
    )
}

fn provider_spec(binding: &str, provider: &str, module: &[&str]) -> EmitterProvider {
    EmitterProvider {
        binding: binding.to_owned(),
        selective: false,
        provider: provider.to_owned(),
        module: module.iter().map(|s| (*s).to_owned()).collect(),
        visibility: "private".to_owned(),
    }
}

fn module_spec(source: &str, segments: &[&str], providers: Vec<EmitterProvider>) -> EmitterModule {
    EmitterModule {
        source: source.to_owned(),
        segments: segments.iter().map(|s| (*s).to_owned()).collect(),
        document: format!("{source}.sexp"),
        imports: Vec::new(),
        providers,
        module_digest: None,
        kind: "module".to_owned(),
        owner: None,
        unit_id: None,
    }
}

fn make_package(entry: Option<&str>, modules: Vec<EmitterModule>) -> EmitterPackage {
    EmitterPackage {
        version: 1,
        manifest: None,
        entry: entry.map(str::to_owned),
        modules,
        device: None,
        test_focus: None,
    }
}

fn source_index(package: &EmitterPackage) -> FxHashMap<&str, usize> {
    package
        .modules
        .iter()
        .enumerate()
        .map(|(idx, module)| (module.source.as_str(), idx))
        .collect()
}

fn assert_refused_external_carrier(err: CodegenError) {
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "rust_external_collection_carrier_unsupported_not_yet"),
        "expected rust_external_collection_carrier_unsupported_not_yet, got: {err:?}"
    );
}

#[test]
fn shared_alias_mutation_across_provider_call_and_return_executes() {
    let mut providers = BTreeMap::new();
    providers.insert(
        "external_map:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "external_map/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let main_unit = caller_unit(
        "src/main.fab",
        "check_alias",
        "external_map:lib",
        "external",
        "bump_and_return",
        true,
        true,
        providers,
    );
    let pkg = make_package(
        Some("src/main.fab"),
        vec![module_spec(
            "src/main.fab",
            &[],
            vec![provider_spec("external", "external_map", &["lib"])],
        )],
    );
    let by_source = source_index(&pkg);
    let units = vec![main_unit];
    let planned = plan(&pkg, &units, &by_source, &BTreeMap::new(), &BTreeMap::new()).expect("plan");
    assert_eq!(planned.modules, vec![true]);
    assert_eq!(planned.providers.get(&vec!["lib".to_owned()]), Some(&true));

    let emitted = emit_emitter_package(&pkg, units, &EmitOptions::default()).expect("emit");
    assert_eq!(emitted.code.matches("pub mod lib {").count(), 1);
    assert!(
        emitted
            .code
            .contains("std::rc::Rc<std::cell::RefCell<std::collections::HashMap<"),
        "expected shared Rc<RefCell<HashMap>> representation:\n{}",
        emitted.code
    );

    if Command::new("rustc").arg("--version").output().is_ok() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = dir.path().join("lib.rs");
        let exe = dir.path().join("probe");
        let mut harness = emitted.code;
        harness.push_str(
            r#"
mod faber {
    #[derive(Debug)]
    pub enum Trap { TabulaKey }
    pub mod trap {
        pub fn some<T>(value: Option<T>, trap: super::Trap) -> T {
            value.unwrap_or_else(|| panic!("{trap:?}"))
        }
        pub fn exit_on_trap() {}
    }
    pub mod exact {
        pub fn add(a: i128, b: i128) -> i128 { a + b }
        pub fn mul(a: i128, b: i128) -> i128 { a * b }
        pub fn fit<T>(v: i128) -> T where T: TryFrom<i128>, T::Error: std::fmt::Debug {
            T::try_from(v).expect("fit")
        }
    }
}

#[test]
fn provider_alias_roundtrip() {
    assert_eq!(check_alias(), 984);
}
"#,
        );
        std::fs::write(&src, harness).expect("write generated rust");
        let compiled = Command::new("rustc")
            .args(["--edition", "2024", "--test", "-o"])
            .arg(&exe)
            .arg(&src)
            .output()
            .expect("invoke rustc");
        assert!(
            compiled.status.success(),
            "generated Rust failed to compile:\n{}",
            String::from_utf8_lossy(&compiled.stderr)
        );
        let ran = Command::new(&exe).output().expect("run generated test");
        assert!(
            ran.status.success(),
            "generated Rust test failed:\n{}{}",
            String::from_utf8_lossy(&ran.stdout),
            String::from_utf8_lossy(&ran.stderr)
        );
    }
}

#[test]
fn multiple_consumers_of_one_provider_share_single_decision() {
    let mut providers_a = BTreeMap::new();
    providers_a.insert(
        "external_map:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "external_map/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let mut providers_b = BTreeMap::new();
    providers_b.insert(
        "external_map:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "external_map/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let units = vec![
        caller_unit(
            "src/main.fab",
            "entry_check",
            "external_map:lib",
            "external",
            "bump_and_return",
            true,
            true,
            providers_a,
        ),
        caller_unit(
            "src/reader.fab",
            "reader_check",
            "external_map:lib",
            "external",
            "bump_and_return",
            false,
            false,
            providers_b,
        ),
    ];
    let pkg = make_package(
        Some("src/main.fab"),
        vec![
            module_spec(
                "src/main.fab",
                &[],
                vec![provider_spec("external", "external_map", &["lib"])],
            ),
            module_spec(
                "src/reader.fab",
                &["reader"],
                vec![provider_spec("external", "external_map", &["lib"])],
            ),
        ],
    );
    let by_source = source_index(&pkg);
    let planned = plan(&pkg, &units, &by_source, &BTreeMap::new(), &BTreeMap::new()).expect("plan");
    assert_eq!(planned.modules, vec![true, true]);
    assert_eq!(planned.providers.get(&vec!["lib".to_owned()]), Some(&true));

    let emitted = emit_emitter_package(&pkg, units, &EmitOptions::default()).expect("emit");
    assert_eq!(emitted.code.matches("pub mod lib {").count(), 1);
    assert_eq!(emitted.code.matches("pub mod reader {").count(), 1);
}

#[test]
fn transitive_provider_propagation_forward_and_reverse() {
    // Forward: shared main -> plain mid -> plain leaf.
    let mut mid_nested = BTreeMap::new();
    mid_nested.insert(
        "leaf_pkg:leaf".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "leaf_pkg/src/leaf.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let mut main_providers = BTreeMap::new();
    main_providers.insert(
        "mid_pkg:mid".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "mid_pkg/src/mid.fab",
            mid_nested,
            Some(("leaf_pkg:leaf", "leaf", "bump_and_return")),
        )))),
    );
    let fwd_units = vec![caller_unit(
        "src/main.fab",
        "entry_check",
        "mid_pkg:mid",
        "mid",
        "bump_and_return",
        true,
        true,
        main_providers,
    )];
    let fwd_pkg = make_package(
        Some("src/main.fab"),
        vec![module_spec(
            "src/main.fab",
            &[],
            vec![provider_spec("mid", "mid_pkg", &["mid"])],
        )],
    );
    let fwd_plan = plan(
        &fwd_pkg,
        &fwd_units,
        &source_index(&fwd_pkg),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .expect("forward plan");
    assert_eq!(fwd_plan.modules, vec![true]);
    assert_eq!(fwd_plan.providers.get(&vec!["mid".to_owned()]), Some(&true));
    assert_eq!(
        fwd_plan.providers.get(&vec!["leaf".to_owned()]),
        Some(&true)
    );

    // Reverse: plain main -> plain mid -> shared leaf.
    let mut rev_mid_nested = BTreeMap::new();
    rev_mid_nested.insert(
        "leaf_pkg:leaf".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(shared_provider_unit(
            "leaf_pkg/src/leaf.fab",
        )))),
    );
    let mut rev_main_providers = BTreeMap::new();
    rev_main_providers.insert(
        "mid_pkg:mid".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "mid_pkg/src/mid.fab",
            rev_mid_nested,
            Some(("leaf_pkg:leaf", "leaf", "bump_and_return")),
        )))),
    );
    let rev_units = vec![caller_unit(
        "src/main.fab",
        "entry_check",
        "mid_pkg:mid",
        "mid",
        "bump_and_return",
        false,
        true,
        rev_main_providers,
    )];
    let rev_pkg = make_package(
        Some("src/main.fab"),
        vec![module_spec(
            "src/main.fab",
            &[],
            vec![provider_spec("mid", "mid_pkg", &["mid"])],
        )],
    );
    let rev_plan = plan(
        &rev_pkg,
        &rev_units,
        &source_index(&rev_pkg),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .expect("reverse plan");
    assert_eq!(rev_plan.modules, vec![true]);
    assert_eq!(rev_plan.providers.get(&vec!["mid".to_owned()]), Some(&true));
    assert_eq!(
        rev_plan.providers.get(&vec!["leaf".to_owned()]),
        Some(&true)
    );
}

#[test]
fn matching_plain_shared_and_disconnected_plain_cases() {
    // Plain caller + plain provider + disconnected plain module stay plain.
    let mut plain_providers = BTreeMap::new();
    plain_providers.insert(
        "external_map:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "external_map/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let plain_units = vec![
        caller_unit(
            "src/main.fab",
            "entry_check",
            "external_map:lib",
            "external",
            "bump_and_return",
            false,
            true,
            plain_providers,
        ),
        disconnected_plain_unit("src/unrelated.fab"),
    ];
    let plain_pkg = make_package(
        Some("src/main.fab"),
        vec![
            module_spec(
                "src/main.fab",
                &[],
                vec![provider_spec("external", "external_map", &["lib"])],
            ),
            module_spec("src/unrelated.fab", &["unrelated"], Vec::new()),
        ],
    );
    let plain_plan = plan(
        &plain_pkg,
        &plain_units,
        &source_index(&plain_pkg),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .expect("plain plan");
    assert_eq!(plain_plan.modules, vec![false, false]);
    assert_eq!(
        plain_plan.providers.get(&vec!["lib".to_owned()]),
        Some(&false)
    );

    // Shared caller + shared provider agree, disconnected module stays plain.
    let mut shared_providers = BTreeMap::new();
    shared_providers.insert(
        "external_shared_map:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(shared_provider_unit(
            "external_shared_map/src/lib.fab",
        )))),
    );
    let shared_units = vec![
        caller_unit(
            "src/main.fab",
            "entry_check",
            "external_shared_map:lib",
            "external",
            "bump_and_return",
            true,
            true,
            shared_providers,
        ),
        disconnected_plain_unit("src/unrelated.fab"),
    ];
    let shared_pkg = make_package(
        Some("src/main.fab"),
        vec![
            module_spec(
                "src/main.fab",
                &[],
                vec![provider_spec("external", "external_shared_map", &["lib"])],
            ),
            module_spec("src/unrelated.fab", &["unrelated"], Vec::new()),
        ],
    );
    let shared_plan = plan(
        &shared_pkg,
        &shared_units,
        &source_index(&shared_pkg),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .expect("shared plan");
    assert_eq!(shared_plan.modules, vec![true, false]);
    assert_eq!(
        shared_plan.providers.get(&vec!["lib".to_owned()]),
        Some(&true)
    );
}

#[test]
fn retains_refusal_for_unprovable_and_external_norma_boundaries() {
    // 1. Missing carried provider.
    let missing_units = vec![caller_unit(
        "src/main.fab",
        "entry_check",
        "unknown_map:lib",
        "external",
        "bump_and_return",
        true,
        true,
        BTreeMap::new(),
    )];
    let missing_pkg = make_package(
        Some("src/main.fab"),
        vec![module_spec(
            "src/main.fab",
            &[],
            vec![provider_spec("external", "unknown_map", &["lib"])],
        )],
    );
    let err = plan(
        &missing_pkg,
        &missing_units,
        &source_index(&missing_pkg),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .err()
    .expect("missing provider must be refused");
    assert_refused_external_carrier(err);

    // 2. Failed nested provider.
    let mut failed_nested = BTreeMap::new();
    failed_nested.insert(
        "leaf_pkg:leaf".to_owned(),
        LoadedProviderEntry::Failed {
            message: "unavailable".to_owned(),
        },
    );
    let mut main_providers = BTreeMap::new();
    main_providers.insert(
        "mid_pkg:mid".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "mid_pkg/src/mid.fab",
            failed_nested,
            Some(("leaf_pkg:leaf", "leaf", "bump_and_return")),
        )))),
    );
    let failed_units = vec![caller_unit(
        "src/main.fab",
        "entry_check",
        "mid_pkg:mid",
        "mid",
        "bump_and_return",
        false,
        true,
        main_providers,
    )];
    let failed_pkg = make_package(
        Some("src/main.fab"),
        vec![module_spec(
            "src/main.fab",
            &[],
            vec![provider_spec("mid", "mid_pkg", &["mid"])],
        )],
    );
    let err = plan(
        &failed_pkg,
        &failed_units,
        &source_index(&failed_pkg),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .err()
    .expect("failed nested provider must be refused");
    assert_refused_external_carrier(err);

    // 3. Two distinct provider identities colliding on `["lib"]`.
    let mut prov_a = BTreeMap::new();
    prov_a.insert(
        "prov_a:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "prov_a/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let mut prov_b = BTreeMap::new();
    prov_b.insert(
        "prov_b:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "prov_b/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let colliding_units = vec![
        caller_unit(
            "src/main.fab",
            "entry_check",
            "prov_a:lib",
            "external",
            "bump_and_return",
            true,
            true,
            prov_a,
        ),
        caller_unit(
            "src/other.fab",
            "other_check",
            "prov_b:lib",
            "external",
            "bump_and_return",
            false,
            false,
            prov_b,
        ),
    ];
    let colliding_pkg = make_package(
        Some("src/main.fab"),
        vec![
            module_spec(
                "src/main.fab",
                &[],
                vec![provider_spec("external", "prov_a", &["lib"])],
            ),
            module_spec(
                "src/other.fab",
                &["other"],
                vec![provider_spec("external", "prov_b", &["lib"])],
            ),
        ],
    );
    let err = plan(
        &colliding_pkg,
        &colliding_units,
        &source_index(&colliding_pkg),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .err()
    .expect("colliding provider segments must be refused");
    assert_refused_external_carrier(err);

    // 4. Provider segments colliding with a local package module.
    let mut local_collision_providers = BTreeMap::new();
    local_collision_providers.insert(
        "external_map:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "external_map/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let local_collision_units = vec![
        caller_unit(
            "src/main.fab",
            "entry_check",
            "external_map:lib",
            "external",
            "bump_and_return",
            true,
            true,
            local_collision_providers,
        ),
        disconnected_plain_unit("src/lib.fab"),
    ];
    let local_collision_pkg = make_package(
        Some("src/main.fab"),
        vec![
            module_spec(
                "src/main.fab",
                &[],
                vec![provider_spec("external", "external_map", &["lib"])],
            ),
            module_spec("src/lib.fab", &["lib"], Vec::new()),
        ],
    );
    let err = plan(
        &local_collision_pkg,
        &local_collision_units,
        &source_index(&local_collision_pkg),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .err()
    .expect("provider colliding with local module must be refused");
    assert_refused_external_carrier(err);

    // 5. External Norma ABI mismatch stays refused, matching succeeds.
    let mut external_plan = BTreeMap::new();
    external_plan.insert(vec!["lib".to_owned()], vec!["lib".to_owned()]);
    let mut ext_providers = BTreeMap::new();
    ext_providers.insert(
        "norma:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "norma/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let ext_shared_units = vec![caller_unit(
        "src/main.fab",
        "entry_check",
        "norma:lib",
        "external",
        "bump_and_return",
        true,
        true,
        ext_providers,
    )];
    let ext_pkg = make_package(
        Some("src/main.fab"),
        vec![module_spec(
            "src/main.fab",
            &[],
            vec![provider_spec("external", "norma", &["lib"])],
        )],
    );
    let err = plan(
        &ext_pkg,
        &ext_shared_units,
        &source_index(&ext_pkg),
        &BTreeMap::new(),
        &external_plan,
    )
    .err()
    .expect("external Norma mismatch must be refused");
    assert_refused_external_carrier(err);

    let mut ext_plain_providers = BTreeMap::new();
    ext_plain_providers.insert(
        "norma:lib".to_owned(),
        LoadedProviderEntry::Unit(Box::new(unit_into_provider(plain_provider_unit(
            "norma/src/lib.fab",
            BTreeMap::new(),
            None,
        )))),
    );
    let ext_plain_units = vec![caller_unit(
        "src/main.fab",
        "entry_check",
        "norma:lib",
        "external",
        "bump_and_return",
        false,
        true,
        ext_plain_providers,
    )];
    let matched = plan(
        &ext_pkg,
        &ext_plain_units,
        &source_index(&ext_pkg),
        &BTreeMap::new(),
        &external_plan,
    )
    .expect("external Norma matching plain carrier succeeds");
    assert_eq!(matched.modules, vec![false]);
    assert!(!matched.providers.contains_key(&vec!["lib".to_owned()]));
}
