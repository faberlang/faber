use super::*;
use crate::loaded_adapter::EmitOptions;
use radix_hir::{
    DefId, FailableFacts, HirAnnotation, HirAnnotationField, HirAnnotationValue, HirBlock,
    HirCallArg, HirDeprecationTable, HirExpression, HirExpressionKind, HirField, HirFunction,
    HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize,
    HirModule, HirParam, HirParamMode, HirPresentation, HirStatement, HirStatementKind, HirStruct,
    LibraryRegistry, TensorEdgePolicyTable, shape_obligations::ShapeObligationTable,
};
use radix_hir_fhir::artifact::{
    DisplayTokensWire, FileExportSnapshot, FileInterfaceSnapshot, FunctionFactTableWire,
    FunctionProvenanceTableWire, InterfaceLibraryIdentityWire, KernelEligibilityWire,
    KernelRequirementsWire, ResolverSnapshot, SourceIdentity, StructFieldSnapshot,
};
use radix_hir_fhir::emitter_package::{EmitterModule, EmitterPackage};
use radix_hir_fhir::loaded::{
    LoadedProvider, LoadedProviderEntry, LoadedUnit, ProviderMetadata, UnitMetadata,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_syntax::{CallablePosture, FieldModifier, MemberVisibility, Visibility};
use radix_types::{FuncSig, ParamType, Primitive, SemanticParamMode, Type, TypeId, TypeTable};
use std::collections::BTreeMap;
use std::process::Command;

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

fn empty_provider_meta(hir: HirModule, resolver: ResolverSnapshot) -> ProviderMetadata {
    ProviderMetadata {
        conversation_constructor: None,
        hir,
        resolver,
    }
}

fn make_provider(
    hir: HirModule,
    resolver: ResolverSnapshot,
    types: TypeTable,
    interner: Interner,
    nested: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedProviderEntry {
    LoadedProviderEntry::Unit(Box::new(LoadedProvider {
        artifact: empty_provider_meta(hir, resolver),
        types,
        interner,
        tensor_edge_policies: TensorEdgePolicyTable::default(),
        shape_obligations: ShapeObligationTable::default(),
        radix_lanes: Vec::new(),
        kernel_eligibility: KernelEligibilityWire::default(),
        nested,
        local_constant_facts: Vec::new(),
    }))
}

fn make_unit(
    hir: HirModule,
    resolver: ResolverSnapshot,
    types: TypeTable,
    interner: Interner,
    provider_units: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedUnit {
    LoadedUnit {
        artifact: UnitMetadata {
            schema_version: radix_hir_fhir::SCHEMA_VERSION,
            shape_hash: 0,
            source_identity: SourceIdentity {
                content_hash: String::new(),
                relative_path: "main.fab".into(),
            },
            hir,
            presentation: HirPresentation::empty(),
            local_constant_facts: Vec::new(),
            cli_program: None,
            radix_lanes: Vec::new(),
            resolver,
            libraries: LibraryRegistry::default(),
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
            deprecations: HirDeprecationTable::default(),
        },
        types,
        interner,
        tensor_edge_policies: TensorEdgePolicyTable::default(),
        shape_obligations: ShapeObligationTable::default(),
        provider_units,
        failable_facts: FailableFacts::default(),
        cli_program: None,
        display_tokens: DisplayTokens::latin(),
    }
}

fn make_fn(
    name: Symbol,
    params: Vec<HirParam>,
    ret_ty: Option<TypeId>,
    body: Option<HirBlock>,
) -> Box<HirFunction> {
    Box::new(HirFunction {
        name,
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty,
        err_ty: None,
        body,
        is_generator: false,
        is_kernel: false,
        posture: CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    })
}

fn make_param(def_id: DefId, name: Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id,
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: Span::default(),
    }
}

fn make_arg(expr: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr,
        span: Span::default(),
    }
}

fn make_local(def_id: DefId, name: Symbol, ty: TypeId, init: HirExpression) -> HirLocal {
    HirLocal {
        def_id,
        name,
        ty: Some(ty),
        init: Some(init),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: HirLocalSize::None,
    }
}

fn make_expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::default(),
    }
}

fn import_item(
    hir_id: u32,
    def_id: DefId,
    path: Symbol,
    items: Vec<HirImportItem>,
    selective: bool,
) -> HirItem {
    HirItem {
        id: HirId(hir_id),
        def_id,
        kind: HirItemKind::Import(HirImport {
            path,
            visibility: Visibility::Private,
            items,
            selective,
            target: None,
        }),
        annotations: Vec::new(),
        span: Span::default(),
    }
}

fn route_annotation(interner: &mut Interner, route: &str, external: bool) -> HirAnnotation {
    let family = interner.intern("ad");
    let mut fields = vec![HirAnnotationField {
        name: interner.intern("route"),
        value: HirAnnotationValue::String(interner.intern(route)),
        span: Span::default(),
    }];
    if external {
        fields.push(HirAnnotationField {
            name: interner.intern("external"),
            value: HirAnnotationValue::Bool(true),
            span: Span::default(),
        });
    }
    HirAnnotation::with_fields(family, fields, Span::default())
}

fn empty_interface(
    provider: &str,
    module_path: Vec<&str>,
    exports: Vec<(Symbol, FileExportSnapshot)>,
) -> FileInterfaceSnapshot {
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
        identity: Some(InterfaceLibraryIdentityWire {
            provider: provider.to_owned(),
            package: None,
            module_path: module_path.into_iter().map(str::to_owned).collect(),
        }),
        shader_contract_roles: Vec::new(),
        module_deprecation: None,
        deprecated: Vec::new(),
        deprecated_members: Vec::new(),
    }
}

fn struct_export(
    def_id: DefId,
    ty: TypeId,
    title: Symbol,
    count: Symbol,
    str_ty: TypeId,
    int_ty: TypeId,
) -> FileExportSnapshot {
    FileExportSnapshot::Struct {
        def_id,
        ty,
        type_params: Vec::new(),
        fields: vec![
            StructFieldSnapshot {
                name: title,
                ty: str_ty,
                optional: false,
                required: true,
                modifier: Some(FieldModifier::Let),
                visibility: MemberVisibility::Public,
                init: None,
            },
            StructFieldSnapshot {
                name: count,
                ty: int_ty,
                optional: false,
                required: true,
                modifier: Some(FieldModifier::Let),
                visibility: MemberVisibility::Public,
                init: None,
            },
        ],
        methods: Vec::new(),
        is_json: false,
        implements: Vec::new(),
    }
}

fn fn_export(params: Vec<TypeId>, ret: TypeId) -> FileExportSnapshot {
    FileExportSnapshot::Function(FuncSig {
        type_params: Vec::new(),
        params: params
            .into_iter()
            .map(|ty| ParamType {
                ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            })
            .collect(),
        ret,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    })
}

/// Build leaf provider `app_core:item` declaring `class Tag`.
fn build_item_provider() -> LoadedProviderEntry {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let tag_sym = interner.intern("Tag");
    let label_sym = interner.intern("label");
    let tag_def = DefId(5);
    let _tag_ty = types.intern(Type::Struct(tag_def));

    let hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: tag_def,
            kind: HirItemKind::Struct(HirStruct {
                name: tag_sym,
                type_params: Vec::new(),
                fields: vec![HirField {
                    def_id: DefId(6),
                    name: label_sym,
                    ty: str_ty,
                    modifier: Some(FieldModifier::Let),
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: Span::default(),
                }],
                methods: Vec::new(),
                implements: Vec::new(),
            }),
            annotations: Vec::new(),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    make_provider(hir, empty_resolver(), types, interner, BTreeMap::new())
}

/// Build `app_core:library` with `class Item`, `fn make_item`, and `fn total_count`.
/// Also carries a depth-2 relative provider `./item.fab` (`app_core:item`) whose `Tag`
/// type is referenced transitively from the consumer.
fn build_library_provider() -> LoadedProviderEntry {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let item_mod_path = interner.intern("./item.fab");
    let item_mod_sym = interner.intern("item_mod");
    let tag_sym = interner.intern("Tag");
    let label_sym = interner.intern("label");
    let item_sym = interner.intern("Item");
    let title_sym = interner.intern("title");
    let count_sym = interner.intern("count");
    let make_sym = interner.intern("make_item");
    let total_sym = interner.intern("total_count");
    let item_mod_def = DefId(8);
    let tag_def = DefId(9);
    let tag_ty = types.intern(Type::Struct(tag_def));
    let item_def = DefId(10);
    let item_ty = types.intern(Type::Struct(item_def));
    let p_title = DefId(11);
    let p_count = DefId(12);
    let p_item = DefId(13);

    let hir = HirModule {
        items: vec![
            import_item(
                0,
                DefId(7),
                item_mod_path,
                vec![HirImportItem {
                    def_id: item_mod_def,
                    name: item_mod_sym,
                    alias: None,
                }],
                false,
            ),
            HirItem {
                id: HirId(1),
                def_id: item_def,
                kind: HirItemKind::Struct(HirStruct {
                    name: item_sym,
                    type_params: Vec::new(),
                    fields: vec![
                        HirField {
                            def_id: DefId(14),
                            name: title_sym,
                            ty: str_ty,
                            modifier: Some(FieldModifier::Let),
                            sponte: false,
                            annotations: Vec::new(),
                            init: None,
                            span: Span::default(),
                        },
                        HirField {
                            def_id: DefId(15),
                            name: count_sym,
                            ty: int_ty,
                            modifier: Some(FieldModifier::Let),
                            sponte: false,
                            annotations: Vec::new(),
                            init: None,
                            span: Span::default(),
                        },
                    ],
                    methods: Vec::new(),
                    implements: Vec::new(),
                }),
                annotations: Vec::new(),
                span: Span::default(),
            },
            HirItem {
                id: HirId(2),
                def_id: DefId(16),
                kind: HirItemKind::Function(make_fn(
                    make_sym,
                    vec![
                        make_param(p_title, title_sym, str_ty),
                        make_param(p_count, count_sym, int_ty),
                    ],
                    Some(item_ty),
                    Some(HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(3),
                            kind: HirStatementKind::Return(Some(make_expr(
                                4,
                                HirExpressionKind::Struct(
                                    item_def,
                                    vec![
                                        (
                                            title_sym,
                                            make_expr(5, HirExpressionKind::Path(p_title), str_ty),
                                        ),
                                        (
                                            count_sym,
                                            make_expr(6, HirExpressionKind::Path(p_count), int_ty),
                                        ),
                                    ],
                                ),
                                item_ty,
                            ))),
                            span: Span::default(),
                        }],
                        None,
                        Span::default(),
                    )),
                )),
                annotations: Vec::new(),
                span: Span::default(),
            },
            HirItem {
                id: HirId(7),
                def_id: DefId(17),
                kind: HirItemKind::Function(make_fn(
                    total_sym,
                    vec![make_param(p_item, item_sym, item_ty)],
                    Some(int_ty),
                    Some(HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(8),
                            kind: HirStatementKind::Return(Some(make_expr(
                                9,
                                HirExpressionKind::Field(
                                    Box::new(make_expr(
                                        10,
                                        HirExpressionKind::Path(p_item),
                                        item_ty,
                                    )),
                                    count_sym,
                                ),
                                int_ty,
                            ))),
                            span: Span::default(),
                        }],
                        None,
                        Span::default(),
                    )),
                )),
                annotations: Vec::new(),
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut resolver = empty_resolver();
    resolver.file_interfaces.push((
        item_mod_sym,
        empty_interface(
            "app_core",
            vec!["store", "library.fab", "item.fab"],
            vec![(
                tag_sym,
                FileExportSnapshot::Struct {
                    def_id: tag_def,
                    ty: tag_ty,
                    type_params: Vec::new(),
                    fields: vec![StructFieldSnapshot {
                        name: label_sym,
                        ty: str_ty,
                        optional: false,
                        required: true,
                        modifier: Some(FieldModifier::Let),
                        visibility: MemberVisibility::Public,
                        init: None,
                    }],
                    methods: Vec::new(),
                    is_json: false,
                    implements: Vec::new(),
                },
            )],
        ),
    ));
    resolver.module_bindings.push((item_mod_def, item_mod_sym));
    let mut nested = BTreeMap::new();
    nested.insert("./item.fab".to_owned(), build_item_provider());
    make_provider(hir, resolver, types, interner, nested)
}

/// Build `app_core:bare_user` importing bare package-form `"library"` to verify
/// deduplication against `"./library.fab"` and `"app_core:library"`.
fn build_bare_user_provider() -> LoadedProviderEntry {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let lib_path = interner.intern("library");
    let lib_sym = interner.intern("lib");
    let item_sym = interner.intern("Item");
    let title_sym = interner.intern("title");
    let count_sym = interner.intern("count");
    let make_sym = interner.intern("make_item");
    let make_bare_sym = interner.intern("make_bare");
    let lib_def = DefId(40);
    let item_def = DefId(41);
    let item_ty = types.intern(Type::Struct(item_def));
    let p_title = DefId(42);

    let hir = HirModule {
        items: vec![
            import_item(
                1,
                DefId(39),
                lib_path,
                vec![HirImportItem {
                    def_id: lib_def,
                    name: lib_sym,
                    alias: None,
                }],
                false,
            ),
            HirItem {
                id: HirId(2),
                def_id: DefId(43),
                kind: HirItemKind::Function(make_fn(
                    make_bare_sym,
                    vec![make_param(p_title, title_sym, str_ty)],
                    Some(item_ty),
                    Some(HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(3),
                            kind: HirStatementKind::Return(Some(make_expr(
                                4,
                                HirExpressionKind::Call(
                                    Box::new(make_expr(
                                        5,
                                        HirExpressionKind::Field(
                                            Box::new(make_expr(
                                                6,
                                                HirExpressionKind::Path(lib_def),
                                                int_ty,
                                            )),
                                            make_sym,
                                        ),
                                        item_ty,
                                    )),
                                    Vec::new(),
                                    vec![
                                        make_arg(make_expr(
                                            7,
                                            HirExpressionKind::Path(p_title),
                                            str_ty,
                                        )),
                                        make_arg(make_expr(
                                            8,
                                            HirExpressionKind::Literal(HirLiteral::Int(7)),
                                            int_ty,
                                        )),
                                    ],
                                    None,
                                ),
                                item_ty,
                            ))),
                            span: Span::default(),
                        }],
                        None,
                        Span::default(),
                    )),
                )),
                annotations: Vec::new(),
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut resolver = empty_resolver();
    resolver.file_interfaces.push((
        lib_sym,
        empty_interface(
            "app_core",
            vec!["library"],
            vec![
                (
                    item_sym,
                    struct_export(item_def, item_ty, title_sym, count_sym, str_ty, int_ty),
                ),
                (make_sym, fn_export(vec![str_ty, int_ty], item_ty)),
            ],
        ),
    ));
    resolver.module_bindings.push((lib_def, lib_sym));
    let mut nested = BTreeMap::new();
    nested.insert("library".to_owned(), build_library_provider());
    make_provider(hir, resolver, types, interner, nested)
}

/// Build `app_core:store` importing `"./library.fab" let lib` and returning `lib.Item`.
fn build_store_provider() -> LoadedProviderEntry {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let lib_path = interner.intern("./library.fab");
    let lib_sym = interner.intern("lib");
    let item_sym = interner.intern("Item");
    let title_sym = interner.intern("title");
    let count_sym = interner.intern("count");
    let make_sym = interner.intern("make_item");
    let get_item_sym = interner.intern("get_item");
    let lib_def = DefId(20);
    let item_def = DefId(21);
    let item_ty = types.intern(Type::Struct(item_def));
    let p_title = DefId(22);

    let hir = HirModule {
        items: vec![
            import_item(
                1,
                DefId(19),
                lib_path,
                vec![HirImportItem {
                    def_id: lib_def,
                    name: lib_sym,
                    alias: None,
                }],
                false,
            ),
            HirItem {
                id: HirId(2),
                def_id: DefId(23),
                kind: HirItemKind::Function(make_fn(
                    get_item_sym,
                    vec![make_param(p_title, title_sym, str_ty)],
                    Some(item_ty),
                    Some(HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(3),
                            kind: HirStatementKind::Return(Some(make_expr(
                                4,
                                HirExpressionKind::Call(
                                    Box::new(make_expr(
                                        5,
                                        HirExpressionKind::Field(
                                            Box::new(make_expr(
                                                6,
                                                HirExpressionKind::Path(lib_def),
                                                int_ty,
                                            )),
                                            make_sym,
                                        ),
                                        item_ty,
                                    )),
                                    Vec::new(),
                                    vec![
                                        make_arg(make_expr(
                                            7,
                                            HirExpressionKind::Path(p_title),
                                            str_ty,
                                        )),
                                        make_arg(make_expr(
                                            8,
                                            HirExpressionKind::Literal(HirLiteral::Int(41)),
                                            int_ty,
                                        )),
                                    ],
                                    None,
                                ),
                                item_ty,
                            ))),
                            span: Span::default(),
                        }],
                        None,
                        Span::default(),
                    )),
                )),
                annotations: Vec::new(),
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut resolver = empty_resolver();
    resolver.file_interfaces.push((
        lib_sym,
        empty_interface(
            "app_core",
            vec!["store", "library.fab"],
            vec![
                (
                    item_sym,
                    struct_export(item_def, item_ty, title_sym, count_sym, str_ty, int_ty),
                ),
                (make_sym, fn_export(vec![str_ty, int_ty], item_ty)),
            ],
        ),
    ));
    resolver.module_bindings.push((lib_def, lib_sym));

    let mut nested = BTreeMap::new();
    nested.insert("./library.fab".to_owned(), build_library_provider());
    make_provider(hir, resolver, types, interner, nested)
}

/// Build `apple:app` declaring an external host route `apple:app/activate`.
fn build_apple_provider() -> LoadedProviderEntry {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let ext_ann = route_annotation(&mut interner, "apple:app/activate", true);
    let ext_name = interner.intern("__ext_activate");
    let activate_name = interner.intern("activate");
    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: DefId(30),
                kind: HirItemKind::Function(make_fn(ext_name, Vec::new(), Some(void_ty), None)),
                annotations: vec![ext_ann],
                span: Span::default(),
            },
            HirItem {
                id: HirId(2),
                def_id: DefId(31),
                kind: HirItemKind::Function(make_fn(
                    activate_name,
                    Vec::new(),
                    Some(void_ty),
                    Some(HirBlock::simple(Vec::new(), None, Span::default())),
                )),
                annotations: Vec::new(),
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    make_provider(hir, empty_resolver(), types, interner, BTreeMap::new())
}

#[test]
fn carried_library_provider_emits_swift6_and_typechecks() {
    // Helper checks for key canonicalization, lookup, sanitization, and collision avoidance.
    assert_eq!(
        canonical_provider_key(Some("app_core:store"), "./library.fab"),
        "app_core:library"
    );
    assert_eq!(
        canonical_provider_key(Some("app_core:library"), "./item.fab"),
        "app_core:item"
    );
    assert_eq!(
        canonical_provider_key(Some("app_core:store"), "library"),
        "app_core:library"
    );
    assert_eq!(
        canonical_provider_key(Some("app_core:store"), "sub/helper.fab"),
        "app_core:sub/helper"
    );
    assert_eq!(
        canonical_provider_key(Some("app_core:sub/store"), "../shared.fab"),
        "app_core:shared"
    );
    assert_eq!(
        canonical_provider_key(None, "faber:custom.fab"),
        "norma:custom"
    );
    assert_eq!(
        identity_provider_key(Some("app_core:store"), "./library.fab").as_deref(),
        Some("app_core:store/library.fab")
    );
    assert_eq!(
        identity_provider_key(Some("app_core:store/library.fab"), "./item.fab").as_deref(),
        Some("app_core:store/library.fab/item.fab")
    );
    assert_eq!(
        identity_provider_key(Some("app_core:store"), "library").as_deref(),
        Some("app_core:library")
    );
    assert_eq!(
        identity_provider_key(Some("app_core:store"), "sub/helper.fab").as_deref(),
        Some("app_core:sub/helper.fab")
    );
    assert_eq!(
        identity_provider_key(None, "faber:custom.fab").as_deref(),
        Some("norma:custom.fab")
    );
    let mut used = HashSet::from(["App_core_library".to_owned()]);
    let entry_decls = HashSet::from(["App_core_library_2".to_owned()]);
    assert_eq!(
        allocate_provider_namespace("app_core:library", &mut used, &entry_decls),
        "App_core_library_3"
    );

    // Build consumer entry importing:
    // - `app_core:store` (namespace import; carries nested `./library.fab` transitively)
    // - `app_core:library` (selective import; must deduplicate with nested `./library.fab`)
    // - `apple:app` (namespace import; carries external route `apple:app/activate`)
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let store_path = interner.intern("app_core:store");
    let store_sym = interner.intern("store");
    let bare_user_path = interner.intern("app_core:bare_user");
    let bare_user_sym = interner.intern("bare_user");
    let lib_path = interner.intern("app_core:library");
    let lib_sym = interner.intern("lib");
    let item_mod_sym = interner.intern("item_mod");
    let apple_path = interner.intern("apple:app");
    let apple_sym = interner.intern("apple_app");

    let tag_sym = interner.intern("Tag");
    let label_sym = interner.intern("label");
    let item_sym = interner.intern("Item");
    let title_sym = interner.intern("title");
    let count_sym = interner.intern("count");
    let make_sym = interner.intern("make_item");
    let make_bare_sym = interner.intern("make_bare");
    let mk_sym = interner.intern("mk");
    let total_sym = interner.intern("total_count");
    let get_item_sym = interner.intern("get_item");
    let activate_sym = interner.intern("activate");
    let host_score_sym = interner.intern("host_score");
    let item_local_sym = interner.intern("item");

    let store_def = DefId(100);
    let mk_def = DefId(101);
    let apple_def = DefId(102);
    let item_def = DefId(103);
    let bare_user_def = DefId(108);
    let tag_def = DefId(109);
    let tag_ty = types.intern(Type::Struct(tag_def));
    let item_ty = types.intern(Type::Struct(item_def));
    let p_title = DefId(104);
    let l_item = DefId(105);

    let hir = HirModule {
        items: vec![
            import_item(
                1,
                DefId(90),
                store_path,
                vec![HirImportItem {
                    def_id: store_def,
                    name: store_sym,
                    alias: None,
                }],
                false,
            ),
            import_item(
                2,
                DefId(91),
                lib_path,
                vec![HirImportItem {
                    def_id: mk_def,
                    name: make_sym,
                    alias: Some(mk_sym),
                }],
                true,
            ),
            import_item(
                3,
                DefId(92),
                apple_path,
                vec![HirImportItem {
                    def_id: apple_def,
                    name: apple_sym,
                    alias: None,
                }],
                false,
            ),
            import_item(
                22,
                DefId(93),
                bare_user_path,
                vec![HirImportItem {
                    def_id: bare_user_def,
                    name: bare_user_sym,
                    alias: None,
                }],
                false,
            ),
            HirItem {
                id: HirId(4),
                def_id: DefId(106),
                kind: HirItemKind::Function(make_fn(
                    host_score_sym,
                    vec![make_param(p_title, title_sym, str_ty)],
                    Some(int_ty),
                    Some(HirBlock::simple(
                        vec![
                            HirStatement {
                                id: HirId(5),
                                kind: HirStatementKind::Local(make_local(
                                    l_item,
                                    item_local_sym,
                                    item_ty,
                                    make_expr(
                                        6,
                                        HirExpressionKind::Call(
                                            Box::new(make_expr(
                                                7,
                                                HirExpressionKind::Field(
                                                    Box::new(make_expr(
                                                        8,
                                                        HirExpressionKind::Path(store_def),
                                                        int_ty,
                                                    )),
                                                    get_item_sym,
                                                ),
                                                item_ty,
                                            )),
                                            Vec::new(),
                                            vec![make_arg(make_expr(
                                                9,
                                                HirExpressionKind::Path(p_title),
                                                str_ty,
                                            ))],
                                            None,
                                        ),
                                        item_ty,
                                    ),
                                )),
                                span: Span::default(),
                            },
                            HirStatement {
                                id: HirId(10),
                                kind: HirStatementKind::Expr(make_expr(
                                    11,
                                    HirExpressionKind::Call(
                                        Box::new(make_expr(
                                            12,
                                            HirExpressionKind::Field(
                                                Box::new(make_expr(
                                                    13,
                                                    HirExpressionKind::Path(apple_def),
                                                    void_ty,
                                                )),
                                                activate_sym,
                                            ),
                                            void_ty,
                                        )),
                                        Vec::new(),
                                        Vec::new(),
                                        None,
                                    ),
                                    void_ty,
                                )),
                                span: Span::default(),
                            },
                            HirStatement {
                                id: HirId(14),
                                kind: HirStatementKind::Local(make_local(
                                    DefId(107),
                                    interner.intern("other"),
                                    item_ty,
                                    make_expr(
                                        15,
                                        HirExpressionKind::Call(
                                            Box::new(make_expr(
                                                16,
                                                HirExpressionKind::Path(mk_def),
                                                item_ty,
                                            )),
                                            Vec::new(),
                                            vec![
                                                make_arg(make_expr(
                                                    17,
                                                    HirExpressionKind::Path(p_title),
                                                    str_ty,
                                                )),
                                                make_arg(make_expr(
                                                    18,
                                                    HirExpressionKind::Literal(HirLiteral::Int(1)),
                                                    int_ty,
                                                )),
                                            ],
                                            None,
                                        ),
                                        item_ty,
                                    ),
                                )),
                                span: Span::default(),
                            },
                            HirStatement {
                                id: HirId(23),
                                kind: HirStatementKind::Local(make_local(
                                    DefId(110),
                                    interner.intern("bare_item"),
                                    item_ty,
                                    make_expr(
                                        24,
                                        HirExpressionKind::Call(
                                            Box::new(make_expr(
                                                25,
                                                HirExpressionKind::Field(
                                                    Box::new(make_expr(
                                                        26,
                                                        HirExpressionKind::Path(bare_user_def),
                                                        int_ty,
                                                    )),
                                                    make_bare_sym,
                                                ),
                                                item_ty,
                                            )),
                                            Vec::new(),
                                            vec![make_arg(make_expr(
                                                27,
                                                HirExpressionKind::Path(p_title),
                                                str_ty,
                                            ))],
                                            None,
                                        ),
                                        item_ty,
                                    ),
                                )),
                                span: Span::default(),
                            },
                            HirStatement {
                                id: HirId(28),
                                kind: HirStatementKind::Local(make_local(
                                    DefId(111),
                                    interner.intern("tag"),
                                    tag_ty,
                                    make_expr(
                                        29,
                                        HirExpressionKind::Struct(
                                            tag_def,
                                            vec![(
                                                label_sym,
                                                make_expr(
                                                    30,
                                                    HirExpressionKind::Path(p_title),
                                                    str_ty,
                                                ),
                                            )],
                                        ),
                                        tag_ty,
                                    ),
                                )),
                                span: Span::default(),
                            },
                            HirStatement {
                                id: HirId(19),
                                kind: HirStatementKind::Return(Some(make_expr(
                                    20,
                                    HirExpressionKind::Field(
                                        Box::new(make_expr(
                                            21,
                                            HirExpressionKind::Path(l_item),
                                            item_ty,
                                        )),
                                        count_sym,
                                    ),
                                    int_ty,
                                ))),
                                span: Span::default(),
                            },
                        ],
                        None,
                        Span::default(),
                    )),
                )),
                annotations: Vec::new(),
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut resolver = empty_resolver();
    resolver.file_interfaces.push((
        store_sym,
        empty_interface(
            "app_core",
            vec!["store"],
            vec![(get_item_sym, fn_export(vec![str_ty], item_ty))],
        ),
    ));
    // Transitive identity from `app_core:store`'s relative `./library.fab` import.
    resolver.file_interfaces.push((
        lib_sym,
        empty_interface(
            "app_core",
            vec!["store", "library.fab"],
            vec![
                (
                    item_sym,
                    struct_export(item_def, item_ty, title_sym, count_sym, str_ty, int_ty),
                ),
                (make_sym, fn_export(vec![str_ty, int_ty], item_ty)),
                (total_sym, fn_export(vec![item_ty], int_ty)),
            ],
        ),
    ));
    resolver.file_interfaces.push((
        lib_path,
        empty_interface(
            "app_core",
            vec!["library"],
            vec![(make_sym, fn_export(vec![str_ty, int_ty], item_ty))],
        ),
    ));
    // Depth-2 relative identity from `app_core:store -> ./library.fab -> ./item.fab`.
    resolver.file_interfaces.push((
        item_mod_sym,
        empty_interface(
            "app_core",
            vec!["store", "library.fab", "item.fab"],
            vec![(
                tag_sym,
                FileExportSnapshot::Struct {
                    def_id: tag_def,
                    ty: tag_ty,
                    type_params: Vec::new(),
                    fields: vec![StructFieldSnapshot {
                        name: label_sym,
                        ty: str_ty,
                        optional: false,
                        required: true,
                        modifier: Some(FieldModifier::Let),
                        visibility: MemberVisibility::Public,
                        init: None,
                    }],
                    methods: Vec::new(),
                    is_json: false,
                    implements: Vec::new(),
                },
            )],
        ),
    ));
    resolver.file_interfaces.push((
        bare_user_sym,
        empty_interface(
            "app_core",
            vec!["bare_user"],
            vec![(make_bare_sym, fn_export(vec![str_ty], item_ty))],
        ),
    ));
    resolver.file_interfaces.push((
        apple_sym,
        empty_interface(
            "apple",
            vec!["app"],
            vec![(activate_sym, fn_export(Vec::new(), void_ty))],
        ),
    ));
    resolver.module_bindings.push((store_def, store_sym));
    resolver.module_bindings.push((apple_def, apple_sym));
    resolver
        .module_bindings
        .push((bare_user_def, bare_user_sym));

    let mut provider_units = BTreeMap::new();
    provider_units.insert("app_core:store".to_owned(), build_store_provider());
    provider_units.insert("app_core:bare_user".to_owned(), build_bare_user_provider());
    provider_units.insert("app_core:library".to_owned(), build_library_provider());
    provider_units.insert("apple:app".to_owned(), build_apple_provider());

    let unit = make_unit(hir, resolver, types, interner, provider_units);
    let package = EmitterPackage {
        version: 1,
        manifest: None,
        entry: Some("main.fab".into()),
        modules: vec![EmitterModule {
            source: "main.fab".into(),
            segments: Vec::new(),
            document: "module-0.fab".into(),
            imports: Vec::new(),
            providers: Vec::new(),
            module_digest: None,
            kind: "module".into(),
            owner: None,
            unit_id: None,
        }],
        device: None,
        test_focus: None,
    };

    let output =
        emit_swift_package_units_with_options(&package, &[unit], &EmitOptions { library: true })
            .expect("carried library providers should emit Swift 6");
    let code = &output.code;

    // Relative `./library.fab`, bare `library`, and direct `app_core:library`
    // all deduplicate to one enum; depth-2 `./item.fab` also emits once.
    assert_eq!(
        code.matches("public enum App_core_library {").count(),
        1,
        "{code}"
    );
    assert_eq!(
        code.matches("public enum App_core_item {").count(),
        1,
        "{code}"
    );
    assert!(code.contains("public enum App_core_store {"), "{code}");
    assert!(code.contains("public enum App_core_bare_user {"), "{code}");
    assert!(code.contains("public enum Apple_app {"), "{code}");
    assert!(
        code.contains("public protocol FaberHost"),
        "apple:app external route should emit FaberHost:\n{code}"
    );
    assert!(
        code.contains("let l_item: App_core_library.Item = App_core_store.get_item(p_title)"),
        "transitive Item type should be qualified:\n{code}"
    );
    assert!(
        code.contains("let l_tag: App_core_item.Tag = App_core_item.Tag(label: p_title)"),
        "depth-2 transitive Tag type should be qualified:\n{code}"
    );
    assert!(
        code.contains("App_core_library.make_item(p_title, 7)"),
        "bare nested import should resolve to shared provider namespace:\n{code}"
    );
    assert!(
        code.contains("App_core_library.make_item("),
        "selective import should resolve to provider namespace:\n{code}"
    );

    // Failed carried provider reports analysis failure, not `not_yet`.
    let mut fail_interner = Interner::new();
    let fail_path = fail_interner.intern("broken:mod");
    let fail_sym = fail_interner.intern("broken");
    let fail_hir = HirModule {
        items: vec![import_item(
            1,
            DefId(1),
            fail_path,
            vec![HirImportItem {
                def_id: DefId(2),
                name: fail_sym,
                alias: None,
            }],
            false,
        )],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut fail_providers = BTreeMap::new();
    fail_providers.insert(
        "broken:mod".to_owned(),
        LoadedProviderEntry::Failed {
            message: "boom".to_owned(),
        },
    );
    let fail_unit = make_unit(
        fail_hir,
        empty_resolver(),
        TypeTable::new(),
        fail_interner,
        fail_providers,
    );
    let fail_err = emit_swift_package_units_with_options(
        &package,
        &[fail_unit],
        &EmitOptions { library: true },
    )
    .expect_err("failed carried provider must fail emission");
    assert!(
        fail_err.to_string().contains("failed analysis: boom"),
        "{fail_err}"
    );

    // Typecheck emitted Swift 6 against `FaberRuntime` when `swiftc` is present.
    if Command::new("swiftc").arg("--version").output().is_ok() {
        let dir = tempfile::tempdir().expect("tempdir");
        let swift_path = dir.path().join("Generated.swift");
        std::fs::write(&swift_path, code).expect("write swift");
        let runtime_dir = dir.path().join("runtime");
        std::fs::create_dir_all(&runtime_dir).expect("runtime dir");
        let rt_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime/Sources/FaberRuntime");
        let mut rt_files = Vec::new();
        for entry in std::fs::read_dir(&rt_root).expect("read runtime dir") {
            let path = entry.expect("entry").path();
            if path.extension().is_some_and(|e| e == "swift") {
                rt_files.push(path);
            }
        }
        rt_files.sort();
        let mut rt_cmd = Command::new("swiftc");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        rt_cmd.args(["-target", "arm64-apple-macos15.0"]);
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        rt_cmd.args(["-target", "x86_64-apple-macos15.0"]);
        let rt_build = rt_cmd
            .arg("-swift-version")
            .arg("6")
            .arg("-parse-as-library")
            .arg("-emit-module")
            .arg("-emit-library")
            .arg("-static")
            .arg("-module-name")
            .arg("FaberRuntime")
            .arg("-emit-module-path")
            .arg(runtime_dir.join("FaberRuntime.swiftmodule"))
            .arg("-o")
            .arg(runtime_dir.join("libFaberRuntime.a"))
            .args(&rt_files)
            .output()
            .expect("compile FaberRuntime");
        assert!(
            rt_build.status.success(),
            "FaberRuntime compile failed:\n{}",
            String::from_utf8_lossy(&rt_build.stderr)
        );
        let mut check_cmd = Command::new("swiftc");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        check_cmd.args(["-target", "arm64-apple-macos15.0"]);
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        check_cmd.args(["-target", "x86_64-apple-macos15.0"]);
        let check = check_cmd
            .arg("-swift-version")
            .arg("6")
            .arg("-typecheck")
            .arg("-I")
            .arg(&runtime_dir)
            .arg(&swift_path)
            .output()
            .expect("run swiftc -typecheck");
        assert!(
            check.status.success(),
            "emitted Swift 6 failed typecheck:\n{}\n---\n{}",
            String::from_utf8_lossy(&check.stderr),
            code
        );
    }
}
