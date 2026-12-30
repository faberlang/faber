use crate::carried_nominals::{ImportedNominalDeclaration, collect_carried_nominal_declarations};
use crate::types::type_supports_partial_eq;
use crate::{
    EmitOptions, ImportedEnumVariantInfo, ImportedNamespaceInfo, ImportedStructFieldInfo,
    ModuleGenerationRequest, RustCodegen, RustFieldNamePolicy, emit_loaded_unit,
    generate_with_library_registry_test_selection_and_imports,
};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirEnum, HirExpression, HirExpressionKind, HirField, HirFunction,
    HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirModule, HirParam, HirParamMode,
    HirPresentation, HirStatement, HirStatementKind, HirStruct, HirTypeParam,
    HirTypeParamConstraint, HirVariant, HirVariantField, LibraryRegistry,
};
use radix_hir_fhir::artifact::{
    DisplayTokensWire, EnumVariantSnapshot, FileExportSnapshot, FileInterfaceSnapshot,
    FunctionFactTableWire, FunctionProvenanceTableWire, InterfaceLibraryIdentityWire,
    KernelEligibilityWire, KernelRequirementsWire, ResolverSnapshot, SourceIdentity,
    StructFieldSnapshot,
};
use radix_hir_fhir::loaded::{
    LoadedProvider, LoadedProviderEntry, LoadedUnit, ProviderMetadata, UnitMetadata,
};
use radix_lexer::Interner;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_syntax::{CallablePosture, GenericParamKind, MemberVisibility, Visibility};
use radix_types::{
    FuncSig, IndexExpr, ParamType, Primitive, SemanticParamMode, Type, TypeId, TypeTable,
};
use std::collections::BTreeMap;

fn span() -> Span {
    Span::new(0, 0)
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

fn empty_namespace_info() -> ImportedNamespaceInfo<'static> {
    ImportedNamespaceInfo {
        specialized_nominals: FxHashSet::default(),
        modules: FxHashMap::default(),
        function_params: FxHashMap::default(),
        word_policy_params: FxHashMap::default(),
        function_effects: FxHashMap::default(),
        exports: FxHashMap::default(),
        type_paths: FxHashMap::default(),
        canonical_members: FxHashMap::default(),
        struct_fields: FxHashMap::default(),
        struct_field_defaults: FxHashMap::default(),
        imported_nominals: FxHashMap::default(),
        struct_methods: FxHashMap::default(),
        failable_method_defs: FxHashSet::default(),
        async_method_defs: FxHashSet::default(),
        mut_self_method_defs: FxHashSet::default(),
        method_return_types: FxHashMap::default(),
        method_err_types: FxHashMap::default(),
        method_params: FxHashMap::default(),
        interface_methods: FxHashMap::default(),
        enum_variants: FxHashMap::default(),
    }
}

fn make_struct_item(
    hir_id: u32,
    def_id: DefId,
    name: radix_lexer::Symbol,
    type_params: Vec<HirTypeParam>,
    fields: Vec<(radix_lexer::Symbol, TypeId)>,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(hir_id),
        def_id,
        kind: HirItemKind::Struct(HirStruct {
            name,
            type_params,
            fields: fields
                .into_iter()
                .enumerate()
                .map(|(idx, (field_name, ty))| HirField {
                    def_id: DefId(hir_id * 100 + idx as u32 + 1),
                    name: field_name,
                    ty,
                    modifier: None,
                    sponte: false,
                    annotations: Vec::new(),
                    init: None,
                    span: span(),
                })
                .collect(),
            methods: Vec::new(),
            implements: Vec::new(),
        }),
        span: span(),
    }
}

fn make_enum_item(
    hir_id: u32,
    def_id: DefId,
    name: radix_lexer::Symbol,
    variants: Vec<(
        DefId,
        radix_lexer::Symbol,
        Vec<(radix_lexer::Symbol, TypeId)>,
    )>,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(hir_id),
        def_id,
        kind: HirItemKind::Enum(HirEnum {
            name,
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants: variants
                .into_iter()
                .map(|(v_def, v_name, fields)| HirVariant {
                    def_id: v_def,
                    name: v_name,
                    fields: fields
                        .into_iter()
                        .map(|(f_name, ty)| HirVariantField {
                            name: f_name,
                            ty,
                            span: span(),
                        })
                        .collect(),
                    span: span(),
                })
                .collect(),
        }),
        span: span(),
    }
}

fn empty_module(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn make_provider(
    hir: HirModule,
    types: TypeTable,
    interner: Interner,
    resolver: ResolverSnapshot,
    nested: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedProvider {
    LoadedProvider {
        artifact: ProviderMetadata {
            conversation_constructor: None,
            hir,
            resolver,
        },
        types,
        interner,
        tensor_edge_policies: Default::default(),
        shape_obligations: Default::default(),
        radix_lanes: Vec::new(),
        kernel_eligibility: KernelEligibilityWire::default(),
        nested,
        local_constant_facts: Vec::new(),
    }
}

fn make_unit(
    path: &str,
    hir: HirModule,
    types: TypeTable,
    interner: Interner,
    resolver: ResolverSnapshot,
    provider_units: BTreeMap<String, LoadedProviderEntry>,
) -> LoadedUnit {
    LoadedUnit {
        artifact: UnitMetadata {
            schema_version: 1,
            shape_hash: 0,
            source_identity: SourceIdentity {
                relative_path: path.to_owned(),
                content_hash: String::new(),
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
                true_: "verum".to_owned(),
                false_: "falsum".to_owned(),
                none: "nihil".to_owned(),
                tuple: "iuncta".to_owned(),
            },
            conversation_constructor: None,
            discard_binding_exprs: Vec::new(),
            deprecations: Default::default(),
        },
        types,
        interner,
        tensor_edge_policies: Default::default(),
        shape_obligations: Default::default(),
        provider_units,
        failable_facts: Default::default(),
        cli_program: None,
        display_tokens: DisplayTokens::latin(),
    }
}

#[test]
fn fail_closed_remap_rejects_type_param_and_unmapped_nominals() {
    let mut producer_interner = Interner::new();
    let mut producer_types = TypeTable::new();
    let t_sym = producer_interner.intern("T");
    let val_sym = producer_interner.intern("val");
    let inner_sym = producer_interner.intern("inner");
    let cap_sym = producer_interner.intern("N");
    let generic_box_name = producer_interner.intern("GenericBox");
    let unmapped_holder_name = producer_interner.intern("UnmappedHolder");
    let sized_holder_name = producer_interner.intern("SizedHolder");
    let hidden_name = producer_interner.intern("Hidden");

    let int_ty = producer_types.primitive(Primitive::Int);
    let param_ty = producer_types.intern(Type::Param(t_sym));
    let hidden_def = DefId(99);
    let hidden_ty = producer_types.intern(Type::Struct(hidden_def));
    let cap_param = producer_types.intern_index(IndexExpr::Param(cap_sym));
    let bounded_arr_ty = producer_types.bounded_array(int_ty, cap_param);

    let generic_def = DefId(1);
    let unmapped_def = DefId(2);
    let sized_def = DefId(3);

    let producer_hir = empty_module(vec![
        make_struct_item(
            1,
            generic_def,
            generic_box_name,
            vec![HirTypeParam {
                def_id: DefId(10),
                name: t_sym,
                kind: GenericParamKind::Type,
                constraint: HirTypeParamConstraint::Any,
                default: None,
                domain: None,
                span: span(),
            }],
            vec![(val_sym, param_ty)],
        ),
        make_struct_item(
            2,
            unmapped_def,
            unmapped_holder_name,
            Vec::new(),
            vec![(inner_sym, hidden_ty)],
        ),
        make_struct_item(
            3,
            sized_def,
            sized_holder_name,
            vec![HirTypeParam {
                def_id: DefId(11),
                name: cap_sym,
                kind: GenericParamKind::Size,
                constraint: HirTypeParamConstraint::Any,
                default: None,
                domain: None,
                span: span(),
            }],
            vec![(val_sym, bounded_arr_ty)],
        ),
        make_struct_item(
            4,
            hidden_def,
            hidden_name,
            Vec::new(),
            vec![(val_sym, int_ty)],
        ),
    ]);

    let mut consumer_interner = Interner::new();
    // Even if the consumer ALSO interned "T", `Type::Param` in a carried
    // producer field must remain unmappable and fail closed.
    let _ = consumer_interner.intern("T");
    let mut consumer_types = TypeTable::new();
    let nominal_defs = FxHashMap::from_iter([
        (generic_def, DefId(101)),
        (unmapped_def, DefId(102)),
        (sized_def, DefId(103)),
    ]);

    let mut out = FxHashMap::default();
    collect_carried_nominal_declarations(
        &producer_hir,
        &producer_interner,
        &producer_types,
        &nominal_defs,
        &mut consumer_types,
        &consumer_interner,
        &mut out,
    );

    assert!(
        out.is_empty(),
        "Type::Param, unmapped field nominal, and IndexExpr::Param must all fail closed: {out:?}"
    );
}

#[test]
fn populated_partial_snapshot_never_grants_partial_eq() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);

    let imported_struct_def = DefId(500);
    let imported_struct_ty = types.intern(Type::Struct(imported_struct_def));
    let imported_enum_def = DefId(501);
    let imported_variant_def = DefId(502);
    let imported_enum_ty = types.intern(Type::Enum(imported_enum_def));

    let f_name = interner.intern("x");
    let local_struct_def = DefId(600);
    let local_struct_name = interner.intern("LocalStructHolder");
    let local_enum_def = DefId(601);
    let local_enum_name = interner.intern("LocalEnumHolder");
    let local_variant_def = DefId(602);
    let local_variant_name = interner.intern("Wrap");
    let union_holder_def = DefId(603);
    let union_holder_name = interner.intern("LocalUnionHolder");
    let union_ty = types.intern(Type::Union(vec![imported_struct_ty, imported_enum_ty]));

    let hir = empty_module(vec![
        make_struct_item(
            1,
            local_struct_def,
            local_struct_name,
            Vec::new(),
            vec![(f_name, imported_struct_ty)],
        ),
        make_enum_item(
            2,
            local_enum_def,
            local_enum_name,
            vec![(
                local_variant_def,
                local_variant_name,
                vec![(f_name, imported_enum_ty)],
            )],
        ),
        make_struct_item(
            3,
            union_holder_def,
            union_holder_name,
            Vec::new(),
            vec![(f_name, union_ty)],
        ),
    ]);

    let mut info = empty_namespace_info();
    info.type_paths
        .insert(imported_struct_def, "crate::p::SnapStruct".to_owned());
    info.type_paths
        .insert(imported_enum_def, "crate::p::SnapEnum".to_owned());
    info.struct_fields.insert(
        imported_struct_def,
        vec![ImportedStructFieldInfo {
            name: f_name,
            ty: int_ty,
            optional: false,
            type_params: Vec::new(),
            init: None,
        }],
    );
    info.enum_variants.insert(
        imported_variant_def,
        ImportedEnumVariantInfo {
            enum_def: imported_enum_def,
            fields: vec![f_name],
            field_types: vec![int_ty],
            commune_fields: Vec::new(),
        },
    );

    let code = generate_with_library_registry_test_selection_and_imports(ModuleGenerationRequest {
        hir: &hir,
        types: &types,
        interner: &interner,
        libraries: &LibraryRegistry::default(),
        test_selection: None,
        host_worker_count: None,
        function_facts: None,
        returned_borrow_origins: None,
        shape_obligations: None,
        tensor_edge_policies: None,
        tensor_edge_policy_provider_impls_to_emit: None,
        tensor_edge_policy_callback_identities: &[],
        module_mode: true,
        package_borrow_plan: None,
        cli_program: None,
        imported_function_params: None,
        imported_namespace_info: Some(info),
        gpu_builtins: &[],
        field_name_policy: RustFieldNamePolicy::Preserve,
        static_route_table: None,
        display_tokens: None,
        console_sinks: FxHashMap::default(),
    })
    .expect("emit module with snapshot-only metadata")
    .code;

    assert!(
        !code.contains("PartialEq"),
        "populated snapshot without carried producer declarations must never derive PartialEq:\n{code}"
    );
}

#[test]
fn noncomparable_and_float_map_carried_fields_preserve_partial_eq_and_hash_coupling() {
    let mut p_int = Interner::new();
    let mut p_types = TypeTable::new();
    let int_ty = p_types.primitive(Primitive::Int);
    let float_ty = p_types.primitive(Primitive::Float);
    let str_ty = p_types.primitive(Primitive::String);
    let set_ty = p_types.set(int_ty);
    let fn_ty = p_types.function(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: int_ty,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let map_fn_ty = p_types.map(str_ty, fn_ty);
    let map_int_ty = p_types.map(str_ty, int_ty);

    let f_sym = p_int.intern("f");
    let set_def = DefId(10);
    let fn_def = DefId(11);
    let map_fn_def = DefId(12);
    let float_def = DefId(13);
    let map_int_def = DefId(14);
    let int_box_def = DefId(15);

    let set_name = p_int.intern("SetBox");
    let fn_name = p_int.intern("FnBox");
    let map_fn_name = p_int.intern("MapFnBox");
    let float_name = p_int.intern("FloatBox");
    let map_int_name = p_int.intern("MapIntBox");
    let int_box_name = p_int.intern("IntBox");

    let producer_hir = empty_module(vec![
        make_struct_item(1, set_def, set_name, Vec::new(), vec![(f_sym, set_ty)]),
        make_struct_item(2, fn_def, fn_name, Vec::new(), vec![(f_sym, fn_ty)]),
        make_struct_item(
            3,
            map_fn_def,
            map_fn_name,
            Vec::new(),
            vec![(f_sym, map_fn_ty)],
        ),
        make_struct_item(
            4,
            float_def,
            float_name,
            Vec::new(),
            vec![(f_sym, float_ty)],
        ),
        make_struct_item(
            5,
            map_int_def,
            map_int_name,
            Vec::new(),
            vec![(f_sym, map_int_ty)],
        ),
        make_struct_item(
            6,
            int_box_def,
            int_box_name,
            Vec::new(),
            vec![(f_sym, int_ty)],
        ),
    ]);

    let mut c_int = Interner::new();
    let mut c_types = TypeTable::new();
    let c_int_ty = c_types.primitive(Primitive::Int);
    let c_f = c_int.intern("f");
    let c_set_def = DefId(110);
    let c_fn_def = DefId(111);
    let c_map_fn_def = DefId(112);
    let c_float_def = DefId(113);
    let c_map_int_def = DefId(114);
    let c_int_box_def = DefId(115);

    let nominal_defs = FxHashMap::from_iter([
        (set_def, c_set_def),
        (fn_def, c_fn_def),
        (map_fn_def, c_map_fn_def),
        (float_def, c_float_def),
        (map_int_def, c_map_int_def),
        (int_box_def, c_int_box_def),
    ]);

    let mut imported_nominals = FxHashMap::default();
    collect_carried_nominal_declarations(
        &producer_hir,
        &p_int,
        &p_types,
        &nominal_defs,
        &mut c_types,
        &c_int,
        &mut imported_nominals,
    );
    assert_eq!(imported_nominals.len(), 6);

    let holder_set_def = DefId(200);
    let holder_fn_def = DefId(201);
    let holder_map_fn_def = DefId(202);
    let holder_float_def = DefId(203);
    let holder_map_int_def = DefId(204);
    let holder_int_box_def = DefId(205);
    let local_int_def = DefId(206);

    let h_set = c_int.intern("HolderSet");
    let h_fn = c_int.intern("HolderFn");
    let h_map_fn = c_int.intern("HolderMapFn");
    let h_float = c_int.intern("HolderFloat");
    let h_map_int = c_int.intern("HolderMapInt");
    let h_int_box = c_int.intern("HolderIntBox");
    let l_int = c_int.intern("LocalInt");

    let c_set_ty = c_types.intern(Type::Struct(c_set_def));
    let c_fn_ty = c_types.intern(Type::Struct(c_fn_def));
    let c_map_fn_ty = c_types.intern(Type::Struct(c_map_fn_def));
    let c_float_ty = c_types.intern(Type::Struct(c_float_def));
    let c_map_int_ty = c_types.intern(Type::Struct(c_map_int_def));
    let c_int_box_ty = c_types.intern(Type::Struct(c_int_box_def));

    let consumer_hir = empty_module(vec![
        make_struct_item(1, holder_set_def, h_set, Vec::new(), vec![(c_f, c_set_ty)]),
        make_struct_item(2, holder_fn_def, h_fn, Vec::new(), vec![(c_f, c_fn_ty)]),
        make_struct_item(
            3,
            holder_map_fn_def,
            h_map_fn,
            Vec::new(),
            vec![(c_f, c_map_fn_ty)],
        ),
        make_struct_item(
            4,
            holder_float_def,
            h_float,
            Vec::new(),
            vec![(c_f, c_float_ty)],
        ),
        make_struct_item(
            5,
            holder_map_int_def,
            h_map_int,
            Vec::new(),
            vec![(c_f, c_map_int_ty)],
        ),
        make_struct_item(
            6,
            holder_int_box_def,
            h_int_box,
            Vec::new(),
            vec![(c_f, c_int_box_ty)],
        ),
        make_struct_item(7, local_int_def, l_int, Vec::new(), vec![(c_f, c_int_ty)]),
    ]);

    let make_test_info = || {
        let mut info = empty_namespace_info();
        info.imported_nominals = imported_nominals.clone();
        for (def, name) in [
            (c_set_def, "crate::p::SetBox"),
            (c_fn_def, "crate::p::FnBox"),
            (c_map_fn_def, "crate::p::MapFnBox"),
            (c_float_def, "crate::p::FloatBox"),
            (c_map_int_def, "crate::p::MapIntBox"),
            (c_int_box_def, "crate::p::IntBox"),
        ] {
            info.type_paths.insert(def, name.to_owned());
        }
        info
    };

    let mut codegen = RustCodegen::new_with_types(&consumer_hir, &c_int, &c_types);
    codegen.set_imported_namespace_info(make_test_info());
    assert!(!type_supports_partial_eq(&codegen, c_set_ty, &c_types));
    assert!(!type_supports_partial_eq(&codegen, c_fn_ty, &c_types));
    assert!(!type_supports_partial_eq(&codegen, c_map_fn_ty, &c_types));
    assert!(type_supports_partial_eq(&codegen, c_float_ty, &c_types));
    assert!(type_supports_partial_eq(&codegen, c_map_int_ty, &c_types));
    assert!(type_supports_partial_eq(&codegen, c_int_box_ty, &c_types));
    let info = make_test_info();

    let code = generate_with_library_registry_test_selection_and_imports(ModuleGenerationRequest {
        hir: &consumer_hir,
        types: &c_types,
        interner: &c_int,
        libraries: &LibraryRegistry::default(),
        test_selection: None,
        host_worker_count: None,
        function_facts: None,
        returned_borrow_origins: None,
        shape_obligations: None,
        tensor_edge_policies: None,
        tensor_edge_policy_provider_impls_to_emit: None,
        tensor_edge_policy_callback_identities: &[],
        module_mode: true,
        package_borrow_plan: None,
        cli_program: None,
        imported_function_params: None,
        imported_namespace_info: Some(info),
        gpu_builtins: &[],
        field_name_policy: RustFieldNamePolicy::Preserve,
        static_route_table: None,
        display_tokens: None,
        console_sinks: FxHashMap::default(),
    })
    .expect("emit consumer module")
    .code;

    // Noncomparable carried fields refuse PartialEq (and Eq/Hash).
    assert!(
        code.contains("#[derive(Clone)]\npub struct HolderSet"),
        "{code}"
    );
    assert!(
        code.contains("#[derive(Clone)]\npub struct HolderFn"),
        "{code}"
    );
    assert!(
        code.contains("#[derive(Clone)]\npub struct HolderMapFn"),
        "{code}"
    );
    // Float / map / imported comparable nominals derive PartialEq without spurious Eq/Hash.
    assert!(
        code.contains("#[derive(Clone, PartialEq)]\npub struct HolderFloat"),
        "{code}"
    );
    assert!(
        code.contains("#[derive(Clone, PartialEq)]\npub struct HolderMapInt"),
        "{code}"
    );
    assert!(
        code.contains("#[derive(Clone, PartialEq)]\npub struct HolderIntBox"),
        "{code}"
    );
    // Local hashable struct keeps Eq + Hash coupling intact.
    assert!(
        code.contains("#[derive(Clone, PartialEq, Eq, Hash)]\npub struct LocalInt"),
        "{code}"
    );
}

#[test]
fn emit_loaded_unit_wires_transitive_provider_and_emits_partial_eq_and_eq_expr() {
    // Provider 1 (transitive nested): `norma:lir/types` -> enum `LaneTy { I32, F32 }`
    let mut t_int = Interner::new();
    let t_types = TypeTable::new();
    let t_lane_def = DefId(10);
    let t_lane_name = t_int.intern("LaneTy");
    let t_i32 = t_int.intern("I32");
    let t_f32 = t_int.intern("F32");
    let t_hir = empty_module(vec![make_enum_item(
        1,
        t_lane_def,
        t_lane_name,
        vec![
            (DefId(11), t_i32, Vec::new()),
            (DefId(12), t_f32, Vec::new()),
        ],
    )]);
    let lir_types_provider =
        make_provider(t_hir, t_types, t_int, empty_resolver(), BTreeMap::new());

    // Provider 2 (direct): `norma:isa/ir` -> enum `ScalarTy { I64, V128 { types.LaneTy lane } }`
    // and struct `Origin { signed line }`
    let mut i_int = Interner::new();
    let mut i_types = TypeTable::new();
    let i_int_ty = i_types.primitive(Primitive::Int);
    let i_types_ns = i_int.intern("types");
    let i_lane_def = DefId(20);
    let i_lane_name = i_int.intern("LaneTy");
    let i_lane_ty = i_types.intern(Type::Enum(i_lane_def));
    let i_scalar_def = DefId(21);
    let i_scalar_name = i_int.intern("ScalarTy");
    let i_origin_def = DefId(22);
    let i_origin_name = i_int.intern("Origin");
    let i_i64 = i_int.intern("I64");
    let i_v128 = i_int.intern("V128");
    let i_lane_sym = i_int.intern("lane");
    let i_line_sym = i_int.intern("line");
    let mut i_resolver = empty_resolver();
    i_resolver.file_interfaces.push((
        i_types_ns,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![(
                i_lane_name,
                FileExportSnapshot::Enum {
                    def_id: i_lane_def,
                    ty: i_lane_ty,
                    variants: vec![
                        EnumVariantSnapshot {
                            def_id: DefId(23),
                            name: i_int.intern("I32"),
                            fields: Vec::new(),
                            payload_unresolved: false,
                        },
                        EnumVariantSnapshot {
                            def_id: DefId(24),
                            name: i_int.intern("F32"),
                            fields: Vec::new(),
                            payload_unresolved: false,
                        },
                    ],
                    shared_fields: Vec::new(),
                },
            )],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "norma".to_owned(),
                package: None,
                module_path: vec!["lir".to_owned(), "types".to_owned()],
            }),
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));
    let i_hir = empty_module(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(25),
            kind: HirItemKind::Import(HirImport {
                path: i_int.intern("norma:lir/types"),
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(26),
                    name: i_types_ns,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        },
        make_enum_item(
            2,
            i_scalar_def,
            i_scalar_name,
            vec![
                (DefId(27), i_i64, Vec::new()),
                (DefId(28), i_v128, vec![(i_lane_sym, i_lane_ty)]),
            ],
        ),
        make_struct_item(
            3,
            i_origin_def,
            i_origin_name,
            Vec::new(),
            vec![(i_line_sym, i_int_ty)],
        ),
    ]);
    let mut i_nested = BTreeMap::new();
    i_nested.insert(
        "norma:lir/types".to_owned(),
        LoadedProviderEntry::Unit(Box::new(lir_types_provider)),
    );
    let ir_provider = make_provider(i_hir, i_types, i_int, i_resolver, i_nested);

    // Consumer unit imports `norma:isa/ir` as `ir`, has transitive `types` interface,
    // defines `Location { ir.ScalarTy ty, ir.Origin origin }`,
    // local union `LocOrOrigin = ir.ScalarTy ∪ ir.Origin`,
    // `LocList { list<LocOrOrigin> items }`,
    // and `fn eq_locs(Location a, Location b) -> bool { return a == b }`.
    let mut c_int = Interner::new();
    let mut c_types = TypeTable::new();
    let c_bool_ty = c_types.primitive(Primitive::Bool);
    let c_int_ty = c_types.primitive(Primitive::Int);
    let c_ir_ns = c_int.intern("ir");
    let c_ir_path = c_int.intern("norma:isa/ir");
    let c_types_ns = c_int.intern("types");
    let c_lane_name = c_int.intern("LaneTy");
    let c_scalar_name = c_int.intern("ScalarTy");
    let c_origin_name = c_int.intern("Origin");
    let c_line_sym = c_int.intern("line");
    let c_ty_sym = c_int.intern("ty");
    let c_origin_field = c_int.intern("origin");
    let c_items_sym = c_int.intern("items");

    let c_lane_def = DefId(300);
    let c_lane_ty = c_types.intern(Type::Enum(c_lane_def));
    let c_scalar_def = DefId(301);
    let c_scalar_ty = c_types.intern(Type::Enum(c_scalar_def));
    let c_origin_def = DefId(302);
    let c_origin_ty = c_types.intern(Type::Struct(c_origin_def));
    let c_union_ty = c_types.intern(Type::Union(vec![c_scalar_ty, c_origin_ty]));
    let c_union_list_ty = c_types.array(c_union_ty);

    let c_location_def = DefId(400);
    let c_location_name = c_int.intern("Location");
    let c_location_ty = c_types.intern(Type::Struct(c_location_def));
    let c_wrapper_def = DefId(401);
    let c_wrapper_name = c_int.intern("Wrapper");

    let mut c_resolver = empty_resolver();
    c_resolver.module_bindings.push((DefId(310), c_ir_ns));
    c_resolver.used_namespaces.push(c_ir_ns);
    c_resolver
        .namespace_exports
        .push((c_ir_ns, vec![c_scalar_name, c_origin_name]));
    c_resolver.file_interfaces.push((
        c_ir_ns,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![
                (
                    c_scalar_name,
                    FileExportSnapshot::Enum {
                        def_id: c_scalar_def,
                        ty: c_scalar_ty,
                        variants: vec![
                            EnumVariantSnapshot {
                                def_id: DefId(303),
                                name: c_int.intern("I64"),
                                fields: Vec::new(),
                                payload_unresolved: false,
                            },
                            EnumVariantSnapshot {
                                def_id: DefId(304),
                                name: c_int.intern("V128"),
                                fields: vec![StructFieldSnapshot {
                                    name: c_int.intern("lane"),
                                    ty: c_lane_ty,
                                    optional: false,
                                    required: true,
                                    modifier: None,
                                    visibility: MemberVisibility::Public,
                                    init: None,
                                }],
                                payload_unresolved: false,
                            },
                        ],
                        shared_fields: Vec::new(),
                    },
                ),
                (
                    c_origin_name,
                    FileExportSnapshot::Struct {
                        def_id: c_origin_def,
                        ty: c_origin_ty,
                        type_params: Vec::new(),
                        fields: vec![StructFieldSnapshot {
                            name: c_line_sym,
                            ty: c_int_ty,
                            optional: false,
                            required: true,
                            modifier: None,
                            visibility: MemberVisibility::Public,
                            init: None,
                        }],
                        methods: Vec::new(),
                        is_json: false,
                        implements: Vec::new(),
                    },
                ),
            ],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "norma".to_owned(),
                package: None,
                module_path: vec!["isa".to_owned(), "ir".to_owned()],
            }),
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));
    c_resolver.file_interfaces.push((
        c_types_ns,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![(
                c_lane_name,
                FileExportSnapshot::Enum {
                    def_id: c_lane_def,
                    ty: c_lane_ty,
                    variants: vec![
                        EnumVariantSnapshot {
                            def_id: DefId(305),
                            name: c_int.intern("I32"),
                            fields: Vec::new(),
                            payload_unresolved: false,
                        },
                        EnumVariantSnapshot {
                            def_id: DefId(306),
                            name: c_int.intern("F32"),
                            fields: Vec::new(),
                            payload_unresolved: false,
                        },
                    ],
                    shared_fields: Vec::new(),
                },
            )],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "norma".to_owned(),
                package: None,
                module_path: vec!["lir".to_owned(), "types".to_owned()],
            }),
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));

    let fn_def = DefId(402);
    let fn_name = c_int.intern("loc_eq");
    let a_def = DefId(403);
    let b_def = DefId(404);
    let a_sym = c_int.intern("a");
    let b_sym = c_int.intern("b");

    let c_hir = empty_module(vec![
        HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(311),
            kind: HirItemKind::Import(HirImport {
                path: c_ir_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(310),
                    name: c_ir_ns,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: span(),
        },
        make_struct_item(
            2,
            c_location_def,
            c_location_name,
            Vec::new(),
            vec![(c_ty_sym, c_scalar_ty), (c_origin_field, c_origin_ty)],
        ),
        make_struct_item(
            3,
            c_wrapper_def,
            c_wrapper_name,
            Vec::new(),
            vec![(c_items_sym, c_union_list_ty)],
        ),
        HirItem {
            annotations: Vec::new(),
            id: HirId(4),
            def_id: fn_def,
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: fn_name,
                type_params: Vec::new(),
                params: vec![
                    HirParam {
                        def_id: a_def,
                        name: a_sym,
                        ty: c_location_ty,
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    },
                    HirParam {
                        def_id: b_def,
                        name: b_sym,
                        ty: c_location_ty,
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    },
                ],
                cli_args: None,
                ret_ty: Some(c_bool_ty),
                err_ty: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(5),
                        kind: HirStatementKind::Return(Some(HirExpression {
                            id: HirId(6),
                            kind: HirExpressionKind::Binary(
                                HirBinOp::StrictEq,
                                Box::new(HirExpression {
                                    id: HirId(7),
                                    kind: HirExpressionKind::Path(a_def),
                                    ty: Some(c_location_ty),
                                    span: span(),
                                }),
                                Box::new(HirExpression {
                                    id: HirId(8),
                                    kind: HirExpressionKind::Path(b_def),
                                    ty: Some(c_location_ty),
                                    span: span(),
                                }),
                            ),
                            ty: Some(c_bool_ty),
                            span: span(),
                        })),
                        span: span(),
                    }],
                    None,
                    span(),
                )),
                is_async: false,
                is_generator: false,
                posture: CallablePosture::SyncFinite,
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
        },
    ]);

    let mut provider_units = BTreeMap::new();
    provider_units.insert(
        "norma:isa/ir".to_owned(),
        LoadedProviderEntry::Unit(Box::new(ir_provider)),
    );
    let unit = make_unit(
        "src/copies.fab",
        c_hir,
        c_types,
        c_int,
        c_resolver,
        provider_units,
    );

    // Namespace construction must carry complete declarations, not just the
    // potentially partial resolver snapshot, into the consumer type arena.
    let mut types = unit.types.clone();
    let info = crate::loaded_adapter::file_namespaces(
        &unit.artifact.resolver,
        &unit.interner,
        &unit.artifact.hir,
        &unit.provider_units,
        &mut types,
    );
    assert_eq!(
        info.imported_nominals.get(&c_origin_def),
        Some(&ImportedNominalDeclaration::Struct {
            fields: vec![c_int_ty]
        })
    );
    assert_eq!(
        info.imported_nominals.get(&c_scalar_def),
        Some(&ImportedNominalDeclaration::Enum {
            fields: vec![c_lane_ty]
        })
    );
    for providers in [
        BTreeMap::new(),
        BTreeMap::from([(
            "norma:isa/ir".to_owned(),
            LoadedProviderEntry::Failed {
                message: "unavailable".to_owned(),
            },
        )]),
    ] {
        let mut types = unit.types.clone();
        let info = crate::loaded_adapter::file_namespaces(
            &unit.artifact.resolver,
            &unit.interner,
            &unit.artifact.hir,
            &providers,
            &mut types,
        );
        assert!(!info.imported_nominals.contains_key(&c_origin_def));
        assert!(!info.imported_nominals.contains_key(&c_scalar_def));
        let mut codegen = RustCodegen::new_with_types(&unit.artifact.hir, &unit.interner, &types);
        codegen.set_imported_namespace_info(info);
        assert!(!type_supports_partial_eq(&codegen, c_origin_ty, &types));
        assert!(!type_supports_partial_eq(&codegen, c_scalar_ty, &types));
    }

    let out = emit_loaded_unit(&unit, &EmitOptions::default()).expect("emit loaded unit");
    assert!(
        out.code
            .contains("#[derive(Clone, PartialEq)]\npub struct Location"),
        "Location should derive PartialEq via carried ScalarTy/LaneTy/Origin:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("#[derive(Clone, PartialEq)]\npub struct Wrapper"),
        "Wrapper over list<union> of imported members should derive PartialEq:\n{}",
        out.code
    );
    assert!(
        out.code.contains("#[derive(Clone, Debug, PartialEq)]"),
        "sealed union wrapper over imported members should derive PartialEq:\n{}",
        out.code
    );
    assert!(
        out.code.contains("p_a == p_b"),
        "loc_eq should emit == comparison:\n{}",
        out.code
    );

    let lib_out = emit_loaded_unit(
        &unit,
        &EmitOptions {
            omit_entry: true,
            ..EmitOptions::default()
        },
    )
    .expect("emit library unit");
    assert!(
        lib_out
            .code
            .contains("#[derive(Clone, PartialEq)]\npub struct Location"),
        "library emit mode should also derive PartialEq:\n{}",
        lib_out.code
    );

    // Ensure `ImportedNominalDeclaration` distinguishes Struct vs Enum kind.
    let mut mismatch_types = TypeTable::new();
    let mismatch_struct_ty = mismatch_types.intern(Type::Struct(DefId(700)));
    let mismatch_hir = empty_module(Vec::new());
    let mismatch_interner = Interner::new();
    let mut mismatch_info = empty_namespace_info();
    mismatch_info.imported_nominals.insert(
        DefId(700),
        ImportedNominalDeclaration::Enum { fields: Vec::new() },
    );
    let mut mismatch_codegen =
        RustCodegen::new_with_types(&mismatch_hir, &mismatch_interner, &mismatch_types);
    mismatch_codegen.set_imported_namespace_info(mismatch_info);
    assert!(!type_supports_partial_eq(
        &mismatch_codegen,
        mismatch_struct_ty,
        &mismatch_types
    ));
}
