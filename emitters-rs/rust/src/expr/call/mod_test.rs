use super::*;
use crate::expr::ExprEmitPolicy;
use crate::{ImportedNamespaceFunctionEffects, ImportedNamespaceInfo};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirFunction, HirId, HirItem, HirItemKind, HirModule, HirParam, HirParamMode,
    LibraryRegistry,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::TypeTable;

fn empty_hir() -> HirModule {
    HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn namespace_info(
    ns_def: DefId,
    effects: Option<ImportedNamespaceFunctionEffects>,
) -> ImportedNamespaceInfo<'static> {
    let mut info = ImportedNamespaceInfo {
        specialized_nominals: Default::default(),
        word_policy_params: Default::default(),
        modules: FxHashMap::default(),
        function_params: FxHashMap::default(),
        function_effects: FxHashMap::default(),
        exports: FxHashMap::default(),
        type_paths: FxHashMap::default(),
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
        canonical_members: FxHashMap::default(),
        interface_methods: FxHashMap::default(),
        enum_variants: FxHashMap::default(),
    };
    info.modules.insert(ns_def, vec!["auxilium".to_owned()]);
    info.exports
        .insert(ns_def, ["saluta".to_owned()].into_iter().collect());
    if let Some(effects) = effects {
        info.function_effects
            .insert((ns_def, "saluta".to_owned()), effects);
    }
    info
}

#[test]
fn imported_namespace_map_signature_forwards_inferred_hasher() {
    use crate::module::{CallableGenerics, FunctionParamInfo};

    let mut interner = Interner::new();
    let key = interner.intern("K");
    let value = interner.intern("V");
    let policy = interner.intern("Dir");
    let mut types = TypeTable::new();
    let key_ty = types.intern(Type::Param(key));
    let value_ty = types.intern(Type::Param(value));
    let map_ty = types.map(key_ty, value_ty);
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let ns_def = DefId(3);
    let hir = empty_hir();
    let mut codegen = RustCodegen::new(&hir, &interner);
    let mut info = namespace_info(ns_def, None);
    info.exports
        .insert(ns_def, ["from_map".to_owned()].into_iter().collect());
    info.function_params.insert(
        (ns_def, "from_map".to_owned()),
        vec![FunctionParamInfo {
            def_id: DefId(10),
            ty: map_ty,
            mode: HirParamMode::Owned,
            inferred_borrow: None,
            optional: false,
            default: None,
            default_literal: None,
            default_uncarried: false,
            generics: CallableGenerics {
                own: std::sync::Arc::from([key, value, policy]),
                ..CallableGenerics::default()
            },
        }],
    );
    codegen.set_imported_namespace_info(info);
    let target = LocalNamespaceCall {
        namespace_def_id: ns_def,
        module_path: vec!["sorted_map".to_owned()],
        surface_path: "from_map".to_owned(),
        member_path: "from_map".to_owned(),
        item_def: None,
        imported_effects: None,
    };
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(true, false, false),
    );
    write_local_namespace_target(&mut emitter, HirId(1), &target, &[text, number])
        .expect("namespace call emission");
    assert_eq!(
        writer.finish(),
        "crate::sorted_map::from_map::<String, i64, _>"
    );
}

fn failable_effects(types: &TypeTable) -> ImportedNamespaceFunctionEffects {
    ImportedNamespaceFunctionEffects {
        policy_specialized: false,
        is_failable: true,
        is_async: false,
        err_ty: Some(types.primitive(Primitive::String)),
        ret_ty: None,
    }
}

// PRP-060 / import-effect propagation contract: `ImportedNamespaceInfo`
// `function_effects` metadata must drive `?` / `.await` / `match` /
// `.expect` at the call site. Dropping the metadata would silently degrade
// these calls to plain Rust calls, only surfacing as a broad build break.

#[test]
fn selected_failable_conversion_maps_error_before_propagation() {
    let mut interner = Interner::new();
    let conversion = DefId(7);
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: conversion,
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: interner.intern("from_shape_error"),
                type_params: Vec::new(),
                params: vec![HirParam {
                    def_id: DefId(8),
                    name: interner.intern("error"),
                    ty: TypeTable::new().primitive(Primitive::String),
                    mode: HirParamMode::Owned,
                    optional: false,
                    sponte: false,
                    default: None,
                    span: Span::default(),
                }],
                cli_args: None,
                ret_ty: None,
                err_ty: None,
                body: None,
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
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let types = TypeTable::new();
    let codegen = RustCodegen::new(&hir, &interner);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(true, false, false),
    );
    let mark = ReceiverMark::here(emitter.writer);
    write_failable_method_outcome(
        &mut emitter,
        mark,
        None,
        None,
        Some(conversion),
        &crate::error_delivery::ErrorDelivery::PassThrough,
    );
    assert_eq!(writer.finish(), ".map_err(from_shape_error)?");
}

fn generate_shadowed_namespace_call(method_name: &str, export: &str) -> String {
    use radix_hir::{
        HirBlock, HirFunction, HirImport, HirImportItem, HirItem, HirItemKind, HirParam,
        HirParamMode,
    };
    use radix_syntax::Visibility;

    let mut interner = Interner::new();
    let method = interner.intern(method_name);
    let shape = interner.intern("shape");
    let import_path = interner.intern("demo:shape");
    let types = TypeTable::new();
    let ns_def = DefId(3);
    let local_def = DefId(42);
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Import(HirImport {
                    path: import_path,
                    visibility: Visibility::Private,
                    items: vec![HirImportItem {
                        def_id: ns_def,
                        name: shape,
                        alias: None,
                    }],
                    selective: false,
                    target: None,
                }),
                span: Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(2),
                kind: HirItemKind::Function(Box::new(HirFunction {
                    cli_args: None,
                    name: interner.intern("_numel_shape"),
                    type_params: Vec::new(),
                    params: vec![HirParam {
                        def_id: local_def,
                        name: shape,
                        ty: types.primitive(Primitive::Int),
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: Span::default(),
                    }],
                    ret_ty: None,
                    err_ty: None,
                    body: Some(HirBlock::default()),
                    posture: radix_syntax::CallablePosture::SyncFinite,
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
                span: Span::default(),
            },
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let libraries = LibraryRegistry::default();
    let mut codegen = RustCodegen::new_with_library_registry_and_test_selection(
        &hir, &interner, &libraries, None,
    );
    let mut info = namespace_info(ns_def, Some(failable_effects(&types)));
    info.modules.insert(ns_def, vec!["shape".to_owned()]);
    info.exports
        .insert(ns_def, [export.to_owned()].into_iter().collect());
    info.function_effects
        .insert((ns_def, export.to_owned()), failable_effects(&types));
    codegen.set_imported_namespace_info(info);

    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(true, false, false),
    );
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(local_def),
        ty: None,
        span: Span::default(),
    };
    try_generate_local_namespace_call(
        &mut emitter,
        HirId(999),
        &receiver,
        method,
        &[],
        &[],
        None,
        None,
    )
    .expect("shadowed namespace call emission");
    writer.finish()
}

#[test]
fn imported_namespace_survives_local_parameter_shadow() {
    let numel = generate_shadowed_namespace_call("numel", "numel");
    assert_eq!(numel, "crate::shape::numel()?");
    let message = generate_shadowed_namespace_call("message", "message");
    assert_eq!(message, "crate::shape::message()?");
}

#[test]
fn local_method_is_not_stolen_by_shadowed_namespace_spelling() {
    let output = generate_shadowed_namespace_call("len", "numel");
    assert!(
        output.is_empty(),
        "non-export member must fall through to value-method emission, got {output:?}"
    );
}

fn local_function(interner: &mut Interner, def: DefId, is_async: bool) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(100),
        def_id: def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: interner.intern("get"),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: None,
            posture: CallablePosture::SyncFinite,
            is_async,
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
        span: Span::default(),
    }
}

/// A provider-unit library item that shares its def id with a function the
/// importing module declares (the facade `get` over the sync client `get`).
fn aliasing_registry(ns_def: DefId, alias: DefId, is_failable: bool) -> LibraryRegistry {
    use radix_hir::{
        LibraryBinding, LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider,
    };
    let identity = LibraryIdentity {
        provider: LibraryProvider::Builtin("norma".into()),
        module_path: vec!["auxilium".into()],
    };
    let mut libraries = LibraryRegistry::default();
    libraries.bindings.insert(
        ns_def,
        LibraryBinding {
            local_def_id: ns_def,
            identity: identity.clone(),
            rust_runtime_module: None,
            rust_runtime_methods: std::collections::BTreeMap::default(),
        },
    );
    libraries.items.insert(
        alias,
        LibraryItem {
            def_id: alias,
            identity,
            exported_name: "saluta".into(),
            kind: LibraryItemKind::Function,
            is_failable,
            is_async: false,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
    libraries
}

#[test]
fn imported_sync_call_does_not_await_through_a_local_async_def_id_alias() {
    let mut interner = Interner::new();
    let method = interner.intern("saluta");
    let ns_def = DefId(3);
    let alias = DefId(5);
    let hir = HirModule {
        items: vec![local_function(&mut interner, alias, true)],
        ..empty_hir()
    };
    let types = TypeTable::new();
    let libraries = aliasing_registry(ns_def, alias, false);
    let mut codegen = RustCodegen::new_with_library_registry_and_test_selection(
        &hir, &interner, &libraries, None,
    );
    codegen.set_imported_namespace_info(namespace_info(
        ns_def,
        Some(ImportedNamespaceFunctionEffects {
            policy_specialized: false,
            is_failable: false,
            is_async: false,
            err_ty: None,
            ret_ty: None,
        }),
    ));
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(true, false, false),
    );
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(ns_def),
        ty: None,
        span: Span::default(),
    };
    try_generate_local_namespace_call(
        &mut emitter,
        HirId(999),
        &receiver,
        method,
        &[],
        &[],
        None,
        None,
    )
    .expect("namespace call emission");
    assert_eq!(writer.finish(), "crate::auxilium::saluta()");
}

#[test]
fn explicit_await_of_imported_async_method_is_emitted_once() {
    let mut interner = Interner::new();
    let method = interner.intern("accept_async");
    let receiver_def = DefId(12);
    let mut types = TypeTable::new();
    let receiver_ty = types.intern(Type::Struct(receiver_def));
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(13)),
        ty: Some(receiver_ty),
        span: Span::default(),
    };
    let call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::MethodCall(Box::new(receiver), method, vec![], vec![], None),
        ty: None,
        span: Span::default(),
    };
    let hir = empty_hir();
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut info = namespace_info(DefId(3), None);
    info.async_method_defs
        .insert((receiver_def, "accept_async".to_owned()));
    codegen.set_imported_namespace_info(info);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(true, false, false),
    );
    super::super::control::generate_await_expr(&mut emitter, &call).unwrap();
    let code = writer.finish();
    assert_eq!(code.matches(".await").count(), 1, "{code}");
    assert!(code.ends_with(".await"), "{code}");
}

#[test]
fn local_sync_def_is_not_failable_through_a_library_def_id_alias() {
    let mut interner = Interner::new();
    let ns_def = DefId(3);
    let alias = DefId(5);
    let hir = HirModule {
        items: vec![local_function(&mut interner, alias, false)],
        ..empty_hir()
    };
    let libraries = aliasing_registry(ns_def, alias, true);
    let codegen = RustCodegen::new_with_library_registry_and_test_selection(
        &hir, &interner, &libraries, None,
    );
    assert!(
        !codegen.is_failable_def(alias),
        "a provider item sharing the def id must not make the local function failable"
    );
}

#[test]
fn imported_mutating_methods_borrow_shared_field_for_each_call() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirBlock, HirField, HirStatement, HirStatementKind, HirStruct};
    use radix_syntax::FieldModifier;

    let mut interner = Interner::new();
    let holder_name = interner.intern("Holder");
    let source = interner.intern("source");
    let holder_param = interner.intern("holder");
    let function = interner.intern("read_all");
    let next = interner.intern("next");
    let close = interner.intern("close");
    let inspect = interner.intern("inspect");
    let mut types = TypeTable::new();
    let holder_ty = types.intern(Type::Struct(DefId(10)));
    let reader_ty = types.intern(Type::Struct(DefId(11)));
    let none = types.primitive(Primitive::None);
    let optional_holder = types.intern(Type::Union(vec![holder_ty, none]));
    let void = types.primitive(Primitive::Void);
    let error = types.primitive(Primitive::String);
    let span = Span::default();
    let call = |id, method| HirStatement {
        id: HirId(id),
        span,
        kind: HirStatementKind::Expr(HirExpression {
            id: HirId(id + 1),
            span,
            ty: Some(void),
            kind: HirExpressionKind::MethodCall(
                Box::new(HirExpression {
                    id: HirId(id + 2),
                    span,
                    ty: Some(reader_ty),
                    kind: HirExpressionKind::Field(
                        Box::new(HirExpression {
                            id: HirId(id + 3),
                            span,
                            ty: Some(holder_ty),
                            kind: HirExpressionKind::Path(DefId(20)),
                        }),
                        source,
                    ),
                }),
                method,
                vec![],
                vec![],
                None,
            ),
        }),
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: DefId(10),
                annotations: vec![],
                span,
                kind: HirItemKind::Struct(HirStruct {
                    name: holder_name,
                    type_params: vec![],
                    fields: vec![HirField {
                        def_id: DefId(12),
                        name: source,
                        ty: reader_ty,
                        modifier: Some(FieldModifier::Mut),
                        sponte: false,
                        annotations: vec![],
                        init: None,
                        span,
                    }],
                    methods: vec![],
                    implements: vec![],
                }),
            },
            HirItem {
                id: HirId(2),
                def_id: DefId(21),
                annotations: vec![],
                span,
                kind: HirItemKind::Function(Box::new(HirFunction {
                    name: function,
                    type_params: vec![],
                    params: vec![
                        HirParam {
                            def_id: DefId(20),
                            name: holder_param,
                            ty: holder_ty,
                            mode: HirParamMode::Owned,
                            optional: false,
                            sponte: false,
                            default: None,
                            span,
                        },
                        HirParam {
                            def_id: DefId(22),
                            name: interner.intern("maybe"),
                            ty: optional_holder,
                            mode: HirParamMode::Owned,
                            optional: false,
                            sponte: false,
                            default: None,
                            span,
                        },
                    ],
                    cli_args: None,
                    ret_ty: Some(void),
                    err_ty: Some(error),
                    body: Some(HirBlock::simple(
                        vec![
                            call(30, next),
                            call(40, next),
                            call(50, inspect),
                            call(60, close),
                        ],
                        None,
                        span,
                    )),
                    posture: Default::default(),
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
            },
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut info = namespace_info(DefId(99), None);
    info.type_paths
        .insert(DefId(11), "crate::fs::Reader".into());
    for method in ["next", "close"] {
        info.mut_self_method_defs.insert((DefId(11), method.into()));
    }
    info.failable_method_defs.insert((DefId(11), "next".into()));
    info.method_err_types
        .insert((DefId(11), "next".into()), error);
    let mut codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    codegen.set_imported_namespace_info(info);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("emit calls")
        .code;
    assert_eq!(
        output.matches(".source.borrow_mut()).next()?").count(),
        2,
        "{output}"
    );
    assert!(output.contains(".source.borrow_mut()).close()"), "{output}");
    assert!(output.contains(".source.borrow().inspect()"), "{output}");
}

#[test]
fn policy_specialized_namespace_routes_forward_witness() {
    use radix_types::{
        GenericBindingSource, GenericPolicyArg, GenericWitness, ResolvedGenericBinding,
        ResolvedGenericCall,
    };

    let mut interner = Interner::new();
    let method = interner.intern("saluta");
    let reexport = interner.intern("child.saluta");
    let parameter = interner.intern("P");
    let policy = interner.intern("fast");
    let ns = DefId(3);
    let call = HirId(999);
    let mut types = TypeTable::new();
    types.resolved_generic_calls.push(ResolvedGenericCall {
        call_span: Span::default(),
        call_id: Some(call),
        callee: None,
        bindings: vec![ResolvedGenericBinding {
            name: parameter,
            source: GenericBindingSource::Explicit,
            witness: GenericWitness::Policy(GenericPolicyArg::Policy(policy)),
        }],
    });
    let effects = ImportedNamespaceFunctionEffects {
        policy_specialized: true,
        is_failable: false,
        is_async: false,
        err_ty: None,
        ret_ty: None,
    };
    let hir = empty_hir();
    let mut libraries = aliasing_registry(ns, DefId(5), false);
    libraries
        .reexports
        .insert((ns, "child".to_owned()), "norma:child".to_owned());
    let mut codegen = RustCodegen::new_with_library_registry_and_test_selection(
        &hir, &interner, &libraries, None,
    );
    let mut info = namespace_info(ns, Some(effects));
    info.function_effects
        .insert((ns, "child.saluta".to_owned()), effects);
    codegen.set_imported_namespace_info(info);
    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(ns),
        ty: None,
        span: Span::default(),
    };
    for route in 0..3 {
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(true, false, false),
        );
        match route {
            0 => assert!(
                try_generate_local_namespace_call(
                    &mut emitter,
                    call,
                    &receiver,
                    method,
                    &[],
                    &[],
                    None,
                    None
                )
                .unwrap()
            ),
            1 => assert!(
                write_shape_checked_namespace_call(
                    &mut emitter,
                    call,
                    &receiver,
                    method,
                    &[],
                    &[],
                    None,
                    None
                )
                .unwrap()
            ),
            _ => assert!(
                try_generate_library_reexport_namespace_call(
                    &mut emitter,
                    call,
                    &receiver,
                    reexport,
                    &[],
                    &[],
                    None
                )
                .unwrap()
            ),
        }
        let code = writer.finish();
        let expected = if route == 2 {
            "crate::child::saluta__faber_policy_66617374"
        } else {
            "crate::auxilium::saluta__faber_policy_66617374"
        };
        assert!(code.contains(expected), "{code}");
    }
    // Without a local namespace mapping, method dispatch reaches the library binding.
    let mut codegen = RustCodegen::new_with_library_registry_and_test_selection(
        &hir, &interner, &libraries, None,
    );
    let mut info = namespace_info(ns, Some(effects));
    info.modules.clear();
    codegen.set_imported_namespace_info(info);
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(true, false, false),
    );
    generate_method_call_expr(
        &mut emitter,
        call,
        &receiver,
        method,
        &[],
        &[],
        None,
        false,
        None,
    )
    .unwrap();
    assert_eq!(
        writer.finish(),
        "crate::auxilium::saluta__faber_policy_66617374()"
    );
}

#[test]
fn neutral_library_provenance_derives_paths_and_rejects_malformed_reexports() {
    use radix_hir::{
        LibraryBinding, LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider,
    };

    let mut interner = Interner::new();
    let reexport_call = interner.intern("child.run");
    let ns = DefId(3);
    let fn_def = DefId(5);
    let type_def = DefId(6);
    let hir = empty_hir();
    let types = TypeTable::new();
    let scoped = LibraryIdentity {
        provider: LibraryProvider::Package("@foo/util".to_owned()),
        module_path: vec!["my-math".to_owned()],
    };
    let mut libraries = LibraryRegistry::default();
    libraries.bindings.insert(
        ns,
        LibraryBinding {
            local_def_id: ns,
            identity: scoped.clone(),
            rust_runtime_module: Some("legacy_tokio".to_owned()),
            rust_runtime_methods: std::collections::BTreeMap::default(),
        },
    );
    libraries.items.insert(
        fn_def,
        LibraryItem {
            def_id: fn_def,
            identity: scoped.clone(),
            exported_name: "run".to_owned(),
            kind: LibraryItemKind::Function,
            is_failable: false,
            is_async: false,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
    libraries.items.insert(
        type_def,
        LibraryItem {
            def_id: type_def,
            identity: scoped,
            exported_name: "Matrix".to_owned(),
            kind: LibraryItemKind::Struct,
            is_failable: false,
            is_async: false,
            rust_runtime_type: None,
            elide_rust_decl: false,
        },
    );
    libraries
        .reexports
        .insert((ns, "child".to_owned()), "@foo/util:math/my-vec".to_owned());

    let codegen = RustCodegen::new_with_library_registry_and_test_selection(
        &hir, &interner, &libraries, None,
    );
    assert_eq!(
        codegen.library_item_call_path(ns, "run").as_deref(),
        Some("crate::pkg_foo_s_util::my_math::run")
    );
    assert_eq!(
        codegen.unique_library_type_path_by_name("Matrix"),
        Some("crate::pkg_foo_s_util::my_math::Matrix")
    );
    assert_eq!(
        codegen
            .library_reexport_namespace(ns, "child")
            .unwrap()
            .as_deref(),
        Some("crate::pkg_foo_s_util::math::my_vec")
    );
    assert!(!codegen.needs_tokio_block_on());

    let receiver = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(ns),
        ty: None,
        span: Span::default(),
    };
    let mut writer = CodeWriter::new();
    let mut emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut writer,
        ExprEmitPolicy::new(true, false, false),
    );
    assert!(
        try_generate_library_reexport_namespace_call(
            &mut emitter,
            HirId(10),
            &receiver,
            reexport_call,
            &[],
            &[],
            None,
        )
        .unwrap()
    );
    assert_eq!(
        writer.finish(),
        "crate::pkg_foo_s_util::math::my_vec::run()"
    );

    for bad in [
        "crate::child",
        "norma_rt::http",
        "no_separator",
        ":missing_pkg",
        "pkg:a//b",
        "pkg:trailing/",
    ] {
        let mut bad_libraries = libraries.clone();
        bad_libraries
            .reexports
            .insert((ns, "child".to_owned()), bad.to_owned());
        let bad_codegen = RustCodegen::new_with_library_registry_and_test_selection(
            &hir,
            &interner,
            &bad_libraries,
            None,
        );
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &bad_codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(true, false, false),
        );
        let err = try_generate_library_reexport_namespace_call(
            &mut emitter,
            HirId(11),
            &receiver,
            reexport_call,
            &[],
            &[],
            None,
        )
        .expect_err("malformed reexport identity must fail");
        assert!(
            err.message.contains("malformed library re-export identity"),
            "unexpected error for {bad:?}: {}",
            err.message
        );
    }
}
