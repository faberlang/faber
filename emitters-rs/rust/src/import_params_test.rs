use super::*;

#[test]
fn qualified_nominal_exports_use_rust_path_separators() {
    use radix_lexer::Symbol;
    use radix_types::FuncSig;

    struct QualifiedLookup {
        member: Symbol,
    }
    impl NamespaceImportLookup for QualifiedLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }
        fn imported_file_type_exports(&self, _: Symbol) -> Vec<ImportedTypeExport> {
            vec![ImportedTypeExport {
                member: self.member,
                def_id: DefId(42),
            }]
        }
        fn namespace_has_file_interface(&self, _: Symbol) -> bool {
            true
        }
        fn namespace_file_export_names(&self, _: Symbol) -> Vec<Symbol> {
            vec![self.member]
        }
        fn namespace_file_function_exports(&self, _: Symbol) -> Vec<(Symbol, FuncSig)> {
            Vec::new()
        }
    }

    let mut interner = Interner::new();
    let binding = interner.intern("kir");
    let lookup = QualifiedLookup {
        member: interner.intern("program.Program"),
    };
    let sibling_hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let sibling_types = TypeTable::new();
    let sibling = SiblingModuleExports {
        module_key: "kir".into(),
        module_path: vec!["kir".into()],
        hir: &sibling_hir,
        interner: &interner,
        types: &sibling_types,
        failable_defs: None,
        exports: Vec::new(),
        producer_binding: None,
    };
    let mut paths = FxHashMap::default();
    let mut variants = FxHashMap::default();
    collect_sibling_type_paths(
        &interner,
        &lookup,
        binding,
        &sibling,
        &mut paths,
        &mut variants,
    );
    assert_eq!(
        paths.get(&DefId(42)).map(String::as_str),
        Some("crate::kir::program::Program")
    );
    collect_current_module_type_paths(&interner, &lookup, binding, &mut paths, &mut variants);
    assert_eq!(
        paths.get(&DefId(42)).map(String::as_str),
        Some("program::Program")
    );
}

#[test]
fn provider_module_identifier_avoids_safe_spelling_allocation() {
    assert!(matches!(rust_module_ident("triga"), Cow::Borrowed("triga")));
    assert_eq!(rust_module_ident("gpu-host").as_ref(), "gpu_host");
}

// A sibling module key resolves to the sibling's function table and type
// table together; the import binding DefId keys the remapped parameter list.
#[test]
fn build_local_import_function_params_maps_bound_def_to_sibling_params() {
    use radix_hir::{HirBlock, HirFunction, HirId, HirImport, HirImportItem, HirItem, HirParam};
    use radix_syntax::{CallablePosture, Visibility};

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let sibling_text = sibling_types.primitive(Primitive::String);
    let entry_text = entry_types.primitive(Primitive::String);

    let saluta_name = entry_interner.intern("saluta");
    let sibling_func = HirFunction {
        name: sibling_interner.intern("saluta"),
        type_params: Vec::new(),
        params: vec![HirParam {
            def_id: DefId(20),
            name: sibling_interner.intern("nomen"),
            ty: sibling_text,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: radix_diagnostics::Span::default(),
        }],
        cli_args: None,
        ret_ty: Some(sibling_text),
        err_ty: None,
        body: Some(HirBlock::default()),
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
    };
    let sibling_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: DefId(2),
            kind: HirItemKind::Function(Box::new(sibling_func)),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let entry_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: entry_interner.intern("./auxilium"),
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(11),
                    name: saluta_name,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let params = build_local_import_function_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: None,
            exports: vec!["saluta".to_owned()],
            producer_binding: None,
        }],
    );

    let saluta_params = params.get(&DefId(11)).expect("imported params");
    assert_eq!(saluta_params.len(), 1);
    assert_eq!(saluta_params[0].ty, entry_text);
}

// PRP-029: Type::Error must not be remapped to Primitive::Ignotum
// during parameter type translation. It must propagate as Type::Error.
#[test]
fn error_not_mapped_to_ignotum() {
    let mut from_types = TypeTable::new();
    let mut to_types = TypeTable::new();
    let error_ty = from_types.intern(Type::Error);
    let ignotum_ty = from_types.primitive(Primitive::Unknown);

    let remapped_error = remap_type_id(error_ty, &from_types, &mut to_types);
    let remapped_ignotum = remap_type_id(ignotum_ty, &from_types, &mut to_types);

    assert_ne!(
        remapped_error, remapped_ignotum,
        "Type::Error must not remap to the same TypeId as Primitive::Ignotum"
    );
    assert!(
        matches!(to_types.get(remapped_error), Type::Error),
        "remapped Type::Error must stay Type::Error, got {:?}",
        to_types.get(remapped_error)
    );
}

// PRP-060 / import-effect propagation: a sibling function's `err_ty` and
// `is_async` facts must land in `ImportedNamespaceInfo.function_effects`
// (keyed by import `DefId` + exported name) so call sites can decide
// `?` / `.await` / `match` emission.
#[test]
fn build_local_import_namespaces_populates_function_effects() {
    use radix_hir::{HirBlock, HirId, HirImport, HirImportItem, HirItem};
    use radix_lexer::Symbol;
    use radix_syntax::Visibility;
    use radix_types::FuncSig;

    struct EmptyLookup;
    impl NamespaceImportLookup for EmptyLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _namespace: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }

        fn imported_file_type_exports(&self, _namespace: Symbol) -> Vec<ImportedTypeExport> {
            Vec::new()
        }

        fn namespace_has_file_interface(&self, _namespace: Symbol) -> bool {
            false
        }

        fn namespace_file_export_names(&self, _namespace: Symbol) -> Vec<Symbol> {
            Vec::new()
        }

        fn namespace_file_function_exports(&self, _namespace: Symbol) -> Vec<(Symbol, FuncSig)> {
            Vec::new()
        }
    }

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let text = sibling_types.primitive(Primitive::String);
    let entry_text = entry_types.primitive(Primitive::String);

    let import_path = entry_interner.intern("./auxilium");
    let saluta_name = entry_interner.intern("saluta");
    let vale_name = entry_interner.intern("vale");
    let sibling_saluta = sibling_interner.intern("saluta");
    let sibling_vale = sibling_interner.intern("vale");

    let failable_async = HirFunction {
        name: sibling_saluta,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(text),
        err_ty: Some(text),
        body: Some(HirBlock::default()),
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: true,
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
    };
    let plain = HirFunction {
        name: sibling_vale,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(text),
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
    };

    let entry_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: import_path,
                visibility: Visibility::Private,
                items: vec![
                    HirImportItem {
                        def_id: DefId(11),
                        name: saluta_name,
                        alias: None,
                    },
                    HirImportItem {
                        def_id: DefId(12),
                        name: vale_name,
                        alias: None,
                    },
                ],
                selective: false,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let sibling_hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(2),
                kind: HirItemKind::Function(Box::new(failable_async)),
                span: radix_diagnostics::Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(3),
                def_id: DefId(3),
                kind: HirItemKind::Function(Box::new(plain)),
                span: radix_diagnostics::Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let info = build_local_import_namespaces(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &EmptyLookup,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: None,
            exports: vec!["saluta".to_owned(), "vale".to_owned()],
            producer_binding: None,
        }],
    );

    let saluta = info
        .function_effects
        .get(&(DefId(11), "saluta".to_owned()))
        .expect("function_effects must be populated for imported sibling function");
    assert!(
        saluta.is_failable,
        "sibling err_ty must propagate as is_failable"
    );
    assert!(saluta.is_async, "async sibling must propagate as is_async");
    assert_eq!(
        saluta.err_ty,
        Some(entry_text),
        "err_ty must be remapped into the importer TypeTable"
    );

    let vale = info
        .function_effects
        .get(&(DefId(12), "vale".to_owned()))
        .expect("function_effects must be populated for plain imported sibling");
    assert!(
        !vale.is_failable,
        "plain sibling must not be marked failable"
    );
    assert!(!vale.is_async, "plain sibling must not be marked async");
    assert_eq!(vale.err_ty, None);

    // The provider can emit a Result even without a declared error channel,
    // for example for an unrecovered host route. Use the same function facts
    // that determine the provider's emitted signature.
    let failable_defs = FxHashSet::from_iter([DefId(3)]);
    let info = build_local_import_namespaces(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &EmptyLookup,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: Some(&failable_defs),
            exports: vec!["saluta".to_owned(), "vale".to_owned()],
            producer_binding: None,
        }],
    );
    let vale = &info.function_effects[&(DefId(12), "vale".to_owned())];
    assert!(vale.is_failable);
    assert_eq!(vale.err_ty, None);
}

// GPU radix leg 1 regression: a sibling failable function's `⇥ E` must
// remap to the importer-local nominal def the entry typecheck registered
// for the exported type. Copying the raw sibling def id into the entry
// TypeTable aliases unrelated entry-local definitions, so the call-site
// error-type equality (the staged-carrier failable chain) compares the
// callee's error against a foreign type and rejects legal programs.
#[test]
fn function_effects_err_ty_remaps_nominal_def_to_importer_local_def() {
    use radix_hir::{HirBlock, HirEnum, HirId, HirImport, HirImportItem, HirItem};
    use radix_lexer::Symbol;
    use radix_syntax::Visibility;
    use radix_types::FuncSig;

    struct TypeExportLookup {
        exports: Vec<ImportedTypeExport>,
    }
    impl NamespaceImportLookup for TypeExportLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _namespace: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }

        fn imported_file_type_exports(&self, _namespace: Symbol) -> Vec<ImportedTypeExport> {
            self.exports.clone()
        }

        fn namespace_has_file_interface(&self, _namespace: Symbol) -> bool {
            false
        }

        fn namespace_file_export_names(&self, _namespace: Symbol) -> Vec<Symbol> {
            Vec::new()
        }

        fn namespace_file_function_exports(&self, _namespace: Symbol) -> Vec<(Symbol, FuncSig)> {
            Vec::new()
        }
    }

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let mut sibling_types = TypeTable::new();

    let import_path = entry_interner.intern("./auxilium");
    let saluta_name = entry_interner.intern("saluta");
    let errorem_name = entry_interner.intern("Errorem");
    let sibling_saluta = sibling_interner.intern("saluta");
    let sibling_errorem = sibling_interner.intern("Errorem");

    // Sibling unit: `enum Errorem` at def 5, `fn saluta() ⇥ Errorem` at def 6.
    let sibling_err_enum = sibling_types.intern(Type::Enum(DefId(5)));
    let failable = HirFunction {
        name: sibling_saluta,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(sibling_types.primitive(Primitive::String)),
        err_ty: Some(sibling_err_enum),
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
    };

    let sibling_hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(5),
                kind: HirItemKind::Enum(HirEnum {
                    name: sibling_errorem,
                    type_params: Vec::new(),
                    commune_fields: Vec::new(),
                    variants: Vec::new(),
                }),
                span: radix_diagnostics::Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(3),
                def_id: DefId(6),
                kind: HirItemKind::Function(Box::new(failable)),
                span: radix_diagnostics::Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let entry_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: import_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(11),
                    name: saluta_name,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    // The entry typecheck registered the imported `Errorem` under the
    // importer-local def 50 (foreign to the sibling's def space).
    let resolver = TypeExportLookup {
        exports: vec![ImportedTypeExport {
            member: errorem_name,
            def_id: DefId(50),
        }],
    };

    let info = build_local_import_namespaces(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &resolver,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: None,
            exports: vec!["saluta".to_owned()],
            producer_binding: None,
        }],
    );

    let saluta = info
        .function_effects
        .get(&(DefId(11), "saluta".to_owned()))
        .expect("function_effects must be populated for the failable sibling");
    assert!(
        saluta.is_failable,
        "sibling err_ty must propagate as is_failable"
    );
    assert_eq!(
        saluta.err_ty,
        Some(entry_types.intern(Type::Enum(DefId(50)))),
        "err_ty must remap to the importer-local nominal def"
    );
    assert_ne!(
        saluta.err_ty,
        Some(entry_types.intern(Type::Enum(DefId(5)))),
        "the raw sibling def id must not leak into the importer TypeTable"
    );
}

// dc21baa0: a sibling that declares `⇥ third.Fault` names the third module's
// type by the sibling's own def id, which no map built from the sibling's own
// items can translate. The raw id aliases an unrelated entry-local def, so a
// handled block whose first failable call is that import took the wrong error
// type. The file interface carries the signature in the importer's table.
#[test]
fn function_effects_err_ty_prefers_file_interface_for_third_module_error() {
    use radix_hir::{HirBlock, HirId, HirImport, HirImportItem, HirItem};
    use radix_lexer::Symbol;
    use radix_syntax::Visibility;
    use radix_types::FuncSig;

    struct InterfaceLookup {
        member: Symbol,
        sig: FuncSig,
    }
    impl NamespaceImportLookup for InterfaceLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _namespace: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }

        fn imported_file_type_exports(&self, _namespace: Symbol) -> Vec<ImportedTypeExport> {
            Vec::new()
        }

        fn namespace_has_file_interface(&self, _namespace: Symbol) -> bool {
            true
        }

        fn namespace_file_export_names(&self, _namespace: Symbol) -> Vec<Symbol> {
            vec![self.member]
        }

        fn namespace_file_function_exports(&self, _namespace: Symbol) -> Vec<(Symbol, FuncSig)> {
            vec![(self.member, self.sig.clone())]
        }
    }

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let mut sibling_types = TypeTable::new();

    let import_path = entry_interner.intern("./proc");
    let exec_name = entry_interner.intern("exec");
    let sibling_exec = sibling_interner.intern("exec");

    // The sibling's `⇥ flt.IoFault` is a def of the sibling's own space (5)
    // that the sibling does not declare; the entry reads it as def 50.
    let raw_fault = sibling_types.intern(Type::Enum(DefId(5)));
    let entry_fault = entry_types.intern(Type::Enum(DefId(50)));
    let entry_text = entry_types.primitive(Primitive::String);
    let failable = HirFunction {
        name: sibling_exec,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(sibling_types.primitive(Primitive::String)),
        err_ty: Some(raw_fault),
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
    };
    let sibling_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(3),
            def_id: DefId(6),
            kind: HirItemKind::Function(Box::new(failable)),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let entry_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: import_path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(11),
                    name: exec_name,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let resolver = InterfaceLookup {
        member: exec_name,
        sig: FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret: entry_text,
            err: Some(entry_fault),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        },
    };

    // The provider's error is imported from a third module. Its raw DefId
    // cannot be remapped using the provider's own declarations. Exercise
    // the same interface-first selection used for carried package providers.
    let interface_errors = file_interface_error_types(&resolver, &entry_interner, import_path);
    let remap_provider_error = |types: &mut TypeTable| {
        remap_type_id_with_nominal_defs(
            raw_fault,
            &sibling_types,
            types,
            &FxHashMap::default(),
            &sibling_interner,
            &entry_interner,
        )
    };
    let provider_local = remap_provider_error(&mut entry_types);
    assert_ne!(provider_local, entry_fault);
    let selected =
        crate::package::provider_error_type(&interface_errors, "exec", || Some(provider_local));
    assert_eq!(selected, Some(entry_fault));

    let info = build_local_import_namespaces(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &resolver,
        &[SiblingModuleExports {
            module_key: "proc".to_owned(),
            module_path: vec!["proc".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: None,
            exports: vec!["exec".to_owned()],
            producer_binding: None,
        }],
    );

    let exec = info
        .function_effects
        .get(&(DefId(11), "exec".to_owned()))
        .expect("function_effects must be populated for the failable sibling");
    assert!(exec.is_failable);
    assert_eq!(
        exec.err_ty,
        Some(entry_fault),
        "err_ty must be the importer-local type the file interface carries"
    );
    assert_ne!(
        exec.err_ty,
        Some(entry_types.intern(Type::Enum(DefId(5)))),
        "the sibling's raw def id must not leak into the importer TypeTable"
    );
}

// ER-22 / N4: imported genus methods store remapped ⇥ the same way
// namespace functions store function_effects.err_ty. Without this, a
// tensor.get inside fac is failable (match + break Err) but typed String.
#[test]
fn method_facts_are_receiver_qualified_and_remap_nominal_defs() {
    use radix_hir::{HirBlock, HirEnum, HirId, HirItem, HirMethod, HirReceiver, HirStruct};
    use radix_lexer::Symbol;
    use radix_types::FuncSig;

    struct TypeExportLookup {
        exports: Vec<ImportedTypeExport>,
    }
    impl NamespaceImportLookup for TypeExportLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _namespace: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }

        fn imported_file_type_exports(&self, _namespace: Symbol) -> Vec<ImportedTypeExport> {
            self.exports.clone()
        }

        fn namespace_has_file_interface(&self, _namespace: Symbol) -> bool {
            false
        }

        fn namespace_file_export_names(&self, _namespace: Symbol) -> Vec<Symbol> {
            Vec::new()
        }

        fn namespace_file_function_exports(&self, _namespace: Symbol) -> Vec<(Symbol, FuncSig)> {
            Vec::new()
        }
    }

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let mut sibling_types = TypeTable::new();

    let binding = entry_interner.intern("tensor");
    let tensor_name = entry_interner.intern("Tensor");
    let error_name = entry_interner.intern("TensorError");
    let sibling_tensor = sibling_interner.intern("Tensor");
    let sibling_error = sibling_interner.intern("TensorError");
    let sibling_get = sibling_interner.intern("get");

    let sibling_err_enum = sibling_types.intern(Type::Enum(DefId(5)));
    let get_method = HirMethod {
        annotations: Vec::new(),
        def_id: DefId(7),
        func: HirFunction {
            name: sibling_get,
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(sibling_types.primitive(Primitive::Float)),
            err_ty: Some(sibling_err_enum),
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
        },
        receiver: HirReceiver::Ref,
        span: radix_diagnostics::Span::default(),
    };

    let sibling_hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(5),
                kind: HirItemKind::Enum(HirEnum {
                    name: sibling_error,
                    type_params: Vec::new(),
                    commune_fields: Vec::new(),
                    variants: Vec::new(),
                }),
                span: radix_diagnostics::Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(3),
                def_id: DefId(6),
                kind: HirItemKind::Struct(HirStruct {
                    name: sibling_tensor,
                    type_params: Vec::new(),
                    fields: Vec::new(),
                    methods: vec![get_method],
                    implements: Vec::new(),
                }),
                span: radix_diagnostics::Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let resolver = TypeExportLookup {
        exports: vec![
            ImportedTypeExport {
                member: tensor_name,
                def_id: DefId(60),
            },
            ImportedTypeExport {
                member: error_name,
                def_id: DefId(50),
            },
        ],
    };

    let nominal_defs = collect_sibling_nominal_def_map(
        &entry_interner,
        &resolver,
        binding,
        &sibling_hir,
        &sibling_interner,
    );
    let mut struct_methods = FxHashMap::default();
    let mut failable_method_defs = FxHashSet::default();
    let mut async_method_defs = FxHashSet::default();
    let mut method_return_types = FxHashMap::default();
    let mut method_err_types = FxHashMap::default();
    let mut method_params = FxHashMap::default();
    collect_sibling_struct_methods(
        &entry_interner,
        &resolver,
        binding,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
        &mut entry_types,
        &nominal_defs,
        &mut struct_methods,
        &mut failable_method_defs,
        &mut async_method_defs,
        &mut method_return_types,
        &mut method_err_types,
        &mut method_params,
    );

    let second_resolver = TypeExportLookup {
        exports: vec![ImportedTypeExport {
            member: tensor_name,
            def_id: DefId(61),
        }],
    };
    let second_nominal_defs = collect_sibling_nominal_def_map(
        &entry_interner,
        &second_resolver,
        binding,
        &sibling_hir,
        &sibling_interner,
    );
    collect_sibling_struct_methods(
        &entry_interner,
        &second_resolver,
        binding,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
        &mut entry_types,
        &second_nominal_defs,
        &mut struct_methods,
        &mut failable_method_defs,
        &mut async_method_defs,
        &mut method_return_types,
        &mut method_err_types,
        &mut method_params,
    );

    assert_eq!(
        struct_methods.len(),
        method_params.len(),
        "method facts must remain receiver-qualified when sibling DefIds collide"
    );

    assert!(
        failable_method_defs.contains(&(DefId(60), "get".to_owned())),
        "tensor.get ⇥ TensorError must be recorded as failable"
    );
    assert_eq!(
        method_err_types
            .get(&(DefId(60), "get".to_owned()))
            .copied(),
        Some(entry_types.intern(Type::Enum(DefId(50)))),
        "method err_ty must remap to the importer-local TensorError"
    );
    assert_ne!(
        method_err_types
            .get(&(DefId(60), "get".to_owned()))
            .copied(),
        Some(entry_types.intern(Type::Enum(DefId(5)))),
        "the raw sibling TensorError def id must not leak into the importer TypeTable"
    );
}

// EOT-2W: selective bindings are caller-owned value locals. The namespace
// builders must not record module/export/type metadata against them, but the
// bound value's param/effect facts must be registered so direct calls through
// the local alias propagate failable/async exactly like the equivalent
// namespace member call.
#[test]
fn selective_bindings_are_value_locals_not_namespaces() {
    use radix_hir::{HirBlock, HirFunction, HirId, HirImport, HirImportItem, HirItem, HirItemKind};
    use radix_lexer::Symbol;
    use radix_syntax::Visibility;
    use radix_types::FuncSig;

    struct EmptyLookup;
    impl NamespaceImportLookup for EmptyLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _namespace: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }

        fn imported_file_type_exports(&self, _namespace: Symbol) -> Vec<ImportedTypeExport> {
            Vec::new()
        }

        fn namespace_has_file_interface(&self, _namespace: Symbol) -> bool {
            false
        }

        fn namespace_file_export_names(&self, _namespace: Symbol) -> Vec<Symbol> {
            Vec::new()
        }

        fn namespace_file_function_exports(&self, _namespace: Symbol) -> Vec<(Symbol, FuncSig)> {
            Vec::new()
        }
    }

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let text = sibling_types.primitive(Primitive::String);

    let saluta_name = entry_interner.intern("saluta");
    let output_name = entry_interner.intern("output");
    let vale_name = entry_interner.intern("vale");
    let sibling_saluta = sibling_interner.intern("saluta");
    let sibling_vale = sibling_interner.intern("vale");

    let failable_async = HirFunction {
        name: sibling_saluta,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(text),
        err_ty: Some(text),
        body: Some(HirBlock::default()),
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: true,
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
    };
    let plain = HirFunction {
        name: sibling_vale,
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(text),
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
    };

    let entry_hir = radix_hir::HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: entry_interner.intern("./auxilium"),
                visibility: Visibility::Private,
                items: vec![
                    HirImportItem {
                        def_id: DefId(11),
                        name: saluta_name,
                        alias: Some(output_name),
                    },
                    HirImportItem {
                        def_id: DefId(12),
                        name: vale_name,
                        alias: None,
                    },
                ],
                selective: true,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let sibling_hir = radix_hir::HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(2),
                def_id: DefId(2),
                kind: HirItemKind::Function(Box::new(failable_async)),
                span: radix_diagnostics::Span::default(),
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(3),
                def_id: DefId(3),
                kind: HirItemKind::Function(Box::new(plain)),
                span: radix_diagnostics::Span::default(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let info = build_local_import_namespaces(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &EmptyLookup,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: None,
            exports: vec!["saluta".to_owned(), "vale".to_owned()],
            producer_binding: None,
        }],
    );

    assert!(
        info.modules.is_empty(),
        "selective bindings must not be recorded as namespace modules"
    );
    assert!(
        info.exports.is_empty(),
        "selective bindings must not carry namespace export sets"
    );
    assert!(
        info.type_paths.is_empty() && info.canonical_members.is_empty(),
        "selective bindings must not carry namespace type metadata"
    );

    let aliased = info
        .function_effects
        .get(&(DefId(11), "output".to_owned()))
        .expect("value effects must be keyed under the caller-owned alias");
    assert!(aliased.is_failable && aliased.is_async);
    let exported = info
        .function_effects
        .get(&(DefId(11), "saluta".to_owned()))
        .expect("value effects must also answer the exported spelling");
    assert!(exported.is_failable && exported.is_async);

    let bare = info
        .function_effects
        .get(&(DefId(12), "vale".to_owned()))
        .expect("unaliased binding registers its own effects");
    assert!(!bare.is_failable && !bare.is_async);
}

// EOT-2W: file-interface namespace collection must skip selective imports
// even when the binding spelling would otherwise look like a namespace.
#[test]
fn selective_imports_skipped_by_file_interface_namespace_builder() {
    use radix_hir::{HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirModule};
    use radix_lexer::Symbol;
    use radix_types::FuncSig;

    struct EverythingIsNamespaceLookup;
    impl NamespaceImportLookup for EverythingIsNamespaceLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _namespace: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }

        fn imported_file_type_exports(&self, _namespace: Symbol) -> Vec<ImportedTypeExport> {
            Vec::new()
        }

        fn namespace_has_file_interface(&self, _namespace: Symbol) -> bool {
            true
        }

        fn namespace_file_export_names(&self, _namespace: Symbol) -> Vec<Symbol> {
            Vec::new()
        }

        fn namespace_file_function_exports(&self, _namespace: Symbol) -> Vec<(Symbol, FuncSig)> {
            Vec::new()
        }
    }

    let mut interner = Interner::new();
    let entry_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: interner.intern("norma:consolum"),
                visibility: radix_syntax::Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(11),
                    name: interner.intern("dic"),
                    alias: Some(interner.intern("output")),
                }],
                selective: true,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let info = build_file_import_namespaces(&entry_hir, &interner, &EverythingIsNamespaceLookup);
    assert!(
        info.modules.is_empty(),
        "selective provider bindings must never become namespace modules"
    );
}

// A-85: a sibling parameter's `vel` default is call-site emit data. The
// importer fills an omitted trailing argument from it; dropping it makes the
// optional-wrapper branch emit `None`/`Some(x)` for a plain `i64` callee slot.
struct NoFactsLookup;

impl NamespaceImportLookup for NoFactsLookup {
    fn imported_file_structs_for_namespace(
        &self,
        _namespace: radix_lexer::Symbol,
    ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
        Vec::new()
    }

    fn imported_file_type_exports(
        &self,
        _namespace: radix_lexer::Symbol,
    ) -> Vec<ImportedTypeExport> {
        Vec::new()
    }

    fn namespace_has_file_interface(&self, _namespace: radix_lexer::Symbol) -> bool {
        false
    }

    fn namespace_file_export_names(
        &self,
        _namespace: radix_lexer::Symbol,
    ) -> Vec<radix_lexer::Symbol> {
        Vec::new()
    }

    fn namespace_file_function_exports(
        &self,
        _namespace: radix_lexer::Symbol,
    ) -> Vec<(radix_lexer::Symbol, radix_types::FuncSig)> {
        Vec::new()
    }
}

/// Sibling module exporting `plus(numerus a, numerus b vel 5)`.
fn sibling_with_vel_default(interner: &mut Interner, ty: TypeId) -> HirModule {
    use radix_hir::{HirBlock, HirExpressionKind, HirId, HirItem, HirLiteral, HirParam};
    use radix_syntax::CallablePosture;

    let span = radix_diagnostics::Span::default();
    let param =
        |def: u32, name: &str, interner: &mut Interner, default: Option<HirExpression>| HirParam {
            def_id: DefId(def),
            name: interner.intern(name),
            ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: default.is_some(),
            sponte: false,
            default,
            span,
        };
    let five = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Literal(HirLiteral::Int(5)),
        ty: Some(ty),
        span,
    };
    let params = vec![
        param(20, "a", interner, None),
        param(21, "b", interner, Some(five)),
    ];
    let func = HirFunction {
        name: interner.intern("plus"),
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty: Some(ty),
        err_ty: None,
        body: Some(HirBlock::default()),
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
    };
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: DefId(2),
            kind: HirItemKind::Function(Box::new(func)),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// Entry module importing `plus` from `./auxilium` as `DefId(11)`.
fn entry_importing_plus(interner: &mut Interner, selective: bool) -> HirModule {
    use radix_hir::{HirId, HirImport, HirImportItem, HirItem};

    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: interner.intern("./auxilium"),
                visibility: radix_syntax::Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(11),
                    name: interner.intern("plus"),
                    alias: None,
                }],
                selective,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// The integer value of the `vel` default the importer sees for `plus`'s
/// second parameter, or `None` when the default was lost.
fn imported_plus_default(params: &[FunctionParamInfo<'_>]) -> Option<u64> {
    assert_eq!(params.len(), 2);
    assert!(
        params[0].default.is_none() && params[0].default_literal.is_none(),
        "a parameter without `vel` must carry no default"
    );
    assert!(
        params[1].default.is_none(),
        "an imported default travels as an owned literal, not a sibling borrow"
    );
    match params[1].default_literal.as_ref()? {
        ImportedDefaultLiteral::Int(value) => Some(*value),
        _ => None,
    }
}

#[test]
fn local_import_function_params_carry_vel_default() {
    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let number = sibling_types.primitive(Primitive::Int);
    let sibling_hir = sibling_with_vel_default(&mut sibling_interner, number);
    let entry_hir = entry_importing_plus(&mut entry_interner, false);

    let params = build_local_import_function_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: None,
            exports: vec!["plus".to_owned()],
            producer_binding: None,
        }],
    );

    let plus = params.get(&DefId(11)).expect("imported params");
    assert_eq!(imported_plus_default(plus), Some(5));
}

#[test]
fn namespace_import_function_params_carry_vel_default() {
    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let number = sibling_types.primitive(Primitive::Int);
    let sibling_hir = sibling_with_vel_default(&mut sibling_interner, number);
    let entry_hir = entry_importing_plus(&mut entry_interner, false);

    let info = build_local_import_namespaces(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &NoFactsLookup,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: None,
            exports: vec!["plus".to_owned()],
            producer_binding: None,
        }],
    );

    let plus = info
        .function_params
        .get(&(DefId(11), "plus".to_owned()))
        .expect("namespace member params");
    assert_eq!(imported_plus_default(plus), Some(5));
}

#[test]
fn selective_import_function_params_carry_vel_default() {
    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let number = sibling_types.primitive(Primitive::Int);
    let sibling_hir = sibling_with_vel_default(&mut sibling_interner, number);
    let entry_hir = entry_importing_plus(&mut entry_interner, true);

    let info = build_local_import_namespaces(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &NoFactsLookup,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: &sibling_hir,
            interner: &sibling_interner,
            types: &sibling_types,
            failable_defs: None,
            exports: vec!["plus".to_owned()],
            producer_binding: None,
        }],
    );

    let plus = info
        .function_params
        .get(&(DefId(11), "plus".to_owned()))
        .expect("selective value params");
    assert_eq!(imported_plus_default(plus), Some(5));
}

/// Sibling module exporting `tag(textus nomen vel "guest")`.
///
/// The sibling interner allocates the default's raw `guest` payload first, so
/// its `Symbol(0)` is the default; [`entry_importing_tag`] allocates
/// `sentinel` first instead. An emitter that resolved the sibling symbol
/// through the importer interner would print `"sentinel"`, so a missing
/// owned-literal remap cannot pass by accident.
fn sibling_tag_with_text_vel_default(interner: &mut Interner, ty: TypeId) -> HirModule {
    use radix_hir::HirId;

    let span = radix_diagnostics::Span::default();
    let guest = interner.intern("guest");
    let default = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::Literal(HirLiteral::String(guest)),
        ty: Some(ty),
        span,
    };
    sibling_tag_with_vel_default_expr(interner, ty, default)
}

/// Sibling module exporting `tag(T nomen vel <default>)`.
fn sibling_tag_with_vel_default_expr(
    interner: &mut Interner,
    ty: TypeId,
    default: HirExpression,
) -> HirModule {
    use radix_hir::{HirBlock, HirId, HirItem, HirParam};

    let span = radix_diagnostics::Span::default();
    let func = HirFunction {
        name: interner.intern("tag"),
        type_params: Vec::new(),
        params: vec![HirParam {
            def_id: DefId(21),
            name: interner.intern("nomen"),
            ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: true,
            sponte: false,
            default: Some(default),
            span,
        }],
        cli_args: None,
        ret_ty: Some(ty),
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
    };
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(2),
            def_id: DefId(2),
            kind: HirItemKind::Function(Box::new(func)),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// Entry module importing `tag` from `./auxilium` as binding `DefId(11)`.
///
/// `sentinel` is interned first, so the entry's `Symbol(0)` differs from the
/// sibling default's `guest` payload.
fn entry_importing_tag(interner: &mut Interner) -> HirModule {
    use radix_hir::{HirId, HirImport, HirImportItem, HirItem};

    assert_eq!(interner.intern("sentinel").0, 0);
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: interner.intern("./auxilium"),
                visibility: radix_syntax::Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(11),
                    name: interner.intern("tag"),
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// Imported `tag` metadata built through the real sibling remap.
fn imported_tag_params<'entry>(
    entry_hir: &'entry HirModule,
    entry_interner: &Interner,
    entry_types: &mut TypeTable,
    sibling_hir: &'entry HirModule,
    sibling_interner: &'entry Interner,
    sibling_types: &'entry TypeTable,
) -> Vec<FunctionParamInfo<'entry>> {
    build_local_import_function_params(
        entry_hir,
        entry_interner,
        entry_types,
        &[SiblingModuleExports {
            module_key: "auxilium".to_owned(),
            module_path: vec!["auxilium".to_owned()],
            hir: sibling_hir,
            interner: sibling_interner,
            types: sibling_types,
            failable_defs: None,
            exports: vec!["tag".to_owned()],
            producer_binding: None,
        }],
    )
    .remove(&DefId(11))
    .expect("imported tag params")
}

/// A call-site parameter row for `tag`, mirroring the `vel`-default metadata.
fn tag_param(
    ty: TypeId,
    default_literal: Option<ImportedDefaultLiteral>,
) -> FunctionParamInfo<'static> {
    FunctionParamInfo {
        def_id: DefId(50),
        ty,
        mode: radix_hir::HirParamMode::Owned,
        inferred_borrow: None,
        optional: true,
        default: None,
        default_literal,
        default_uncarried: false,
        generics: crate::module::CallableGenerics::default(),
    }
}

/// Emit `auxilium.tag(<args>)` in a module function and return the Rust text.
fn emit_imported_tag_call(
    types: &TypeTable,
    interner: &mut Interner,
    params: Vec<FunctionParamInfo<'_>>,
    args: Vec<radix_hir::HirCallArg>,
) -> String {
    emit_imported_tag_call_result(types, interner, params, args)
        .expect("imported namespace call emission")
}

/// Fallible variant of [`emit_imported_tag_call`]: an uncarried imported
/// default must surface as a [`CodegenError`] with a stable issue fact.
fn emit_imported_tag_call_result(
    types: &TypeTable,
    interner: &mut Interner,
    params: Vec<FunctionParamInfo<'_>>,
    args: Vec<radix_hir::HirCallArg>,
) -> Result<String, radix_codegen_shared::CodegenError> {
    emit_imported_tag_call_with_type_args(types, interner, params, Vec::new(), args)
}

/// [`emit_imported_tag_call_result`] with explicit call-site type arguments.
fn emit_imported_tag_call_with_type_args(
    types: &TypeTable,
    interner: &mut Interner,
    params: Vec<FunctionParamInfo<'_>>,
    type_args: Vec<TypeId>,
    args: Vec<radix_hir::HirCallArg>,
) -> Result<String, radix_codegen_shared::CodegenError> {
    use radix_hir::{
        HirBlock, HirId, HirImport, HirImportItem, HirItem, HirStatement, HirStatementKind,
        LibraryRegistry,
    };

    let span = radix_diagnostics::Span::default();
    let namespace_def = DefId(11);
    let param_ty = params[0].ty;
    let call = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::MethodCall(
            Box::new(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Path(namespace_def),
                ty: None,
                span,
            }),
            interner.intern("tag"),
            type_args,
            args,
            None,
        ),
        ty: Some(param_ty),
        span,
    };
    let func = HirFunction {
        name: interner.intern("proba"),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(param_ty),
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(12),
                kind: HirStatementKind::Return(Some(call)),
                span,
            }],
            None,
            span,
        )),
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
    };
    // The namespace binding must be registered in the module catalog, or the
    // pre-namespace method-call routes defer CODEGEN001 resolving the receiver.
    let import = HirItem {
        annotations: Vec::new(),
        id: HirId(13),
        def_id: namespace_def,
        kind: HirItemKind::Import(HirImport {
            path: interner.intern("./auxilium"),
            visibility: radix_syntax::Visibility::Private,
            items: vec![HirImportItem {
                def_id: namespace_def,
                name: interner.intern("auxilium"),
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span,
    };
    let hir = HirModule {
        items: vec![
            import,
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: DefId(1),
                kind: HirItemKind::Function(Box::new(func)),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut info = crate::ImportedNamespaceInfo {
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
    info.modules
        .insert(namespace_def, vec!["auxilium".to_owned()]);
    info.exports
        .insert(namespace_def, ["tag".to_owned()].into_iter().collect());
    info.function_params
        .insert((namespace_def, "tag".to_owned()), params);

    let libraries = LibraryRegistry::default();
    crate::generate_with_library_registry_test_selection_and_imports(
        crate::ModuleGenerationRequest {
            hir: &hir,
            types,
            interner,
            libraries: &libraries,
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
            field_name_policy: crate::RustFieldNamePolicy::Preserve,
            static_route_table: None,
            display_tokens: None,
            console_sinks: FxHashMap::default(),
        },
    )
    .map(|output| output.code)
}

/// Imported namespace calls carry their mutability rows outside the local
/// function-parameter map. The binding prepass must refresh after those rows
/// are installed, otherwise argument emission writes `&mut out` while the
/// declaration stays immutable and rustc reports E0596.
#[test]
fn imported_namespace_mut_argument_marks_local_binding_mut() {
    use radix_hir::{
        HirArrayElement, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction,
        HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral, HirLocal, HirModule,
        HirStatement, HirStatementKind,
    };
    use radix_syntax::{CallablePosture, Visibility};
    use radix_types::AccessMarker;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = radix_diagnostics::Span::default();
    let namespace_def = DefId(11);
    let out_def = DefId(12);
    let number = types.primitive(Primitive::Int);
    let unit = types.primitive(Primitive::Void);
    let list = types.array(number);
    let mut_list = types.access_marker(AccessMarker::Mut, list);
    let bits_name = interner.intern("bits");
    let put_name = interner.intern("bits_put_bits");
    let out_name = interner.intern("out");
    let out_value = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty: Some(number),
            span,
        })]),
        ty: Some(list),
        span,
    };
    let out_path = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::Path(out_def),
        ty: Some(list),
        span,
    };
    let call = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::MethodCall(
            Box::new(HirExpression {
                id: HirId(8),
                kind: HirExpressionKind::Path(namespace_def),
                ty: None,
                span,
            }),
            put_name,
            Vec::new(),
            vec![
                HirCallArg {
                    name: None,
                    spread: false,
                    marker: Some(radix_hir::HirArgMarker::Mut),
                    expr: out_path,
                    span,
                },
                HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: HirExpression {
                        id: HirId(9),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(66)),
                        ty: Some(number),
                        span,
                    },
                    span,
                },
            ],
            None,
        ),
        ty: Some(unit),
        span,
    };
    let function = HirFunction {
        name: interner.intern("main_fn"),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: Some(unit),
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![
                HirStatement {
                    id: HirId(2),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: out_def,
                        name: out_name,
                        ty: Some(list),
                        init: Some(out_value),
                        mutable: true,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: radix_hir::HirLocalSize::None,
                    }),
                    span,
                },
                HirStatement {
                    id: HirId(10),
                    kind: HirStatementKind::Expr(call),
                    span,
                },
            ],
            None,
            span,
        )),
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
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(1),
                def_id: namespace_def,
                kind: HirItemKind::Import(HirImport {
                    path: interner.intern("./bits"),
                    visibility: Visibility::Private,
                    items: vec![HirImportItem {
                        def_id: namespace_def,
                        name: bits_name,
                        alias: None,
                    }],
                    selective: false,
                    target: None,
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(20),
                def_id: DefId(20),
                kind: HirItemKind::Function(Box::new(function)),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut info = crate::ImportedNamespaceInfo {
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
    info.modules.insert(namespace_def, vec!["bits".to_owned()]);
    info.exports.insert(
        namespace_def,
        ["bits_put_bits".to_owned()].into_iter().collect(),
    );
    info.function_params.insert(
        (namespace_def, "bits_put_bits".to_owned()),
        vec![
            FunctionParamInfo {
                def_id: DefId(30),
                ty: mut_list,
                mode: radix_hir::HirParamMode::Mut,
                inferred_borrow: None,
                optional: false,
                default: None,
                default_literal: None,
                default_uncarried: false,
                generics: crate::module::CallableGenerics::default(),
            },
            FunctionParamInfo {
                def_id: DefId(31),
                ty: number,
                mode: radix_hir::HirParamMode::Owned,
                inferred_borrow: None,
                optional: false,
                default: None,
                default_literal: None,
                default_uncarried: false,
                generics: crate::module::CallableGenerics::default(),
            },
        ],
    );

    let output = crate::generate_with_library_registry_test_selection_and_imports(
        crate::ModuleGenerationRequest {
            hir: &hir,
            types: &types,
            interner: &interner,
            libraries: &radix_hir::LibraryRegistry::default(),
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
            field_name_policy: crate::RustFieldNamePolicy::Preserve,
            static_route_table: None,
            display_tokens: None,
            console_sinks: FxHashMap::default(),
        },
    )
    .expect("imported namespace mut call emits");
    assert!(output.code.contains("let mut l_out"), "{}", output.code);
    assert!(output.code.contains("&mut l_out"), "{}", output.code);
}

/// An explicit argument must be forwarded plain, never wrapped in `Some(..)`
/// (the slot is a `vel` default, not a `sponte` optional parameter), and it
/// must win over the default.
#[test]
fn imported_vel_default_explicit_argument_is_passed_plain() {
    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let sibling_text = sibling_types.primitive(Primitive::String);

    let sibling_hir = sibling_tag_with_text_vel_default(&mut sibling_interner, sibling_text);
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    let text = params[0].ty;
    let span = radix_diagnostics::Span::default();
    let explicit = entry_interner.intern("explicit");
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: radix_hir::HirId(20),
            kind: HirExpressionKind::Literal(HirLiteral::String(explicit)),
            ty: Some(text),
            span,
        },
        span,
    };

    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, vec![arg]);
    assert!(code.contains("\"explicit\".to_string()"), "{code}");
    assert!(!code.contains("Some("), "{code}");
    assert!(!code.contains("guest"), "{code}");
}

/// An omitted imported `vel` default must emit the sibling's decoded owned
/// literal, resolved with the sibling interner, never the importer's
/// unrelated `Symbol(0)` spelling.
#[test]
fn imported_vel_default_omitted_argument_emits_the_default_literal() {
    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let sibling_text = sibling_types.primitive(Primitive::String);

    let sibling_hir = sibling_tag_with_text_vel_default(&mut sibling_interner, sibling_text);
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    assert!(
        params[0].default.is_none(),
        "an imported default travels as an owned literal, not a sibling borrow"
    );
    assert_eq!(
        params[0].default_literal,
        Some(ImportedDefaultLiteral::Text("guest".to_owned()))
    );

    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, Vec::new());
    assert!(code.contains("\"guest\".to_string()"), "{code}");
    assert!(!code.contains("sentinel"), "{code}");
}

/// An imported `vel` default targeting a nullable callee slot (`T ∪ nihil`,
/// stored as `Option<T>` in Rust) must arrive wrapped: a bare literal is an
/// E0308 against the `Option<String>` slot. A `nihil` default stays a bare
/// `None` — `Some(None)` would be a differently shaped value — and a plain
/// `T` slot keeps the unwrapped literal.
#[test]
fn imported_default_nullable_slot_wraps_some() {
    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let mut sibling_types = TypeTable::new();
    let sibling_text = sibling_types.primitive(Primitive::String);
    let sibling_number = sibling_types.primitive(Primitive::Int);
    let sibling_none = sibling_types.primitive(Primitive::None);
    let sibling_nullable_text = sibling_types.intern(Type::Union(vec![sibling_text, sibling_none]));
    let sibling_nullable_number =
        sibling_types.intern(Type::Union(vec![sibling_number, sibling_none]));
    let span = radix_diagnostics::Span::default();

    // `Textus("guest")` into `textus ∪ nihil`: the callee slot is
    // `Option<String>`, so the omitted argument wraps in `Some(..)`.
    let sibling_hir =
        sibling_tag_with_text_vel_default(&mut sibling_interner, sibling_nullable_text);
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    assert_eq!(
        params[0].default_literal,
        Some(ImportedDefaultLiteral::Text("guest".to_owned()))
    );
    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, Vec::new());
    assert!(code.contains("Some(\"guest\".to_string())"), "{code}");

    // A `nihil` default into the same slot stays a bare `None`.
    let none_default = HirExpression {
        id: radix_hir::HirId(30),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        ty: Some(sibling_none),
        span,
    };
    let sibling_hir = sibling_tag_with_vel_default_expr(
        &mut sibling_interner,
        sibling_nullable_text,
        none_default,
    );
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    assert_eq!(
        params[0].default_literal,
        Some(ImportedDefaultLiteral::None)
    );
    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, Vec::new());
    assert!(code.contains("None"), "{code}");
    assert!(!code.contains("Some("), "{code}");

    // An `Int` default into `numerus ∪ nihil` wraps the same way.
    let int_default = HirExpression {
        id: radix_hir::HirId(30),
        kind: HirExpressionKind::Literal(HirLiteral::Int(3)),
        ty: Some(sibling_number),
        span,
    };
    let sibling_hir = sibling_tag_with_vel_default_expr(
        &mut sibling_interner,
        sibling_nullable_number,
        int_default,
    );
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    assert_eq!(
        params[0].default_literal,
        Some(ImportedDefaultLiteral::Int(3))
    );
    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, Vec::new());
    assert!(code.contains("Some(3)"), "{code}");

    // A plain `textus` slot keeps the unwrapped literal.
    let sibling_hir = sibling_tag_with_text_vel_default(&mut sibling_interner, sibling_text);
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, Vec::new());
    assert!(code.contains("\"guest\".to_string()"), "{code}");
    assert!(!code.contains("Some("), "{code}");
}

/// An imported `vel` default that lands in an `inf` slot must emit the same
/// `faber::Magnus` constructor the local literal path writes: the Rust slot is
/// `faber::Magnus`, so a bare `7` is an E0308 at the generated call site.
#[test]
fn imported_default_inf_slot_emits_big_integer() {
    use radix_types::NumericWidth;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inf = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let none = types.primitive(Primitive::None);
    let nullable_inf = types.intern(Type::Union(vec![inf, none]));

    // `Int(7)` into a plain `inf` slot: the local literal path writes
    // `faber::Magnus::from_u64(7_u64)`, never a bare `7`.
    let code = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(inf, Some(ImportedDefaultLiteral::Int(7)))],
        Vec::new(),
    );
    assert!(code.contains("faber::Magnus::from_u64(7_u64)"), "{code}");
    assert!(!code.contains("tag(7)"), "{code}");

    // A negative magnitude uses the signed constructor.
    let code = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(inf, Some(ImportedDefaultLiteral::NegativeInt(7)))],
        Vec::new(),
    );
    assert!(code.contains("faber::Magnus::from_i64(-7_i64)"), "{code}");

    // A bounded integer slot is unchanged: bare `7`.
    let code = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(i32_ty, Some(ImportedDefaultLiteral::Int(7)))],
        Vec::new(),
    );
    assert!(code.contains("tag(7)"), "{code}");
    assert!(!code.contains("Magnus"), "{code}");

    // The nullable wrapper (unit 3) composes with the `inf` carrier.
    let code = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(
            nullable_inf,
            Some(ImportedDefaultLiteral::Int(7)),
        )],
        Vec::new(),
    );
    assert!(
        code.contains("Some(faber::Magnus::from_u64(7_u64))"),
        "{code}"
    );
}

/// A decimal `FloatText` default stays a supported owned literal; unsupported
/// sibling literal kinds fail closed to no default at all rather than emitting
/// the raw sibling payload through the importer interner.
#[test]
fn imported_vel_ascii_and_float_text_defaults() {
    let span = radix_diagnostics::Span::default();
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let text = types.primitive(Primitive::String);
    let ascii = types.primitive(Primitive::Ascii);

    let char_payload = interner.intern("a");
    let char_default = HirExpression {
        id: radix_hir::HirId(30),
        kind: HirExpressionKind::Literal(HirLiteral::Ascii(char_payload)),
        ty: Some(ascii),
        span,
    };
    assert_eq!(
        imported_default_literal(&char_default, &types, &interner),
        None,
        "an `ascii` default without a `littera` type stays unsupported"
    );

    let float_text = interner.intern("2.5");
    let float_default = HirExpression {
        id: radix_hir::HirId(31),
        kind: HirExpressionKind::Literal(HirLiteral::FloatText {
            value: 2.5,
            text: float_text,
            atom: None,
        }),
        ty: Some(float),
        span,
    };
    assert_eq!(
        imported_default_literal(&float_default, &types, &interner),
        Some(ImportedDefaultLiteral::FloatText {
            value: 2.5,
            text: "2.5".into()
        })
    );

    let multi_payload = interner.intern("ab");
    let multi_ascii = HirExpression {
        id: radix_hir::HirId(32),
        kind: HirExpressionKind::Literal(HirLiteral::Ascii(multi_payload)),
        ty: Some(ascii),
        span,
    };
    let bytes_payload = interner.intern("\\x00");
    let bytes_default = HirExpression {
        id: radix_hir::HirId(33),
        kind: HirExpressionKind::Literal(HirLiteral::Bytes(bytes_payload)),
        ty: Some(text),
        span,
    };
    let regex_payload = interner.intern("a+");
    let regex_default = HirExpression {
        id: radix_hir::HirId(34),
        kind: HirExpressionKind::Literal(HirLiteral::Regex(regex_payload, None)),
        ty: Some(text),
        span,
    };
    let big_default = HirExpression {
        id: radix_hir::HirId(35),
        kind: HirExpressionKind::Literal(HirLiteral::BigInt(
            "340282366920938463463374607431768211456".into(),
        )),
        ty: Some(float),
        span,
    };
    for (label, default) in [
        ("multi-character ascii", &multi_ascii),
        ("octeti", &bytes_default),
        ("regex", &regex_default),
        ("big integer", &big_default),
    ] {
        assert_eq!(
            imported_default_literal(default, &types, &interner),
            None,
            "{label} has no owned-literal conversion and must fail closed"
        );
    }

    let char_code = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(
            ascii,
            Some(ImportedDefaultLiteral::Character('a')),
        )],
        Vec::new(),
    );
    assert!(char_code.contains("'a'"), "{char_code}");

    let float_code = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(float, Some(ImportedDefaultLiteral::Float(2.5)))],
        Vec::new(),
    );
    assert!(float_code.contains("2.5"), "{float_code}");

    // Fail-closed metadata emits the optional `None` marker, never the raw
    // sibling payload text.
    let unsupported_code = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(text, None)],
        Vec::new(),
    );
    assert!(unsupported_code.contains("None"), "{unsupported_code}");
    assert!(!unsupported_code.contains("\\x00"), "{unsupported_code}");
}

/// A non-finite imported default takes its `f32::` / `f64::` constant family
/// from the callee parameter type, as local literal emission does; an f64
/// constant into an `f32` slot is rustc E0308.
#[test]
fn imported_default_f32_specials_use_f32_constants() {
    use radix_types::NumericWidth;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64_ty = types.primitive(Primitive::Float);

    let mut emit = |ty: TypeId, value: f64| {
        emit_imported_tag_call(
            &types,
            &mut interner,
            vec![tag_param(ty, Some(ImportedDefaultLiteral::Float(value)))],
            Vec::new(),
        )
    };

    let nan = emit(f32_ty, f64::NAN);
    assert!(nan.contains("f32::NAN"), "{nan}");
    assert!(!nan.contains("f64::NAN"), "{nan}");

    let inf = emit(f32_ty, f64::INFINITY);
    assert!(inf.contains("f32::INFINITY"), "{inf}");
    assert!(!inf.contains("f64::INFINITY"), "{inf}");

    let wide = emit(f64_ty, f64::INFINITY);
    assert!(wide.contains("f64::INFINITY"), "{wide}");
    assert!(!wide.contains("f32::INFINITY"), "{wide}");
}

/// A `d64` imported decimal default emits the scaled `i64` carrier that the
/// sibling unit's local literal emission builds, both signs, from the shared
/// carrier math; a plain `fractus` slot keeps the source float and an
/// out-of-width carrier fails closed instead of emitting a wrapped literal.
#[test]
fn imported_default_d64_text_emits_scaled_carrier() {
    use radix_types::NumericWidth;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let d64_ty = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let f64_ty = types.primitive(Primitive::Float);

    // Compute the expectation from the shared carrier math, never hardcode it.
    let carrier = radix_codegen_shared::decimal::decimal_text_to_carrier("2.5", NumericWidth::D64)
        .expect("2.5 scales into the d64 carrier");
    let suffix = radix_codegen_shared::decimal::decimal_carrier_rust_type(NumericWidth::D64)
        .unwrap_or("i64");

    let positive = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(
            d64_ty,
            Some(ImportedDefaultLiteral::FloatText {
                value: 2.5,
                text: "2.5".into(),
            }),
        )],
        Vec::new(),
    );
    assert!(
        positive.contains(&format!("tag({carrier}{suffix}")),
        "{positive}"
    );
    assert!(!positive.contains("2.5"), "{positive}");

    let negative = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(
            d64_ty,
            Some(ImportedDefaultLiteral::NegativeFloatText {
                value: 2.5,
                text: "2.5".into(),
            }),
        )],
        Vec::new(),
    );
    assert!(
        negative.contains(&format!("tag(-{carrier}{suffix}")),
        "{negative}"
    );

    // A plain float slot has no decimal width, so the text stays a float.
    let float = emit_imported_tag_call(
        &types,
        &mut interner,
        vec![tag_param(
            f64_ty,
            Some(ImportedDefaultLiteral::FloatText {
                value: 2.5,
                text: "2.5".into(),
            }),
        )],
        Vec::new(),
    );
    assert!(float.contains("2.5"), "{float}");

    // 10^308 overflows the shared i128 intermediate, so the carrier is `None`
    // and emission must fail closed rather than panic or wrap.
    let overflow = emit_imported_tag_call_result(
        &types,
        &mut interner,
        vec![tag_param(
            d64_ty,
            Some(ImportedDefaultLiteral::FloatText {
                value: 1e300,
                text: "1e300".into(),
            }),
        )],
        Vec::new(),
    );
    assert!(overflow.is_err(), "{overflow:?}");
}

/// H2: `vel -1` reaches HIR as `Unary(Neg, Literal(Int(1)))`, so an importer
/// that only accepts bare literals drops the default and the omitted call
/// falls through to the optional `None` wrapper against a plain `i64` slot.
#[test]
fn imported_vel_negative_int_default_is_carried_and_emitted() {
    use radix_hir::HirUnOp;

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let sibling_number = sibling_types.primitive(Primitive::Int);
    let span = radix_diagnostics::Span::default();
    let default = HirExpression {
        id: radix_hir::HirId(30),
        kind: HirExpressionKind::Unary(
            HirUnOp::Neg,
            Box::new(HirExpression {
                id: radix_hir::HirId(31),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(sibling_number),
                span,
            }),
        ),
        ty: Some(sibling_number),
        span,
    };

    let sibling_hir =
        sibling_tag_with_vel_default_expr(&mut sibling_interner, sibling_number, default);
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    assert!(
        params[0].default.is_none(),
        "an imported default travels as an owned literal, not a sibling borrow"
    );
    assert_eq!(
        params[0].default_literal,
        Some(ImportedDefaultLiteral::NegativeInt(1))
    );

    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, Vec::new());
    assert!(code.contains("tag(-1)"), "{code}");
    assert!(!code.contains("None"), "{code}");
}

/// A decimal `FloatText` default keeps its exact source text, trailing zero
/// included, so a decimal-typed slot can later build its scaled carrier.
#[test]
fn imported_default_float_text_keeps_text_unit() {
    use radix_hir::HirUnOp;

    let span = radix_diagnostics::Span::default();
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let text = interner.intern("0.10");
    let literal = HirExpression {
        id: radix_hir::HirId(40),
        kind: HirExpressionKind::Literal(HirLiteral::FloatText {
            value: 0.1,
            text,
            atom: None,
        }),
        ty: Some(float),
        span,
    };
    assert_eq!(
        imported_default_literal(&literal, &types, &interner),
        Some(ImportedDefaultLiteral::FloatText {
            value: 0.1,
            text: "0.10".into()
        })
    );

    let negated = HirExpression {
        id: radix_hir::HirId(41),
        kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(literal)),
        ty: Some(float),
        span,
    };
    assert_eq!(
        imported_default_literal(&negated, &types, &interner),
        Some(ImportedDefaultLiteral::NegativeFloatText {
            value: 0.1,
            text: "0.10".into()
        })
    );
}

/// H2: the same unary wrap carries a negative `fractus` default, and an
/// integer magnitude that cannot fit `i64` fails closed instead of emitting
/// an out-of-range literal.
#[test]
fn imported_vel_negative_float_default_is_carried_and_emitted() {
    use radix_hir::HirUnOp;

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let sibling_float = sibling_types.primitive(Primitive::Float);
    let span = radix_diagnostics::Span::default();
    let text = sibling_interner.intern("2.5");
    let default = HirExpression {
        id: radix_hir::HirId(30),
        kind: HirExpressionKind::Unary(
            HirUnOp::Neg,
            Box::new(HirExpression {
                id: radix_hir::HirId(31),
                kind: HirExpressionKind::Literal(HirLiteral::FloatText {
                    value: 2.5,
                    text,
                    atom: None,
                }),
                ty: Some(sibling_float),
                span,
            }),
        ),
        ty: Some(sibling_float),
        span,
    };

    let sibling_hir =
        sibling_tag_with_vel_default_expr(&mut sibling_interner, sibling_float, default);
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    assert_eq!(
        params[0].default_literal,
        Some(ImportedDefaultLiteral::NegativeFloatText {
            value: 2.5,
            text: "2.5".into()
        })
    );

    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, Vec::new());
    assert!(code.contains("tag(-2.5)"), "{code}");
    assert!(!code.contains("None"), "{code}");

    // i64::MIN is the smallest representable negative magnitude;
    // i64::MIN - 1 must fail closed rather than wrap.
    let number = sibling_types.primitive(Primitive::Int);
    let too_large = |magnitude: u64| HirExpression {
        id: radix_hir::HirId(32),
        kind: HirExpressionKind::Unary(
            HirUnOp::Neg,
            Box::new(HirExpression {
                id: radix_hir::HirId(33),
                kind: HirExpressionKind::Literal(HirLiteral::Int(magnitude)),
                ty: Some(number),
                span,
            }),
        ),
        ty: Some(number),
        span,
    };
    assert_eq!(
        imported_default_literal(
            &too_large(i64::MAX as u64 + 1),
            &sibling_types,
            &sibling_interner
        ),
        Some(ImportedDefaultLiteral::NegativeInt(i64::MAX as u64 + 1)),
        "i64::MIN is representable as a negative literal"
    );
    assert_eq!(
        imported_default_literal(
            &too_large(i64::MAX as u64 + 2),
            &sibling_types,
            &sibling_interner
        ),
        None,
        "a magnitude below i64::MIN must fail closed"
    );
}

/// H2b: a sibling `vel []` default has no owned-literal form, so the callee
/// slot is a plain array and an omitted argument must fail closed by issue
/// name instead of writing `None`. An explicit argument still forwards plain.
#[test]
fn imported_vel_uncarried_array_default_is_declined_by_name() {
    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let mut sibling_types = TypeTable::new();
    let sibling_number = sibling_types.primitive(Primitive::Int);
    let sibling_list = sibling_types.array(sibling_number);
    let span = radix_diagnostics::Span::default();
    let default = HirExpression {
        id: radix_hir::HirId(30),
        kind: HirExpressionKind::Array(Vec::new()),
        ty: Some(sibling_list),
        span,
    };
    let sibling_hir =
        sibling_tag_with_vel_default_expr(&mut sibling_interner, sibling_list, default);
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    assert!(
        params[0].default_uncarried,
        "a non-literal sibling default must be marked uncarried"
    );
    assert!(params[0].default_literal.is_none());

    let err = emit_imported_tag_call_result(
        &entry_types,
        &mut entry_interner,
        params.clone(),
        Vec::new(),
    )
    .expect_err("an omitted uncarried imported default must fail closed");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue"
                && arg.value == "rust_imported_default_unsupported_not_yet"),
        "error must name the uncarried imported default: {:?}",
        err.args
    );

    let list_ty = params[0].ty;
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: radix_hir::HirId(40),
            kind: HirExpressionKind::Array(Vec::new()),
            ty: Some(list_ty),
            span,
        },
        span,
    };
    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, vec![arg]);
    assert!(code.contains("tag("), "{code}");
    assert!(!code.contains("Some("), "{code}");
}

/// H2b: a sibling `vel 2 * 3` default is an expression, not a literal: it
/// must be marked uncarried by the remap and declined at an omitted call,
/// while an explicit argument forwards plain.
#[test]
fn imported_vel_uncarried_expression_default_is_declined_by_name() {
    use radix_hir::HirBinOp;

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();
    let sibling_number = sibling_types.primitive(Primitive::Int);
    let span = radix_diagnostics::Span::default();
    let int = |id: u32, value: u64| HirExpression {
        id: radix_hir::HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(sibling_number),
        span,
    };
    let default = HirExpression {
        id: radix_hir::HirId(30),
        kind: HirExpressionKind::Binary(HirBinOp::Mul, Box::new(int(31, 2)), Box::new(int(32, 3))),
        ty: Some(sibling_number),
        span,
    };
    let sibling_hir =
        sibling_tag_with_vel_default_expr(&mut sibling_interner, sibling_number, default);
    let entry_hir = entry_importing_tag(&mut entry_interner);
    let params = imported_tag_params(
        &entry_hir,
        &entry_interner,
        &mut entry_types,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
    );
    assert!(
        params[0].default_uncarried,
        "a non-literal sibling default must be marked uncarried"
    );
    assert!(params[0].default_literal.is_none());

    let err = emit_imported_tag_call_result(
        &entry_types,
        &mut entry_interner,
        params.clone(),
        Vec::new(),
    )
    .expect_err("an omitted uncarried imported default must fail closed");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue"
                && arg.value == "rust_imported_default_unsupported_not_yet"),
        "error must name the uncarried imported default: {:?}",
        err.args
    );

    let number_ty = params[0].ty;
    let arg = radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: radix_hir::HirId(41),
            kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
            ty: Some(number_ty),
            span,
        },
        span,
    };
    let code = emit_imported_tag_call(&entry_types, &mut entry_interner, params, vec![arg]);
    assert!(code.contains("tag(7)"), "{code}");
    assert!(!code.contains("Some("), "{code}");
}

// A-83: ref-mode, tuple, and applied-generic parameter types are ordinary
// remappable structure. Collapsing them to `ignotum` makes the importer emit
// `Valor::from(..)` for a callee slot typed `&String`, `(i64, String)`, or
// `Box<T>`.
#[test]
fn remap_type_id_keeps_ref_tuple_and_applied_structure() {
    use radix_types::{AppliedArg, SemanticMutability};

    let mut from_types = TypeTable::new();
    let mut to_types = TypeTable::new();
    let text = from_types.primitive(Primitive::String);
    let number = from_types.primitive(Primitive::Int);
    let by_ref = from_types.reference(SemanticMutability::Immutable, text);
    let pair = from_types.tuple(vec![number, text]);
    let generic_base = from_types.intern(Type::Struct(DefId(5)));
    let applied = from_types.intern(Type::Applied(generic_base, vec![AppliedArg::Type(number)]));
    let nominal_defs = FxHashMap::from_iter([(DefId(5), DefId(50))]);

    let to_text = to_types.primitive(Primitive::String);
    let to_number = to_types.primitive(Primitive::Int);

    let names = Interner::new();
    let remapped_ref = remap_type_id_with_nominal_defs(
        by_ref,
        &from_types,
        &mut to_types,
        &nominal_defs,
        &names,
        &names,
    );
    assert_eq!(
        to_types.get(remapped_ref),
        &Type::Ref(SemanticMutability::Immutable, to_text)
    );

    let remapped_pair = remap_type_id_with_nominal_defs(
        pair,
        &from_types,
        &mut to_types,
        &nominal_defs,
        &names,
        &names,
    );
    assert_eq!(
        to_types.get(remapped_pair),
        &Type::Tuple(vec![to_number, to_text])
    );

    let remapped_applied = remap_type_id_with_nominal_defs(
        applied,
        &from_types,
        &mut to_types,
        &nominal_defs,
        &names,
        &names,
    );
    let Type::Applied(base, args) = to_types.get(remapped_applied) else {
        panic!(
            "applied generic must stay applied, got {:?}",
            to_types.get(remapped_applied)
        );
    };
    assert_eq!(to_types.get(*base), &Type::Struct(DefId(50)));
    assert_eq!(args, &vec![AppliedArg::Type(to_number)]);
}

// A library locale fragment can project a type name (`Socket` → `Nexus`): the
// consumer's type export carries the surface spelling while the sibling HIR
// keeps the canonical struct name. Method facts must follow the same
// canonicalisation `collect_sibling_nominal_def_map` applies, or a projected
// struct's methods are silently dropped.
#[test]
fn method_facts_resolve_locale_projected_struct_through_canonical_name() {
    use radix_hir::{HirBlock, HirId, HirItem, HirMethod, HirReceiver, HirStruct};
    use radix_lexer::Symbol;
    use radix_types::FuncSig;

    struct ProjectedLookup {
        exports: Vec<ImportedTypeExport>,
        surface: Symbol,
        canonical: Symbol,
    }
    impl NamespaceImportLookup for ProjectedLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _namespace: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }

        fn imported_file_type_exports(&self, _namespace: Symbol) -> Vec<ImportedTypeExport> {
            self.exports.clone()
        }

        fn namespace_has_file_interface(&self, _namespace: Symbol) -> bool {
            false
        }

        fn namespace_file_export_names(&self, _namespace: Symbol) -> Vec<Symbol> {
            Vec::new()
        }

        fn namespace_file_function_exports(&self, _namespace: Symbol) -> Vec<(Symbol, FuncSig)> {
            Vec::new()
        }

        fn namespace_file_canonical_export_name(
            &self,
            _namespace: Symbol,
            surface: Symbol,
        ) -> Symbol {
            if surface == self.surface {
                self.canonical
            } else {
                surface
            }
        }
    }

    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let sibling_types = TypeTable::new();

    let binding = entry_interner.intern("socket");
    let surface_name = entry_interner.intern("Nexus");
    let canonical_name = entry_interner.intern("Socket");
    let sibling_socket = sibling_interner.intern("Socket");
    let sibling_close = sibling_interner.intern("close");

    let close_method = HirMethod {
        annotations: Vec::new(),
        def_id: DefId(7),
        func: HirFunction {
            name: sibling_close,
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: Some(sibling_types.primitive(Primitive::Int)),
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
        },
        receiver: HirReceiver::Ref,
        span: radix_diagnostics::Span::default(),
    };
    let sibling_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(3),
            def_id: DefId(6),
            kind: HirItemKind::Struct(HirStruct {
                name: sibling_socket,
                type_params: Vec::new(),
                fields: Vec::new(),
                methods: vec![close_method],
                implements: Vec::new(),
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let resolver = ProjectedLookup {
        exports: vec![ImportedTypeExport {
            member: surface_name,
            def_id: DefId(60),
        }],
        surface: surface_name,
        canonical: canonical_name,
    };

    let nominal_defs = collect_sibling_nominal_def_map(
        &entry_interner,
        &resolver,
        binding,
        &sibling_hir,
        &sibling_interner,
    );
    let mut struct_methods = FxHashMap::default();
    let mut failable_method_defs = FxHashSet::default();
    let mut async_method_defs = FxHashSet::default();
    let mut method_return_types = FxHashMap::default();
    let mut method_err_types = FxHashMap::default();
    let mut method_params = FxHashMap::default();
    collect_sibling_struct_methods(
        &entry_interner,
        &resolver,
        binding,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
        &mut entry_types,
        &nominal_defs,
        &mut struct_methods,
        &mut failable_method_defs,
        &mut async_method_defs,
        &mut method_return_types,
        &mut method_err_types,
        &mut method_params,
    );

    assert_eq!(
        nominal_defs.get(&DefId(6)),
        Some(&DefId(60)),
        "the nominal map already resolves the projected struct"
    );
    assert_eq!(
        struct_methods.get(&(DefId(60), "close".to_owned())),
        Some(&DefId(7)),
        "methods of a locale-projected struct must be keyed under the importer def"
    );
    assert!(
        method_params.contains_key(&(DefId(60), "close".to_owned())),
        "method params must follow the canonical-name resolution"
    );
}

// A generic parameter crosses the import as the same parameter: it is renamed
// into the importer's symbol (symbols are unit-local), so a call can bind it.
// A parameter the importer never interned can be named by no call and erases.
#[test]
fn remap_type_id_renames_generic_parameters_into_the_importer_symbols() {
    let mut sibling_interner = Interner::new();
    let mut entry_interner = Interner::new();
    // The two units intern `T` at different positions: a raw symbol copy would
    // name `sentinel` in the importer.
    entry_interner.intern("sentinel");
    let sibling_t = sibling_interner.intern("T");
    let sibling_unseen = sibling_interner.intern("Unseen");
    let entry_t = entry_interner.intern("T");
    assert_ne!(sibling_t, entry_t);

    let mut from_types = TypeTable::new();
    let mut to_types = TypeTable::new();
    let generic = from_types.intern(Type::Param(sibling_t));
    let list_of_generic = from_types.array(generic);
    let unseen = from_types.intern(Type::Param(sibling_unseen));

    let nominal_defs = FxHashMap::default();
    let remapped = remap_type_id_with_nominal_defs(
        list_of_generic,
        &from_types,
        &mut to_types,
        &nominal_defs,
        &sibling_interner,
        &entry_interner,
    );
    let entry_param = to_types.intern(Type::Param(entry_t));
    assert_eq!(to_types.get(remapped), &Type::Array(entry_param));

    let remapped_unseen = remap_type_id_with_nominal_defs(
        unseen,
        &from_types,
        &mut to_types,
        &nominal_defs,
        &sibling_interner,
        &entry_interner,
    );
    assert_eq!(
        to_types.get(remapped_unseen),
        &Type::Primitive(Primitive::Unknown)
    );
}

// The declaration a parameter type was written against travels with the
// metadata: a method's signature names the genus's parameters (bound by the
// receiver's type arguments) and its own (bound by explicit type arguments).
#[test]
fn imported_method_params_carry_their_generic_declaration() {
    use radix_hir::{
        HirBlock, HirId, HirItem, HirMethod, HirParam, HirParamMode, HirReceiver, HirStruct,
        HirTypeParam, HirTypeParamConstraint,
    };
    use radix_lexer::Symbol;
    use radix_syntax::GenericParamKind;
    use radix_types::FuncSig;

    struct BagLookup {
        exports: Vec<ImportedTypeExport>,
    }
    impl NamespaceImportLookup for BagLookup {
        fn imported_file_structs_for_namespace(
            &self,
            _namespace: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            Vec::new()
        }

        fn imported_file_type_exports(&self, _namespace: Symbol) -> Vec<ImportedTypeExport> {
            self.exports.clone()
        }

        fn namespace_has_file_interface(&self, _namespace: Symbol) -> bool {
            false
        }

        fn namespace_file_export_names(&self, _namespace: Symbol) -> Vec<Symbol> {
            Vec::new()
        }

        fn namespace_file_function_exports(&self, _namespace: Symbol) -> Vec<(Symbol, FuncSig)> {
            Vec::new()
        }
    }

    let span = radix_diagnostics::Span::default();
    let mut entry_interner = Interner::new();
    let mut sibling_interner = Interner::new();
    let mut entry_types = TypeTable::new();
    let mut sibling_types = TypeTable::new();

    // The importer's table is read-only at emit, but its typecheck interned
    // every parameter name of the interface it installed.
    entry_interner.intern("sentinel");
    let entry_t = entry_interner.intern("T");
    let entry_u = entry_interner.intern("U");
    let binding = entry_interner.intern("bag");
    let bag_name = entry_interner.intern("Bag");

    let sibling_bag = sibling_interner.intern("Bag");
    let sibling_add = sibling_interner.intern("add");
    let sibling_t = sibling_interner.intern("T");
    let sibling_u = sibling_interner.intern("U");
    let sibling_value = sibling_interner.intern("v");
    let param_t = sibling_types.intern(Type::Param(sibling_t));
    let number = sibling_types.primitive(Primitive::Int);

    let type_param = |name: Symbol, def: u32| HirTypeParam {
        domain: None,
        def_id: DefId(def),
        kind: GenericParamKind::Type,
        name,
        span,
        constraint: HirTypeParamConstraint::Any,
        default: None,
    };
    let add = HirMethod {
        annotations: Vec::new(),
        def_id: DefId(7),
        func: HirFunction {
            name: sibling_add,
            type_params: vec![type_param(sibling_u, 71)],
            params: vec![HirParam {
                def_id: DefId(72),
                name: sibling_value,
                ty: param_t,
                mode: HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span,
            }],
            cli_args: None,
            ret_ty: Some(number),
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
        },
        receiver: HirReceiver::MutRef,
        span,
    };
    let sibling_hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(3),
            def_id: DefId(6),
            kind: HirItemKind::Struct(HirStruct {
                name: sibling_bag,
                type_params: vec![type_param(sibling_t, 61)],
                fields: Vec::new(),
                methods: vec![add],
                implements: Vec::new(),
            }),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let resolver = BagLookup {
        exports: vec![ImportedTypeExport {
            member: bag_name,
            def_id: DefId(60),
        }],
    };

    let nominal_defs = collect_sibling_nominal_def_map(
        &entry_interner,
        &resolver,
        binding,
        &sibling_hir,
        &sibling_interner,
    );
    let mut struct_methods = FxHashMap::default();
    let mut failable_method_defs = FxHashSet::default();
    let mut async_method_defs = FxHashSet::default();
    let mut method_return_types = FxHashMap::default();
    let mut method_err_types = FxHashMap::default();
    let mut method_params = FxHashMap::default();
    collect_sibling_struct_methods(
        &entry_interner,
        &resolver,
        binding,
        &sibling_hir,
        &sibling_interner,
        &sibling_types,
        &mut entry_types,
        &nominal_defs,
        &mut struct_methods,
        &mut failable_method_defs,
        &mut async_method_defs,
        &mut method_return_types,
        &mut method_err_types,
        &mut method_params,
    );

    let params = &method_params[&(DefId(60), "add".to_owned())];
    assert_eq!(params.len(), 1);
    let entry_param = entry_types.intern(Type::Param(entry_t));
    assert_eq!(
        params[0].ty, entry_param,
        "the parameter type stays the genus parameter, named in the importer's symbols"
    );
    assert_eq!(&*params[0].generics.genus, &[entry_t]);
    assert_eq!(&*params[0].generics.own, &[entry_u]);
}

// A call into an imported generic function binds the declared parameter to its
// explicit type argument, so the argument is an owned `String`, not a boxed
// `faber::Valor` (the slot used to erase to `ignotum`).
#[test]
fn imported_generic_call_types_its_argument_by_the_explicit_type_argument() {
    let mut interner = Interner::new();
    interner.intern("sentinel");
    let generic = interner.intern("T");
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let param_ty = types.intern(Type::Param(generic));
    let span = radix_diagnostics::Span::default();
    let params = vec![FunctionParamInfo {
        def_id: DefId(50),
        ty: param_ty,
        mode: radix_hir::HirParamMode::Owned,
        inferred_borrow: None,
        optional: false,
        default: None,
        default_literal: None,
        default_uncarried: false,
        generics: crate::module::CallableGenerics {
            genus: std::sync::Arc::from([]),
            own: std::sync::Arc::from([generic]),
            sizes: std::sync::Arc::from([]),
            ret: None,
        },
    }];
    let arg = |ty| radix_hir::HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: HirExpression {
            id: radix_hir::HirId(41),
            kind: HirExpressionKind::Literal(HirLiteral::String(generic)),
            ty: Some(ty),
            span,
        },
        span,
    };

    let bound = emit_imported_tag_call_with_type_args(
        &types,
        &mut interner,
        params.clone(),
        vec![text],
        vec![arg(text)],
    )
    .expect("generic imported call emission");
    assert!(bound.contains(".to_string()"), "{bound}");
    assert!(!bound.contains("Valor"), "{bound}");
}

#[test]
fn imported_word_policy_params_preserve_slots_and_canonical_names() {
    use radix_hir::{HirId, HirImport, HirImportItem, HirItem, WordPolicySlot};
    use radix_lexer::Symbol;
    use radix_types::FuncSig;

    struct Lookup {
        member: Symbol,
        canonical: Symbol,
        layout: Symbol,
        mask: Symbol,
        sig: FuncSig,
    }
    impl NamespaceImportLookup for Lookup {
        fn imported_file_structs_for_namespace(
            &self,
            _: Symbol,
        ) -> Vec<(DefId, Vec<ImportedStructFieldInfo>)> {
            vec![]
        }
        fn imported_file_type_exports(&self, _: Symbol) -> Vec<ImportedTypeExport> {
            vec![]
        }
        fn namespace_has_file_interface(&self, _: Symbol) -> bool {
            true
        }
        fn namespace_file_export_names(&self, _: Symbol) -> Vec<Symbol> {
            vec![self.member]
        }
        fn namespace_file_function_exports(&self, _: Symbol) -> Vec<(Symbol, FuncSig)> {
            vec![(self.member, self.sig.clone())]
        }
        fn namespace_file_canonical_export_name(&self, _: Symbol, _: Symbol) -> Symbol {
            self.canonical
        }
        fn namespace_file_function_word_policy_params(
            &self,
            _: Symbol,
            _: Symbol,
        ) -> Vec<(usize, Symbol, WordPolicySlot)> {
            vec![
                (1, self.layout, WordPolicySlot::RopeLayout),
                (2, self.mask, WordPolicySlot::SoftmaxMask),
            ]
        }
    }
    let mut names = Interner::new();
    let binding = names.intern("ops");
    let member = names.intern("surface");
    let canonical = names.intern("canonical");
    let layout = names.intern("Layout");
    let mask = names.intern("Mask");
    let mut types = TypeTable::new();
    let lookup = Lookup {
        member,
        canonical,
        layout,
        mask,
        sig: FuncSig {
            type_params: vec![],
            params: vec![],
            ret: types.primitive(Primitive::Int),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        },
    };
    let mut hir = HirModule {
        items: vec![HirItem {
            annotations: vec![],
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path: binding,
                visibility: radix_syntax::Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(11),
                    name: binding,
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
            span: radix_diagnostics::Span::default(),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let expected = vec![
        (1, layout, WordPolicySlot::RopeLayout),
        (2, mask, WordPolicySlot::SoftmaxMask),
    ];
    let file = build_file_import_namespaces(&hir, &names, &lookup);
    let local = build_local_import_namespaces(&hir, &names, &mut types, &lookup, &[]);
    for info in [&file, &local] {
        assert_eq!(
            info.word_policy_params.get(&(DefId(11), "surface".into())),
            Some(&expected)
        );
        assert_eq!(
            info.word_policy_params
                .get(&(DefId(11), "canonical".into())),
            Some(&expected)
        );
        assert!(
            !info
                .word_policy_params
                .contains_key(&(DefId(12), "surface".into()))
        );
    }
    let mut codegen = crate::module::RustCodegen::new_with_types(&hir, &names, &types);
    codegen.set_imported_namespace_info(file);
    assert_eq!(
        codegen.imported_word_policy_params(DefId(11), "surface"),
        expected
    );
    assert_eq!(
        codegen.imported_word_policy_params(DefId(11), "canonical"),
        expected
    );
    assert!(
        codegen
            .imported_word_policy_params(DefId(12), "surface")
            .is_empty()
    );
    drop(codegen);
    if let HirItemKind::Import(import) = &mut hir.items[0].kind {
        import.selective = true;
    }
    assert!(
        build_file_import_namespaces(&hir, &names, &lookup)
            .word_policy_params
            .is_empty()
    );
    assert!(
        build_local_import_namespaces(&hir, &names, &mut types, &lookup, &[])
            .word_policy_params
            .is_empty()
    );
}
