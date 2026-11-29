use super::*;

impl Resolver {
    /// Install package-supplied file-namespace exports (name → tier) using this
    /// compilation's interner.
    ///
    /// Replaces the export-tier table, including when `exports` is empty. Does not create lexical
    /// module bindings or install typed file interfaces. Install declaration tiers separately for
    /// visibility rejection queries; all interned keys must share this resolver's interner.
    pub fn set_namespace_exports_from_strings(
        &mut self,
        exports: &BTreeMap<String, BTreeMap<String, VisibilityTier>>,
        interner: &mut radix_lexer::Interner,
    ) {
        self.namespace_exports.clear();
        for (namespace, members) in exports {
            let namespace = interner.intern(namespace);
            let members = members
                .iter()
                .map(|(member, tier)| (interner.intern(member), *tier))
                .collect();
            self.namespace_exports.insert(namespace, members);
        }
    }

    /// Install per-binding same-package flags for the import-seam check.
    ///
    /// Replaces all prior flags and interns namespace keys. Missing entries are treated as
    /// cross-package; this method does not discover package roots or validate supplied
    /// relationships.
    pub fn set_namespace_seams_from_strings(
        &mut self,
        seams: &BTreeMap<String, bool>,
        interner: &mut radix_lexer::Interner,
    ) {
        self.namespace_seams.clear();
        for (namespace, same_package) in seams {
            self.namespace_seams
                .insert(interner.intern(namespace), *same_package);
        }
    }

    /// Install all target declaration tiers, including module-private names.
    ///
    /// Replaces all prior declaration rows and interns their keys. This is metadata for visibility
    /// checks, not a lexical binding operation; callers must keep it coherent with export tiers.
    pub fn set_namespace_declarations_from_strings(
        &mut self,
        declarations: &BTreeMap<String, BTreeMap<String, VisibilityTier>>,
        interner: &mut radix_lexer::Interner,
    ) {
        self.namespace_declarations.clear();
        for (namespace, members) in declarations {
            let namespace = interner.intern(namespace);
            let members = members
                .iter()
                .map(|(member, tier)| (interner.intern(member), *tier))
                .collect();
            self.namespace_declarations.insert(namespace, members);
        }
    }

    /// Install portable file interfaces after remapping every snapshot into
    /// this compilation's semantic tables.
    ///
    /// Unsupported exports are **skipped**, not fatal. One poison export (e.g.
    /// a generic or unknown nominal in a multi-export module) must not block
    /// sibling plain exports such as `solum.carpe` / `solum.exstat`.
    ///
    /// Returns skipped export records so callers can emit non-fatal diagnostics. Uses the same
    /// setup, mutation, and partial-import rules as
    /// `set_file_interfaces_from_snapshots_with_locale`, with no locale projection. The resolver,
    /// interner, and type table must share one analysis.
    ///
    /// # Errors
    ///
    /// The current installer catches remapping failures and returns them as skipped records;
    /// it has no path returning `Err`. The result type retains the fallible API boundary.
    pub fn set_file_interfaces_from_snapshots(
        &mut self,
        interfaces: &BTreeMap<String, FileInterface>,
        interner: &mut radix_lexer::Interner,
        types: &mut TypeTable,
    ) -> Result<Vec<FileInterfaceSkippedExport>, FileInterfaceError> {
        self.set_file_interfaces_from_snapshots_with_locale(interfaces, interner, types, None)
    }

    /// Install portable file interfaces, optionally projecting source spellings through a locale.
    ///
    /// All nominal shells are created before payload remapping across namespaces. Identity-bearing
    /// imports under different aliases reuse nominal identities; ambiguous short nominal names
    /// are removed from name-only lookup. The supplied interner and type table must be those used
    /// by this resolver. Register any required builtin frame types before installing interfaces.
    /// Install package seam flags first: they determine whether unlisted nested methods survive
    /// locale admission. This operation creates no lexical module bindings, export-tier table,
    /// or declaration-tier table; the caller supplies those separately.
    ///
    /// Replaces the installed namespace map and imported route list, but adds to existing nominal,
    /// symbol, and other side tables; this is analysis setup, not a transactional refresh API.
    /// Unsupported exports, fields/defaults, and methods become skipped records without blocking
    /// siblings. Enum payload failures instead flag retained variant rows; unsupported shared
    /// fields, implemented contracts, and route types can be silently omitted. A failed remap may
    /// already have interned names/types; skipped records do not imply that all related arena
    /// allocations were undone.
    ///
    /// With no pack, Latin, or an identity the pack does not define, canonical surfaces remain
    /// usable. A non-Latin pack that defines the identity admits only listed top-level surfaces.
    /// Same-package method imports bypass that omission gate; field payload presence is never
    /// gated by locale rows. No diagnostics are emitted here.
    ///
    /// # Errors
    ///
    /// The current implementation collects or omits every remapping failure rather than returning
    /// `Err`. The result type is retained for the fallible installation boundary.
    pub fn set_file_interfaces_from_snapshots_with_locale(
        &mut self,
        interfaces: &BTreeMap<String, FileInterface>,
        interner: &mut radix_lexer::Interner,
        types: &mut TypeTable,
        locale_pack: Option<&LocalePack>,
    ) -> Result<Vec<FileInterfaceSkippedExport>, FileInterfaceError> {
        // Interface availability is not a source-level use of frame syntax. Registration is
        // gated by the program's syntax and `norma:db` imports during analysis setup; importing
        // a descriptor here must not make frame declarations available in an unrelated module.
        // Missing frame identities are handled by the remapper like other unsupported payloads.
        let mut imported_interfaces = FxHashMap::default();
        let mut skipped = Vec::new();

        // Phase 1: install every nominal shell before remapping any payload.
        // A public file interface may name a nominal exported by another
        // namespace that sorts later in `interfaces` (e.g. scene -> triga).
        // Keeping this phase global prevents BTreeMap order from hollowing
        // otherwise valid struct fields and callable signatures.
        for (namespace_name, interface) in interfaces {
            let namespace = interner.intern(namespace_name);
            let mut exports = FxHashMap::default();
            let mut canonical_exports = FxHashMap::default();
            let identity = interface.identity.clone();
            let strict_members = strict_library_members(locale_pack, identity.as_ref());

            for (member, export) in &interface.exports {
                let member_kind = exported_member_kind(&export.kind);
                let (export_identity, canonical_member) =
                    reexport_context(identity.as_ref(), member);
                if !install_localized_member(
                    locale_pack,
                    export_identity.as_ref(),
                    None,
                    Some(member_kind),
                    &canonical_member,
                ) {
                    skipped.push(FileInterfaceSkippedExport::new(
                        namespace_name,
                        export_identity.as_ref(),
                        None,
                        member_kind,
                        member,
                        skipped_member_surfaces(
                            locale_pack,
                            export_identity.as_ref(),
                            None,
                            member_kind,
                            &canonical_member,
                        ),
                        "strict_locale_pack_member_omitted",
                    ));
                    continue;
                }
                let projected_members = projected_member_names(
                    locale_pack,
                    export_identity.as_ref(),
                    None,
                    member_kind,
                    &canonical_member,
                );
                let primary_member = projected_members
                    .first()
                    .map_or(member.as_str(), String::as_str);
                let primary_sym = interner.intern(primary_member);
                if primary_sym != interner.intern(member) {
                    canonical_exports.insert(interner.intern(member), primary_sym);
                }
                let imported = match &export.kind {
                    FileExportKind::Struct(strukt) => self.import_struct_file_export_shell(
                        strukt,
                        types,
                        interner,
                        export_identity.as_ref(),
                    ),
                    FileExportKind::Enum(nominal) => self.import_enum_file_export(
                        interner.intern(&nominal.name),
                        types,
                        nominal,
                        interner,
                        export_identity.as_ref(),
                    ),
                    FileExportKind::Interface(nominal) => {
                        let imported = self.import_nominal_file_export(
                            interner.intern(&nominal.name),
                            SymbolKind::Interface,
                            types,
                            Type::Interface,
                            Vec::new(),
                            export_identity.as_ref(),
                            InterfaceGenericParam::kinds(&nominal.params),
                        );
                        // Contract arity and argument substitution need the
                        // imported implendum's parameter names.
                        if let ImportedFileExport::Type(ImportedFileType {
                            def_id: Some(def_id),
                            ..
                        }) = &imported
                        {
                            let params = nominal
                                .params
                                .iter()
                                .map(|param| interner.intern(&param.name))
                                .collect();
                            self.imported_contract_type_params.insert(*def_id, params);
                            if let Some(role) = &nominal.radix_contract {
                                self.imported_contract_roles.insert(*def_id, role.clone());
                            }
                        }
                        imported
                    }
                    FileExportKind::TypeAlias(_)
                    | FileExportKind::Const(..)
                    | FileExportKind::Function(_) => continue,
                };
                if let Some(flags) = interface.comparable_type_params.get(member) {
                    match &imported {
                        ImportedFileExport::Struct(strukt) => {
                            self.imported_comparable_nominals
                                .insert(strukt.def_id, flags.clone());
                        }
                        ImportedFileExport::Type(ImportedFileType {
                            def_id: Some(def_id),
                            ..
                        }) => {
                            self.imported_comparable_nominals
                                .insert(*def_id, flags.clone());
                        }
                        ImportedFileExport::Type(_) | ImportedFileExport::Function(..) => {}
                    }
                }
                for projected_member in projected_members {
                    exports.insert(interner.intern(&projected_member), imported.clone());
                }
            }
            imported_interfaces.insert(
                namespace,
                ImportedFileInterface {
                    exports,
                    tensor_edge_policy_requirements: FxHashMap::default(),
                    canonical_exports,
                    strict_members,
                    identity,
                    const_members: FxHashSet::default(),
                    const_values: FxHashMap::default(),
                    unavailable: FxHashMap::default(),
                    device_contracts: FxHashMap::default(),
                    eligibility_contracts: FxHashMap::default(),
                    field_walk_templates: FxHashMap::default(),
                    air_callables: FxHashSet::default(),
                    comparable_functions: FxHashMap::default(),
                    function_param_names: FxHashMap::default(),
                    unbound_size_params: FxHashMap::default(),
                },
            );
        }

        // Phase 2: remap aliases/constants, then fill struct fields and
        // interface methods now that every nominal shell exists.
        for (namespace_name, interface) in interfaces {
            let namespace = interner.intern(namespace_name);
            let Some(imported) = imported_interfaces.get_mut(&namespace) else {
                continue;
            };
            // Locale projection governs cross-package surfaces. Same-package
            // imports still need nested fields and methods to typecheck the
            // provider's own sibling modules, even when those internals have
            // no public pack row.
            let same_package = self.namespace_same_package(namespace);

            for (member, export) in &interface.exports {
                let member_kind = exported_member_kind(&export.kind);
                let (export_identity, canonical_member) =
                    reexport_context(imported.identity.as_ref(), member);
                if !install_localized_member(
                    locale_pack,
                    export_identity.as_ref(),
                    None,
                    Some(member_kind),
                    &canonical_member,
                ) {
                    continue;
                }
                let projected_members = projected_member_names(
                    locale_pack,
                    export_identity.as_ref(),
                    None,
                    member_kind,
                    &canonical_member,
                );
                // Const data members and type aliases both remap to an
                // `ImportedFileExport::Type`; record the const members so the
                // typechecker can resolve `module.CONST` value references
                // without exposing type exports as value references.
                let is_const = matches!(&export.kind, FileExportKind::Const(..));
                let (snapshot, decl_param_kinds) = match &export.kind {
                    FileExportKind::TypeAlias(alias) => (
                        &alias.body,
                        crate::file_interface::InterfaceGenericParam::kinds(&alias.params),
                    ),
                    FileExportKind::Const(snapshot, _) => (snapshot, Vec::new()),
                    _ => continue,
                };
                match import_interface_type_with_resolver(snapshot, types, interner, self) {
                    Ok(ty) => {
                        let exported = ImportedFileExport::Type(ImportedFileType {
                            ty,
                            def_id: None,
                            methods: Vec::new(),
                            decl_param_kinds,
                        });
                        for projected_member in projected_members {
                            let member_sym = interner.intern(&projected_member);
                            if is_const {
                                imported.const_members.insert(member_sym);
                                if let FileExportKind::Const(_, Some(value)) = &export.kind {
                                    intern_interface_const_texts(value, interner);
                                    imported.const_values.insert(member_sym, value.clone());
                                }
                            }
                            imported.exports.insert(member_sym, exported.clone());
                        }
                    }
                    Err(err) => skipped.push(FileInterfaceSkippedExport::from_error(
                        namespace_name,
                        export_identity.as_ref(),
                        None,
                        member_kind,
                        member,
                        projected_members.clone(),
                        &err,
                    )),
                }
            }

            // Skip fields/methods that cannot be remapped; keep the export shell.
            for (member, export) in &interface.exports {
                let member_kind = exported_member_kind(&export.kind);
                let (export_identity, canonical_member) =
                    reexport_context(imported.identity.as_ref(), member);
                if !install_localized_member(
                    locale_pack,
                    export_identity.as_ref(),
                    None,
                    Some(member_kind),
                    &canonical_member,
                ) {
                    continue;
                }
                let projected_members = projected_member_names(
                    locale_pack,
                    export_identity.as_ref(),
                    None,
                    member_kind,
                    &canonical_member,
                );
                match &export.kind {
                    FileExportKind::Struct(strukt) => {
                        let (fields, field_skipped) = self.import_struct_fields_partial(
                            namespace_name,
                            strukt,
                            export_identity.as_ref(),
                            locale_pack,
                            types,
                            interner,
                        );
                        let (methods, method_skipped) = self.import_interface_methods_partial(
                            namespace_name,
                            &strukt.methods,
                            &strukt.name,
                            export_identity.as_ref(),
                            locale_pack,
                            same_package,
                            types,
                            interner,
                        );
                        let implements = self.import_struct_implements(strukt, types, interner);
                        skipped.extend(field_skipped);
                        skipped.extend(method_skipped);
                        for projected_member in projected_members {
                            let member_sym = interner.intern(&projected_member);
                            if let Some(ImportedFileExport::Struct(existing)) =
                                imported.exports.get_mut(&member_sym)
                            {
                                existing.fields.clone_from(&fields);
                                existing.methods.clone_from(&methods);
                                existing.implements.clone_from(&implements);
                            }
                        }
                    }
                    FileExportKind::Enum(nominal) => {
                        for projected_member in projected_members {
                            let member_sym = interner.intern(&projected_member);
                            if let Some(ImportedFileExport::Type(existing)) =
                                imported.exports.get(&member_sym)
                                && let Some(enum_def) = existing.def_id
                            {
                                self.import_enum_variants_partial(
                                    enum_def, nominal, types, interner,
                                );
                            }
                        }
                    }
                    FileExportKind::Interface(nominal) => {
                        let (methods, method_skipped) = self.import_interface_methods_partial(
                            namespace_name,
                            &nominal.methods,
                            &nominal.name,
                            export_identity.as_ref(),
                            locale_pack,
                            same_package,
                            types,
                            interner,
                        );
                        skipped.extend(method_skipped);
                        for projected_member in projected_members {
                            let member_sym = interner.intern(&projected_member);
                            if let Some(ImportedFileExport::Type(existing)) =
                                imported.exports.get_mut(&member_sym)
                            {
                                existing.methods.clone_from(&methods);
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Phase 3: functions (signatures may name imported genera).
            for (member, export) in &interface.exports {
                let FileExportKind::Function(callable) = &export.kind else {
                    continue;
                };
                let (export_identity, canonical_member) =
                    reexport_context(imported.identity.as_ref(), member);
                if !install_localized_member(
                    locale_pack,
                    export_identity.as_ref(),
                    None,
                    Some(InterfaceMemberKind::Function),
                    &canonical_member,
                ) {
                    continue;
                }
                let projected_members = projected_member_names(
                    locale_pack,
                    export_identity.as_ref(),
                    None,
                    InterfaceMemberKind::Function,
                    &canonical_member,
                );
                let requirements = callable
                    .tensor_edge_policy_requirements
                    .iter()
                    .map(|requirement| {
                        let policy_param = interner.intern(&requirement.policy_param);
                        let policy_type = types.intern(Type::Param(policy_param));
                        let element_type = import_interface_type_with_resolver(
                            &requirement.element_type,
                            types,
                            interner,
                            self,
                        )?;
                        Ok(TensorEdgePolicyRequirement {
                            policy_type,
                            element_type,
                            rank: requirement.rank,
                        })
                    })
                    .collect::<Result<Vec<_>, FileInterfaceError>>();
                match (
                    import_interface_callable_with_resolver(callable, types, interner, self),
                    requirements,
                ) {
                    (Ok(sig), Ok(requirements)) => {
                        let axis: Vec<bool> =
                            callable.params.iter().map(|param| param.axis).collect();
                        let exported = ImportedFileExport::Function(sig, axis);
                        let policy_def =
                            (!requirements.is_empty()).then(|| self.fresh_builtin_def_id());
                        let gates = interface.unavailable.get(member);
                        let is_air = interface.air_callables.contains(member);
                        let comparable_flags = interface.comparable_type_params.get(member);
                        let param_names = interface.function_param_names.get(member).map(|names| {
                            names
                                .iter()
                                .map(|name| interner.intern(name))
                                .collect::<Vec<_>>()
                        });
                        let unbound_size_params =
                            interface.unbound_size_params.get(member).map(|params| {
                                params
                                    .iter()
                                    .map(|(index, name, whole_shape)| {
                                        (*index, interner.intern(name), *whole_shape)
                                    })
                                    .collect::<Vec<_>>()
                            });
                        let field_walk_template =
                            interface.field_walk_templates.get(member).map(|opt| {
                                opt.as_ref()
                                    .and_then(|template| {
                                        template.import(types, interner, self).ok()
                                    })
                                    .map(|(function, annotations)| ImportedFieldWalkTemplate {
                                        function,
                                        annotations,
                                    })
                            });
                        for projected_member in projected_members {
                            let member = interner.intern(&projected_member);
                            imported.exports.insert(member, exported.clone());
                            if let Some(template_entry) = &field_walk_template {
                                imported
                                    .field_walk_templates
                                    .insert(member, template_entry.clone());
                            }
                            if is_air {
                                imported.air_callables.insert(member);
                            }
                            if let Some(flags) = comparable_flags {
                                imported.comparable_functions.insert(member, flags.clone());
                            }
                            if let Some(names) = &param_names {
                                imported.function_param_names.insert(member, names.clone());
                            }
                            if let Some(params) = &unbound_size_params {
                                imported.unbound_size_params.insert(member, params.clone());
                            }
                            if let Some(gates) = gates {
                                imported.unavailable.insert(member, gates.clone());
                            }
                            if let Some(contract) = &callable.eligibility {
                                imported
                                    .eligibility_contracts
                                    .insert(member, contract.clone());
                            }
                            if let Some(contract) = &callable.device {
                                imported.device_contracts.insert(member, contract.clone());
                            }
                            if let Some(policy_def) = policy_def {
                                imported
                                    .tensor_edge_policy_requirements
                                    .insert(member, (policy_def, requirements.clone()));
                            }
                        }
                    }
                    (Err(err), _) | (_, Err(err)) => {
                        skipped.push(FileInterfaceSkippedExport::from_error(
                            namespace_name,
                            export_identity.as_ref(),
                            None,
                            InterfaceMemberKind::Function,
                            member,
                            projected_members.clone(),
                            &err,
                        ));
                    }
                }
            }
        }
        self.file_interfaces = imported_interfaces;
        self.import_ad_routes(interfaces, interner, types);
        Ok(skipped)
    }

    /// Materialize the conversation types of imported `@ ad` handlers. A
    /// route whose opener or reply names a nominal this file cannot see stays
    /// untyped: its call sites keep bare `sermo`.
    fn import_ad_routes(
        &mut self,
        interfaces: &BTreeMap<String, FileInterface>,
        interner: &mut radix_lexer::Interner,
        types: &mut TypeTable,
    ) {
        let mut routes = Vec::new();
        for export in interfaces
            .values()
            .flat_map(|interface| interface.routes.values())
        {
            let import = |snapshot: Option<&crate::file_interface::InterfaceTypeSnapshot>,
                          fallback: radix_types::Primitive,
                          types: &mut TypeTable,
                          interner: &mut radix_lexer::Interner| {
                match snapshot {
                    Some(snapshot) => {
                        import_interface_type_with_resolver(snapshot, types, interner, self).ok()
                    }
                    None => Some(types.primitive(fallback)),
                }
            };
            let Some(opener) = import(
                export.opener.as_ref(),
                radix_types::Primitive::Nihil,
                types,
                interner,
            ) else {
                continue;
            };
            let Some(reply) = import(
                export.reply.as_ref(),
                radix_types::Primitive::Vacuum,
                types,
                interner,
            ) else {
                continue;
            };
            routes.push(ImportedAdRoute {
                route: interner.intern(&export.route),
                opener,
                reply,
            });
        }
        self.imported_ad_routes = routes;
    }

    /// Conversation types of routes served by imported files.
    ///
    /// The slice contains only routes whose opener and reply both remapped. Missing authored types
    /// use the primitive fallbacks noted on `ImportedAdRoute`; an empty slice is not evidence that
    /// no routes were exported. Installation replaces the list and does not deduplicate route
    /// names.
    #[must_use]
    pub fn imported_ad_routes(&self) -> &[ImportedAdRoute] {
        &self.imported_ad_routes
    }

    /// Install a nominal shell without a lexical binding, reusing identity-bearing duplicates.
    ///
    /// The caller supplies a matching symbol kind and type constructor. Provenance-free imports
    /// allocate independently so the legacy short-name collision guard can reject ambiguity.
    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    fn import_nominal_file_export(
        &mut self,
        name: LexSymbol,
        kind: SymbolKind,
        types: &mut TypeTable,
        make_type: impl FnOnce(DefId) -> Type,
        methods: Vec<ImportedFileInterfaceMethod>,
        identity: Option<&InterfaceLibraryIdentity>,
        decl_param_kinds: Vec<radix_syntax::GenericParamKind>,
    ) -> ImportedFileExport {
        let nominal_kind = match kind {
            SymbolKind::Struct => Some(InterfaceNominalKind::Struct),
            SymbolKind::Enum => Some(InterfaceNominalKind::Enum),
            SymbolKind::Interface => Some(InterfaceNominalKind::Interface),
            _ => None,
        };
        // Canonical duplicate-reuse: the same module installed under a second
        // alias must unify to one semantic type, so reuse the first install's
        // type + def instead of minting a fresh nominal. Only applies to
        // identity-bearing interfaces: without a module identity the provenance
        // is unknown and the legacy name-keyed ambiguity guard must keep firing.
        if let Some((existing_ty, existing_def)) =
            identity.and_then(|_| self.canonical_nominal_for(nominal_kind, identity, name))
        {
            return ImportedFileExport::Type(ImportedFileType {
                ty: existing_ty,
                def_id: Some(existing_def),
                methods,
                decl_param_kinds,
            });
        }
        let def_id = self.fresh_def_id();
        let ty = types.intern(make_type(def_id));
        if let Some(nominal_kind) = nominal_kind {
            self.register_imported_nominal_type(nominal_kind, identity, name, ty, def_id);
        }
        if !decl_param_kinds.is_empty() {
            self.register_generic_param_kinds(def_id, decl_param_kinds.clone());
        }
        self.symbols.insert(
            def_id,
            Symbol {
                def_id,
                name,
                kind,
                ty: Some(ty),
                mutable: false,
                span: Span::default(),
            },
        );
        ImportedFileExport::Type(ImportedFileType {
            ty,
            def_id: Some(def_id),
            methods,
            decl_param_kinds,
        })
    }

    /// Install an imported enum export: the enum nominal shell plus consumer
    /// variant definitions.
    ///
    /// Variants get fresh consumer `DefId`s registered under the enum's parent
    /// link so `module.VARIANT` value references resolve, typecheck as
    /// `Type::Enum(consumer_def)`, and lower through the entry's variant
    /// aggregate seam.
    fn import_enum_file_export(
        &mut self,
        name: LexSymbol,
        types: &mut TypeTable,
        nominal: &InterfaceNominalExport,
        interner: &mut radix_lexer::Interner,
        identity: Option<&InterfaceLibraryIdentity>,
    ) -> ImportedFileExport {
        // Canonical duplicate-reuse: a second alias of the same module unifies
        // to one semantic type. Only for identity-bearing interfaces; without
        // identity the legacy name-keyed ambiguity guard must keep firing.
        if let Some((existing_ty, existing_def)) = identity.and_then(|_| {
            self.canonical_nominal_for(Some(InterfaceNominalKind::Enum), identity, name)
        }) {
            return ImportedFileExport::Type(ImportedFileType {
                ty: existing_ty,
                def_id: Some(existing_def),
                methods: Vec::new(),
                decl_param_kinds: InterfaceGenericParam::kinds(&nominal.params),
            });
        }
        let enum_def = self.fresh_def_id();
        let ty = types.intern(Type::Enum(enum_def));
        self.register_imported_nominal_type(
            InterfaceNominalKind::Enum,
            identity,
            name,
            ty,
            enum_def,
        );
        let decl_param_kinds = InterfaceGenericParam::kinds(&nominal.params);
        if !decl_param_kinds.is_empty() {
            self.register_generic_param_kinds(enum_def, decl_param_kinds.clone());
            let params = nominal
                .params
                .iter()
                .map(|param| interner.intern(&param.name))
                .collect();
            self.imported_enum_type_params.insert(enum_def, params);
        }
        // Phase 1 installs the enum nominal + variant shells (names, symbols,
        // parents) only. Payload fields are remapped in phase 2 once every
        // namespace's nominal shells exist: a variant field may reference a
        // nominal from a sibling module that sorts later in the interface map,
        // and eager remap would skip the whole export (WARN014) on an
        // otherwise-valid cross-module union whose payload names a nominal
        // exported by a sibling module.
        let variants = nominal
            .variants
            .iter()
            .map(|variant| {
                let variant_def = self.fresh_def_id();
                let variant_name = interner.intern(&variant.name);
                self.symbols.insert(
                    variant_def,
                    Symbol {
                        def_id: variant_def,
                        name: variant_name,
                        kind: SymbolKind::Variant,
                        ty: Some(ty),
                        mutable: false,
                        span: Span::default(),
                    },
                );
                self.register_variant_parent(variant_def, enum_def);
                ImportedEnumVariant {
                    def_id: variant_def,
                    name: variant_name,
                    fields: Vec::new(),
                    payload_unresolved: false,
                }
            })
            .collect();
        self.imported_enum_variants.insert(enum_def, variants);
        self.symbols.insert(
            enum_def,
            Symbol {
                def_id: enum_def,
                name,
                kind: SymbolKind::Enum,
                ty: Some(ty),
                mutable: false,
                span: Span::default(),
            },
        );
        ImportedFileExport::Type(ImportedFileType {
            ty,
            def_id: Some(enum_def),
            methods: Vec::new(),
            decl_param_kinds,
        })
    }

    /// Remap enum variant payload fields (phase 2 of file import). Payload
    /// fields that fail consumer-side remap are omitted from the row, but the
    /// row itself always stays, flagged `payload_unresolved`: the commune
    /// projection arms every variant from these rows and its pattern binds
    /// only the shared field, so a dropped row would leave that variant to
    /// the runtime trap fallback, while `variant_child` excludes flagged
    /// rows so the package-MIR merge fails closed on the unknown payload
    /// identity.
    fn import_enum_variants_partial(
        &mut self,
        enum_def: DefId,
        nominal: &InterfaceNominalExport,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) {
        let Some(existing) = self.imported_enum_variants.get(&enum_def).cloned() else {
            return;
        };
        let remapped = existing
            .iter()
            .zip(nominal.variants.iter())
            .map(|(existing_variant, snapshot_variant)| {
                let mut payload_unresolved = false;
                let fields = snapshot_variant
                    .fields
                    .iter()
                    .filter_map(|field| {
                        if let Ok((ty, init)) =
                            import_interface_type_with_resolver(&field.ty, types, interner, self)
                                .and_then(|ty| {
                                    let init = field
                                        .default
                                        .as_ref()
                                        .map(|default| default.import(types, interner, self))
                                        .transpose()?;
                                    Ok((ty, init))
                                })
                        {
                            Some(ImportedFileStructField {
                                name: interner.intern(&field.name),
                                ty,
                                optional: field.optional,
                                required: field.required,
                                modifier: field.modifier,
                                visibility: field.visibility,
                                init,
                            })
                        } else {
                            payload_unresolved = true;
                            None
                        }
                    })
                    .collect::<Vec<_>>();
                ImportedEnumVariant {
                    def_id: existing_variant.def_id,
                    name: existing_variant.name,
                    fields,
                    payload_unresolved,
                }
            })
            .collect();
        self.imported_enum_variants.insert(enum_def, remapped);
        let commune = nominal
            .shared_fields
            .iter()
            .filter_map(|field| {
                import_interface_type_with_resolver(&field.ty, types, interner, self)
                    .ok()
                    .map(|ty| CommuneField {
                        name: interner.intern(&field.name),
                        ty,
                        span: Span::default(),
                    })
            })
            .collect();
        self.commune_fields.insert(enum_def, commune);
    }

    /// Import methods in declaration order, recording locale omissions and signature failures.
    ///
    /// Same-package imports bypass the locale omission gate, not signature remapping. Only the
    /// first projected surface is retained beside the canonical name. Successful methods receive
    /// fresh callback IDs, but no symbol records or lexical bindings are installed for those IDs.
    // WHY: this internal analysis entry threads independently supplied context; grouping it into a wrapper would not shrink the argument set.
    #[allow(clippy::too_many_arguments)]
    fn import_interface_methods_partial(
        &mut self,
        namespace: &str,
        methods: &[InterfaceMethodExport],
        owner: &str,
        identity: Option<&InterfaceLibraryIdentity>,
        locale_pack: Option<&LocalePack>,
        same_package: bool,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) -> (
        Vec<ImportedFileInterfaceMethod>,
        Vec<FileInterfaceSkippedExport>,
    ) {
        let mut imported = Vec::new();
        let mut skipped = Vec::new();
        for method in methods {
            let kind = InterfaceMemberKind::Method;
            if !same_package
                && !install_localized_member(
                    locale_pack,
                    identity,
                    Some(owner),
                    Some(kind),
                    &method.name,
                )
            {
                skipped.push(FileInterfaceSkippedExport::new(
                    namespace,
                    identity,
                    Some(owner),
                    kind,
                    &method.name,
                    skipped_member_surfaces(locale_pack, identity, Some(owner), kind, &method.name),
                    "strict_locale_pack_member_omitted",
                ));
                continue;
            }
            let projected_surfaces =
                projected_member_names(locale_pack, identity, Some(owner), kind, &method.name);
            let sig = match import_interface_callable_with_resolver(
                &method.callable,
                types,
                interner,
                self,
            ) {
                Ok(sig) => sig,
                Err(err) => {
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        namespace,
                        identity,
                        Some(owner),
                        kind,
                        &method.name,
                        projected_surfaces,
                        &err,
                    ));
                    continue;
                }
            };
            let name = interner.intern(&method.name);
            let surface_name = interner.intern(
                projected_surfaces
                    .first()
                    .map_or(method.name.as_str(), String::as_str),
            );
            let axis: Vec<bool> = method
                .callable
                .params
                .iter()
                .map(|param| param.axis)
                .collect();
            imported.push(ImportedFileInterfaceMethod {
                def_id: self.fresh_def_id(),
                name,
                surface_name,
                sig,
                axis,
                visibility: method.visibility,
                unavailable: method.unavailable.clone(),
            });
        }
        (imported, skipped)
    }

    /// Install struct nominal identity without fields (phase 1 of file import).
    fn import_struct_file_export_shell(
        &mut self,
        strukt: &InterfaceStructExport,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
        identity: Option<&InterfaceLibraryIdentity>,
    ) -> ImportedFileExport {
        let name = interner.intern(&strukt.name);
        let type_params: Vec<LexSymbol> = strukt
            .params
            .iter()
            .map(|param| interner.intern(&param.name))
            .collect();
        // Canonical duplicate-reuse: a second alias of the same module unifies
        // to one semantic type. Only for identity-bearing interfaces; without
        // identity the legacy name-keyed ambiguity guard must keep firing.
        if let Some((existing_ty, existing_def)) = identity.and_then(|_| {
            self.canonical_nominal_for(Some(InterfaceNominalKind::Struct), identity, name)
        }) {
            return ImportedFileExport::Struct(ImportedFileStruct {
                is_json: strukt.is_json,
                implements: Vec::new(),
                def_id: existing_def,
                ty: existing_ty,
                fields: Vec::new(),
                methods: Vec::new(),
                type_params,
            });
        }
        let def_id = self.fresh_def_id();
        let ty = types.intern(Type::Struct(def_id));
        self.register_imported_nominal_type(
            InterfaceNominalKind::Struct,
            identity,
            name,
            ty,
            def_id,
        );
        self.register_generic_param_kinds(
            def_id,
            crate::file_interface::InterfaceGenericParam::kinds(&strukt.params),
        );
        self.symbols.insert(
            def_id,
            Symbol {
                def_id,
                name,
                kind: SymbolKind::Struct,
                ty: Some(ty),
                mutable: false,
                span: Span::default(),
            },
        );
        ImportedFileExport::Struct(ImportedFileStruct {
            is_json: strukt.is_json,
            implements: Vec::new(),
            def_id,
            ty,
            fields: Vec::new(),
            methods: Vec::new(),
            type_params,
        })
    }

    /// Remap the contracts an exported struct names in `implet`.
    ///
    /// A contract that does not resolve to an interface in this file's tables
    /// is dropped, so the struct stays unassignable to it (fail closed).
    fn import_struct_implements(
        &self,
        strukt: &InterfaceStructExport,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) -> Vec<radix_types::ContractRef> {
        strukt
            .implements
            .iter()
            .filter_map(|contract| {
                crate::file_interface::import_contract_ref_with_resolver(
                    contract, types, interner, self,
                )
                .ok()
            })
            .collect()
    }

    /// Import struct fields, skipping any field whose type or portable default cannot be remapped.
    ///
    /// Payload fields retain canonical names even when the diagnostic context lists projected
    /// surfaces. Locale membership controls namespace admission, not struct payload completeness.
    fn import_struct_fields_partial(
        &self,
        namespace: &str,
        strukt: &InterfaceStructExport,
        identity: Option<&InterfaceLibraryIdentity>,
        locale_pack: Option<&LocalePack>,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) -> (
        Vec<ImportedFileStructField>,
        Vec<FileInterfaceSkippedExport>,
    ) {
        let mut imported = Vec::new();
        let mut skipped = Vec::new();
        for field in &strukt.fields {
            let kind = InterfaceMemberKind::Field;
            // Struct fields are part of the nominal payload, not namespace
            // members. A strict consumer locale may omit field rows while
            // still importing the owning type (as the triga geometry pack
            // does), so field presence must not be gated by the member table.
            // Keep the remap below fail-closed: unsupported field types still
            // produce WARN014 and are omitted from the imported contract.
            let projected_surfaces = projected_member_names(
                locale_pack,
                identity,
                Some(&strukt.name),
                kind,
                &field.name,
            );
            let ty = match import_interface_type_with_resolver(&field.ty, types, interner, self) {
                Ok(ty) => ty,
                Err(err) => {
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        namespace,
                        identity,
                        Some(&strukt.name),
                        kind,
                        &field.name,
                        projected_surfaces,
                        &err,
                    ));
                    continue;
                }
            };
            let init = match field
                .default
                .as_ref()
                .map(|default| default.import(types, interner, self))
                .transpose()
            {
                Ok(init) => init,
                Err(err) => {
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        namespace,
                        identity,
                        Some(&strukt.name),
                        kind,
                        &field.name,
                        projected_surfaces,
                        &err,
                    ));
                    continue;
                }
            };
            imported.push(ImportedFileStructField {
                name: interner.intern(&field.name),
                ty,
                optional: field.optional,
                required: field.required,
                modifier: field.modifier,
                visibility: field.visibility,
                init,
            });
        }
        (imported, skipped)
    }

    /// Test namespace membership after applying any known import-visibility rejection.
    ///
    /// Known `@ interna` declarations require a same-package seam; known module-private names
    /// are rejected. Missing visibility metadata is not itself a rejection.
    ///
    /// This is an admission query, not a typed member lookup. An installed nonempty interface can
    /// supply a member even if it is absent from the export-name table. With neither a nonempty
    /// interface nor an export table, unknown names are unrestricted; visibility rejections win
    /// first.
    #[must_use]
    pub fn namespace_exports_member(&self, namespace: LexSymbol, member: LexSymbol) -> bool {
        if self
            .namespace_member_rejection_issue(namespace, member)
            .is_some()
        {
            return false;
        }
        if let Some(interface) = self
            .file_interfaces
            .get(&namespace)
            .filter(|interface| !interface.exports.is_empty())
        {
            if Self::file_interface_export_key(interface, member).is_some() {
                return true;
            }
            return self
                .namespace_exports
                .get(&namespace)
                .is_some_and(|members| members.contains_key(&member));
        }
        self.namespace_exports
            .get(&namespace)
            .is_none_or(|members| members.contains_key(&member))
    }

    /// Return whether any interface was installed under this namespace key.
    ///
    /// An empty or partially remapped interface still counts; this does not prove that a requested
    /// member exists or that a lexical module binding was introduced.
    #[must_use]
    pub fn namespace_has_file_interface(&self, namespace: LexSymbol) -> bool {
        self.file_interfaces.contains_key(&namespace)
    }

    /// The portable library identity of a namespace's file interface, when
    /// the exporter recorded one (`norma:console` carries its provider package
    /// and module path; a contract-installed interface carries none).
    ///
    /// The identity names the *provider*, not the consumer's binding, so it
    /// stays stable under any import alias.
    ///
    /// Returns `None` for both an unknown namespace and an installed interface without provenance.
    /// The returned reference is borrowed from resolver-owned metadata.
    #[must_use]
    pub fn namespace_file_identity(
        &self,
        namespace: LexSymbol,
    ) -> Option<&InterfaceLibraryIdentity> {
        self.file_interfaces
            .get(&namespace)
            .and_then(|interface| interface.identity.as_ref())
    }

    /// Record that a selective import binding names a `field_walk_template` function.
    pub fn bind_selective_field_walk_template(
        &mut self,
        binding: DefId,
        namespace: LexSymbol,
        member: LexSymbol,
    ) {
        self.selective_field_walk_templates
            .insert(binding, (namespace, member));
    }

    /// The `(namespace, exported_member)` pair for a selectively imported `field_walk_template`.
    #[must_use]
    pub fn selective_field_walk_template(&self, binding: DefId) -> Option<(LexSymbol, LexSymbol)> {
        self.selective_field_walk_templates.get(&binding).copied()
    }

    /// Record that a selective import binding names an exported `RadixLane::Air` function.
    pub fn bind_selective_air_callable(
        &mut self,
        binding: DefId,
        namespace: LexSymbol,
        member: LexSymbol,
    ) {
        self.selective_air_callables
            .insert(binding, (namespace, member));
    }

    /// The `(namespace, exported_member)` pair for a selectively imported `RadixLane::Air` function.
    #[must_use]
    pub fn selective_air_callable(&self, binding: DefId) -> Option<(LexSymbol, LexSymbol)> {
        self.selective_air_callables.get(&binding).copied()
    }

    /// Record that a selective import binding names an imported type export.
    ///
    /// Replaces any previous route for `binding`; does not bind a lexical name or validate the
    /// member. `path` is an installed namespace key and `member` its source-facing export spelling,
    /// both from the consumer interner. Later queries can still return `None` if that route is
    /// unusable.
    pub fn bind_selective_type_import(
        &mut self,
        binding: DefId,
        path: LexSymbol,
        member: LexSymbol,
    ) {
        self.selective_type_imports.insert(binding, (path, member));
    }

    /// The imported type a selective import binding names, if it binds one.
    ///
    /// Returns `None` if no route was recorded, the member is absent/non-type, or visibility
    /// rejects it. Uses the source-facing type-payload lookup, which also stores const export
    /// payloads.
    #[must_use]
    pub fn selective_import_type(&self, binding: DefId) -> Option<TypeId> {
        let (path, member) = self.selective_type_imports.get(&binding)?;
        self.namespace_file_type(*path, *member)
    }

    /// Return the type reached through the nearest name binding's recorded selective-import route.
    ///
    /// `None` covers an unbound name, shadowing by a binding without such a route, and all failures
    /// of `selective_import_type`. An outer selective import is not retried when a nearer binding
    /// lacks a route. This query is separate from type-kind lookup in lexical frames.
    #[must_use]
    pub fn lookup_selective_import_type(&self, name: LexSymbol) -> Option<TypeId> {
        self.selective_import_type(self.lookup(name)?)
    }

    /// Declaration parameter kinds of the imported type the visible name
    /// `name` binds through a selective import.
    ///
    /// Returns an owned list in declaration order. `None` covers a missing/shadowed selective
    /// binding, a rejected member, or missing metadata; an empty list is a recorded
    /// nongeneric/fallback row.
    #[must_use]
    pub fn lookup_selective_import_decl_param_kinds(
        &self,
        name: LexSymbol,
    ) -> Option<Vec<radix_syntax::GenericParamKind>> {
        let (path, member) = self.selective_type_imports.get(&self.lookup(name)?)?;
        self.namespace_file_decl_param_kinds(*path, *member)
    }

    /// Return the remapped function signature for an imported file namespace member.
    ///
    /// Known `@ interna` signatures are refused across packages. This depends on the
    /// caller-supplied declaration-tier metadata; missing tiers do not cause rejection.
    ///
    /// Returns `None` for an unknown namespace/member, a non-function, a strict-pack spelling miss,
    /// or an import-seam rejection. Availability annotations are separate metadata: a signature
    /// here does not establish that calling the function is permitted on the selected target.
    #[must_use]
    pub fn namespace_file_function(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&FuncSig> {
        if self
            .namespace_member_rejection_issue(namespace, member)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        match interface
            .exports
            .get(&Self::file_interface_export_key(interface, member)?)?
        {
            ImportedFileExport::Function(sig, _) => Some(sig),
            ImportedFileExport::Type(_) | ImportedFileExport::Struct(_) => None,
        }
    }

    // Post-HIR canonical member lookups.
    //
    // HIR records canonical library export names (locale surfaces exist only
    // at the source boundary), while the installed export map is keyed by the
    // consumer-locale surface spelling. These lookups resolve a canonical name
    // through the reverse projection and do not re-apply the source-boundary
    // strict rule — the resolve pass rejects non-listed spellings before HIR
    // lowering, so the typechecker sees only names projected from valid
    // surfaces. The source-boundary API (`namespace_file_function` et al.)
    // keeps its strict behavior for pre-HIR callers.

    /// Surface export key that carries a post-HIR canonical member name.
    fn file_interface_export_key_for_canonical(
        interface: &ImportedFileInterface,
        canonical: LexSymbol,
    ) -> Option<LexSymbol> {
        let surface = interface
            .canonical_exports
            .get(&canonical)
            .copied()
            .unwrap_or(canonical);
        interface.exports.contains_key(&surface).then_some(surface)
    }

    /// Test namespace membership using a post-HIR canonical member name.
    ///
    /// Accepts installed type/function/const payloads and the package export-name fallback.
    ///
    /// Bypasses source-spelling admission but retains known visibility rejections. Like the source
    /// query, it can fall back to package export names and allows unknown names when no
    /// constraining table exists; it is not proof that a typed file-interface payload is installed.
    #[must_use]
    pub fn namespace_exports_member_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> bool {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return false;
        }
        if let Some(interface) = self
            .file_interfaces
            .get(&namespace)
            .filter(|interface| !interface.exports.is_empty())
        {
            if Self::file_interface_export_key_for_canonical(interface, canonical).is_some() {
                return true;
            }
            return self
                .namespace_exports
                .get(&namespace)
                .is_some_and(|members| members.contains_key(&canonical));
        }
        self.namespace_exports
            .get(&namespace)
            .is_none_or(|members| members.contains_key(&canonical))
    }

    /// Remapped function signature for a post-HIR canonical file-interface member.
    ///
    /// Requires a canonical name already admitted through source resolution. Returns `None` for
    /// missing/non-function members or known visibility rejection; does not apply availability
    /// gates.
    #[must_use]
    pub fn namespace_file_function_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<&FuncSig> {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        match interface
            .exports
            .get(&Self::file_interface_export_key_for_canonical(
                interface, canonical,
            )?)? {
            ImportedFileExport::Function(sig, _) => Some(sig),
            ImportedFileExport::Type(_) | ImportedFileExport::Struct(_) => None,
        }
    }

    /// Declared `axis` markers of an imported function, keyed by its post-HIR canonical name.
    ///
    /// Flags follow parameter order. The call checker treats each missing position as `false`,
    /// retaining any flags present earlier in a short vector. Artifact-restored functions supply
    /// an empty vector. Returns `None` for a missing namespace/member, a non-function, or known
    /// visibility rejection; this does not apply availability gates.
    #[must_use]
    pub fn namespace_file_axis_params_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<&[bool]> {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        match interface
            .exports
            .get(&Self::file_interface_export_key_for_canonical(
                interface, canonical,
            )?)? {
            ImportedFileExport::Function(_, axis) => Some(axis),
            ImportedFileExport::Type(_) | ImportedFileExport::Struct(_) => None,
        }
    }

    /// `@ nondum` gates of the imported function a source-spelled namespace
    /// member names; `None` when the member is unmarked or not a function.
    ///
    /// Does not perform an import-tier rejection check; callers must establish accessibility
    /// separately. A present empty slice means a gate row was stored with no restrictions.
    #[must_use]
    pub fn namespace_file_unavailable(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&[InterfaceUnavailable]> {
        let interface = self.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key(interface, member)?;
        interface.unavailable.get(&key).map(Vec::as_slice)
    }

    /// Whether the imported function a source-spelled member name resolves to is a
    /// `field_walk_template`.
    #[must_use]
    pub fn namespace_file_is_field_walk_template(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> bool {
        let Some(interface) = self.file_interfaces.get(&namespace) else {
            return false;
        };
        let Some(key) = Self::file_interface_export_key(interface, member) else {
            return false;
        };
        interface.field_walk_templates.contains_key(&key)
    }

    /// Imported `field_walk_template` HIR for a source-spelled member name, if portable HIR was
    /// transported.
    #[must_use]
    pub fn namespace_file_field_walk_template(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&ImportedFieldWalkTemplate> {
        let interface = self.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key(interface, member)?;
        interface.field_walk_templates.get(&key)?.as_ref()
    }

    /// Whether the imported function a post-HIR canonical member name resolves to
    /// is a `field_walk_template`.
    #[must_use]
    pub fn namespace_file_is_field_walk_template_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> bool {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return false;
        }
        let Some(interface) = self.file_interfaces.get(&namespace) else {
            return false;
        };
        let Some(key) = Self::file_interface_export_key_for_canonical(interface, canonical) else {
            return false;
        };
        interface.field_walk_templates.contains_key(&key)
    }

    /// Whether an imported function named by a source-spelled export member is assigned to
    /// `RadixLane::Air`.
    #[must_use]
    pub fn namespace_file_is_air(&self, namespace: LexSymbol, member: LexSymbol) -> bool {
        let Some(interface) = self.file_interfaces.get(&namespace) else {
            return false;
        };
        let Some(key) = Self::file_interface_export_key(interface, member) else {
            return false;
        };
        interface.air_callables.contains(&key)
    }

    /// Whether the imported function a post-HIR canonical member name resolves to
    /// is assigned to `RadixLane::Air`.
    #[must_use]
    pub fn namespace_file_is_air_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> bool {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return false;
        }
        let Some(interface) = self.file_interfaces.get(&namespace) else {
            return false;
        };
        let Some(key) = Self::file_interface_export_key_for_canonical(interface, canonical) else {
            return false;
        };
        interface.air_callables.contains(&key)
    }

    /// Imported `field_walk_template` HIR for a post-HIR canonical member name, if portable HIR
    /// was transported.
    #[must_use]
    pub fn namespace_file_field_walk_template_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<&ImportedFieldWalkTemplate> {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        interface.field_walk_templates.get(&key)?.as_ref()
    }

    /// Device (`@ nucleum`) contract of the imported function a post-HIR
    /// canonical member name resolves to; `None` for an ordinary function or
    /// a member that is not a function.
    ///
    /// Missing namespaces/members, known visibility rejections, and absent contract rows return
    /// `None`. Snapshot restoration preserves these rows, including role, launch visibility,
    /// body-channel distinctions, and producer compilation mode. Presence is an imported contract,
    /// not proof of a usable body, permitted call site, or target qualification.
    #[must_use]
    pub fn namespace_file_device_contract_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<&InterfaceDeviceContract> {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        interface.device_contracts.get(&key)
    }

    /// Return whether an imported namespace function export is marked `purus` (`pure`).
    #[must_use]
    pub fn namespace_export_is_pure(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<bool> {
        let interface = self.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, member)?;
        let export = interface.exports.get(&key)?;
        match export {
            ImportedFileExport::Function(sig, _) => Some(sig.is_pure),
            _ => None,
        }
    }

    /// Ordinary-callable eligibility assertion for a post-HIR canonical imported member.
    ///
    /// Returns `None` for an unknown namespace/member, known declaration-tier rejection, or no
    /// installed eligibility row. Live imports and snapshots both retain these assertions.
    /// This reads producer metadata without rerunning its body proof or checking callable shape;
    /// it does not confer a device role, launchability, or target-specific permission. Availability
    /// gates and body-channel compatibility remain separate checks.
    #[must_use]
    pub fn namespace_file_eligibility_contract_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<&InterfaceEligibilityContract> {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        interface.eligibility_contracts.get(&key)
    }

    /// List imported device bodies whose producer compilation mode differs from `expected`.
    ///
    /// Each tuple is `(namespace_surface, member_surface, producer_mode)`, using the consumer's
    /// interner. Results are sorted by numeric namespace/member symbols; aliases are separate
    /// entries. All installed device contracts are scanned, regardless of usage or visibility.
    /// Source and missing-body channels are ignored, as are ordinary eligibility contracts.
    /// An empty result proves only that no stored canonical device body has a mode mismatch, not
    /// that every imported callable has a usable body. No payload bytes are decoded here.
    #[must_use]
    pub fn incompatible_device_body_modes(
        &self,
        expected: radix_types::DeviceMode,
    ) -> Vec<(LexSymbol, LexSymbol, radix_types::DeviceMode)> {
        let mut mismatches = Vec::new();
        for (&namespace, interface) in &self.file_interfaces {
            for (&member, contract) in &interface.device_contracts {
                if let InterfaceBodyChannel::Canonical(body) = &contract.body
                    && body.device_mode != expected
                {
                    mismatches.push((namespace, member, body.device_mode));
                }
            }
        }
        mismatches.sort_by_key(|(namespace, member, _)| (namespace.0, member.0));
        mismatches
    }

    /// `@ nondum` gates of the imported function a post-HIR canonical member
    /// name resolves to; `None` when the member is unmarked or not a function.
    ///
    /// Does not recheck visibility or source spelling. `None` also covers an unknown namespace or
    /// missing gate row; a present empty slice is a recorded row with no restrictions.
    #[must_use]
    pub fn namespace_file_unavailable_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<&[InterfaceUnavailable]> {
        let interface = self.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        interface.unavailable.get(&key).map(Vec::as_slice)
    }

    /// Record that a selective import binding names an `@ nondum` function.
    ///
    /// Replaces the stored gate list without checking the binding or function identity. Empty lists
    /// are retained and still make `has_unavailable_bindings` true.
    pub fn bind_unavailable_import(&mut self, binding: DefId, gates: Vec<InterfaceUnavailable>) {
        self.unavailable_bindings.insert(binding, gates);
    }

    /// `@ nondum` gates of the function a selective import binding names.
    ///
    /// `None` means no row was recorded; `Some(&[])` is an explicitly stored empty gate list.
    /// This accessor neither evaluates target restrictions nor establishes lexical visibility.
    #[must_use]
    pub fn binding_unavailable(&self, binding: DefId) -> Option<&[InterfaceUnavailable]> {
        self.unavailable_bindings.get(&binding).map(Vec::as_slice)
    }

    /// Whether any selective import binding names an `@ nondum` function.
    ///
    /// Checks for stored rows, including empty gate lists; does not inspect whether any gate
    /// applies to the selected target or whether its binding is currently visible.
    #[must_use]
    pub fn has_unavailable_bindings(&self) -> bool {
        !self.unavailable_bindings.is_empty()
    }

    /// Edge-policy obligations exported by a generic namespace function.
    ///
    /// The returned identity is a resolver-local key, never a producer
    /// `DefId`; requirement payload types have already been remapped into the
    /// consumer's arena.
    ///
    /// `None` means no obligations row was installed, the canonical member is missing, or
    /// visibility rejects it. Live installation creates rows only for nonempty requirements;
    /// artifact restoration does not restore this table.
    #[must_use]
    pub fn namespace_file_tensor_edge_policy_requirements_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<(DefId, &[TensorEdgePolicyRequirement])> {
        if self
            .namespace_member_rejection_issue(namespace, canonical)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        let member = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        let (def_id, requirements) = interface.tensor_edge_policy_requirements.get(&member)?;
        Some((*def_id, requirements))
    }

    /// Remapped value type for a post-HIR canonical file-interface CONST member.
    ///
    /// `None` covers missing namespaces, non-consts, and absent installed payloads. Does not apply
    /// import-tier or availability checks; callers must establish admission before using the
    /// payload.
    #[must_use]
    pub fn namespace_file_const_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<TypeId> {
        let interface = self.file_interfaces.get(&namespace)?;
        let member = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        if !interface.const_members.contains(&member) {
            return None;
        }
        match interface.exports.get(&member)? {
            ImportedFileExport::Type(ty) => Some(ty.ty),
            ImportedFileExport::Struct(_) | ImportedFileExport::Function(..) => None,
        }
    }

    /// Whether the source spelling `member` is accepted at the source boundary
    /// for `namespace`'s installed file interface.
    ///
    /// A strict (identity-defining, non-`la`) pack is total for that library:
    /// only its listed surface spellings resolve, even though post-HIR
    /// canonical lookups could resolve the installed member. Identity and
    /// non-strict surfaces accept the names as written.
    ///
    /// Outside strict interfaces this returns true even for unknown members or namespaces; it is a
    /// spelling gate only, not membership or visibility validation.
    #[must_use]
    pub fn namespace_member_surface_valid(&self, namespace: LexSymbol, member: LexSymbol) -> bool {
        match self.file_interfaces.get(&namespace) {
            Some(interface) if interface.strict_members => interface.exports.contains_key(&member),
            Some(_) | None => true,
        }
    }

    /// Visibility tier of an imported namespace member, if present.
    ///
    /// `None` means no row for this exact namespace/member key. It does not distinguish unknown
    /// members from missing caller-supplied metadata, and does not apply locale projection.
    #[must_use]
    pub fn namespace_export_tier(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<VisibilityTier> {
        self.namespace_exports
            .get(&namespace)?
            .get(&member)
            .copied()
    }

    /// Effective declaration tier, including module-private names absent from
    /// the export surface.
    ///
    /// Returns `None` immediately if the namespace has no declaration table. Within an existing
    /// namespace table, a missing member falls back to its export-tier row. Keys are matched
    /// exactly; no source/canonical spelling conversion occurs.
    #[must_use]
    pub fn namespace_declaration_tier(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<VisibilityTier> {
        self.namespace_declarations
            .get(&namespace)?
            .get(&member)
            .copied()
            .or_else(|| self.namespace_export_tier(namespace, member))
    }

    /// Same-package flag for `namespace`. Missing bindings are cross-package.
    #[must_use]
    pub fn namespace_same_package(&self, namespace: LexSymbol) -> bool {
        self.namespace_seams
            .get(&namespace)
            .copied()
            .unwrap_or(false)
    }

    /// Structured import-seam issue when `member` exists but is not importable.
    ///
    /// Returns `None` both for admitted declarations and for missing tier metadata. This classifies
    /// visibility only; callers still check member existence and surface admission. Missing seam
    /// flags are cross-package, and no diagnostic is emitted here.
    #[must_use]
    /// Record the sibling import specifier a test-section unit implicitly
    /// self-imports its program section under.
    ///
    /// `specifier` is the exact spelling of the synthesized selective import
    /// (`./<stem>`); it must match a key installed into the namespace tables by
    /// the same contract. Setting it twice keeps the last value.
    pub fn set_self_test_import(&mut self, specifier: &str, interner: &mut Interner) -> LexSymbol {
        let symbol = interner.intern(specifier);
        self.self_test_import = Some(symbol);
        symbol
    }

    /// Rejection issue for a name that resolves nowhere but is declared (and not
    /// exported) in this test-section unit's own program section.
    ///
    /// Returns `None` when this unit has no self import, or when the name is
    /// unknown to the program module as well; both keep the ordinary
    /// unknown-name diagnostic.
    #[must_use]
    pub fn self_test_rejection_issue(&self, name: LexSymbol) -> Option<&'static str> {
        let namespace = self.self_test_import?;
        // A self import is always same-file, so the only reachable rejection is
        // a module-private declaration; the dedicated issue names the test rule.
        self.namespace_member_rejection_issue(namespace, name)
            .map(|_| "test_section_module_private")
    }

    pub fn namespace_member_rejection_issue(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&'static str> {
        let seam = if self.namespace_same_package(namespace) {
            crate::passes::import_seam::ImportSeam::SamePackage
        } else {
            crate::passes::import_seam::ImportSeam::CrossPackage
        };
        crate::passes::import_seam::violation_issue(
            self.namespace_declaration_tier(namespace, member),
            seam,
        )
    }

    /// Prefer a directly installed source surface; only non-strict interfaces admit a canonical
    /// projection fallback. This lookup does not itself enforce declaration visibility.
    pub(super) fn file_interface_export_key(
        interface: &ImportedFileInterface,
        member: LexSymbol,
    ) -> Option<LexSymbol> {
        if interface.exports.contains_key(&member) {
            return Some(member);
        }
        if interface.strict_members {
            return None;
        }
        interface.canonical_exports.get(&member).copied()
    }

    /// All installed consumer surface keys for a file interface, including types, functions,
    /// and consts.
    ///
    /// Returns an empty list for an unknown namespace; order is unspecified and visibility is not
    /// filtered. Aliases are distinct keys even when their payloads share an identity.
    #[must_use]
    pub fn namespace_file_export_names(&self, namespace: LexSymbol) -> Vec<LexSymbol> {
        self.file_interfaces
            .get(&namespace)
            .map(|interface| interface.exports.keys().copied().collect())
            .unwrap_or_default()
    }

    /// Function exports installed for a file namespace binding.
    ///
    /// Returns installed consumer surface keys and borrowed signatures in unspecified order,
    /// without visibility or availability filtering. An absent namespace gives an empty list.
    #[must_use]
    pub fn namespace_file_function_exports(
        &self,
        namespace: LexSymbol,
    ) -> Vec<(LexSymbol, &FuncSig)> {
        self.file_interfaces
            .get(&namespace)
            .into_iter()
            .flat_map(|interface| interface.exports.iter())
            .filter_map(|(member, export)| match export {
                ImportedFileExport::Function(sig, _) => Some((*member, sig)),
                ImportedFileExport::Type(_) | ImportedFileExport::Struct(_) => None,
            })
            .collect()
    }

    /// Return the remapped type payload for an imported file namespace member.
    ///
    /// Known `@ interna` type payloads are refused across packages. Missing caller-supplied
    /// declaration-tier metadata does not itself cause rejection.
    ///
    /// Returns `None` for missing/non-type payloads, a source spelling miss, or visibility
    /// rejection. Const exports share the type-payload representation and can also return a type
    /// here; callers that require a declared type rather than a const must establish that
    /// distinction separately.
    #[must_use]
    pub fn namespace_file_type(&self, namespace: LexSymbol, member: LexSymbol) -> Option<TypeId> {
        if self
            .namespace_member_rejection_issue(namespace, member)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        match interface
            .exports
            .get(&Self::file_interface_export_key(interface, member)?)?
        {
            ImportedFileExport::Type(ty) => Some(ty.ty),
            ImportedFileExport::Struct(strukt) => Some(strukt.ty),
            ImportedFileExport::Function(..) => None,
        }
    }

    /// Ordered declaration parameter kinds for an imported namespace's type payload.
    ///
    /// Uses the interface's declaration metadata for `module.Type`; function exports return `None`.
    ///
    /// An empty list is a recorded nongeneric or artifact-degraded row, not proof of a fully known
    /// declaration. Consts use the shared type representation and return an empty list. `None` also
    /// covers visibility rejection, unknown namespaces/members, and missing struct metadata.
    #[must_use]
    pub fn namespace_file_decl_param_kinds(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<Vec<radix_syntax::GenericParamKind>> {
        if self
            .namespace_member_rejection_issue(namespace, member)
            .is_some()
        {
            return None;
        }
        let interface = self.file_interfaces.get(&namespace)?;
        match interface
            .exports
            .get(&Self::file_interface_export_key(interface, member)?)?
        {
            ImportedFileExport::Type(ty) => Some(ty.decl_param_kinds.clone()),
            ImportedFileExport::Struct(strukt) => self
                .generic_param_kinds(strukt.def_id)
                .map(ToOwned::to_owned),
            ImportedFileExport::Function(..) => None,
        }
    }

    /// Return the remapped value type for an imported file namespace CONST
    /// data member (`module.CONST` value reference). Only consts are
    /// first-class value references; type exports (aliases/structs/interfaces)
    /// and functions resolve to `None` so they keep their existing type-check
    /// failure modes.
    ///
    /// An unknown namespace/member or unaccepted source spelling also returns `None`. Does not
    /// perform import-tier rejection; accessibility must already have been checked by the caller.
    #[must_use]
    pub fn namespace_file_const(&self, namespace: LexSymbol, member: LexSymbol) -> Option<TypeId> {
        let interface = self.file_interfaces.get(&namespace)?;
        let member = Self::file_interface_export_key(interface, member)?;
        if !interface.const_members.contains(&member) {
            return None;
        }
        match interface.exports.get(&member)? {
            ImportedFileExport::Type(ty) => Some(ty.ty),
            ImportedFileExport::Struct(_) | ImportedFileExport::Function(..) => None,
        }
    }

    /// Folded compile-time value of a post-HIR canonical file-interface CONST
    /// member, when its exporter folded one. `None` for a const whose
    /// initializer did not fold, and for every non-const member.
    ///
    /// Does not apply visibility or availability policy; this retrieves already-installed folding
    /// metadata rather than evaluating source or rechecking access.
    #[must_use]
    pub fn namespace_file_const_value_canonical(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<&InterfaceConstValue> {
        let interface = self.file_interfaces.get(&namespace)?;
        let member = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        interface.const_values.get(&member)
    }

    /// Return qualified source spellings for every imported nominal export,
    /// keyed both by type id and by definition id, so HIR backends can print
    /// imported types in type positions and struct-literal expressions.
    ///
    /// Use the same interner as installation. Maps are built from surface-keyed exports without
    /// visibility filtering; const payloads and type aliases also enter the type map. Aliases
    /// sharing an identity overwrite one another in unspecified export traversal order.
    #[must_use]
    pub fn imported_spellings(&self, interner: &radix_lexer::Interner) -> ImportedSpellings {
        let mut by_type = FxHashMap::default();
        let mut by_def = FxHashMap::default();
        let mut by_def_pattern = FxHashMap::default();
        for (namespace, interface) in &self.file_interfaces {
            let namespace = interner.resolve(*namespace);
            for (member, export) in &interface.exports {
                let member = interner.resolve(*member);
                let spelling = format!("{namespace}.{member}");
                match export {
                    ImportedFileExport::Type(export) => {
                        by_type.insert(export.ty, spelling.clone());
                        if let Some(def_id) = export.def_id {
                            by_def.insert(def_id, spelling);
                        }
                        // Union/enum variants are first-class path values and
                        // pattern arms (`module.VARIANT`); give the emitter
                        // their qualified spelling so convert re-emits them
                        // instead of the `def_N` fallback. Two-part only:
                        // the three-part `module.Union.VARIANT` spelling is
                        // not accepted in expression/call position, so it
                        // cannot ride this shared map.
                        if let Some(enum_def) = export.def_id
                            && let Some(variants) = self.imported_enum_variants.get(&enum_def)
                        {
                            for variant in variants {
                                let variant_name = interner.resolve(variant.name);
                                by_def
                                    .insert(variant.def_id, format!("{namespace}.{variant_name}"));
                                by_def_pattern.insert(
                                    variant.def_id,
                                    format!("{namespace}.{member}.{variant_name}"),
                                );
                            }
                        }
                    }
                    ImportedFileExport::Struct(export) => {
                        by_type.insert(export.ty, spelling.clone());
                        by_def.insert(export.def_id, spelling);
                    }
                    ImportedFileExport::Function(..) => {}
                }
            }
        }
        ImportedSpellings {
            by_type,
            by_def,
            by_def_pattern,
        }
    }

    /// Return source spellings for compiler-generated backward companion
    /// functions registered during analysis (the `0x8000_0000` `DefId` family),
    /// keyed by definition id. The companion names are registered in the
    /// resolver before resolve but never appear as HIR definitions, so the
    /// emitter's DefId→name table cannot recover them; carrying the spelling
    /// here lets backends print companion call targets instead of the `def_N`
    /// fallback.
    ///
    /// Uses `DefId::is_companion` to filter symbol metadata; no callability or body check is made.
    /// The supplied interner must resolve this analysis's symbol names.
    #[must_use]
    pub fn generated_companion_spellings(
        &self,
        interner: &radix_lexer::Interner,
    ) -> FxHashMap<DefId, String> {
        let mut spellings = FxHashMap::default();
        for (def_id, symbol) in &self.symbols {
            if def_id.is_companion() {
                spellings.insert(*def_id, interner.resolve(symbol.name).to_owned());
            }
        }
        spellings
    }

    /// Return the name-only nominal type when installation left an unambiguous entry.
    ///
    /// `None` means absent or removed because distinct types shared the same kind/name. Consult
    /// `imported_nominal_type_is_ambiguous` to distinguish those cases, or prefer identity-based
    /// lookup when provider provenance is available.
    #[must_use]
    pub fn imported_nominal_type(
        &self,
        kind: InterfaceNominalKind,
        name: LexSymbol,
    ) -> Option<TypeId> {
        self.imported_nominal_types.get(&(kind, name)).copied()
    }

    /// Whether a nested nominal snapshot cannot be resolved by name alone.
    ///
    /// A true result records a short-name collision between distinct imported types. Identity-based
    /// queries can still succeed; absence from this set alone does not prove the nominal exists.
    #[must_use]
    pub fn imported_nominal_type_is_ambiguous(
        &self,
        kind: InterfaceNominalKind,
        name: LexSymbol,
    ) -> bool {
        self.ambiguous_imported_nominal_types
            .contains(&(kind, name))
    }

    /// Resolve an imported nominal through its canonical module-qualified key:
    /// same module identity + kind + name → the unified consumer `TypeId`.
    /// Distinct module identities stay distinct even when their short names
    /// coincide.
    ///
    /// `None` means no exact key was installed, including on snapshot-restored resolvers. An absent
    /// identity is a separate provenance-free key, never a wildcard for all modules.
    #[must_use]
    pub fn imported_nominal_type_by_identity(
        &self,
        kind: InterfaceNominalKind,
        identity: Option<&InterfaceLibraryIdentity>,
        name: LexSymbol,
    ) -> Option<TypeId> {
        self.canonical_imported_nominal_types
            .get(&ImportedNominalKey {
                kind,
                identity: identity.cloned(),
                name,
            })
            .copied()
    }

    /// Consumer `DefId` for a canonical nominal key (the unified import), so
    /// the merge-time remap can rewrite source nominal/variant definitions to
    /// the entry's identities.
    ///
    /// `None` means no exact key was installed. `identity == None` selects only the provenance-free
    /// key; it does not fall back from a known identity to a short-name match.
    #[must_use]
    pub fn imported_nominal_def_id(
        &self,
        kind: InterfaceNominalKind,
        identity: Option<&InterfaceLibraryIdentity>,
        name: LexSymbol,
    ) -> Option<DefId> {
        self.canonical_imported_nominal_defs
            .get(&ImportedNominalKey {
                kind,
                identity: identity.cloned(),
                name,
            })
            .copied()
    }

    /// Consumer `DefId` for a canonical nominal key resolved by name TEXT.
    ///
    /// The package-MIR method-call linker holds only an immutable interner
    /// when it maps a linked library's nominal to the caller's entry-side
    /// `DefId`, so this variant resolves the key's symbol through `interner`
    /// instead of requiring a fresh `intern`.
    ///
    /// Returns `None` for no exact kind/identity/name-text match. Use this analysis's interner;
    /// missing identity is not a wildcard. This scans keys rather than interning or mutating state.
    #[must_use]
    pub fn imported_nominal_def_id_by_name(
        &self,
        kind: InterfaceNominalKind,
        identity: Option<&InterfaceLibraryIdentity>,
        name: &str,
        interner: &radix_lexer::Interner,
    ) -> Option<DefId> {
        self.canonical_imported_nominal_defs
            .iter()
            .find_map(|(key, def_id)| {
                (key.kind == kind
                    && key.identity.as_ref() == identity
                    && interner.resolve(key.name) == name)
                    .then_some(*def_id)
            })
    }

    /// Whether this analysis has installed any canonical nominal under
    /// `identity` — i.e. the consumer imported (at least one nominal of) the
    /// home module. The package-MIR merge uses this to distinguish a module
    /// the consumer genuinely does not know (source-local defs legitimately
    /// stay) from a known module whose specific export is missing (fail-closed
    /// unknown-identity error).
    #[must_use]
    pub fn canonical_identity_known(&self, identity: &InterfaceLibraryIdentity) -> bool {
        self.canonical_imported_nominal_types
            .keys()
            .any(|key| key.identity.as_ref() == Some(identity))
    }

    /// Require both a nominal type and definition entry before reusing an imported shell.
    fn canonical_nominal_for(
        &self,
        kind: Option<InterfaceNominalKind>,
        identity: Option<&InterfaceLibraryIdentity>,
        name: LexSymbol,
    ) -> Option<(TypeId, DefId)> {
        let kind = kind?;
        let key = ImportedNominalKey {
            kind,
            identity: identity.cloned(),
            name,
        };
        let ty = self.canonical_imported_nominal_types.get(&key).copied()?;
        let def_id = self.canonical_imported_nominal_defs.get(&key).copied()?;
        Some((ty, def_id))
    }

    /// Find a recorded namespace identity for an imported nominal definition.
    ///
    /// Interface snapshot construction uses this to attach module provenance to nested nominals.
    ///
    /// Searches installed namespace exports and returns the first matching namespace's recorded
    /// identity, not a reconstruction from the nominal's canonical key. `None` covers unexported or
    /// provenance-free definitions. For facade re-exports this can be the facade's module identity.
    #[must_use]
    pub fn nominal_module_identity(&self, def_id: DefId) -> Option<InterfaceLibraryIdentity> {
        self.file_interfaces.values().find_map(|interface| {
            interface
                .exports
                .values()
                .any(|export| export_contains_def_id(export, def_id))
                .then(|| interface.identity.clone())
                .flatten()
        })
    }

    /// Maintain ownership, canonical lookup, and legacy short-name ambiguity together. Once the
    /// legacy key is marked ambiguous, later registrations cannot silently restore a name-only
    /// winner.
    fn register_imported_nominal_type(
        &mut self,
        kind: InterfaceNominalKind,
        identity: Option<&InterfaceLibraryIdentity>,
        name: LexSymbol,
        ty: TypeId,
        def_id: DefId,
    ) {
        self.note_imported_type_def(def_id);
        // Legacy name-keyed table (snapshot-serialized resolution surface).
        // Preserves the historical collision guard: same short name from two
        // different modules marks the name-keyed entry ambiguous.
        let key = (kind, name);
        if !self.ambiguous_imported_nominal_types.contains(&key) {
            if self
                .imported_nominal_types
                .get(&key)
                .is_some_and(|existing| *existing != ty)
            {
                self.imported_nominal_types.remove(&key);
                self.ambiguous_imported_nominal_types.insert(key);
            } else {
                self.imported_nominal_types.insert(key, ty);
            }
        }
        // Canonical module-qualified table (runtime-only unification surface):
        // independent of the name-keyed ambiguity — different module
        // identities are distinct keys, so `util.Foo` and `other.Foo` both
        // register canonically while the legacy name key stays ambiguous.
        let canonical_key = ImportedNominalKey {
            kind,
            identity: identity.cloned(),
            name,
        };
        self.canonical_imported_nominal_types
            .insert(canonical_key.clone(), ty);
        self.canonical_imported_nominal_defs
            .insert(canonical_key, def_id);
    }

    /// Iterate installed structs marked for JSON construction in their portable interface.
    ///
    /// Order is unspecified and aliases may yield the same definition more than once.
    pub fn imported_json_structs(&self) -> impl Iterator<Item = DefId> + '_ {
        self.file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) if strukt.is_json => Some(strukt.def_id),
                _ => None,
            })
    }

    /// The declared `implet` contracts of every imported struct that names
    /// any, keyed by the struct's consumer-local identity.
    ///
    /// Clones only successfully remapped contracts and omits structs with empty lists. Outer order
    /// is unspecified and alias exports can repeat the same consumer definition.
    #[must_use]
    pub fn imported_struct_contracts(&self) -> Vec<(DefId, Vec<radix_types::ContractRef>)> {
        self.file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) if !strukt.implements.is_empty() => {
                    Some((strukt.def_id, strukt.implements.clone()))
                }
                _ => None,
            })
            .collect()
    }

    /// Flatten one imported struct export into the entry shape shared by the
    /// `imported_file_structs*` readers.
    fn imported_struct_entry(strukt: &ImportedFileStruct) -> ImportedFileStructEntry {
        (
            strukt.def_id,
            strukt.fields.clone(),
            strukt.methods.clone(),
            strukt.type_params.clone(),
        )
    }

    /// Clone every installed struct's consumer-local field, method, and parameter metadata.
    ///
    /// Only successfully remapped members appear. Export aliases can repeat a definition; outer
    /// order is unspecified, but each member/parameter vector retains declaration order.
    #[must_use]
    pub fn imported_file_structs(&self) -> Vec<ImportedFileStructEntry> {
        self.file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) => Some(Self::imported_struct_entry(strukt)),
                ImportedFileExport::Function(..) | ImportedFileExport::Type(_) => None,
            })
            .collect()
    }

    /// Imported callback definitions and their file-namespace route.
    ///
    /// Each callback `DefId` is local to this resolver. The tuple keeps the
    /// owner nominal and imported module binding beside the exact exported
    /// method name so consumers can route the identity without borrowing a
    /// producer arena or guessing from a fallback spelling.
    ///
    /// Each tuple is `(callback_def, owner_def, namespace, owner_surface, canonical_method)`.
    /// Only struct methods are enumerated, not interface methods. Order is unspecified and aliases
    /// may repeat callback identities.
    #[must_use]
    pub fn imported_file_method_identities(
        &self,
    ) -> Vec<(DefId, DefId, LexSymbol, LexSymbol, LexSymbol)> {
        self.file_interfaces
            .iter()
            .flat_map(|(namespace, interface)| {
                interface
                    .exports
                    .iter()
                    .flat_map(move |(owner_name, export)| {
                        let ImportedFileExport::Struct(strukt) = export else {
                            return Vec::new();
                        };
                        strukt
                            .methods
                            .iter()
                            .map(|method| {
                                (
                                    method.def_id,
                                    strukt.def_id,
                                    *namespace,
                                    *owner_name,
                                    method.name,
                                )
                            })
                            .collect::<Vec<_>>()
                    })
            })
            .collect()
    }

    /// Export name of each imported `genus` and `discretio` (the display
    /// name `print` renders as a construction literal).
    ///
    /// Includes interface nominals as well as structs/enums when their type payload has a
    /// definition. Names are installed consumer surface keys; order is unspecified and aliases are
    /// retained.
    #[must_use]
    pub fn imported_file_nominal_names(&self) -> Vec<(DefId, LexSymbol)> {
        self.file_interfaces
            .values()
            .flat_map(|interface| interface.exports.iter())
            .filter_map(|(name, export)| match export {
                ImportedFileExport::Struct(strukt) => Some((strukt.def_id, *name)),
                ImportedFileExport::Type(ty) => ty.def_id.map(|def_id| (def_id, *name)),
                ImportedFileExport::Function(..) => None,
            })
            .collect()
    }

    /// Imported `genus` declarations reached through a cross-package
    /// namespace binding: their `@ interna` members are inaccessible across
    /// that package boundary.
    ///
    /// Missing seam flags count as cross-package. The result is not deduplicated or sorted; a
    /// struct reached through both package relationships can appear here via its cross-package
    /// binding.
    #[must_use]
    pub fn imported_cross_package_structs(&self) -> Vec<DefId> {
        self.file_interfaces
            .iter()
            .filter(|(namespace, _)| !self.namespace_same_package(**namespace))
            .flat_map(|(_, interface)| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) => Some(strukt.def_id),
                ImportedFileExport::Function(..) | ImportedFileExport::Type(_) => None,
            })
            .collect()
    }

    /// Imported `genus` declarations defined in another module: their
    /// `@ privata` members are inaccessible across that file boundary.
    ///
    /// A co-located `+++ faber test` section imports its own program section
    /// under `self_test_import`; structs from that interface belong to the same
    /// defining module and are excluded here so co-located tests keep module
    /// access to `@ privata` members. Every other imported interface (same-package
    /// siblings, transitive imports, and libraries) is external to this module.
    #[must_use]
    pub fn imported_other_module_structs(&self) -> Vec<DefId> {
        let self_structs: FxHashSet<DefId> = self
            .self_test_import
            .and_then(|namespace| self.file_interfaces.get(&namespace))
            .into_iter()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) => Some(strukt.def_id),
                ImportedFileExport::Function(..) | ImportedFileExport::Type(_) => None,
            })
            .collect();
        self.file_interfaces
            .iter()
            .filter(|(namespace, _)| self.self_test_import != Some(**namespace))
            .flat_map(|(_, interface)| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) if !self_structs.contains(&strukt.def_id) => {
                    Some(strukt.def_id)
                }
                _ => None,
            })
            .collect()
    }

    /// Clone struct metadata for one installed namespace, or return an empty list if absent.
    ///
    /// Like `imported_file_structs`, this enumerates export keys rather than deduplicating
    /// identities; member order is retained, while export order is unspecified.
    #[must_use]
    pub fn imported_file_structs_for_namespace(
        &self,
        namespace: LexSymbol,
    ) -> Vec<ImportedFileStructEntry> {
        self.file_interfaces
            .get(&namespace)
            .into_iter()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) => Some(Self::imported_struct_entry(strukt)),
                ImportedFileExport::Function(..) | ImportedFileExport::Type(_) => None,
            })
            .collect()
    }

    /// Declaration parameter names of an imported implendum.
    ///
    /// Names retain declaration order. `None` means no imported contract row was recorded, whereas
    /// an empty slice is a recorded zero-parameter contract.
    #[must_use]
    pub fn imported_contract_type_params(&self, def_id: DefId) -> Option<&[LexSymbol]> {
        self.imported_contract_type_params
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Declaration parameter names of an imported generic enum.
    ///
    /// Names retain declaration order. `None` also occurs for nongeneric imported enums because
    /// live installation records this table only for parameterized enum declarations.
    #[must_use]
    pub fn imported_enum_type_params(&self, enum_def: DefId) -> Option<&[LexSymbol]> {
        self.imported_enum_type_params
            .get(&enum_def)
            .map(Vec::as_slice)
    }

    /// `@ radix contract` role of an imported implendum.
    ///
    /// `None` means no role was recorded, including for non-contract or snapshot-restored
    /// definitions. The string is stored exporter metadata, not a role validated by this query.
    #[must_use]
    pub fn imported_contract_role(&self, def_id: DefId) -> Option<&str> {
        self.imported_contract_roles
            .get(&def_id)
            .map(String::as_str)
    }

    /// Clone callable-member lists of imported type exports that have a nominal definition.
    ///
    /// Returns only nonempty lists, in unspecified export order. Struct methods are provided by
    /// `imported_file_structs` instead; aliases and consts without nominal definitions are omitted.
    #[must_use]
    pub fn imported_comparable_nominals(&self) -> &FxHashMap<DefId, Vec<bool>> {
        &self.imported_comparable_nominals
    }

    #[must_use]
    pub fn namespace_file_function_comparable_canonical(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&[bool]> {
        let interface = self.file_interfaces.get(&namespace)?;
        interface
            .comparable_functions
            .get(&member)
            .or_else(|| {
                interface
                    .canonical_exports
                    .get(&member)
                    .and_then(|primary| interface.comparable_functions.get(primary))
            })
            .map(Vec::as_slice)
    }

    #[must_use]
    pub fn namespace_file_function_param_names_canonical(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&[LexSymbol]> {
        let interface = self.file_interfaces.get(&namespace)?;
        interface
            .function_param_names
            .get(&member)
            .or_else(|| {
                interface
                    .canonical_exports
                    .get(&member)
                    .and_then(|primary| interface.function_param_names.get(primary))
            })
            .map(Vec::as_slice)
    }

    #[must_use]
    pub fn namespace_file_function_unbound_size_params(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&[(usize, LexSymbol, bool)]> {
        let interface = self.file_interfaces.get(&namespace)?;
        interface
            .unbound_size_params
            .get(&member)
            .or_else(|| {
                interface
                    .canonical_exports
                    .get(&member)
                    .and_then(|primary| interface.unbound_size_params.get(primary))
            })
            .map(Vec::as_slice)
    }

    #[must_use]
    pub fn imported_file_interfaces(&self) -> Vec<(DefId, Vec<ImportedFileInterfaceMethod>)> {
        self.file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Type(ty) => Some((ty.def_id?, ty.methods.clone())),
                ImportedFileExport::Function(..) | ImportedFileExport::Struct(_) => None,
            })
            .filter(|(_, methods)| !methods.is_empty())
            .collect()
    }
}
