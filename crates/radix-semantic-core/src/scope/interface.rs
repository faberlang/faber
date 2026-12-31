use super::*;

/// Shared inputs for installing one namespace's portable file interface.
struct InterfaceInstallContext<'a> {
    namespace_name: &'a str,
    interface: &'a FileInterface,
    interner: &'a mut radix_lexer::Interner,
    types: &'a mut TypeTable,
    locale_pack: Option<&'a LocalePack>,
}

/// Locale-projected metadata for a top-level export that passed admission.
struct ProjectedTopLevelMember {
    export_identity: Option<InterfaceLibraryIdentity>,
    member_kind: InterfaceMemberKind,
    projected_members: Vec<String>,
    deprecated_members: Vec<DeprecatedSurfaceInfo>,
}

/// Imported `field_walk_template` status for one exported function.
enum PreparedFieldWalkTemplate {
    /// Not flagged `field_walk_template`.
    Absent,
    /// Flagged `field_walk_template`, without a transported/remapped portable HIR body.
    Opaque,
    /// Flagged `field_walk_template` with its consumer-local HIR body.
    Imported(ImportedFieldWalkTemplate),
}

impl PreparedFieldWalkTemplate {
    fn into_map_entry(&self) -> Option<Option<ImportedFieldWalkTemplate>> {
        match self {
            Self::Absent => None,
            Self::Opaque => Some(None),
            Self::Imported(template) => Some(Some(template.clone())),
        }
    }
}

/// Precomputed consumer-side function payload inserted under each projected surface.
struct PreparedFunctionPayload {
    exported: ImportedFileExport,
    policy: Option<(DefId, Vec<TensorEdgePolicyRequirement>)>,
    param_names: Option<Vec<LexSymbol>>,
    unbound_size_params: Option<Vec<(usize, LexSymbol, bool)>>,
    word_policy_params: Option<Vec<(usize, LexSymbol, radix_hir::WordPolicySlot)>>,
    field_walk_template: PreparedFieldWalkTemplate,
}

/// Check top-level locale admission and project consumer spellings for one export.
///
/// Returns `Err(skipped)` when a strict locale pack omits the member so phase 1 can record it
/// once while later phases silently skip omitted members.
fn project_top_level_member(
    namespace_name: &str,
    interface_identity: Option<&InterfaceLibraryIdentity>,
    member: &str,
    member_kind: InterfaceMemberKind,
    locale_pack: Option<&LocalePack>,
) -> Result<ProjectedTopLevelMember, Box<FileInterfaceSkippedExport>> {
    let (export_identity, canonical_member) = reexport_context(interface_identity, member);
    if !install_localized_member(
        locale_pack,
        export_identity.as_ref(),
        None,
        Some(member_kind),
        &canonical_member,
    ) {
        return Err(Box::new(FileInterfaceSkippedExport::new(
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
        )));
    }
    let mut projected_members = projected_member_names(
        locale_pack,
        export_identity.as_ref(),
        None,
        member_kind,
        &canonical_member,
    );
    let deprecated_members: Vec<DeprecatedSurfaceInfo> = locale_pack
        .zip(export_identity.as_ref())
        .map(|(pack, identity)| {
            pack.deprecated_library_member_surfaces(identity, None, member_kind, &canonical_member)
                .into_iter()
                .map(|matched| DeprecatedSurfaceInfo {
                    alias: matched.alias.to_owned(),
                    replacement: matched.replacement.to_owned(),
                    retired: matched.retired,
                })
                .collect()
        })
        .unwrap_or_default();
    let prefix = member.rsplit_once('.').map(|(prefix, _)| prefix);
    let deprecated_members: Vec<_> = deprecated_members
        .into_iter()
        .map(|mut dep| {
            if let Some(prefix) = prefix {
                dep.alias = format!("{prefix}.{}", dep.alias);
                dep.replacement = format!("{prefix}.{}", dep.replacement);
            }
            dep
        })
        .collect();
    if let Some(prefix) = prefix {
        for surface in &mut projected_members {
            *surface = format!("{prefix}.{surface}");
        }
    }
    for dep in &deprecated_members {
        if !projected_members
            .iter()
            .any(|surface| surface == &dep.alias)
        {
            projected_members.push(dep.alias.clone());
        }
    }
    Ok(ProjectedTopLevelMember {
        export_identity,
        member_kind,
        projected_members,
        deprecated_members,
    })
}

/// Reject mapping cycles within one portable file interface before installing metadata.
#[doc(hidden)]
pub fn portable_mapping_has_cycle(iface: &FileInterface, name: &str) -> bool {
    use crate::file_interface::InterfaceSpaceRef;
    fn visit_ref(
        iface: &FileInterface,
        value: &InterfaceSpaceRef,
        active: &mut FxHashSet<String>,
        depth: usize,
        budget: &mut usize,
    ) -> bool {
        if depth >= 128 || *budget == 0 {
            return true;
        }
        *budget -= 1;
        match value {
            InterfaceSpaceRef::Named(nominal) => {
                if nominal.identity.is_some() && nominal.identity != iface.identity {
                    return false;
                }
                visit(iface, &nominal.name, active, depth + 1, budget)
            }
            InterfaceSpaceRef::Param { .. } | InterfaceSpaceRef::BinderVar { .. } => false,
            InterfaceSpaceRef::Specialize { base, .. } | InterfaceSpaceRef::Refine { base, .. } => {
                visit_ref(iface, base, active, depth + 1, budget)
            }
            InterfaceSpaceRef::Binder { domain, body, .. }
            | InterfaceSpaceRef::Mapping {
                domain,
                codomain: body,
            }
            | InterfaceSpaceRef::Binary {
                left: domain,
                right: body,
                ..
            }
            | InterfaceSpaceRef::Relation {
                left: domain,
                right: body,
            } => {
                visit_ref(iface, domain, active, depth + 1, budget)
                    || visit_ref(iface, body, active, depth + 1, budget)
            }
        }
    }
    fn visit(
        iface: &FileInterface,
        name: &str,
        active: &mut FxHashSet<String>,
        depth: usize,
        budget: &mut usize,
    ) -> bool {
        if depth >= 128 || *budget == 0 {
            return true;
        }
        *budget -= 1;
        let Some(space) = iface
            .exports
            .values()
            .find_map(|export| match &export.kind {
                FileExportKind::Space(space) if space.name == name => Some(space),
                _ => None,
            })
        else {
            return false;
        };
        if !active.insert(name.to_owned()) {
            return true;
        }
        let cycle = space
            .relation
            .as_ref()
            .is_some_and(|relation| visit_ref(iface, relation, active, depth + 1, budget))
            || space.mapping.as_ref().is_some_and(|mapping| {
                if let Some(alias) = &mapping.alias {
                    visit_ref(iface, alias, active, depth + 1, budget)
                } else {
                    visit_ref(iface, &mapping.domain, active, depth + 1, budget)
                        || visit_ref(iface, &mapping.codomain, active, depth + 1, budget)
                }
            });
        active.remove(name);
        cycle
    }
    visit(iface, name, &mut FxHashSet::default(), 0, &mut 4096)
}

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
        self.namespaces.exports.clear();
        for (namespace, members) in exports {
            let namespace = interner.intern(namespace);
            let members = members
                .iter()
                .map(|(member, tier)| (interner.intern(member), *tier))
                .collect();
            self.namespaces.exports.insert(namespace, members);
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
        self.namespaces.seams.clear();
        for (namespace, same_package) in seams {
            self.namespaces
                .seams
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
        self.namespaces.declarations.clear();
        for (namespace, members) in declarations {
            let namespace = interner.intern(namespace);
            let members = members
                .iter()
                .map(|(member, tier)| (interner.intern(member), *tier))
                .collect();
            self.namespaces.declarations.insert(namespace, members);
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

        use crate::deprecated_io::{CONSOLE, CONSOLE_NAMESPACE};
        // A selective `import from "norma:console" let { … }` uses the specifier
        // as its authored interface key too. Keep that surface projected when
        // present, and give synthesis a separate canonical-only namespace.
        let authored_console = interner
            .lookup(CONSOLE)
            .is_some_and(|key| self.namespaces.exports.contains_key(&key));
        let snapshots: Vec<_> = interfaces
            .iter()
            .flat_map(|(name, interface)| {
                if name == CONSOLE {
                    [
                        authored_console.then_some((name.as_str(), interface)),
                        Some((CONSOLE_NAMESPACE, interface)),
                    ]
                } else {
                    [Some((name.as_str(), interface)), None]
                }
            })
            .flatten()
            .collect();
        let reader_for = |namespace: &str| {
            if namespace == CONSOLE_NAMESPACE
                || namespace
                    .strip_prefix(CONSOLE)
                    .is_some_and(|tail| tail.starts_with('/'))
            {
                None
            } else {
                locale_pack
            }
        };
        // Phase 1: install every nominal shell before remapping any payload.
        // A public file interface may name a nominal exported by another
        // namespace that sorts later in `interfaces` (e.g. scene -> triga).
        // Keeping this phase global prevents BTreeMap order from hollowing
        // otherwise valid struct fields and callable signatures.
        //
        // Local identity-less aliases of the exact same resolved file (e.g.
        // `import from "./schema" let schema` alongside `import from "./schema" let { Item }`)
        // share one `source_alias_key` and unify their nominal shells here so
        // sibling signatures do not fail with false `NominalTypeAmbiguous` skips.
        let mut local_source_nominals: FxHashMap<
            (&std::path::Path, InterfaceNominalKind, LexSymbol),
            (TypeId, DefId),
        > = FxHashMap::default();
        for &(namespace_name, interface) in &snapshots {
            let mut ctx = InterfaceInstallContext {
                namespace_name,
                interface,
                interner,
                types,
                locale_pack: reader_for(namespace_name),
            };
            let (namespace, imported) = self.install_namespace_nominal_shells(
                &mut ctx,
                interface.source_alias_key.as_deref(),
                &mut local_source_nominals,
                &mut skipped,
            );
            imported_interfaces.insert(namespace, imported);
        }

        // Phase 2: remap aliases/constants and fill nominal members now that every nominal
        // shell exists across all namespaces.
        for &(namespace_name, interface) in &snapshots {
            let namespace = interner.intern(namespace_name);
            let Some(imported) = imported_interfaces.get_mut(&namespace) else {
                continue;
            };
            // Locale projection governs cross-package surfaces. Same-package
            // imports still need nested fields and methods to typecheck the
            // provider's own sibling modules, even when those internals have
            // no public pack row.
            let same_package = self.namespace_same_package(namespace);
            let mut ctx = InterfaceInstallContext {
                namespace_name,
                interface,
                interner,
                types,
                locale_pack: reader_for(namespace_name),
            };
            self.install_namespace_type_aliases_and_consts(&mut ctx, imported, &mut skipped);
            self.install_namespace_nominal_members(&mut ctx, imported, same_package, &mut skipped);
        }

        // Phase 2c: re-validate installed space domain predicates once every namespace's
        // nested domains are registered so forward cross-namespace order cannot mask a
        // dangling projection step.
        self.revalidate_installed_space_domains(
            &snapshots,
            &imported_interfaces,
            types,
            interner,
            &reader_for,
            &mut skipped,
        );

        // Phase 3: install functions now that every nominal member and space domain is ready.
        for &(namespace_name, interface) in &snapshots {
            let namespace = interner.intern(namespace_name);
            let Some(imported) = imported_interfaces.get_mut(&namespace) else {
                continue;
            };
            let mut ctx = InterfaceInstallContext {
                namespace_name,
                interface,
                interner,
                types,
                locale_pack: reader_for(namespace_name),
            };
            self.install_namespace_functions(&mut ctx, imported, &mut skipped);
        }

        self.imported_interfaces.file_interfaces = imported_interfaces;
        self.import_ad_routes(interfaces, interner, types);
        Ok(skipped)
    }

    /// Phase 1 per namespace: record canonical export projections and install nominal shells.
    fn install_namespace_nominal_shells<'p>(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        source_alias_key: Option<&'p std::path::Path>,
        local_source_nominals: &mut FxHashMap<
            (&'p std::path::Path, InterfaceNominalKind, LexSymbol),
            (TypeId, DefId),
        >,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) -> (LexSymbol, ImportedFileInterface) {
        let namespace = ctx.interner.intern(ctx.namespace_name);
        let mut exports = FxHashMap::default();
        let mut deprecated_exports = FxHashMap::default();
        let mut canonical_exports = FxHashMap::default();
        let identity = ctx.interface.identity.clone();
        let strict_members = strict_library_members(ctx.locale_pack, identity.as_ref());

        for (member, export) in &ctx.interface.exports {
            let projected = match project_top_level_member(
                ctx.namespace_name,
                identity.as_ref(),
                member,
                exported_member_kind(&export.kind),
                ctx.locale_pack,
            ) {
                Ok(projected) => projected,
                Err(omitted) => {
                    skipped.push(*omitted);
                    continue;
                }
            };
            let primary_member = projected
                .projected_members
                .first()
                .map_or(member.as_str(), String::as_str);
            let primary_sym = ctx.interner.intern(primary_member);
            if primary_sym != ctx.interner.intern(member) {
                canonical_exports.insert(ctx.interner.intern(member), primary_sym);
            }
            let Some(imported) = self.install_nominal_export_shell(
                &export.kind,
                projected.export_identity.as_ref(),
                source_alias_key,
                local_source_nominals,
                ctx.types,
                ctx.interner,
            ) else {
                continue;
            };
            if let Some(flags) = ctx.interface.comparable_type_params.get(member) {
                self.record_imported_comparable_nominal(&imported, flags);
            }
            for projected_member in projected.projected_members {
                exports.insert(ctx.interner.intern(&projected_member), imported.clone());
            }
            for dep in projected.deprecated_members {
                let alias_sym = ctx.interner.intern(&dep.alias);
                let canonical_sym = ctx.interner.intern(member);
                deprecated_exports.insert(alias_sym, (canonical_sym, dep));
            }
        }

        let mut interface =
            ImportedFileInterface::new(exports, canonical_exports, strict_members, identity);
        interface.deprecated_exports = deprecated_exports;
        interface.module_deprecation = ctx.interface.module_deprecation.clone();
        for (member, dep) in &ctx.interface.deprecated {
            let sym = ctx.interner.intern(member);
            interface.api_deprecated_exports.insert(sym, dep.clone());
            if let Some(&projected) = interface.canonical_exports.get(&sym) {
                interface
                    .api_deprecated_exports
                    .insert(projected, dep.clone());
            }
        }
        for ((owner, member), dep) in &ctx.interface.deprecated_members {
            let owner_sym = ctx.interner.intern(owner);
            let member_sym = ctx.interner.intern(member);
            interface
                .api_deprecated_members
                .insert((owner_sym, member_sym), dep.clone());
        }
        (namespace, interface)
    }

    /// Install a phase-1 shell for nominal exports (`struct`, `enum`, `interface`).
    fn install_nominal_export_shell<'a>(
        &mut self,
        kind: &FileExportKind,
        export_identity: Option<&InterfaceLibraryIdentity>,
        source_alias_key: Option<&'a std::path::Path>,
        local_source_nominals: &mut FxHashMap<
            (&'a std::path::Path, InterfaceNominalKind, LexSymbol),
            (TypeId, DefId),
        >,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) -> Option<ImportedFileExport> {
        let local_key = export_identity
            .is_none()
            .then_some(source_alias_key)
            .flatten();
        match kind {
            FileExportKind::Struct(strukt) => {
                let name = interner.intern(&strukt.name);
                if let Some(path) = local_key
                    && let Some(&(existing_ty, existing_def)) =
                        local_source_nominals.get(&(path, InterfaceNominalKind::Struct, name))
                {
                    let type_params = strukt
                        .params
                        .iter()
                        .map(|param| interner.intern(&param.name))
                        .collect();
                    return Some(ImportedFileExport::Struct(ImportedFileStruct {
                        is_json: strukt.is_json,
                        implements: Vec::new(),
                        def_id: existing_def,
                        ty: existing_ty,
                        fields: Vec::new(),
                        methods: Vec::new(),
                        type_params,
                    }));
                }
                let imported =
                    self.import_struct_file_export_shell(strukt, types, interner, export_identity);
                if let Some(path) = local_key
                    && let ImportedFileExport::Struct(ref s) = imported
                {
                    local_source_nominals
                        .insert((path, InterfaceNominalKind::Struct, name), (s.ty, s.def_id));
                }
                Some(imported)
            }
            FileExportKind::Enum(nominal) => {
                let name = interner.intern(&nominal.name);
                if let Some(path) = local_key
                    && let Some(&(existing_ty, existing_def)) =
                        local_source_nominals.get(&(path, InterfaceNominalKind::Enum, name))
                {
                    return Some(ImportedFileExport::Type(ImportedFileType {
                        ty: existing_ty,
                        def_id: Some(existing_def),
                        methods: Vec::new(),
                        decl_param_kinds: InterfaceGenericParam::kinds(&nominal.params),
                    }));
                }
                let imported =
                    self.import_enum_file_export(name, types, nominal, interner, export_identity);
                if let Some(path) = local_key
                    && let ImportedFileExport::Type(ImportedFileType {
                        ty,
                        def_id: Some(def_id),
                        ..
                    }) = &imported
                {
                    local_source_nominals
                        .insert((path, InterfaceNominalKind::Enum, name), (*ty, *def_id));
                }
                Some(imported)
            }
            FileExportKind::Interface(nominal) => {
                let name = interner.intern(&nominal.name);
                if let Some(path) = local_key
                    && let Some(&(existing_ty, existing_def)) =
                        local_source_nominals.get(&(path, InterfaceNominalKind::Interface, name))
                {
                    return Some(ImportedFileExport::Type(ImportedFileType {
                        ty: existing_ty,
                        def_id: Some(existing_def),
                        methods: Vec::new(),
                        decl_param_kinds: InterfaceGenericParam::kinds(&nominal.params),
                    }));
                }
                let imported = self.install_interface_file_export_shell(
                    nominal,
                    types,
                    interner,
                    export_identity,
                );
                if let Some(path) = local_key
                    && let ImportedFileExport::Type(ImportedFileType {
                        ty,
                        def_id: Some(def_id),
                        ..
                    }) = &imported
                {
                    local_source_nominals.insert(
                        (path, InterfaceNominalKind::Interface, name),
                        (*ty, *def_id),
                    );
                }
                Some(imported)
            }
            FileExportKind::Space(space) => {
                let name = interner.intern(&space.name);
                if let Some(path) = local_key
                    && let Some(&(existing_ty, existing_def)) =
                        local_source_nominals.get(&(path, InterfaceNominalKind::Space, name))
                {
                    return Some(ImportedFileExport::Type(ImportedFileType {
                        ty: existing_ty,
                        def_id: Some(existing_def),
                        methods: Vec::new(),
                        decl_param_kinds: InterfaceGenericParam::kinds(&space.params),
                    }));
                }
                let imported =
                    self.install_space_file_export_shell(space, types, interner, export_identity);
                if let Some(path) = local_key
                    && let ImportedFileExport::Type(ImportedFileType {
                        ty,
                        def_id: Some(def_id),
                        ..
                    }) = &imported
                {
                    local_source_nominals
                        .insert((path, InterfaceNominalKind::Space, name), (*ty, *def_id));
                }
                Some(imported)
            }
            FileExportKind::TypeAlias(_)
            | FileExportKind::Const(..)
            | FileExportKind::Function(_) => None,
        }
    }

    /// Install an imported `spatium` shell and register its axes and methods under the canonical `DefId`.
    fn install_space_file_export_shell(
        &mut self,
        space: &crate::file_interface::InterfaceSpaceExport,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
        export_identity: Option<&InterfaceLibraryIdentity>,
    ) -> ImportedFileExport {
        let imported = self.import_nominal_file_export(
            interner.intern(&space.name),
            SymbolKind::Space,
            types,
            Type::Space,
            Vec::new(),
            export_identity,
            InterfaceGenericParam::kinds(&space.params),
        );
        if let ImportedFileExport::Type(ImportedFileType {
            def_id: Some(def_id),
            ..
        }) = &imported
            && !self.declarations.spaces.contains_key(def_id)
        {
            self.ensure_space_metadata(*def_id);
            if !space.witness_kinds.is_empty()
                && crate::file_interface::validate_space_export_witnesses(
                    &space.params,
                    &space.witness_kinds,
                )
                .is_ok()
            {
                self.register_space_witness_kinds(*def_id, space.witness_kinds.clone());
            }
            if space.is_derived {
                self.register_space_derived(*def_id, Vec::new());
            }
            for axis in &space.axes {
                let axis_name = interner.intern(&axis.name);
                self.define_space_axis(*def_id, axis_name, Span::default());
            }
            for method in &space.methods {
                let method_name = interner.intern(&method.name);
                self.define_space_method(*def_id, method_name, Span::default());
            }
        }
        imported
    }

    /// Install an imported `implendum` shell and record its parameter names and contract role.
    fn install_interface_file_export_shell(
        &mut self,
        nominal: &InterfaceNominalExport,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
        export_identity: Option<&InterfaceLibraryIdentity>,
    ) -> ImportedFileExport {
        let imported = self.import_nominal_file_export(
            interner.intern(&nominal.name),
            SymbolKind::Interface,
            types,
            Type::Interface,
            Vec::new(),
            export_identity,
            InterfaceGenericParam::kinds(&nominal.params),
        );
        // Contract arity and argument substitution need the imported implendum's parameter names.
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
            self.imported_interfaces
                .contract_type_params
                .insert(*def_id, params);
            if let Some(role) = &nominal.radix_contract {
                self.imported_interfaces
                    .contract_roles
                    .insert(*def_id, role.clone());
            }
        }
        imported
    }

    /// Record precomputed `comparable` typus-parameter flags for an installed nominal shell.
    fn record_imported_comparable_nominal(
        &mut self,
        imported: &ImportedFileExport,
        flags: &[bool],
    ) {
        match imported {
            ImportedFileExport::Struct(strukt) => {
                self.imported_interfaces
                    .comparable_nominals
                    .insert(strukt.def_id, flags.to_vec());
            }
            ImportedFileExport::Type(ImportedFileType {
                def_id: Some(def_id),
                ..
            }) => {
                self.imported_interfaces
                    .comparable_nominals
                    .insert(*def_id, flags.to_vec());
            }
            ImportedFileExport::Type(_) | ImportedFileExport::Function(..) => {}
        }
    }

    /// Phase 2a per namespace: remap type aliases and constant exports.
    fn install_namespace_type_aliases_and_consts(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        imported: &mut ImportedFileInterface,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) {
        for (member, export) in &ctx.interface.exports {
            let Ok(projected) = project_top_level_member(
                ctx.namespace_name,
                imported.identity.as_ref(),
                member,
                exported_member_kind(&export.kind),
                ctx.locale_pack,
            ) else {
                continue;
            };
            // Const data members and type aliases both remap to an `ImportedFileExport::Type`;
            // record const members separately so value references stay distinct from type exports.
            let is_const = matches!(&export.kind, FileExportKind::Const(..));
            let (snapshot, decl_param_kinds) = match &export.kind {
                FileExportKind::TypeAlias(alias) => (
                    &alias.body,
                    crate::file_interface::InterfaceGenericParam::kinds(&alias.params),
                ),
                FileExportKind::Const(snapshot, _) => (snapshot, Vec::new()),
                _ => continue,
            };
            let ty = match crate::file_interface::import_interface_type_with_identity(
                snapshot,
                ctx.types,
                ctx.interner,
                self,
                imported.identity.as_ref(),
            ) {
                Ok(ty) => ty,
                Err(err) => {
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        ctx.namespace_name,
                        projected.export_identity.as_ref(),
                        None,
                        projected.member_kind,
                        member,
                        projected.projected_members,
                        &err,
                    ));
                    continue;
                }
            };
            // A heap alias needs its binder names, not only the parameter sorts:
            // its element and capacity may refer to any corresponding declaration slot.
            let (ty, def_id) = match &export.kind {
                FileExportKind::TypeAlias(alias)
                    if !alias.params.is_empty()
                        && matches!(ctx.types.get(ty), Type::Heap { .. }) =>
                {
                    let id = self.fresh_def_id();
                    self.register_imported_generic_param_descriptors(
                        id,
                        &alias.params,
                        imported.identity.as_ref(),
                        ctx.types,
                        ctx.interner,
                    );
                    let alias_ty = ctx.types.intern(Type::Alias(id, ty));
                    self.symbols.insert(
                        id,
                        Symbol {
                            def_id: id,
                            name: ctx.interner.intern(member),
                            kind: SymbolKind::TypeAlias,
                            ty: Some(ty),
                            mutable: false,
                            span: Span::default(),
                        },
                    );
                    (alias_ty, Some(id))
                }
                _ => (ty, None),
            };
            let exported = ImportedFileExport::Type(ImportedFileType {
                ty,
                def_id,
                methods: Vec::new(),
                decl_param_kinds,
            });
            for projected_member in projected.projected_members {
                let member_sym = ctx.interner.intern(&projected_member);
                if is_const {
                    imported.const_members.insert(member_sym);
                    if let FileExportKind::Const(_, Some(value)) = &export.kind {
                        intern_interface_const_texts(value, ctx.interner);
                        imported.const_values.insert(member_sym, value.clone());
                    }
                }
                imported.exports.insert(member_sym, exported.clone());
            }
            for dep in projected.deprecated_members {
                let alias_sym = ctx.interner.intern(&dep.alias);
                let canonical_sym = ctx.interner.intern(member);
                imported
                    .deprecated_exports
                    .insert(alias_sym, (canonical_sym, dep));
            }
        }
    }

    /// Phase 2b per namespace: fill struct fields/methods/implements, enum variants, and interface methods.
    fn install_namespace_nominal_members(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        imported: &mut ImportedFileInterface,
        same_package: bool,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) {
        // Skip fields/methods that cannot be remapped; keep the export shell.
        for (member, export) in &ctx.interface.exports {
            let Ok(projected) = project_top_level_member(
                ctx.namespace_name,
                imported.identity.as_ref(),
                member,
                exported_member_kind(&export.kind),
                ctx.locale_pack,
            ) else {
                continue;
            };
            match &export.kind {
                FileExportKind::Struct(strukt) => self.install_struct_export_members(
                    ctx,
                    imported,
                    strukt,
                    member,
                    &projected,
                    same_package,
                    skipped,
                ),
                FileExportKind::Enum(nominal) => {
                    self.install_enum_export_variants(ctx, imported, nominal, &projected);
                }
                FileExportKind::Interface(nominal) => self.install_interface_export_methods(
                    ctx,
                    imported,
                    nominal,
                    member,
                    &projected,
                    same_package,
                    skipped,
                ),
                FileExportKind::Space(space) => {
                    self.install_space_export_members(
                        ctx, imported, space, member, &projected, skipped,
                    );
                }
                _ => {}
            }
        }
    }

    fn install_space_export_members(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        imported: &ImportedFileInterface,
        space: &crate::file_interface::InterfaceSpaceExport,
        member: &str,
        projected: &ProjectedTopLevelMember,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) {
        let Some(space_def_id) = projected.projected_members.iter().find_map(|member| {
            let member_sym = ctx.interner.intern(member);
            match imported.exports.get(&member_sym) {
                Some(ImportedFileExport::Type(ImportedFileType {
                    def_id: Some(def_id),
                    ..
                })) => Some(*def_id),
                _ => None,
            }
        }) else {
            return;
        };
        for axis in &space.axes {
            let axis_name = ctx.interner.intern(&axis.name);
            if let Some(axis_def_id) = self.space_axis_def_id(space_def_id, axis_name)
                && let Ok(ty) = crate::file_interface::import_interface_type_with_identity(
                    &axis.ty,
                    ctx.types,
                    ctx.interner,
                    self,
                    imported.identity.as_ref(),
                )
                && let Some(sym) = self.get_symbol_mut(axis_def_id)
                && sym.ty.is_none()
            {
                sym.ty = Some(ty);
            }
        }
        for method in &space.methods {
            let method_name = ctx.interner.intern(&method.name);
            if let Some(method_def_id) = self.space_method_def_id(space_def_id, method_name)
                && let Ok(ret) = crate::file_interface::import_interface_type_with_identity(
                    &method.ret,
                    ctx.types,
                    ctx.interner,
                    self,
                    imported.identity.as_ref(),
                )
                && let Some(sym) = self.get_symbol_mut(method_def_id)
                && sym.ty.is_none()
            {
                sym.ty = Some(ret);
            }
        }
        if let Some(relation) = &space.relation {
            let value = crate::file_interface::import_space_ref_with_identity(
                relation,
                ctx.types,
                ctx.interner,
                Some(self),
                imported.identity.as_ref(),
            );
            match value {
                Ok(reference)
                    if space.is_derived
                        && space.domain.is_none()
                        && space.mapping.is_none()
                        && space.axes.is_empty()
                        && space.methods.is_empty()
                        && space.params.is_empty()
                        && matches!(
                            reference,
                            radix_types::SpaceRef::Relation { .. }
                                | radix_types::SpaceRef::Named(_)
                        )
                        && !portable_mapping_has_cycle(ctx.interface, &space.name) =>
                {
                    ctx.types.register_space_relation(space_def_id, reference);
                }
                Ok(_) => {
                    skipped.push(FileInterfaceSkippedExport::new(
                        ctx.namespace_name,
                        projected.export_identity.as_ref(),
                        None,
                        projected.member_kind,
                        member,
                        projected.projected_members.clone(),
                        "invalid relation space shape",
                    ));
                    return;
                }
                Err(err) => {
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        ctx.namespace_name,
                        projected.export_identity.as_ref(),
                        None,
                        projected.member_kind,
                        member,
                        projected.projected_members.clone(),
                        &err,
                    ));
                    return;
                }
            }
        }
        if let Some(mapping) = &space.mapping {
            let imported = (|| {
                let domain = crate::file_interface::import_space_ref_with_identity(
                    &mapping.domain,
                    ctx.types,
                    ctx.interner,
                    Some(self),
                    imported.identity.as_ref(),
                )?;
                let codomain = crate::file_interface::import_space_ref_with_identity(
                    &mapping.codomain,
                    ctx.types,
                    ctx.interner,
                    Some(self),
                    imported.identity.as_ref(),
                )?;
                let alias = mapping
                    .alias
                    .as_ref()
                    .map(|reference| {
                        crate::file_interface::import_space_ref_with_identity(
                            reference,
                            ctx.types,
                            ctx.interner,
                            Some(self),
                            imported.identity.as_ref(),
                        )
                    })
                    .transpose()?;
                Ok::<_, crate::file_interface::FileInterfaceError>(
                    radix_types::space::SpaceMappingSpec {
                        type_param_names: mapping
                            .type_param_names
                            .iter()
                            .map(|name| ctx.interner.intern(name))
                            .collect(),
                        domain,
                        codomain,
                        alias,
                    },
                )
            })();
            match imported {
                Ok(mapping)
                    if space.is_derived
                        && space.domain.is_none()
                        && space.relation.is_none()
                        && space.axes.is_empty()
                        && space.methods.is_empty()
                        && !portable_mapping_has_cycle(ctx.interface, &space.name)
                        && mapping.type_param_names.len() == space.params.len()
                        && mapping.type_param_names.iter().zip(&space.params).all(
                            |(actual, expected)| ctx.interner.resolve(*actual) == expected.name,
                        ) =>
                {
                    ctx.types.register_space_mapping(space_def_id, mapping)
                }
                Ok(_) => {
                    skipped.push(FileInterfaceSkippedExport::new(
                        ctx.namespace_name,
                        projected.export_identity.as_ref(),
                        None,
                        projected.member_kind,
                        member,
                        projected.projected_members.clone(),
                        "invalid mapping space shape",
                    ));
                    return;
                }
                Err(err) => {
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        ctx.namespace_name,
                        projected.export_identity.as_ref(),
                        None,
                        projected.member_kind,
                        member,
                        projected.projected_members.clone(),
                        &err,
                    ));
                    return;
                }
            }
        }
        if let Err(err) = crate::file_interface::validate_space_export_witnesses(
            &space.params,
            &space.witness_kinds,
        ) {
            skipped.push(FileInterfaceSkippedExport::from_error(
                ctx.namespace_name,
                projected.export_identity.as_ref(),
                None,
                projected.member_kind,
                member,
                projected.projected_members.clone(),
                &err,
            ));
            return;
        }
        if let Some(family) = &space.family {
            if let Err(err) = self.install_space_family_snapshot_with_identity(
                space_def_id,
                &space.witness_kinds,
                family,
                ctx.types,
                ctx.interner,
                imported.identity.as_ref(),
            ) {
                skipped.push(FileInterfaceSkippedExport::from_error(
                    ctx.namespace_name,
                    projected.export_identity.as_ref(),
                    None,
                    projected.member_kind,
                    member,
                    projected.projected_members.clone(),
                    &err,
                ));
                return;
            }
        } else if !space.value_params.is_empty() {
            let space_param_defs: Vec<DefId> =
                space.params.iter().map(|_| self.fresh_def_id()).collect();
            for param in &space.value_params {
                if let Err(err) = crate::file_interface::import_interface_type_with_params(
                    &param.ty,
                    ctx.types,
                    ctx.interner,
                    self,
                    imported.identity.as_ref(),
                    &space_param_defs,
                ) {
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        ctx.namespace_name,
                        projected.export_identity.as_ref(),
                        None,
                        projected.member_kind,
                        member,
                        projected.projected_members.clone(),
                        &err,
                    ));
                    return;
                }
            }
        }
        if let Some(binder) = &space.binder {
            if let Err(err) = self.install_space_binder_snapshot_with_identity(
                space_def_id,
                binder,
                ctx.types,
                ctx.interner,
                imported.identity.as_ref(),
            ) {
                skipped.push(FileInterfaceSkippedExport::from_error(
                    ctx.namespace_name,
                    projected.export_identity.as_ref(),
                    None,
                    projected.member_kind,
                    member,
                    projected.projected_members.clone(),
                    &err,
                ));
                return;
            }
        }
        if let Some(domain) = &space.domain
            && space.family.is_none()
            && space.binder.is_none()
            && space.value_params.is_empty()
            && let Err(err) = self.try_install_space_domain_snapshot_with_identity(
                space_def_id,
                domain,
                ctx.types,
                ctx.interner,
                imported.identity.as_ref(),
            )
        {
            skipped.push(FileInterfaceSkippedExport::from_error(
                ctx.namespace_name,
                projected.export_identity.as_ref(),
                None,
                projected.member_kind,
                member,
                projected.projected_members.clone(),
                &err,
            ));
        }
    }

    /// Install a portable [`crate::file_interface::InterfaceSpaceFamily`] into the consumer's
    /// arenas, allocating fresh consumer-local `DefId`s for every generic witness parameter and
    /// value parameter so shadowed names in different consumers never collide.
    pub fn install_space_family_snapshot_with_identity(
        &mut self,
        space_def_id: DefId,
        witness_kinds: &[Option<radix_syntax::SpaceParamKind>],
        family: &crate::file_interface::InterfaceSpaceFamily,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
        interface_identity: Option<&InterfaceLibraryIdentity>,
    ) -> Result<(), crate::file_interface::FileInterfaceError> {
        let root_ref = crate::file_interface::import_space_ref_with_identity(
            &crate::file_interface::InterfaceSpaceRef::Named(family.root.clone()),
            types,
            interner,
            Some(self),
            interface_identity,
        )?;
        let radix_types::SpaceRef::Named(root_def_id) = root_ref else {
            return Err(
                crate::file_interface::FileInterfaceError::NominalTypeUnsupported {
                    kind: crate::file_interface::InterfaceNominalKind::Space,
                },
            );
        };
        if !witness_kinds.is_empty()
            && witness_kinds.len() == family.params.len()
            && witness_kinds
                .iter()
                .zip(&family.params)
                .any(|(expected, actual)| *expected != actual.kind)
        {
            return Err(crate::file_interface::FileInterfaceError::InvalidWitnessKinds);
        }
        let mut space_param_defs = Vec::with_capacity(family.params.len());
        let mut params = Vec::with_capacity(family.params.len());
        for param in &family.params {
            if param.kind.is_some() && param.is_size {
                return Err(crate::file_interface::FileInterfaceError::InvalidWitnessKinds);
            }
            let def_id = self.fresh_def_id();
            let name = interner.intern(&param.name);
            space_param_defs.push(def_id);
            params.push(radix_types::SpaceFamilyParam {
                def_id,
                name,
                kind: param.kind,
                is_size: param.is_size,
            });
        }
        let mut partial_args = Vec::with_capacity(family.partial_args.len());
        for arg in &family.partial_args {
            let lowered = match arg {
                crate::file_interface::InterfaceAppliedArg::Type(ty) => {
                    radix_types::AppliedArg::Type(
                        crate::file_interface::import_interface_type_with_params(
                            ty,
                            types,
                            interner,
                            self,
                            interface_identity,
                            &space_param_defs,
                        )?,
                    )
                }
                crate::file_interface::InterfaceAppliedArg::Size(index) => {
                    radix_types::AppliedArg::Size(crate::file_interface::import_interface_index(
                        index, types, interner,
                    )?)
                }
                crate::file_interface::InterfaceAppliedArg::Via(policy) => {
                    radix_types::AppliedArg::Policy(match policy {
                        crate::file_interface::InterfacePolicyArg::Policy(name) => {
                            radix_types::GenericPolicyArg::Policy(interner.intern(name))
                        }
                        crate::file_interface::InterfacePolicyArg::Param(name) => {
                            radix_types::GenericPolicyArg::Param(interner.intern(name))
                        }
                    })
                }
            };
            partial_args.push(lowered);
        }
        let mut value_params = Vec::with_capacity(family.value_params.len());
        for param in &family.value_params {
            let ty = crate::file_interface::import_interface_type_with_params(
                &param.ty,
                types,
                interner,
                self,
                interface_identity,
                &space_param_defs,
            )?;
            let def_id = self.fresh_def_id();
            let name = interner.intern(&param.name);
            value_params.push(radix_types::SpaceFamilyValueParam {
                def_id,
                name,
                ty,
                used: param.used,
            });
        }
        let constant_domain = if let Some(snapshot) = &family.constant_domain {
            let parts = crate::file_interface::import_space_domain_parts_with_identity(
                snapshot,
                types,
                interner,
                self,
                interface_identity,
            )?;
            let mut axes = Vec::with_capacity(parts.axes.len());
            let mut axis_defs_by_order = Vec::with_capacity(parts.axes.len());
            for axis in parts.axes {
                let def_id = self.fresh_def_id();
                axis_defs_by_order.push(def_id);
                axes.push(radix_types::SpaceAxisSpec {
                    def_id,
                    origin: axis.origin,
                    name: axis.name,
                    order: axis.order,
                    ty: axis.ty,
                    domain: axis.domain,
                    extent: axis.extent,
                    requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
                });
            }
            let methods = parts
                .methods
                .into_iter()
                .map(|method| radix_types::SpaceMethodSpec {
                    def_id: self.fresh_def_id(),
                    origin: method.origin,
                    name: method.name,
                    order: method.order,
                    return_ty: method.return_ty,
                    axis_deps: method
                        .axis_deps
                        .into_iter()
                        .filter_map(|ord| axis_defs_by_order.get(ord as usize).copied())
                        .collect(),
                    size_bindings: method.size_bindings,
                })
                .collect();
            Some(radix_types::SpaceDomainSpec {
                space_def_id: root_def_id,
                type_param_names: parts.type_param_names,
                axes,
                methods,
                predicate: parts.predicate,
            })
        } else {
            None
        };
        let value_param_defs: Vec<DefId> = value_params.iter().map(|param| param.def_id).collect();
        let dependent_domain = family
            .dependent_domain
            .as_ref()
            .map(|dep| {
                crate::file_interface::import_dependent_space_with_identity(
                    dep,
                    root_def_id,
                    &value_param_defs,
                    types,
                    interner,
                    self,
                    interface_identity,
                )
            })
            .transpose()?;
        types.register_space_family(
            space_def_id,
            radix_types::SpaceFamilySpec {
                root_def_id,
                partial_args,
                params,
                value_params,
                constant_domain,
                dependent_domain,
            },
        );
        Ok(())
    }

    /// Install a portable [`crate::file_interface::InterfaceSpaceBinder`] into the consumer's
    /// arenas, reconstructing fresh consumer-local `DefId`s, `SpaceApplicationWitness` anchors
    /// for dependent sum payloads, and pre-interned point types for immutable lowering.
    pub fn install_space_binder_snapshot_with_identity(
        &mut self,
        space_def_id: DefId,
        binder: &crate::file_interface::InterfaceSpaceBinder,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
        interface_identity: Option<&InterfaceLibraryIdentity>,
    ) -> Result<(), crate::file_interface::FileInterfaceError> {
        use crate::file_interface::{InterfaceSpaceBinderBody, InterfaceSpaceBinderFiber};
        if binder.span.0 > binder.span.1 {
            return Err(crate::file_interface::FileInterfaceError::SpaceRefinementInvalid);
        }
        let domain_ref = crate::file_interface::import_space_ref_with_identity(
            &binder.domain,
            types,
            interner,
            Some(self),
            interface_identity,
        )?;
        let binder_def_id = self.fresh_def_id();
        let binder_name = interner.intern(&binder.binder_name);
        let domain_point_ty = types.point(domain_ref.clone());
        let mut body = match &binder.body {
            InterfaceSpaceBinderBody::Ref(reference) => {
                crate::file_interface::import_space_ref_with_identity(
                    reference,
                    types,
                    interner,
                    Some(self),
                    interface_identity,
                )?
            }
            InterfaceSpaceBinderBody::Apply { base, span } => {
                if span.0 > span.1 {
                    return Err(crate::file_interface::FileInterfaceError::SpaceRefinementInvalid);
                }
                let imported_base = crate::file_interface::import_space_ref_with_identity(
                    base,
                    types,
                    interner,
                    Some(self),
                    interface_identity,
                )?;
                radix_types::SpaceRef::Apply {
                    base: Box::new(imported_base),
                    span: *span,
                }
            }
        };
        let import_root_and_args =
            |root: &crate::file_interface::InterfaceNominalType,
             generic_args: &[crate::file_interface::InterfaceAppliedArg],
             types: &mut TypeTable,
             interner: &mut radix_lexer::Interner,
             resolver: &mut Self|
             -> Result<
                (DefId, Vec<radix_types::AppliedArg>),
                crate::file_interface::FileInterfaceError,
            > {
                let root_ref = crate::file_interface::import_space_ref_with_identity(
                    &crate::file_interface::InterfaceSpaceRef::Named(root.clone()),
                    types,
                    interner,
                    Some(resolver),
                    interface_identity,
                )?;
                let radix_types::SpaceRef::Named(root_def_id) = root_ref else {
                    return Err(
                        crate::file_interface::FileInterfaceError::NominalTypeUnsupported {
                            kind: crate::file_interface::InterfaceNominalKind::Space,
                        },
                    );
                };
                let mut args = Vec::with_capacity(generic_args.len());
                for arg in generic_args {
                    let lowered = match arg {
                        crate::file_interface::InterfaceAppliedArg::Type(ty) => {
                            radix_types::AppliedArg::Type(
                                crate::file_interface::import_interface_type_with_identity(
                                    ty,
                                    types,
                                    interner,
                                    resolver,
                                    interface_identity,
                                )?,
                            )
                        }
                        crate::file_interface::InterfaceAppliedArg::Size(index) => {
                            radix_types::AppliedArg::Size(
                                crate::file_interface::import_interface_index(
                                    index, types, interner,
                                )?,
                            )
                        }
                        crate::file_interface::InterfaceAppliedArg::Via(policy) => {
                            radix_types::AppliedArg::Policy(match policy {
                                crate::file_interface::InterfacePolicyArg::Policy(name) => {
                                    radix_types::GenericPolicyArg::Policy(interner.intern(name))
                                }
                                crate::file_interface::InterfacePolicyArg::Param(name) => {
                                    radix_types::GenericPolicyArg::Param(interner.intern(name))
                                }
                            })
                        }
                    };
                    args.push(lowered);
                }
                Ok((root_def_id, args))
            };
        let body_fiber = match &binder.body_fiber {
            None => None,
            Some(InterfaceSpaceBinderFiber::Constant(fiber_ref)) => {
                Some(radix_types::SpaceBinderFiber::Constant(
                    crate::file_interface::import_space_ref_with_identity(
                        fiber_ref,
                        types,
                        interner,
                        Some(self),
                        interface_identity,
                    )?,
                ))
            }
            Some(InterfaceSpaceBinderFiber::ConstantDomain {
                root,
                generic_args,
                domain,
            }) => {
                let (root_def_id, imported_args) =
                    import_root_and_args(root, generic_args, types, interner, self)?;
                let parts = crate::file_interface::import_space_domain_parts_with_identity(
                    domain,
                    types,
                    interner,
                    self,
                    interface_identity,
                )?;
                let mut axes = Vec::with_capacity(parts.axes.len());
                let mut axis_defs_by_order = Vec::with_capacity(parts.axes.len());
                for axis in parts.axes {
                    let def_id = self.fresh_def_id();
                    axis_defs_by_order.push(def_id);
                    axes.push(radix_types::SpaceAxisSpec {
                        def_id,
                        origin: axis.origin,
                        name: axis.name,
                        order: axis.order,
                        ty: axis.ty,
                        domain: axis.domain,
                        extent: axis.extent,
                        requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
                    });
                }
                let methods = parts
                    .methods
                    .into_iter()
                    .map(|method| radix_types::SpaceMethodSpec {
                        def_id: self.fresh_def_id(),
                        origin: method.origin,
                        name: method.name,
                        order: method.order,
                        return_ty: method.return_ty,
                        axis_deps: method
                            .axis_deps
                            .into_iter()
                            .filter_map(|ord| axis_defs_by_order.get(ord as usize).copied())
                            .collect(),
                        size_bindings: method.size_bindings,
                    })
                    .collect();
                Some(radix_types::SpaceBinderFiber::ConstantDomain {
                    root_def_id,
                    generic_args: imported_args,
                    domain: radix_types::SpaceDomainSpec {
                        space_def_id: root_def_id,
                        type_param_names: parts.type_param_names,
                        axes,
                        methods,
                        predicate: parts.predicate,
                    },
                })
            }
            Some(InterfaceSpaceBinderFiber::Family {
                root,
                generic_args,
                dependent_domain,
                binder_param_index,
                binder_param_ty,
            }) => {
                let (root_def_id, imported_args) =
                    import_root_and_args(root, generic_args, types, interner, self)?;
                let binder_param_ty = crate::file_interface::import_interface_type_with_identity(
                    binder_param_ty,
                    types,
                    interner,
                    self,
                    interface_identity,
                )?;
                let binder_param_def_id = self.fresh_def_id();
                if *binder_param_index > 1024 {
                    return Err(
                        crate::file_interface::FileInterfaceError::UnboundFamilyBinder {
                            index: u32::try_from(*binder_param_index).unwrap_or(u32::MAX),
                        },
                    );
                }
                let mut value_param_defs = vec![DefId(0); *binder_param_index + 1];
                for slot in &mut value_param_defs {
                    *slot = self.fresh_def_id();
                }
                value_param_defs[*binder_param_index] = binder_param_def_id;
                let dependent_domain = dependent_domain
                    .as_ref()
                    .map(|dep| {
                        crate::file_interface::import_dependent_space_with_identity(
                            dep,
                            root_def_id,
                            &value_param_defs,
                            types,
                            interner,
                            self,
                            interface_identity,
                        )
                    })
                    .transpose()?;
                Some(radix_types::SpaceBinderFiber::Family {
                    root_def_id,
                    generic_args: imported_args,
                    dependent_domain,
                    binder_param_def_id: Some(binder_param_def_id),
                    binder_param_index: *binder_param_index,
                    binder_param_ty,
                })
            }
            Some(InterfaceSpaceBinderFiber::Nested) => Some(radix_types::SpaceBinderFiber::Nested),
        };
        if binder.op == radix_syntax::SpaceBinderOp::Sum {
            if let radix_types::SpaceRef::Apply {
                span: body_span, ..
            } = &mut body
            {
                let chosen_span = if types.space_application(*body_span).is_some() {
                    let mut candidate = u32::MAX - 1;
                    while types.space_application((candidate, candidate)).is_some() && candidate > 0
                    {
                        candidate -= 1;
                    }
                    (candidate, candidate)
                } else {
                    *body_span
                };
                *body_span = chosen_span;
                match &body_fiber {
                    Some(radix_types::SpaceBinderFiber::ConstantDomain {
                        root_def_id,
                        generic_args,
                        domain,
                    }) => {
                        types.register_space_application(
                            chosen_span,
                            radix_types::SpaceApplicationWitness {
                                root_def_id: *root_def_id,
                                generic_args: generic_args.clone(),
                                value_args: Vec::new(),
                                dependent_value_args: Vec::new(),
                                constant_domain: Some(domain.clone()),
                            },
                        );
                    }
                    Some(radix_types::SpaceBinderFiber::Family {
                        root_def_id,
                        generic_args,
                        binder_param_index,
                        ..
                    }) => {
                        types.register_space_application(
                            chosen_span,
                            radix_types::SpaceApplicationWitness {
                                root_def_id: *root_def_id,
                                generic_args: generic_args.clone(),
                                value_args: vec![radix_types::SpaceWitnessArg {
                                    def_id: binder_def_id,
                                    ty: domain_point_ty,
                                }],
                                dependent_value_args: vec![*binder_param_index],
                                constant_domain: None,
                            },
                        );
                    }
                    _ => {}
                }
            }
            match &body_fiber {
                Some(radix_types::SpaceBinderFiber::Constant(fiber_ref)) => {
                    let _ = types.point(fiber_ref.clone());
                }
                Some(
                    radix_types::SpaceBinderFiber::ConstantDomain { .. }
                    | radix_types::SpaceBinderFiber::Family { .. },
                ) => {
                    let _ = types.point(body.clone());
                }
                Some(radix_types::SpaceBinderFiber::Nested) | None => {}
            }
        }
        types.register_space_binder(
            space_def_id,
            radix_types::SpaceBinderSpec {
                op: binder.op,
                domain: domain_ref,
                binder_def_id,
                binder_name,
                body,
                body_fiber,
                span: binder.span,
            },
        );
        Ok(())
    }

    fn revalidate_installed_space_domains<'a>(
        &self,
        snapshots: &[(&str, &FileInterface)],
        imported_interfaces: &FxHashMap<LexSymbol, ImportedFileInterface>,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
        reader_for: &impl Fn(&str) -> Option<&'a LocalePack>,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) {
        let mut entries = Vec::new();
        for &(namespace_name, interface) in snapshots {
            let Some(namespace) = interner.lookup(namespace_name) else {
                continue;
            };
            let Some(imported) = imported_interfaces.get(&namespace) else {
                continue;
            };
            let locale_pack = reader_for(namespace_name);
            for (member, export) in &interface.exports {
                let FileExportKind::Space(space) = &export.kind else {
                    continue;
                };
                if space.domain.is_none() && space.mapping.is_none() && space.relation.is_none() {
                    continue;
                }
                let Ok(projected) = project_top_level_member(
                    namespace_name,
                    imported.identity.as_ref(),
                    member,
                    exported_member_kind(&export.kind),
                    locale_pack,
                ) else {
                    continue;
                };
                let Some(primary) = projected.projected_members.first() else {
                    continue;
                };
                let primary_sym = interner.intern(primary);
                let Some(ImportedFileExport::Type(ty)) = imported.exports.get(&primary_sym) else {
                    continue;
                };
                let Some(space_def_id) = ty.def_id else {
                    continue;
                };
                entries.push((
                    namespace_name,
                    member,
                    projected,
                    space_def_id,
                    space.mapping.is_some(),
                    space.domain.is_some(),
                    space.relation.is_some(),
                ));
            }
        }

        // Fixed-point mapping validation: removing a dangling/cyclic mapping may expose
        // dependent mappings whose operands now fail to resolve.
        let mut removed_mapping = true;
        while removed_mapping {
            removed_mapping = false;
            for &(
                namespace_name,
                member,
                ref projected,
                space_def_id,
                has_mapping,
                _,
                has_relation,
            ) in &entries
            {
                if !(has_mapping && types.space_mapping(space_def_id).is_some())
                    && !(has_relation && types.space_relation(space_def_id).is_some())
                {
                    continue;
                }
                if !crate::file_interface::validate_space_mapping_ref(space_def_id, types, false) {
                    if has_mapping {
                        types.remove_space_mapping(space_def_id);
                    }
                    if has_relation {
                        types.remove_space_relation(space_def_id);
                    }
                    removed_mapping = true;
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        namespace_name,
                        projected.export_identity.as_ref(),
                        None,
                        projected.member_kind,
                        member,
                        projected.projected_members.clone(),
                        &crate::file_interface::FileInterfaceError::SpaceRefinementInvalid,
                    ));
                }
            }
        }

        // Fixed-point domain validation: check both projection predicates and nested
        // space/mapping axis operand references now that all namespaces are installed.
        let mut removed_domain = true;
        while removed_domain {
            removed_domain = false;
            for &(namespace_name, member, ref projected, space_def_id, _, has_domain, _) in &entries
            {
                if !has_domain {
                    continue;
                }
                let Some(domain_snapshot) = types.space_domain(space_def_id).cloned() else {
                    continue;
                };
                if !crate::file_interface::validate_space_domain_references(
                    &domain_snapshot,
                    types,
                    false,
                ) || !crate::file_interface::validate_space_predicate_for_domain(
                    &domain_snapshot.predicate,
                    &domain_snapshot,
                    types,
                ) {
                    types.remove_space_domain(space_def_id);
                    removed_domain = true;
                    skipped.push(FileInterfaceSkippedExport::from_error(
                        namespace_name,
                        projected.export_identity.as_ref(),
                        None,
                        projected.member_kind,
                        member,
                        projected.projected_members.clone(),
                        &crate::file_interface::FileInterfaceError::SpaceRefinementInvalid,
                    ));
                }
            }
        }
    }

    /// Reconstruct and register an imported [`radix_types::SpaceDomainSpec`] from a portable
    /// [`crate::file_interface::InterfaceSpaceDomain`] snapshot when not already registered.
    pub fn install_space_domain_snapshot(
        &mut self,
        space_def_id: DefId,
        snapshot: &crate::file_interface::InterfaceSpaceDomain,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) {
        let _ = self.try_install_space_domain_snapshot_with_identity(
            space_def_id,
            snapshot,
            types,
            interner,
            None,
        );
    }

    /// Reconstruct and register an imported [`radix_types::SpaceDomainSpec`] attributing imported
    /// refinement witnesses to `interface_identity` when supplied.
    pub fn install_space_domain_snapshot_with_identity(
        &mut self,
        space_def_id: DefId,
        snapshot: &crate::file_interface::InterfaceSpaceDomain,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
        interface_identity: Option<&crate::file_interface::InterfaceLibraryIdentity>,
    ) {
        let _ = self.try_install_space_domain_snapshot_with_identity(
            space_def_id,
            snapshot,
            types,
            interner,
            interface_identity,
        );
    }

    fn try_install_space_domain_snapshot_with_identity(
        &mut self,
        space_def_id: DefId,
        snapshot: &crate::file_interface::InterfaceSpaceDomain,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
        interface_identity: Option<&crate::file_interface::InterfaceLibraryIdentity>,
    ) -> Result<(), crate::file_interface::FileInterfaceError> {
        if types.space_domain(space_def_id).is_some() {
            return Ok(());
        }
        let parts = crate::file_interface::import_space_domain_parts_with_identity(
            snapshot,
            types,
            interner,
            self,
            interface_identity,
        )?;
        let mut axes = Vec::with_capacity(parts.axes.len());
        let mut axis_defs_by_order = Vec::with_capacity(parts.axes.len());
        for axis in parts.axes {
            let axis_def_id = self
                .space_axis_def_id(space_def_id, axis.name)
                .or_else(|| self.define_space_axis(space_def_id, axis.name, Span::default()));
            let Some(axis_def_id) = axis_def_id else {
                return Ok(());
            };
            if let Some(sym) = self.get_symbol_mut(axis_def_id)
                && sym.ty.is_none()
            {
                sym.ty = Some(axis.ty);
            }
            axis_defs_by_order.push(axis_def_id);
            axes.push(radix_types::SpaceAxisSpec {
                def_id: axis_def_id,
                origin: axis.origin,
                name: axis.name,
                order: axis.order,
                ty: axis.ty,
                domain: axis.domain,
                extent: axis.extent,
                requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
            });
        }
        let mut methods = Vec::with_capacity(parts.methods.len());
        for method in parts.methods {
            let method_def_id = self
                .space_method_def_id(space_def_id, method.name)
                .or_else(|| self.define_space_method(space_def_id, method.name, Span::default()));
            let Some(method_def_id) = method_def_id else {
                return Ok(());
            };
            if let Some(sym) = self.get_symbol_mut(method_def_id)
                && sym.ty.is_none()
            {
                sym.ty = Some(method.return_ty);
            }
            let axis_deps = method
                .axis_deps
                .into_iter()
                .filter_map(|ord| axis_defs_by_order.get(ord as usize).copied())
                .collect();
            methods.push(radix_types::SpaceMethodSpec {
                def_id: method_def_id,
                origin: method.origin,
                name: method.name,
                order: method.order,
                return_ty: method.return_ty,
                axis_deps,
                size_bindings: method.size_bindings,
            });
        }
        types.register_space_domain(
            space_def_id,
            radix_types::SpaceDomainSpec {
                space_def_id,
                type_param_names: parts.type_param_names,
                axes,
                methods,
                predicate: parts.predicate,
            },
        );
        Ok(())
    }

    /// Enumerate every imported `spatium` surface recorded in this resolver's file interfaces.
    #[must_use]
    pub fn imported_space_surfaces(&self) -> Vec<ImportedSpaceImportSurface> {
        let mut out = Vec::new();
        for (&namespace, interface) in &self.imported_interfaces.file_interfaces {
            let export_surfaces: Vec<LexSymbol> = interface.exports.keys().copied().collect();
            for (&surface, export) in &interface.exports {
                let ImportedFileExport::Type(ty) = export else {
                    continue;
                };
                let Some(def_id) = ty.def_id else {
                    continue;
                };
                if !self
                    .get_symbol(def_id)
                    .is_some_and(|sym| sym.kind == SymbolKind::Space)
                {
                    continue;
                }
                let canonical_name = interface
                    .canonical_exports
                    .iter()
                    .find_map(|(&canon, &proj)| (proj == surface).then_some(canon))
                    .unwrap_or(surface);
                out.push(ImportedSpaceImportSurface {
                    namespace,
                    identity: interface.identity.clone(),
                    space_def_id: def_id,
                    canonical_name,
                    export_surfaces: export_surfaces.clone(),
                });
            }
        }
        out
    }

    fn install_struct_export_members(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        imported: &mut ImportedFileInterface,
        strukt: &InterfaceStructExport,
        member: &str,
        projected: &ProjectedTopLevelMember,
        same_package: bool,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) {
        let (fields, field_skipped) = self.import_struct_fields_partial(
            ctx.namespace_name,
            strukt,
            projected.export_identity.as_ref(),
            ctx.locale_pack,
            ctx.types,
            ctx.interner,
        );
        let (methods, method_skipped) = self.import_interface_methods_partial(
            ctx.namespace_name,
            &strukt.methods,
            &strukt.name,
            projected.export_identity.as_ref(),
            ctx.locale_pack,
            same_package,
            ctx.types,
            ctx.interner,
        );
        let implements = self.import_struct_implements(strukt, ctx.types, ctx.interner);
        skipped.extend(field_skipped);
        skipped.extend(method_skipped);
        let mut struct_def = None;
        for projected_member in &projected.projected_members {
            let member_sym = ctx.interner.intern(projected_member);
            if let Some(ImportedFileExport::Struct(existing)) =
                imported.exports.get_mut(&member_sym)
            {
                struct_def = Some(existing.def_id);
                existing.fields.clone_from(&fields);
                existing.methods.clone_from(&methods);
                existing.implements.clone_from(&implements);
            }
        }
        if let Some(def_id) = struct_def {
            use crate::file_interface::InterfaceAssocSizeSupply as Portable;
            use crate::scope::{AssocSizeSupply, AssocSizeSupplyRow};
            let supplies = ctx.interface.assoc_size_supplies.get(member).map(|rows| {
                rows.iter()
                    .map(|row| AssocSizeSupplyRow {
                        name: ctx.interner.intern(&row.name),
                        supply: match &row.supply {
                            Portable::Literal(value) => AssocSizeSupply::Literal(*value),
                            Portable::ParamRef(name) => {
                                AssocSizeSupply::ParamRef(ctx.interner.intern(name))
                            }
                        },
                        span: radix_lexer::Span::default(),
                    })
                    .collect::<Vec<_>>()
            });
            match self.assoc_size_supplies.entry(def_id) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(supplies);
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    if entry.get() != &supplies {
                        entry.insert(None);
                    }
                }
            }
            self.register_imported_generic_param_descriptors(
                def_id,
                &strukt.params,
                imported.identity.as_ref(),
                ctx.types,
                ctx.interner,
            );
        }
    }

    fn install_enum_export_variants(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        imported: &ImportedFileInterface,
        nominal: &InterfaceNominalExport,
        projected: &ProjectedTopLevelMember,
    ) {
        for projected_member in &projected.projected_members {
            let member_sym = ctx.interner.intern(projected_member);
            if let Some(ImportedFileExport::Type(existing)) = imported.exports.get(&member_sym)
                && let Some(enum_def) = existing.def_id
            {
                self.register_imported_generic_param_descriptors(
                    enum_def,
                    &nominal.params,
                    imported.identity.as_ref(),
                    ctx.types,
                    ctx.interner,
                );
                self.import_enum_variants_partial(
                    enum_def,
                    nominal,
                    imported.identity.as_ref(),
                    ctx.types,
                    ctx.interner,
                );
            }
        }
    }

    fn install_interface_export_methods(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        imported: &mut ImportedFileInterface,
        nominal: &InterfaceNominalExport,
        member: &str,
        projected: &ProjectedTopLevelMember,
        same_package: bool,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) {
        let (methods, method_skipped) = self.import_interface_methods_partial(
            ctx.namespace_name,
            &nominal.methods,
            &nominal.name,
            projected.export_identity.as_ref(),
            ctx.locale_pack,
            same_package,
            ctx.types,
            ctx.interner,
        );
        skipped.extend(method_skipped);
        let mut interface_def = None;
        for projected_member in &projected.projected_members {
            let member_sym = ctx.interner.intern(projected_member);
            if let Some(ImportedFileExport::Type(existing)) = imported.exports.get_mut(&member_sym)
            {
                interface_def = existing.def_id;
                existing.methods.clone_from(&methods);
            }
        }
        if let Some(def_id) = interface_def {
            let mut seen = FxHashSet::default();
            let sizes = ctx
                .interface
                .assoc_size_requirements
                .get(member)
                .map(|names| {
                    names
                        .iter()
                        .map(|name| ctx.interner.intern(name))
                        .filter(|name| seen.insert(*name))
                        .collect::<Vec<_>>()
                });
            match self.imported_interfaces.contract_sizes.entry(def_id) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(sizes);
                }
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    if entry.get() != &sizes {
                        entry.insert(None);
                    }
                }
            }
            self.register_imported_generic_param_descriptors(
                def_id,
                &nominal.params,
                imported.identity.as_ref(),
                ctx.types,
                ctx.interner,
            );
        }
    }

    /// Rebuild and register generic parameter descriptors (including defaults and
    /// policy domains) for an imported nominal type once all nominal shells exist.
    fn register_imported_generic_param_descriptors(
        &mut self,
        def_id: DefId,
        params: &[InterfaceGenericParam],
        identity: Option<&InterfaceLibraryIdentity>,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) {
        let descriptors: Vec<radix_types::GenericParamDescriptor> = params
            .iter()
            .map(|param| {
                let default = param.default.as_ref().and_then(|default| match default {
                    crate::file_interface::InterfaceGenericParamDefault::Typus(snapshot) => {
                        crate::file_interface::import_interface_type_with_identity(
                            snapshot, types, interner, self, identity,
                        )
                        .ok()
                        .map(radix_types::SemanticGenericParamDefault::Type)
                    }
                    crate::file_interface::InterfaceGenericParamDefault::Magnitudo(value) => {
                        Some(radix_types::SemanticGenericParamDefault::Size(*value))
                    }
                    crate::file_interface::InterfaceGenericParamDefault::Via(member) => {
                        Some(radix_types::SemanticGenericParamDefault::PolicyName(
                            interner.intern(member),
                        ))
                    }
                });
                let domain = param
                    .domain
                    .as_ref()
                    .map(|members| radix_types::PolicyDomain {
                        members: members
                            .iter()
                            .map(|member| interner.intern(member))
                            .collect(),
                        kind: if param.domain_named {
                            radix_types::PolicyDomainKind::Named
                        } else {
                            radix_types::PolicyDomainKind::Listed
                        },
                    });
                radix_types::GenericParamDescriptor {
                    name: interner.intern(&param.name),
                    sort: match param.kind {
                        radix_syntax::GenericParamKind::Type => radix_types::GenericParamSort::Type,
                        radix_syntax::GenericParamKind::Size => radix_types::GenericParamSort::Size,
                        radix_syntax::GenericParamKind::Policy => {
                            radix_types::GenericParamSort::Policy
                        }
                    },
                    constraint: radix_types::TypeParamConstraint::Any,
                    default,
                    domain,
                }
            })
            .collect();
        self.register_generic_param_descriptors(def_id, descriptors);
    }

    /// Phase 3 per namespace: install function exports (signatures may name imported nominals).
    fn install_namespace_functions(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        imported: &mut ImportedFileInterface,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) {
        for (member, export) in &ctx.interface.exports {
            let FileExportKind::Function(callable) = &export.kind else {
                continue;
            };
            let Ok(projected) = project_top_level_member(
                ctx.namespace_name,
                imported.identity.as_ref(),
                member,
                InterfaceMemberKind::Function,
                ctx.locale_pack,
            ) else {
                continue;
            };
            self.install_function_export(ctx, imported, member, callable, &projected, skipped);
        }
    }

    fn install_function_export(
        &mut self,
        ctx: &mut InterfaceInstallContext<'_>,
        imported: &mut ImportedFileInterface,
        member: &str,
        callable: &crate::file_interface::InterfaceCallable,
        projected: &ProjectedTopLevelMember,
        skipped: &mut Vec<FileInterfaceSkippedExport>,
    ) {
        let requirements = self.import_tensor_edge_policy_requirements(
            &callable.tensor_edge_policy_requirements,
            imported.identity.as_ref(),
            ctx.types,
            ctx.interner,
        );
        // A malformed optional proof does not erase the ordinary function signature.
        // Keep the callable resolvable so the device gate can refuse it at the call site.
        let signature_only;
        let signature = if callable.eligibility_contract_valid() {
            callable
        } else {
            signature_only = crate::file_interface::InterfaceCallable {
                eligibility: None,
                ..callable.clone()
            };
            &signature_only
        };
        let sig = crate::file_interface::import_interface_callable_with_identity(
            signature,
            ctx.types,
            ctx.interner,
            self,
            imported.identity.as_ref(),
        );
        let (sig, requirements) = match (sig, requirements) {
            (Ok(sig), Ok(requirements)) => (sig, requirements),
            (Err(err), _) | (_, Err(err)) => {
                skipped.push(FileInterfaceSkippedExport::from_error(
                    ctx.namespace_name,
                    projected.export_identity.as_ref(),
                    None,
                    InterfaceMemberKind::Function,
                    member,
                    projected.projected_members.clone(),
                    &err,
                ));
                return;
            }
        };

        let axis: Vec<bool> = callable.params.iter().map(|param| param.axis).collect();
        let policy =
            (!requirements.is_empty()).then(|| (self.fresh_builtin_def_id(), requirements));
        let param_names = ctx.interface.function_param_names.get(member).map(|names| {
            names
                .iter()
                .map(|name| ctx.interner.intern(name))
                .collect::<Vec<_>>()
        });
        let unbound_size_params = ctx.interface.unbound_size_params.get(member).map(|params| {
            params
                .iter()
                .map(|(index, name, whole_shape)| (*index, ctx.interner.intern(name), *whole_shape))
                .collect::<Vec<_>>()
        });
        let word_policy_params = ctx.interface.word_policy_params.get(member).map(|params| {
            params
                .iter()
                .map(|(index, name, slot)| (*index, ctx.interner.intern(name), *slot))
                .collect()
        });
        let field_walk_template = match ctx.interface.field_walk_templates.get(member) {
            None => PreparedFieldWalkTemplate::Absent,
            Some(opt) => opt
                .as_ref()
                .and_then(|template| template.import(ctx.types, ctx.interner, self).ok())
                .map_or(
                    PreparedFieldWalkTemplate::Opaque,
                    |(function, annotations)| {
                        PreparedFieldWalkTemplate::Imported(ImportedFieldWalkTemplate {
                            function,
                            annotations,
                        })
                    },
                ),
        };
        let prepared = PreparedFunctionPayload {
            exported: ImportedFileExport::Function(sig, axis),
            policy,
            param_names,
            unbound_size_params,
            word_policy_params,
            field_walk_template,
        };
        for projected_member in &projected.projected_members {
            let member_sym = ctx.interner.intern(projected_member);
            Self::record_imported_function_metadata(
                imported,
                member_sym,
                ctx.interface,
                member,
                callable,
                &prepared,
            );
        }
        for dep in &projected.deprecated_members {
            let alias_sym = ctx.interner.intern(&dep.alias);
            let canonical_sym = ctx.interner.intern(member);
            imported
                .deprecated_exports
                .insert(alias_sym, (canonical_sym, dep.clone()));
        }
    }

    fn import_tensor_edge_policy_requirements(
        &self,
        requirements: &[crate::file_interface::InterfaceTensorEdgePolicyRequirement],
        identity: Option<&InterfaceLibraryIdentity>,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) -> Result<Vec<TensorEdgePolicyRequirement>, FileInterfaceError> {
        requirements
            .iter()
            .map(|requirement| {
                let policy_param = interner.intern(&requirement.policy_param);
                let policy_type = types.intern(Type::Param(policy_param));
                let element_type = crate::file_interface::import_interface_type_with_identity(
                    &requirement.element_type,
                    types,
                    interner,
                    self,
                    identity,
                )?;
                Ok(TensorEdgePolicyRequirement {
                    policy_type,
                    element_type,
                    rank: requirement.rank,
                })
            })
            .collect()
    }

    fn record_imported_function_metadata(
        imported: &mut ImportedFileInterface,
        member_sym: LexSymbol,
        interface: &FileInterface,
        member: &str,
        callable: &crate::file_interface::InterfaceCallable,
        prepared: &PreparedFunctionPayload,
    ) {
        imported
            .exports
            .insert(member_sym, prepared.exported.clone());
        if let Some(template_entry) = prepared.field_walk_template.into_map_entry() {
            imported
                .field_walk_templates
                .insert(member_sym, template_entry);
        }
        if interface.air_callables.contains(member) {
            imported.air_callables.insert(member_sym);
        }
        if let Some(flags) = interface.comparable_type_params.get(member) {
            imported
                .comparable_functions
                .insert(member_sym, flags.clone());
        }
        if let Some(names) = &prepared.param_names {
            imported
                .function_param_names
                .insert(member_sym, names.clone());
        }
        if let Some(params) = &prepared.unbound_size_params {
            imported
                .unbound_size_params
                .insert(member_sym, params.clone());
        }
        if let Some(params) = &prepared.word_policy_params {
            imported
                .word_policy_params
                .insert(member_sym, params.clone());
        }
        if let Some(role) = interface.shader_contract_roles.get(member) {
            imported
                .shader_contract_roles
                .insert(member_sym, role.clone());
        }
        if let Some(gates) = interface.unavailable.get(member) {
            imported.unavailable.insert(member_sym, gates.clone());
        }
        if let Some(contract) = &callable.eligibility
            && callable.eligibility_contract_valid()
        {
            imported
                .eligibility_contracts
                .insert(member_sym, contract.clone());
        }
        if let Some(source) = &interface.device_source_bodies {
            if let Some(helper) = source.helper(interface, member, callable) {
                imported.source_helpers.insert(member_sym, helper.clone());
            }
            if source.supplies_kernel(interface, member, callable) {
                imported.source_kernels.insert(member_sym);
            }
        }
        if let Some(contract) = &callable.device {
            imported
                .device_contracts
                .insert(member_sym, contract.clone());
        }
        if let Some((policy_def, requirements)) = &prepared.policy {
            imported
                .tensor_edge_policy_requirements
                .insert(member_sym, (*policy_def, requirements.clone()));
        }
    }

    /// Materialize the conversation types of imported `@ ad` handlers. A
    /// route whose opener, reply or error names a nominal this file cannot see stays
    /// untyped: its call sites keep bare `sermo`.
    fn import_ad_routes(
        &mut self,
        interfaces: &BTreeMap<String, FileInterface>,
        interner: &mut radix_lexer::Interner,
        types: &mut TypeTable,
    ) {
        let mut routes = Vec::new();
        for (identity, export) in interfaces.values().flat_map(|interface| {
            interface
                .routes
                .values()
                .map(move |export| (interface.identity.as_ref(), export))
        }) {
            let import = |snapshot: Option<&crate::file_interface::InterfaceTypeSnapshot>,
                          fallback: radix_types::Primitive,
                          types: &mut TypeTable,
                          interner: &mut radix_lexer::Interner| {
                match snapshot {
                    Some(snapshot) => crate::file_interface::import_interface_type_with_identity(
                        snapshot, types, interner, self, identity,
                    )
                    .ok(),
                    None => Some(types.primitive(fallback)),
                }
            };
            let Some(opener) = import(
                export.opener.as_ref(),
                radix_types::Primitive::None,
                types,
                interner,
            ) else {
                continue;
            };
            let Some(reply) = import(
                export.reply.as_ref(),
                radix_types::Primitive::Void,
                types,
                interner,
            ) else {
                continue;
            };
            let error = match export.error.as_ref() {
                Some(snapshot) => {
                    match crate::file_interface::import_interface_type_with_identity(
                        snapshot, types, interner, self, identity,
                    ) {
                        Ok(ty) => Some(ty),
                        Err(_) => continue,
                    }
                }
                None => None,
            };
            routes.push(ImportedAdRoute {
                route: interner.intern(&export.route),
                opener,
                reply,
                error,
                kind: export.kind,
                external: export.external,
            });
        }
        self.imported_interfaces.ad_routes = routes;
    }

    /// Conversation types of routes served by imported files.
    ///
    /// The slice contains only routes whose declared conversation and error types remapped. Missing authored types
    /// use the primitive fallbacks noted on `ImportedAdRoute`; an empty slice is not evidence that
    /// no routes were exported. Installation replaces the list and does not deduplicate route
    /// names.
    #[must_use]
    pub fn imported_ad_routes(&self) -> &[ImportedAdRoute] {
        &self.imported_interfaces.ad_routes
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
            SymbolKind::Space => Some(InterfaceNominalKind::Space),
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
            self.imported_interfaces
                .enum_type_params
                .insert(enum_def, params);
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
        self.imported_interfaces
            .enum_variants
            .insert(enum_def, variants);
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
        identity: Option<&InterfaceLibraryIdentity>,
        types: &mut TypeTable,
        interner: &mut radix_lexer::Interner,
    ) {
        let Some(existing) = self
            .imported_interfaces
            .enum_variants
            .get(&enum_def)
            .cloned()
        else {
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
                            crate::file_interface::import_interface_type_with_identity(
                                &field.ty, types, interner, self, identity,
                            )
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
        self.imported_interfaces
            .enum_variants
            .insert(enum_def, remapped);
        let commune = nominal
            .shared_fields
            .iter()
            .filter_map(|field| {
                crate::file_interface::import_interface_type_with_identity(
                    &field.ty, types, interner, self, identity,
                )
                .ok()
                .map(|ty| CommuneField {
                    name: interner.intern(&field.name),
                    ty,
                    span: Span::default(),
                })
            })
            .collect();
        self.declarations.commune_fields.insert(enum_def, commune);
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
            let sig = match crate::file_interface::import_interface_callable_with_identity(
                &method.callable,
                types,
                interner,
                self,
                identity,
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
            let deprecated_surfaces: Vec<(LexSymbol, DeprecatedSurfaceInfo)> = locale_pack
                .zip(identity)
                .map(|(pack, identity)| {
                    pack.deprecated_library_member_surfaces(
                        identity,
                        Some(owner),
                        kind,
                        &method.name,
                    )
                    .into_iter()
                    .map(|matched| {
                        (
                            interner.intern(matched.alias),
                            DeprecatedSurfaceInfo {
                                alias: matched.alias.to_owned(),
                                replacement: matched.replacement.to_owned(),
                                retired: matched.retired,
                            },
                        )
                    })
                    .collect()
                })
                .unwrap_or_default();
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
                deprecated_surfaces,
                sig,
                axis,
                mutates_receiver: method.callable.mutates_receiver,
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
            let ty = match crate::file_interface::import_interface_type_with_identity(
                &field.ty, types, interner, self, identity,
            ) {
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
            .imported_interfaces
            .file_interfaces
            .get(&namespace)
            .filter(|interface| !interface.exports.is_empty())
        {
            if Self::file_interface_export_key(interface, member).is_some() {
                return true;
            }
            return self
                .namespaces
                .exports
                .get(&namespace)
                .is_some_and(|members| members.contains_key(&member));
        }
        self.namespaces
            .exports
            .get(&namespace)
            .is_none_or(|members| members.contains_key(&member))
    }

    /// Return whether any interface was installed under this namespace key.
    ///
    /// An empty or partially remapped interface still counts; this does not prove that a requested
    /// member exists or that a lexical module binding was introduced.
    #[must_use]
    pub fn namespace_has_file_interface(&self, namespace: LexSymbol) -> bool {
        self.imported_interfaces
            .file_interfaces
            .contains_key(&namespace)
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
        self.imported_interfaces
            .file_interfaces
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
        self.selective_imports
            .field_walk_templates
            .insert(binding, (namespace, member));
    }

    /// The `(namespace, exported_member)` pair for a selectively imported `field_walk_template`.
    #[must_use]
    pub fn selective_field_walk_template(&self, binding: DefId) -> Option<(LexSymbol, LexSymbol)> {
        self.selective_imports
            .field_walk_templates
            .get(&binding)
            .copied()
    }

    /// Record that a selective import binding names an exported `RadixLane::Air` function.
    pub fn bind_selective_air_callable(
        &mut self,
        binding: DefId,
        namespace: LexSymbol,
        member: LexSymbol,
    ) {
        self.selective_imports
            .air_callables
            .insert(binding, (namespace, member));
    }

    /// The `(namespace, exported_member)` pair for a selectively imported `RadixLane::Air` function.
    #[must_use]
    pub fn selective_air_callable(&self, binding: DefId) -> Option<(LexSymbol, LexSymbol)> {
        self.selective_imports.air_callables.get(&binding).copied()
    }

    /// Record a selectively imported function's exporter-declared `@ shader_contract` role.
    pub fn bind_selective_shader_contract_role(&mut self, binding: DefId, role: String) {
        self.selective_imports
            .shader_contract_roles
            .insert(binding, role);
    }

    /// `@ shader_contract` role of the function a selective import binding names.
    ///
    /// The role is exporter metadata, not a validated contract signature. `None` means no role was
    /// recorded for this binding.
    #[must_use]
    pub fn selective_shader_contract_role(&self, binding: DefId) -> Option<&str> {
        self.selective_imports
            .shader_contract_roles
            .get(&binding)
            .map(String::as_str)
    }

    /// Record declaration deprecation metadata on a selectively imported binding.
    pub fn bind_selective_api_deprecation(
        &mut self,
        binding: DefId,
        dep: crate::file_interface::InterfaceDeprecation,
    ) {
        self.selective_imports.api_deprecations.insert(binding, dep);
    }

    /// Declaration deprecation metadata of a selectively imported binding, if any.
    #[must_use]
    pub fn selective_api_deprecation(
        &self,
        binding: DefId,
    ) -> Option<&crate::file_interface::InterfaceDeprecation> {
        self.selective_imports.api_deprecations.get(&binding)
    }

    /// Module-level `@ faber deprecated` attached to an imported namespace's `regio`, if any.
    #[must_use]
    pub fn imported_module_deprecation(
        &self,
        namespace: LexSymbol,
    ) -> Option<&crate::file_interface::InterfaceDeprecation> {
        self.imported_interfaces
            .file_interfaces
            .get(&namespace)
            .and_then(|iface| iface.module_deprecation.as_ref())
    }

    /// Export-level `@ faber deprecated` metadata for `namespace.member`, if any.
    #[must_use]
    pub fn imported_api_deprecation(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&crate::file_interface::InterfaceDeprecation> {
        let iface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        iface.api_deprecated_exports.get(&member).or_else(|| {
            iface
                .canonical_exports
                .get(&member)
                .and_then(|primary| iface.api_deprecated_exports.get(primary))
        })
    }

    /// Member-level `@ faber deprecated` metadata for an imported nominal `owner_def_id`'s
    /// `member`, resolved strictly against the imported interface that owns `owner_def_id`.
    #[must_use]
    pub fn imported_member_api_deprecation(
        &self,
        owner_def_id: DefId,
        member: LexSymbol,
    ) -> Option<&crate::file_interface::InterfaceDeprecation> {
        if let Some((path, export_name)) = self.selective_imports.types.get(&owner_def_id) {
            let iface = self.imported_interfaces.file_interfaces.get(path)?;
            let canonical_owner = iface
                .canonical_exports
                .get(export_name)
                .copied()
                .unwrap_or(*export_name);
            return iface
                .api_deprecated_members
                .get(&(*export_name, member))
                .or_else(|| iface.api_deprecated_members.get(&(canonical_owner, member)));
        }
        for iface in self.imported_interfaces.file_interfaces.values() {
            for (export_name, export) in &iface.exports {
                let matches_def = match export {
                    ImportedFileExport::Struct(strukt) => strukt.def_id == owner_def_id,
                    ImportedFileExport::Type(ty) => ty.def_id == Some(owner_def_id),
                    ImportedFileExport::Function(..) => false,
                };
                if matches_def {
                    let canonical_owner = iface
                        .canonical_exports
                        .get(export_name)
                        .copied()
                        .unwrap_or(*export_name);
                    return iface
                        .api_deprecated_members
                        .get(&(*export_name, member))
                        .or_else(|| iface.api_deprecated_members.get(&(canonical_owner, member)));
                }
            }
        }
        None
    }

    /// Export-level `@ faber deprecated` metadata for an imported nominal `def_id`, if any.
    #[must_use]
    pub fn imported_def_api_deprecation(
        &self,
        def_id: DefId,
    ) -> Option<(LexSymbol, &crate::file_interface::InterfaceDeprecation)> {
        for iface in self.imported_interfaces.file_interfaces.values() {
            for (export_name, export) in &iface.exports {
                let matches_def = match export {
                    ImportedFileExport::Struct(strukt) => strukt.def_id == def_id,
                    ImportedFileExport::Type(ty) => ty.def_id == Some(def_id),
                    ImportedFileExport::Function(..) => false,
                };
                if matches_def
                    && let Some(dep) = iface.api_deprecated_exports.get(export_name).or_else(|| {
                        iface
                            .canonical_exports
                            .get(export_name)
                            .and_then(|primary| iface.api_deprecated_exports.get(primary))
                    })
                {
                    return Some((*export_name, dep));
                }
            }
        }
        None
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
        self.selective_imports.types.insert(binding, (path, member));
    }

    /// Resolve a selective type binding to its imported nominal identity.
    pub fn selective_import_nominal(&self, binding: DefId) -> Option<DefId> {
        let (path, member) = self.selective_imports.types.get(&binding)?;
        self.namespace_file_type(*path, *member)?;
        let interface = self.imported_interfaces.file_interfaces.get(path)?;
        let key = Self::file_interface_export_key(interface, *member)?;
        match interface.exports.get(&key)? {
            ImportedFileExport::Type(ty) => ty.def_id,
            _ => None,
        }
    }

    /// The imported type a selective import binding names, if it binds one.
    ///
    /// Returns `None` if no route was recorded, the member is absent/non-type, or visibility
    /// rejects it. Uses the source-facing type-payload lookup, which also stores const export
    /// payloads.
    #[must_use]
    pub fn selective_import_type(&self, binding: DefId) -> Option<TypeId> {
        let (path, member) = self.selective_imports.types.get(&binding)?;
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
        let (path, member) = self.selective_imports.types.get(&self.lookup(name)?)?;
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
            .imported_interfaces
            .file_interfaces
            .get(&namespace)
            .filter(|interface| !interface.exports.is_empty())
        {
            if Self::file_interface_export_key_for_canonical(interface, canonical).is_some() {
                return true;
            }
            return self
                .namespaces
                .exports
                .get(&namespace)
                .is_some_and(|members| members.contains_key(&canonical));
        }
        self.namespaces
            .exports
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let Some(interface) = self.imported_interfaces.file_interfaces.get(&namespace) else {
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let Some(interface) = self.imported_interfaces.file_interfaces.get(&namespace) else {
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
        let Some(interface) = self.imported_interfaces.file_interfaces.get(&namespace) else {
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
        let Some(interface) = self.imported_interfaces.file_interfaces.get(&namespace) else {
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        interface.field_walk_templates.get(&key)?.as_ref()
    }

    /// Record the producer identity of a selectively imported constant.
    pub fn bind_selective_constant_import(
        &mut self,
        binding: DefId,
        path: LexSymbol,
        member: LexSymbol,
    ) {
        self.selective_imports
            .constants
            .insert(binding, (path, member));
    }

    /// Read the carried scalar value of a selectively imported constant.
    pub fn selective_constant_value(&self, binding: DefId) -> Option<&InterfaceConstValue> {
        let (path, member) = self.selective_imports.constants.get(&binding)?;
        self.namespace_file_const_value_canonical(*path, *member)
    }

    /// Record the producer identity for a selectively imported function, including aliases.
    pub fn bind_selective_function_import(
        &mut self,
        binding: DefId,
        path: LexSymbol,
        member: LexSymbol,
    ) {
        self.selective_imports
            .functions
            .insert(binding, (path, member));
    }

    /// Return the producer identity of a selective function binding, if it is an import.
    #[must_use]
    pub fn selective_function_import(&self, binding: DefId) -> Option<(LexSymbol, LexSymbol)> {
        self.selective_imports.functions.get(&binding).copied()
    }

    /// Capture live helper evidence under the resolved local identity, not its alias spelling.
    pub fn bind_selective_source_helper(
        &mut self,
        binding: DefId,
        path: LexSymbol,
        member: LexSymbol,
    ) {
        if let Some(helper) = self.namespace_source_helper(path, member) {
            self.selective_imports
                .source_helpers
                .insert(binding, helper.clone());
        }
    }

    /// Live source-link proof for a selectively imported function.
    #[must_use]
    pub fn selective_source_helper(
        &self,
        binding: DefId,
    ) -> Option<&crate::file_interface::DeviceSourceHelper> {
        self.selective_imports.source_helpers.get(&binding)
    }

    /// Classify both namespace call spellings by the resolved receiver identity.
    #[must_use]
    pub fn call_namespace(&self, receiver: &radix_hir::HirExpression) -> Option<LexSymbol> {
        let radix_hir::HirExpressionKind::Path(def) = receiver.kind else {
            return None;
        };
        let symbol = self.get_symbol(def)?;
        (symbol.kind == SymbolKind::Module).then_some(symbol.name)
    }

    /// One gate for ordinary imported helpers: visibility, availability, a positive validated
    /// producer proof, and live evidence for that exact export and all of its dependencies.
    #[must_use]
    pub fn namespace_source_helper(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> Option<&crate::file_interface::DeviceSourceHelper> {
        use crate::file_interface::InterfaceEligibilityProof;
        use crate::passes::visibility_annotation::VisibilityTier;
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        let row = self.namespace_file_eligibility_contract_canonical(namespace, canonical)?;
        if self
            .namespace_export_tier(namespace, key)
            .or_else(|| self.namespace_export_tier(namespace, canonical))
            != Some(VisibilityTier::Public)
            || !matches!(
                interface.exports.get(&key),
                Some(ImportedFileExport::Function(..))
            )
            || interface.device_contracts.contains_key(&key)
            || interface
                .unavailable
                .get(&key)
                .is_some_and(|gates| gates.iter().any(|gate| gate.target.is_none()))
            || row.proof != InterfaceEligibilityProof::PureStaticV1
            || row.body != InterfaceBodyChannel::Source
        {
            return None;
        }
        interface.source_helpers.get(&key)
    }

    /// Whether the selected launch export has a usable body channel.
    pub fn namespace_has_launch_body(&self, namespace: LexSymbol, canonical: LexSymbol) -> bool {
        let Some(interface) = self.imported_interfaces.file_interfaces.get(&namespace) else {
            return false;
        };
        let Some(key) = Self::file_interface_export_key_for_canonical(interface, canonical) else {
            return false;
        };
        match interface
            .device_contracts
            .get(&key)
            .map(|contract| &contract.body)
        {
            Some(InterfaceBodyChannel::Source) => interface.source_kernels.contains(&key),
            Some(InterfaceBodyChannel::Canonical(body)) => !body.template.is_empty(),
            Some(InterfaceBodyChannel::Missing) | None => false,
        }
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        interface.device_contracts.get(&key)
    }

    /// Return the capture, purity and allocation contracts of an imported function.
    /// These are signature flags, not facts inferred from the producer's body.
    #[must_use]
    pub fn namespace_export_callable_discipline(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<(bool, bool, bool)> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, member)?;
        let export = interface.exports.get(&key)?;
        match export {
            ImportedFileExport::Function(sig, _) => {
                Some((sig.is_capturing, sig.is_pure, sig.is_static))
            }
            _ => None,
        }
    }

    /// Return whether an imported namespace function export is marked `purus` (`pure`).
    #[must_use]
    pub fn namespace_export_is_pure(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<bool> {
        self.namespace_export_callable_discipline(namespace, member)
            .map(|(_, is_pure, _)| is_pure)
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        for (&namespace, interface) in &self.imported_interfaces.file_interfaces {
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let key = Self::file_interface_export_key_for_canonical(interface, canonical)?;
        interface.unavailable.get(&key).map(Vec::as_slice)
    }

    /// Record that a selective import binding names an `@ nondum` function.
    ///
    /// Replaces the stored gate list without checking the binding or function identity. Empty lists
    /// are retained and still make `has_unavailable_bindings` true.
    pub fn bind_unavailable_import(&mut self, binding: DefId, gates: Vec<InterfaceUnavailable>) {
        self.selective_imports
            .unavailable_bindings
            .insert(binding, gates);
    }

    /// `@ nondum` gates of the function a selective import binding names.
    ///
    /// `None` means no row was recorded; `Some(&[])` is an explicitly stored empty gate list.
    /// This accessor neither evaluates target restrictions nor establishes lexical visibility.
    #[must_use]
    pub fn binding_unavailable(&self, binding: DefId) -> Option<&[InterfaceUnavailable]> {
        self.selective_imports
            .unavailable_bindings
            .get(&binding)
            .map(Vec::as_slice)
    }

    /// Whether any selective import binding names an `@ nondum` function.
    ///
    /// Checks for stored rows, including empty gate lists; does not inspect whether any gate
    /// applies to the selected target or whether its binding is currently visible.
    #[must_use]
    pub fn has_unavailable_bindings(&self) -> bool {
        !self.selective_imports.unavailable_bindings.is_empty()
    }

    /// Edge-policy obligations exported by a generic namespace function.
    ///
    /// The returned identity is a resolver-local key, never a producer
    /// `DefId`; requirement payload types have already been remapped into the
    /// consumer's arena.
    ///
    /// `None` means no obligations row was installed, the canonical member is missing, or
    /// visibility rejects it. Rows carry nonempty requirements.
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        match self.imported_interfaces.file_interfaces.get(&namespace) {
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
        self.namespaces
            .exports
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
        self.namespaces
            .declarations
            .get(&namespace)?
            .get(&member)
            .copied()
            .or_else(|| self.namespace_export_tier(namespace, member))
    }

    /// Same-package flag for `namespace`. Missing bindings are cross-package.
    #[must_use]
    pub fn namespace_same_package(&self, namespace: LexSymbol) -> bool {
        self.namespaces
            .seams
            .get(&namespace)
            .copied()
            .unwrap_or(false)
    }

    /// Record the sibling import specifier a test-section unit implicitly
    /// self-imports its program section under.
    ///
    /// `specifier` is the exact spelling of the synthesized selective import
    /// (`./<stem>`); it must match a key installed into the namespace tables by
    /// the same contract. Setting it twice keeps the last value.
    #[must_use]
    pub fn set_self_test_import(&mut self, specifier: &str, interner: &mut Interner) -> LexSymbol {
        let symbol = interner.intern(specifier);
        self.namespaces.self_test_import = Some(symbol);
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
        let namespace = self.namespaces.self_test_import?;
        // A self import is always same-file, so the only reachable rejection is
        // a module-private declaration; the dedicated issue names the test rule.
        self.namespace_member_rejection_issue(namespace, name)
            .map(|_| "test_section_module_private")
    }

    /// Structured import-seam issue when `member` exists but is not importable.
    ///
    /// Returns `None` both for admitted declarations and for missing tier metadata. This classifies
    /// visibility only; callers still check member existence and surface admission. Missing seam
    /// flags are cross-package, and no diagnostic is emitted here.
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
    pub fn file_interface_export_key(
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
        self.imported_interfaces
            .file_interfaces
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
        self.imported_interfaces
            .file_interfaces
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        self.imported_spellings_for_locale(interner, None)
    }

    /// Return qualified source spellings for imported nominal exports, projecting
    /// library-owned type and variant names through `target_pack` when provided.
    ///
    /// When `target_pack` is `Some`, synthetic/path-keyed interfaces (such as
    /// `"norma:fs"` selective-import keys or `"norma:console/..."` transitive
    /// helpers) are skipped so they never produce unparseable qualified prefixes.
    #[must_use]
    pub fn imported_spellings_for_locale(
        &self,
        interner: &radix_lexer::Interner,
        target_pack: Option<&LocalePack>,
    ) -> ImportedSpellings {
        let mut spellings = ImportedSpellings {
            by_type: FxHashMap::default(),
            by_def: FxHashMap::default(),
            by_def_pattern: FxHashMap::default(),
        };
        for (namespace, interface) in &self.imported_interfaces.file_interfaces {
            let namespace_name = interner.resolve(*namespace);
            if target_pack.is_some()
                && (namespace_name.contains(':')
                    || namespace_name.contains('/')
                    || namespace_name == crate::deprecated_io::CONSOLE_NAMESPACE)
            {
                continue;
            }
            for (member, export) in &interface.exports {
                let (export_identity, canonical_member, member_name) = if let Some(pack) =
                    target_pack
                {
                    let canonical_sym = self.imported_export_canonical_name(*namespace, *member);
                    let (export_identity, canonical_member) = reexport_context(
                        interface.identity.as_ref(),
                        interner.resolve(canonical_sym),
                    );
                    let projected = export_identity
                        .as_ref()
                        .and_then(|identity| {
                            pack.library_member_surface(
                                identity,
                                None,
                                InterfaceMemberKind::Type,
                                &canonical_member,
                            )
                        })
                        .unwrap_or(&canonical_member)
                        .to_owned();
                    (export_identity, canonical_member, projected)
                } else {
                    (
                        interface.identity.clone(),
                        interner.resolve(*member).to_owned(),
                        interner.resolve(*member).to_owned(),
                    )
                };
                self.record_imported_export_spelling(
                    namespace_name,
                    &member_name,
                    &canonical_member,
                    export_identity.as_ref(),
                    target_pack,
                    export,
                    interner,
                    &mut spellings,
                );
            }
        }
        // Selective type imports have no namespace prefix to record under the loop
        // above (their interface is keyed by import path, which the target-pack
        // guard skips as unparseable when qualified). Record the bare binding
        // spelling against the nominal identity instead, so canonical type
        // rendering (`point<Grid>`, a bare `Grid` type) resolves the imported
        // nominal instead of falling back to a synthetic `def_N` spelling.
        // Like aliased exports above, two bindings of one nominal overwrite in
        // unspecified traversal order.
        for (binding, (path, member)) in &self.selective_imports.types {
            let Some(nominal) = self.selective_import_nominal(*binding) else {
                continue;
            };
            let Some(symbol) = self.get_symbol(*binding) else {
                continue;
            };
            let spelling = interner.resolve(symbol.name).to_owned();
            spellings.by_def.insert(nominal, spelling.clone());
            if let Some(ty) = self.namespace_file_type(*path, *member) {
                spellings.by_type.insert(ty, spelling);
            }
        }
        spellings
    }

    /// Collect identity-aware provenance for imported library modules, top-level
    /// exports, and imported nominal types in this module.
    #[must_use]
    pub fn imported_library_members(
        &self,
        interner: &radix_lexer::Interner,
    ) -> ImportedLibraryMembers {
        let mut members = ImportedLibraryMembers::default();
        for (&def_id, symbol) in &self.symbols {
            if symbol.kind == SymbolKind::Module {
                members.module_bindings.insert(def_id, symbol.name);
            }
        }
        for (&namespace, interface) in &self.imported_interfaces.file_interfaces {
            let Some(interface_identity) = interface.identity.as_ref() else {
                continue;
            };
            for (&surface_sym, export) in &interface.exports {
                let canonical_sym = self.imported_export_canonical_name(namespace, surface_sym);
                let kind = match export {
                    ImportedFileExport::Function(..) => InterfaceMemberKind::Function,
                    ImportedFileExport::Struct(_) => InterfaceMemberKind::Type,
                    ImportedFileExport::Type(_) => {
                        if interface.const_members.contains(&surface_sym) {
                            InterfaceMemberKind::Const
                        } else {
                            InterfaceMemberKind::Type
                        }
                    }
                };
                let (export_identity, canonical) =
                    reexport_context(Some(interface_identity), interner.resolve(canonical_sym));
                let Some(identity) = export_identity else {
                    continue;
                };
                let entry = ImportedLibraryMemberRef {
                    identity,
                    kind,
                    canonical,
                };
                members
                    .namespace_members
                    .insert((namespace, canonical_sym), entry.clone());
                members
                    .namespace_members
                    .insert((namespace, surface_sym), entry);
            }
        }
        for (def_id, _kind, identity, canonical_name) in self.imported_nominals.identity_entries() {
            members.nominal_owners.insert(
                def_id,
                (
                    identity.clone(),
                    interner.resolve(canonical_name).to_owned(),
                ),
            );
        }
        members
    }

    /// Record qualified spellings for one imported export and, for enums, its variants.
    #[allow(clippy::too_many_arguments)]
    fn record_imported_export_spelling(
        &self,
        namespace: &str,
        member: &str,
        canonical_member: &str,
        export_identity: Option<&InterfaceLibraryIdentity>,
        target_pack: Option<&LocalePack>,
        export: &ImportedFileExport,
        interner: &radix_lexer::Interner,
        spellings: &mut ImportedSpellings,
    ) {
        let spelling = format!("{namespace}.{member}");
        match export {
            ImportedFileExport::Type(export) => {
                spellings.by_type.insert(export.ty, spelling.clone());
                let Some(def_id) = export.def_id else {
                    return;
                };
                spellings.by_def.insert(def_id, spelling);
                self.record_imported_enum_variant_spellings(
                    namespace,
                    member,
                    canonical_member,
                    export_identity,
                    target_pack,
                    def_id,
                    interner,
                    spellings,
                );
            }
            ImportedFileExport::Struct(export) => {
                spellings.by_type.insert(export.ty, spelling.clone());
                spellings.by_def.insert(export.def_id, spelling);
            }
            ImportedFileExport::Function(..) => {}
        }
    }

    /// Record two-part value spellings and three-part pattern spellings for an imported enum's variants.
    #[allow(clippy::too_many_arguments)]
    fn record_imported_enum_variant_spellings(
        &self,
        namespace: &str,
        member: &str,
        canonical_member: &str,
        export_identity: Option<&InterfaceLibraryIdentity>,
        target_pack: Option<&LocalePack>,
        enum_def: DefId,
        interner: &radix_lexer::Interner,
        spellings: &mut ImportedSpellings,
    ) {
        // Union/enum variants are first-class path values and pattern arms (`module.VARIANT`);
        // give the emitter their qualified spelling so convert re-emits them instead of the
        // `def_N` fallback. Two-part only in `by_def`: the three-part `module.Union.VARIANT`
        // spelling is not accepted in expression/call position.
        let Some(variants) = self.imported_interfaces.enum_variants.get(&enum_def) else {
            return;
        };
        for variant in variants {
            let canonical_variant = interner.resolve(variant.name);
            let variant_name = target_pack
                .zip(export_identity)
                .and_then(|(pack, identity)| {
                    pack.library_member_surface(
                        identity,
                        Some(canonical_member),
                        InterfaceMemberKind::Variant,
                        canonical_variant,
                    )
                })
                .unwrap_or(canonical_variant);
            spellings
                .by_def
                .insert(variant.def_id, format!("{namespace}.{variant_name}"));
            spellings.by_def_pattern.insert(
                variant.def_id,
                format!("{namespace}.{member}.{variant_name}"),
            );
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
        self.imported_nominals.legacy_type(kind, name)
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
        self.imported_nominals.legacy_is_ambiguous(kind, name)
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
        self.imported_nominals
            .canonical_entry(kind, identity, name)
            .map(|entry| entry.ty)
    }

    /// Iterate imported nominal definitions with their canonical home identity and name.
    /// Names belong to this resolver's interner. Order is unspecified; imports without
    /// provenance have no row, and are never matched by short name alone.
    pub fn imported_nominal_identities(
        &self,
    ) -> impl Iterator<
        Item = (
            DefId,
            InterfaceNominalKind,
            &InterfaceLibraryIdentity,
            LexSymbol,
        ),
    > {
        self.imported_nominals.identity_entries()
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
        self.imported_nominals
            .canonical_entry(kind, identity, name)
            .map(|entry| entry.def_id)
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
        self.imported_nominals
            .canonical_def_id_by_name(kind, identity, name, interner)
    }

    /// Whether this analysis has installed any canonical nominal under
    /// `identity` — i.e. the consumer imported (at least one nominal of) the
    /// home module. The package-MIR merge uses this to distinguish a module
    /// the consumer genuinely does not know (source-local defs legitimately
    /// stay) from a known module whose specific export is missing (fail-closed
    /// unknown-identity error).
    #[must_use]
    pub fn canonical_identity_known(&self, identity: &InterfaceLibraryIdentity) -> bool {
        self.imported_nominals.canonical_identity_known(identity)
    }

    /// Require both a nominal type and definition entry before reusing an imported shell.
    fn canonical_nominal_for(
        &self,
        kind: Option<InterfaceNominalKind>,
        identity: Option<&InterfaceLibraryIdentity>,
        name: LexSymbol,
    ) -> Option<(TypeId, DefId)> {
        let entry = self
            .imported_nominals
            .canonical_entry(kind?, identity, name)?;
        Some((entry.ty, entry.def_id))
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
        self.imported_interfaces
            .file_interfaces
            .values()
            .find_map(|interface| {
                interface
                    .exports
                    .values()
                    .any(|export| export_contains_def_id(export, def_id))
                    .then(|| interface.identity.clone())
                    .flatten()
            })
    }

    /// Recover nominal names and exact import keys for linked artifact bodies.
    /// The wire stores local declarations in HIR and imported declarations in
    /// file-interface exports. Neither needs a lexical binding on reload.
    pub fn restore_artifact_nominals(
        &mut self,
        hir: &radix_hir::HirModule,
        types: &TypeTable,
        interner: &mut radix_lexer::Interner,
    ) {
        use radix_hir::HirItemKind;
        for item in &hir.items {
            let (name, kind) = match &item.kind {
                HirItemKind::Struct(def) => (def.name, SymbolKind::Struct),
                HirItemKind::Enum(def) => {
                    for variant in &def.variants {
                        self.insert_variant(
                            variant.def_id,
                            item.def_id,
                            variant.name,
                            variant.span,
                        );
                    }
                    (def.name, SymbolKind::Enum)
                }

                HirItemKind::Interface(def) => (def.name, SymbolKind::Interface),
                HirItemKind::Space(def) => {
                    self.ensure_space_metadata(item.def_id);
                    for axis in &def.axes {
                        self.symbols.entry(axis.def_id).or_insert(Symbol {
                            def_id: axis.def_id,
                            name: axis.name,
                            kind: SymbolKind::SpaceAxis,
                            ty: Some(axis.ty),
                            mutable: false,
                            span: axis.span,
                        });
                        let meta = self.declarations.spaces.entry(item.def_id).or_default();
                        if !meta.axis_lookup.contains_key(&axis.name) {
                            meta.axes.push((axis.def_id, axis.name));
                            meta.axis_lookup.insert(axis.name, axis.def_id);
                        }
                    }
                    for method in &def.methods {
                        self.symbols.entry(method.def_id).or_insert(Symbol {
                            def_id: method.def_id,
                            name: method.name,
                            kind: SymbolKind::Method,
                            ty: Some(method.ret_ty),
                            mutable: false,
                            span: method.span,
                        });
                        let meta = self.declarations.spaces.entry(item.def_id).or_default();
                        if !meta.method_lookup.contains_key(&method.name) {
                            meta.methods.push((method.def_id, method.name));
                            meta.method_lookup.insert(method.name, method.def_id);
                        }
                    }
                    (def.name, SymbolKind::Space)
                }
                _ => continue,
            };
            let symbol = Symbol {
                def_id: item.def_id,
                name,
                kind,
                ty: None,
                mutable: false,
                span: item.span,
            };
            // Builtin fault families are injected into HIR with their original identities.
            // MIR lowering resolves these through the type namespace even on artifact loads.
            if item.def_id.is_builtin()
                && matches!(&item.kind, HirItemKind::Enum(_))
                && crate::builtins::faults::FaultFamilyKind::ALL
                    .into_iter()
                    .any(|family| interner.resolve(name) == family.latin())
            {
                if self.define(symbol.clone()).is_err() {
                    self.register_unbound_symbol(symbol);
                }
            } else {
                self.register_unbound_symbol(symbol);
            }
        }
        for interface in self.imported_interfaces.file_interfaces.values() {
            for (&surface, export) in &interface.exports {
                let (ty, def_id) = match export {
                    ImportedFileExport::Struct(def) => (def.ty, def.def_id),
                    ImportedFileExport::Type(ty) => {
                        let Some(def_id) = ty.def_id else { continue };
                        (ty.ty, def_id)
                    }
                    _ => continue,
                };
                let (nominal, kind) = match types.get(ty) {
                    Type::Struct(id) if *id == def_id => {
                        (InterfaceNominalKind::Struct, SymbolKind::Struct)
                    }
                    Type::Enum(id) if *id == def_id => {
                        (InterfaceNominalKind::Enum, SymbolKind::Enum)
                    }
                    Type::Interface(id) if *id == def_id => {
                        (InterfaceNominalKind::Interface, SymbolKind::Interface)
                    }
                    Type::Space(id) if *id == def_id => {
                        (InterfaceNominalKind::Space, SymbolKind::Space)
                    }
                    _ => continue,
                };
                let name = interface
                    .canonical_exports
                    .iter()
                    .find_map(|(&name, &projected)| (surface == projected).then_some(name))
                    .unwrap_or(surface);
                // Re-exported facade entries carry dotted names (e.g. `program.DataObject`)
                // under the facade's module identity; unwrap them to the child module identity
                // and unqualified nominal name so reload matches live interface installation.
                let (export_identity, canonical_member) =
                    reexport_context(interface.identity.as_ref(), interner.resolve(name));
                let name = interner.intern(&canonical_member);
                self.imported_nominals.register(
                    nominal,
                    export_identity.as_ref(),
                    name,
                    ty,
                    def_id,
                );
                self.symbols.entry(def_id).or_insert(Symbol {
                    def_id,
                    name,
                    kind,
                    ty: Some(ty),
                    mutable: false,
                    span: Span::default(),
                });
            }
        }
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
        self.imported_nominals
            .register(kind, identity, name, ty, def_id);
    }

    /// Iterate installed structs marked for JSON construction in their portable interface.
    ///
    /// Order is unspecified and aliases may yield the same definition more than once.
    pub fn imported_json_structs(&self) -> impl Iterator<Item = DefId> + '_ {
        self.imported_interfaces
            .file_interfaces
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
        self.imported_interfaces
            .file_interfaces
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
        self.imported_interfaces
            .file_interfaces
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
        self.imported_interfaces
            .file_interfaces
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
        self.imported_interfaces
            .file_interfaces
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
        self.imported_interfaces
            .file_interfaces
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
            .namespaces
            .self_test_import
            .and_then(|namespace| self.imported_interfaces.file_interfaces.get(&namespace))
            .into_iter()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) => Some(strukt.def_id),
                ImportedFileExport::Function(..) | ImportedFileExport::Type(_) => None,
            })
            .collect();
        self.imported_interfaces
            .file_interfaces
            .iter()
            .filter(|(namespace, _)| self.namespaces.self_test_import != Some(**namespace))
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
        self.imported_interfaces
            .file_interfaces
            .get(&namespace)
            .into_iter()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) => Some(Self::imported_struct_entry(strukt)),
                ImportedFileExport::Function(..) | ImportedFileExport::Type(_) => None,
            })
            .collect()
    }

    /// Available associated-size requirements of an imported contract, if transported.
    #[must_use]
    pub fn imported_contract_sizes(&self, def_id: DefId) -> Option<&[LexSymbol]> {
        self.imported_interfaces
            .contract_sizes
            .get(&def_id)
            .and_then(Option::as_deref)
    }

    /// Declaration parameter names of an imported implendum.
    ///
    /// Names retain declaration order. `None` means no imported contract row was recorded, whereas
    /// an empty slice is a recorded zero-parameter contract.
    #[must_use]
    pub fn imported_contract_type_params(&self, def_id: DefId) -> Option<&[LexSymbol]> {
        self.imported_interfaces
            .contract_type_params
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Declaration parameter names of an imported generic enum.
    ///
    /// Names retain declaration order. `None` also occurs for nongeneric imported enums because
    /// live installation records this table only for parameterized enum declarations.
    #[must_use]
    pub fn imported_enum_type_params(&self, enum_def: DefId) -> Option<&[LexSymbol]> {
        self.imported_interfaces
            .enum_type_params
            .get(&enum_def)
            .map(Vec::as_slice)
    }

    /// `@ radix contract` role of an imported implendum.
    ///
    /// `None` means no role was recorded, including for non-contract or snapshot-restored
    /// definitions. The string is stored exporter metadata, not a role validated by this query.
    #[must_use]
    pub fn imported_contract_role(&self, def_id: DefId) -> Option<&str> {
        self.imported_interfaces
            .contract_roles
            .get(&def_id)
            .map(String::as_str)
    }

    /// Comparable type-parameter flags keyed by imported nominal definition.
    #[must_use]
    pub fn imported_comparable_nominals(&self) -> &FxHashMap<DefId, Vec<bool>> {
        &self.imported_interfaces.comparable_nominals
    }

    #[must_use]
    pub fn namespace_file_function_comparable_canonical(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&[bool]> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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

    /// `@ shader_contract` role of an imported function, keyed by its post-HIR canonical name.
    ///
    /// Returns the exporter's role string (not validated here) or `None` for a missing namespace,
    /// member, or recorded role. Callers recognize the function by its resolved identity; spelling
    /// alone does not establish a contract role.
    #[must_use]
    pub fn namespace_file_shader_contract_role_canonical(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&str> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        interface
            .shader_contract_roles
            .get(&member)
            .or_else(|| {
                interface
                    .canonical_exports
                    .get(&member)
                    .and_then(|primary| interface.shader_contract_roles.get(primary))
            })
            .map(String::as_str)
    }

    #[must_use]
    pub fn namespace_file_function_unbound_size_params(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&[(usize, LexSymbol, bool)]> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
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

    /// Forwarded word-policy parameters of an imported function.
    #[must_use]
    pub fn namespace_file_function_word_policy_params(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<&[(usize, LexSymbol, radix_hir::WordPolicySlot)]> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        interface
            .word_policy_params
            .get(&member)
            .or_else(|| {
                interface
                    .canonical_exports
                    .get(&member)
                    .and_then(|primary| interface.word_policy_params.get(primary))
            })
            .map(Vec::as_slice)
    }

    /// Clone nonempty callable-member lists of imported type exports with a nominal definition.
    ///
    /// Struct methods are provided by `imported_file_structs` instead; aliases and consts
    /// without nominal definitions are omitted.
    #[must_use]
    pub fn imported_file_interfaces(&self) -> Vec<(DefId, Vec<ImportedFileInterfaceMethod>)> {
        self.imported_file_interface_surfaces()
            .into_iter()
            .filter(|(_, methods)| !methods.is_empty())
            .collect()
    }

    /// Clone imported nominal type surfaces, including those with no callable members.
    ///
    /// Order is unspecified. Function and struct exports and types without definitions are omitted.
    #[must_use]
    pub fn imported_file_interface_surfaces(
        &self,
    ) -> Vec<(DefId, Vec<ImportedFileInterfaceMethod>)> {
        self.imported_interfaces
            .file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Type(ty) => Some((ty.def_id?, ty.methods.clone())),
                ImportedFileExport::Function(..) | ImportedFileExport::Struct(_) => None,
            })
            .collect()
    }

    /// Whether an imported interface comes exclusively from the hidden deprecated-I/O
    /// `norma:console` dependency closure rather than an authored import.
    #[must_use]
    pub fn is_deprecated_io_only_interface(
        &self,
        def_id: DefId,
        interner: &radix_lexer::Interner,
    ) -> bool {
        use crate::deprecated_io::{CONSOLE, CONSOLE_NAMESPACE};
        let is_deprecated_ns = |name: &str| {
            name == CONSOLE_NAMESPACE
                || name
                    .strip_prefix(CONSOLE)
                    .is_some_and(|tail| tail.starts_with('/'))
        };
        let mut seen_deprecated = false;
        for (&ns_sym, interface) in &self.imported_interfaces.file_interfaces {
            let contains = interface.exports.values().any(|export| {
                matches!(
                    export,
                    ImportedFileExport::Type(ty) if ty.def_id == Some(def_id)
                )
            });
            if !contains {
                continue;
            }
            if is_deprecated_ns(interner.resolve(ns_sym)) {
                seen_deprecated = true;
            } else {
                return false;
            }
        }
        seen_deprecated
    }

    /// Whether an imported struct belongs to the Norma console module (`norma:console` or
    /// its hidden deprecated-I/O namespace), whose sink operations perform host console I/O.
    #[must_use]
    pub fn is_console_host_struct(&self, def_id: DefId, interner: &radix_lexer::Interner) -> bool {
        use crate::deprecated_io::{CONSOLE, CONSOLE_NAMESPACE};
        self.imported_interfaces
            .file_interfaces
            .iter()
            .any(|(&ns_sym, interface)| {
                let ns_name = interner.resolve(ns_sym);
                let is_console = ns_name == CONSOLE
                    || ns_name == CONSOLE_NAMESPACE
                    || interface.identity.as_ref().is_some_and(|id| {
                        (id.provider == "norma" || id.package.as_deref() == Some("norma"))
                            && id.module_path.len() == 1
                            && id.module_path[0] == "console"
                    });
                is_console
                    && interface.exports.values().any(|export| {
                        matches!(
                            export,
                            ImportedFileExport::Struct(strukt) if strukt.def_id == def_id
                        )
                    })
            })
    }
}
