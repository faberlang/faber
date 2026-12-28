//! Import, library, re-export, and constant target resolution context.
//!
//! Built deterministically before body collection so every edge resolves
//! against ordered maps and carries module + portable + local identity.

use super::table::{DependencyFactTable, ImportBindingKind, ImportDeclarationFact};
use super::types::{DependencyEdgeKind, DependencyModuleKey, DependencyTarget, decl_kind_label};
use crate::analyzed_application::PackageImportIdentities;
use crate::file_interface::InterfaceNominalKind;
use crate::qualified_identity::QualifiedIdentityTable;
use crate::{Resolver, SymbolKind};
use radix_hir::{DefId, HirImport, HirItemKind, HirModule, LibraryItemKind, LibraryRegistry};
use radix_lexer::{Interner, Symbol};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub(super) struct NamespaceImportInfo {
    pub(super) module: DependencyModuleKey,
    pub(super) namespace_sym: Option<Symbol>,
}

#[derive(Debug, Clone)]
struct SelectiveImportInfo {
    module: DependencyModuleKey,
    exported_name: String,
    portable_key: Option<String>,
    decl_kind: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ImportedNominalInfo {
    module: DependencyModuleKey,
    decl_kind: &'static str,
    exported_name: String,
    portable_key: String,
}

/// Deterministic lookup index built before walking owner bodies.
pub(super) struct DependencyContext<'a> {
    unit_module: DependencyModuleKey,
    pub(super) resolver: &'a Resolver,
    libraries: &'a LibraryRegistry,
    qualified: &'a QualifiedIdentityTable,
    interner: &'a Interner,
    namespaces: BTreeMap<u32, NamespaceImportInfo>,
    selective: BTreeMap<u32, SelectiveImportInfo>,
    reexports: BTreeMap<(u32, String), DependencyModuleKey>,
    imported_nominals: BTreeMap<u32, ImportedNominalInfo>,
    constants: BTreeSet<u32>,
}

/// Resolved target details for a direct [`DefId`] reference or call.
pub(super) struct ResolvedDefTarget {
    pub(super) target: DependencyTarget,
    pub(super) kind: DependencyEdgeKind,
    /// Set for imported constants so both `ConstantRef` and `ImportedMemberUse`
    /// are recorded without flagging the import declaration as unused.
    pub(super) secondary_kind: Option<DependencyEdgeKind>,
}

impl<'a> DependencyContext<'a> {
    pub(super) fn build(
        unit_module: DependencyModuleKey,
        input: &super::collector::DependencyAnalysisInput<'a>,
        table: &mut DependencyFactTable,
    ) -> Self {
        let mut ctx = Self {
            unit_module,
            resolver: input.resolver,
            libraries: input.libraries,
            qualified: input.qualified_identities,
            interner: input.interner,
            namespaces: BTreeMap::new(),
            selective: BTreeMap::new(),
            reexports: BTreeMap::new(),
            imported_nominals: BTreeMap::new(),
            constants: BTreeSet::new(),
        };
        ctx.index_libraries_and_constants(input.hir);
        ctx.collect_imports(input.hir, input.package_import_identities, table);
        ctx
    }

    fn index_libraries_and_constants(&mut self, hir: &HirModule) {
        for (def_id, binding) in &self.libraries.bindings {
            let namespace_sym = self.resolver.get_symbol(*def_id).map(|sym| sym.name);
            self.namespaces.insert(
                def_id.0,
                NamespaceImportInfo {
                    module: DependencyModuleKey::from_library_identity(&binding.identity),
                    namespace_sym,
                },
            );
        }

        for ((ns_def, member), target_id) in &self.libraries.reexports {
            self.reexports.insert(
                (ns_def.0, member.clone()),
                DependencyModuleKey::Specifier(target_id.clone()),
            );
        }

        for (def_id, item) in &self.libraries.items {
            if item.kind == LibraryItemKind::Const {
                self.constants.insert(def_id.0);
            }
        }

        for item in &hir.items {
            if matches!(item.kind, HirItemKind::Constant(_)) {
                self.constants.insert(item.def_id.0);
            }
        }
        for (def_id, kind, identity, name_sym) in self.resolver.imported_nominal_identities() {
            let module = DependencyModuleKey::from_interface_identity(identity);
            let exported_name = symbol_text(self.interner, name_sym);
            let portable_key = format!("{}::{exported_name}", module.display_key());
            let info = ImportedNominalInfo {
                module,
                decl_kind: interface_nominal_kind_label(kind),
                exported_name,
                portable_key,
            };
            self.imported_nominals
                .entry(def_id.0)
                .and_modify(|cur| {
                    if info < *cur {
                        *cur = info.clone();
                    }
                })
                .or_insert(info);
        }
    }

    fn collect_imports(
        &mut self,
        hir: &HirModule,
        pkg_imports: Option<&PackageImportIdentities>,
        table: &mut DependencyFactTable,
    ) {
        for item in &hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            self.record_hir_import(pkg_imports, import, table);
        }

        // Record library bindings that were not mirrored by an explicit HirImport item.
        for (def_id, binding) in &self.libraries.bindings {
            let module = DependencyModuleKey::from_library_identity(&binding.identity);
            let specifier = module.display_key();
            let name = self.resolver.get_symbol(*def_id).map_or_else(
                || format!("binding-{}", def_id.0),
                |s| symbol_text(self.interner, s.name),
            );
            let already_recorded = table.imports.iter().any(|decl| {
                decl.binding_kind == ImportBindingKind::Namespace && decl.local_def == Some(*def_id)
            });
            if !already_recorded {
                let portable_key = self.qualified.get(*def_id).map(|q| q.display_key());
                table.imports.insert(ImportDeclarationFact {
                    source_module: module,
                    specifier,
                    binding_kind: ImportBindingKind::Namespace,
                    local_def: Some(*def_id),
                    exported_name: name,
                    local_alias: None,
                    portable_key,
                    target_native: None,
                });
            }
        }

        // Record re-exports explicitly as declarations so unused re-exports stay distinct from uses.
        for ((ns_def, member), target_module) in &self.reexports {
            let specifier = match target_module {
                DependencyModuleKey::Specifier(raw) => raw.clone(),
                other => other.display_key(),
            };
            let portable_key = Some(format!("{}::{member}", target_module.display_key()));
            table.imports.insert(ImportDeclarationFact {
                source_module: target_module.clone(),
                specifier,
                binding_kind: ImportBindingKind::Reexport,
                local_def: Some(DefId(*ns_def)),
                exported_name: member.clone(),
                local_alias: None,
                portable_key,
                target_native: None,
            });
        }
    }

    fn record_hir_import(
        &mut self,
        pkg_imports: Option<&PackageImportIdentities>,
        import: &HirImport,
        table: &mut DependencyFactTable,
    ) {
        let specifier = symbol_text(self.interner, import.path);
        let target_native = import.target.map(|sym| symbol_text(self.interner, sym));

        for import_item in &import.items {
            let raw_name = symbol_text(self.interner, import_item.name);
            let local_alias = import_item
                .alias
                .map(|alias| symbol_text(self.interner, alias));
            let bound_sym = import_item.alias.unwrap_or(import_item.name);
            let bound_name = symbol_text(self.interner, bound_sym);

            if import.selective {
                let canonical_sym = self
                    .resolver
                    .imported_export_canonical_name(import.path, import_item.name);
                let exported_name = symbol_text(self.interner, canonical_sym);
                let source_module = self.resolve_selective_module(
                    pkg_imports,
                    import.path,
                    import_item.def_id,
                    &specifier,
                );
                let qualified = self.qualified.get(import_item.def_id);
                let portable_key = qualified
                    .map(|q| q.display_key())
                    .or_else(|| Some(format!("{}::{exported_name}", source_module.display_key())));
                let decl_kind = qualified.map(|q| decl_kind_label(q.kind).to_owned());

                self.selective.insert(
                    import_item.def_id.0,
                    SelectiveImportInfo {
                        module: source_module.clone(),
                        exported_name: exported_name.clone(),
                        portable_key: portable_key.clone(),
                        decl_kind,
                    },
                );
                table.imports.insert(ImportDeclarationFact {
                    source_module,
                    specifier: specifier.clone(),
                    binding_kind: ImportBindingKind::Selective,
                    local_def: Some(import_item.def_id),
                    exported_name,
                    local_alias,
                    portable_key,
                    target_native: target_native.clone(),
                });
            } else {
                let source_module = self.resolve_namespace_module(
                    pkg_imports,
                    bound_sym,
                    &bound_name,
                    import_item.def_id,
                    &specifier,
                );
                self.namespaces.insert(
                    import_item.def_id.0,
                    NamespaceImportInfo {
                        module: source_module.clone(),
                        namespace_sym: Some(bound_sym),
                    },
                );
                let portable_key = self
                    .qualified
                    .get(import_item.def_id)
                    .map(|q| q.display_key());
                table.imports.insert(ImportDeclarationFact {
                    source_module,
                    specifier: specifier.clone(),
                    binding_kind: ImportBindingKind::Namespace,
                    local_def: Some(import_item.def_id),
                    exported_name: raw_name,
                    local_alias,
                    portable_key,
                    target_native: target_native.clone(),
                });
            }
        }
    }

    fn resolve_namespace_module(
        &self,
        pkg_imports: Option<&PackageImportIdentities>,
        bound_sym: Symbol,
        bound_name: &str,
        def_id: DefId,
        specifier: &str,
    ) -> DependencyModuleKey {
        if let Some(binding) = self.libraries.bindings.get(&def_id) {
            return DependencyModuleKey::from_library_identity(&binding.identity);
        }
        if let Some(identity) = self.resolver.namespace_file_identity(bound_sym) {
            return DependencyModuleKey::from_interface_identity(identity);
        }
        if let Some(pkg) = pkg_imports
            && let Some(segments) = pkg.imports.get(bound_name)
        {
            return DependencyModuleKey::Package {
                product: pkg.product.clone(),
                module_path: segments.clone(),
            };
        }
        DependencyModuleKey::Specifier(specifier.to_owned())
    }

    fn resolve_selective_module(
        &self,
        pkg_imports: Option<&PackageImportIdentities>,
        import_path: Symbol,
        def_id: DefId,
        specifier: &str,
    ) -> DependencyModuleKey {
        if let Some(item) = self.libraries.items.get(&def_id) {
            return DependencyModuleKey::from_library_identity(&item.identity);
        }
        if let Some(qid) = self.qualified.get(def_id) {
            return DependencyModuleKey::from_qualified_identity(qid);
        }
        if let Some(identity) = self.resolver.namespace_file_identity(import_path) {
            return DependencyModuleKey::from_interface_identity(identity);
        }
        if let Some(pkg) = pkg_imports
            && let Some(segments) = pkg.imports.get(specifier)
        {
            return DependencyModuleKey::Package {
                product: pkg.product.clone(),
                module_path: segments.clone(),
            };
        }
        DependencyModuleKey::Specifier(specifier.to_owned())
    }

    pub(super) fn namespace_info(&self, def_id: DefId) -> Option<NamespaceImportInfo> {
        if let Some(info) = self.namespaces.get(&def_id.0) {
            return Some(info.clone());
        }
        let symbol = self.resolver.get_symbol(def_id)?;
        if symbol.kind != SymbolKind::Module {
            return None;
        }
        let module = self
            .resolver
            .namespace_file_identity(symbol.name)
            .map_or_else(
                || DependencyModuleKey::Specifier(symbol_text(self.interner, symbol.name)),
                DependencyModuleKey::from_interface_identity,
            );
        Some(NamespaceImportInfo {
            module,
            namespace_sym: Some(symbol.name),
        })
    }

    pub(super) fn is_local_callable_binding(&self, def_id: DefId) -> bool {
        if self.constants.contains(&def_id.0)
            || self.selective.contains_key(&def_id.0)
            || self.libraries.items.contains_key(&def_id)
        {
            return false;
        }
        self.resolver
            .get_symbol(def_id)
            .is_some_and(|sym| matches!(sym.kind, SymbolKind::Local | SymbolKind::Param))
    }

    pub(super) fn resolve_def_target(&self, def_id: DefId) -> ResolvedDefTarget {
        if let Some(sel) = self.selective.get(&def_id.0) {
            let (kind, secondary_kind) = if self.constants.contains(&def_id.0) {
                (
                    DependencyEdgeKind::ConstantRef,
                    Some(DependencyEdgeKind::ImportedMemberUse),
                )
            } else {
                (DependencyEdgeKind::ImportedMemberUse, None)
            };
            return ResolvedDefTarget {
                target: DependencyTarget {
                    module: sel.module.clone(),
                    local_def: Some(def_id),
                    portable_key: sel.portable_key.clone(),
                    decl_kind: sel.decl_kind.clone(),
                    member_name: Some(sel.exported_name.clone()),
                    namespace_binding: None,
                },
                kind,
                secondary_kind,
            };
        }

        if let Some(qid) = self.qualified.get(def_id) {
            let (kind, secondary_kind) = if self.constants.contains(&def_id.0) {
                (
                    DependencyEdgeKind::ConstantRef,
                    Some(DependencyEdgeKind::ImportedMemberUse),
                )
            } else {
                (DependencyEdgeKind::ImportedMemberUse, None)
            };
            return ResolvedDefTarget {
                target: DependencyTarget {
                    module: DependencyModuleKey::from_qualified_identity(qid),
                    local_def: Some(def_id),
                    portable_key: Some(qid.display_key()),
                    decl_kind: Some(decl_kind_label(qid.kind).to_owned()),
                    member_name: Some(qid.export_name.clone()),
                    namespace_binding: None,
                },
                kind,
                secondary_kind,
            };
        }

        if let Some(lib_item) = self.libraries.items.get(&def_id) {
            let module = DependencyModuleKey::from_library_identity(&lib_item.identity);
            let portable_key = format!("{}::{}", module.display_key(), lib_item.exported_name);
            let (kind, secondary_kind) = if lib_item.kind == LibraryItemKind::Const {
                (
                    DependencyEdgeKind::ConstantRef,
                    Some(DependencyEdgeKind::ImportedMemberUse),
                )
            } else {
                (DependencyEdgeKind::ImportedMemberUse, None)
            };
            return ResolvedDefTarget {
                target: DependencyTarget {
                    module,
                    local_def: Some(def_id),
                    portable_key: Some(portable_key),
                    decl_kind: None,
                    member_name: Some(lib_item.exported_name.clone()),
                    namespace_binding: None,
                },
                kind,
                secondary_kind,
            };
        }

        if let Some(nom) = self.imported_nominals.get(&def_id.0) {
            return ResolvedDefTarget {
                target: DependencyTarget {
                    module: nom.module.clone(),
                    local_def: Some(def_id),
                    portable_key: Some(nom.portable_key.clone()),
                    decl_kind: Some(nom.decl_kind.to_owned()),
                    member_name: Some(nom.exported_name.clone()),
                    namespace_binding: None,
                },
                kind: DependencyEdgeKind::ImportedMemberUse,
                secondary_kind: None,
            };
        }

        let kind = if self.constants.contains(&def_id.0) {
            DependencyEdgeKind::ConstantRef
        } else if self.resolver.variant_parent(def_id).is_some() {
            DependencyEdgeKind::VariantRef
        } else {
            DependencyEdgeKind::ValueRef
        };
        ResolvedDefTarget {
            target: DependencyTarget {
                module: self.unit_module.clone(),
                local_def: Some(def_id),
                portable_key: None,
                decl_kind: None,
                member_name: None,
                namespace_binding: None,
            },
            kind,
            secondary_kind: None,
        }
    }

    pub(super) fn resolve_namespace_member_target(
        &self,
        ns_def: DefId,
        ns_info: &NamespaceImportInfo,
        member_sym: Symbol,
    ) -> DependencyTarget {
        let canonical_sym = ns_info.namespace_sym.map_or(member_sym, |ns_sym| {
            self.resolver
                .imported_export_canonical_name(ns_sym, member_sym)
        });
        let member_name = symbol_text(self.interner, canonical_sym);
        let module = self
            .reexports
            .get(&(ns_def.0, member_name.clone()))
            .cloned()
            .unwrap_or_else(|| ns_info.module.clone());
        let local_def = ns_info
            .namespace_sym
            .and_then(|ns_sym| self.resolver.namespace_file_type_def(ns_sym, canonical_sym));
        let portable_key = Some(format!("{}::{member_name}", module.display_key()));
        DependencyTarget {
            module,
            local_def,
            portable_key,
            decl_kind: None,
            member_name: Some(member_name),
            namespace_binding: Some(ns_def),
        }
    }
}

const fn interface_nominal_kind_label(kind: InterfaceNominalKind) -> &'static str {
    match kind {
        InterfaceNominalKind::Struct => "struct",
        InterfaceNominalKind::Enum => "enum",
        InterfaceNominalKind::Interface => "interface",
        InterfaceNominalKind::Space => "space",
    }
}

fn symbol_text(interner: &Interner, sym: Symbol) -> String {
    interner
        .strings()
        .get(sym.0 as usize)
        .cloned()
        .unwrap_or_else(|| format!("sym-{}", sym.0))
}
