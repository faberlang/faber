//! Read-only package closure index built on demand from analyzed modules and fact tables.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use radix_module::hir::DefId;
use radix_semantic::dependency_facts::{
    DependencyAnalysisInput, DependencyFactTable, DependencyModuleKey, DependencyOwner,
    ImportBindingKind, analyze_dependency_facts_with_presentation,
};

use super::types::ClosureOwnerKey;
use crate::analyze::{AnalyzedProgram, AnalyzedProgramNode, ModuleId};
use crate::artifact_plan::PackageId;

/// Indexed metadata for one HIR test item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct IndexedTest {
    pub(super) def_id: DefId,
    pub(super) test_name: String,
    pub(super) fn_name: String,
}

impl Ord for IndexedTest {
    fn cmp(&self, other: &Self) -> Ordering {
        self.test_name
            .cmp(&other.test_name)
            .then_with(|| self.fn_name.cmp(&other.fn_name))
            .then_with(|| self.def_id.0.cmp(&other.def_id.0))
    }
}

impl PartialOrd for IndexedTest {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Indexed namespace alias import binding in one module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct IndexedNamespaceImport {
    pub(super) binding_name: String,
    pub(super) target_module: DependencyModuleKey,
    pub(super) is_reexport: bool,
}

/// Indexed selective import binding in one module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct IndexedSelectiveImport {
    pub(super) target_module: DependencyModuleKey,
    pub(super) exported_name: String,
    pub(super) local_alias: Option<String>,
}

/// Indexed re-export declaration in one module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct IndexedReexport {
    pub(super) target_module: DependencyModuleKey,
    pub(super) exported_name: String,
    pub(super) local_def: Option<DefId>,
}

impl Ord for IndexedReexport {
    fn cmp(&self, other: &Self) -> Ordering {
        self.target_module
            .cmp(&other.target_module)
            .then_with(|| self.exported_name.cmp(&other.exported_name))
            .then_with(|| {
                self.local_def
                    .map(|d| d.0)
                    .cmp(&other.local_def.map(|d| d.0))
            })
    }
}

impl PartialOrd for IndexedReexport {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Deterministic package-level lookup index for dependency closure computation.
pub(super) struct PackageClosureIndex {
    /// `true` when built from real analyzed HIR nodes (`build`); `false` for standalone tables.
    pub(super) has_hir_nodes: bool,
    pub(super) entry_module: Option<ModuleId>,
    pub(super) tables: BTreeMap<ModuleId, DependencyFactTable>,
    pub(super) module_key_to_id: BTreeMap<DependencyModuleKey, ModuleId>,
    pub(super) module_id_to_key: BTreeMap<ModuleId, DependencyModuleKey>,
    pub(super) local_import_edges: BTreeMap<ModuleId, BTreeMap<String, ModuleId>>,
    pub(super) namespace_imports: BTreeMap<ModuleId, BTreeMap<u32, IndexedNamespaceImport>>,
    pub(super) namespace_by_name: BTreeMap<ModuleId, BTreeMap<String, IndexedNamespaceImport>>,
    pub(super) selective_imports: BTreeMap<ModuleId, BTreeMap<u32, IndexedSelectiveImport>>,
    pub(super) reexports_by_name: BTreeMap<ModuleId, BTreeMap<String, Vec<IndexedReexport>>>,
    pub(super) defs_by_name: BTreeMap<(ModuleId, String), BTreeSet<ClosureOwnerKey>>,
    pub(super) def_owner: BTreeMap<(ModuleId, u32), ClosureOwnerKey>,
    pub(super) public_exports: BTreeMap<(ModuleId, String), BTreeSet<ClosureOwnerKey>>,
    pub(super) module_export_names: BTreeMap<ModuleId, BTreeSet<String>>,
    pub(super) tests: BTreeMap<ModuleId, Vec<IndexedTest>>,
    pub(super) local_handlers_by_route: BTreeMap<String, BTreeSet<ClosureOwnerKey>>,
    pub(super) local_handlers_by_module: BTreeMap<ModuleId, BTreeSet<ClosureOwnerKey>>,
    pub(super) all_local_handlers: BTreeSet<ClosureOwnerKey>,
    pub(super) constants_by_module: BTreeMap<ModuleId, BTreeSet<ClosureOwnerKey>>,
    /// Runtime top-level constants (`konst.statica.is_none()`) with observable initializers.
    pub(super) runtime_constants_by_module: BTreeMap<ModuleId, BTreeSet<ClosureOwnerKey>>,
    pub(super) callables_by_module: BTreeMap<ModuleId, BTreeSet<ClosureOwnerKey>>,
    pub(super) declarations_by_module: BTreeMap<ModuleId, BTreeSet<ClosureOwnerKey>>,
    pub(super) owners_by_module: BTreeMap<ModuleId, BTreeSet<ClosureOwnerKey>>,
    pub(super) methods_by_name: BTreeMap<String, BTreeSet<ClosureOwnerKey>>,
    pub(super) methods_by_type_and_name: BTreeMap<(ModuleId, u32, String), ClosureOwnerKey>,
    pub(super) type_names: BTreeMap<(ModuleId, u32), String>,
    pub(super) interface_implementors: BTreeMap<(ModuleId, u32), BTreeSet<(ModuleId, u32)>>,
    /// Maps `(importing_module, local_imported_iface_def)` to canonical `(defining_module, def)`.
    pub(super) imported_interface_canonical: BTreeMap<(ModuleId, u32), (ModuleId, u32)>,
    pub(super) nested_by_parent: BTreeMap<ClosureOwnerKey, BTreeSet<ClosureOwnerKey>>,
    /// Maps `(module, nested_owner_key)` to its canonical `NestedCallable` owner key.
    pub(super) nested_by_key: BTreeMap<(ModuleId, String), ClosureOwnerKey>,
    pub(super) implicit_callbacks: BTreeSet<(ClosureOwnerKey, String)>,
    pub(super) synthetic_namespace_bindings: BTreeMap<ModuleId, BTreeSet<u32>>,
    pub(super) body_local_bindings: BTreeMap<ModuleId, BTreeSet<u32>>,
}

impl PackageClosureIndex {
    /// Build a complete read-only index from an [`AnalyzedProgram`] and optional extra tables.
    pub(super) fn build(
        package: &AnalyzedProgram,
        extra_tables: &BTreeMap<DependencyModuleKey, DependencyFactTable>,
    ) -> Self {
        let mut index = Self::empty(package.entry.clone(), true);

        for (module_id, node) in &package.nodes {
            let input = DependencyAnalysisInput {
                hir: &node.analysis.hir,
                types: &node.analysis.types,
                resolver: &node.analysis.resolver,
                libraries: &node.analysis.libraries,
                qualified_identities: &node.analysis.qualified_identities,
                package_import_identities: node.analysis.package_import_identities.as_ref(),
                interner: &node.analysis.interner,
            };
            let table =
                analyze_dependency_facts_with_presentation(&input, &node.analysis.presentation);
            index.register_module_aliases(module_id, &table.unit_module, Some(node));
            index.record_local_edges(module_id, package);
            index.index_hir_node(module_id, node);
            index.index_table(module_id, &table);
            index.tables.insert(module_id.clone(), table);
        }

        for (key, table) in extra_tables {
            let module_id = index
                .module_key_to_id
                .get(key)
                .cloned()
                .or_else(|| index.module_key_to_id.get(&table.unit_module).cloned())
                .unwrap_or_else(|| synthetic_module_id_for_key(key));
            index.register_module_aliases(&module_id, key, None);
            index.register_module_aliases(&module_id, &table.unit_module, None);
            index.index_table(&module_id, table);
            index.tables.insert(module_id, table.clone());
        }

        for (module_id, node) in &package.nodes {
            index.index_interface_implementors(module_id, node);
            index.index_implicit_callbacks(module_id, node);
        }

        index
    }

    /// Build a read-only index directly from standalone [`DependencyFactTable`]s.
    pub(super) fn from_tables(
        entry_module: Option<ModuleId>,
        tables: &BTreeMap<ModuleId, DependencyFactTable>,
    ) -> Self {
        let mut index = Self::empty(entry_module, false);
        for (module_id, table) in tables {
            index.register_module_aliases(module_id, &table.unit_module, None);
            index.index_table(module_id, table);
            index.tables.insert(module_id.clone(), table.clone());
        }
        index
    }

    fn empty(entry_module: Option<ModuleId>, has_hir_nodes: bool) -> Self {
        Self {
            has_hir_nodes,
            entry_module,
            tables: BTreeMap::new(),
            module_key_to_id: BTreeMap::new(),
            module_id_to_key: BTreeMap::new(),
            local_import_edges: BTreeMap::new(),
            namespace_imports: BTreeMap::new(),
            namespace_by_name: BTreeMap::new(),
            selective_imports: BTreeMap::new(),
            reexports_by_name: BTreeMap::new(),
            defs_by_name: BTreeMap::new(),
            def_owner: BTreeMap::new(),
            public_exports: BTreeMap::new(),
            module_export_names: BTreeMap::new(),
            tests: BTreeMap::new(),
            local_handlers_by_route: BTreeMap::new(),
            local_handlers_by_module: BTreeMap::new(),
            all_local_handlers: BTreeSet::new(),
            constants_by_module: BTreeMap::new(),
            runtime_constants_by_module: BTreeMap::new(),
            callables_by_module: BTreeMap::new(),
            declarations_by_module: BTreeMap::new(),
            owners_by_module: BTreeMap::new(),
            methods_by_name: BTreeMap::new(),
            methods_by_type_and_name: BTreeMap::new(),
            type_names: BTreeMap::new(),
            interface_implementors: BTreeMap::new(),
            imported_interface_canonical: BTreeMap::new(),
            nested_by_parent: BTreeMap::new(),
            nested_by_key: BTreeMap::new(),
            implicit_callbacks: BTreeSet::new(),
            synthetic_namespace_bindings: BTreeMap::new(),
            body_local_bindings: BTreeMap::new(),
        }
    }

    fn register_module_aliases(
        &mut self,
        module_id: &ModuleId,
        unit_key: &DependencyModuleKey,
        node: Option<&AnalyzedProgramNode>,
    ) {
        self.module_id_to_key
            .entry(module_id.clone())
            .or_insert_with(|| unit_key.clone());
        if *unit_key != DependencyModuleKey::LocalUnit {
            self.module_key_to_id
                .insert(unit_key.clone(), module_id.clone());
        }
        let pkg_key = DependencyModuleKey::Package {
            product: module_id.package.name.clone(),
            module_path: module_id.segments.clone(),
        };
        self.module_key_to_id
            .entry(pkg_key)
            .or_insert_with(|| module_id.clone());
        if let Some(node) = node {
            if let Some(identity) = &node.file_interface.identity {
                let key = DependencyModuleKey::from_interface_identity(identity);
                self.module_key_to_id
                    .entry(key)
                    .or_insert_with(|| module_id.clone());
            }
            if let Some(identity) = &node.analysis.module_identity {
                let key = DependencyModuleKey::from_interface_identity(identity);
                self.module_key_to_id
                    .entry(key)
                    .or_insert_with(|| module_id.clone());
            }
        }
    }

    fn record_local_edges(&mut self, module_id: &ModuleId, package: &AnalyzedProgram) {
        let entry = self
            .local_import_edges
            .entry(module_id.clone())
            .or_default();
        for (binding, target) in package.imports.local_edges(module_id) {
            entry.insert(binding.clone(), target.clone());
        }
    }

    pub(super) fn record_named_owner(
        &mut self,
        key: &ClosureOwnerKey,
        name: &str,
        export_set: &BTreeSet<String>,
        def_id: DefId,
    ) {
        self.owners_by_module
            .entry(key.module.clone())
            .or_default()
            .insert(key.clone());
        self.def_owner
            .insert((key.module.clone(), def_id.0), key.clone());
        self.defs_by_name
            .entry((key.module.clone(), name.to_owned()))
            .or_default()
            .insert(key.clone());
        if export_set.contains(name) {
            self.public_exports
                .entry((key.module.clone(), name.to_owned()))
                .or_default()
                .insert(key.clone());
        }
    }

    pub(super) fn record_method(
        &mut self,
        module_id: &ModuleId,
        owner_type: DefId,
        method_name: &str,
        method_key: ClosureOwnerKey,
    ) {
        if let DependencyOwner::Method { method, .. } = method_key.owner {
            self.def_owner
                .entry((module_id.clone(), method.0))
                .or_insert_with(|| method_key.clone());
        }
        self.owners_by_module
            .entry(module_id.clone())
            .or_default()
            .insert(method_key.clone());
        self.callables_by_module
            .entry(module_id.clone())
            .or_default()
            .insert(method_key.clone());
        self.methods_by_name
            .entry(method_name.to_owned())
            .or_default()
            .insert(method_key.clone());
        self.methods_by_type_and_name.insert(
            (module_id.clone(), owner_type.0, method_name.to_owned()),
            method_key,
        );
    }

    fn index_table(&mut self, module_id: &ModuleId, table: &DependencyFactTable) {
        for owner in table.rows.keys() {
            let key = ClosureOwnerKey::new(module_id.clone(), owner.clone());
            self.owners_by_module
                .entry(module_id.clone())
                .or_default()
                .insert(key.clone());
            match owner {
                DependencyOwner::Function(def_id) => {
                    self.def_owner
                        .entry((module_id.clone(), def_id.0))
                        .or_insert_with(|| key.clone());
                    self.callables_by_module
                        .entry(module_id.clone())
                        .or_default()
                        .insert(key);
                }
                DependencyOwner::Method { method, .. } => {
                    self.def_owner
                        .entry((module_id.clone(), method.0))
                        .or_insert_with(|| key.clone());
                    self.callables_by_module
                        .entry(module_id.clone())
                        .or_default()
                        .insert(key);
                }
                DependencyOwner::Constant(def_id) => {
                    self.def_owner
                        .entry((module_id.clone(), def_id.0))
                        .or_insert_with(|| key.clone());
                    self.constants_by_module
                        .entry(module_id.clone())
                        .or_default()
                        .insert(key);
                }
                DependencyOwner::Declaration(def_id) => {
                    self.def_owner
                        .entry((module_id.clone(), def_id.0))
                        .or_insert_with(|| key.clone());
                    self.declarations_by_module
                        .entry(module_id.clone())
                        .or_default()
                        .insert(key);
                }
                DependencyOwner::NestedCallable { parent, .. } => {
                    let parent_key = ClosureOwnerKey::new(module_id.clone(), (**parent).clone());
                    self.nested_by_parent
                        .entry(parent_key)
                        .or_default()
                        .insert(key.clone());
                    self.nested_by_key
                        .insert((module_id.clone(), nested_owner_key(owner)), key.clone());
                    self.callables_by_module
                        .entry(module_id.clone())
                        .or_default()
                        .insert(key);
                }
                DependencyOwner::Entry => {}
            }
        }

        for decl in &table.imports {
            match decl.binding_kind {
                ImportBindingKind::Namespace => {
                    let binding_name = decl
                        .local_alias
                        .clone()
                        .unwrap_or_else(|| decl.exported_name.clone());
                    let info = IndexedNamespaceImport {
                        binding_name: binding_name.clone(),
                        target_module: decl.source_module.clone(),
                        is_reexport: false,
                    };
                    if let Some(def_id) = decl.local_def {
                        self.namespace_imports
                            .entry(module_id.clone())
                            .or_default()
                            .insert(def_id.0, info.clone());
                    }
                    self.namespace_by_name
                        .entry(module_id.clone())
                        .or_default()
                        .insert(binding_name, info);
                }
                ImportBindingKind::Selective => {
                    if let Some(def_id) = decl.local_def {
                        self.selective_imports
                            .entry(module_id.clone())
                            .or_default()
                            .insert(
                                def_id.0,
                                IndexedSelectiveImport {
                                    target_module: decl.source_module.clone(),
                                    exported_name: decl.exported_name.clone(),
                                    local_alias: decl.local_alias.clone(),
                                },
                            );
                    }
                }
                ImportBindingKind::Reexport => {
                    let reexport = IndexedReexport {
                        target_module: decl.source_module.clone(),
                        exported_name: decl.exported_name.clone(),
                        local_def: decl.local_def,
                    };
                    self.reexports_by_name
                        .entry(module_id.clone())
                        .or_default()
                        .entry(decl.exported_name.clone())
                        .or_default()
                        .push(reexport);
                }
            }
        }

        for handler in &table.local_handlers {
            let key = ClosureOwnerKey::new(module_id.clone(), handler.owner.clone());
            self.local_handlers_by_route
                .entry(handler.route.canonical.clone())
                .or_default()
                .insert(key.clone());
            if handler.route.authored != handler.route.canonical {
                self.local_handlers_by_route
                    .entry(handler.route.authored.clone())
                    .or_default()
                    .insert(key.clone());
            }
            self.local_handlers_by_module
                .entry(module_id.clone())
                .or_default()
                .insert(key.clone());
            self.all_local_handlers.insert(key);
        }
    }
}

/// Canonical key matching `radix-semantic::dependency_facts::closures::nested_owner_key`.
pub(super) fn nested_owner_key(owner: &DependencyOwner) -> String {
    match owner {
        DependencyOwner::Function(def) => format!("fn:{}", def.0),
        DependencyOwner::Method { owner_type, method } => {
            format!("method:{}:{}", owner_type.0, method.0)
        }
        DependencyOwner::Constant(def) => format!("const:{}", def.0),
        DependencyOwner::Declaration(def) => format!("decl:{}", def.0),
        DependencyOwner::Entry => "entry".to_owned(),
        DependencyOwner::NestedCallable { parent, ordinal } => {
            format!("{}::closure:{ordinal}", nested_owner_key(parent))
        }
    }
}

/// Construct a stable synthetic [`ModuleId`] for an extra table not backed by a package node.
pub(super) fn synthetic_module_id_for_key(key: &DependencyModuleKey) -> ModuleId {
    let segments = match key {
        DependencyModuleKey::LocalUnit => Vec::new(),
        DependencyModuleKey::Package { module_path, .. }
        | DependencyModuleKey::Library { module_path, .. } => module_path.clone(),
        DependencyModuleKey::Specifier(spec) => vec![spec.clone()],
    };
    ModuleId {
        package: PackageId {
            name: key.display_key(),
            version: None,
        },
        segments,
    }
}
