//! HIR declaration, test, export, interface-implementor, and callback indexing.

use std::collections::{BTreeMap, BTreeSet};

use radix_module::hir::visit::{HirVisitor, walk_program};
use radix_module::hir::{DefId, HirItemKind, HirLocal, HirParam, HirPattern};
use radix_module::lexer::Symbol;
use radix_semantic::ResolvedTensorEdgePolicy;
use radix_semantic::dependency_facts::{DependencyModuleKey, DependencyOwner};

use super::index::{IndexedTest, PackageClosureIndex};
use super::types::ClosureOwnerKey;
use crate::analyze::{AnalyzedProgramNode, ModuleId};

impl PackageClosureIndex {
    pub(super) fn index_hir_node(&mut self, module_id: &ModuleId, node: &AnalyzedProgramNode) {
        let interner = &node.analysis.interner;
        let console_defs = node.analysis.resolver.deprecated_io_console_defs(interner);
        if !console_defs.is_empty() {
            let entry = self
                .synthetic_namespace_bindings
                .entry(module_id.clone())
                .or_default();
            for def_id in console_defs {
                entry.insert(def_id.0);
            }
        }
        let export_set: BTreeSet<String> = node
            .export_names
            .iter()
            .cloned()
            .chain(node.file_interface.exports.keys().cloned())
            .collect();
        self.module_export_names
            .insert(module_id.clone(), export_set.clone());

        for item in &node.analysis.hir.items {
            match &item.kind {
                HirItemKind::Function(func) => {
                    let fn_name = interner.resolve(func.name).to_owned();
                    let key = ClosureOwnerKey::new(
                        module_id.clone(),
                        DependencyOwner::Function(item.def_id),
                    );
                    self.record_named_owner(&key, &fn_name, &export_set, item.def_id);
                    self.callables_by_module
                        .entry(module_id.clone())
                        .or_default()
                        .insert(key);
                    if let Some(test) = &func.test {
                        let test_name = interner.resolve(test.name).to_owned();
                        self.tests
                            .entry(module_id.clone())
                            .or_default()
                            .push(IndexedTest {
                                def_id: item.def_id,
                                test_name,
                                fn_name,
                            });
                    }
                }
                HirItemKind::Constant(konst) => {
                    let name = interner.resolve(konst.name).to_owned();
                    let key = ClosureOwnerKey::new(
                        module_id.clone(),
                        DependencyOwner::Constant(item.def_id),
                    );
                    self.record_named_owner(&key, &name, &export_set, item.def_id);
                    self.constants_by_module
                        .entry(module_id.clone())
                        .or_default()
                        .insert(key);
                }
                HirItemKind::Struct(strukt) => {
                    let type_name = interner.resolve(strukt.name).to_owned();
                    self.record_decl(module_id, item.def_id, &type_name, &export_set);
                    for method in &strukt.methods {
                        let method_name = interner.resolve(method.func.name).to_owned();
                        let method_key = ClosureOwnerKey::new(
                            module_id.clone(),
                            DependencyOwner::Method {
                                owner_type: item.def_id,
                                method: method.def_id,
                            },
                        );
                        self.record_method(module_id, item.def_id, &method_name, method_key);
                    }
                }
                HirItemKind::Space(space) => {
                    let type_name = interner.resolve(space.name).to_owned();
                    self.record_decl(module_id, item.def_id, &type_name, &export_set);
                    for method in &space.methods {
                        let method_name = interner.resolve(method.name).to_owned();
                        let method_key = ClosureOwnerKey::new(
                            module_id.clone(),
                            DependencyOwner::Method {
                                owner_type: item.def_id,
                                method: method.def_id,
                            },
                        );
                        self.record_method(module_id, item.def_id, &method_name, method_key);
                    }
                }
                HirItemKind::Enum(enm) => {
                    let name = interner.resolve(enm.name).to_owned();
                    self.record_decl(module_id, item.def_id, &name, &export_set);
                }
                HirItemKind::Interface(iface) => {
                    let name = interner.resolve(iface.name).to_owned();
                    self.record_decl(module_id, item.def_id, &name, &export_set);
                }
                HirItemKind::TypeAlias(alias) => {
                    let name = interner.resolve(alias.name).to_owned();
                    self.record_decl(module_id, item.def_id, &name, &export_set);
                }
                HirItemKind::Schema(schema) => {
                    let name = interner.resolve(schema.name).to_owned();
                    self.record_decl(module_id, item.def_id, &name, &export_set);
                }
                HirItemKind::Import(_) => {}
            }
        }

        if let Some(tests) = self.tests.get_mut(module_id) {
            tests.sort();
        }

        struct LocalBindingCollector {
            locals: BTreeSet<u32>,
        }
        impl HirVisitor for LocalBindingCollector {
            fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
                self.locals.insert(def_id.0);
            }
            fn visit_param(&mut self, param: &HirParam) {
                self.locals.insert(param.def_id.0);
                if let Some(default) = &param.default {
                    self.visit_expr(default);
                }
            }
            fn visit_local(&mut self, local: &HirLocal) {
                self.locals.insert(local.def_id.0);
                if let Some(init) = &local.init {
                    self.visit_expr(init);
                }
            }
            fn visit_pattern(&mut self, pattern: &HirPattern) {
                radix_module::hir::visit::walk_pattern(self, pattern);
            }
        }
        let mut collector = LocalBindingCollector {
            locals: BTreeSet::new(),
        };
        walk_program(&mut collector, &node.analysis.hir);
        if !collector.locals.is_empty() {
            self.body_local_bindings
                .insert(module_id.clone(), collector.locals);
        }
    }

    fn record_decl(
        &mut self,
        module_id: &ModuleId,
        def_id: DefId,
        name: &str,
        export_set: &BTreeSet<String>,
    ) {
        let key = ClosureOwnerKey::new(module_id.clone(), DependencyOwner::Declaration(def_id));
        self.type_names
            .insert((module_id.clone(), def_id.0), name.to_owned());
        self.record_named_owner(&key, name, export_set, def_id);
        self.declarations_by_module
            .entry(module_id.clone())
            .or_default()
            .insert(key);
    }

    pub(super) fn index_interface_implementors(
        &mut self,
        module_id: &ModuleId,
        node: &AnalyzedProgramNode,
    ) {
        let imported_interfaces: BTreeMap<u32, (ModuleId, String)> = node
            .analysis
            .resolver
            .imported_nominal_identities()
            .into_iter()
            .filter_map(|(def_id, _, identity, name_sym)| {
                let key = DependencyModuleKey::from_interface_identity(identity);
                let target_mod = self.module_key_to_id.get(&key)?.clone();
                let name = node.analysis.interner.resolve(name_sym).to_owned();
                Some((def_id.0, (target_mod, name)))
            })
            .collect();

        for item in &node.analysis.hir.items {
            let HirItemKind::Struct(strukt) = &item.kind else {
                continue;
            };
            for contract in &strukt.implements {
                self.interface_implementors
                    .entry((module_id.clone(), contract.contract.0))
                    .or_default()
                    .insert((module_id.clone(), item.def_id.0));
                if let Some((iface_mod, iface_name)) = imported_interfaces.get(&contract.contract.0)
                    && let Some(owners) = self
                        .defs_by_name
                        .get(&(iface_mod.clone(), iface_name.clone()))
                {
                    for owner in owners {
                        if let DependencyOwner::Declaration(iface_def) = owner.owner {
                            self.interface_implementors
                                .entry((iface_mod.clone(), iface_def.0))
                                .or_default()
                                .insert((module_id.clone(), item.def_id.0));
                        }
                    }
                }
            }
        }
    }

    pub(super) fn index_implicit_callbacks(
        &mut self,
        module_id: &ModuleId,
        node: &AnalyzedProgramNode,
    ) {
        for provider in &node.analysis.tensor_edge_policies.provider_impls {
            let ResolvedTensorEdgePolicy::Custom {
                policy_def,
                remap,
                transform,
            } = provider.policy
            else {
                continue;
            };
            let remap_owner = self
                .def_owner
                .get(&(module_id.clone(), remap.0))
                .cloned()
                .unwrap_or_else(|| {
                    ClosureOwnerKey::new(
                        module_id.clone(),
                        DependencyOwner::Method {
                            owner_type: policy_def,
                            method: remap,
                        },
                    )
                });
            self.implicit_callbacks
                .insert((remap_owner, "remap".to_owned()));
            if let Some(transform_def) = transform {
                let transform_owner = self
                    .def_owner
                    .get(&(module_id.clone(), transform_def.0))
                    .cloned()
                    .unwrap_or_else(|| {
                        ClosureOwnerKey::new(
                            module_id.clone(),
                            DependencyOwner::Method {
                                owner_type: policy_def,
                                method: transform_def,
                            },
                        )
                    });
                self.implicit_callbacks
                    .insert((transform_owner, "transform".to_owned()));
            }
        }
    }
}
