//! Deterministic BFS worklist engine for package dependency closure queries.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use radix_semantic::dependency_facts::{
    DependencyEdgeKind, DependencyModuleKey, DependencyPhase, EvidenceStatus,
};

use super::index::PackageClosureIndex;
use super::roots::collect_roots;
use super::translate::{TranslatedTarget, translate_target};
use super::types::{
    AffectedRetention, ClosureNode, ClosureOwnerKey, ClosureRoot, ClosureRootSelection,
    NodeReachability, PackageDependencyClosure, ReachabilityReason, ReachablePhase,
    UncertaintyRecord, UncertaintySource,
};
use crate::analyze::ModuleId;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct WorkItem {
    owner: ClosureOwnerKey,
    phase: DependencyPhase,
}

/// Internal builder holding closure output sets and BFS queues.
pub(super) struct ClosureBuilder<'a> {
    pub(super) index: &'a PackageClosureIndex,
    roots: BTreeSet<ClosureRoot>,
    nodes: BTreeMap<ClosureNode, NodeReachability>,
    compile_time_owners: BTreeSet<ClosureOwnerKey>,
    runtime_owners: BTreeSet<ClosureOwnerKey>,
    reachable_modules: BTreeSet<ModuleId>,
    reachable_services: BTreeSet<String>,
    retained_routes: BTreeSet<String>,
    retained_local_handlers: BTreeSet<ClosureOwnerKey>,
    external_targets: BTreeSet<(DependencyModuleKey, Option<String>)>,
    missing_modules: BTreeSet<DependencyModuleKey>,
    pub(super) uncertainties: BTreeSet<UncertaintyRecord>,
    pub(super) retain_arbitrary_builtins: bool,
    pub(super) retain_all_local_handlers: bool,
    pub(super) retain_unresolved_external_imports: bool,
    queue: VecDeque<WorkItem>,
    expanded: BTreeSet<(ClosureOwnerKey, DependencyPhase)>,
}

/// Execute the deterministic dependency closure query over `index`.
pub(super) fn run_closure(
    index: &PackageClosureIndex,
    selection: &ClosureRootSelection,
) -> PackageDependencyClosure {
    let mut builder = ClosureBuilder {
        index,
        roots: BTreeSet::new(),
        nodes: BTreeMap::new(),
        compile_time_owners: BTreeSet::new(),
        runtime_owners: BTreeSet::new(),
        reachable_modules: BTreeSet::new(),
        reachable_services: BTreeSet::new(),
        retained_routes: BTreeSet::new(),
        retained_local_handlers: BTreeSet::new(),
        external_targets: BTreeSet::new(),
        missing_modules: BTreeSet::new(),
        uncertainties: BTreeSet::new(),
        retain_arbitrary_builtins: false,
        retain_all_local_handlers: false,
        retain_unresolved_external_imports: false,
        queue: VecDeque::new(),
        expanded: BTreeSet::new(),
    };

    for (root, owner, phase, detail) in collect_roots(index, selection) {
        builder.roots.insert(root.clone());
        builder.mark_owner_reachable(owner, phase, ReachabilityReason::Root { root, detail });
    }

    while let Some(item) = builder.queue.pop_front() {
        if !builder.expanded.insert((item.owner.clone(), item.phase)) {
            continue;
        }
        builder.expand_owner(&item.owner, item.phase);
    }

    PackageDependencyClosure {
        roots: builder.roots,
        nodes: builder.nodes,
        compile_time_owners: builder.compile_time_owners,
        runtime_owners: builder.runtime_owners,
        reachable_modules: builder.reachable_modules,
        reachable_services: builder.reachable_services,
        retained_routes: builder.retained_routes,
        retained_local_handlers: builder.retained_local_handlers,
        external_targets: builder.external_targets,
        missing_modules: builder.missing_modules,
        uncertainties: builder.uncertainties,
        retain_arbitrary_builtins: builder.retain_arbitrary_builtins,
        retain_all_local_handlers: builder.retain_all_local_handlers,
        retain_unresolved_external_imports: builder.retain_unresolved_external_imports,
    }
}

impl ClosureBuilder<'_> {
    pub(super) fn mark_owner_reachable(
        &mut self,
        owner: ClosureOwnerKey,
        phase: DependencyPhase,
        reason: ReachabilityReason,
    ) {
        let phase_changed = match phase {
            DependencyPhase::CompileTime => self.compile_time_owners.insert(owner.clone()),
            DependencyPhase::Runtime => self.runtime_owners.insert(owner.clone()),
        };

        let node = ClosureNode::Owner(owner.clone());
        let entry_phase = {
            let entry = self.nodes.entry(node).or_insert_with(|| NodeReachability {
                phase: ReachablePhase::default(),
                first_reason: reason,
            });
            entry.phase.record(phase);
            entry.phase
        };

        if self.index.all_local_handlers.contains(&owner) && phase == DependencyPhase::Runtime {
            self.retained_local_handlers.insert(owner.clone());
        }

        if self.reachable_modules.insert(owner.module.clone()) {
            self.nodes
                .entry(ClosureNode::Module(owner.module.clone()))
                .or_insert_with(|| NodeReachability {
                    phase: entry_phase,
                    first_reason: ReachabilityReason::ModuleMembership {
                        owner: owner.clone(),
                    },
                });
        } else if let Some(mod_entry) = self
            .nodes
            .get_mut(&ClosureNode::Module(owner.module.clone()))
        {
            mod_entry.phase.record(phase);
        }

        if phase_changed {
            self.queue.push_back(WorkItem { owner, phase });
        }
    }

    pub(super) fn mark_service_reachable(
        &mut self,
        leaf_family: String,
        reason: ReachabilityReason,
    ) {
        self.reachable_services.insert(leaf_family.clone());
        let entry = self
            .nodes
            .entry(ClosureNode::Service(leaf_family))
            .or_insert_with(|| NodeReachability {
                phase: ReachablePhase {
                    compile_time: false,
                    runtime: true,
                },
                first_reason: reason,
            });
        entry.phase.runtime = true;
    }

    pub(super) fn mark_route_reachable(&mut self, route: String, reason: ReachabilityReason) {
        self.retained_routes.insert(route.clone());
        let entry = self
            .nodes
            .entry(ClosureNode::Route(route))
            .or_insert_with(|| NodeReachability {
                phase: ReachablePhase {
                    compile_time: false,
                    runtime: true,
                },
                first_reason: reason,
            });
        entry.phase.runtime = true;
    }

    pub(super) fn record_missing_module(
        &mut self,
        source_owner: &ClosureOwnerKey,
        module: DependencyModuleKey,
        symbol: Option<String>,
        reason_label: &str,
    ) {
        self.missing_modules.insert(module.clone());
        self.external_targets
            .insert((module.clone(), symbol.clone()));
        let detail = match &symbol {
            Some(sym) => format!("missing module `{}` member `{sym}`", module.display_key()),
            None => format!("missing module `{}`", module.display_key()),
        };
        self.nodes
            .entry(ClosureNode::ExternalTarget {
                module: module.clone(),
                symbol: symbol.clone(),
            })
            .or_insert_with(|| NodeReachability {
                phase: ReachablePhase {
                    compile_time: false,
                    runtime: true,
                },
                first_reason: ReachabilityReason::FailClosedUncertainty {
                    source: UncertaintySource::Owner(source_owner.clone()),
                    detail,
                },
            });
        self.uncertainties.insert(UncertaintyRecord {
            source: UncertaintySource::Owner(source_owner.clone()),
            reason_label: reason_label.to_owned(),
            affected: AffectedRetention::MissingModuleEvidence {
                module,
                target_hint: symbol,
            },
        });
    }

    pub(super) fn retain_module_owners_fail_closed(
        &mut self,
        source: UncertaintySource,
        module: &ModuleId,
        reason_label: &str,
        detail: &str,
    ) -> BTreeSet<ClosureOwnerKey> {
        let retained = self
            .index
            .owners_by_module
            .get(module)
            .cloned()
            .unwrap_or_default();
        for target in &retained {
            self.mark_owner_reachable(
                target.clone(),
                DependencyPhase::Runtime,
                ReachabilityReason::FailClosedUncertainty {
                    source: source.clone(),
                    detail: detail.to_owned(),
                },
            );
        }
        self.uncertainties.insert(UncertaintyRecord {
            source,
            reason_label: reason_label.to_owned(),
            affected: AffectedRetention::RetainModuleOwners {
                module: module.clone(),
                reason: detail.to_owned(),
                retained: retained.clone(),
            },
        });
        retained
    }

    fn expand_owner(&mut self, owner: &ClosureOwnerKey, active_phase: DependencyPhase) {
        let Some(table) = self.index.tables.get(&owner.module) else {
            let key = self
                .index
                .module_id_to_key
                .get(&owner.module)
                .cloned()
                .unwrap_or_else(|| DependencyModuleKey::Package {
                    product: owner.module.package.name.clone(),
                    module_path: owner.module.segments.clone(),
                });
            self.record_missing_module(owner, key, None, "MissingModuleTable");
            return;
        };

        let Some(row) = table.get(&owner.owner) else {
            let module_retained = self
                .index
                .owners_by_module
                .get(&owner.module)
                .cloned()
                .unwrap_or_default();
            let detail =
                "missing owner row in DependencyFactTable; retaining complete module owner set";
            for target in &module_retained {
                if target != owner {
                    self.mark_owner_reachable(
                        target.clone(),
                        active_phase,
                        ReachabilityReason::FailClosedUncertainty {
                            source: UncertaintySource::Owner(owner.clone()),
                            detail: detail.to_owned(),
                        },
                    );
                }
            }
            self.uncertainties.insert(UncertaintyRecord {
                source: UncertaintySource::Owner(owner.clone()),
                reason_label: "MissingOwnerRow".to_owned(),
                affected: AffectedRetention::MissingOwnerRow {
                    owner: owner.clone(),
                    module_retained,
                },
            });
            return;
        };

        for (edge, prov) in row.iter_edges() {
            if active_phase == DependencyPhase::CompileTime
                && edge.phase == DependencyPhase::Runtime
            {
                continue;
            }
            let target_phase = if active_phase == DependencyPhase::CompileTime {
                DependencyPhase::CompileTime
            } else {
                edge.phase
            };
            for translated in translate_target(self.index, &owner.module, &edge.target) {
                self.apply_translated_edge(
                    owner,
                    translated,
                    target_phase,
                    edge.kind,
                    prov.inside_handled_region,
                );
            }
        }

        for fact in row.iter_type_demands() {
            if active_phase == DependencyPhase::CompileTime
                && fact.phase == DependencyPhase::Runtime
            {
                continue;
            }
            let target_phase = if active_phase == DependencyPhase::CompileTime {
                DependencyPhase::CompileTime
            } else {
                fact.phase
            };
            for translated in translate_target(self.index, &owner.module, &fact.target) {
                match translated {
                    TranslatedTarget::Owner { key, provenance } => {
                        self.mark_owner_reachable(
                            key,
                            target_phase,
                            ReachabilityReason::TypeDemand {
                                from: owner.clone(),
                                role: fact.role,
                                phase: target_phase,
                                translation: provenance,
                            },
                        );
                    }
                    TranslatedTarget::MissingModule { module, symbol, .. } => {
                        self.record_missing_module(owner, module, symbol, "MissingTypeModule");
                    }
                    TranslatedTarget::UnresolvedMemberInModule { module, member, .. } => {
                        let detail = format!(
                            "unresolved type member `{}` in module",
                            member.unwrap_or_default()
                        );
                        self.retain_module_owners_fail_closed(
                            UncertaintySource::Owner(owner.clone()),
                            &module,
                            "UnresolvedTypeMember",
                            &detail,
                        );
                    }
                }
            }
        }

        if active_phase != DependencyPhase::Runtime {
            // Compile-time-only owners still must fail closed on type/metadata/import uncertainty.
            if let EvidenceStatus::Incomplete(reasons) = &row.status {
                for reason in reasons {
                    if matches!(
                        reason,
                        radix_semantic::dependency_facts::IncompleteEvidenceReason::MissingTypeMetadata
                            | radix_semantic::dependency_facts::IncompleteEvidenceReason::SkippedForm(_)
                            | radix_semantic::dependency_facts::IncompleteEvidenceReason::UnresolvedImportMember
                    ) {
                        self.apply_incomplete_reason(owner, row, reason);
                    }
                }
            }
            return;
        }

        for (target, prov) in &row.callable_values {
            for translated in translate_target(self.index, &owner.module, target) {
                match translated {
                    TranslatedTarget::Owner { key, provenance } => {
                        self.mark_owner_reachable(
                            key,
                            DependencyPhase::Runtime,
                            ReachabilityReason::CallableValue {
                                from: owner.clone(),
                                translation: provenance,
                                inside_handled_region: prov.inside_handled_region,
                            },
                        );
                    }
                    TranslatedTarget::MissingModule { module, symbol, .. } => {
                        self.record_missing_module(owner, module, symbol, "MissingCallableModule");
                    }
                    TranslatedTarget::UnresolvedMemberInModule { module, member, .. } => {
                        let detail = format!(
                            "unresolved callable value `{}` in module",
                            member.unwrap_or_default()
                        );
                        self.retain_module_owners_fail_closed(
                            UncertaintySource::Owner(owner.clone()),
                            &module,
                            "UnresolvedCallableValue",
                            &detail,
                        );
                    }
                }
            }
        }

        for open in &row.open_callables {
            self.expand_open_callable(owner, open);
        }
        for (route_ev, prov) in row.iter_routes() {
            self.expand_route_evidence(owner, route_ev, prov.inside_handled_region);
        }
        if let EvidenceStatus::Incomplete(reasons) = &row.status {
            for reason in reasons {
                self.apply_incomplete_reason(owner, row, reason);
            }
        }
    }

    fn apply_translated_edge(
        &mut self,
        from: &ClosureOwnerKey,
        translated: TranslatedTarget,
        phase: DependencyPhase,
        edge_kind: DependencyEdgeKind,
        inside_handled_region: bool,
    ) {
        match translated {
            TranslatedTarget::Owner { key, provenance } => {
                self.mark_owner_reachable(
                    key,
                    phase,
                    ReachabilityReason::Edge {
                        from: from.clone(),
                        edge_kind,
                        phase,
                        translation: provenance,
                        inside_handled_region,
                    },
                );
            }
            TranslatedTarget::MissingModule { module, symbol, .. } => {
                self.record_missing_module(from, module, symbol, "MissingModuleEvidence");
            }
            TranslatedTarget::UnresolvedMemberInModule { module, member, .. } => {
                let detail = format!(
                    "unresolved member `{}` in module",
                    member.unwrap_or_default()
                );
                self.retain_module_owners_fail_closed(
                    UncertaintySource::Owner(from.clone()),
                    &module,
                    "UnresolvedImportMember",
                    &detail,
                );
            }
        }
    }
}
