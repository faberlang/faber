//! Fail-closed handling of open callables and incomplete evidence rows.

use std::collections::BTreeSet;

use radix_module::hir::DefId;
use radix_semantic::dependency_facts::{
    DependencyPhase, IncompleteEvidenceReason, OpenCallableKind, OpenCallableSet,
    OwnerDependencyRow,
};

use super::engine::ClosureBuilder;
use super::translate::{TranslatedTarget, translate_target};
use super::types::{
    AffectedRetention, ClosureOwnerKey, ReachabilityReason, TranslationProvenance,
    UncertaintyRecord, UncertaintySource,
};
use crate::analyze::ModuleId;

impl ClosureBuilder<'_> {
    pub(super) fn expand_open_callable(&mut self, from: &ClosureOwnerKey, open: &OpenCallableSet) {
        let open_kind = open_callable_kind_label(&open.kind);
        let mut retained_candidates = BTreeSet::new();

        for candidate in &open.candidates {
            for translated in translate_target(self.index, &from.module, candidate) {
                match translated {
                    TranslatedTarget::Owner { key, provenance } => {
                        retained_candidates.insert(key.clone());
                        self.mark_owner_reachable(
                            key,
                            DependencyPhase::Runtime,
                            ReachabilityReason::OpenCallableCandidate {
                                from: from.clone(),
                                kind: open_kind.clone(),
                                translation: provenance,
                                inside_handled_region: open.inside_handled_region,
                            },
                        );
                    }
                    TranslatedTarget::MissingModule { module, symbol, .. } => {
                        self.record_missing_module(
                            from,
                            module,
                            symbol,
                            "MissingOpenCallableModule",
                        );
                    }
                    TranslatedTarget::UnresolvedMemberInModule { module, member, .. } => {
                        let detail = format!(
                            "unresolved open callable candidate `{}`",
                            member.unwrap_or_default()
                        );
                        self.retain_module_owners_fail_closed(
                            UncertaintySource::Owner(from.clone()),
                            &module,
                            "UnresolvedOpenCallableCandidate",
                            &detail,
                        );
                    }
                }
            }
        }

        if !retained_candidates.is_empty() {
            self.uncertainties.insert(UncertaintyRecord {
                source: UncertaintySource::Owner(from.clone()),
                reason_label: format!("OpenCallableSet::{open_kind}"),
                affected: AffectedRetention::OpenCallableCandidates {
                    targets: retained_candidates,
                    open_kind: open_kind.clone(),
                    reason: open.reason.clone(),
                },
            });
        }

        match &open.kind {
            OpenCallableKind::InterfaceDispatch {
                interface_def,
                method_name,
            } => {
                let mut retained =
                    self.implementor_methods(&from.module, *interface_def, method_name);
                if retained.is_empty() {
                    retained = self
                        .index
                        .methods_by_name
                        .get(method_name)
                        .cloned()
                        .unwrap_or_default();
                }
                for method in &retained {
                    self.mark_owner_reachable(
                        method.clone(),
                        DependencyPhase::Runtime,
                        ReachabilityReason::OpenCallableCandidate {
                            from: from.clone(),
                            kind: open_kind.clone(),
                            translation: TranslationProvenance::MethodDispatch {
                                receiver_type: format!("interface#{}", interface_def.0),
                                method_name: method_name.clone(),
                            },
                            inside_handled_region: open.inside_handled_region,
                        },
                    );
                }
                self.uncertainties.insert(UncertaintyRecord {
                    source: UncertaintySource::Owner(from.clone()),
                    reason_label: "OpenCallableKind::InterfaceDispatch".to_owned(),
                    affected: AffectedRetention::RetainApplicableMethods {
                        method_name: method_name.clone(),
                        interface_def: Some(*interface_def),
                        retained,
                    },
                });
            }
            OpenCallableKind::AggregateReceiverDispatch { method_name, .. }
            | OpenCallableKind::TypeParamDispatch { method_name, .. }
            | OpenCallableKind::UnresolvedReceiverMethod { method_name }
            | OpenCallableKind::UnresolvedSinkMethod { method_name, .. } => {
                let retained = self
                    .index
                    .methods_by_name
                    .get(method_name)
                    .cloned()
                    .unwrap_or_default();
                for method in &retained {
                    self.mark_owner_reachable(
                        method.clone(),
                        DependencyPhase::Runtime,
                        ReachabilityReason::FailClosedUncertainty {
                            source: UncertaintySource::Owner(from.clone()),
                            detail: format!(
                                "open method dispatch for `{method_name}`: {}",
                                open.reason
                            ),
                        },
                    );
                }
                self.uncertainties.insert(UncertaintyRecord {
                    source: UncertaintySource::Owner(from.clone()),
                    reason_label: format!("OpenCallableKind::{open_kind}"),
                    affected: AffectedRetention::RetainApplicableMethods {
                        method_name: method_name.clone(),
                        interface_def: None,
                        retained,
                    },
                });
            }
            OpenCallableKind::DynamicFunctionValue { .. } => {
                let retained = self.all_callables();
                for target in &retained {
                    self.mark_owner_reachable(
                        target.clone(),
                        DependencyPhase::Runtime,
                        ReachabilityReason::FailClosedUncertainty {
                            source: UncertaintySource::Owner(from.clone()),
                            detail: format!("open dynamic function value: {}", open.reason),
                        },
                    );
                }
                self.uncertainties.insert(UncertaintyRecord {
                    source: UncertaintySource::Owner(from.clone()),
                    reason_label: "OpenCallableKind::DynamicFunctionValue".to_owned(),
                    affected: AffectedRetention::RetainCallableSet {
                        reason: open.reason.clone(),
                        retained,
                    },
                });
            }
        }
    }

    pub(super) fn apply_incomplete_reason(
        &mut self,
        from: &ClosureOwnerKey,
        row: &OwnerDependencyRow,
        reason: &IncompleteEvidenceReason,
    ) {
        match reason {
            IncompleteEvidenceReason::IndirectCall => {
                let has_dynamic_open = row
                    .open_callables
                    .iter()
                    .any(|open| matches!(open.kind, OpenCallableKind::DynamicFunctionValue { .. }));
                if !has_dynamic_open {
                    let retained = self.all_callables();
                    for target in &retained {
                        self.mark_owner_reachable(
                            target.clone(),
                            DependencyPhase::Runtime,
                            ReachabilityReason::FailClosedUncertainty {
                                source: UncertaintySource::Owner(from.clone()),
                                detail: "indirect call without closed candidate set".to_owned(),
                            },
                        );
                    }
                    self.uncertainties.insert(UncertaintyRecord {
                        source: UncertaintySource::Owner(from.clone()),
                        reason_label: "IncompleteEvidenceReason::IndirectCall".to_owned(),
                        affected: AffectedRetention::RetainCallableSet {
                            reason: "indirect call without closed candidate set".to_owned(),
                            retained,
                        },
                    });
                }
            }
            IncompleteEvidenceReason::UnresolvedMethodCall => {
                let has_open_method = row.open_callables.iter().any(|open| {
                    !matches!(open.kind, OpenCallableKind::DynamicFunctionValue { .. })
                });
                if !has_open_method {
                    let all_methods: BTreeSet<ClosureOwnerKey> = self
                        .index
                        .methods_by_name
                        .values()
                        .flat_map(|set| set.iter().cloned())
                        .collect();
                    for method in &all_methods {
                        self.mark_owner_reachable(
                            method.clone(),
                            DependencyPhase::Runtime,
                            ReachabilityReason::FailClosedUncertainty {
                                source: UncertaintySource::Owner(from.clone()),
                                detail: "unresolved method call without open callable record"
                                    .to_owned(),
                            },
                        );
                    }
                    self.uncertainties.insert(UncertaintyRecord {
                        source: UncertaintySource::Owner(from.clone()),
                        reason_label: "IncompleteEvidenceReason::UnresolvedMethodCall".to_owned(),
                        affected: AffectedRetention::RetainApplicableMethods {
                            method_name: "*".to_owned(),
                            interface_def: None,
                            retained: all_methods,
                        },
                    });
                }
            }
            IncompleteEvidenceReason::UnresolvedRouteOperand => {
                let mut unresolved_without_family = false;
                let mut recorded_any = false;
                for (route_ev, _) in row.iter_routes() {
                    if let Some(family) = &route_ev.route.leaf_family {
                        recorded_any = true;
                        self.mark_service_reachable(
                            family.clone(),
                            ReachabilityReason::FailClosedUncertainty {
                                source: UncertaintySource::Owner(from.clone()),
                                detail: format!(
                                    "unresolved operand for route `{}`; retaining family `{family}`",
                                    route_ev.route.canonical
                                ),
                            },
                        );
                        self.uncertainties.insert(UncertaintyRecord {
                            source: UncertaintySource::Owner(from.clone()),
                            reason_label: "IncompleteEvidenceReason::UnresolvedRouteOperand"
                                .to_owned(),
                            affected: AffectedRetention::RetainRouteFamily {
                                leaf_family: family.clone(),
                                canonical_route: route_ev.route.canonical.clone(),
                            },
                        });
                    } else if matches!(
                        route_ev.kind,
                        radix_semantic::dependency_facts::RouteEvidenceKind::Unresolved { .. }
                    ) {
                        unresolved_without_family = true;
                    }
                }
                if unresolved_without_family || !recorded_any {
                    self.retain_arbitrary_builtins = true;
                    self.uncertainties.insert(UncertaintyRecord {
                        source: UncertaintySource::Owner(from.clone()),
                        reason_label: "IncompleteEvidenceReason::UnresolvedRouteOperand".to_owned(),
                        affected: AffectedRetention::RetainArbitraryBuiltins {
                            reason: "unresolved route operand lacked a recognized leaf family"
                                .to_owned(),
                        },
                    });
                }
            }
            IncompleteEvidenceReason::DynamicRoute => {
                self.retain_arbitrary_builtins = true;
                self.uncertainties.insert(UncertaintyRecord {
                    source: UncertaintySource::Owner(from.clone()),
                    reason_label: "IncompleteEvidenceReason::DynamicRoute".to_owned(),
                    affected: AffectedRetention::RetainArbitraryBuiltins {
                        reason: "dynamic or unclassified route target".to_owned(),
                    },
                });
                self.retain_all_local_handlers_fail_closed(
                    from,
                    "dynamic or unclassified route target",
                );
            }
            IncompleteEvidenceReason::UnresolvedImportMember => {
                self.retain_unresolved_external_imports = true;
                self.retain_module_owners_fail_closed(
                    UncertaintySource::Owner(from.clone()),
                    &from.module,
                    "IncompleteEvidenceReason::UnresolvedImportMember",
                    "imported member lacked module/import identity metadata",
                );
            }
            IncompleteEvidenceReason::MissingTypeMetadata => {
                let retained = self
                    .index
                    .declarations_by_module
                    .get(&from.module)
                    .cloned()
                    .unwrap_or_default();
                for decl in &retained {
                    self.mark_owner_reachable(
                        decl.clone(),
                        DependencyPhase::Runtime,
                        ReachabilityReason::FailClosedUncertainty {
                            source: UncertaintySource::Owner(from.clone()),
                            detail: "missing type metadata; retaining module declarations"
                                .to_owned(),
                        },
                    );
                }
                self.uncertainties.insert(UncertaintyRecord {
                    source: UncertaintySource::Owner(from.clone()),
                    reason_label: "IncompleteEvidenceReason::MissingTypeMetadata".to_owned(),
                    affected: AffectedRetention::RetainModuleDeclarations {
                        module: from.module.clone(),
                        reason: "missing type metadata".to_owned(),
                        retained,
                    },
                });
            }
            IncompleteEvidenceReason::UnanalyzedNestedCallable => {
                let retained = self
                    .index
                    .nested_by_parent
                    .get(from)
                    .cloned()
                    .unwrap_or_default();
                for nested in &retained {
                    self.mark_owner_reachable(
                        nested.clone(),
                        DependencyPhase::Runtime,
                        ReachabilityReason::FailClosedUncertainty {
                            source: UncertaintySource::Owner(from.clone()),
                            detail: "unanalyzed nested callable".to_owned(),
                        },
                    );
                }
                self.uncertainties.insert(UncertaintyRecord {
                    source: UncertaintySource::Owner(from.clone()),
                    reason_label: "IncompleteEvidenceReason::UnanalyzedNestedCallable".to_owned(),
                    affected: AffectedRetention::RetainNestedCallables {
                        parent: from.clone(),
                        retained,
                    },
                });
            }
            IncompleteEvidenceReason::SkippedForm(form) => {
                let retained = self
                    .index
                    .owners_by_module
                    .get(&from.module)
                    .cloned()
                    .unwrap_or_default();
                for target in &retained {
                    self.mark_owner_reachable(
                        target.clone(),
                        DependencyPhase::Runtime,
                        ReachabilityReason::FailClosedUncertainty {
                            source: UncertaintySource::Owner(from.clone()),
                            detail: format!("skipped form `{form}`"),
                        },
                    );
                }
                self.uncertainties.insert(UncertaintyRecord {
                    source: UncertaintySource::Owner(from.clone()),
                    reason_label: "IncompleteEvidenceReason::SkippedForm".to_owned(),
                    affected: AffectedRetention::SkippedForm {
                        form: form.clone(),
                        retained,
                    },
                });
            }
        }
    }

    pub(super) fn retain_all_local_handlers_fail_closed(
        &mut self,
        from: &ClosureOwnerKey,
        reason: &str,
    ) {
        self.retain_all_local_handlers = true;
        let retained = self.index.all_local_handlers.clone();
        for handler in &retained {
            self.mark_owner_reachable(
                handler.clone(),
                DependencyPhase::Runtime,
                ReachabilityReason::FailClosedUncertainty {
                    source: UncertaintySource::Owner(from.clone()),
                    detail: format!("{reason}; retaining all local route handlers"),
                },
            );
        }
        self.uncertainties.insert(UncertaintyRecord {
            source: UncertaintySource::Owner(from.clone()),
            reason_label: "RetainAllLocalHandlers".to_owned(),
            affected: AffectedRetention::RetainAllLocalHandlers {
                reason: reason.to_owned(),
                retained,
            },
        });
    }

    fn implementor_methods(
        &self,
        module: &ModuleId,
        interface_def: DefId,
        method_name: &str,
    ) -> BTreeSet<ClosureOwnerKey> {
        let mut out = BTreeSet::new();
        let local_key = (module.clone(), interface_def.0);
        let canonical_key = self.index.imported_interface_canonical.get(&local_key);

        let mut collect_for = |key: &(ModuleId, u32)| {
            if let Some(impls) = self.index.interface_implementors.get(key) {
                for (impl_mod, impl_def) in impls {
                    if let Some(method) = self.index.methods_by_type_and_name.get(&(
                        impl_mod.clone(),
                        *impl_def,
                        method_name.to_owned(),
                    )) {
                        out.insert(method.clone());
                    }
                }
            }
        };

        collect_for(&local_key);
        if let Some(canonical) = canonical_key {
            collect_for(canonical);
        } else if !self
            .index
            .declarations_by_module
            .get(module)
            .is_some_and(|decls| {
                decls.contains(&ClosureOwnerKey::new(
                    module.clone(),
                    radix_semantic::dependency_facts::DependencyOwner::Declaration(interface_def),
                ))
            })
        {
            // Imported interface whose canonical defining module was not resolved in the package:
            // conservatively fall back to all matching methods across participating modules.
            if let Some(all_matching) = self.index.methods_by_name.get(method_name) {
                out.extend(all_matching.iter().cloned());
            }
        }
        out
    }

    fn all_callables(&self) -> BTreeSet<ClosureOwnerKey> {
        self.index
            .callables_by_module
            .values()
            .flat_map(|set| set.iter().cloned())
            .collect()
    }
}

fn open_callable_kind_label(kind: &OpenCallableKind) -> String {
    match kind {
        OpenCallableKind::InterfaceDispatch { .. } => "InterfaceDispatch".to_owned(),
        OpenCallableKind::AggregateReceiverDispatch { .. } => {
            "AggregateReceiverDispatch".to_owned()
        }
        OpenCallableKind::TypeParamDispatch { .. } => "TypeParamDispatch".to_owned(),
        OpenCallableKind::UnresolvedReceiverMethod { .. } => "UnresolvedReceiverMethod".to_owned(),
        OpenCallableKind::DynamicFunctionValue { .. } => "DynamicFunctionValue".to_owned(),
        OpenCallableKind::UnresolvedSinkMethod { .. } => "UnresolvedSinkMethod".to_owned(),
    }
}
