//! Route evidence expansion for package dependency closure queries.

use radix_semantic::dependency_facts::{
    DependencyPhase, RouteEvidence, RouteEvidenceKind, RouteOperandRole, RouteOperandValue,
};

use super::engine::ClosureBuilder;
use super::types::{ClosureOwnerKey, ReachabilityReason};

impl ClosureBuilder<'_> {
    pub(super) fn expand_route_evidence(
        &mut self,
        from: &ClosureOwnerKey,
        route_ev: &RouteEvidence,
        inside_handled_region: bool,
    ) {
        match &route_ev.kind {
            RouteEvidenceKind::BuiltinOperation => {
                let reason = ReachabilityReason::RouteDemand {
                    from: from.clone(),
                    route: route_ev.route.canonical.clone(),
                    leaf_family: route_ev.route.leaf_family.clone(),
                    kind: "builtin".to_owned(),
                    inside_handled_region,
                };
                self.mark_route_reachable(route_ev.route.canonical.clone(), reason.clone());
                if let Some(family) = &route_ev.route.leaf_family {
                    self.mark_service_reachable(family.clone(), reason);
                }
            }
            RouteEvidenceKind::StaticHandlerLookup { dynamic_target, .. } => {
                let mut matched_literal = false;
                let mut saw_dynamic = *dynamic_target;
                for op in &route_ev.operands {
                    if op.role != RouteOperandRole::LocalHandlerTarget {
                        continue;
                    }
                    match &op.value {
                        RouteOperandValue::LiteralString(target) => {
                            matched_literal = true;
                            if let Some(handlers) =
                                self.index.local_handlers_by_route.get(target).cloned()
                            {
                                for handler in handlers {
                                    self.mark_owner_reachable(
                                        handler,
                                        DependencyPhase::Runtime,
                                        ReachabilityReason::RouteDemand {
                                            from: from.clone(),
                                            route: target.clone(),
                                            leaf_family: None,
                                            kind: "static_handler_lookup".to_owned(),
                                            inside_handled_region,
                                        },
                                    );
                                }
                            }
                        }
                        RouteOperandValue::Dynamic | RouteOperandValue::Missing => {
                            saw_dynamic = true;
                        }
                    }
                }
                if saw_dynamic || !matched_literal {
                    self.retain_all_local_handlers_fail_closed(
                        from,
                        "dynamic static-handler lookup",
                    );
                }
            }
            RouteEvidenceKind::ScopedExternalDestination => {
                let reason = ReachabilityReason::RouteDemand {
                    from: from.clone(),
                    route: route_ev.route.canonical.clone(),
                    leaf_family: route_ev.route.leaf_family.clone(),
                    kind: "scoped_external".to_owned(),
                    inside_handled_region,
                };
                self.mark_route_reachable(route_ev.route.canonical.clone(), reason.clone());
                let mut matched_handlers = std::collections::BTreeSet::new();
                if let Some(handlers) = self
                    .index
                    .local_handlers_by_route
                    .get(&route_ev.route.canonical)
                {
                    matched_handlers.extend(handlers.iter().cloned());
                }
                if route_ev.route.authored != route_ev.route.canonical
                    && let Some(handlers) = self
                        .index
                        .local_handlers_by_route
                        .get(&route_ev.route.authored)
                {
                    matched_handlers.extend(handlers.iter().cloned());
                }
                for handler in matched_handlers {
                    self.mark_owner_reachable(handler, DependencyPhase::Runtime, reason.clone());
                }
            }
            RouteEvidenceKind::Unresolved { .. } => {
                if let Some(family) = &route_ev.route.leaf_family {
                    self.mark_service_reachable(
                        family.clone(),
                        ReachabilityReason::RouteDemand {
                            from: from.clone(),
                            route: route_ev.route.canonical.clone(),
                            leaf_family: Some(family.clone()),
                            kind: "unresolved_route_operand".to_owned(),
                            inside_handled_region,
                        },
                    );
                }
            }
        }
    }
}
