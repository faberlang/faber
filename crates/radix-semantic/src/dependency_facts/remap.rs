//! Collision-safe `DefId` and module-identity remapping for [`DependencyFactTable`].
//!
//! Cross-module targets keep their owning [`DependencyModuleKey`], so colliding
//! local numeric [`DefId`]s from different modules never merge. When two distinct
//! old owners or distinct old targets map onto the same destination after a
//! caller-supplied remap, their rows merge conservatively and record explicit
//! [`IncompleteEvidenceReason::SkippedForm`] markers so omission fails closed.

use super::routes::{HostContractFact, LocalHandlerDeclaration, RouteEvidence};
use super::table::{
    DependencyFactTable, ImportDeclarationFact, NestedCallableMetadata, OpenCallableKind,
    OpenCallableSet,
};
use super::type_refs::TypeDependencyFact;
use super::types::{
    DependencyEdge, DependencyEdgeProvenance, DependencyModuleKey, DependencyOwner,
    DependencyTarget, EvidenceStatus, IncompleteEvidenceReason, OwnerDependencyRow,
};
use radix_hir::DefId;
use std::collections::{BTreeMap, BTreeSet};

/// Explicit reason attached when two distinct owners collapse during `DefId` remapping.
pub const REMAP_OWNER_COLLISION_REASON: &str = "def_id_remap_owner_collision";
/// Explicit reason attached when two distinct targets collapse during `DefId` remapping.
pub const REMAP_TARGET_COLLISION_REASON: &str = "def_id_remap_target_collision";

/// Remap consumer-unit-local [`DefId`]s and unit identity in `table`.
///
/// Every [`DefId`] stored inside a unit's [`DependencyFactTable`] (including
/// [`DependencyTarget::local_def`], [`DependencyTarget::namespace_binding`],
/// [`ImportDeclarationFact::local_def`], and owner keys) lives in that unit's
/// local `DefId` namespace. Cross-module targets remain distinct via their
/// owning [`DependencyModuleKey`] and `portable_key`, so colliding numeric IDs
/// in distinct modules never merge. Any collision between two distinct old
/// owners or targets under `map_local_def` merges conservatively and marks the
/// row incomplete so it can never authorize omission.
#[must_use]
pub fn remap_dependency_facts(
    table: &DependencyFactTable,
    new_unit_module: DependencyModuleKey,
    map_local_def: impl Fn(DefId) -> DefId,
) -> DependencyFactTable {
    let old_unit = &table.unit_module;
    let map_module = |module: &DependencyModuleKey| {
        if module == old_unit {
            new_unit_module.clone()
        } else {
            module.clone()
        }
    };

    let mut remapped = DependencyFactTable::new(new_unit_module.clone());

    for (owner, row) in &table.rows {
        let new_owner = remap_owner(owner, &map_local_def);
        let new_row = remap_row(row, old_unit, &new_unit_module, &map_local_def);
        if let Some(existing) = remapped.rows.get_mut(&new_owner) {
            merge_rows_conservatively(existing, new_row);
            existing.mark_incomplete(IncompleteEvidenceReason::SkippedForm(
                REMAP_OWNER_COLLISION_REASON.to_owned(),
            ));
        } else {
            remapped.rows.insert(new_owner, new_row);
        }
    }

    for decl in &table.imports {
        let new_source = map_module(&decl.source_module);
        remapped.imports.insert(ImportDeclarationFact {
            source_module: new_source,
            specifier: decl.specifier.clone(),
            binding_kind: decl.binding_kind,
            local_def: decl.local_def.map(&map_local_def),
            exported_name: decl.exported_name.clone(),
            local_alias: decl.local_alias.clone(),
            portable_key: decl.portable_key.clone(),
            target_native: decl.target_native.clone(),
        });
    }

    for handler in &table.local_handlers {
        remapped.local_handlers.insert(LocalHandlerDeclaration {
            owner: remap_owner(&handler.owner, &map_local_def),
            def_id: map_local_def(handler.def_id),
            route: handler.route.clone(),
            registration: handler.registration,
            head_form: handler.head_form,
            is_async: handler.is_async,
            is_generator: handler.is_generator,
            overrides_local_external: handler.overrides_local_external,
            implements_imported_external: handler.implements_imported_external,
        });
    }

    for contract in &table.host_contracts {
        remapped.host_contracts.insert(HostContractFact {
            route: contract.route.clone(),
            origin: contract.origin,
            declaring_def: contract.declaring_def.map(&map_local_def),
            overridden_locally: contract.overridden_locally,
            is_async: contract.is_async,
            is_generator: contract.is_generator,
            has_error_channel: contract.has_error_channel,
        });
    }

    remapped
}

fn remap_owner(owner: &DependencyOwner, map_unit_def: &impl Fn(DefId) -> DefId) -> DependencyOwner {
    match owner {
        DependencyOwner::Function(id) => DependencyOwner::Function(map_unit_def(*id)),
        DependencyOwner::Method { owner_type, method } => DependencyOwner::Method {
            owner_type: map_unit_def(*owner_type),
            method: map_unit_def(*method),
        },
        DependencyOwner::Constant(id) => DependencyOwner::Constant(map_unit_def(*id)),
        DependencyOwner::Entry => DependencyOwner::Entry,
        DependencyOwner::NestedCallable { parent, ordinal } => DependencyOwner::NestedCallable {
            parent: Box::new(remap_owner(parent, map_unit_def)),
            ordinal: *ordinal,
        },
        DependencyOwner::Declaration(id) => DependencyOwner::Declaration(map_unit_def(*id)),
    }
}

fn remap_target(
    target: &DependencyTarget,
    old_unit: &DependencyModuleKey,
    new_unit: &DependencyModuleKey,
    map_local_def: &impl Fn(DefId) -> DefId,
) -> DependencyTarget {
    let new_module = if &target.module == old_unit {
        new_unit.clone()
    } else {
        target.module.clone()
    };
    // `local_def` and `namespace_binding` are always consumer-unit-local DefIds,
    // matching `ImportDeclarationFact::local_def`.
    let local_def = target.local_def.map(map_local_def);
    let namespace_binding = target.namespace_binding.map(map_local_def);
    let portable_key =
        if target.decl_kind.as_deref() == Some("nested_callable") && &target.module == old_unit {
            target
                .portable_key
                .as_deref()
                .map(|key| remap_nested_owner_key(key, map_local_def))
        } else {
            target.portable_key.clone()
        };
    DependencyTarget {
        module: new_module,
        local_def,
        portable_key,
        decl_kind: target.decl_kind.clone(),
        member_name: target.member_name.clone(),
        namespace_binding,
    }
}

/// Remap embedded numeric `DefId`s inside a `nested_owner_key` string
/// (matching `closures::nested_owner_key` formatting).
fn remap_nested_owner_key(key: &str, map_unit_def: &impl Fn(DefId) -> DefId) -> String {
    let mut parts = key.split("::");
    let Some(head) = parts.next() else {
        return key.to_owned();
    };
    let remapped_head = if let Some(raw) = head.strip_prefix("fn:") {
        raw.parse::<u32>().map_or_else(
            |_| head.to_owned(),
            |id| format!("fn:{}", map_unit_def(DefId(id)).0),
        )
    } else if let Some(raw) = head.strip_prefix("const:") {
        raw.parse::<u32>().map_or_else(
            |_| head.to_owned(),
            |id| format!("const:{}", map_unit_def(DefId(id)).0),
        )
    } else if let Some(raw) = head.strip_prefix("decl:") {
        raw.parse::<u32>().map_or_else(
            |_| head.to_owned(),
            |id| format!("decl:{}", map_unit_def(DefId(id)).0),
        )
    } else if let Some(rest) = head.strip_prefix("method:") {
        if let Some((owner_s, method_s)) = rest.split_once(':') {
            match (owner_s.parse::<u32>(), method_s.parse::<u32>()) {
                (Ok(o), Ok(m)) => format!(
                    "method:{}:{}",
                    map_unit_def(DefId(o)).0,
                    map_unit_def(DefId(m)).0
                ),
                _ => head.to_owned(),
            }
        } else {
            head.to_owned()
        }
    } else {
        head.to_owned()
    };
    let mut out = remapped_head;
    for part in parts {
        out.push_str("::");
        out.push_str(part);
    }
    out
}

fn merge_provenance(dst: &mut DependencyEdgeProvenance, src: DependencyEdgeProvenance) {
    dst.outside_handled_region |= src.outside_handled_region;
    dst.inside_handled_region |= src.inside_handled_region;
}

fn remap_row(
    row: &OwnerDependencyRow,
    old_unit: &DependencyModuleKey,
    new_unit: &DependencyModuleKey,
    map_local_def: &impl Fn(DefId) -> DefId,
) -> OwnerDependencyRow {
    let mut captured_collided = false;
    let mut out = OwnerDependencyRow {
        status: row.status.clone(),
        edges: BTreeMap::new(),
        used_namespace_bindings: BTreeSet::new(),
        routes: BTreeMap::new(),
        type_demands: BTreeSet::new(),
        open_callables: BTreeSet::new(),
        intrinsic_calls: row.intrinsic_calls.clone(),
        nested_callable: row.nested_callable.as_ref().map(|meta| {
            let orig_len = meta.captured_bindings.len();
            let mut captured: Vec<DefId> = meta
                .captured_bindings
                .iter()
                .map(|id| map_local_def(*id))
                .collect();
            captured.sort_by_key(|d| d.0);
            captured.dedup();
            if captured.len() < orig_len {
                captured_collided = true;
            }
            NestedCallableMetadata {
                parent: remap_owner(&meta.parent, map_local_def),
                ordinal: meta.ordinal,
                captured_bindings: captured,
                escapes_immediate_call: meta.escapes_immediate_call,
            }
        }),
        callable_values: BTreeMap::new(),
    };
    if captured_collided {
        out.mark_incomplete(IncompleteEvidenceReason::SkippedForm(
            REMAP_TARGET_COLLISION_REASON.to_owned(),
        ));
    }

    for (edge, prov) in &row.edges {
        let new_edge = DependencyEdge {
            target: remap_target(&edge.target, old_unit, new_unit, map_local_def),
            kind: edge.kind,
            phase: edge.phase,
        };
        if let Some(existing) = out.edges.get_mut(&new_edge) {
            merge_provenance(existing, *prov);
            out.mark_incomplete(IncompleteEvidenceReason::SkippedForm(
                REMAP_TARGET_COLLISION_REASON.to_owned(),
            ));
        } else {
            out.edges.insert(new_edge, *prov);
        }
    }

    for ns_raw in &row.used_namespace_bindings {
        out.used_namespace_bindings
            .insert(map_local_def(DefId(*ns_raw)).0);
    }
    if out.used_namespace_bindings.len() < row.used_namespace_bindings.len() {
        out.mark_incomplete(IncompleteEvidenceReason::SkippedForm(
            REMAP_TARGET_COLLISION_REASON.to_owned(),
        ));
    }

    for (route, prov) in &row.routes {
        let new_route = RouteEvidence {
            kind: route.kind.clone(),
            route: route.route.clone(),
            operands: route.operands.clone(),
        };
        out.routes
            .entry(new_route)
            .and_modify(|existing| merge_provenance(existing, *prov))
            .or_insert(*prov);
    }

    for fact in &row.type_demands {
        out.type_demands.insert(TypeDependencyFact {
            target: remap_target(&fact.target, old_unit, new_unit, map_local_def),
            role: fact.role,
            phase: fact.phase,
        });
    }
    if out.type_demands.len() < row.type_demands.len() {
        out.mark_incomplete(IncompleteEvidenceReason::SkippedForm(
            REMAP_TARGET_COLLISION_REASON.to_owned(),
        ));
    }

    for open in &row.open_callables {
        let kind = match &open.kind {
            OpenCallableKind::InterfaceDispatch {
                interface_def,
                method_name,
            } => OpenCallableKind::InterfaceDispatch {
                interface_def: map_local_def(*interface_def),
                method_name: method_name.clone(),
            },
            OpenCallableKind::AggregateReceiverDispatch { shape, method_name } => {
                OpenCallableKind::AggregateReceiverDispatch {
                    shape: shape.clone(),
                    method_name: method_name.clone(),
                }
            }
            OpenCallableKind::TypeParamDispatch {
                param_name,
                method_name,
            } => OpenCallableKind::TypeParamDispatch {
                param_name: param_name.clone(),
                method_name: method_name.clone(),
            },
            OpenCallableKind::UnresolvedReceiverMethod { method_name } => {
                OpenCallableKind::UnresolvedReceiverMethod {
                    method_name: method_name.clone(),
                }
            }
            OpenCallableKind::DynamicFunctionValue { binding } => {
                OpenCallableKind::DynamicFunctionValue {
                    binding: binding.map(map_local_def),
                }
            }
            OpenCallableKind::UnresolvedSinkMethod {
                sink_type,
                method_name,
            } => OpenCallableKind::UnresolvedSinkMethod {
                sink_type: sink_type.map(map_local_def),
                method_name: method_name.clone(),
            },
        };
        let candidates = open
            .candidates
            .iter()
            .map(|c| remap_target(c, old_unit, new_unit, map_local_def))
            .collect();
        out.open_callables.insert(OpenCallableSet {
            kind,
            reason: open.reason.clone(),
            candidates,
            inside_handled_region: open.inside_handled_region,
        });
    }
    if out.open_callables.len() < row.open_callables.len() {
        out.mark_incomplete(IncompleteEvidenceReason::SkippedForm(
            REMAP_TARGET_COLLISION_REASON.to_owned(),
        ));
    }

    for (target, prov) in &row.callable_values {
        let new_target = remap_target(target, old_unit, new_unit, map_local_def);
        if let Some(existing) = out.callable_values.get_mut(&new_target) {
            merge_provenance(existing, *prov);
            out.mark_incomplete(IncompleteEvidenceReason::SkippedForm(
                REMAP_TARGET_COLLISION_REASON.to_owned(),
            ));
        } else {
            out.callable_values.insert(new_target, *prov);
        }
    }

    out
}

fn merge_rows_conservatively(dst: &mut OwnerDependencyRow, src: OwnerDependencyRow) {
    match src.status {
        EvidenceStatus::Complete => {}
        EvidenceStatus::Incomplete(reasons) => {
            for reason in reasons {
                dst.mark_incomplete(reason);
            }
        }
    }
    for (edge, prov) in src.edges {
        dst.edges
            .entry(edge)
            .and_modify(|existing| merge_provenance(existing, prov))
            .or_insert(prov);
    }
    dst.used_namespace_bindings
        .extend(src.used_namespace_bindings);
    for (route, prov) in src.routes {
        dst.routes
            .entry(route)
            .and_modify(|existing| merge_provenance(existing, prov))
            .or_insert(prov);
    }
    dst.type_demands.extend(src.type_demands);
    dst.open_callables.extend(src.open_callables);
    dst.intrinsic_calls.extend(src.intrinsic_calls);
    if dst.nested_callable.is_none() {
        dst.nested_callable = src.nested_callable;
    }
    for (target, prov) in src.callable_values {
        dst.callable_values
            .entry(target)
            .and_modify(|existing| merge_provenance(existing, prov))
            .or_insert(prov);
    }
}
