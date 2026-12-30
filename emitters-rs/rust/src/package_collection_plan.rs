//! Agree on collection carriers across package-module and carried-provider edges.
//!
//! A module chooses shared collection storage as a unit. When a map or set
//! crosses a closed package edge or a uniquely resolved carried provider
//! emitted into the same crate, every participating end must choose the same
//! carrier; a clone or conversion at that edge would lose source alias identity.

use crate::import_params::{NamespaceImportLookup, collect_sibling_nominal_def_map};
use crate::loaded_adapter::ResolverSnapshotBridge;
use crate::module::RustCodegen;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirItemKind, HirModule};
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::{LoadedProvider, LoadedProviderEntry, LoadedUnit};
use radix_lexer::Interner;
use radix_types::{Type, TypeId, TypeTable};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

type ProviderId = (String, Vec<String>);

/// Planned shared-collection carrier decisions for package modules and emitted
/// carried providers.
pub(crate) struct CollectionCarrierPlan {
    pub(crate) modules: Vec<bool>,
    pub(crate) providers: BTreeMap<Vec<String>, bool>,
}

struct ProviderNode<'a> {
    graph_idx: Option<usize>,
    identity: Option<ProviderId>,
    provider: &'a LoadedProvider,
    hir: Cow<'a, HirModule>,
    external: bool,
    generates_module: bool,
    ambiguous: bool,
    initial_shared: bool,
}

struct ExternalBoundary {
    caller: usize,
    source: String,
    import_path: String,
    provider_shared: Option<bool>,
}

fn is_collection(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Map(..) | Type::Set(..) => return true,
        Type::Alias(..)
        | Type::Ref(..)
        | Type::Option(..)
        | Type::Array(..)
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::Tuple(..)
        | Type::Union(..)
        | Type::Applied(..) => {}
        _ => return false,
    }
    fn visit(ty: TypeId, types: &TypeTable, seen: &mut FxHashSet<TypeId>) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        match types.get(ty) {
            Type::Map(..) | Type::Set(..) => true,
            Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) | Type::Array(inner) => visit(*inner, types, seen),
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => visit(*element, types, seen),
            Type::Tuple(items) | Type::Union(items) => items.iter().any(|item| visit(*item, types, seen)),
            Type::Applied(base, args) => visit(*base, types, seen) || args.iter().any(|arg| matches!(arg, radix_types::AppliedArg::Type(ty) if visit(*ty, types, seen))),
            _ => false,
        }
    }
    visit(ty, types, &mut FxHashSet::default())
}

fn nominal(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    let (_, ty) = types.peel_access_marker(ty);
    match types.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => {
            nominal(*inner, types)
        }
        _ => None,
    }
}

struct Crosses<'a> {
    types: &'a TypeTable,
    imported: &'a FxHashSet<DefId>,
    owners: &'a FxHashSet<DefId>,
    found: bool,
}

impl HirVisitor for Crosses<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Field(base, _) = &expr.kind
            && expr.ty.is_some_and(|ty| is_collection(ty, self.types))
            && base
                .ty
                .and_then(|ty| nominal(ty, self.types))
                .is_some_and(|owner| self.owners.contains(&owner))
        {
            self.found = true;
        }
        match &expr.kind {
            HirExpressionKind::Struct(owner, _) if self.owners.contains(owner) => self.found = true,
            HirExpressionKind::Ascribe {
                target,
                entries: Some(_),
                ..
            } if nominal(*target, self.types).is_some_and(|owner| self.owners.contains(&owner)) => {
                self.found = true
            }
            _ => {}
        }
        if let HirExpressionKind::Call(callee, _, args, _) = &expr.kind {
            let imported_call = match &callee.kind {
                HirExpressionKind::Path(def) => self.imported.contains(def),
                HirExpressionKind::Field(base, _) => {
                    matches!(&base.kind, HirExpressionKind::Path(def) if self.imported.contains(def))
                }
                _ => false,
            };
            if imported_call
                && (expr.ty.is_some_and(|ty| is_collection(ty, self.types))
                    || args
                        .iter()
                        .any(|arg| arg.expr.ty.is_some_and(|ty| is_collection(ty, self.types))))
            {
                self.found = true;
            }
        }
        // Namespace calls retain MethodCall in portable HIR, even though the
        // generated Rust targets a module function rather than a method.
        if let HirExpressionKind::MethodCall(receiver, _, _, args, _) = &expr.kind
            && matches!(&receiver.kind, HirExpressionKind::Path(def) if self.imported.contains(def))
            && (expr.ty.is_some_and(|ty| is_collection(ty, self.types))
                || args
                    .iter()
                    .any(|arg| arg.expr.ty.is_some_and(|ty| is_collection(ty, self.types))))
        {
            self.found = true;
        }
        if !self.found {
            walk_expr(self, expr);
        }
    }
}

fn module_needs_shared(hir: &HirModule, interner: &Interner, types: &TypeTable) -> bool {
    let has_collections = (0..types.type_count()).any(|index| {
        matches!(
            types.get(TypeId(index as u32)),
            Type::Map(..) | Type::Set(..)
        )
    });
    if !has_collections {
        return false;
    }
    RustCodegen::new_with_types(hir, interner, types).shared_collection_requirement(hir, types)
}

fn canonical_provider_identity(provider: &str, module: &[String]) -> Option<ProviderId> {
    if provider.is_empty() || module.is_empty() || module.iter().any(String::is_empty) {
        return None;
    }
    Some((
        crate::package::canonical_provider(provider).to_owned(),
        module.to_vec(),
    ))
}

fn provider_identity_from_key(key: &str) -> Option<ProviderId> {
    let (owner, module) = key.split_once(':')?;
    let segments: Vec<String> = module
        .split([':', '/'])
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect();
    canonical_provider_identity(owner, &segments)
}

fn collection_owners_for_import(
    import: &radix_hir::HirImport,
    bridge: &ResolverSnapshotBridge<'_>,
    types: &TypeTable,
) -> FxHashSet<DefId> {
    let mut owners = FxHashSet::default();
    let mut namespaces = vec![import.path];
    namespaces.extend(
        import
            .items
            .iter()
            .map(|entry| entry.alias.unwrap_or(entry.name)),
    );
    for namespace in namespaces {
        for (owner, fields) in bridge.imported_file_structs_for_namespace(namespace) {
            if fields.iter().any(|field| is_collection(field.ty, types)) {
                owners.insert(owner);
            }
        }
    }
    owners
}

fn import_crosses_collection(
    hir: &HirModule,
    import: &radix_hir::HirImport,
    types: &TypeTable,
    owners: &FxHashSet<DefId>,
) -> bool {
    let imported = import.items.iter().map(|entry| entry.def_id).collect();
    let mut visitor = Crosses {
        types,
        imported: &imported,
        owners,
        found: false,
    };
    visitor.visit_program(hir);
    visitor.found
}

#[allow(clippy::too_many_arguments)]
fn register_provider_tree<'a>(
    provider: &'a LoadedProvider,
    segments: Vec<String>,
    identity: Option<ProviderId>,
    relocations: &crate::package::NormaModuleRelocations,
    local_module_segments: &FxHashSet<Vec<String>>,
    external_plan: &BTreeMap<Vec<String>, Vec<String>>,
    seen_segments: &mut BTreeSet<Vec<String>>,
    providers: &mut BTreeMap<Vec<String>, ProviderNode<'a>>,
    shared: &mut Vec<bool>,
) {
    if segments.is_empty() {
        return;
    }
    if !seen_segments.insert(segments.clone()) {
        if let Some(existing) = providers.get_mut(&segments)
            && (identity.is_none() || existing.identity != identity)
        {
            existing.ambiguous = true;
        }
        return;
    }
    // Mirror `emit_carried_provider_recursive`: nested carried providers are
    // mounted before the parent node itself.
    for (nested_key, entry) in &provider.nested {
        let LoadedProviderEntry::Unit(nested) = entry else {
            continue;
        };
        let nested_segments =
            crate::package::nested_provider_module_segments(nested_key, relocations);
        let nested_identity = provider_identity_from_key(nested_key);
        register_provider_tree(
            nested,
            nested_segments,
            nested_identity,
            relocations,
            local_module_segments,
            external_plan,
            seen_segments,
            providers,
            shared,
        );
    }
    let external = external_plan.contains_key(&segments);
    let generates_module = crate::package::provider_generates_rust_module(provider);
    let ambiguous = identity.is_none() || local_module_segments.contains(&segments);
    let hir = provider
        .artifact
        .hir
        .without_unavailable_declarations(&provider.interner);
    let initial_shared = module_needs_shared(&hir, &provider.interner, &provider.types);
    let graph_idx = (!external && generates_module && !ambiguous).then(|| {
        let idx = shared.len();
        shared.push(initial_shared);
        idx
    });
    providers.insert(
        segments,
        ProviderNode {
            graph_idx,
            identity,
            provider,
            hir,
            external,
            generates_module,
            ambiguous,
            initial_shared,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn resolve_provider_target(
    caller: usize,
    source: &str,
    import_path: &str,
    target_segments: &[String],
    target_identity: Option<&ProviderId>,
    providers: &BTreeMap<Vec<String>, ProviderNode<'_>>,
    edges: &mut Vec<(usize, usize)>,
    external_boundaries: &mut Vec<ExternalBoundary>,
) {
    let Some(node) = providers.get(target_segments) else {
        external_boundaries.push(ExternalBoundary {
            caller,
            source: source.to_owned(),
            import_path: import_path.to_owned(),
            provider_shared: None,
        });
        return;
    };
    if node.ambiguous
        || !node.generates_module
        || target_identity.is_none()
        || node.identity.as_ref() != target_identity
    {
        external_boundaries.push(ExternalBoundary {
            caller,
            source: source.to_owned(),
            import_path: import_path.to_owned(),
            provider_shared: None,
        });
        return;
    }
    if node.external {
        external_boundaries.push(ExternalBoundary {
            caller,
            source: source.to_owned(),
            import_path: import_path.to_owned(),
            provider_shared: Some(node.initial_shared),
        });
        return;
    }
    if let Some(target_idx) = node.graph_idx {
        edges.push((caller, target_idx));
    } else {
        external_boundaries.push(ExternalBoundary {
            caller,
            source: source.to_owned(),
            import_path: import_path.to_owned(),
            provider_shared: None,
        });
    }
}

/// Return shared-collection carrier decisions for every package module and
/// every uniquely resolved carried provider emitted into the crate.
pub(crate) fn plan(
    package: &EmitterPackage,
    units: &[LoadedUnit],
    by_source: &FxHashMap<&str, usize>,
    relocations: &crate::package::NormaModuleRelocations,
    external_plan: &BTreeMap<Vec<String>, Vec<String>>,
) -> Result<CollectionCarrierPlan, CodegenError> {
    let mut shared: Vec<bool> = units
        .iter()
        .map(|unit| module_needs_shared(&unit.artifact.hir, &unit.interner, &unit.types))
        .collect();

    let local_module_segments: FxHashSet<Vec<String>> = package
        .modules
        .iter()
        .filter(|module| package.entry.as_deref() != Some(module.source.as_str()))
        .filter(|module| !module.segments.is_empty())
        .map(|module| module.segments.clone())
        .collect();

    // Collect every mounted carried provider in exact emission order so all
    // consumers share one node and one final decision per emitted path.
    let mut seen_segments: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut providers: BTreeMap<Vec<String>, ProviderNode<'_>> = BTreeMap::new();
    for (module, unit) in package.modules.iter().zip(units) {
        for spec in &module.providers {
            let segments = crate::package::provider_module_segments(spec, relocations);
            if segments.is_empty() {
                continue;
            }
            let identity = canonical_provider_identity(&spec.provider, &spec.module);
            if !seen_segments.insert(segments.clone()) {
                if let Some(existing) = providers.get_mut(&segments)
                    && (identity.is_none() || existing.identity != identity)
                {
                    existing.ambiguous = true;
                }
                continue;
            }
            let Some(carried) = crate::package::find_carried_provider(&unit.provider_units, spec)
            else {
                continue;
            };
            // Undo the pre-insert so `register_provider_tree` runs the shared
            // mount path for this first occurrence.
            seen_segments.remove(&segments);
            register_provider_tree(
                carried,
                segments,
                identity,
                relocations,
                &local_module_segments,
                external_plan,
                &mut seen_segments,
                &mut providers,
                &mut shared,
            );
        }
    }

    let mut external_boundaries = Vec::new();
    let mut edges = Vec::new();
    for (idx, module) in package.modules.iter().enumerate() {
        let unit = &units[idx];
        let local_lookup = |import: &radix_hir::HirImport| {
            let edge = crate::package::find_local_import_edge(module, import, &unit.interner)?;
            let &target_idx = by_source.get(edge.source.as_str())?;
            let target_unit = &units[target_idx];
            Some((&target_unit.artifact.hir, &target_unit.interner))
        };
        let bridge = ResolverSnapshotBridge::new_with_local_lookup(
            &unit.artifact.resolver,
            &unit.interner,
            &unit.artifact.hir,
            &unit.provider_units,
            Some(&local_lookup),
        );
        for item in &unit.artifact.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            let path = unit.interner.resolve(import.path);
            let edge = crate::package::find_local_import_edge(module, import, &unit.interner);
            let Some(producer_idx) = edge
                .and_then(|edge| by_source.get(edge.source.as_str()))
                .copied()
            else {
                let owners = collection_owners_for_import(import, &bridge, &unit.types);
                if import_crosses_collection(&unit.artifact.hir, import, &unit.types, &owners) {
                    let mut matching = module.providers.iter().filter(|provider| {
                        import.items.iter().any(|entry| {
                            unit.interner.resolve(entry.alias.unwrap_or(entry.name))
                                == provider.binding
                        })
                    });
                    let spec = matching.next().filter(|_| matching.next().is_none());
                    let Some(spec) = spec else {
                        external_boundaries.push(ExternalBoundary {
                            caller: idx,
                            source: module.source.clone(),
                            import_path: path.to_owned(),
                            provider_shared: None,
                        });
                        continue;
                    };
                    if crate::package::find_carried_provider(&unit.provider_units, spec).is_none() {
                        external_boundaries.push(ExternalBoundary {
                            caller: idx,
                            source: module.source.clone(),
                            import_path: path.to_owned(),
                            provider_shared: None,
                        });
                        continue;
                    }
                    let target_segments =
                        crate::package::provider_module_segments(spec, relocations);
                    let target_identity = canonical_provider_identity(&spec.provider, &spec.module);
                    resolve_provider_target(
                        idx,
                        &module.source,
                        path,
                        &target_segments,
                        target_identity.as_ref(),
                        &providers,
                        &mut edges,
                        &mut external_boundaries,
                    );
                }
                continue;
            };
            if producer_idx == idx {
                continue;
            }
            let producer = &units[producer_idx];
            let mut owners = FxHashSet::default();
            let mut namespaces = vec![import.path];
            namespaces.extend(
                import
                    .items
                    .iter()
                    .map(|entry| entry.alias.unwrap_or(entry.name)),
            );
            for namespace in namespaces {
                let mapped = collect_sibling_nominal_def_map(
                    &unit.interner,
                    &bridge,
                    namespace,
                    &producer.artifact.hir,
                    &producer.interner,
                );
                for producer_item in &producer.artifact.hir.items {
                    let HirItemKind::Struct(class) = &producer_item.kind else {
                        continue;
                    };
                    if class
                        .fields
                        .iter()
                        .any(|field| is_collection(field.ty, &producer.types))
                        && let Some(&local) = mapped.get(&producer_item.def_id)
                    {
                        owners.insert(local);
                    }
                }
            }
            if import_crosses_collection(&unit.artifact.hir, import, &unit.types, &owners) {
                edges.push((idx, producer_idx));
            }
        }
    }

    // Add provider-to-provider edges for every uniquely resolved emitted
    // provider node so nested carrier requirements propagate transitively.
    for (segments, node) in &providers {
        if node.external || !node.generates_module || node.ambiguous {
            continue;
        }
        let Some(caller_idx) = node.graph_idx else {
            continue;
        };
        let source = segments.join("::");
        let bridge = ResolverSnapshotBridge::new(
            &node.provider.artifact.resolver,
            &node.provider.interner,
            &node.hir,
            &node.provider.nested,
        );
        for item in &node.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            let owners = collection_owners_for_import(import, &bridge, &node.provider.types);
            if !import_crosses_collection(&node.hir, import, &node.provider.types, &owners) {
                continue;
            }
            let path = node.provider.interner.resolve(import.path);
            let Some(LoadedProviderEntry::Unit(_)) = node.provider.nested.get(path) else {
                external_boundaries.push(ExternalBoundary {
                    caller: caller_idx,
                    source: source.clone(),
                    import_path: path.to_owned(),
                    provider_shared: None,
                });
                continue;
            };
            let target_segments =
                crate::package::nested_provider_module_segments(path, relocations);
            let target_identity = provider_identity_from_key(path);
            resolve_provider_target(
                caller_idx,
                &source,
                path,
                &target_segments,
                target_identity.as_ref(),
                &providers,
                &mut edges,
                &mut external_boundaries,
            );
        }
    }

    loop {
        let mut changed = false;
        for &(a, b) in &edges {
            if shared[a] || shared[b] {
                if !shared[a] || !shared[b] {
                    changed = true;
                }
                shared[a] = true;
                shared[b] = true;
            }
        }
        if !changed {
            for boundary in &external_boundaries {
                if boundary.provider_shared != Some(shared[boundary.caller]) {
                    let caller = if shared[boundary.caller] {
                        "shared"
                    } else {
                        "plain"
                    };
                    let provider = match boundary.provider_shared {
                        Some(true) => "shared",
                        Some(false) => "plain",
                        None => "unknown",
                    };
                    return Err(CodegenError::not_yet(
                        format!(
                            "cannot prove compatible collection carriers in `{}` importing `{}`: caller is {caller}, provider is {provider}",
                            boundary.source, boundary.import_path
                        ),
                        vec![radix_diagnostics::DiagnosticArg::new(
                            "issue",
                            "rust_external_collection_carrier_unsupported_not_yet",
                        )],
                    ));
                }
            }
            let modules = shared[..units.len()].to_vec();
            let mut provider_decisions = BTreeMap::new();
            for (segments, node) in providers {
                if !node.external && node.generates_module {
                    let decision = node
                        .graph_idx
                        .map_or(node.initial_shared, |idx| shared[idx]);
                    provider_decisions.insert(segments, decision);
                }
            }
            return Ok(CollectionCarrierPlan {
                modules,
                providers: provider_decisions,
            });
        }
    }
}

#[cfg(test)]
#[path = "package_collection_plan_test.rs"]
mod tests;
