//! Agree on collection carriers across actual sibling-module value edges.
//!
//! A module currently chooses shared collection storage as a unit. When a map
//! crosses a closed package edge, both ends must choose the same carrier; a
//! clone or conversion at that edge would lose the source alias identity.

use crate::import_params::{NamespaceImportLookup, collect_sibling_nominal_def_map};
use crate::loaded_adapter::ResolverSnapshotBridge;
use crate::module::RustCodegen;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirItemKind};
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::LoadedUnit;
use radix_types::{Type, TypeId, TypeTable};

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

/// Return one decision per package module. Provider modules are not included.
pub(crate) fn plan(
    package: &EmitterPackage,
    units: &[LoadedUnit],
    by_source: &FxHashMap<&str, usize>,
) -> Result<Vec<bool>, CodegenError> {
    let mut shared: Vec<bool> = units
        .iter()
        .map(|unit| {
            let has_collections = (0..unit.types.type_count()).any(|index| {
                matches!(
                    unit.types.get(TypeId(index as u32)),
                    Type::Map(..) | Type::Set(..)
                )
            });
            if !has_collections {
                return false;
            }
            RustCodegen::new_with_types(&unit.artifact.hir, &unit.interner, &unit.types)
                .shared_collection_requirement(&unit.artifact.hir, &unit.types)
        })
        .collect();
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
                // Provider code is emitted separately and chooses its own
                // carrier, so compare the actual decisions after propagation.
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
                        if fields
                            .iter()
                            .any(|field| is_collection(field.ty, &unit.types))
                        {
                            owners.insert(owner);
                        }
                    }
                }
                let imported = import.items.iter().map(|entry| entry.def_id).collect();
                let mut visitor = Crosses {
                    types: &unit.types,
                    imported: &imported,
                    owners: &owners,
                    found: false,
                };
                visitor.visit_program(&unit.artifact.hir);
                if visitor.found {
                    let mut providers = module.providers.iter().filter(|provider| {
                        import.items.iter().any(|entry| {
                            unit.interner.resolve(entry.alias.unwrap_or(entry.name))
                                == provider.binding
                        })
                    });
                    let provider = providers.next().filter(|_| providers.next().is_none());
                    let provider_shared = provider
                        .and_then(|spec| {
                            crate::package::find_carried_provider(&unit.provider_units, spec)
                        })
                        .map(|provider| {
                            let hir = provider
                                .artifact
                                .hir
                                .without_unavailable_declarations(&provider.interner);
                            RustCodegen::new_with_types(&hir, &provider.interner, &provider.types)
                                .shared_collection_requirement(&hir, &provider.types)
                        });
                    external_boundaries.push((idx, path.to_owned(), provider_shared));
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
            let imported: FxHashSet<DefId> =
                import.items.iter().map(|entry| entry.def_id).collect();
            let mut visitor = Crosses {
                types: &unit.types,
                imported: &imported,
                owners: &owners,
                found: false,
            };
            visitor.visit_program(&unit.artifact.hir);
            if visitor.found {
                edges.push((idx, producer_idx));
            }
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
            for (idx, path, provider_shared) in &external_boundaries {
                if *provider_shared != Some(shared[*idx]) {
                    let caller = if shared[*idx] { "shared" } else { "plain" };
                    let provider = match provider_shared {
                        Some(true) => "shared",
                        Some(false) => "plain",
                        None => "unknown",
                    };
                    return Err(CodegenError::not_yet(
                        format!(
                            "cannot prove compatible collection carriers in `{}` importing `{path}`: caller is {caller}, provider is {provider}",
                            package.modules[*idx].source
                        ),
                        vec![radix_diagnostics::DiagnosticArg::new(
                            "issue",
                            "rust_external_collection_carrier_unsupported_not_yet",
                        )],
                    ));
                }
            }
            return Ok(shared);
        }
    }
}
