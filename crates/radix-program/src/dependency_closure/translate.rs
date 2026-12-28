//! Cross-module target translation for package dependency closure queries.

use std::collections::BTreeSet;

use radix_module::hir::DefId;
use radix_semantic::dependency_facts::{DependencyModuleKey, DependencyOwner, DependencyTarget};

use super::index::{PackageClosureIndex, synthetic_module_id_for_key};
use super::translate_reexport::{resolve_cross_module_member, resolve_qualified_method};
use super::types::{ClosureOwnerKey, TranslationProvenance};
use crate::analyze::ModuleId;

/// Outcome of translating one [`DependencyTarget`] from `from_module`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TranslatedTarget {
    Owner {
        key: ClosureOwnerKey,
        provenance: TranslationProvenance,
    },
    MissingModule {
        module: DependencyModuleKey,
        symbol: Option<String>,
        provenance: TranslationProvenance,
    },
    UnresolvedMemberInModule {
        module: ModuleId,
        member: Option<String>,
        provenance: TranslationProvenance,
    },
}

/// Resolve a `DependencyTarget` referenced from `from_module` into sorted targets.
pub(super) fn translate_target(
    index: &PackageClosureIndex,
    from_module: &ModuleId,
    target: &DependencyTarget,
) -> Vec<TranslatedTarget> {
    let mut results = BTreeSet::new();

    if is_same_module(index, from_module, &target.module) {
        if target.decl_kind.as_deref() == Some("nested_callable") {
            let key_opt = target.portable_key.as_deref();
            if let Some(portable_key) = key_opt
                && let Some(nested_owner) = index
                    .nested_by_key
                    .get(&(from_module.clone(), portable_key.to_owned()))
            {
                let ordinal = match nested_owner.owner {
                    DependencyOwner::NestedCallable { ordinal, .. } => ordinal,
                    _ => 0,
                };
                results.insert(TranslatedTarget::Owner {
                    key: nested_owner.clone(),
                    provenance: TranslationProvenance::NestedClosure { ordinal },
                });
            } else {
                results.insert(TranslatedTarget::UnresolvedMemberInModule {
                    module: from_module.clone(),
                    member: target.portable_key.clone(),
                    provenance: TranslationProvenance::Local,
                });
            }
            return results.into_iter().collect();
        }
        if let Some(local_def) = target.local_def {
            if let Some(owner) = index.def_owner.get(&(from_module.clone(), local_def.0)) {
                results.insert(TranslatedTarget::Owner {
                    key: owner.clone(),
                    provenance: method_or_local_provenance(index, owner),
                });
                return results.into_iter().collect();
            }
            // Check selective imports BEFORE body-local bindings so same-module selective import
            // references never get suppressed.
            if let Some(selective) = index
                .selective_imports
                .get(from_module)
                .and_then(|map| map.get(&local_def.0))
            {
                let target_module = resolve_module_id(index, &selective.target_module)
                    .unwrap_or_else(|| synthetic_module_id_for_key(&selective.target_module));
                resolve_cross_module_member(
                    index,
                    from_module,
                    &selective.target_module,
                    &selective.exported_name,
                    target.decl_kind.as_deref(),
                    TranslationProvenance::SelectiveImport {
                        local_alias: selective.local_alias.clone(),
                        exported_name: selective.exported_name.clone(),
                        target_module,
                    },
                    &mut results,
                );
                if !results.is_empty() {
                    return results.into_iter().collect();
                }
            }
            // Namespace import bindings (including the compiler-injected `console` binding for
            // deprecated `print`) and body-local bindings are not package owner rows.
            if index
                .namespace_imports
                .get(from_module)
                .is_some_and(|map| map.contains_key(&local_def.0))
                || index
                    .synthetic_namespace_bindings
                    .get(from_module)
                    .is_some_and(|set| set.contains(&local_def.0))
                || index
                    .body_local_bindings
                    .get(from_module)
                    .is_some_and(|set| set.contains(&local_def.0))
            {
                return Vec::new();
            }
        }
        if let Some(member) = target.member_name.as_deref()
            && let Some(owners) = index
                .defs_by_name
                .get(&(from_module.clone(), member.to_owned()))
        {
            for owner in owners {
                results.insert(TranslatedTarget::Owner {
                    key: owner.clone(),
                    provenance: method_or_local_provenance(index, owner),
                });
            }
            if !results.is_empty() {
                return results.into_iter().collect();
            }
        }
        if let Some(local_def) = target.local_def {
            let owner = fallback_owner_for_target(local_def, target.decl_kind.as_deref());
            results.insert(TranslatedTarget::Owner {
                key: ClosureOwnerKey::new(from_module.clone(), owner),
                provenance: TranslationProvenance::Local,
            });
        }
        return results.into_iter().collect();
    }

    let member_name = target
        .member_name
        .clone()
        .or_else(|| member_name_from_portable_key(target.portable_key.as_deref()));

    let alias_hint = target.namespace_binding.and_then(|ns_def| {
        index
            .namespace_imports
            .get(from_module)
            .and_then(|map| map.get(&ns_def.0))
            .map(|info| info.binding_name.clone())
    });

    if let Some(target_module_id) = resolve_module_id(index, &target.module) {
        let provenance = build_cross_module_provenance(
            index,
            from_module,
            &target_module_id,
            target,
            alias_hint.as_deref(),
            member_name.as_deref(),
        );
        // Imported struct/space methods carry `<mod>::<Type>::<method>` in `portable_key` and a
        // caller-local `local_def` callback ID. Always resolve by `(Type, method)` on the remote
        // module rather than interpreting caller-local `local_def` in the remote ID space.
        if matches!(target.decl_kind.as_deref(), Some("method" | "space_method"))
            && let Some((owner_type, method)) =
                method_pair_from_portable_key(target.portable_key.as_deref())
            && resolve_qualified_method(index, &target_module_id, owner_type, method, &mut results)
        {
            return results.into_iter().collect();
        }
        if let Some(member) = member_name.as_deref() {
            resolve_cross_module_member(
                index,
                from_module,
                &target.module,
                member,
                target.decl_kind.as_deref(),
                provenance.clone(),
                &mut results,
            );
            if !results.is_empty() {
                return results.into_iter().collect();
            }
        }
        // Only allow remote `local_def` lookup for standalone table graphs with no HIR nodes;
        // real analyzed packages have per-module DefId namespaces and must fail closed.
        if !index.has_hir_nodes
            && target.namespace_binding.is_none()
            && !matches!(target.decl_kind.as_deref(), Some("method" | "space_method"))
            && let Some(local_def) = target.local_def
            && let Some(owner) = index
                .def_owner
                .get(&(target_module_id.clone(), local_def.0))
        {
            results.insert(TranslatedTarget::Owner {
                key: owner.clone(),
                provenance,
            });
            return results.into_iter().collect();
        }
        results.insert(TranslatedTarget::UnresolvedMemberInModule {
            module: target_module_id,
            member: member_name,
            provenance,
        });
        return results.into_iter().collect();
    }

    if let DependencyModuleKey::Specifier(spec) = &target.module
        && let Some(aliased_module) = index
            .local_import_edges
            .get(from_module)
            .and_then(|edges| edges.get(spec))
    {
        let provenance = TranslationProvenance::AliasImport {
            alias: alias_hint.unwrap_or_else(|| spec.clone()),
            target_module: aliased_module.clone(),
            exported_name: member_name.clone().unwrap_or_default(),
        };
        if let Some(member) = member_name.as_deref() {
            let aliased_key = DependencyModuleKey::Package {
                product: aliased_module.package.name.clone(),
                module_path: aliased_module.segments.clone(),
            };
            resolve_cross_module_member(
                index,
                from_module,
                &aliased_key,
                member,
                target.decl_kind.as_deref(),
                provenance.clone(),
                &mut results,
            );
            if !results.is_empty() {
                return results.into_iter().collect();
            }
        }
        results.insert(TranslatedTarget::UnresolvedMemberInModule {
            module: aliased_module.clone(),
            member: member_name,
            provenance,
        });
        return results.into_iter().collect();
    }

    results.insert(TranslatedTarget::MissingModule {
        module: target.module.clone(),
        symbol: member_name.or_else(|| target.portable_key.clone()),
        provenance: TranslationProvenance::External {
            target_module: target.module.clone(),
            binding: alias_hint,
        },
    });
    results.into_iter().collect()
}

/// Resolve a `DependencyModuleKey` to a package `ModuleId`, if present.
#[must_use]
pub(super) fn resolve_module_id(
    index: &PackageClosureIndex,
    key: &DependencyModuleKey,
) -> Option<ModuleId> {
    index.module_key_to_id.get(key).cloned()
}

fn is_same_module(
    index: &PackageClosureIndex,
    from_module: &ModuleId,
    key: &DependencyModuleKey,
) -> bool {
    if *key == DependencyModuleKey::LocalUnit {
        return true;
    }
    resolve_module_id(index, key).is_some_and(|resolved| resolved == *from_module)
}

fn build_cross_module_provenance(
    index: &PackageClosureIndex,
    from_module: &ModuleId,
    target_module: &ModuleId,
    target: &DependencyTarget,
    alias_hint: Option<&str>,
    member_name: Option<&str>,
) -> TranslationProvenance {
    if let Some(local_def) = target.local_def
        && let Some(sel) = index
            .selective_imports
            .get(from_module)
            .and_then(|map| map.get(&local_def.0))
    {
        return TranslationProvenance::SelectiveImport {
            local_alias: sel.local_alias.clone(),
            exported_name: sel.exported_name.clone(),
            target_module: target_module.clone(),
        };
    }
    if let Some(alias) = alias_hint {
        return TranslationProvenance::AliasImport {
            alias: alias.to_owned(),
            target_module: target_module.clone(),
            exported_name: member_name.unwrap_or_default().to_owned(),
        };
    }
    if let Some(ns_map) = index.namespace_by_name.get(from_module)
        && let Some((binding, _)) = ns_map.iter().find(|(_, info)| {
            resolve_module_id(index, &info.target_module).as_ref() == Some(target_module)
        })
    {
        return TranslationProvenance::AliasImport {
            alias: binding.clone(),
            target_module: target_module.clone(),
            exported_name: member_name.unwrap_or_default().to_owned(),
        };
    }
    if let Some(edges) = index.local_import_edges.get(from_module)
        && let Some((binding, _)) = edges.iter().find(|(_, dest)| *dest == target_module)
    {
        return TranslationProvenance::AliasImport {
            alias: binding.clone(),
            target_module: target_module.clone(),
            exported_name: member_name.unwrap_or_default().to_owned(),
        };
    }
    TranslationProvenance::AliasImport {
        alias: target.module.display_key(),
        target_module: target_module.clone(),
        exported_name: member_name.unwrap_or_default().to_owned(),
    }
}

fn method_or_local_provenance(
    index: &PackageClosureIndex,
    owner: &ClosureOwnerKey,
) -> TranslationProvenance {
    match &owner.owner {
        DependencyOwner::Method { owner_type, .. } => {
            let receiver_type = index
                .type_names
                .get(&(owner.module.clone(), owner_type.0))
                .cloned()
                .unwrap_or_else(|| format!("type#{}", owner_type.0));
            TranslationProvenance::MethodDispatch {
                receiver_type,
                method_name: owner_debug_label(&owner.owner),
            }
        }
        DependencyOwner::NestedCallable { ordinal, .. } => {
            TranslationProvenance::NestedClosure { ordinal: *ordinal }
        }
        _ => TranslationProvenance::Local,
    }
}

fn method_pair_from_portable_key(portable_key: Option<&str>) -> Option<(&str, &str)> {
    let key = portable_key?;
    let (prefix, method) = key.rsplit_once("::")?;
    let (_, owner_type) = prefix.rsplit_once("::")?;
    (!owner_type.is_empty() && !method.is_empty()).then_some((owner_type, method))
}

fn member_name_from_portable_key(portable_key: Option<&str>) -> Option<String> {
    portable_key?
        .rsplit_once("::")
        .map(|(_, member)| member.to_owned())
}

fn fallback_owner_for_target(def_id: DefId, decl_kind: Option<&str>) -> DependencyOwner {
    match decl_kind {
        Some("const") => DependencyOwner::Constant(def_id),
        Some("type_alias" | "struct" | "enum" | "interface" | "annotation_contract") => {
            DependencyOwner::Declaration(def_id)
        }
        _ => DependencyOwner::Function(def_id),
    }
}

fn owner_debug_label(owner: &DependencyOwner) -> String {
    match owner {
        DependencyOwner::Method { method, .. } => format!("method#{}", method.0),
        DependencyOwner::Function(id) => format!("fn#{}", id.0),
        DependencyOwner::Constant(id) => format!("const#{}", id.0),
        DependencyOwner::Declaration(id) => format!("decl#{}", id.0),
        DependencyOwner::Entry => "entry".to_owned(),
        DependencyOwner::NestedCallable { ordinal, .. } => format!("closure#{ordinal}"),
    }
}
