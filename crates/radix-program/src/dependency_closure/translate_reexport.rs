//! Transitive re-export and qualified method resolution helpers.

use std::collections::BTreeSet;

use radix_semantic::dependency_facts::{DependencyModuleKey, DependencyOwner};

use super::index::{PackageClosureIndex, synthetic_module_id_for_key};
use super::translate::{TranslatedTarget, resolve_module_id};
use super::types::{ClosureOwnerKey, ReexportHop, TranslationProvenance};
use crate::analyze::ModuleId;

/// Follow a cross-module member reference through definitions and transitive re-exports.
pub(super) fn resolve_cross_module_member(
    index: &PackageClosureIndex,
    from_module: &ModuleId,
    target_key: &DependencyModuleKey,
    member: &str,
    decl_kind: Option<&str>,
    initial_provenance: TranslationProvenance,
    results: &mut BTreeSet<TranslatedTarget>,
) {
    if let Some((type_name, method_name)) = member.split_once('.')
        && let Some(target_module_id) = resolve_module_id(index, target_key)
        && resolve_qualified_method(index, &target_module_id, type_name, method_name, results)
    {
        return;
    }

    let mut visited = BTreeSet::new();
    let mut stack: Vec<(DependencyModuleKey, String, Vec<ReexportHop>)> =
        vec![(target_key.clone(), member.to_owned(), Vec::new())];

    while let Some((mod_key, current_member, hops)) = stack.pop() {
        let visit_key = (mod_key.clone(), current_member.clone());
        if !visited.insert(visit_key) {
            continue;
        }
        let Some(target_module_id) = resolve_module_id(index, &mod_key) else {
            let provenance = if hops.is_empty() {
                initial_provenance.clone()
            } else {
                TranslationProvenance::ReexportChain {
                    hops,
                    exported_name: current_member.clone(),
                }
            };
            results.insert(TranslatedTarget::MissingModule {
                module: mod_key,
                symbol: Some(current_member),
                provenance,
            });
            continue;
        };

        if let Some(owners) = index
            .defs_by_name
            .get(&(target_module_id.clone(), current_member.clone()))
        {
            let matching = filter_by_decl_kind(owners, decl_kind);
            let provenance = if hops.is_empty() {
                initial_provenance.clone()
            } else {
                TranslationProvenance::ReexportChain {
                    hops: hops.clone(),
                    exported_name: current_member.clone(),
                }
            };
            for owner in matching {
                results.insert(TranslatedTarget::Owner {
                    key: owner,
                    provenance: provenance.clone(),
                });
            }
            continue;
        }

        if let Some((prefix, rest)) = current_member.split_once('.') {
            if resolve_qualified_method(index, &target_module_id, prefix, rest, results) {
                continue;
            }
            if let Some(ns_info) = index
                .namespace_by_name
                .get(&target_module_id)
                .and_then(|map| map.get(prefix))
                && let Some(next_module_id) = resolve_module_id(index, &ns_info.target_module)
            {
                let mut next_hops = hops.clone();
                next_hops.push(ReexportHop {
                    from_module: target_module_id.clone(),
                    binding: prefix.to_owned(),
                    to_module: next_module_id,
                });
                stack.push((ns_info.target_module.clone(), rest.to_owned(), next_hops));
                continue;
            }
            if let Some(next_module_id) = index
                .local_import_edges
                .get(&target_module_id)
                .and_then(|edges| edges.get(prefix))
            {
                let next_key = DependencyModuleKey::Package {
                    product: next_module_id.package.name.clone(),
                    module_path: next_module_id.segments.clone(),
                };
                let mut next_hops = hops.clone();
                next_hops.push(ReexportHop {
                    from_module: target_module_id.clone(),
                    binding: prefix.to_owned(),
                    to_module: next_module_id.clone(),
                });
                stack.push((next_key, rest.to_owned(), next_hops));
                continue;
            }
        }

        if let Some(reexports) = index
            .reexports_by_name
            .get(&target_module_id)
            .and_then(|map| map.get(&current_member))
        {
            for reexport in reexports {
                if let Some(next_module_id) = resolve_module_id(index, &reexport.target_module) {
                    let mut next_hops = hops.clone();
                    next_hops.push(ReexportHop {
                        from_module: target_module_id.clone(),
                        binding: reexport.exported_name.clone(),
                        to_module: next_module_id,
                    });
                    stack.push((
                        reexport.target_module.clone(),
                        current_member.clone(),
                        next_hops,
                    ));
                } else {
                    let mut next_hops = hops.clone();
                    next_hops.push(ReexportHop {
                        from_module: target_module_id.clone(),
                        binding: reexport.exported_name.clone(),
                        to_module: synthetic_module_id_for_key(&reexport.target_module),
                    });
                    results.insert(TranslatedTarget::MissingModule {
                        module: reexport.target_module.clone(),
                        symbol: Some(current_member.clone()),
                        provenance: TranslationProvenance::ReexportChain {
                            hops: next_hops,
                            exported_name: current_member.clone(),
                        },
                    });
                }
            }
            continue;
        }

        if !hops.is_empty() && target_module_id != *from_module {
            results.insert(TranslatedTarget::UnresolvedMemberInModule {
                module: target_module_id,
                member: Some(current_member.clone()),
                provenance: TranslationProvenance::ReexportChain {
                    hops,
                    exported_name: current_member,
                },
            });
        }
    }
}

fn resolve_qualified_method(
    index: &PackageClosureIndex,
    module_id: &ModuleId,
    type_name: &str,
    method_name: &str,
    results: &mut BTreeSet<TranslatedTarget>,
) -> bool {
    let Some(type_owners) = index
        .defs_by_name
        .get(&(module_id.clone(), type_name.to_owned()))
    else {
        return false;
    };
    let mut found = false;
    for type_owner in type_owners {
        if let DependencyOwner::Declaration(type_def) = type_owner.owner
            && let Some(method_key) = index.methods_by_type_and_name.get(&(
                module_id.clone(),
                type_def.0,
                method_name.to_owned(),
            ))
        {
            results.insert(TranslatedTarget::Owner {
                key: method_key.clone(),
                provenance: TranslationProvenance::MethodDispatch {
                    receiver_type: type_name.to_owned(),
                    method_name: method_name.to_owned(),
                },
            });
            found = true;
        }
    }
    found
}

fn filter_by_decl_kind(
    owners: &BTreeSet<ClosureOwnerKey>,
    decl_kind: Option<&str>,
) -> Vec<ClosureOwnerKey> {
    let Some(kind) = decl_kind else {
        return owners.iter().cloned().collect();
    };
    let filtered: Vec<ClosureOwnerKey> = owners
        .iter()
        .filter(|owner| owner_matches_decl_kind(&owner.owner, kind))
        .cloned()
        .collect();
    if filtered.is_empty() {
        owners.iter().cloned().collect()
    } else {
        filtered
    }
}

fn owner_matches_decl_kind(owner: &DependencyOwner, kind: &str) -> bool {
    match kind {
        "function" => matches!(owner, DependencyOwner::Function(_)),
        "const" => matches!(owner, DependencyOwner::Constant(_)),
        "type_alias" | "struct" | "enum" | "interface" | "annotation_contract" => {
            matches!(owner, DependencyOwner::Declaration(_))
        }
        _ => true,
    }
}
