//! Consumer-local nominal paths for carried package providers.
//!
//! A sibling's exported signature can expose a type from a provider that the
//! entry never imports directly. Resolver interface identities and the package
//! mount plan together determine the path without matching by a type's name.

use super::*;

/// Provider identity to the output paths that the package can mount for it.
pub(super) type ProviderId = (String, Vec<String>);
pub(super) type Mounts = BTreeMap<ProviderId, BTreeSet<Vec<String>>>;

fn record_mount(mounts: &mut Mounts, identity: ProviderId, path: Vec<String>) {
    if !path.is_empty() {
        mounts.entry(identity).or_default().insert(path);
    }
}

fn collect_nested_mounts(
    provider: &LoadedProvider,
    relocations: &NormaModuleRelocations,
    mounts: &mut Mounts,
    external_plan: &external_norma::Plan,
    visited: &mut FxHashSet<*const LoadedProvider>,
) {
    if !visited.insert(std::ptr::from_ref(provider)) {
        return;
    }
    for (key, entry) in &provider.nested {
        let LoadedProviderEntry::Unit(nested) = entry else {
            continue;
        };
        let Some((owner, module)) = key.split_once(':') else {
            continue;
        };
        let identity = (
            owner.to_owned(),
            module
                .split([':', '/'])
                .filter(|part| !part.is_empty())
                .map(str::to_owned)
                .collect(),
        );
        let path = nested_provider_module_segments(key, relocations);
        if provider_generates_rust_module(nested) || external_plan.contains_key(&path) {
            record_mount(mounts, identity, path);
        }
        collect_nested_mounts(nested, relocations, mounts, external_plan, visited);
    }
}

pub(super) fn package_provider_mounts(
    package: &EmitterPackage,
    units: &[LoadedUnit],
    relocations: &NormaModuleRelocations,
    external_plan: &external_norma::Plan,
) -> Mounts {
    let mut mounts = Mounts::new();
    let mut visited = FxHashSet::default();
    for (module, unit) in package.modules.iter().zip(units) {
        for spec in &module.providers {
            let Some(provider) = find_carried_provider(&unit.provider_units, spec) else {
                continue;
            };
            let path = provider_module_segments(spec, relocations);
            if provider_generates_rust_module(provider) || external_plan.contains_key(&path) {
                record_mount(
                    &mut mounts,
                    (spec.provider.clone(), spec.module.clone()),
                    path,
                );
            }
            collect_nested_mounts(
                provider,
                relocations,
                &mut mounts,
                external_plan,
                &mut visited,
            );
        }
    }
    mounts
}

pub(super) fn register_provider_type_paths(
    package: &EmitterPackage,
    unit: &LoadedUnit,
    bridge: &ResolverSnapshotBridge<'_>,
    mounts: &Mounts,
    info: &mut ImportedNamespaceInfo<'_>,
) {
    let mut candidates: FxHashMap<DefId, Option<String>> = FxHashMap::default();
    for (namespace, interface) in &unit.artifact.resolver.file_interfaces {
        let Some(identity) = &interface.identity else {
            continue;
        };
        // A package-backed provider is recorded as `package` plus its package
        // name; direct provider identities carry that same name as `provider`.
        let provider = match (&*identity.provider, &identity.package) {
            ("package", Some(package)) => package.clone(),
            (provider, None) if provider != "package" => provider.to_owned(),
            _ => continue,
        };
        let key = (provider, identity.module_path.clone());
        let Some(paths) = mounts.get(&key) else {
            continue;
        };
        if paths.len() != 1 {
            continue;
        }
        let Some(path) = paths.iter().next() else {
            continue;
        };
        // A colliding provider or package module cannot establish ownership.
        if mounts
            .iter()
            .any(|(other, paths)| other != &key && paths.contains(path))
            || package
                .modules
                .iter()
                .any(|module| !module.segments.is_empty() && module.segments == *path)
        {
            continue;
        }
        for export in bridge.imported_file_type_exports(*namespace) {
            let member = bridge.namespace_file_canonical_export_name(*namespace, export.member);
            let canonical = unit.interner.resolve(member);
            if canonical.split('.').any(str::is_empty) {
                continue;
            }
            let rust_member = canonical
                .split('.')
                .map(|part| crate::ident::rust_ident(part).into_owned())
                .collect::<Vec<_>>()
                .join("::");
            let owner = format!("crate::{}::{}", path.join("::"), rust_member);
            add_candidate(&mut candidates, export.def_id, owner);
        }
    }
    for (def_id, candidate) in candidates {
        let Some(path) = candidate else {
            continue;
        };
        if info.type_paths.contains_key(&def_id) {
            continue;
        }
        info.type_paths.insert(def_id, path);
    }
}

fn add_candidate(candidates: &mut FxHashMap<DefId, Option<String>>, def_id: DefId, path: String) {
    use std::collections::hash_map::Entry;
    match candidates.entry(def_id) {
        Entry::Vacant(entry) => {
            entry.insert(Some(path));
        }
        Entry::Occupied(mut entry) => {
            if entry
                .get()
                .as_ref()
                .is_some_and(|existing| *existing != path)
            {
                entry.insert(None);
            }
        }
    }
}
