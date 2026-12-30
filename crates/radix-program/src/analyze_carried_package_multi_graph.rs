//! Rehydrate the verified provider closures using the ordinary carried-graph expansion.
use super::*;
use crate::analyze::analyze_carried::{
    CarriedExpandCtx, carried_provider_virtual_path, expand_carried_provider_nodes,
};

// Nested carried units do not contain independent reader images. As in ordinary
// carried expansion, they inherit their direct parent's reader; direct provider
// reader images are verified before this function runs.
type NodeInfo = (ModuleId, PathBuf, BTreeMap<String, VisibilityTier>);

pub(super) fn snapshot_provider_path(parent: &Path, import: &str, source_root: &Path) -> PathBuf {
    if import.starts_with("./") || import.starts_with("../") {
        carried_provider_virtual_path(parent, import, source_root)
    } else {
        normalize_path(
            &source_root
                .join(".carried")
                .join(format!("{}.fab", sha256_hex(import.as_bytes()))),
        )
    }
}

/// Before expansion, ensure all paths shared across closures have the same
/// carried contents. The ordinary expansion intentionally reuses visited paths.
fn verify_closure(
    unit: &AnalyzedModule,
    parent_path: &Path,
    spec: &PackageSpec,
    package_identity: &SnapshotPackageIdentity,
    known: &mut BTreeMap<PathBuf, String>,
    identities: &mut BTreeMap<ModuleId, PathBuf>,
) -> Result<(), Vec<Diagnostic>> {
    let mut imports = BTreeSet::new();
    for item in &unit.hir.items {
        if let HirItemKind::Import(import) = &item.kind
            && import.target.is_none()
        {
            imports.insert(unit.interner.resolve(import.path).to_owned());
        }
    }
    if unit
        .resolver
        .deprecated_io_console(&unit.interner)
        .is_some()
    {
        imports.insert(radix_module::semantic::deprecated_io::CONSOLE.to_owned());
    }
    for (import, carried) in unit.provider_units.iter() {
        if !imports.contains(import) {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                import,
                "unreferenced nested provider",
            ));
        }
        let path = snapshot_provider_path(parent_path, import, &spec.source_root);
        let digest = single_provider_wire_digest("provider", carried)?;
        if let Some(previous) = known.get(&path) {
            if previous != &digest {
                return Err(pkg_issue_file(
                    "conflicting_provider_handle",
                    import,
                    "shared provider has conflicting contents",
                ));
            }
            continue;
        }
        let segments = crate::modules::module_segments_for_virtual_file(&spec.source_root, &path);
        let id = package_identity.module_id(segments);
        if identities
            .insert(id, path.clone())
            .is_some_and(|previous| previous != path)
        {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                import,
                "nested provider module identity collision",
            ));
        }
        let guard = carried.lock_unit().ok_or_else(|| {
            pkg_issue_file("failed_provider_handle", import, "failed nested provider")
        })?;
        let child = AnalyzedModule::from_carried_provider(&guard, unit.display_tokens.clone());
        drop(guard);
        known.insert(path.clone(), digest);
        verify_closure(&child, &path, spec, package_identity, known, identities)?;
    }
    Ok(())
}

pub(super) fn expand_verified_providers(
    graph: &mut AnalyzedProgram,
    provider_info: &BTreeMap<String, NodeInfo>,
    local_info: &BTreeMap<String, NodeInfo>,
    package_name: Option<&String>,
    package_identity: &SnapshotPackageIdentity,
    carried_links: &mut BTreeMap<PathBuf, BTreeMap<String, PathBuf>>,
) -> Result<(), Vec<Diagnostic>> {
    let mut known = BTreeMap::new();
    let mut identities: BTreeMap<_, _> = local_info
        .values()
        .chain(provider_info.values())
        .map(|(id, path, _)| (id.clone(), path.clone()))
        .collect();
    for (id, path, _) in provider_info.values() {
        let node = graph
            .nodes
            .get(id)
            .ok_or_else(|| pkg_issue("missing_provider_handle", "missing provider node"))?;
        let digest = single_provider_wire_digest("provider", &analyzed_as_carried(&node.analysis))?;
        if known.insert(path.clone(), digest).is_some() {
            return Err(pkg_issue(
                "conflicting_provider_handle",
                "duplicate provider path",
            ));
        }
    }
    for (id, path, _) in provider_info.values() {
        let node = graph
            .nodes
            .get(id)
            .ok_or_else(|| pkg_issue("missing_provider_handle", "missing provider node"))?;
        verify_closure(
            &node.analysis,
            path,
            &graph.spec,
            package_identity,
            &mut known,
            &mut identities,
        )?;
    }
    let real_nodes: BTreeMap<_, _> = local_info
        .values()
        .map(|(id, path, _)| (id.clone(), path.clone()))
        .collect();
    let mut visited: BTreeSet<_> = provider_info
        .values()
        .map(|(_, path, _)| path.clone())
        .collect();
    for (id, path, _) in provider_info.values() {
        let mut node = graph
            .nodes
            .remove(id)
            .ok_or_else(|| pkg_issue("missing_provider_handle", "missing provider node"))?;
        node.namespace_exports = expand_carried_provider_nodes(
            &mut CarriedExpandCtx {
                spec: &graph.spec,
                provider_path: Some(snapshot_provider_path),
                package_name,
                locale_pack: node.locale_pack.as_ref(),
                nodes: &mut graph.nodes,
                real_nodes: &real_nodes,
                imports: &mut graph.imports,
                carried_links,
                visited: &mut visited,
            },
            id,
            path,
            &node.analysis,
        )?;
        graph.nodes.insert(id.clone(), node);
    }
    Ok(())
}
