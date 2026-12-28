//! Provider-free package snapshots. The strict provider-backed API remains separate.
use super::*;

/// Source-free evidence and canonical payloads for a local-only graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalPackageSnapshot {
    /// Version of this evidence format.
    pub version: u8,
    /// Captured package name, if any.
    pub package_name: Option<String>,
    /// Package-relative source root; empty means the package root.
    pub source_root: String,
    /// Package-relative entry file.
    pub entry_path: String,
    /// Whether discovery used a manifest.
    pub manifest_backed: bool,
    /// Whether discovery was given an explicit file.
    pub explicit_file_input: bool,
    /// Optional package-relative entry import directory.
    pub entry_import_dir: Option<String>,
    /// Captured device mode.
    pub device_mode: DeviceMode,
    /// Captured constant handling.
    pub keep_authored_constants: bool,
    /// Optional package reader image digest.
    pub package_reader_digest: Option<String>,
    /// Per-module evidence in payload order.
    pub local_modules: Vec<QualifiedLocalModuleEvidence>,
    /// Content-addressed resolved readers.
    pub reader_images: BTreeMap<String, Vec<u8>>,
    /// Compact canonical payloads by module index.
    pub compact_payloads: BTreeMap<String, Vec<u8>>,
    /// BFAB canonical payloads by module index.
    pub bfab_payloads: BTreeMap<String, Vec<u8>>,
}

fn safe_rel(path: &str, allow_empty: bool) -> bool {
    (allow_empty && path.is_empty())
        || (!path.is_empty()
            && path.split('/').all(|part| {
                !part.is_empty() && part != "." && part != ".." && !part.contains('\\')
            }))
}

fn local_target_matches(spec: &PackageSpec, from: &Path, import: &str, target: &Path) -> bool {
    let base = if import.starts_with('.') {
        let parent = if from == spec.entry {
            spec.entry_import_dir.as_deref().or_else(|| from.parent())
        } else {
            from.parent()
        };
        let Some(parent) = parent else { return false };
        parent.join(import)
    } else {
        if import.contains(':') || import.starts_with('@') || import.starts_with('§') {
            return false;
        }
        spec.source_root.join(import)
    };
    let candidates = if base.extension().is_some() {
        vec![base]
    } else {
        vec![
            base.with_extension("fab"),
            base.join("main.fab"),
            base.join("mod.fab"),
        ]
    };
    candidates
        .iter()
        .any(|candidate| normalize_path(candidate) == target)
}

fn validate_local_shape(snapshot: &LocalPackageSnapshot) -> Result<(), Vec<Diagnostic>> {
    if snapshot.version != 1
        || snapshot.local_modules.is_empty()
        || (!snapshot.manifest_backed
            && (!snapshot.explicit_file_input || snapshot.local_modules.len() != 1))
        || !safe_rel(&snapshot.source_root, true)
        || !safe_rel(&snapshot.entry_path, false)
        || snapshot
            .entry_import_dir
            .as_ref()
            .is_some_and(|p| !safe_rel(p, true))
    {
        return Err(pkg_issue(
            "unsupported_package_shape",
            "invalid local package identity",
        ));
    }
    let mut paths = BTreeSet::new();
    let mut segments = BTreeSet::new();
    let mut entries = 0;
    for module in &snapshot.local_modules {
        if !safe_rel(&module.rel_path, false)
            || !paths.insert(&module.rel_path)
            || !segments.insert(&module.module_segments)
        {
            return Err(pkg_issue(
                "conflicting_provider_handle",
                "invalid or duplicate local module identity",
            ));
        }
        if module.is_entry {
            entries += 1;
            if module.rel_path != snapshot.entry_path {
                return Err(pkg_issue(
                    "unsupported_package_shape",
                    "entry path does not identify entry module",
                ));
            }
        }
    }
    if entries != 1 {
        return Err(pkg_issue(
            "unsupported_package_shape",
            "expected exactly one entry",
        ));
    }
    Ok(())
}

/// Capture a standalone file or manifest-backed local graph without external providers.
///
/// # Errors
/// Rejects missing source hashes, readers, edges, external providers and invalid HIR.
pub fn capture_local_package_snapshot(
    program: &AnalyzedProgram,
    package_name: Option<String>,
    source_hashes: &BTreeMap<PathBuf, String>,
) -> Result<LocalPackageSnapshot, Vec<Diagnostic>> {
    let spec = &program.spec;
    if program.nodes.is_empty()
        || (!spec.manifest_backed && (!spec.explicit_file_input || program.nodes.len() != 1))
        || !spec.templates.is_empty()
    {
        return Err(pkg_issue(
            "unsupported_package_shape",
            "expected a standalone file or manifest-backed local graph",
        ));
    }
    let path_to_rel: BTreeMap<_, _> = program
        .nodes
        .values()
        .map(|n| Ok((n.path.clone(), rel_posix_path(&spec.package_root, &n.path)?)))
        .collect::<Result<_, Vec<Diagnostic>>>()?;
    let mut result = LocalPackageSnapshot {
        version: 1,
        package_name,
        source_root: rel_posix_path(&spec.package_root, &spec.source_root)?,
        entry_path: rel_posix_path(&spec.package_root, &spec.entry)?,
        manifest_backed: spec.manifest_backed,
        explicit_file_input: spec.explicit_file_input,
        entry_import_dir: spec
            .entry_import_dir
            .as_ref()
            .map(|p| rel_posix_path(&spec.package_root, p))
            .transpose()?,
        device_mode: program.device_mode,
        keep_authored_constants: program.keep_authored_constants,
        package_reader_digest: None,
        local_modules: Vec::new(),
        reader_images: BTreeMap::new(),
        compact_payloads: BTreeMap::new(),
        bfab_payloads: BTreeMap::new(),
    };
    if let Some(pack) = &program.locale_pack {
        result.package_reader_digest = Some(store_reader_image(&mut result.reader_images, pack)?);
    }
    for (idx, (id, node)) in program.nodes.iter().enumerate() {
        let rel = &path_to_rel[&node.path];
        if !node.expanded_library_imports.is_empty() {
            return Err(pkg_issue_file(
                "unsupported_package_shape",
                rel,
                "external providers are not supported",
            ));
        }
        let hash = source_hashes
            .get(&node.path)
            .ok_or_else(|| pkg_issue_file("missing_provider_handle", rel, "missing source hash"))?;
        let pack = node
            .locale_pack
            .as_ref()
            .or(program.locale_pack.as_ref())
            .ok_or_else(|| {
                pkg_issue_file("missing_provider_handle", rel, "missing resolved reader")
            })?;
        let reader_digest = store_reader_image(&mut result.reader_images, pack)?;
        let edges: BTreeMap<_, _> = program.imports.local_edges(id).iter().cloned().collect();
        let mut links = BTreeMap::new();
        for item in &node.analysis.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let interner = &node.analysis.interner;
            let path = interner.resolve(import.path);
            let bindings: Vec<String> = if import.selective {
                vec![path.to_owned()]
            } else {
                import
                    .items
                    .iter()
                    .map(|e| interner.resolve(e.alias.unwrap_or(e.name)).to_owned())
                    .collect()
            };
            for binding in bindings {
                let target = edges
                    .get(&binding)
                    .and_then(|id| program.nodes.get(id))
                    .and_then(|n| path_to_rel.get(&n.path))
                    .ok_or_else(|| {
                        pkg_issue_file(
                            "missing_provider_handle",
                            rel,
                            format!("missing local edge for `{binding}`"),
                        )
                    })?;
                if !local_target_matches(spec, &node.path, path, &spec.package_root.join(target)) {
                    return Err(pkg_issue_file(
                        "conflicting_provider_handle",
                        rel,
                        "local edge disagrees with import",
                    ));
                }
                if links
                    .insert(
                        binding,
                        VerifiedImportLink {
                            import_path: path.to_owned(),
                            target: VerifiedLinkTarget::Local(target.clone()),
                        },
                    )
                    .is_some()
                {
                    return Err(pkg_issue_file(
                        "conflicting_provider_handle",
                        rel,
                        "duplicate binding",
                    ));
                }
            }
        }
        if links.len() != edges.len() {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                rel,
                "unmatched local edge",
            ));
        }
        let mut omitted = BTreeSet::new();
        for (path, unit) in node.analysis.provider_units.iter() {
            if !links.values().any(|link| link.import_path == path)
                || matches!(unit, CarriedProviderUnit::Failed { .. })
            {
                return Err(pkg_issue_file(
                    "unsupported_package_shape",
                    rel,
                    "unverified or failed carried provider",
                ));
            }
            omitted.insert(path.to_owned());
        }
        let (compact, compact_digest, bfab, bfab_digest) =
            encode_unit_pair(&node.analysis, hash, rel, &omitted)?;
        let key = format!("local:{idx}");
        result.compact_payloads.insert(key.clone(), compact);
        result.bfab_payloads.insert(key, bfab);
        let mut exports = node.export_names.clone();
        exports.sort();
        exports.dedup();
        result.local_modules.push(QualifiedLocalModuleEvidence {
            rel_path: rel.clone(),
            module_segments: node.module_segments.clone(),
            is_entry: node.is_entry,
            source_hash: hash.clone(),
            compact_digest,
            bfab_digest,
            reader_digest,
            export_names: exports,
            links,
        });
    }
    validate_local_shape(&result)?;
    Ok(result)
}

/// Encode a complete snapshot as bytes suitable for storage.
///
/// # Errors
/// Rejects invalid evidence or serialization failure.
pub fn encode_local_package_snapshot(
    snapshot: &LocalPackageSnapshot,
) -> Result<Vec<u8>, Vec<Diagnostic>> {
    validate_local_shape(snapshot)?;
    let body = postcard::to_allocvec(snapshot).map_err(|e| {
        pkg_issue(
            "qualified_snapshot_encode_failed",
            format!("snapshot encoding failed: {e}"),
        )
    })?;
    postcard::to_allocvec(&(sha256_hex(&body), body)).map_err(|e| {
        pkg_issue(
            "qualified_snapshot_encode_failed",
            format!("snapshot envelope encoding failed: {e}"),
        )
    })
}

/// Decode snapshot bytes; reconstruction independently verifies all referenced content.
///
/// # Errors
/// Rejects malformed bytes or evidence shape.
pub fn decode_local_package_snapshot(
    bytes: &[u8],
) -> Result<LocalPackageSnapshot, Vec<Diagnostic>> {
    let (digest, body): (String, Vec<u8>) = postcard::from_bytes(bytes).map_err(|e| {
        pkg_issue(
            "qualified_snapshot_invalid",
            format!("snapshot envelope decoding failed: {e}"),
        )
    })?;
    if sha256_hex(&body) != digest {
        return Err(pkg_issue(
            "stale_provider_handle",
            "snapshot evidence digest mismatch",
        ));
    }
    let snapshot = postcard::from_bytes(&body).map_err(|e| {
        pkg_issue(
            "qualified_snapshot_invalid",
            format!("snapshot decoding failed: {e}"),
        )
    })?;
    validate_local_shape(&snapshot)?;
    Ok(snapshot)
}

/// Reconstruct a provider-free graph without reading source files.
///
/// # Errors
/// Rejects stale readers, corrupt payloads, mismatched exports and invalid links.
pub fn reconstruct_local_package(
    snapshot: &LocalPackageSnapshot,
    virtual_root: &Path,
    encoding: SnapshotEncoding,
    external_defs: Option<&ExternalDefinitionMap>,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    validate_local_shape(snapshot)?;
    let root = normalize_path(virtual_root);
    let spec = PackageSpec {
        package_root: root.clone(),
        source_root: normalize_path(&root.join(&snapshot.source_root)),
        entry: normalize_path(&root.join(&snapshot.entry_path)),
        templates: BTreeMap::new(),
        manifest_backed: snapshot.manifest_backed,
        explicit_file_input: snapshot.explicit_file_input,
        entry_import_dir: snapshot
            .entry_import_dir
            .as_ref()
            .map(|p| normalize_path(&root.join(p))),
    };
    let mut graph = AnalyzedProgram::from_spec(spec.clone());
    graph.device_mode = snapshot.device_mode;
    graph.keep_authored_constants = snapshot.keep_authored_constants;
    graph.locale_pack = snapshot
        .package_reader_digest
        .as_ref()
        .map(|d| load_reader_image(&snapshot.reader_images, d, "package"))
        .transpose()?;
    let payloads = match encoding {
        SnapshotEncoding::CompactSexp => &snapshot.compact_payloads,
        SnapshotEncoding::Bfab => &snapshot.bfab_payloads,
    };
    let mut info = BTreeMap::new();
    let mut pending = Vec::new();
    for (idx, ev) in snapshot.local_modules.iter().enumerate() {
        let bytes = payloads.get(&format!("local:{idx}")).ok_or_else(|| {
            pkg_issue_file(
                "missing_provider_handle",
                &ev.rel_path,
                "missing local payload",
            )
        })?;
        let digest = match encoding {
            SnapshotEncoding::CompactSexp => &ev.compact_digest,
            SnapshotEncoding::Bfab => &ev.bfab_digest,
        };
        let unit = decode_verified_unit(
            bytes,
            digest,
            &ev.source_hash,
            &ev.rel_path,
            encoding,
            external_defs,
            "local module",
        )?;
        if unit.provider_units.iter().next().is_some() {
            return Err(pkg_issue_file(
                "unsupported_package_shape",
                &ev.rel_path,
                "unexpected carried provider",
            ));
        }
        let reader = load_reader_image(&snapshot.reader_images, &ev.reader_digest, &ev.rel_path)?;
        let path = normalize_path(&root.join(&ev.rel_path));
        let id = ModuleId::for_spec(&spec, ev.module_segments.clone());
        let surface = collect_export_surface(&unit.hir, &unit.interner);
        let exports: Vec<_> = surface.keys().cloned().collect();
        if exports != ev.export_names {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                &ev.rel_path,
                "export surface disagrees with evidence",
            ));
        }
        let interface = extract_verified_interface(
            &unit,
            &exports,
            &path.display().to_string(),
            ExportIdentityContext {
                provider: "package".to_owned(),
                package: snapshot.package_name.clone(),
                module_path: ev.module_segments.clone(),
            },
        )?;
        info.insert(ev.rel_path.clone(), (id.clone(), path.clone(), surface));
        pending.push((ev, id, path, unit, reader, exports, interface));
    }
    let mut carried_links = BTreeMap::new();
    for (ev, id, path, unit, reader, exports, interface) in pending {
        let mut links = BTreeMap::new();
        let mut namespace_exports = BTreeMap::new();
        for item in &unit.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if import.target.is_some() {
                continue;
            }
            let interner = &unit.interner;
            let import_path = interner.resolve(import.path);
            let bindings: Vec<String> = if import.selective {
                vec![import_path.to_owned()]
            } else {
                import
                    .items
                    .iter()
                    .map(|e| interner.resolve(e.alias.unwrap_or(e.name)).to_owned())
                    .collect()
            };
            for binding in bindings {
                let link = ev.links.get(&binding).ok_or_else(|| {
                    pkg_issue_file(
                        "missing_provider_handle",
                        &ev.rel_path,
                        format!("missing link `{binding}`"),
                    )
                })?;
                let VerifiedLinkTarget::Local(target) = &link.target else {
                    return Err(pkg_issue_file(
                        "unsupported_package_shape",
                        &ev.rel_path,
                        "external link in local graph",
                    ));
                };
                if link.import_path != import_path
                    || !local_target_matches(&spec, &path, import_path, &root.join(target))
                {
                    return Err(pkg_issue_file(
                        "conflicting_provider_handle",
                        &ev.rel_path,
                        "link disagrees with import",
                    ));
                }
                let (target_id, target_path, target_exports) =
                    info.get(target).ok_or_else(|| {
                        pkg_issue_file(
                            "missing_provider_handle",
                            &ev.rel_path,
                            "missing link target",
                        )
                    })?;
                if target_id == &id || links.insert(binding.clone(), target_path.clone()).is_some()
                {
                    return Err(pkg_issue_file(
                        "conflicting_provider_handle",
                        &ev.rel_path,
                        "duplicate or self link",
                    ));
                }
                namespace_exports.insert(binding.clone(), target_exports.clone());
                graph
                    .imports
                    .insert_local(id.clone(), binding, target_id.clone());
            }
        }
        if links.len() != ev.links.len() {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                &ev.rel_path,
                "extra link evidence",
            ));
        }
        carried_links.insert(path.clone(), links);
        if ev.is_entry {
            graph.entry = Some(id.clone());
            graph.roots.push(id.clone());
        }
        if graph
            .nodes
            .insert(
                id,
                AnalyzedProgramNode {
                    path,
                    module_segments: ev.module_segments.clone(),
                    is_entry: ev.is_entry,
                    analysis: unit,
                    file_interface: interface,
                    export_names: exports,
                    namespace_exports,
                    portable_hir_import_digests: None,
                    expanded_library_imports: Vec::new(),
                    locale_pack: Some(reader),
                },
            )
            .is_some()
        {
            return Err(pkg_issue(
                "conflicting_provider_handle",
                "duplicate module id",
            ));
        }
    }
    graph.carried_links = Some(carried_links);
    graph.routes = build_package_routes(&graph.nodes, snapshot.package_name.as_ref())?;
    Ok(graph)
}

#[cfg(test)]
#[path = "analyze_carried_package_local_test.rs"]
mod tests;
