//! Verified snapshots for general package graphs and external providers.
use super::*;

/// Source-free evidence and canonical payloads for a graph with external providers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiProviderPackageSnapshot {
    /// Version of this evidence format.
    pub version: u8,
    /// Captured package name, if any.
    pub package_name: Option<String>,
    /// Original analyzed package identity.
    pub package_identity: SnapshotPackageIdentity,
    /// Package-relative source root; empty means the package root.
    pub source_root: String,
    /// Package-relative entry file.
    pub entry_path: String,
    /// Whether discovery used a manifest.
    pub manifest_backed: bool,
    /// Manifest bytes and digest, absent for standalone input.
    pub manifest: Option<LocalManifestIdentity>,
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
    /// Providers keyed by their exact import specifier.
    #[serde(deserialize_with = "deserialize_provider_map")]
    pub providers: BTreeMap<String, QualifiedProviderEvidence>,
    /// Cold-resolved import targets, keyed by module and import specifier.
    pub resolved_targets: BTreeMap<String, BTreeMap<String, VerifiedLinkTarget>>,
    /// Digest of the resolution table.
    pub resolution_digest: String,
    /// Content-addressed resolved readers.
    pub reader_images: BTreeMap<String, Vec<u8>>,
    /// Compact canonical payloads by module index.
    pub compact_payloads: BTreeMap<String, Vec<u8>>,
    /// BFAB canonical payloads by module index.
    pub bfab_payloads: BTreeMap<String, Vec<u8>>,
}

fn deserialize_provider_map<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, QualifiedProviderEvidence>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct ProviderMapVisitor;
    impl<'de> serde::de::Visitor<'de> for ProviderMapVisitor {
        type Value = BTreeMap<String, QualifiedProviderEvidence>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("unique provider handles")
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            let mut providers = BTreeMap::new();
            while let Some((key, value)) = map.next_entry::<String, QualifiedProviderEvidence>()? {
                if providers.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate provider handle"));
                }
            }
            Ok(providers)
        }
    }
    deserializer.deserialize_map(ProviderMapVisitor)
}

fn safe_rel(path: &str, allow_empty: bool) -> bool {
    (allow_empty && path.is_empty())
        || (!path.is_empty()
            && path.split('/').all(|part| {
                !part.is_empty() && part != "." && part != ".." && !part.contains('\\')
            }))
}

fn validate_local_shape(snapshot: &MultiProviderPackageSnapshot) -> Result<(), Vec<Diagnostic>> {
    if snapshot.version != 3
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
    let resolution_bytes = postcard::to_allocvec(&snapshot.resolved_targets).map_err(|e| {
        pkg_issue(
            "qualified_snapshot_invalid",
            format!("invalid resolution evidence: {e}"),
        )
    })?;
    if sha256_hex(&resolution_bytes) != snapshot.resolution_digest {
        return Err(pkg_issue(
            "stale_provider_handle",
            "resolution evidence digest mismatch",
        ));
    }
    match (&snapshot.manifest, snapshot.manifest_backed) {
        (Some(manifest), true)
            if manifest.path == "faber.toml" && sha256_hex(&manifest.bytes) == manifest.digest =>
        {
            let source = std::str::from_utf8(&manifest.bytes)
                .map_err(|_| pkg_issue("stale_provider_handle", "manifest is not UTF-8"))?;
            let parsed: crate::manifest::FaberManifest = toml::from_str(source)
                .map_err(|_| pkg_issue("stale_provider_handle", "invalid manifest identity"))?;
            if snapshot.package_identity.name != parsed.package.name
                || snapshot.package_identity.version.as_deref()
                    != Some(parsed.package.version.as_str())
            {
                return Err(pkg_issue(
                    "stale_provider_handle",
                    "manifest package identity mismatch",
                ));
            }
            let manifest_root = if parsed.paths.source == "." {
                ""
            } else {
                parsed.paths.source.as_str()
            };
            if snapshot
                .package_name
                .as_deref()
                .is_some_and(|name| name != parsed.package.name)
                || snapshot.source_root != manifest_root
            {
                return Err(pkg_issue(
                    "stale_provider_handle",
                    "manifest package identity mismatch",
                ));
            }
        }
        (None, false) if !snapshot.package_identity.name.is_empty() => {}
        _ => {
            return Err(pkg_issue(
                "stale_provider_handle",
                "manifest identity mismatch",
            ));
        }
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
    if entries != 1
        || snapshot.resolved_targets.len() != snapshot.local_modules.len()
        || snapshot
            .resolved_targets
            .keys()
            .any(|path| !paths.contains(path))
    {
        return Err(pkg_issue(
            "unsupported_package_shape",
            "expected exactly one entry",
        ));
    }
    Ok(())
}

/// Capture a standalone file or manifest-backed graph with verified providers.
///
/// # Errors
/// Rejects missing source hashes, readers, edges, provider bindings and invalid HIR.
pub fn capture_multi_provider_package_snapshot(
    program: &AnalyzedProgram,
    package_name: Option<String>,
    source_hashes: &BTreeMap<PathBuf, String>,
    providers: &[QualifiedProviderInput],
    expected_manifest_digest: Option<&str>,
) -> Result<MultiProviderPackageSnapshot, Vec<Diagnostic>> {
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
    let manifest = if spec.manifest_backed {
        let bytes = std::fs::read(spec.package_root.join("faber.toml")).map_err(|e| {
            pkg_issue(
                "missing_provider_handle",
                format!("cannot read manifest identity: {e}"),
            )
        })?;
        Some(LocalManifestIdentity {
            path: "faber.toml".to_owned(),
            digest: sha256_hex(&bytes),
            bytes,
        })
    } else {
        None
    };
    if expected_manifest_digest
        .is_some_and(|expected| manifest.as_ref().map(|m| m.digest.as_str()) != Some(expected))
    {
        return Err(pkg_issue(
            "stale_provider_handle",
            "manifest changed since cold analysis",
        ));
    }
    let path_to_rel: BTreeMap<_, _> = program
        .nodes
        .values()
        .map(|n| Ok((n.path.clone(), rel_posix_path(&spec.package_root, &n.path)?)))
        .collect::<Result<_, Vec<Diagnostic>>>()?;
    let mut result = MultiProviderPackageSnapshot {
        version: 3,
        package_identity: capture_package_identity(program)?,
        package_name,
        source_root: rel_posix_path(&spec.package_root, &spec.source_root)?,
        entry_path: rel_posix_path(&spec.package_root, &spec.entry)?,
        manifest_backed: spec.manifest_backed,
        manifest,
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
        providers: BTreeMap::new(),
        resolved_targets: BTreeMap::new(),
        resolution_digest: String::new(),
        reader_images: BTreeMap::new(),
        compact_payloads: BTreeMap::new(),
        bfab_payloads: BTreeMap::new(),
    };
    if let Some(pack) = &program.locale_pack {
        result.package_reader_digest = Some(store_reader_image(&mut result.reader_images, pack)?);
    }
    for supplied in providers {
        let mut provider = supplied.clone();
        let carried = program
            .nodes
            .values()
            .find_map(|node| node.analysis.provider_units.get(&provider.import_path))
            .ok_or_else(|| {
                pkg_issue_file(
                    "missing_provider_handle",
                    &provider.import_path,
                    "missing live provider",
                )
            })?;
        let unit = carried.lock_unit().ok_or_else(|| {
            pkg_issue_file(
                "failed_provider_handle",
                &provider.import_path,
                "failed live provider",
            )
        })?;
        for (path, supplied_nested) in provider.analysis.provider_units.iter() {
            let live_nested = unit.nested.get(path).ok_or_else(|| {
                pkg_issue_file(
                    "conflicting_provider_handle",
                    path,
                    "supplied nested provider is not live",
                )
            })?;
            if single_provider_wire_digest(path, supplied_nested)?
                != single_provider_wire_digest(path, live_nested)?
            {
                return Err(pkg_issue_file(
                    "conflicting_provider_handle",
                    path,
                    "supplied nested provider differs from live closure",
                ));
            }
        }
        provider.analysis.provider_units = unit.nested.clone();
        drop(unit);
        verify_provider_input_matches_live(program, &provider)?;
        let key = &provider.import_path;
        let reader_digest = store_reader_image(&mut result.reader_images, &provider.locale_pack)?;
        let (compact, compact_digest, bfab, bfab_digest) = encode_unit_pair(
            &provider.analysis,
            &provider.source_hash,
            key,
            &BTreeSet::new(),
        )?;
        let mut exports = provider.export_names.clone();
        exports.sort();
        exports.dedup();
        let evidence = QualifiedProviderEvidence {
            import_path: key.clone(),
            identity: provider.identity.clone(),
            source_hash: provider.source_hash.clone(),
            compact_digest,
            bfab_digest,
            reader_digest,
            export_names: exports,
        };
        if result.providers.insert(key.clone(), evidence).is_some() {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                key,
                "duplicate provider",
            ));
        }
        result
            .compact_payloads
            .insert(format!("provider:{key}"), compact);
        result.bfab_payloads.insert(format!("provider:{key}"), bfab);
    }
    for (idx, (id, node)) in program.nodes.iter().enumerate() {
        let rel = &path_to_rel[&node.path];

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
        let mut resolutions = BTreeMap::new();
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
                let target = if let Some(target_id) = edges.get(&binding) {
                    let target = program
                        .nodes
                        .get(target_id)
                        .and_then(|n| path_to_rel.get(&n.path))
                        .ok_or_else(|| {
                            pkg_issue_file("missing_provider_handle", rel, "missing local target")
                        })?;
                    let resolved = crate::import_graph::resolve_import(
                        spec,
                        &program.library_resolver,
                        &node.path,
                        path,
                    );
                    let crate::import_graph::ImportResolution::Local(resolved_path) = resolved
                    else {
                        return Err(pkg_issue_file(
                            "unsupported_package_shape",
                            rel,
                            "import does not resolve to a local module",
                        ));
                    };
                    if normalize_path(&resolved_path)
                        != normalize_path(&spec.package_root.join(target))
                    {
                        return Err(pkg_issue_file(
                            "conflicting_provider_handle",
                            rel,
                            "local edge disagrees with resolved import",
                        ));
                    }
                    VerifiedLinkTarget::Local(target.clone())
                } else if let Some(provider) = result.providers.get(path) {
                    let resolved = node.expanded_library_imports.iter().any(|imp| {
                        let specifier = format!(
                            "{}:{}",
                            imp.module.import_provider,
                            imp.module.module_path.join("/")
                        );
                        let canonical = format!(
                            "{}:{}",
                            imp.module.package,
                            imp.module.module_path.join("/")
                        );
                        (path == specifier || path == canonical)
                            && provider.identity.package.as_deref()
                                == Some(imp.module.package.as_str())
                            && provider.identity.module_path == imp.module.module_path
                    });
                    if !resolved || node.analysis.provider_units.get(path).is_none() {
                        return Err(pkg_issue_file(
                            "missing_provider_handle",
                            rel,
                            "provider binding lacks a matching resolved and carried import",
                        ));
                    }
                    VerifiedLinkTarget::ExternalProvider(path.to_owned())
                } else {
                    return Err(pkg_issue_file(
                        "missing_provider_handle",
                        rel,
                        format!("missing link for `{binding}`"),
                    ));
                };
                if resolutions
                    .insert(path.to_owned(), target.clone())
                    .is_some_and(|prior| prior != target)
                {
                    return Err(pkg_issue_file(
                        "conflicting_provider_handle",
                        rel,
                        "inconsistent resolution",
                    ));
                }
                if links
                    .insert(
                        binding,
                        VerifiedImportLink {
                            import_path: path.to_owned(),
                            target,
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
        if node
            .analysis
            .resolver
            .deprecated_io_console(&node.analysis.interner)
            .is_some()
        {
            use radix_module::semantic::deprecated_io::CONSOLE;
            if !result.providers.contains_key(CONSOLE)
                || node.analysis.provider_units.get(CONSOLE).is_none()
            {
                return Err(pkg_issue_file(
                    "missing_provider_handle",
                    rel,
                    "missing implicit console provider",
                ));
            }
            let target = VerifiedLinkTarget::ExternalProvider(CONSOLE.to_owned());
            let link = VerifiedImportLink {
                import_path: CONSOLE.to_owned(),
                target: target.clone(),
            };
            if links
                .insert(CONSOLE.to_owned(), link.clone())
                .is_some_and(|prior| prior != link)
                || resolutions
                    .insert(CONSOLE.to_owned(), target.clone())
                    .is_some_and(|prior| prior != target)
            {
                return Err(pkg_issue_file(
                    "conflicting_provider_handle",
                    rel,
                    "conflicting implicit console binding",
                ));
            }
        }
        if links
            .values()
            .filter(|link| matches!(link.target, VerifiedLinkTarget::Local(_)))
            .count()
            != edges.len()
        {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                rel,
                "unmatched local edge",
            ));
        }
        result.resolved_targets.insert(rel.clone(), resolutions);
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
    let resolution_bytes = postcard::to_allocvec(&result.resolved_targets).map_err(|e| {
        pkg_issue(
            "qualified_snapshot_encode_failed",
            format!("resolution encoding failed: {e}"),
        )
    })?;
    result.resolution_digest = sha256_hex(&resolution_bytes);
    for key in result.providers.keys() {
        if !result.local_modules.iter().any(|module| module.links.values().any(|link| matches!(&link.target, VerifiedLinkTarget::ExternalProvider(target) if target == key))) {
            return Err(pkg_issue_file("missing_provider_handle", key, "unused provider"));
        }
    }
    validate_local_shape(&result)?;

    Ok(result)
}

/// Encode a complete snapshot as bytes suitable for storage.
///
/// # Errors
/// Rejects invalid evidence or serialization failure.
pub fn encode_multi_provider_package_snapshot(
    snapshot: &MultiProviderPackageSnapshot,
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
pub fn decode_multi_provider_package_snapshot(
    bytes: &[u8],
) -> Result<MultiProviderPackageSnapshot, Vec<Diagnostic>> {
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

/// Reconstruct a graph without source reads, requiring independently supplied provider evidence.
///
/// # Errors
/// Rejects stale readers, corrupt payloads, mismatched exports and invalid links.
pub fn reconstruct_multi_provider_package(
    snapshot: &MultiProviderPackageSnapshot,
    virtual_root: &Path,
    encoding: SnapshotEncoding,
    expected_providers: &BTreeMap<String, QualifiedProviderEvidence>,
    expected_manifest_digest: Option<&str>,
    external_defs: Option<&ExternalDefinitionMap>,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    validate_local_shape(snapshot)?;
    if expected_manifest_digest.is_some_and(|expected| {
        snapshot.manifest.as_ref().map(|m| m.digest.as_str()) != Some(expected)
    }) {
        return Err(pkg_issue(
            "stale_provider_handle",
            "manifest digest differs from expected identity",
        ));
    }
    if &snapshot.providers != expected_providers {
        return Err(pkg_issue(
            "stale_provider_handle",
            "provider evidence does not match expected handles",
        ));
    }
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
    let expected_keys: BTreeSet<_> = (0..snapshot.local_modules.len())
        .map(|idx| format!("local:{idx}"))
        .chain(
            snapshot
                .providers
                .keys()
                .map(|key| format!("provider:{key}")),
        )
        .collect();
    if payloads.keys().cloned().collect::<BTreeSet<_>>() != expected_keys {
        return Err(pkg_issue(
            "conflicting_provider_handle",
            "missing or extra payload handle",
        ));
    }
    let mut provider_info = BTreeMap::new();
    let mut seen_ids = BTreeSet::new();
    let mut seen_paths = BTreeSet::new();
    for (key, ev) in &snapshot.providers {
        if key.is_empty() || key != &ev.import_path {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                key,
                "invalid provider key",
            ));
        }
        let digest = match encoding {
            SnapshotEncoding::CompactSexp => &ev.compact_digest,
            SnapshotEncoding::Bfab => &ev.bfab_digest,
        };
        let bytes = payloads.get(&format!("provider:{key}")).ok_or_else(|| {
            pkg_issue_file("missing_provider_handle", key, "missing provider payload")
        })?;
        let mut unit = decode_verified_unit(
            bytes,
            digest,
            &ev.source_hash,
            key,
            encoding,
            external_defs,
            "provider",
        )?;
        if unit
            .module_identity
            .as_ref()
            .is_some_and(|identity| identity != &ev.identity)
        {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                key,
                "provider identity mismatch",
            ));
        }
        unit.module_identity = Some(ev.identity.clone());
        let reader = load_reader_image(&snapshot.reader_images, &ev.reader_digest, key)?;
        let path = graph::snapshot_provider_path(&spec.entry, key, &spec.source_root);
        let segments = crate::modules::module_segments_for_virtual_file(&spec.source_root, &path);
        let id = snapshot.package_identity.module_id(segments.clone());
        if !seen_ids.insert(id.clone()) || !seen_paths.insert(path.clone()) {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                key,
                "duplicate provider identity",
            ));
        }
        let surface = collect_export_surface(&unit.hir, &unit.interner);
        let exports: Vec<_> = surface.keys().cloned().collect();
        if exports != ev.export_names {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                key,
                "provider export surface disagrees with evidence",
            ));
        }
        let interface = extract_verified_interface(
            &unit,
            &exports,
            &path.display().to_string(),
            ExportIdentityContext {
                provider: ev.identity.provider.clone(),
                package: ev.identity.package.clone(),
                module_path: ev.identity.module_path.clone(),
            },
        )?;
        provider_info.insert(key.clone(), (id.clone(), path.clone(), surface));
        graph.nodes.insert(
            id,
            AnalyzedProgramNode {
                path,
                module_segments: segments,
                is_entry: false,
                analysis: unit,
                file_interface: interface,
                export_names: exports,
                namespace_exports: BTreeMap::new(),
                portable_hir_import_digests: None,
                expanded_library_imports: Vec::new(),
                locale_pack: Some(reader),
            },
        );
    }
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
        let id = snapshot
            .package_identity
            .module_id(ev.module_segments.clone());
        if !seen_ids.insert(id.clone()) || !seen_paths.insert(path.clone()) {
            return Err(pkg_issue_file(
                "conflicting_provider_handle",
                &ev.rel_path,
                "duplicate graph identity",
            ));
        }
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
    // Only real local module paths belong in the source-closure builder;
    // synthetic provider paths must never be recorded as source inputs.
    let local_path_to_id: BTreeMap<PathBuf, ModuleId> = info
        .values()
        .map(|(id, path, _)| (path.clone(), id.clone()))
        .collect();
    let mut graph_builder = ModuleGraphBuilder::new(&local_path_to_id);
    let mut carried_links = BTreeMap::new();
    let mut used_providers = BTreeSet::new();
    for (ev, id, path, unit, reader, exports, interface) in pending {
        let Some(root) = graph_builder.record_root(&path) else {
            return Err(pkg_issue_file(
                "missing_provider_handle",
                &ev.rel_path,
                "missing graph mapping for local module",
            ));
        };
        let mut links = BTreeMap::new();
        let mut namespace_exports = BTreeMap::new();
        let resolutions = snapshot.resolved_targets.get(&ev.rel_path).ok_or_else(|| {
            pkg_issue_file(
                "missing_provider_handle",
                &ev.rel_path,
                "missing resolution evidence",
            )
        })?;
        let mut used_resolutions = BTreeSet::new();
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
                if link.import_path != import_path
                    || resolutions.get(import_path) != Some(&link.target)
                {
                    return Err(pkg_issue_file(
                        "conflicting_provider_handle",
                        &ev.rel_path,
                        "link disagrees with import",
                    ));
                }
                used_resolutions.insert(import_path.to_owned());
                let (target_id, target_path, target_exports) = match &link.target {
                    VerifiedLinkTarget::Local(target) => info.get(target).ok_or_else(|| {
                        pkg_issue_file(
                            "missing_provider_handle",
                            &ev.rel_path,
                            "missing local target",
                        )
                    })?,
                    VerifiedLinkTarget::ExternalProvider(target) => {
                        if target != import_path {
                            return Err(pkg_issue_file(
                                "conflicting_provider_handle",
                                &ev.rel_path,
                                "provider link disagrees with import",
                            ));
                        }
                        used_providers.insert(target.clone());
                        provider_info.get(target).ok_or_else(|| {
                            pkg_issue_file(
                                "missing_provider_handle",
                                &ev.rel_path,
                                "missing provider target",
                            )
                        })?
                    }
                };
                if target_id == &id || links.insert(binding.clone(), target_path.clone()).is_some()
                {
                    return Err(pkg_issue_file(
                        "conflicting_provider_handle",
                        &ev.rel_path,
                        "duplicate or self link",
                    ));
                }
                namespace_exports.insert(binding.clone(), target_exports.clone());
                match &link.target {
                    VerifiedLinkTarget::Local(_) => {
                        graph_builder.insert_local(&root, binding, target_path.clone());
                    }
                    VerifiedLinkTarget::ExternalProvider(_) => {
                        graph_builder.insert_local_without_provenance(
                            id.clone(),
                            binding,
                            target_id.clone(),
                        );
                    }
                }
            }
        }
        if unit
            .resolver
            .deprecated_io_console(&unit.interner)
            .is_some()
        {
            use radix_module::semantic::deprecated_io::CONSOLE;
            let link = ev.links.get(CONSOLE).ok_or_else(|| {
                pkg_issue_file(
                    "missing_provider_handle",
                    &ev.rel_path,
                    "missing implicit console link",
                )
            })?;
            let expected = VerifiedLinkTarget::ExternalProvider(CONSOLE.to_owned());
            if link.import_path != CONSOLE
                || link.target != expected
                || resolutions.get(CONSOLE) != Some(&expected)
            {
                return Err(pkg_issue_file(
                    "conflicting_provider_handle",
                    &ev.rel_path,
                    "invalid implicit console link",
                ));
            }
            let (target_id, target_path, _) = provider_info.get(CONSOLE).ok_or_else(|| {
                pkg_issue_file(
                    "missing_provider_handle",
                    &ev.rel_path,
                    "missing implicit console provider",
                )
            })?;
            if let Some(previous) = links.insert(CONSOLE.to_owned(), target_path.clone())
                && previous != *target_path
            {
                return Err(pkg_issue_file(
                    "conflicting_provider_handle",
                    &ev.rel_path,
                    "conflicting implicit console binding",
                ));
            }
            graph_builder.insert_local_without_provenance(
                id.clone(),
                CONSOLE.to_owned(),
                target_id.clone(),
            );
            used_providers.insert(CONSOLE.to_owned());
            used_resolutions.insert(CONSOLE.to_owned());
        }
        if links.len() != ev.links.len() || used_resolutions.len() != resolutions.len() {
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
    if used_providers.len() != provider_info.len() {
        return Err(pkg_issue(
            "conflicting_provider_handle",
            "unused provider evidence",
        ));
    }
    graph.imports = graph_builder.finish();
    graph::expand_verified_providers(
        &mut graph,
        &provider_info,
        &info,
        snapshot.package_name.as_ref(),
        &snapshot.package_identity,
        &mut carried_links,
    )?;
    graph.carried_links = Some(carried_links);
    graph.routes = build_package_routes(&graph.nodes, snapshot.package_name.as_ref())?;
    Ok(graph)
}

#[cfg(test)]
#[path = "analyze_carried_package_multi_test.rs"]
mod tests;

#[path = "analyze_carried_package_multi_graph.rs"]
mod graph;
