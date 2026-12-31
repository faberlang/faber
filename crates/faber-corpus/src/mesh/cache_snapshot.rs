//! Snapshot capture and `#339` `FrontendSkipBaseline` construction for [`super::cache`].

use super::CacheProfile;
use super::cache_store::{BaselineWire, make_record};
use radix::module::driver::Config;
use radix::program::LibraryImportBinding;
use radix::program::analyze::analyze_carried_package::{
    QualifiedProviderEvidence, QualifiedProviderInput,
    capture_local_package_snapshot_with_manifest_identity, capture_multi_provider_package_snapshot,
    collect_export_surface, encode_local_package_snapshot, encode_multi_provider_package_snapshot,
};
use radix::program::analyze::{self, AnalysisSeams, AnalyzedProgram};
use radix::program::import_graph::{ImportResolution, resolve_import};
use radix::program::ir_cache::{
    ArtifactTier, DiagnosticReplayPolicy, FrontendSkipBaseline, FrontendSkipBaselineModule,
    HirInitMode, ImportBindingKind, InputCaptureContext, NormaIdentity, ObservedImport,
    PackageInputFingerprint, PackageInstanceId, PayloadDigest, PayloadEncoding,
    ProviderCarriageMode, Sha256Hex, TRANSPORT_REUSE_SCHEMA_VERSION, TransportReuseEvidence,
    TransportReuseKey, V2HeadRoute, compute_own_unit_wire_digest,
    compute_retained_provider_closure_digest,
};
use radix::program::library::{LibraryInterfaceCache, library_cached_provider_evidence};
use radix::program::paths::normalize_path;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};

pub(super) fn ensure_out_of_tree(cache_root: &Path) -> Result<(), String> {
    if cache_root
        .components()
        .any(|c| matches!(c, Component::Normal(s) if s == "corpus"))
    {
        return Err(format!(
            "refusing cache root inside corpus tree: {}",
            cache_root.display()
        ));
    }
    Ok(())
}

pub(super) fn sha256_file(path: &Path) -> Result<String, String> {
    fs::read(path)
        .map(|b| handroll::sha256_hex(&b))
        .map_err(|e| format!("read `{}`: {e}", path.display()))
}

pub(super) fn route_for(prefix: &str, key_material: &str) -> Result<V2HeadRoute, String> {
    let hex = handroll::sha256_hex(key_material.as_bytes());
    V2HeadRoute::new(&format!("{prefix}_{}", &hex[..32])).map_err(|e| format!("route: {e}"))
}

pub(super) fn policy_digests(cfg: &Config, profile: &CacheProfile) -> (Sha256Hex, Sha256Hex) {
    let diag_json =
        serde_json::to_vec(&DiagnosticReplayPolicy::from_config(cfg)).unwrap_or_default();
    let diag_digest = Sha256Hex::of_bytes(&diag_json);
    let loc_id = cfg
        .locale_pack
        .as_ref()
        .map_or("en", |p| p.metadata.id.as_str());
    let loc_hash = cfg
        .locale_pack
        .as_ref()
        .and_then(|p| postcard::to_allocvec(&p.to_image()).ok())
        .map_or_else(
            || Sha256Hex::of_bytes(loc_id.as_bytes()),
            |b| Sha256Hex::of_bytes(&b),
        );
    let lib_home = cfg
        .library_home
        .as_deref()
        .map_or("", |p| p.to_str().unwrap_or(""));
    let raw = format!(
        "mesh-v2|w={}|r={}|k={}|e={:?}|hs={}|dp={}|loc={loc_id}|lh={}|ed={:?}|lib={lib_home}|v={}",
        profile.host_float_widen,
        profile.supports_rational,
        profile.keep_authored_constants,
        profile.encoding,
        radix_hir_fhir::SCHEMA_VERSION,
        diag_digest.as_str(),
        loc_hash.as_str(),
        cfg.edition,
        env!("CARGO_PKG_VERSION"),
    );
    (diag_digest, Sha256Hex::of_bytes(raw.as_bytes()))
}

pub(super) fn norma_identity(
    cfg: &Config,
    entry: &Path,
    seams: &AnalysisSeams,
) -> Result<NormaIdentity, String> {
    let eff = analyze::effective_package_config(cfg, entry, seams.locale_loader)
        .map_err(|d| format!("effective config: {d:?}"))?;
    let root = analyze::package_root_for_input(entry);
    let resolver =
        (seams.resolver_for_package)(&eff, &root).map_err(|d| format!("resolver: {d:?}"))?;
    faber_cli_core::commands::ir_cache_driver::resolve_norma_identity(&resolver)
}

pub(super) fn pkg_id(entry: &Path) -> Result<PackageInstanceId, String> {
    let identity = radix::program::discovery::discover_package(entry)
        .ok()
        .map(|spec| radix::program::artifact_plan::package_id_from_spec(&spec));
    let name = identity
        .as_ref()
        .map_or("corpus_pkg", |id| id.name.as_str());
    let version = identity
        .as_ref()
        .and_then(|id| id.version.as_deref())
        .unwrap_or("standalone");
    PackageInstanceId::new(name, version, "root").map_err(|e| format!("package id: {e}"))
}

pub(super) fn capture_snapshot(
    program: &AnalyzedProgram,
    lib_cache: &mut LibraryInterfaceCache,
    manifest_digest: Option<&str>,
) -> Result<(Vec<u8>, BTreeMap<String, QualifiedProviderEvidence>, bool), String> {
    let mut hashes = BTreeMap::new();
    for node in program.nodes.values() {
        hashes.insert(node.path.clone(), sha256_file(&node.path)?);
    }
    let pkg_name = program.spec.manifest_backed.then(|| {
        radix::program::manifest::read_manifest(&program.spec.package_root.join("faber.toml"))
            .map(|m| m.package.name)
            .unwrap_or_else(|_| {
                program
                    .spec
                    .package_root
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("pkg")
                    .to_owned()
            })
    });
    let bindings = collect_external_bindings(program)?;
    if bindings.is_empty() {
        let snap = capture_local_package_snapshot_with_manifest_identity(
            program,
            pkg_name,
            &hashes,
            manifest_digest,
        )
        .map_err(|d| format!("{d:?}"))?;
        Ok((
            encode_local_package_snapshot(&snap).map_err(|d| format!("{d:?}"))?,
            BTreeMap::new(),
            false,
        ))
    } else {
        let mut inputs = Vec::with_capacity(bindings.len());
        for (import_path, binding) in bindings {
            let ev =
                library_cached_provider_evidence(&binding, &program.library_resolver, lib_cache)
                    .map_err(|d| d.message)?;
            let analysis = ev.analysis.clone();
            let export_names = collect_export_surface(&analysis.hir, &analysis.interner)
                .into_keys()
                .collect();
            inputs.push(QualifiedProviderInput {
                import_path,
                identity: ev.identity.clone(),
                source_hash: ev.source_hash.to_owned(),
                locale_pack: ev.locale_pack.clone(),
                analysis,
                export_names,
            });
        }
        let snap = capture_multi_provider_package_snapshot(
            program,
            pkg_name,
            &hashes,
            &inputs,
            manifest_digest,
        )
        .map_err(|d| format!("{d:?}"))?;
        Ok((
            encode_multi_provider_package_snapshot(&snap).map_err(|d| format!("{d:?}"))?,
            snap.providers,
            true,
        ))
    }
}

fn collect_external_bindings(
    program: &AnalyzedProgram,
) -> Result<BTreeMap<String, LibraryImportBinding>, String> {
    let mut out = BTreeMap::new();
    for (node_id, node) in &program.nodes {
        for (path, _) in node.analysis.provider_units.iter() {
            let resolved =
                match resolve_import(&program.spec, &program.library_resolver, &node.path, path) {
                    ImportResolution::Local(t) | ImportResolution::Template { path: t, .. } => {
                        let norm = normalize_path(&t);
                        if !program.imports.local_edges(node_id).iter().any(|(_, id)| {
                            program
                                .nodes
                                .get(id)
                                .is_some_and(|l| normalize_path(&l.path) == norm)
                        }) {
                            return Err(format!("missing local edge for `{path}`"));
                        }
                        continue;
                    }
                    ImportResolution::Library(m) => m,
                    ImportResolution::Unsupported => return Err(format!("unresolved `{path}`")),
                    ImportResolution::Error(d) => return Err(d.message),
                };
            let binding = node
                .expanded_library_imports
                .iter()
                .find(|b| {
                    let sfx = b.module.module_path.join("/");
                    (path == format!("{}:{sfx}", b.module.import_provider)
                        || path == format!("{}:{sfx}", b.module.package))
                        && b.module.package == resolved.package
                        && b.module.module_path == resolved.module_path
                        && normalize_path(&b.module.interface_path)
                            == normalize_path(&resolved.interface_path)
                })
                .ok_or_else(|| format!("missing binding for `{path}`"))?;
            out.insert(path.to_owned(), binding.clone());
        }
    }
    Ok(out)
}

pub(super) fn build_baseline(
    program: &AnalyzedProgram,
    pid: &PackageInstanceId,
    captured: analyze::CapturedFrontendSkipPackage,
    profile: &CacheProfile,
    policy_digest: &Sha256Hex,
) -> Result<BaselineWire, String> {
    let observed: Vec<ObservedImport> = program
        .nodes
        .values()
        .flat_map(|n| {
            n.expanded_library_imports.iter().map(|i| ObservedImport {
                from_file: n.path.clone(),
                specifier: format!("{}:{}", i.module.package, i.module.module_path.join("/")),
                alias: i.binding.clone(),
                import_kind: if i.selective {
                    ImportBindingKind::Selective
                } else {
                    ImportBindingKind::Named
                },
            })
        })
        .collect();
    let norma = faber_cli_core::commands::ir_cache_driver::resolve_norma_identity(
        &program.library_resolver,
    )?;
    let fp = PackageInputFingerprint::capture(&InputCaptureContext {
        package: pid,
        spec: &program.spec,
        library_resolver: &program.library_resolver,
        include_proba: false,
        norma_identity: norma,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed,
    })
    .map_err(|e| format!("{e}"))?;
    let mut modules = BTreeMap::new();
    let mut memo = BTreeMap::new();
    for (src, evidence) in captured.modules {
        let (mid, node) = program
            .nodes
            .iter()
            .find(|(_, n)| {
                n.path
                    .strip_prefix(&program.spec.package_root)
                    .ok()
                    .and_then(Path::to_str)
                    .map(|s| s.replace('\\', "/"))
                    .as_deref()
                    == Some(src.as_str())
            })
            .ok_or_else(|| format!("missing node `{src}`"))?;
        let local_edges: BTreeMap<String, String> = program
            .imports
            .local_edges(mid)
            .into_iter()
            .filter_map(|(b, tid)| {
                Some((
                    b.clone(),
                    program
                        .nodes
                        .get(tid)?
                        .path
                        .strip_prefix(&program.spec.package_root)
                        .ok()?
                        .to_str()?
                        .replace('\\', "/"),
                ))
            })
            .collect();
        let omitted: BTreeSet<String> = local_edges.keys().cloned().collect();
        let rel = node
            .path
            .strip_prefix(&program.spec.source_root)
            .ok()
            .and_then(Path::to_str)
            .map_or_else(|| src.clone(), |s| s.replace('\\', "/"));
        let own =
            compute_own_unit_wire_digest(&node.analysis, evidence.source_sha256.as_str(), &rel)
                .map_err(|e| format!("{e}"))?;
        let closure = compute_retained_provider_closure_digest(
            &node.analysis.provider_units,
            Some(&omitted),
            &mut memo,
        )
        .map_err(|e| format!("{e}"))?;
        let tr = TransportReuseEvidence::build(TransportReuseKey {
            schema_version: TRANSPORT_REUSE_SCHEMA_VERSION,
            encoding: PayloadEncoding::Text,
            tier: ArtifactTier::Hir,
            hir_schema_version: radix_hir_fhir::SCHEMA_VERSION,
            wire_shape_hash: 0,
            host_float_widen: profile.host_float_widen,
            init_mode: HirInitMode::Eager,
            supports_rational: profile.supports_rational,
            policy_digest: policy_digest.clone(),
            carriage_mode: ProviderCarriageMode::OmitCarried,
            omitted_providers: omitted,
            source_path: src.clone(),
            relative_path: rel,
            local_edges,
            external_providers: evidence.external_providers.clone(),
            own_unit_digest: own,
            retained_provider_closure_digest: closure,
        })
        .map_err(|e| format!("{e}"))?;
        let artifact = make_record(
            pid,
            &src,
            PayloadDigest::compute(b"p", PayloadEncoding::Text),
            profile,
        )?;
        modules.insert(
            src,
            FrontendSkipBaselineModule {
                evidence,
                transport_reuse: tr,
                artifact,
            },
        );
    }
    Ok(BaselineWire::from_baseline(&FrontendSkipBaseline {
        input_fingerprint: fp,
        policy_digest: policy_digest.clone(),
        encoding: PayloadEncoding::Text,
        hir_schema_version: radix_hir_fhir::SCHEMA_VERSION,
        wire_shape_hash: 0,
        host_float_widen: profile.host_float_widen,
        carriage_mode: ProviderCarriageMode::OmitCarried,
        supports_rational: profile.supports_rational,
        rational_checked: true,
        modules,
        library_facts: captured.library_facts,
        template_deps: None,
    }))
}
