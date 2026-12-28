//! Content-addressed `BlobStore` and metadata persistence for [`super::unified_cache`].
//!
//! Stores verified `#339` frontend-skip baselines alongside canonical HIR snapshot payloads
//! (compact S-expression, BFAB, evidence JSON, and reader locale pack images), enforcing atomic
//! temp-file commits and digest verification on every read.

use super::{CacheProfile, UNIFIED_CACHE_SCHEMA_VERSION, sha256_file};
use radix::module::hir::HirItemKind;
use radix::module::hir::serialize::from_analyzed_with_omitted_providers;
use radix::program::analyze::analyze_carried_package::{
    LocalPackageSnapshot, capture_local_package_snapshot_with_manifest_identity,
    decode_local_package_snapshot, encode_local_package_snapshot,
    reconstruct_local_package_with_manifest_identity,
};
use radix::program::analyze::analyze_carried_package::{
    MultiProviderPackageSnapshot, QualifiedProviderEvidence, QualifiedProviderInput,
    capture_multi_provider_package_snapshot, decode_multi_provider_package_snapshot,
    encode_multi_provider_package_snapshot, reconstruct_multi_provider_package,
};
use radix::program::analyze::{self, AnalyzedProgram, IncrementalPackageNode};
use radix::program::import_graph::{ImportResolution, resolve_import};
use radix::program::ir_cache::{
    ArtifactTier, BlobReadOutcome, BlobStore, DerivationKey, FileStateDigest, FrontendSkipBaseline,
    FrontendSkipBaselineModule, HirInitMode, ImportBindingKind, InputCaptureContext,
    LogicalModuleId, ModuleArtifactRecord, ObservedImport, PackageInputFingerprint,
    PackageInstanceId, PayloadDigest, PayloadEncoding, ProviderCarriageMode, Sha256Hex,
    TRANSPORT_REUSE_SCHEMA_VERSION, TierPolicy, TierProfile, TransportReuseEvidence,
    TransportReuseKey, compute_own_unit_wire_digest, compute_retained_provider_closure_digest,
};
use radix::program::library::{LibraryInterfaceCache, library_cached_provider_evidence};
use radix::program::paths::normalize_path;
use radix_hir_fhir::{encode_canonical_bfab, encode_canonical_sexp_compact, validate_hir_artifact};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;

pub(super) const METADATA_FILE_NAME: &str = "metadata.json";

#[derive(Clone)]
pub(super) enum CacheSnapshot {
    Local(LocalPackageSnapshot),
    Multi(MultiProviderPackageSnapshot),
}

/// Serde mirror for [`FrontendSkipBaselineModule`] persisted in `metadata.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SerializedBaselineModule {
    pub(super) evidence: radix::program::ir_cache::FrontendSkipModuleEvidence,
    transport_reuse: TransportReuseEvidence,
    artifact: ModuleArtifactRecord,
}

impl SerializedBaselineModule {
    fn from_baseline(m: &FrontendSkipBaselineModule) -> Self {
        Self {
            evidence: m.evidence.clone(),
            transport_reuse: m.transport_reuse.clone(),
            artifact: m.artifact.clone(),
        }
    }

    fn into_baseline(self) -> FrontendSkipBaselineModule {
        FrontendSkipBaselineModule {
            evidence: self.evidence,
            transport_reuse: self.transport_reuse,
            artifact: self.artifact,
        }
    }
}

/// Serde mirror for [`FrontendSkipBaseline`] persisted in `metadata.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SerializedBaseline {
    input_fingerprint: PackageInputFingerprint,
    pub(super) policy_digest: Sha256Hex,
    encoding: PayloadEncoding,
    hir_schema_version: u32,
    wire_shape_hash: u64,
    host_float_widen: bool,
    carriage_mode: ProviderCarriageMode,
    supports_rational: bool,
    rational_checked: bool,
    pub(super) modules: BTreeMap<String, SerializedBaselineModule>,
    library_facts: radix::program::ir_cache::FrontendSkipLibraryFacts,
    template_deps: Option<radix::program::ir_cache::PackageTemplateDeps>,
}

impl SerializedBaseline {
    fn from_baseline(b: &FrontendSkipBaseline) -> Self {
        Self {
            input_fingerprint: b.input_fingerprint.clone(),
            policy_digest: b.policy_digest.clone(),
            encoding: b.encoding,
            hir_schema_version: b.hir_schema_version,
            wire_shape_hash: b.wire_shape_hash,
            host_float_widen: b.host_float_widen,
            carriage_mode: b.carriage_mode,
            supports_rational: b.supports_rational,
            rational_checked: b.rational_checked,
            modules: b
                .modules
                .iter()
                .map(|(k, v)| (k.clone(), SerializedBaselineModule::from_baseline(v)))
                .collect(),
            library_facts: b.library_facts.clone(),
            template_deps: b.template_deps.clone(),
        }
    }

    pub(super) fn to_baseline(&self) -> FrontendSkipBaseline {
        FrontendSkipBaseline {
            input_fingerprint: self.input_fingerprint.clone(),
            policy_digest: self.policy_digest.clone(),
            encoding: self.encoding,
            hir_schema_version: self.hir_schema_version,
            wire_shape_hash: self.wire_shape_hash,
            host_float_widen: self.host_float_widen,
            carriage_mode: self.carriage_mode,
            supports_rational: self.supports_rational,
            rational_checked: self.rational_checked,
            modules: self
                .modules
                .iter()
                .map(|(k, v)| (k.clone(), v.clone().into_baseline()))
                .collect(),
            library_facts: self.library_facts.clone(),
            template_deps: self.template_deps.clone(),
        }
    }
}

/// Persisted metadata linking a verified `#339` [`FrontendSkipBaseline`] with content-addressed
/// snapshot payloads stored in [`BlobStore`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CachedEntryRecord {
    schema_version: u32,
    pub(super) package_id: PackageInstanceId,
    pub(super) package_root: String,
    pub(super) entry_path: String,
    pub(super) profile: CacheProfile,
    pub(super) target_profile_digest: Sha256Hex,
    pub(super) diagnostic_policy_digest: Sha256Hex,
    pub(super) policy_digest: Sha256Hex,
    pub(super) providers: BTreeMap<String, QualifiedProviderEvidence>,
    pub(super) evidence_blob: PayloadDigest,
    compact_blobs: BTreeMap<String, PayloadDigest>,
    bfab_blobs: BTreeMap<String, PayloadDigest>,
    reader_blobs: BTreeMap<String, PayloadDigest>,
    pub(super) baseline: SerializedBaseline,
    pub(super) record_digest: Sha256Hex,
}

impl CachedEntryRecord {
    fn compute_digest(&self) -> Result<Sha256Hex, String> {
        let mut copy = self.clone();
        copy.record_digest = Sha256Hex::of_bytes(b"zero");
        let bytes = serde_json::to_vec(&copy).map_err(|err| err.to_string())?;
        Ok(Sha256Hex::of_bytes(&bytes))
    }

    pub(super) fn verify_integrity(&self) -> Result<(), String> {
        if self.schema_version != UNIFIED_CACHE_SCHEMA_VERSION {
            return Err(format!(
                "unsupported unified cache schema version {} (expected {UNIFIED_CACHE_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        let expected = self.compute_digest()?;
        if expected != self.record_digest {
            return Err(format!(
                "metadata digest mismatch: expected `{expected}`, found `{}`",
                self.record_digest
            ));
        }
        Ok(())
    }
}

pub(super) fn check_eligible_shape(program: &AnalyzedProgram) -> Result<Option<String>, String> {
    let ext_imports: BTreeSet<String> = program
        .nodes
        .values()
        .flat_map(|node| {
            node.expanded_library_imports.iter().map(|imp| {
                format!(
                    "{}:{}",
                    imp.module.package,
                    imp.module.module_path.join("/")
                )
            })
        })
        .collect();
    if program.nodes.is_empty()
        || (!program.spec.manifest_backed
            && (!program.spec.explicit_file_input || program.nodes.len() != 1))
        || !program.spec.templates.is_empty()
    {
        return Err(format!(
            "unsupported shape: manifest_backed={}, local_modules={}, external_providers={}, templates={}",
            program.spec.manifest_backed,
            program.nodes.len(),
            ext_imports.len(),
            program.spec.templates.len()
        ));
    }
    Ok(ext_imports.into_iter().next())
}

// Kept in sync with the snapshot verifier's HIR export surface until that
// collector is exposed for reuse.
fn provider_export_names(analysis: &radix::module::driver::AnalyzedModule) -> Vec<String> {
    analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            radix::module::semantic::passes::visibility_annotation::hir_item_export_tier(
                &item.annotations,
                &analysis.interner,
            )?;
            let symbol = match &item.kind {
                HirItemKind::Function(item) => Some(item.name),
                HirItemKind::Struct(item) => Some(item.name),
                HirItemKind::Enum(item) => Some(item.name),
                HirItemKind::Interface(item) => Some(item.name),
                HirItemKind::TypeAlias(item) => Some(item.name),
                HirItemKind::Constant(item) => Some(item.name),
                HirItemKind::Space(item) => Some(item.name),
                HirItemKind::Schema(_) | HirItemKind::Import(_) => None,
            }?;
            Some(analysis.interner.resolve(symbol).to_owned())
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn persist_fresh_entry(
    entry_dir: &Path,
    meta_path: &Path,
    blobs: &BlobStore,
    pkg_id: &PackageInstanceId,
    program: &AnalyzedProgram,
    lib_cache: &mut LibraryInterfaceCache,
    captured: analyze::CapturedFrontendSkipPackage,
    profile: &CacheProfile,
    target_profile_digest: &Sha256Hex,
    diag_policy_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<Sha256Hex, String> {
    check_eligible_shape(program)?;
    let observed_imports = collect_observed_imports(program);
    let input_ctx = InputCaptureContext {
        package: pkg_id,
        spec: &program.spec,
        library_resolver: &program.library_resolver,
        include_proba: false,
        norma_identity: super::super::super::ir_cache_driver::resolve_norma_identity(
            &program.library_resolver,
        )?,
        extra_package_files: &[],
        parsed_files: &[],
        observed_imports: &observed_imports,
    };
    let input_fingerprint = PackageInputFingerprint::capture(&input_ctx)
        .map_err(|err| format!("capture input fingerprint: {err}"))?;
    let manifest_digest = expected_manifest_digest(&input_fingerprint)?;
    let mut source_hashes = BTreeMap::new();
    for node in program.nodes.values() {
        source_hashes.insert(node.path.clone(), sha256_file(&node.path)?);
    }
    let package_name = program.spec.manifest_backed.then(|| pkg_id.name.clone());
    let mut bindings = BTreeMap::new();
    for (node_id, node) in &program.nodes {
        for (path, _) in node.analysis.provider_units.iter() {
            let resolved_module =
                match resolve_import(&program.spec, &program.library_resolver, &node.path, path) {
                    ImportResolution::Local(target)
                    | ImportResolution::Template { path: target, .. } => {
                        let target = normalize_path(&target);
                        if !program.imports.local_edges(node_id).iter().any(|(_, id)| {
                            program
                                .nodes
                                .get(id)
                                .is_some_and(|local| normalize_path(&local.path) == target)
                        }) {
                            return Err(format!(
                                "local provider `{path}` has no matching graph edge"
                            ));
                        }
                        continue;
                    }
                    ImportResolution::Library(module) => module,
                    ImportResolution::Unsupported => {
                        return Err(format!("missing provider resolution for `{path}`"));
                    }
                    ImportResolution::Error(diagnostic) => {
                        return Err(format!("resolve provider `{path}`: {}", diagnostic.message));
                    }
                };
            let mut resolved = false;
            for binding in &node.expanded_library_imports {
                let module = &binding.module;
                let suffix = module.module_path.join("/");
                if path != format!("{}:{suffix}", module.import_provider)
                    && path != format!("{}:{suffix}", module.package)
                {
                    continue;
                }
                if module.package != resolved_module.package
                    || module.module_path != resolved_module.module_path
                    || normalize_path(&module.interface_path)
                        != normalize_path(&resolved_module.interface_path)
                {
                    return Err(format!("provider `{path}` disagrees with live resolution"));
                }
                resolved = true;
                if let Some(previous) = bindings.insert(path.to_owned(), binding.clone())
                    && (previous.module.package != binding.module.package
                        || previous.module.module_path != binding.module.module_path
                        || previous.module.interface_path != binding.module.interface_path)
                {
                    return Err(format!("conflicting provider resolution for `{path}`"));
                }
            }
            if !resolved {
                return Err(format!("missing provider resolution for `{path}`"));
            }
        }
    }
    let snapshot = if bindings.is_empty() {
        CacheSnapshot::Local(
            capture_local_package_snapshot_with_manifest_identity(
                program,
                package_name,
                &source_hashes,
                manifest_digest,
            )
            .map_err(|diags| format!("local snapshot capture failed: {diags:?}"))?,
        )
    } else {
        let mut inputs = Vec::new();
        for (import_path, binding) in bindings {
            let evidence =
                library_cached_provider_evidence(&binding, &program.library_resolver, lib_cache)
                    .map_err(|diag| format!("load external provider analysis: {}", diag.message))?;
            let analysis = evidence.analysis.clone();
            let export_names = provider_export_names(&analysis);
            inputs.push(QualifiedProviderInput {
                import_path,
                identity: evidence.identity.clone(),
                source_hash: evidence.source_hash.to_owned(),
                locale_pack: evidence.locale_pack.clone(),
                analysis,
                export_names,
            });
        }
        CacheSnapshot::Multi(
            capture_multi_provider_package_snapshot(
                program,
                package_name,
                &source_hashes,
                &inputs,
                manifest_digest,
            )
            .map_err(|diags| format!("snapshot capture failed: {diags:?}"))?,
        )
    };

    let mut modules = BTreeMap::new();
    let mut closure_memo = BTreeMap::new();
    for (source_path, evidence) in captured.modules {
        let (mod_id, node) = program
            .nodes
            .iter()
            .find(|(_, n)| {
                n.path
                    .strip_prefix(&program.spec.package_root)
                    .ok()
                    .and_then(|p| p.to_str())
                    .map(|s| s.replace('\\', "/"))
                    .as_deref()
                    == Some(source_path.as_str())
            })
            .ok_or_else(|| format!("missing node for `{source_path}`"))?;
        let local_edges: BTreeMap<String, String> = program
            .imports
            .local_edges(mod_id)
            .into_iter()
            .filter_map(|(binding, target_id)| {
                let target_node = program.nodes.get(target_id)?;
                let rel = target_node
                    .path
                    .strip_prefix(&program.spec.package_root)
                    .ok()
                    .and_then(|p| p.to_str())
                    .map(|s| s.replace('\\', "/"))?;
                Some((binding.clone(), rel))
            })
            .collect();
        let omitted_providers: BTreeSet<String> = local_edges.keys().cloned().collect();
        let content_hash = sha256_file(&node.path)?;
        if evidence.source_sha256.as_str() != content_hash
            || source_hashes.get(&node.path) != Some(&content_hash)
            || input_fingerprint
                .source_files
                .get(&source_path)
                .is_some_and(|digest| digest != &evidence.source_sha256)
        {
            return Err(format!("source changed during capture: `{source_path}`"));
        }
        let rel_path = node
            .path
            .strip_prefix(&program.spec.source_root)
            .ok()
            .and_then(|p| p.to_str())
            .map(|s| s.replace('\\', "/"))
            .unwrap_or_else(|| source_path.clone());
        let own_unit_digest =
            compute_own_unit_wire_digest(&node.analysis, &content_hash, &rel_path)
                .map_err(|err| format!("own unit digest: {err}"))?;
        let retained_provider_closure_digest = compute_retained_provider_closure_digest(
            &node.analysis.provider_units,
            Some(&omitted_providers),
            &mut closure_memo,
        )
        .map_err(|err| format!("closure digest: {err}"))?;
        let logical_id = LogicalModuleId::new(pkg_id.clone(), &source_path)
            .map_err(|err| format!("logical module id: {err}"))?;
        let key = TransportReuseKey {
            schema_version: TRANSPORT_REUSE_SCHEMA_VERSION,
            encoding: PayloadEncoding::Text,
            tier: ArtifactTier::Hir,
            hir_schema_version: radix_hir_fhir::SCHEMA_VERSION,
            wire_shape_hash: 0,
            host_float_widen: profile.host_float_widen,
            init_mode: HirInitMode::Eager,
            supports_rational: profile.supports_rational,
            policy_digest: policy_digest.clone(),
            carriage_mode: profile.carriage_mode,
            omitted_providers,
            source_path: source_path.clone(),
            relative_path: rel_path,
            local_edges,
            external_providers: evidence.external_providers.clone(),
            own_unit_digest,
            retained_provider_closure_digest,
        };
        let transport_reuse =
            TransportReuseEvidence::build(key).map_err(|err| format!("transport reuse: {err}"))?;
        let payload_digest = PayloadDigest::compute(b"hir-placeholder", PayloadEncoding::Text);
        let artifact = ModuleArtifactRecord {
            module: logical_id,
            display_name: Some(source_path.clone()),
            tier: ArtifactTier::Hir,
            profile: TierProfile {
                schema_version: radix_hir_fhir::SCHEMA_VERSION,
                provider_carriage: profile.carriage_mode,
                policy: TierPolicy::Hir {
                    host_float_widen: profile.host_float_widen,
                    init_mode: HirInitMode::Eager,
                },
            },
            derivation_key: DerivationKey::parse(
                "unified.corpus",
                Sha256Hex::of_bytes(source_path.as_bytes()).as_str(),
            )
            .map_err(|err| format!("derivation key: {err}"))?,
            payload_digest,
            metadata_digest: None,
        };
        modules.insert(
            source_path,
            FrontendSkipBaselineModule {
                evidence,
                transport_reuse,
                artifact,
            },
        );
    }

    let baseline = FrontendSkipBaseline {
        input_fingerprint,
        policy_digest: policy_digest.clone(),
        encoding: PayloadEncoding::Text,
        hir_schema_version: radix_hir_fhir::SCHEMA_VERSION,
        wire_shape_hash: 0,
        host_float_widen: profile.host_float_widen,
        carriage_mode: profile.carriage_mode,
        supports_rational: profile.supports_rational,
        rational_checked: true,
        modules,
        library_facts: captured.library_facts,
        template_deps: None,
    };

    let (bytes, providers) = match &snapshot {
        CacheSnapshot::Multi(snapshot) => (
            encode_multi_provider_package_snapshot(snapshot)
                .map_err(|d| format!("encode snapshot: {d:?}"))?,
            snapshot.providers.clone(),
        ),
        CacheSnapshot::Local(snapshot) => (
            encode_local_package_snapshot(snapshot)
                .map_err(|d| format!("encode local snapshot: {d:?}"))?,
            BTreeMap::new(),
        ),
    };
    let (evidence_blob, _) = blobs
        .publish_bytes(&bytes, PayloadEncoding::Bfab)
        .map_err(|err| format!("publish snapshot: {err}"))?;
    let compact_blobs = BTreeMap::new();
    let bfab_blobs = BTreeMap::new();
    let reader_blobs = BTreeMap::new();
    let mut record = CachedEntryRecord {
        schema_version: UNIFIED_CACHE_SCHEMA_VERSION,
        package_id: pkg_id.clone(),
        package_root: program.spec.package_root.display().to_string(),
        entry_path: program.spec.entry.display().to_string(),
        profile: *profile,
        target_profile_digest: target_profile_digest.clone(),
        diagnostic_policy_digest: diag_policy_digest.clone(),
        policy_digest: policy_digest.clone(),
        providers,
        evidence_blob,
        compact_blobs,
        bfab_blobs,
        reader_blobs,
        baseline: SerializedBaseline::from_baseline(&baseline),
        record_digest: Sha256Hex::of_bytes(b"zero"),
    };
    record.record_digest = record.compute_digest()?;
    write_metadata(entry_dir, meta_path, &record)?;
    Ok(record.record_digest)
}

fn read_verified_blob(
    blobs: &BlobStore,
    digest: &PayloadDigest,
    label: &str,
) -> Result<Vec<u8>, String> {
    match blobs
        .read_verified(digest)
        .map_err(|err| format!("blob `{label}` read error: {err}"))?
    {
        BlobReadOutcome::Hit(bytes) => Ok(bytes),
        BlobReadOutcome::Miss(reason) => Err(format!("blob `{label}` integrity miss: {reason:?}")),
    }
}

pub(super) fn load_snapshot_from_blobs(
    blobs: &BlobStore,
    record: &CachedEntryRecord,
) -> Result<CacheSnapshot, String> {
    let ev_bytes = read_verified_blob(blobs, &record.evidence_blob, "evidence")?;
    if !record.compact_blobs.is_empty()
        || !record.bfab_blobs.is_empty()
        || !record.reader_blobs.is_empty()
    {
        return Err("unexpected snapshot blob references".to_owned());
    }
    if record.providers.is_empty() {
        decode_local_package_snapshot(&ev_bytes)
            .map(CacheSnapshot::Local)
            .map_err(|d| format!("decode local snapshot: {d:?}"))
    } else {
        decode_multi_provider_package_snapshot(&ev_bytes)
            .map(CacheSnapshot::Multi)
            .map_err(|d| format!("decode multi-provider snapshot: {d:?}"))
    }
}

fn expected_manifest_digest(fingerprint: &PackageInputFingerprint) -> Result<Option<&str>, String> {
    match (&fingerprint.manifest_file, fingerprint.manifest_backed) {
        (FileStateDigest::Present { sha256 }, true) => Ok(Some(sha256.as_str())),
        (FileStateDigest::Absent, false) => Ok(None),
        _ => Err("manifest identity disagrees with package discovery".to_owned()),
    }
}

pub(super) fn reconstruct_snapshot(
    snapshot: &CacheSnapshot,
    root: &Path,
    profile: &CacheProfile,
    record: &CachedEntryRecord,
) -> Result<AnalyzedProgram, String> {
    let modules = match snapshot {
        CacheSnapshot::Local(snapshot) => &snapshot.local_modules,
        CacheSnapshot::Multi(snapshot) => &snapshot.local_modules,
    };
    if modules.len() != record.baseline.modules.len()
        || modules.iter().any(|module| {
            record
                .baseline
                .modules
                .get(&module.rel_path)
                .is_none_or(|baseline| {
                    baseline.evidence.source_sha256.as_str() != module.source_hash
                })
        })
    {
        return Err("snapshot sources disagree with frontend evidence".to_owned());
    }
    let result = match snapshot {
        CacheSnapshot::Local(snapshot) => {
            let expected = expected_manifest_digest(&record.baseline.input_fingerprint)?;
            if expected.is_none() && snapshot.manifest.is_some() {
                return Err("standalone snapshot contains a manifest".to_owned());
            }
            reconstruct_local_package_with_manifest_identity(
                snapshot,
                root,
                profile.encoding,
                expected,
                None,
            )
        }
        CacheSnapshot::Multi(snapshot) => {
            let expected = expected_manifest_digest(&record.baseline.input_fingerprint)?;
            if expected.is_none() && snapshot.manifest.is_some() {
                return Err("standalone snapshot contains a manifest".to_owned());
            }
            reconstruct_multi_provider_package(
                snapshot,
                root,
                profile.encoding,
                &record.providers,
                expected,
                None,
            )
        }
    };
    result.map_err(|diags| {
        diags.first().map_or_else(
            || "snapshot reconstruction failed".to_owned(),
            |d| d.message.clone(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn splice_and_reconstruct_partial(
    base_snapshot: &CacheSnapshot,
    base_record: &CachedEntryRecord,
    inc_prog: &analyze::IncrementalPackageProgram,
    package_root: &Path,
    profile: &CacheProfile,
    blobs: &BlobStore,
    entry_dir: &Path,
    meta_path: &Path,
) -> Result<(AnalyzedProgram, Sha256Hex), String> {
    let mut updated_snapshot = base_snapshot.clone();
    let mut updated_record = base_record.clone();

    let omitted_all_local: BTreeSet<String> = inc_prog
        .nodes
        .values()
        .flat_map(|node| match node {
            IncrementalPackageNode::Analyzed(a) => a
                .analysis
                .provider_units
                .iter()
                .map(|(k, _)| k.to_owned())
                .collect::<Vec<_>>(),
            IncrementalPackageNode::Skipped(_) | IncrementalPackageNode::ReloadedLazy(_) => {
                Vec::new()
            }
        })
        .collect();

    for node in inc_prog.nodes.values() {
        let IncrementalPackageNode::Analyzed(analyzed) = node else {
            continue;
        };
        let rel_path = analyzed
            .path
            .strip_prefix(package_root)
            .ok()
            .and_then(|p| p.to_str())
            .map(|s| s.replace('\\', "/"))
            .ok_or_else(|| {
                format!(
                    "analyzed path outside package root: {}",
                    analyzed.path.display()
                )
            })?;
        let modules = match &mut updated_snapshot {
            CacheSnapshot::Local(snapshot) => &mut snapshot.local_modules,
            CacheSnapshot::Multi(snapshot) => &mut snapshot.local_modules,
        };
        let Some((idx, mod_ev)) = modules
            .iter_mut()
            .enumerate()
            .find(|(_, m)| m.rel_path == rel_path)
        else {
            return Err(format!(
                "module `{rel_path}` missing from baseline snapshot"
            ));
        };
        let source_hash = sha256_file(&analyzed.path)?;
        let evidence = inc_prog
            .fresh_evidence
            .get(&analyzed.path)
            .ok_or_else(|| format!("missing fresh evidence for `{rel_path}`"))?;
        if evidence.source_sha256.as_str() != source_hash {
            return Err(format!(
                "source changed during partial capture: `{rel_path}`"
            ));
        }
        let mut artifact = from_analyzed_with_omitted_providers(
            &analyzed.analysis,
            &source_hash,
            &rel_path,
            &omitted_all_local,
        );
        artifact.analysis_stamp = 0;
        validate_hir_artifact(&artifact)
            .map_err(|err| format!("validate spliced HIR for `{rel_path}`: {err}"))?;
        let compact = encode_canonical_sexp_compact(&artifact)
            .map_err(|err| format!("encode spliced compact HIR for `{rel_path}`: {err}"))?
            .into_bytes();
        let bfab = encode_canonical_bfab(&artifact)
            .map_err(|err| format!("encode spliced BFAB HIR for `{rel_path}`: {err}"))?;
        mod_ev.source_hash = source_hash;
        mod_ev.compact_digest = handroll::sha256_hex(&compact);
        mod_ev.bfab_digest = handroll::sha256_hex(&bfab);
        let key = format!("local:{idx}");
        match &mut updated_snapshot {
            CacheSnapshot::Local(snapshot) => {
                snapshot.compact_payloads.insert(key.clone(), compact);
                snapshot.bfab_payloads.insert(key, bfab);
            }
            CacheSnapshot::Multi(snapshot) => {
                snapshot.compact_payloads.insert(key.clone(), compact);
                snapshot.bfab_payloads.insert(key, bfab);
            }
        }

        let entry = updated_record
            .baseline
            .modules
            .get_mut(&rel_path)
            .ok_or_else(|| format!("missing baseline evidence for `{rel_path}`"))?;
        entry.evidence = evidence.clone();
    }

    let graph = reconstruct_snapshot(&updated_snapshot, package_root, profile, &updated_record)?;
    let ev_bytes = match &updated_snapshot {
        CacheSnapshot::Multi(snapshot) => encode_multi_provider_package_snapshot(snapshot)
            .map_err(|d| format!("encode snapshot: {d:?}"))?,
        CacheSnapshot::Local(snapshot) => encode_local_package_snapshot(snapshot)
            .map_err(|d| format!("encode local snapshot: {d:?}"))?,
    };
    let (evidence_blob, _) = blobs
        .publish_bytes(&ev_bytes, PayloadEncoding::Text)
        .map_err(|err| format!("publish updated evidence blob: {err}"))?;
    updated_record.evidence_blob = evidence_blob;
    updated_record.record_digest = updated_record.compute_digest()?;
    write_metadata(entry_dir, meta_path, &updated_record)?;
    Ok((graph, updated_record.record_digest))
}

fn write_metadata(
    entry_dir: &Path,
    meta_path: &Path,
    record: &CachedEntryRecord,
) -> Result<(), String> {
    fs::create_dir_all(entry_dir)
        .map_err(|err| format!("create cache dir `{}`: {err}", entry_dir.display()))?;
    let bytes = serde_json::to_vec_pretty(record).map_err(|err| err.to_string())?;
    let mut tmp = tempfile::NamedTempFile::new_in(entry_dir).map_err(|err| {
        format!(
            "create cache metadata tmp in `{}`: {err}",
            entry_dir.display()
        )
    })?;
    tmp.write_all(&bytes).map_err(|err| {
        format!(
            "write cache metadata tmp in `{}`: {err}",
            entry_dir.display()
        )
    })?;
    tmp.as_file().sync_all().map_err(|err| {
        format!(
            "sync cache metadata tmp in `{}`: {err}",
            entry_dir.display()
        )
    })?;
    tmp.persist(meta_path).map_err(|err| {
        format!(
            "commit cache metadata `{}`: {}",
            meta_path.display(),
            err.error
        )
    })?;
    Ok(())
}

fn collect_observed_imports(program: &AnalyzedProgram) -> Vec<ObservedImport> {
    program
        .nodes
        .values()
        .flat_map(|node| {
            node.expanded_library_imports
                .iter()
                .map(|imp| ObservedImport {
                    from_file: node.path.clone(),
                    specifier: format!(
                        "{}:{}",
                        imp.module.package,
                        imp.module.module_path.join("/")
                    ),
                    alias: imp.binding.clone(),
                    import_kind: if imp.selective {
                        ImportBindingKind::Selective
                    } else {
                        ImportBindingKind::Named
                    },
                })
        })
        .collect()
}
