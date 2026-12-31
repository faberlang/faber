//! Out-of-tree corpus IR cache backed directly by [`V2Store`] and `blob_envelope`.
//!
//! Uses advisory `lifetime.lock` (shared for reads/writes) + `commit.lock` (exclusive head swap),
//! Zstd-1 `FBRB` envelopes via `V2Store`, and zero `sync_all()` calls. Never writes inside
//! `corpus/` and always reports `verdicts_reused = false`.

#[cfg(test)]
#[path = "cache_test.rs"]
mod cache_test;

use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix::module::driver::Config;
use radix::program::LibraryImportBinding;
use radix::program::analyze::analyze_carried_package::{
    LocalPackageSnapshot, MultiProviderPackageSnapshot, QualifiedProviderEvidence,
    QualifiedProviderInput, SnapshotEncoding,
    capture_local_package_snapshot_with_manifest_identity, capture_multi_provider_package_snapshot,
    collect_export_surface, decode_local_package_snapshot, decode_multi_provider_package_snapshot,
    encode_local_package_snapshot, encode_multi_provider_package_snapshot,
    reconstruct_local_package_with_manifest_identity, reconstruct_multi_provider_package,
};
use radix::program::analyze::{
    self, AnalysisSeams, AnalyzedProgram, FrontendSkipAttempt, IncrementalPackageNode,
};
use radix::program::import_graph::{ImportResolution, resolve_import};
use radix::program::ir_cache::{
    ArtifactTier, BlobReadOutcome, DerivationKey, DiagnosticReplayPolicy, EntryMetadata,
    FileStateDigest, FrontendSkipBaseline, FrontendSkipBaselineModule, FrontendSkipLibraryFacts,
    FrontendSkipModuleEvidence, GenerationManifest, HirInitMode, ImportBindingKind,
    InputCaptureContext, LogicalModuleId, ModuleArtifactRecord, NormaIdentity, ObservedImport,
    PackageInputFingerprint, PackageInstanceId, PayloadDigest, PayloadEncoding,
    ProviderCarriageMode, Sha256Hex, TRANSPORT_REUSE_SCHEMA_VERSION, TierPolicy, TierProfile,
    TransportReuseEvidence, TransportReuseKey, V2HeadRoute, V2MissReason, V2SnapshotOutcome,
    V2SnapshotView, V2Store, compute_own_unit_wire_digest,
    compute_retained_provider_closure_digest,
};
use radix::program::library::{LibraryInterfaceCache, library_cached_provider_evidence};
use radix::program::paths::normalize_path;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};

const CACHE_META_SCHEMA: u32 = 1;
const SNAPSHOT_SLOT: &str = "snapshot.bfab";
const META_SLOT: &str = "meta.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct CacheProfile {
    pub(super) host_float_widen: bool,
    pub(super) supports_rational: bool,
    pub(super) keep_authored_constants: bool,
    pub(super) encoding: SnapshotEncoding,
}

impl Default for CacheProfile {
    fn default() -> Self {
        Self {
            host_float_widen: false,
            supports_rational: false,
            keep_authored_constants: true,
            encoding: SnapshotEncoding::CompactSexp,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum CacheStatus {
    Hit,
    PartialHit,
    Miss,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum CacheMissReason {
    Cold,
    ChangedModule { module_ids: Vec<String> },
    DiagnosticPolicyChanged,
    PolicyMismatch { detail: String },
    CorruptEntry { detail: String },
    WarningBearingBuild,
    IneligibleShape { detail: String },
    StoreError { detail: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct CacheTelemetry {
    pub(super) status: CacheStatus,
    pub(super) miss_reason: Option<CacheMissReason>,
    pub(super) reanalyzed_modules: u64,
    pub(super) skipped_modules: u64,
    pub(super) changed_module_ids: Vec<String>,
    pub(super) verdicts_reused: bool,
}

impl CacheTelemetry {
    fn hit(skipped: u64) -> Self {
        Self {
            status: CacheStatus::Hit,
            miss_reason: None,
            reanalyzed_modules: 0,
            skipped_modules: skipped,
            changed_module_ids: Vec::new(),
            verdicts_reused: false,
        }
    }

    fn miss(reason: CacheMissReason, reanalyzed: u64, changed_module_ids: Vec<String>) -> Self {
        Self {
            status: CacheStatus::Miss,
            miss_reason: Some(reason),
            reanalyzed_modules: reanalyzed,
            skipped_modules: 0,
            changed_module_ids,
            verdicts_reused: false,
        }
    }
}

pub(super) struct CachedAnalysis {
    pub(super) graph: AnalyzedProgram,
    pub(super) library_cache: Option<LibraryInterfaceCache>,
    pub(super) frontend_analyses: u64,
    pub(super) library_interfaces_analyzed: u64,
    pub(super) telemetry: CacheTelemetry,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheMeta {
    schema: u32,
    package_id: PackageInstanceId,
    package_root: String,
    policy_digest: Sha256Hex,
    diag_policy_digest: Sha256Hex,
    manifest_digest: Option<String>,
    providers: BTreeMap<String, QualifiedProviderEvidence>,
    multi_provider: bool,
    baseline: Option<BaselineWire>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BaselineModWire {
    evidence: FrontendSkipModuleEvidence,
    transport_reuse: TransportReuseEvidence,
    artifact: ModuleArtifactRecord,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BaselineWire {
    input_fingerprint: PackageInputFingerprint,
    policy_digest: Sha256Hex,
    encoding: PayloadEncoding,
    hir_schema_version: u32,
    wire_shape_hash: u64,
    host_float_widen: bool,
    carriage_mode: ProviderCarriageMode,
    supports_rational: bool,
    rational_checked: bool,
    modules: BTreeMap<String, BaselineModWire>,
    library_facts: FrontendSkipLibraryFacts,
}

impl BaselineWire {
    fn from_baseline(b: &FrontendSkipBaseline) -> Self {
        let modules = b
            .modules
            .iter()
            .map(|(k, m)| {
                (
                    k.clone(),
                    BaselineModWire {
                        evidence: m.evidence.clone(),
                        transport_reuse: m.transport_reuse.clone(),
                        artifact: m.artifact.clone(),
                    },
                )
            })
            .collect();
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
            modules,
            library_facts: b.library_facts.clone(),
        }
    }
    fn into_baseline(self) -> FrontendSkipBaseline {
        let modules = self
            .modules
            .into_iter()
            .map(|(k, m)| {
                (
                    k,
                    FrontendSkipBaselineModule {
                        evidence: m.evidence,
                        transport_reuse: m.transport_reuse,
                        artifact: m.artifact,
                    },
                )
            })
            .collect();
        FrontendSkipBaseline {
            input_fingerprint: self.input_fingerprint,
            policy_digest: self.policy_digest,
            encoding: self.encoding,
            hir_schema_version: self.hir_schema_version,
            wire_shape_hash: self.wire_shape_hash,
            host_float_widen: self.host_float_widen,
            carriage_mode: self.carriage_mode,
            supports_rational: self.supports_rational,
            rational_checked: self.rational_checked,
            modules,
            library_facts: self.library_facts,
            template_deps: None,
        }
    }
}

enum Snapshot {
    Local(LocalPackageSnapshot),
    Multi(MultiProviderPackageSnapshot),
}

fn ensure_out_of_tree(cache_root: &Path) -> Result<(), String> {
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

fn sha256_file(path: &Path) -> Result<String, String> {
    fs::read(path)
        .map(|b| handroll::sha256_hex(&b))
        .map_err(|e| format!("read `{}`: {e}", path.display()))
}

fn route_for(prefix: &str, key_material: &str) -> Result<V2HeadRoute, String> {
    let hex = handroll::sha256_hex(key_material.as_bytes());
    V2HeadRoute::new(&format!("{prefix}_{}", &hex[..32])).map_err(|e| format!("route: {e}"))
}

fn policy_digests(cfg: &Config, profile: &CacheProfile) -> (Sha256Hex, Sha256Hex) {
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

fn norma_identity(
    cfg: &Config,
    entry: &Path,
    seams: &AnalysisSeams,
) -> Result<NormaIdentity, String> {
    let eff = analyze::effective_package_config(cfg, entry, seams.locale_loader)
        .map_err(|d| format!("effective config: {d:?}"))?;
    let root = analyze::package_root_for_input(entry);
    let resolver =
        (seams.resolver_for_package)(&eff, &root).map_err(|d| format!("resolver: {d:?}"))?;
    super::super::super::ir_cache_driver::resolve_norma_identity(&resolver)
}

fn pkg_id(entry: &Path) -> Result<PackageInstanceId, String> {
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

/// Load a verified cached HIR graph from `V2Store` or analyze fresh and persist.
///
/// Zero `sync_all()`, never writes inside `corpus/`, always sets `telemetry.verdicts_reused = false`.
pub(super) fn load_or_analyze_case(
    cache_root: &Path,
    case_id: &str,
    canonical_entry: &Path,
    cfg: &Config,
    profile: &CacheProfile,
    seams: &AnalysisSeams,
) -> Result<CachedAnalysis, (Vec<Diagnostic>, CacheTelemetry)> {
    let mut cfg = cfg.clone().with_target(Target::HirFhir);
    cfg.keep_authored_constants = profile.keep_authored_constants;
    if let Err(detail) = ensure_out_of_tree(cache_root) {
        return fresh_only(
            &cfg,
            canonical_entry,
            seams,
            CacheMissReason::StoreError { detail },
        );
    }
    let store = V2Store::new(cache_root);
    let (diag_digest, policy_digest) = policy_digests(&cfg, profile);
    if canonical_entry.is_file() {
        load_or_analyze_single(
            &store,
            canonical_entry,
            &cfg,
            profile,
            seams,
            &diag_digest,
            &policy_digest,
        )
    } else {
        load_or_analyze_package(
            &store,
            case_id,
            canonical_entry,
            &cfg,
            profile,
            seams,
            &diag_digest,
            &policy_digest,
        )
    }
}

fn load_or_analyze_single(
    store: &V2Store,
    entry: &Path,
    cfg: &Config,
    profile: &CacheProfile,
    seams: &AnalysisSeams,
    diag_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<CachedAnalysis, (Vec<Diagnostic>, CacheTelemetry)> {
    let (Ok(src_sha), Ok(norma)) = (sha256_file(entry), norma_identity(cfg, entry, seams)) else {
        return fresh_only(
            cfg,
            entry,
            seams,
            CacheMissReason::PolicyMismatch {
                detail: "identity".to_owned(),
            },
        );
    };
    let key = format!(
        "sf|{src_sha}|{}|{}|{}|{}",
        policy_digest.as_str(),
        norma.version,
        norma.source_id,
        norma.digest.as_str()
    );
    let Ok(route) = route_for("sf", &key) else {
        return fresh_only(
            cfg,
            entry,
            seams,
            CacheMissReason::StoreError {
                detail: "route".to_owned(),
            },
        );
    };
    let mut miss_reason = CacheMissReason::Cold;
    if let Ok(Some(lease)) = store.acquire_lifetime_shared() {
        match store.open_snapshot_for_with_lease(&lease, &route) {
            Ok(V2SnapshotOutcome::Hit(view)) => {
                let root = analyze::package_root_for_input(entry);
                match read_meta(&view, diag_digest, policy_digest).and_then(|m| {
                    read_snapshot(&view, m.multi_provider)
                        .and_then(|s| reconstruct(&s, &root, profile, &m))
                }) {
                    Ok(graph) => {
                        return Ok(CachedAnalysis {
                            telemetry: CacheTelemetry::hit(1),
                            graph,
                            library_cache: None,
                            frontend_analyses: 0,
                            library_interfaces_analyzed: 0,
                        });
                    }
                    Err(r) => miss_reason = r,
                }
            }
            Ok(V2SnapshotOutcome::Miss(V2MissReason::NoHead)) | Err(_) => {}
            Ok(V2SnapshotOutcome::Miss(r)) => {
                miss_reason = CacheMissReason::CorruptEntry {
                    detail: format!("{r:?}"),
                };
            }
        }
    }
    let (res, counts) = analyze::phase_counts::measure(|| {
        analyze::analyze_package_retaining_library_cache(cfg, entry, seams)
    });
    let (graph, mut lib_cache) = res.map_err(|d| {
        (
            d,
            CacheTelemetry::miss(miss_reason.clone(), counts.modules_analyzed, Vec::new()),
        )
    })?;
    if graph.diagnostics.is_empty()
        && graph.nodes.len() == 1
        && graph.spec.templates.is_empty()
        && !graph.spec.manifest_backed
    {
        drop(persist_entry(
            store,
            &route,
            entry,
            &graph,
            &mut lib_cache,
            None,
            profile,
            diag_digest,
            policy_digest,
        ));
    }
    Ok(CachedAnalysis {
        graph,
        library_cache: Some(lib_cache),
        frontend_analyses: counts.modules_analyzed,
        library_interfaces_analyzed: counts.library_interfaces_analyzed,
        telemetry: CacheTelemetry::miss(miss_reason, counts.modules_analyzed, Vec::new()),
    })
}

#[allow(clippy::too_many_arguments)]
fn load_or_analyze_package(
    store: &V2Store,
    case_id: &str,
    entry: &Path,
    cfg: &Config,
    profile: &CacheProfile,
    seams: &AnalysisSeams,
    diag_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<CachedAnalysis, (Vec<Diagnostic>, CacheTelemetry)> {
    let Ok(pid) = pkg_id(entry) else {
        return fresh_only(
            cfg,
            entry,
            seams,
            CacheMissReason::StoreError {
                detail: "package id".to_owned(),
            },
        );
    };
    let Ok(route) = route_for("mf", &format!("{case_id}\0{}", entry.display())) else {
        return fresh_only(
            cfg,
            entry,
            seams,
            CacheMissReason::StoreError {
                detail: "route".to_owned(),
            },
        );
    };
    let mut miss_reason = CacheMissReason::Cold;
    if let Ok(Some(lease)) = store.acquire_lifetime_shared() {
        match store.open_snapshot_for_with_lease(&lease, &route) {
            Ok(V2SnapshotOutcome::Hit(view)) => {
                match try_package_hit(
                    &view,
                    entry,
                    cfg,
                    profile,
                    seams,
                    diag_digest,
                    policy_digest,
                ) {
                    Ok(Some(hit)) => return Ok(hit),
                    Ok(None) => {
                        miss_reason = CacheMissReason::ChangedModule {
                            module_ids: Vec::new(),
                        }
                    }
                    Err(r) => miss_reason = r,
                }
            }
            Ok(V2SnapshotOutcome::Miss(V2MissReason::NoHead)) | Err(_) => {}
            Ok(V2SnapshotOutcome::Miss(r)) => {
                miss_reason = CacheMissReason::CorruptEntry {
                    detail: format!("{r:?}"),
                };
            }
        }
    }
    let (res, counts) = analyze::phase_counts::measure(|| {
        analyze::analyze_package_capturing_frontend_skip(cfg, entry, seams, &pid)
    });
    let (graph, mut lib_cache, captured) = res.map_err(|d| {
        (
            d,
            CacheTelemetry::miss(miss_reason.clone(), counts.modules_analyzed, Vec::new()),
        )
    })?;
    if graph.diagnostics.is_empty() && graph.spec.templates.is_empty() {
        match captured {
            Some(cap) => match build_baseline(&graph, &pid, cap, profile, policy_digest) {
                Ok(baseline) => {
                    drop(persist_entry(
                        store,
                        &route,
                        entry,
                        &graph,
                        &mut lib_cache,
                        Some(baseline),
                        profile,
                        diag_digest,
                        policy_digest,
                    ));
                }
                Err(detail) => {
                    miss_reason = CacheMissReason::IneligibleShape { detail };
                }
            },
            None => {
                miss_reason = CacheMissReason::IneligibleShape {
                    detail: "frontend-skip evidence unavailable".to_owned(),
                };
            }
        }
    }
    Ok(CachedAnalysis {
        graph,
        library_cache: Some(lib_cache),
        frontend_analyses: counts.modules_analyzed,
        library_interfaces_analyzed: counts.library_interfaces_analyzed,
        telemetry: CacheTelemetry::miss(miss_reason, counts.modules_analyzed, Vec::new()),
    })
}

fn try_package_hit(
    view: &V2SnapshotView<'_>,
    entry: &Path,
    cfg: &Config,
    profile: &CacheProfile,
    seams: &AnalysisSeams,
    diag_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<Option<CachedAnalysis>, CacheMissReason> {
    let meta = read_meta(view, diag_digest, policy_digest)?;
    let baseline = meta
        .baseline
        .clone()
        .ok_or_else(|| CacheMissReason::CorruptEntry {
            detail: "missing baseline".to_owned(),
        })?
        .into_baseline();
    let norma = norma_identity(cfg, entry, seams)
        .map_err(|detail| CacheMissReason::PolicyMismatch { detail })?;
    let (attempt, counts) = analyze::phase_counts::measure(|| {
        analyze::analyze_package_with_frontend_skip(
            cfg,
            entry,
            seams,
            &meta.package_id,
            &baseline,
            norma,
        )
    });
    let Ok(FrontendSkipAttempt::Incremental(inc)) = attempt else {
        return Ok(None);
    };
    if !inc.diagnostics.is_empty() {
        return Err(CacheMissReason::WarningBearingBuild);
    }
    if inc.fresh_count != 0 {
        let changed =
            inc.nodes
                .values()
                .filter_map(|n| match n {
                    IncrementalPackageNode::Analyzed(a) => Some(a.path.display().to_string()),
                    IncrementalPackageNode::Skipped(_)
                    | IncrementalPackageNode::ReloadedLazy(_) => None,
                })
                .collect();
        return Err(CacheMissReason::ChangedModule {
            module_ids: changed,
        });
    }
    let snap = read_snapshot(view, meta.multi_provider)?;
    let graph = reconstruct(&snap, Path::new(&meta.package_root), profile, &meta)?;
    let skipped = meta
        .baseline
        .as_ref()
        .map_or(graph.nodes.len(), |b| b.modules.len()) as u64;
    Ok(Some(CachedAnalysis {
        graph,
        library_cache: None,
        frontend_analyses: counts.modules_analyzed,
        library_interfaces_analyzed: counts.library_interfaces_analyzed,
        telemetry: CacheTelemetry::hit(skipped),
    }))
}

fn fresh_only(
    cfg: &Config,
    entry: &Path,
    seams: &AnalysisSeams,
    reason: CacheMissReason,
) -> Result<CachedAnalysis, (Vec<Diagnostic>, CacheTelemetry)> {
    let (res, counts) = analyze::phase_counts::measure(|| {
        analyze::analyze_package_retaining_library_cache(cfg, entry, seams)
    });
    let (graph, lib_cache) = res.map_err(|d| {
        (
            d,
            CacheTelemetry::miss(reason.clone(), counts.modules_analyzed, Vec::new()),
        )
    })?;
    Ok(CachedAnalysis {
        graph,
        library_cache: Some(lib_cache),
        frontend_analyses: counts.modules_analyzed,
        library_interfaces_analyzed: counts.library_interfaces_analyzed,
        telemetry: CacheTelemetry::miss(reason, counts.modules_analyzed, Vec::new()),
    })
}

fn read_slot(view: &V2SnapshotView<'_>, slot: &str) -> Result<Vec<u8>, CacheMissReason> {
    let rec = view
        .manifest()
        .artifacts
        .iter()
        .find(|a| a.display_name.as_deref() == Some(slot))
        .ok_or_else(|| CacheMissReason::CorruptEntry {
            detail: format!("missing `{slot}`"),
        })?;
    match view
        .read_artifact(rec)
        .map_err(|e| CacheMissReason::CorruptEntry {
            detail: e.to_string(),
        })? {
        BlobReadOutcome::Hit(bytes) => Ok(bytes),
        BlobReadOutcome::Miss(r) => Err(CacheMissReason::CorruptEntry {
            detail: format!("blob `{slot}` miss: {r:?}"),
        }),
    }
}

fn read_meta(
    view: &V2SnapshotView<'_>,
    diag_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<CacheMeta, CacheMissReason> {
    let meta: CacheMeta = serde_json::from_slice(&read_slot(view, META_SLOT)?).map_err(|e| {
        CacheMissReason::CorruptEntry {
            detail: e.to_string(),
        }
    })?;
    if meta.schema != CACHE_META_SCHEMA {
        return Err(CacheMissReason::CorruptEntry {
            detail: format!("schema {} != {CACHE_META_SCHEMA}", meta.schema),
        });
    }
    if &meta.diag_policy_digest != diag_digest {
        return Err(CacheMissReason::DiagnosticPolicyChanged);
    }
    if &meta.policy_digest != policy_digest {
        return Err(CacheMissReason::PolicyMismatch {
            detail: "policy changed".to_owned(),
        });
    }
    Ok(meta)
}

fn read_snapshot(view: &V2SnapshotView<'_>, multi: bool) -> Result<Snapshot, CacheMissReason> {
    let bytes = read_slot(view, SNAPSHOT_SLOT)?;
    if multi {
        decode_multi_provider_package_snapshot(&bytes).map(Snapshot::Multi)
    } else {
        decode_local_package_snapshot(&bytes).map(Snapshot::Local)
    }
    .map_err(|d| CacheMissReason::CorruptEntry {
        detail: format!("snapshot decode: {d:?}"),
    })
}

fn reconstruct(
    snap: &Snapshot,
    root: &Path,
    profile: &CacheProfile,
    meta: &CacheMeta,
) -> Result<AnalyzedProgram, CacheMissReason> {
    match snap {
        Snapshot::Local(s) => reconstruct_local_package_with_manifest_identity(
            s,
            root,
            profile.encoding,
            meta.manifest_digest.as_deref(),
            None,
        ),
        Snapshot::Multi(s) => reconstruct_multi_provider_package(
            s,
            root,
            profile.encoding,
            &meta.providers,
            meta.manifest_digest.as_deref(),
            None,
        ),
    }
    .map_err(|d| CacheMissReason::CorruptEntry {
        detail: d
            .first()
            .map_or_else(|| "reconstruct failed".to_owned(), |x| x.message.clone()),
    })
}

fn capture_snapshot(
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

fn build_baseline(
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
    let norma =
        super::super::super::ir_cache_driver::resolve_norma_identity(&program.library_resolver)?;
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

fn make_record(
    pid: &PackageInstanceId,
    slot: &str,
    payload_digest: PayloadDigest,
    profile: &CacheProfile,
) -> Result<ModuleArtifactRecord, String> {
    let module = LogicalModuleId::new(pid.clone(), slot).map_err(|e| format!("logical id: {e}"))?;
    let derivation_key =
        DerivationKey::parse("mesh.corpus", Sha256Hex::of_bytes(slot.as_bytes()).as_str())
            .map_err(|e| format!("derivation key: {e}"))?;
    Ok(ModuleArtifactRecord {
        module,
        display_name: Some(slot.to_owned()),
        tier: ArtifactTier::Hir,
        profile: TierProfile {
            schema_version: radix_hir_fhir::SCHEMA_VERSION,
            provider_carriage: ProviderCarriageMode::OmitCarried,
            policy: TierPolicy::Hir {
                host_float_widen: profile.host_float_widen,
                init_mode: HirInitMode::Eager,
            },
        },
        derivation_key,
        payload_digest,
        metadata_digest: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn persist_entry(
    store: &V2Store,
    route: &V2HeadRoute,
    entry: &Path,
    program: &AnalyzedProgram,
    lib_cache: &mut LibraryInterfaceCache,
    baseline: Option<BaselineWire>,
    profile: &CacheProfile,
    diag_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<(), String> {
    let manifest_digest =
        baseline
            .as_ref()
            .and_then(|b| match &b.input_fingerprint.manifest_file {
                FileStateDigest::Present { sha256 } if b.input_fingerprint.manifest_backed => {
                    Some(sha256.as_str().to_owned())
                }
                _ => None,
            });
    let (snap_bytes, providers, multi_provider) =
        capture_snapshot(program, lib_cache, manifest_digest.as_deref())?;
    let pid = pkg_id(entry)?;
    let meta = CacheMeta {
        schema: CACHE_META_SCHEMA,
        package_id: pid.clone(),
        package_root: program.spec.package_root.display().to_string(),
        policy_digest: policy_digest.clone(),
        diag_policy_digest: diag_digest.clone(),
        manifest_digest,
        providers,
        multi_provider,
        baseline,
    };
    let meta_bytes = serde_json::to_vec(&meta).map_err(|e| e.to_string())?;
    let lease = store
        .acquire_lifetime_shared_for_write()
        .map_err(|e| e.to_string())?;
    let (snap_d, _) = store
        .publish_blob_bytes_with_lease(&lease, &snap_bytes, PayloadEncoding::Bfab)
        .map_err(|e| e.to_string())?;
    let (meta_d, _) = store
        .publish_blob_bytes_with_lease(&lease, &meta_bytes, PayloadEncoding::Text)
        .map_err(|e| e.to_string())?;
    let artifacts = vec![
        make_record(&pid, SNAPSHOT_SLOT, snap_d, profile)?,
        make_record(&pid, META_SLOT, meta_d, profile)?,
    ];
    let entry_meta = EntryMetadata {
        entry_module: None,
        edition: "balbus".to_owned(),
        package_kind: program.spec.manifest_backed.then(|| "pkg".to_owned()),
    };
    let manifest = GenerationManifest::build(
        pid,
        entry_meta,
        policy_digest.clone(),
        artifacts,
        Vec::new(),
    )
    .map_err(|e| e.to_string())?;
    drop(
        store
            .commit_generation_for_with_lease(&lease, route, &manifest)
            .map_err(|e| e.to_string())?,
    );
    Ok(())
}
