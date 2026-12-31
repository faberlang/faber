//! Out-of-tree corpus IR cache backed directly by [`V2Store`] and `blob_envelope`.
//!
//! Uses advisory `lifetime.lock` (shared for reads/writes) + `commit.lock` (exclusive head swap),
//! Zstd-1 `FBRB` envelopes via `V2Store`, and zero `sync_all()` calls. Never writes inside
//! `corpus/` and always reports `verdicts_reused = false`.

#[path = "cache_snapshot.rs"]
mod cache_snapshot;
#[path = "cache_store.rs"]
mod cache_store;
#[cfg(test)]
#[path = "cache_test.rs"]
mod cache_test;

use self::cache_snapshot::{
    build_baseline, ensure_out_of_tree, norma_identity, pkg_id, policy_digests, route_for,
    sha256_file,
};
use self::cache_store::{persist_entry, read_meta, read_snapshot, reconstruct};
use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix::module::driver::Config;
use radix::program::analyze::analyze_carried_package::SnapshotEncoding;
use radix::program::analyze::{
    self, AnalysisSeams, AnalyzedProgram, FrontendSkipAttempt, IncrementalPackageNode,
};
use radix::program::ir_cache::{
    Sha256Hex, V2MissReason, V2SnapshotOutcome, V2SnapshotView, V2Store,
};
use radix::program::library::LibraryInterfaceCache;
use serde::{Deserialize, Serialize};
use std::path::Path;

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

fn map_open_miss(r: V2MissReason) -> Option<CacheMissReason> {
    (!matches!(r, V2MissReason::NoHead)).then(|| CacheMissReason::CorruptEntry {
        detail: format!("{r:?}"),
    })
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
        "sf|{}|{src_sha}|{}|{}|{}|{}",
        entry.display(),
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
            Ok(V2SnapshotOutcome::Miss(r)) => {
                if let Some(m) = map_open_miss(r) {
                    miss_reason = m;
                }
            }
            Err(_) => {}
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
            Ok(V2SnapshotOutcome::Miss(r)) => {
                if let Some(m) = map_open_miss(r) {
                    miss_reason = m;
                }
            }
            Err(_) => {}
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
                Ok(baseline) => drop(persist_entry(
                    store,
                    &route,
                    entry,
                    &graph,
                    &mut lib_cache,
                    Some(baseline),
                    profile,
                    diag_digest,
                    policy_digest,
                )),
                Err(detail) => miss_reason = CacheMissReason::IneligibleShape { detail },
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
