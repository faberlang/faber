//! Opt-in incremental artifact reuse bridge for the unified multi-target corpus coordinator (`#3006`).
//!
//! Connects `unified.rs` (`#3004`) to the verified HIR incremental primitives (`#2996` / `#2997`):
//! - [`radix::program::analyze::analyze_package_capturing_frontend_skip`] /
//!   [`radix::program::analyze::analyze_package_with_frontend_skip`] for `#339` frontend skipping
//! - [`radix::program::analyze::analyze_carried_package`] for target-neutral canonical HIR
//!   snapshots of local packages and verified graphs with external providers
//! - [`radix::program::ir_cache::BlobStore`] for integrity-verified content-addressed blob storage
//!
//! Guarantees:
//! - **Skip redundant analysis on cache hits:** unchanged warm runs and add-target runs perform
//!   `0` frontend analyses and reconstruct the full `AnalyzedProgram` from verified blobs.
//! - **Exact partial invalidation on one-leaf edits:** editing only a leaf module's body (public
//!   signature unchanged) reanalyzes exactly that leaf module (`reanalyzed_modules == 1`,
//!   `changed_module_ids == [leaf]`) and splices only the refreshed leaf blob into the snapshot.
//! - **Explicit structured miss/refusal reasons:** cold, changed module, diagnostic policy change,
//!   policy mismatch, corrupt entry, incompatible target profile, warning-bearing build, and
//!   ineligible package shape are all surfaced verbatim.
//! - **Zero cross-target verdict reuse:** `verdicts_reused` is always `false`; every requested
//!   target runs its own qualification, emission, execution, and oracle judging in `unified.rs`.
//! - **Fail-closed corruption & incompatibility handling:** tampered/truncated blobs, corrupt
//!   metadata, and incompatible ABI/carriage profiles never panic or return partial graphs.

#[cfg(test)]
#[path = "unified_cache_test.rs"]
mod unified_cache_test;

#[path = "unified_cache_store.rs"]
mod unified_cache_store;

use self::unified_cache_store::{
    CachedEntryRecord, METADATA_FILE_NAME, check_eligible_shape, load_snapshot_from_blobs,
    persist_fresh_entry, reconstruct_snapshot, splice_and_reconstruct_partial,
};

use radix::module::codegen::Target;
use radix::module::diagnostics::Diagnostic;
use radix::module::driver::{AnalyzedModule, CarriedProviderUnit, Config};
use radix::module::hir::HirItemKind;
use radix::program::analyze::analyze_carried_package::SnapshotEncoding;
use radix::program::analyze::{
    self, AnalysisSeams, AnalyzedProgram, FrontendSkipAttempt, IncrementalPackageNode,
};
use radix::program::discovery::discover_package;
use radix::program::ir_cache::{
    BlobStore, DiagnosticReplayPolicy, FrontendSkipMissReason, NormaIdentity, PackageInstanceId,
    ProviderCarriageMode, Sha256Hex, provider_unit_from_analyzed,
};
use radix::program::library::LibraryInterfaceCache;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Schema version of the unified corpus cache metadata record.
pub(super) const UNIFIED_CACHE_SCHEMA_VERSION: u32 = 3;

/// Target-neutral incremental artifact profile controlling cache compatibility.
///
/// Intentionally omits the requested target list so adding a target (e.g. `clif-jit` →
/// `clif-jit,c,go,isa`) reuses the verified HIR baseline with zero extra frontend analyses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct CacheProfile {
    pub(super) carriage_mode: ProviderCarriageMode,
    pub(super) host_float_widen: bool,
    pub(super) supports_rational: bool,
    pub(super) keep_authored_constants: bool,
    pub(super) encoding: SnapshotEncoding,
}

impl Default for CacheProfile {
    fn default() -> Self {
        Self {
            carriage_mode: ProviderCarriageMode::OmitCarried,
            host_float_widen: false,
            supports_rational: false,
            keep_authored_constants: true,
            encoding: SnapshotEncoding::CompactSexp,
        }
    }
}

impl CacheProfile {
    fn digest(&self) -> Sha256Hex {
        let encoding_tag = match self.encoding {
            SnapshotEncoding::CompactSexp => "compact_sexp",
            SnapshotEncoding::Bfab => "bfab",
        };
        let carriage_tag = match self.carriage_mode {
            ProviderCarriageMode::OmitCarried => "omit_carried",
            ProviderCarriageMode::IncludeCarried => "include_carried",
            ProviderCarriageMode::NotApplicable => "not_applicable",
        };
        let canonical = format!(
            "v1|carriage={carriage_tag}|widen={}|rational={}|keep_const={}|enc={encoding_tag}|hir_schema={}",
            self.host_float_widen,
            self.supports_rational,
            self.keep_authored_constants,
            radix_hir_fhir::SCHEMA_VERSION,
        );
        Sha256Hex::of_bytes(canonical.as_bytes())
    }

    fn summary_label(&self) -> String {
        format!(
            "carriage={:?},widen={},rational={},keep_const={},enc={:?}",
            self.carriage_mode,
            self.host_float_widen,
            self.supports_rational,
            self.keep_authored_constants,
            self.encoding,
        )
    }
}

/// High-level cache outcome recorded for each unified corpus case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(super) enum CacheStatus {
    /// Full verified HIR cache hit (`0` frontend analyses).
    Hit,
    /// Partial incremental hit (e.g. one-leaf body edit; unchanged modules skipped).
    PartialHit,
    /// Cache miss or refusal; full analysis executed with explicit reason.
    Miss,
}

impl CacheStatus {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::PartialHit => "partial-hit",
            Self::Miss => "miss",
        }
    }
}

/// Explicit structured reason why a unified cache lookup missed or refused reuse.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum CacheMissReason {
    /// No persisted cache entry existed for this case.
    Cold,
    /// One or more modules changed in a way requiring full fallback analysis.
    ChangedModule {
        module_ids: Vec<String>,
        detail: String,
    },
    /// Diagnostic policy (e.g. `--deny-warnings`, selector rules, budgets) changed.
    DiagnosticPolicyChanged { detail: String },
    /// Effective target-neutral policy (locale, edition, carriage) changed.
    PolicyMismatch { detail: String },
    /// Cached entry metadata or `BlobStore` payload was corrupt, truncated, or mismatched.
    CorruptEntry { detail: String },
    /// Requested target profile / ABI / carriage mode is incompatible with the cached entry.
    IncompatibleTargetProfile {
        cached: String,
        live: String,
        detail: String,
    },
    /// Package or build emitted warnings/errors ineligible for baseline reuse.
    WarningBearingBuild { detail: String },
    /// Input package or available evidence is outside the verified snapshot shapes.
    IneligiblePackageShape { detail: String },
}

impl CacheMissReason {
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::ChangedModule { .. } => "changed_module",
            Self::DiagnosticPolicyChanged { .. } => "diagnostic_policy_changed",
            Self::PolicyMismatch { .. } => "policy_mismatch",
            Self::CorruptEntry { .. } => "corrupt_entry",
            Self::IncompatibleTargetProfile { .. } => "incompatible_target_profile",
            Self::WarningBearingBuild { .. } => "warning_bearing_build",
            Self::IneligiblePackageShape { .. } => "ineligible_package_shape",
        }
    }
}

/// Structured cache telemetry attached to [`super::CaseReport`] and JSON rows.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct CacheTelemetry {
    pub(super) status: CacheStatus,
    pub(super) miss_reason: Option<CacheMissReason>,
    pub(super) reanalyzed_modules: u64,
    pub(super) skipped_modules: u64,
    pub(super) changed_module_ids: Vec<String>,
    pub(super) baseline_digest: Option<String>,
    /// Structural invariant: the unified coordinator NEVER reuses runtime verdicts across targets.
    pub(super) verdicts_reused: bool,
}

impl CacheTelemetry {
    fn miss(reason: CacheMissReason, reanalyzed: u64, changed_module_ids: Vec<String>) -> Self {
        Self {
            status: CacheStatus::Miss,
            miss_reason: Some(reason),
            reanalyzed_modules: reanalyzed,
            skipped_modules: 0,
            changed_module_ids,
            baseline_digest: None,
            verdicts_reused: false,
        }
    }
}

/// Outcome of loading/reusing or freshly analyzing one case for `unified.rs`.
pub(super) struct CachedAnalysisOutcome {
    pub(super) graph: AnalyzedProgram,
    pub(super) library_cache: Option<LibraryInterfaceCache>,
    pub(super) frontend_analyses: u64,
    pub(super) library_interfaces_analyzed: u64,
    pub(super) telemetry: CacheTelemetry,
}

/// Compute the target-neutral effective policy digest covering locale, edition, diagnostic policy,
/// and profile settings. Excludes the requested target list so add-target passes reuse cleanly.
fn compute_policy_digests(
    cfg: &Config,
    profile: &CacheProfile,
) -> (Sha256Hex, Sha256Hex, Sha256Hex) {
    let diag_policy = DiagnosticReplayPolicy::from_config(cfg);
    let diag_json = serde_json::to_vec(&diag_policy).unwrap_or_default();
    let diag_digest = Sha256Hex::of_bytes(&diag_json);

    let profile_digest = profile.digest();
    let locale_name = cfg
        .locale_pack
        .as_ref()
        .map_or("en", |pack| pack.metadata.id.as_str());
    let locale_rows = cfg
        .locale_pack
        .as_ref()
        .and_then(|pack| postcard::to_allocvec(&pack.to_image()).ok())
        .map_or_else(
            || Sha256Hex::of_bytes(locale_name.as_bytes()),
            |bytes| Sha256Hex::of_bytes(&bytes),
        );
    let edition = format!("{:?}", cfg.edition);
    let mut hasher = handroll::Sha256::new();
    hasher.update(b"faber.unified-cache.policy.v1\0");
    hasher.update(diag_digest.as_str().as_bytes());
    hasher.update(b"\0");
    hasher.update(profile_digest.as_str().as_bytes());
    hasher.update(b"\0");
    hasher.update(locale_name.as_bytes());
    hasher.update(b"\0");
    hasher.update(locale_rows.as_str().as_bytes());
    hasher.update(b"\0");
    hasher.update(edition.as_bytes());
    hasher.update(b"\0");
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    let policy_digest = Sha256Hex::from_hasher(hasher);
    (profile_digest, diag_digest, policy_digest)
}

fn current_norma_identity(
    cfg: &Config,
    entry: &Path,
    seams: &AnalysisSeams,
) -> Result<NormaIdentity, String> {
    let effective = analyze::effective_package_config(cfg, entry, seams.locale_loader)
        .map_err(|diags| format!("resolve package config: {diags:?}"))?;
    let root = analyze::package_root_for_input(entry);
    let resolver = (seams.resolver_for_package)(&effective, &root)
        .map_err(|diags| format!("resolve library inputs: {diags:?}"))?;
    faber_cli_core::commands::ir_cache_driver::resolve_norma_identity(&resolver)
}

pub(super) fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|err| format!("read `{}`: {err}", path.display()))?;
    Ok(handroll::sha256_hex(&bytes))
}

fn case_cache_dir(cache_root: &Path, entry_path: &Path, case_id: &str) -> PathBuf {
    let key = format!("{case_id}\0{}", entry_path.display());
    let hash = handroll::sha256_hex(key.as_bytes());
    cache_root.join(format!("entry-{}", &hash[..16]))
}

/// Public entry point for `unified.rs`: reuse verified incremental HIR artifacts for an eligible
/// package when valid, otherwise record an explicit miss reason and analyze fresh.
///
/// Always guarantees zero cross-target verdict reuse (`telemetry.verdicts_reused == false`).
pub(super) fn load_or_analyze_case(
    cache_root: &Path,
    case_id: &str,
    canonical_entry: &Path,
    cfg: &Config,
    profile: &CacheProfile,
    seams: &AnalysisSeams,
) -> Result<CachedAnalysisOutcome, (Vec<Diagnostic>, CacheTelemetry)> {
    let mut analysis_cfg = cfg.clone().with_target(Target::HirFhir);
    analysis_cfg.keep_authored_constants = profile.keep_authored_constants;
    let entry_dir = case_cache_dir(cache_root, canonical_entry, case_id);
    let meta_path = entry_dir.join(METADATA_FILE_NAME);
    let blobs = BlobStore::new(&entry_dir);

    let (target_profile_digest, diag_policy_digest, policy_digest) =
        compute_policy_digests(&analysis_cfg, profile);

    // Step 1: Validate carriage mode compatibility upfront (matches #2997 OmitCarried guard).
    if profile.carriage_mode != ProviderCarriageMode::OmitCarried {
        let reason = CacheMissReason::IncompatibleTargetProfile {
            cached: format!("carriage={:?}", ProviderCarriageMode::OmitCarried),
            live: profile.summary_label(),
            detail: "frontend-skip reuse requires OmitCarried provider carriage mode".to_owned(),
        };
        return fresh_fallback(
            &analysis_cfg,
            canonical_entry,
            seams,
            reason,
            None,
            profile,
            &target_profile_digest,
            &diag_policy_digest,
            &policy_digest,
        );
    }

    // Step 2: Load & validate existing metadata (if present).
    let existing = if meta_path.is_file() {
        match fs::read(&meta_path) {
            Ok(raw) => match serde_json::from_slice::<CachedEntryRecord>(&raw) {
                Ok(record) => match record.verify_integrity() {
                    Ok(()) => Ok(record),
                    Err(detail) => Err(CacheMissReason::CorruptEntry { detail }),
                },
                Err(err) => Err(CacheMissReason::CorruptEntry {
                    detail: format!("corrupt cache metadata JSON: {err}"),
                }),
            },
            Err(err) => Err(CacheMissReason::CorruptEntry {
                detail: format!("unreadable cache metadata: {err}"),
            }),
        }
    } else {
        Err(CacheMissReason::Cold)
    };

    let record = match existing {
        Ok(record) => record,
        Err(reason) => {
            let can_persist = matches!(
                reason,
                CacheMissReason::Cold | CacheMissReason::CorruptEntry { .. }
            );
            return fresh_fallback(
                &analysis_cfg,
                canonical_entry,
                seams,
                reason,
                can_persist.then_some((&entry_dir, &meta_path, &blobs)),
                profile,
                &target_profile_digest,
                &diag_policy_digest,
                &policy_digest,
            );
        }
    };

    if record.package_id != derive_package_id(canonical_entry) {
        return fresh_fallback(
            &analysis_cfg,
            canonical_entry,
            seams,
            CacheMissReason::PolicyMismatch {
                detail: "package identity changed".to_owned(),
            },
            Some((&entry_dir, &meta_path, &blobs)),
            profile,
            &target_profile_digest,
            &diag_policy_digest,
            &policy_digest,
        );
    }

    // Step 3: Check target profile / ABI / carriage compatibility BEFORE touching blobs or IR.
    if record.target_profile_digest != target_profile_digest || record.profile != *profile {
        let reason = CacheMissReason::IncompatibleTargetProfile {
            cached: record.profile.summary_label(),
            live: profile.summary_label(),
            detail: "cached target profile/ABI/carriage settings differ from live request"
                .to_owned(),
        };
        return fresh_fallback(
            &analysis_cfg,
            canonical_entry,
            seams,
            reason,
            None,
            profile,
            &target_profile_digest,
            &diag_policy_digest,
            &policy_digest,
        );
    }

    // Step 4: Check diagnostic policy compatibility BEFORE reusing cached artifacts.
    if record.diagnostic_policy_digest != diag_policy_digest {
        let reason = CacheMissReason::DiagnosticPolicyChanged {
            detail: "diagnostic policy (deny_warnings, rules, or budgets) changed".to_owned(),
        };
        return fresh_fallback(
            &analysis_cfg,
            canonical_entry,
            seams,
            reason,
            None,
            profile,
            &target_profile_digest,
            &diag_policy_digest,
            &policy_digest,
        );
    }

    // Step 5: Check general effective policy digest (locale, edition, compiler version).
    if record.policy_digest != policy_digest {
        let reason = CacheMissReason::PolicyMismatch {
            detail: "effective policy digest (locale, edition, or compiler version) changed"
                .to_owned(),
        };
        return fresh_fallback(
            &analysis_cfg,
            canonical_entry,
            seams,
            reason,
            None,
            profile,
            &target_profile_digest,
            &diag_policy_digest,
            &policy_digest,
        );
    }

    // Step 6: Verify every referenced blob in `BlobStore` BEFORE accepting a hit or partial hit.
    let cached_snapshot = match load_snapshot_from_blobs(&blobs, &record) {
        Ok(snapshot) => snapshot,
        Err(detail) => {
            let reason = CacheMissReason::CorruptEntry { detail };
            return fresh_fallback(
                &analysis_cfg,
                canonical_entry,
                seams,
                reason,
                Some((&entry_dir, &meta_path, &blobs)),
                profile,
                &target_profile_digest,
                &diag_policy_digest,
                &policy_digest,
            );
        }
    };

    // Step 7: Attempt verified #339 frontend-skip incremental analysis.
    let norma_identity = match current_norma_identity(&analysis_cfg, canonical_entry, seams) {
        Ok(identity) => identity,
        Err(detail) => {
            return fresh_fallback(
                &analysis_cfg,
                canonical_entry,
                seams,
                CacheMissReason::PolicyMismatch { detail },
                None,
                profile,
                &target_profile_digest,
                &diag_policy_digest,
                &policy_digest,
            );
        }
    };
    let live_baseline = record.baseline.to_baseline();
    let (attempt_res, inc_counts) = analyze::phase_counts::measure(|| {
        analyze::analyze_package_with_frontend_skip(
            &analysis_cfg,
            canonical_entry,
            seams,
            &record.package_id,
            &live_baseline,
            norma_identity,
        )
    });

    let attempt = match attempt_res {
        Ok(attempt) => attempt,
        Err(diags) => {
            let telemetry = CacheTelemetry::miss(
                CacheMissReason::ChangedModule {
                    module_ids: changed_sources_from_baseline(&record),
                    detail: "incremental analysis returned compile errors".to_owned(),
                },
                inc_counts.modules_analyzed,
                changed_sources_from_baseline(&record),
            );
            return Err((diags, telemetry));
        }
    };

    let package_root = PathBuf::from(&record.package_root);
    match attempt {
        FrontendSkipAttempt::Incremental(inc_prog) => {
            if !inc_prog.diagnostics.is_empty() {
                return add_prior_counts(
                    fresh_fallback(
                        &analysis_cfg,
                        canonical_entry,
                        seams,
                        CacheMissReason::WarningBearingBuild {
                            detail: "incremental analysis produced diagnostics; rechecking fresh"
                                .to_owned(),
                        },
                        Some((&entry_dir, &meta_path, &blobs)),
                        profile,
                        &target_profile_digest,
                        &diag_policy_digest,
                        &policy_digest,
                    ),
                    inc_counts.modules_analyzed,
                    inc_counts.library_interfaces_analyzed,
                );
            }
            let changed_ids = collect_analyzed_sources(&inc_prog.nodes, &package_root);
            if inc_prog.fresh_count == 0 {
                // Full warm hit or add-target hit: 0 frontend analyses!
                let graph =
                    match reconstruct_snapshot(&cached_snapshot, &package_root, profile, &record) {
                        Ok(graph) => graph,
                        Err(detail) => {
                            let reason = CacheMissReason::CorruptEntry { detail };
                            return add_prior_counts(
                                fresh_fallback(
                                    &analysis_cfg,
                                    canonical_entry,
                                    seams,
                                    reason,
                                    Some((&entry_dir, &meta_path, &blobs)),
                                    profile,
                                    &target_profile_digest,
                                    &diag_policy_digest,
                                    &policy_digest,
                                ),
                                inc_counts.modules_analyzed,
                                inc_counts.library_interfaces_analyzed,
                            );
                        }
                    };
                Ok(CachedAnalysisOutcome {
                    graph,
                    library_cache: None,
                    frontend_analyses: inc_counts.modules_analyzed,
                    library_interfaces_analyzed: inc_counts.library_interfaces_analyzed,
                    telemetry: CacheTelemetry {
                        status: CacheStatus::Hit,
                        miss_reason: None,
                        reanalyzed_modules: inc_counts.modules_analyzed,
                        skipped_modules: inc_prog.skipped_count as u64,
                        changed_module_ids: Vec::new(),
                        baseline_digest: Some(record.record_digest.as_str().to_owned()),
                        verdicts_reused: false,
                    },
                })
            } else {
                // Partial hit (e.g. one-leaf implementation edit): splice ONLY the freshly
                // analyzed leaf module(s) into the verified snapshot while reusing unchanged
                // local module(s) and external provider from `BlobStore`!
                match splice_and_reconstruct_partial(
                    &cached_snapshot,
                    &record,
                    &inc_prog,
                    &package_root,
                    profile,
                    &blobs,
                    &entry_dir,
                    &meta_path,
                ) {
                    Ok((graph, updated_digest)) => Ok(CachedAnalysisOutcome {
                        graph,
                        library_cache: None,
                        frontend_analyses: inc_counts.modules_analyzed,
                        library_interfaces_analyzed: inc_counts.library_interfaces_analyzed,
                        telemetry: CacheTelemetry {
                            status: CacheStatus::PartialHit,
                            miss_reason: None,
                            reanalyzed_modules: inc_counts.modules_analyzed,
                            skipped_modules: inc_prog.skipped_count as u64,
                            changed_module_ids: changed_ids,
                            baseline_digest: Some(updated_digest.as_str().to_owned()),
                            verdicts_reused: false,
                        },
                    }),
                    Err(detail) => {
                        let reason = CacheMissReason::ChangedModule {
                            module_ids: changed_ids,
                            detail,
                        };
                        add_prior_counts(
                            fresh_fallback(
                                &analysis_cfg,
                                canonical_entry,
                                seams,
                                reason,
                                Some((&entry_dir, &meta_path, &blobs)),
                                profile,
                                &target_profile_digest,
                                &diag_policy_digest,
                                &policy_digest,
                            ),
                            inc_counts.modules_analyzed,
                            inc_counts.library_interfaces_analyzed,
                        )
                    }
                }
            }
        }
        FrontendSkipAttempt::Fallback { reason } => {
            let changed_ids = changed_sources_from_baseline(&record);
            let mapped = map_skip_miss_reason(reason, &changed_ids);
            let can_persist = !matches!(mapped, CacheMissReason::WarningBearingBuild { .. });
            add_prior_counts(
                fresh_fallback(
                    &analysis_cfg,
                    canonical_entry,
                    seams,
                    mapped,
                    can_persist.then_some((&entry_dir, &meta_path, &blobs)),
                    profile,
                    &target_profile_digest,
                    &diag_policy_digest,
                    &policy_digest,
                ),
                inc_counts.modules_analyzed,
                inc_counts.library_interfaces_analyzed,
            )
        }
    }
}

fn add_prior_counts(
    result: Result<CachedAnalysisOutcome, (Vec<Diagnostic>, CacheTelemetry)>,
    prior_modules: u64,
    prior_library_interfaces: u64,
) -> Result<CachedAnalysisOutcome, (Vec<Diagnostic>, CacheTelemetry)> {
    match result {
        Ok(mut outcome) => {
            outcome.frontend_analyses += prior_modules;
            outcome.library_interfaces_analyzed += prior_library_interfaces;
            outcome.telemetry.reanalyzed_modules += prior_modules;
            Ok(outcome)
        }
        Err((diags, mut telemetry)) => {
            telemetry.reanalyzed_modules += prior_modules;
            Err((diags, telemetry))
        }
    }
}

/// Populate `entry_unit.provider_units` on a temporary clone when `graph.carried_links` is set
/// (reconstructed snapshot graphs promote providers to sibling nodes rather than nesting them).
/// Keeps `graph` untouched for shared `MirClif` lowering.
pub(super) fn clone_entry_with_carried_providers(
    graph: &AnalyzedProgram,
    entry_key: &radix::program::analyze::ModuleId,
) -> Option<AnalyzedModule> {
    let links = graph.carried_links.as_ref()?;
    let entry_node = graph.nodes.get(entry_key)?;
    if !entry_node.analysis.provider_units.is_empty() {
        return None;
    }
    let unit_links = links.get(&entry_node.path)?;
    let path_to_node: BTreeMap<&Path, &AnalyzedModule> = graph
        .nodes
        .values()
        .map(|node| (node.path.as_path(), &node.analysis))
        .collect();
    let mut cloned = entry_node.analysis.clone();
    attach_providers_recursive(&mut cloned, &entry_node.path, links, &path_to_node);
    let _unused_links = unit_links;
    Some(cloned)
}

fn attach_providers_recursive(
    unit: &mut AnalyzedModule,
    unit_path: &Path,
    links: &BTreeMap<PathBuf, BTreeMap<String, PathBuf>>,
    path_to_node: &BTreeMap<&Path, &AnalyzedModule>,
) {
    let Some(unit_links) = links.get(unit_path) else {
        return;
    };
    let imports: Vec<(String, Vec<String>)> = unit
        .hir
        .items
        .iter()
        .filter_map(|item| {
            let HirItemKind::Import(import) = &item.kind else {
                return None;
            };
            if import.target.is_some() {
                return None;
            }
            let import_path = unit.interner.resolve(import.path).to_owned();
            let bindings = if import.selective {
                vec![import_path.clone()]
            } else {
                import
                    .items
                    .iter()
                    .map(|entry| {
                        unit.interner
                            .resolve(entry.alias.unwrap_or(entry.name))
                            .to_owned()
                    })
                    .collect()
            };
            Some((import_path, bindings))
        })
        .collect();
    for (import_path, bindings) in imports {
        let Some(target_path) = bindings.iter().find_map(|b| unit_links.get(b)) else {
            continue;
        };
        let Some(target_unit) = path_to_node.get(target_path.as_path()) else {
            continue;
        };
        let mut hydrated = (*target_unit).clone();
        if hydrated.provider_units.is_empty() {
            attach_providers_recursive(&mut hydrated, target_path, links, path_to_node);
        }
        let carried =
            CarriedProviderUnit::Unit(Arc::new(Mutex::new(provider_unit_from_analyzed(&hydrated))));
        unit.provider_units.insert(&import_path, carried);
    }
}

#[allow(clippy::too_many_arguments)]
fn fresh_fallback(
    cfg: &Config,
    canonical_entry: &Path,
    seams: &AnalysisSeams,
    reason: CacheMissReason,
    persist: Option<(&Path, &Path, &BlobStore)>,
    profile: &CacheProfile,
    target_profile_digest: &Sha256Hex,
    diag_policy_digest: &Sha256Hex,
    policy_digest: &Sha256Hex,
) -> Result<CachedAnalysisOutcome, (Vec<Diagnostic>, CacheTelemetry)> {
    let pkg_id = derive_package_id(canonical_entry);
    let (res, counts) = analyze::phase_counts::measure(|| {
        analyze::analyze_package_capturing_frontend_skip(cfg, canonical_entry, seams, &pkg_id)
    });
    let (program, mut lib_cache, captured) = match res {
        Ok(tuple) => tuple,
        Err(diags) => {
            let telemetry = CacheTelemetry::miss(reason, counts.modules_analyzed, Vec::new());
            return Err((diags, telemetry));
        }
    };
    let all_local_ids = collect_program_sources(&program);
    let has_warnings = !program.diagnostics.is_empty();
    let effective_reason = if has_warnings
        && matches!(
            reason,
            CacheMissReason::Cold
                | CacheMissReason::ChangedModule { .. }
                | CacheMissReason::IneligiblePackageShape { .. }
        ) {
        CacheMissReason::WarningBearingBuild {
            detail: "fresh analysis emitted warnings; cache baseline not stored".to_owned(),
        }
    } else {
        reason
    };

    let mut baseline_digest = None;
    let mut effective_reason = effective_reason;
    if let Some((entry_dir, meta_path, blobs)) = persist {
        if let Some(captured) = captured
            && !has_warnings
        {
            match check_eligible_shape(&program) {
                Ok(_) => {
                    match persist_fresh_entry(
                        entry_dir,
                        meta_path,
                        blobs,
                        &pkg_id,
                        &program,
                        &mut lib_cache,
                        captured,
                        profile,
                        target_profile_digest,
                        diag_policy_digest,
                        policy_digest,
                    ) {
                        Ok(digest) => baseline_digest = Some(digest.as_str().to_owned()),
                        Err(detail) if matches!(effective_reason, CacheMissReason::Cold) => {
                            effective_reason = CacheMissReason::IneligiblePackageShape { detail };
                        }
                        Err(_) => {}
                    }
                }
                Err(detail) => {
                    if matches!(effective_reason, CacheMissReason::Cold) {
                        effective_reason = CacheMissReason::IneligiblePackageShape { detail };
                    }
                }
            }
        } else if !has_warnings && matches!(effective_reason, CacheMissReason::Cold) {
            let detail = check_eligible_shape(&program)
                .err()
                .unwrap_or_else(|| "frontend-skip evidence unavailable".to_owned());
            effective_reason = CacheMissReason::IneligiblePackageShape { detail };
        }
    }

    Ok(CachedAnalysisOutcome {
        graph: program,
        library_cache: Some(lib_cache),
        frontend_analyses: counts.modules_analyzed,
        library_interfaces_analyzed: counts.library_interfaces_analyzed,
        telemetry: CacheTelemetry {
            status: CacheStatus::Miss,
            miss_reason: Some(effective_reason),
            reanalyzed_modules: counts.modules_analyzed,
            skipped_modules: 0,
            changed_module_ids: all_local_ids,
            baseline_digest,
            verdicts_reused: false,
        },
    })
}

fn derive_package_id(canonical_entry: &Path) -> PackageInstanceId {
    let identity = discover_package(canonical_entry)
        .ok()
        .map(|spec| radix::program::artifact_plan::package_id_from_spec(&spec));
    let name = identity
        .as_ref()
        .map_or("corpus_pkg", |id| id.name.as_str());
    let version = identity
        .as_ref()
        .and_then(|id| id.version.as_deref())
        .unwrap_or("standalone");
    PackageInstanceId::new(name, version, "root").unwrap_or_else(|_| PackageInstanceId {
        name: "corpus_pkg".to_owned(),
        version: "1.0.0".to_owned(),
        source_id: "root".to_owned(),
    })
}

fn collect_program_sources(program: &AnalyzedProgram) -> Vec<String> {
    let mut ids: Vec<String> = program
        .nodes
        .values()
        .filter_map(|node| {
            node.path
                .strip_prefix(&program.spec.package_root)
                .ok()
                .and_then(|p| p.to_str())
                .map(|s| s.replace('\\', "/"))
        })
        .collect();
    ids.sort();
    ids
}

fn collect_analyzed_sources(
    nodes: &BTreeMap<analyze::ModuleId, IncrementalPackageNode>,
    package_root: &Path,
) -> Vec<String> {
    let mut ids: Vec<String> = nodes
        .values()
        .filter_map(|node| {
            let IncrementalPackageNode::Analyzed(analyzed) = node else {
                return None;
            };
            analyzed
                .path
                .strip_prefix(package_root)
                .ok()
                .and_then(|p| p.to_str())
                .map(|s| s.replace('\\', "/"))
        })
        .collect();
    ids.sort();
    ids
}

fn changed_sources_from_baseline(record: &CachedEntryRecord) -> Vec<String> {
    let pkg_root = Path::new(&record.package_root);
    let mut changed = Vec::new();
    for (rel, entry) in &record.baseline.modules {
        let full = pkg_root.join(rel);
        let live_sha = fs::read(&full).ok().map(|b| Sha256Hex::of_bytes(&b));
        if live_sha.as_ref() != Some(&entry.evidence.source_sha256) {
            changed.push(rel.clone());
        }
    }
    changed.sort();
    changed
}

fn map_skip_miss_reason(reason: FrontendSkipMissReason, changed_ids: &[String]) -> CacheMissReason {
    match reason {
        FrontendSkipMissReason::WarningBearingBuild => CacheMissReason::WarningBearingBuild {
            detail: "build emitted warnings or errors".to_owned(),
        },
        FrontendSkipMissReason::PolicyMismatch => CacheMissReason::PolicyMismatch {
            detail: "baseline policy, carriage, or target mismatch".to_owned(),
        },
        FrontendSkipMissReason::SourceChanged { source } => CacheMissReason::ChangedModule {
            module_ids: vec![source.clone()],
            detail: format!("source changed: `{source}`"),
        },
        FrontendSkipMissReason::ModuleSetChanged => CacheMissReason::ChangedModule {
            module_ids: changed_ids.to_vec(),
            detail: "package module set changed".to_owned(),
        },
        FrontendSkipMissReason::NoModulesSkipped => CacheMissReason::ChangedModule {
            module_ids: changed_ids.to_vec(),
            detail: "no unchanged modules eligible to skip".to_owned(),
        },
        FrontendSkipMissReason::LocalEdgesChanged { source } => CacheMissReason::ChangedModule {
            module_ids: vec![source.clone()],
            detail: format!("local import edges changed: `{source}`"),
        },
        FrontendSkipMissReason::FreshCallerRequiresSkippedProvider { caller, provider } => {
            CacheMissReason::ChangedModule {
                module_ids: vec![caller.clone(), provider.clone()],
                detail: format!("fresh caller `{caller}` requires skipped provider `{provider}`"),
            }
        }
        FrontendSkipMissReason::InvalidEvidence { detail }
        | FrontendSkipMissReason::MissingEvidence { source: detail } => {
            CacheMissReason::CorruptEntry { detail }
        }
        FrontendSkipMissReason::EvidenceDigestMismatch { source, .. } => {
            CacheMissReason::CorruptEntry {
                detail: format!("evidence digest mismatch for `{source}`"),
            }
        }
        FrontendSkipMissReason::LibraryFactsDigestMismatch { .. } => {
            CacheMissReason::CorruptEntry {
                detail: "library facts digest mismatch".to_owned(),
            }
        }
        FrontendSkipMissReason::ExternalInputsChanged { detail } => {
            CacheMissReason::ChangedModule {
                module_ids: changed_ids.to_vec(),
                detail: format!("external input changed: {detail}"),
            }
        }
        other => CacheMissReason::IneligiblePackageShape {
            detail: format!("{other:?}"),
        },
    }
}
