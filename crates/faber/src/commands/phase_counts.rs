//! Opt-in per-invocation compiler phase counters for external emitter commands.
//!
//! Instrumentation is enabled exclusively by setting `FABER_PHASE_COUNTS_PATH` to a
//! non-empty destination path (or programmatically via [`capture`] in tests). When
//! disabled, no collector is installed, no file is created, and stdout, stderr, and
//! exit status are untouched. When enabled, every counter field is always serialized
//! explicitly so a measured zero is distinguishable from absent instrumentation.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Environment variable that enables writing the JSON phase-count record to a file.
pub(super) const ENV_VAR: &str = "FABER_PHASE_COUNTS_PATH";

/// Schema version written to every phase-count JSON record.
pub(super) const SCHEMA_VERSION: u32 = 1;

/// Package analysis counts for one analysis phase (preflight, prepare, or cache-target).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct AnalysisCounts {
    /// Number of `analyze_package*` invocations started in this phase.
    pub(super) analyses: u64,
    /// Local package modules analyzed from source.
    pub(super) modules_analyzed: u64,
    /// Local package modules satisfied by a pre-decoded portable HIR unit.
    pub(super) modules_reused_portable: u64,
    /// Local package modules skipped without running frontend semantic analysis (`#339`).
    pub(super) modules_skipped_frontend: u64,
    /// Local package modules lazily reloaded from verified cached HIR blobs (`#344`).
    pub(super) modules_reloaded_lazy: u64,
    /// Lazy body reload attempts that failed closed and fell back cleanly (`#344`).
    pub(super) lazy_reload_fallbacks: u64,
    /// Distinct provider-carriage entries minted through `provider_unit_for_*`.
    pub(super) provider_units_minted: u64,
    /// Library module interfaces analyzed from source on a library-cache miss.
    pub(super) library_interfaces_analyzed: u64,
    /// Library module interfaces satisfied by a cached portable HIR section.
    pub(super) library_interfaces_reused_portable: u64,
}

impl AnalysisCounts {
    fn absorb(&mut self, observed: radix::program::analyze::phase_counts::AnalysisPhaseCounts) {
        self.modules_analyzed += observed.modules_analyzed;
        self.modules_reused_portable += observed.modules_reused_portable;
        self.modules_skipped_frontend += observed.modules_skipped_frontend;
        self.modules_reloaded_lazy += observed.modules_reloaded_lazy;
        self.lazy_reload_fallbacks += observed.lazy_reload_fallbacks;
        self.provider_units_minted += observed.provider_units_minted;
        self.library_interfaces_analyzed += observed.library_interfaces_analyzed;
        self.library_interfaces_reused_portable += observed.library_interfaces_reused_portable;
    }
}

/// Package preparation counts, including analysis and HIR/MIR encoding work.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct PrepareCounts {
    /// Number of package-preparation `analyze_package*` invocations started.
    pub(super) analyses: u64,
    /// Local package modules analyzed from source during preparation.
    pub(super) modules_analyzed: u64,
    /// Local package modules satisfied by a pre-decoded portable HIR unit during preparation.
    pub(super) modules_reused_portable: u64,
    /// Local package modules skipped without running frontend semantic analysis (`#339`).
    pub(super) modules_skipped_frontend: u64,
    /// Local package modules lazily reloaded from verified cached HIR blobs (`#344`).
    pub(super) modules_reloaded_lazy: u64,
    /// Lazy body reload attempts that failed closed and fell back cleanly (`#344`).
    pub(super) lazy_reload_fallbacks: u64,
    /// Distinct provider-carriage entries minted during preparation.
    pub(super) provider_units_minted: u64,
    /// Library module interfaces analyzed from source during preparation.
    pub(super) library_interfaces_analyzed: u64,
    /// Library module interfaces satisfied by a cached portable HIR section during preparation.
    pub(super) library_interfaces_reused_portable: u64,
    /// Top-level module HIR documents encoded during package preparation.
    pub(super) hir_snapshots_encoded: u64,
    /// Carried provider unit snapshots encoded inside module HIR documents.
    pub(super) hir_provider_snapshots_encoded: u64,
    /// Top-level local provider edges omitted during package HIR encoding.
    pub(super) hir_omitted_local_edges: u64,
    /// Package MIR lowering preparations started.
    pub(super) mir_packages_prepared: u64,
}

impl PrepareCounts {
    fn absorb(&mut self, observed: radix::program::analyze::phase_counts::AnalysisPhaseCounts) {
        self.modules_analyzed += observed.modules_analyzed;
        self.modules_reused_portable += observed.modules_reused_portable;
        self.modules_skipped_frontend += observed.modules_skipped_frontend;
        self.modules_reloaded_lazy += observed.modules_reloaded_lazy;
        self.lazy_reload_fallbacks += observed.lazy_reload_fallbacks;
        self.provider_units_minted += observed.provider_units_minted;
        self.library_interfaces_analyzed += observed.library_interfaces_analyzed;
        self.library_interfaces_reused_portable += observed.library_interfaces_reused_portable;
    }
}

/// Integrity and rational-route decode counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct DecodeCounts {
    /// `radix_hir_fhir::decode_sexp` calls performed for rational/document verification.
    pub(super) hir_document_decodes: u64,
    /// `radix_hir_fhir::validate_hir_artifact` calls performed on prepared in-memory HIR snapshots.
    pub(super) hir_artifact_validations: u64,
    /// `radix_mir::sexp::serde_codec::decode_*` calls performed for rational/arena verification.
    pub(super) mir_document_decodes: u64,
    /// `TypeTable::from_snapshot` calls performed during rational-route rejection.
    pub(super) rational_type_table_decodes: u64,
}

/// Transport staging, bundling, subprocess, and persisted output write counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct TransportCounts {
    /// Single-input `emitter_plugin::bundle` calls.
    pub(super) bundle_builds: u64,
    /// Package transport `.fab` document files written into the temporary transport directory.
    pub(super) document_writes: u64,
    /// Package transport `package.json` manifests written.
    pub(super) manifest_writes: u64,
    /// Total UTF-8 bytes written into transport `.fab` documents and `package.json`.
    pub(super) transport_bytes_written: u64,
    /// Peak UTF-8 bytes of completed package module tier documents retained simultaneously before transport write.
    pub(super) peak_pending_document_bytes: u64,
    /// Final persisted files written or published outside the temporary transport directory.
    pub(super) persisted_writes: u64,
    /// Child `faber emit --target ...` preparation subprocesses launched.
    pub(super) prepare_subprocesses: u64,
}

/// External plugin invocation counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct PluginCounts {
    /// Plugin `capabilities` probes executed.
    pub(super) capability_probes: u64,
    /// Plugin `emit` / `build` / `build-files` processes launched.
    pub(super) launches: u64,
}

/// Opt-in exact-hit IR cache decision and publication counts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct IrCacheCounts {
    /// Whether the v1 IR cache was enabled (and not bypassed) for this invocation.
    pub(super) enabled: bool,
    /// Number of verified exact whole-package hits served before preflight.
    pub(super) exact_hits: u64,
    /// Number of exact-hit checks that missed, were ineligible, or fell back.
    pub(super) exact_misses: u64,
    /// Number of individual module transport documents reused directly from a pinned cache
    /// generation after fresh package analysis (`#338`).
    pub(super) transport_modules_reused: u64,
    /// Number of frontend-skip attempts that fell back conservatively to full analysis (`#339`).
    pub(super) frontend_skip_fallbacks: u64,
    /// Last structured frontend-skip fallback reason observed, if any (`#339`).
    pub(super) last_frontend_skip_reason: Option<String>,
    /// Number of validated whole-package generations newly committed on a cold miss.
    pub(super) generations_published: u64,
    /// Cache payload and admission blobs newly written or replaced atomically.
    pub(super) blobs_written: u64,
    /// Cache payload and admission blobs reused without rewriting (already present and verified).
    pub(super) blobs_deduped: u64,
    /// Corrupt cache payload or admission blobs replaced atomically.
    pub(super) blobs_replaced_corrupt: u64,
    /// Last structured miss, bypass, or ineligibility reason observed, if any.
    pub(super) last_miss_reason: Option<String>,
}

/// Structured per-invocation phase counter record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct PhaseCountsReport {
    pub(super) schema_version: u32,
    pub(super) command: String,
    pub(super) target: String,
    /// `None` if execution ended before transport mode was negotiated.
    pub(super) package_mode: Option<bool>,
    pub(super) exit_status: i32,
    pub(super) preflight: AnalysisCounts,
    pub(super) prepare: PrepareCounts,
    pub(super) cache_target: AnalysisCounts,
    pub(super) decodes: DecodeCounts,
    pub(super) transport: TransportCounts,
    pub(super) plugin: PluginCounts,
    pub(super) ir_cache: IrCacheCounts,
}

impl PhaseCountsReport {
    fn new(command: &str, target: &str) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            command: command.to_owned(),
            target: target.to_owned(),
            package_mode: None,
            exit_status: 0,
            preflight: AnalysisCounts::default(),
            prepare: PrepareCounts::default(),
            cache_target: AnalysisCounts::default(),
            decodes: DecodeCounts::default(),
            transport: TransportCounts::default(),
            plugin: PluginCounts::default(),
            ir_cache: IrCacheCounts::default(),
        }
    }
}

struct Collector {
    output_path: Option<PathBuf>,
    report: PhaseCountsReport,
}

thread_local! {
    static ACTIVE: RefCell<Option<Collector>> = const { RefCell::new(None) };
}

/// Enable phase counting when `FABER_PHASE_COUNTS_PATH` is set to a non-empty path.
pub(super) fn begin_from_env(command: &str, target: &str) {
    let Some(path) = std::env::var_os(ENV_VAR).filter(|value| !value.is_empty()) else {
        return;
    };
    ACTIVE.with(|cell| {
        *cell.borrow_mut() = Some(Collector {
            output_path: Some(PathBuf::from(path)),
            report: PhaseCountsReport::new(command, target),
        });
    });
}

/// Whether a phase-count collector is currently active on this thread.
pub(super) fn is_active() -> bool {
    ACTIVE.with(|cell| cell.borrow().is_some())
}

/// Finalize the active collector (if any), write its JSON record, and return the exit status.
///
/// When instrumentation is inactive, returns `status` untouched with no I/O. If writing the
/// requested phase-count file fails and `status` was `0`, returns `CANT_CREATE` so a
/// misconfigured harness fails loudly rather than silently producing no record.
pub(super) fn finish_if_active(status: i32) -> i32 {
    let Some(mut collector) = ACTIVE.with(|cell| cell.borrow_mut().take()) else {
        return status;
    };
    collector.report.exit_status = status;
    let Some(path) = collector.output_path else {
        return status;
    };
    match write_report(&path, &collector.report) {
        Ok(()) => status,
        Err(error) => {
            eprintln!(
                "error: cannot write phase counts to `{}`: {error}",
                path.display()
            );
            if status == 0 {
                faber_cli::exit_status::CANT_CREATE
            } else {
                status
            }
        }
    }
}

fn write_report(path: &Path, report: &PhaseCountsReport) -> std::io::Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut json = serde_json::to_string_pretty(report).map_err(std::io::Error::other)?;
    json.push('\n');
    std::fs::write(path, json)
}

fn update(f: impl FnOnce(&mut PhaseCountsReport)) {
    ACTIVE.with(|cell| {
        if let Some(collector) = cell.borrow_mut().as_mut() {
            f(&mut collector.report);
        }
    });
}

pub(super) fn set_package_mode(package_mode: bool) {
    update(|report| report.package_mode = Some(package_mode));
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(super) fn absorb_preflight(
    observed: radix::program::analyze::phase_counts::AnalysisPhaseCounts,
) {
    update(|report| {
        report.preflight.analyses += 1;
        report.preflight.absorb(observed);
        report.decodes.hir_document_decodes += observed.hir_document_decodes;
    });
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(super) fn absorb_lazy_reload_metrics(
    observed: radix::program::analyze::phase_counts::AnalysisPhaseCounts,
) {
    update(|report| {
        report.preflight.lazy_reload_fallbacks += observed.lazy_reload_fallbacks;
        report.decodes.hir_document_decodes += observed.hir_document_decodes;
    });
}

pub(super) fn measure_preflight<T>(f: impl FnOnce() -> T) -> T {
    if !is_active() {
        return f();
    }
    update(|report| report.preflight.analyses += 1);
    let (value, observed) = radix::program::analyze::phase_counts::measure(f);
    update(|report| report.preflight.absorb(observed));
    value
}

pub(super) fn measure_prepare<T>(f: impl FnOnce() -> T) -> T {
    if !is_active() {
        return f();
    }
    update(|report| report.prepare.analyses += 1);
    let (value, observed) = radix::program::analyze::phase_counts::measure(f);
    update(|report| report.prepare.absorb(observed));
    value
}

pub(super) fn measure_cache_target<T>(f: impl FnOnce() -> T) -> T {
    if !is_active() {
        return f();
    }
    update(|report| report.cache_target.analyses += 1);
    let (value, observed) = radix::program::analyze::phase_counts::measure(f);
    update(|report| report.cache_target.absorb(observed));
    value
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(super) fn record_hir_snapshot_encoded(provider_snapshots: u64, omitted_local_edges: u64) {
    update(|report| {
        report.prepare.hir_snapshots_encoded += 1;
        report.prepare.hir_provider_snapshots_encoded += provider_snapshots;
        report.prepare.hir_omitted_local_edges += omitted_local_edges;
    });
}

#[cfg_attr(not(feature = "run"), allow(dead_code))]
pub(super) fn record_mir_package_prepared() {
    update(|report| report.prepare.mir_packages_prepared += 1);
}

pub(super) fn record_hir_document_decode() {
    update(|report| report.decodes.hir_document_decodes += 1);
}

#[cfg_attr(not(any(test, feature = "hir-fhir")), allow(dead_code))]
pub(super) fn record_hir_artifact_validation() {
    update(|report| report.decodes.hir_artifact_validations += 1);
}

pub(super) fn record_mir_document_decode() {
    update(|report| report.decodes.mir_document_decodes += 1);
}

pub(super) fn record_rational_type_table_decode() {
    update(|report| report.decodes.rational_type_table_decodes += 1);
}

pub(super) fn record_bundle_build() {
    update(|report| report.transport.bundle_builds += 1);
}

#[cfg_attr(
    not(any(test, feature = "hir-fhir", feature = "run")),
    allow(dead_code)
)]
pub(super) fn record_document_write(bytes: usize) {
    update(|report| {
        report.transport.document_writes += 1;
        report.transport.transport_bytes_written += bytes as u64;
    });
}

#[cfg_attr(
    not(any(test, feature = "hir-fhir", feature = "run")),
    allow(dead_code)
)]
pub(super) fn record_peak_pending_document_bytes(bytes: u64) {
    update(|report| {
        if bytes > report.transport.peak_pending_document_bytes {
            report.transport.peak_pending_document_bytes = bytes;
        }
    });
}

#[cfg_attr(
    not(any(test, feature = "hir-fhir", feature = "run")),
    allow(dead_code)
)]
pub(super) fn record_manifest_write(bytes: usize) {
    update(|report| {
        report.transport.manifest_writes += 1;
        report.transport.transport_bytes_written += bytes as u64;
    });
}

pub(super) fn record_persisted_write() {
    update(|report| report.transport.persisted_writes += 1);
}

pub(super) fn record_prepare_subprocess() {
    update(|report| report.transport.prepare_subprocesses += 1);
}

pub(super) fn record_plugin_capability_probe() {
    update(|report| report.plugin.capability_probes += 1);
}

pub(super) fn record_plugin_launch() {
    update(|report| report.plugin.launches += 1);
}

pub(super) fn set_ir_cache_enabled(enabled: bool) {
    update(|report| report.ir_cache.enabled = enabled);
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(super) fn record_ir_cache_hit() {
    update(|report| report.ir_cache.exact_hits += 1);
}

pub(super) fn record_ir_cache_miss(reason: impl Into<String>) {
    let reason = reason.into();
    update(|report| {
        report.ir_cache.exact_misses += 1;
        report.ir_cache.last_miss_reason = Some(reason);
    });
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(super) fn record_ir_cache_transport_reused() {
    update(|report| report.ir_cache.transport_modules_reused += 1);
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(super) fn record_ir_cache_frontend_skip_fallback(reason: impl Into<String>) {
    let reason = reason.into();
    update(|report| {
        report.ir_cache.frontend_skip_fallbacks += 1;
        report.ir_cache.last_frontend_skip_reason = Some(reason);
    });
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(super) fn record_ir_cache_published() {
    update(|report| report.ir_cache.generations_published += 1);
}

#[cfg_attr(not(feature = "hir-fhir"), allow(dead_code))]
pub(super) fn record_ir_cache_blobs(written: u64, deduped: u64, replaced_corrupt: u64) {
    update(|report| {
        report.ir_cache.blobs_written += written;
        report.ir_cache.blobs_deduped += deduped;
        report.ir_cache.blobs_replaced_corrupt += replaced_corrupt;
    });
}

/// Capture phase counts in-process for tests without writing to disk.
#[cfg(test)]
pub(super) fn capture<T>(
    command: &str,
    target: &str,
    f: impl FnOnce() -> T,
) -> (T, PhaseCountsReport) {
    let previous = ACTIVE.with(|cell| {
        cell.borrow_mut().replace(Collector {
            output_path: None,
            report: PhaseCountsReport::new(command, target),
        })
    });
    struct Restore {
        previous: Option<Collector>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.previous.take();
            ACTIVE.with(|cell| {
                *cell.borrow_mut() = previous;
            });
        }
    }
    let guard = Restore { previous };
    let value = f();
    let report = ACTIVE.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|collector| collector.report.clone())
            .unwrap_or_else(|| PhaseCountsReport::new(command, target))
    });
    drop(guard);
    (value, report)
}

#[cfg(test)]
#[path = "phase_counts_test.rs"]
mod phase_counts_test;
