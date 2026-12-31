//! Opt-in unified multi-target corpus coordinator (`faber corpus --unified`).
//!
//! Integrates the production case manifest (`manifest.rs`), bounded resident worker supervisor
//! (`supervisor.rs`), per-job temp isolation and resource limits (`isolation.rs`), and concurrent
//! bounded stream draining (`stream_drain.rs`) to execute each eligible entry across ISA,
//! CLIF-JIT, C, and Go from a **single compatible frontend analysis**:
//!
//! 1. Load each fixture once into a [`manifest::CaseManifestSet`] with independent per-target
//!    [`manifest::TargetContract`] oracles.
//! 2. Analyze each eligible entry once in portable HIR mode (`Target::HirFhir`), recording
//!    `frontend_analyses` via `radix::program::analyze::phase_counts::measure`.
//! 3. Qualify and emit C and Go independently (honoring `#2994` per-consumer view requirements
//!    and rational-route checks) and enqueue runnable executables into [`ResidentSupervisor`]
//!    **before** native MIR lowering so a shared native refusal leaves external jobs intact.
//! 4. Qualify the graph once for `Target::MirClif` (honoring `#2995` per-module resolved readers)
//!    and lower **one shared validated MIR** across ISA and CLIF-JIT.
//! 5. Verify `dispatched_reanalyses == 0` in every dispatched branch; preserve legitimate target
//!    declines with their exact diagnostic identities without forcing an alternate backend.
//!
//! Default `faber corpus` execution and CI policy remain untouched.

#[cfg(test)]
#[path = "unified_test.rs"]
mod unified_test;

use super::isolation::{CleanupReport, ControlReport, ResourceLimits};
use super::manifest::{self, CaseManifestSet, ManifestCase, TargetApplicability, TargetContract};
use super::selection::Selectors;
use super::supervisor::{
    IsolatedCommandBackend, IsolatedCommandJob, JobSpec, ResidentSupervisor, SupervisorConfig,
    TerminalResult, TerminalStatus,
};
use super::unified_cache::{self, CacheProfile, CacheStatus, CacheTelemetry};
use super::unified_targets::{
    BackendHooks, DEFAULT_UNIFIED_TARGETS, EmitBytesOutcome, TargetPrep,
    judge_diagnostics_against_contract, judge_run_against_contract, rational_refusals_for_graph,
    view_refusals_for_graph,
};
use super::{
    RefusalClass, ResolvedCorpusInput, device_misuse, fail_config, fail_usage,
    resolve_corpus_run_input, summary_status,
};
use faber_cli_core::cli::CorpusRunArgs;
use faber_cli_core::package;
use radix::module::codegen::Target;
use radix::module::diagnostics::render_expanded_diagnostics;
use radix::program::{analyze, qualify};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[path = "unified_scheduler.rs"]
mod unified_scheduler;

/// Configuration for one opt-in unified multi-target corpus run.
#[derive(Clone, Debug)]
pub(super) struct UnifiedConfig {
    pub(super) workspace_root: PathBuf,
    pub(super) max_workers: usize,
    pub(super) limits: ResourceLimits,
    pub(super) device: String,
    pub(super) library_home: Option<PathBuf>,
    pub(super) cache_dir: Option<PathBuf>,
    pub(super) static_preflight_helper: Option<PathBuf>,
    pub(super) cache_profile: CacheProfile,
    pub(super) diagnostic_policy: radix::module::driver::DiagnosticPolicy,
}

impl UnifiedConfig {
    pub(super) fn new(case_count: usize, workspace_root: PathBuf) -> Self {
        let max_workers = super::corpus_worker_count(case_count.max(1));
        Self {
            workspace_root,
            max_workers,
            limits: ResourceLimits::default(),
            device: "cpu".to_owned(),
            library_home: None,
            cache_dir: None,
            static_preflight_helper: None,
            cache_profile: CacheProfile::default(),
            diagnostic_policy: radix::module::driver::DiagnosticPolicy::default(),
        }
    }
}

type ReportLabel = &'static str;

/// Independent outcome recorded for one `(fixture, target)` pair.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct TargetReport {
    pub(super) target: String,
    #[serde(deserialize_with = "super::unified_worker::deserialize_label")]
    pub(super) status: ReportLabel,
    #[serde(deserialize_with = "super::unified_worker::deserialize_label")]
    pub(super) phase: ReportLabel,
    pub(super) refusal_class: Option<RefusalClass>,
    pub(super) reason: Option<String>,
    pub(super) diagnostics: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) preflight_note: Option<String>,
    pub(super) exit_code: Option<i32>,
    pub(super) reanalyses: u64,
    pub(super) elapsed_ms: f64,
    pub(super) controls: Option<ControlReport>,
    pub(super) cleanup: Option<CleanupReport>,
    pub(super) tests: Option<Value>,
}

impl TargetReport {
    fn not_applicable(target: &str, reason: Option<&str>) -> Self {
        Self {
            target: target.to_owned(),
            status: "not-applicable",
            phase: "discover",
            refusal_class: None,
            reason: reason.map(str::to_owned),
            diagnostics: None,
            exit_code: None,
            reanalyses: 0,
            elapsed_ms: 0.0,
            controls: None,
            cleanup: None,
            tests: None,
            preflight_note: None,
        }
    }

    fn refused(
        target: &str,
        phase: &'static str,
        class: RefusalClass,
        reason: Option<String>,
        diagnostics: Option<String>,
    ) -> Self {
        Self {
            target: target.to_owned(),
            status: "refused",
            phase,
            refusal_class: Some(class),
            reason,
            diagnostics,
            exit_code: None,
            reanalyses: 0,
            elapsed_ms: 0.0,
            controls: None,
            cleanup: None,
            tests: None,
            preflight_note: None,
        }
    }

    pub(super) fn failed(target: &str, phase: &'static str, reason: String) -> Self {
        Self {
            target: target.to_owned(),
            status: "fail",
            phase,
            refusal_class: None,
            reason: Some(reason.clone()),
            diagnostics: Some(reason),
            exit_code: None,
            reanalyses: 0,
            elapsed_ms: 0.0,
            controls: None,
            cleanup: None,
            tests: None,
            preflight_note: None,
        }
    }

    pub(super) fn to_json_row(&self, case: &CaseReport) -> Value {
        let mut row = json!({
            "schema": 1,
            "mode": "unified",
            "case_index": case.index,
            "case": case.case_id,
            "fingerprint": case.fingerprint,
            "target": self.target,
            "status": self.status,
            "phase": self.phase,
            "frontend_analyses": case.frontend_analyses,
            "library_interfaces_analyzed": case.library_interfaces_analyzed,
            "shared_mir_lowerings": case.shared_mir_lowerings,
            "dispatched_reanalyses": self.reanalyses,
            "timing_ms": {
                "prep": case.prep_ms,
                "target": self.elapsed_ms,
                "total": case.total_ms,
            },
        });
        if let Some(tests) = &self.tests {
            row["tests"] = tests.clone();
        }
        if let Some(class) = self.refusal_class {
            row["refusal"] = json!(class.label());
        }
        if let Some(reason) = &self.reason {
            row["reason"] = json!(reason);
        }
        if let Some(diagnostics) = &self.diagnostics {
            row["diagnostics"] = json!(diagnostics);
        }
        if let Some(note) = &self.preflight_note {
            row["static_preflight"] = json!(note);
        }
        if let Some(code) = self.exit_code {
            row["exit"] = json!(code);
        }
        if let Some(controls) = &self.controls {
            row["controls_applied"] = json!(controls.unavailable_controls().is_empty());
        }
        if let Some(cleanup) = &self.cleanup {
            row["workspace_removed"] = json!(cleanup.workspace_removed);
        }
        if let Some(cache) = &case.cache {
            row["cache_status"] = json!(cache.status.label());
            row["reanalyzed_modules"] = json!(cache.reanalyzed_modules);
            row["skipped_modules"] = json!(cache.skipped_modules);
            row["changed_module_ids"] = json!(cache.changed_module_ids);
            row["verdicts_reused"] = json!(cache.verdicts_reused);
            if let Some(reason) = &cache.miss_reason {
                row["cache_miss_reason"] = json!(reason.label());
            }
            if let Some(digest) = &cache.baseline_digest {
                row["cache_baseline_digest"] = json!(digest);
            }
        }
        row
    }
}

/// Ordered per-case report carrying analysis telemetry and every target's independent verdict.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(super) struct CaseReport {
    pub(super) index: usize,
    pub(super) case_id: String,
    pub(super) fingerprint: Option<String>,
    pub(super) frontend_analyses: u64,
    pub(super) library_interfaces_analyzed: u64,
    pub(super) shared_mir_lowerings: u64,
    pub(super) dispatched_reanalyses: u64,
    pub(super) cache: Option<CacheTelemetry>,
    pub(super) targets: BTreeMap<String, TargetReport>,
    pub(super) prep_ms: f64,
    pub(super) total_ms: f64,
}

impl CaseReport {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn target(&self, name: &str) -> Option<&TargetReport> {
        self.targets.get(name)
    }
}

/// Aggregate summary counters across all `(fixture, target)` results in one unified run.
#[derive(Clone, Debug, Default)]
pub(super) struct UnifiedSummary {
    pub(super) cases: usize,
    pub(super) target_runs: usize,
    pub(super) passed: usize,
    pub(super) refused_designed: usize,
    pub(super) refused_not_yet: usize,
    pub(super) refused_never: usize,
    pub(super) not_applicable: usize,
    pub(super) failed: usize,
    pub(super) total_frontend_analyses: u64,
    pub(super) total_shared_mir_lowerings: u64,
    pub(super) total_dispatched_reanalyses: u64,
    pub(super) cache_hits: usize,
    pub(super) cache_partial_hits: usize,
    pub(super) cache_misses: usize,
    pub(super) total_reanalyzed_modules: u64,
    pub(super) total_skipped_modules: u64,
}

impl UnifiedSummary {
    fn record_target(&mut self, report: &TargetReport) {
        self.target_runs += 1;
        match report.status {
            "pass" => self.passed += 1,
            "not-applicable" => self.not_applicable += 1,
            "refused" => match report.refusal_class.unwrap_or(RefusalClass::Never) {
                RefusalClass::Designed => self.refused_designed += 1,
                RefusalClass::NotYet => self.refused_not_yet += 1,
                RefusalClass::Never => self.refused_never += 1,
            },
            _ => self.failed += 1,
        }
    }

    fn record_case(&mut self, case_report: &CaseReport) {
        self.cases += 1;
        self.total_frontend_analyses += case_report.frontend_analyses;
        self.total_shared_mir_lowerings += case_report.shared_mir_lowerings;
        self.total_dispatched_reanalyses += case_report.dispatched_reanalyses;
        if let Some(cache) = &case_report.cache {
            match cache.status {
                CacheStatus::Hit => self.cache_hits += 1,
                CacheStatus::PartialHit => self.cache_partial_hits += 1,
                CacheStatus::Miss => self.cache_misses += 1,
            }
            self.total_reanalyzed_modules += cache.reanalyzed_modules;
            self.total_skipped_modules += cache.skipped_modules;
        }
        for target_report in case_report.targets.values() {
            self.record_target(target_report);
        }
    }

    pub(super) fn refused_total(&self) -> usize {
        self.refused_designed + self.refused_not_yet + self.refused_never
    }

    pub(super) fn status(&self) -> &'static str {
        summary_status(self.passed, self.refused_total(), self.failed)
    }
}

/// Complete report returned by [`run_manifest`].
#[cfg(test)]
#[derive(Clone, Debug)]
pub(super) struct UnifiedRunReport {
    pub(super) cases: Vec<CaseReport>,
    pub(super) summary: UnifiedSummary,
    pub(super) scheduler: Option<super::supervisor::SupervisorStats>,
    pub(super) scheduling_error: Option<String>,
}

/// CLI entry point for `faber corpus --unified [--targets ...]`.
pub(super) fn execute(args: &CorpusRunArgs) {
    let target_list: Vec<String> = if args.targets.is_empty() {
        DEFAULT_UNIFIED_TARGETS
            .iter()
            .map(|name| (*name).to_owned())
            .collect()
    } else {
        args.targets.clone()
    };
    if args.device != "cpu"
        && !target_list.iter().any(|t| t == "clif-jit")
        && let Some(message) = device_misuse(&args.device, &target_list[0])
    {
        fail_config(&message);
    }
    let target_refs: Vec<&str> = target_list.iter().map(String::as_str).collect();
    let manifest = match resolve_corpus_run_input(args.input.as_deref()) {
        ResolvedCorpusInput::Path(path) => {
            if path.is_dir() && path.join("corpus.toml").is_file() {
                let selectors = Selectors {
                    domains: args.domain.clone(),
                    categories: args.category.clone(),
                    cases: args.case.clone(),
                    filter: args.filter.clone(),
                };
                manifest::load_suite_manifest(&path, &target_refs, &selectors)
                    .unwrap_or_else(|error| error.exit())
            } else {
                if args.filter.is_some()
                    || !args.domain.is_empty()
                    || !args.category.is_empty()
                    || !args.case.is_empty()
                {
                    fail_usage("--filter/--domain/--category/--case apply only to a suite");
                }
                manifest::load_single_manifest(&path, &target_refs)
                    .unwrap_or_else(|error| error.exit())
            }
        }
        ResolvedCorpusInput::EmbeddedCase { suite_dir, case_id } => {
            if args.filter.is_some()
                || !args.domain.is_empty()
                || !args.category.is_empty()
                || !args.case.is_empty()
            {
                fail_usage("selection flags cannot be combined with a single embedded case ID");
            }
            let selectors = Selectors {
                cases: vec![case_id],
                ..Selectors::default()
            };
            manifest::load_suite_manifest(&suite_dir, &target_refs, &selectors)
                .unwrap_or_else(|error| error.exit())
        }
        ResolvedCorpusInput::EmbeddedAllSuites(suite_dirs) => {
            if suite_dirs.len() != 1 {
                fail_usage(
                    "unified mode requires one suite directory, single file, or embedded case ID",
                );
            }
            let selectors = Selectors {
                domains: args.domain.clone(),
                categories: args.category.clone(),
                cases: args.case.clone(),
                filter: args.filter.clone(),
            };
            manifest::load_suite_manifest(&suite_dirs[0], &target_refs, &selectors)
                .unwrap_or_else(|error| error.exit())
        }
    };

    let temp_root = match tempfile::TempDir::new() {
        Ok(dir) => dir,
        Err(error) => fail_config(&format!("cannot create unified workspace root: {error}")),
    };
    let mut config = UnifiedConfig::new(manifest.cases.len(), temp_root.path().to_path_buf());
    config.device.clone_from(&args.device);
    config.library_home.clone_from(&args.library.library_home);
    config.cache_dir.clone_from(&args.cache_dir);
    if args.static_preflight {
        config.static_preflight_helper = Some(
            args.static_preflight_helper
                .clone()
                .unwrap_or_else(|| PathBuf::from("corpus-preflight")),
        );
    }

    let stdout = std::io::stdout();
    let mut writer = stdout.lock();
    let mut output = CaseOutput::new(&mut writer, &manifest.targets);
    let (scheduler, scheduling_error) =
        unified_scheduler::run_ordered(&manifest, &config, &mut |case| {
            output.record(&case);
        });
    let summary = output.summary;
    let output_error = output.error;
    if let Some(error) = output_error {
        if error.kind() != io::ErrorKind::BrokenPipe {
            eprintln!("cannot write unified corpus output: {error}");
        }
        drop(temp_root);
        std::process::exit(faber_cli_core::exit_status::FAILURE);
    }
    if let Some(stats) = &scheduler {
        eprintln!(
            "unified workers (observed): peak_active={}, loss={}, spawned={}, replaced={}, timeouts={}, traps={}, malformed={}, peak_pending={}, peak_buffered={}",
            stats.peak_active,
            stats.worker_losses,
            stats.workers_spawned,
            stats.workers_replaced,
            stats.timeouts,
            stats.traps,
            stats.malformed_responses,
            stats.peak_pending,
            stats.peak_completed_buffered
        );
    }
    if let Some(error) = &scheduling_error {
        eprintln!("unified scheduler error: {error}");
    }
    eprintln!(
        "corpus unified summary: {} case(s), {} target run(s): {} passed, {} refused ({} designed, {} not-yet, {} never), {} not-applicable, failed: {} [{}] (frontends={}, shared_mir={}, reanalyses={}, cache_hits={}, cache_partial_hits={}, cache_misses={})",
        summary.cases,
        summary.target_runs,
        summary.passed,
        summary.refused_total(),
        summary.refused_designed,
        summary.refused_not_yet,
        summary.refused_never,
        summary.not_applicable,
        summary.failed,
        summary.status(),
        summary.total_frontend_analyses,
        summary.total_shared_mir_lowerings,
        summary.total_dispatched_reanalyses,
        summary.cache_hits,
        summary.cache_partial_hits,
        summary.cache_misses,
    );
    let summary_json = summary_json(
        &summary,
        &manifest.targets,
        scheduler.as_ref(),
        scheduling_error.as_deref(),
        config.cache_dir.is_some(),
    );
    if let Err(error) =
        write_without_sigpipe(|| writeln!(writer, "{summary_json}").and_then(|()| writer.flush()))
    {
        if error.kind() != io::ErrorKind::BrokenPipe {
            eprintln!("cannot write unified corpus output: {error}");
        }
        drop(temp_root);
        std::process::exit(faber_cli_core::exit_status::FAILURE);
    }
    let exit_code = exit_code_for_summary(&summary);
    if exit_code != 0 {
        drop(temp_root);
        std::process::exit(exit_code);
    }
}

fn summary_json(
    summary: &UnifiedSummary,
    targets: &[String],
    scheduler: Option<&super::supervisor::SupervisorStats>,
    scheduling_error: Option<&str>,
    cache_enabled: bool,
) -> Value {
    let mut summary_json = json!({
        "schema": 1,
        "type": "summary",
        "mode": "unified",
        "targets": targets,
        "cases": summary.cases,
        "target_runs": summary.target_runs,
        "passed": summary.passed,
        "refused": summary.refused_total(),
        "refused_designed": summary.refused_designed,
        "refused_not_yet": summary.refused_not_yet,
        "refused_never": summary.refused_never,
        "not_applicable": summary.not_applicable,
        "failed": summary.failed,
        "status": summary.status(),
        "frontend_analyses": summary.total_frontend_analyses,
        "shared_mir_lowerings": summary.total_shared_mir_lowerings,
        "dispatched_reanalyses": summary.total_dispatched_reanalyses,
    });
    let scheduler_json = scheduler_summary(scheduler, scheduling_error);
    if let (Some(summary_map), Some(scheduler_map)) =
        (summary_json.as_object_mut(), scheduler_json.as_object())
    {
        summary_map.extend(scheduler_map.clone());
    }
    if cache_enabled {
        summary_json["cache_hits"] = json!(summary.cache_hits);
        summary_json["cache_partial_hits"] = json!(summary.cache_partial_hits);
        summary_json["cache_misses"] = json!(summary.cache_misses);
        summary_json["reanalyzed_modules"] = json!(summary.total_reanalyzed_modules);
        summary_json["skipped_modules"] = json!(summary.total_skipped_modules);
    }
    summary_json
}

struct CaseOutput<'a, W> {
    writer: &'a mut W,
    targets: &'a [String],
    summary: UnifiedSummary,
    error: Option<io::Error>,
}

impl<'a, W: Write> CaseOutput<'a, W> {
    fn new(writer: &'a mut W, targets: &'a [String]) -> Self {
        Self {
            writer,
            targets,
            summary: UnifiedSummary::default(),
            error: None,
        }
    }

    fn record(&mut self, case: &CaseReport) {
        self.summary.record_case(case);
        if self.error.is_none() {
            self.error =
                write_without_sigpipe(|| write_case(self.writer, case, self.targets)).err();
        }
    }
}

fn write_case(writer: &mut impl Write, case: &CaseReport, targets: &[String]) -> io::Result<()> {
    for target in targets {
        if let Some(row) = case.targets.get(target) {
            writeln!(writer, "{}", row.to_json_row(case))?;
        }
    }
    writer.flush()
}

// SIGPIPE is restored to default by the CLI. Block it only in the writing thread, consume
// the signal generated by a failed write, then restore the caller's mask. Workers can still
// finish and be reaped after the reader closes its pipe.
#[cfg(unix)]
fn write_without_sigpipe(f: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        let mut old: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGPIPE);
        let mask_error = libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut old);
        if mask_error != 0 {
            return Err(io::Error::from_raw_os_error(mask_error));
        }
        let mut pending: libc::sigset_t = std::mem::zeroed();
        libc::sigpending(&mut pending);
        let already_pending = libc::sigismember(&pending, libc::SIGPIPE) == 1;
        let result = f();
        libc::sigpending(&mut pending);
        if libc::sigismember(&pending, libc::SIGPIPE) == 1
            && !already_pending
            && result
                .as_ref()
                .is_err_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
        {
            let mut signal = 0;
            libc::sigwait(&set, &mut signal);
        }
        libc::pthread_sigmask(libc::SIG_SETMASK, &old, std::ptr::null_mut());
        result
    }
}

#[cfg(not(unix))]
fn write_without_sigpipe(f: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
    f()
}

/// Process exit status matching `corpus.rs`: nonzero when any target failed.
pub(super) fn exit_code_for_summary(summary: &UnifiedSummary) -> i32 {
    if summary.failed > 0 {
        faber_cli_core::exit_status::FAILURE
    } else {
        0
    }
}

struct QueuedRun {
    report_index: usize,
    contract: TargetContract,
    output_dir: Option<PathBuf>,
    job: JobSpec<IsolatedCommandJob>,
}

/// Execute every fixture in `manifest` through the opt-in unified multi-target coordinator.
///
/// Guarantees:
/// - At most one portable frontend analysis per eligible entry (`frontend_analyses == 1`).
/// - Zero repeated analyses inside dispatched target branches (`dispatched_reanalyses == 0`).
/// - Independent qualification/execution for C and Go before shared native MIR lowering, so a
///   shared native refusal leaves external jobs completely intact.
/// - One shared validated native MIR shared across ISA and CLIF-JIT.
/// - Supervised execution through [`ResidentSupervisor`] + [`IsolatedCommandBackend`] with
///   per-job [`isolation::JobWorkspace`], [`ResourceLimits`], and bounded stream draining.
#[cfg(test)]
pub(super) fn run_manifest<H: BackendHooks>(
    manifest: &CaseManifestSet,
    config: &UnifiedConfig,
    hooks: &H,
) -> UnifiedRunReport {
    let mut preflight = config
        .static_preflight_helper
        .as_deref()
        .map(super::static_preflight::Preflight::new);
    let cases = manifest
        .cases
        .iter()
        .map(|entry| run_single_case(entry, &manifest.targets, config, hooks, preflight.as_mut()))
        .collect();
    summarize_cases(cases, None, None)
}

#[cfg(test)]
fn summarize_cases(
    cases: Vec<CaseReport>,
    scheduler: Option<super::supervisor::SupervisorStats>,
    scheduling_error: Option<String>,
) -> UnifiedRunReport {
    let mut summary = UnifiedSummary::default();
    for case_report in &cases {
        summary.record_case(case_report);
    }
    UnifiedRunReport {
        cases,
        summary,
        scheduler,
        scheduling_error,
    }
}

fn scheduler_summary(
    stats: Option<&super::supervisor::SupervisorStats>,
    error: Option<&str>,
) -> Value {
    let complete = error.is_none();
    json!({
        "worker_loss": stats.filter(|_| complete).map(|s| s.worker_losses),
        "peak_active": stats.filter(|_| complete).map(|s| s.peak_active),
        "worker_loss_observed": stats.map(|s| s.worker_losses),
        "peak_active_observed": stats.map(|s| s.peak_active),
        "scheduling_error": error,
    })
}

pub(super) fn run_single_case<H: BackendHooks>(
    entry: &ManifestCase,
    targets: &[String],
    config: &UnifiedConfig,
    hooks: &H,
    mut preflight: Option<&mut super::static_preflight::Preflight>,
) -> CaseReport {
    let started = Instant::now();
    let mut target_reports: BTreeMap<String, TargetReport> = BTreeMap::new();
    let mut applicable_targets: Vec<&TargetContract> = Vec::new();
    for name in targets {
        let Some(contract) = entry.target(name) else {
            continue;
        };
        match contract.applicability_on_device(&config.device) {
            TargetApplicability::Applicable => applicable_targets.push(contract),
            TargetApplicability::NotApplicable { reason } => {
                target_reports.insert(name.clone(), TargetReport::not_applicable(name, reason));
            }
        }
    }

    if applicable_targets.is_empty() {
        return CaseReport {
            index: entry.index,
            case_id: entry.id.clone(),
            fingerprint: entry.fingerprint.clone(),
            frontend_analyses: 0,
            library_interfaces_analyzed: 0,
            shared_mir_lowerings: 0,
            dispatched_reanalyses: 0,
            cache: None,
            targets: target_reports,
            prep_ms: started.elapsed().as_secs_f64() * 1000.0,
            total_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
    }

    if entry.test_only
        && applicable_targets
            .iter()
            .all(|contract| matches!(contract.outcome, super::manifest::ResolvedOutcome::Pass))
    {
        for contract in applicable_targets {
            if contract.target == "clif-jit" && contract.run_tests {
                let mut report = TargetReport::failed(&contract.target, "test", String::new());
                report.status = "pass";
                report.reason = None;
                report.diagnostics = None;
                fold_test_section(&mut report, entry, contract, config);
                target_reports.insert(contract.target.clone(), report);
            } else {
                target_reports.insert(
                    contract.target.clone(),
                    TargetReport::not_applicable(&contract.target, None),
                );
            }
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        return CaseReport {
            index: entry.index,
            case_id: entry.id.clone(),
            fingerprint: entry.fingerprint.clone(),
            frontend_analyses: 0,
            library_interfaces_analyzed: 0,
            shared_mir_lowerings: 0,
            dispatched_reanalyses: 0,
            cache: None,
            targets: target_reports,
            prep_ms: elapsed_ms,
            total_ms: elapsed_ms,
        };
    }

    let case_work_dir = config
        .workspace_root
        .join(format!("case-{:04}", entry.index));
    let _dir_created = std::fs::create_dir_all(&case_work_dir);

    let canonical_entry =
        std::fs::canonicalize(&entry.input).unwrap_or_else(|_| entry.input.clone());
    let mut base_cfg = package::product_locale_base().with_target(Target::HirFhir);
    if let Some(lib_home) = &config.library_home {
        base_cfg = base_cfg.with_library_home(lib_home.clone());
    }
    let mut cfg = package::KernelPolicy::default().apply(base_cfg, Some(&canonical_entry));
    cfg.diagnostic_policy = config.diagnostic_policy.clone();

    // Step 1: Analyze each eligible entry ONCE in portable HIR mode (or reuse verified
    // incremental artifacts when opt-in `--cache-dir` is enabled).
    let seams = package::faber_analysis_seams();
    let (analysis_result, frontend_analyses, library_interfaces_analyzed, cache_telemetry) =
        if let Some(cache_dir) = &config.cache_dir {
            match unified_cache::load_or_analyze_case(
                cache_dir,
                &entry.id,
                &canonical_entry,
                &cfg,
                &config.cache_profile,
                &seams,
            ) {
                Ok(outcome) => (
                    Ok((outcome.graph, outcome.library_cache)),
                    outcome.frontend_analyses,
                    outcome.library_interfaces_analyzed,
                    Some(outcome.telemetry),
                ),
                Err((diagnostics, telemetry)) => (
                    Err(diagnostics),
                    telemetry.reanalyzed_modules,
                    0,
                    Some(telemetry),
                ),
            }
        } else {
            let (res, analysis_counts) = analyze::phase_counts::measure(|| {
                analyze::analyze_package_retaining_library_cache(&cfg, &canonical_entry, &seams)
            });
            (
                res.map(|(g, c)| (g, Some(c))),
                analysis_counts.modules_analyzed,
                analysis_counts.library_interfaces_analyzed,
                None,
            )
        };

    let (mut graph, cache) = match analysis_result {
        Ok(pair) => pair,
        Err(diagnostics) => {
            let text = render_expanded_diagnostics(&diagnostics);
            for contract in applicable_targets {
                let (status, refusal_class, reason, phase) =
                    judge_diagnostics_against_contract(contract, &text, None, "analyze");
                target_reports.insert(
                    contract.target.clone(),
                    TargetReport {
                        target: contract.target.clone(),
                        status,
                        phase,
                        refusal_class,
                        reason,
                        diagnostics: Some(text.clone()),
                        exit_code: None,
                        reanalyses: 0,
                        elapsed_ms: 0.0,
                        controls: None,
                        cleanup: None,
                        tests: None,
                        preflight_note: None,
                    },
                );
            }
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            return CaseReport {
                index: entry.index,
                case_id: entry.id.clone(),
                fingerprint: entry.fingerprint.clone(),
                frontend_analyses,
                library_interfaces_analyzed,
                shared_mir_lowerings: 0,
                dispatched_reanalyses: 0,
                cache: cache_telemetry,
                targets: target_reports,
                prep_ms: elapsed_ms,
                total_ms: elapsed_ms,
            };
        }
    };

    if let Err(diagnostics) = qualify::evaluate_emitter_initializers(&mut graph, &cfg) {
        let text = render_expanded_diagnostics(&diagnostics);
        for contract in applicable_targets {
            let (status, refusal_class, reason, phase) =
                judge_diagnostics_against_contract(contract, &text, None, "analyze");
            target_reports.insert(
                contract.target.clone(),
                TargetReport {
                    target: contract.target.clone(),
                    status,
                    phase,
                    refusal_class,
                    reason,
                    diagnostics: Some(text.clone()),
                    exit_code: None,
                    reanalyses: 0,
                    elapsed_ms: 0.0,
                    controls: None,
                    cleanup: None,
                    tests: None,
                    preflight_note: None,
                },
            );
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        return CaseReport {
            index: entry.index,
            case_id: entry.id.clone(),
            fingerprint: entry.fingerprint.clone(),
            frontend_analyses,
            library_interfaces_analyzed,
            shared_mir_lowerings: 0,
            dispatched_reanalyses: 0,
            cache: cache_telemetry,
            targets: target_reports,
            prep_ms: elapsed_ms,
            total_ms: elapsed_ms,
        };
    }

    let mut queued: Vec<QueuedRun> = Vec::new();
    let mut preflight_notes = BTreeMap::new();
    let mut dispatched_reanalyses: u64 = 0;

    // Step 2: Independently qualify, emit, and build external HIR targets (C and Go) BEFORE
    // native MIR qualification/lowering so a shared native refusal leaves external jobs intact.
    let Some(entry_key) = graph.entry.clone() else {
        for contract in applicable_targets {
            target_reports.insert(
                contract.target.clone(),
                TargetReport::failed(
                    &contract.target,
                    "analyze",
                    "missing package entry".to_owned(),
                ),
            );
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        return CaseReport {
            index: entry.index,
            case_id: entry.id.clone(),
            fingerprint: entry.fingerprint.clone(),
            frontend_analyses,
            library_interfaces_analyzed,
            shared_mir_lowerings: 0,
            dispatched_reanalyses: 0,
            cache: cache_telemetry,
            targets: target_reports,
            prep_ms: elapsed_ms,
            total_ms: elapsed_ms,
        };
    };

    {
        let hydrated_entry = unified_cache::clone_entry_with_carried_providers(&graph, &entry_key);
        let entry_unit = hydrated_entry
            .as_ref()
            .unwrap_or(&graph.nodes[&entry_key].analysis);
        for contract in &applicable_targets {
            let Some((hir_target, widen_host_floats, plugin_name)) = (match contract.target.as_str()
            {
                "c" => Some((Target::HirC, true, "faber-emit-c")),
                "go" => Some((Target::HirGo, false, "faber-emit-go")),
                _ => None,
            }) else {
                continue;
            };
            let branch_start = Instant::now();
            if let Some(checker) = preflight.as_deref_mut() {
                drop(checker.take_note());
            }
            let (prep, counts) = analyze::phase_counts::measure(|| {
                if let Err((class, text)) = view_refusals_for_graph(&graph, hir_target) {
                    return TargetPrep::Refused {
                        phase: "qualify",
                        class,
                        diagnostics: text,
                    };
                }
                if let Err(diag) =
                    analyze::preflight_external_emitter(&graph, &contract.target, plugin_name)
                {
                    let text = render_expanded_diagnostics(&[diag]);
                    return TargetPrep::Refused {
                        phase: "qualify",
                        class: super::named_capability_refusal(&text)
                            .map_or(RefusalClass::Never, |(_, class)| class),
                        diagnostics: text,
                    };
                }
                if let Err((class, text)) = rational_refusals_for_graph(&graph, &contract.target) {
                    return TargetPrep::Refused {
                        phase: "qualify",
                        class,
                        diagnostics: text,
                    };
                }
                match hooks.emit_external_hir(
                    &contract.target,
                    &canonical_entry,
                    entry_unit,
                    &cfg,
                    widen_host_floats,
                    contract.setup_timeout,
                    &config.limits,
                ) {
                    EmitBytesOutcome::Bytes(bytes) => hooks.build_external_preflight(
                        &contract.target,
                        &bytes,
                        contract,
                        &case_work_dir,
                        &config.limits,
                        preflight.as_deref_mut(),
                    ),
                    EmitBytesOutcome::Refused { class, diagnostics } => TargetPrep::Refused {
                        phase: "emit",
                        class,
                        diagnostics,
                    },
                    EmitBytesOutcome::Unavailable(diagnostics) => TargetPrep::Refused {
                        phase: "emit",
                        class: RefusalClass::Never,
                        diagnostics,
                    },
                    EmitBytesOutcome::Failed(diagnostics) => TargetPrep::Failed {
                        phase: "emit",
                        diagnostics,
                    },
                }
            });
            if let Some(note) = preflight
                .as_deref_mut()
                .and_then(|checker| checker.take_note())
            {
                preflight_notes.insert(contract.target.clone(), note);
            }
            dispatched_reanalyses += counts.modules_analyzed;
            record_prep(
                entry,
                contract,
                prep,
                counts.modules_analyzed,
                branch_start.elapsed().as_secs_f64() * 1000.0,
                &mut queued,
                &mut target_reports,
            );
        }
    }

    // Step 3: Qualify once for `Target::MirClif` and lower ONE shared validated MIR for ISA & CLIF.
    let native_targets: Vec<&TargetContract> = applicable_targets
        .iter()
        .copied()
        .filter(|contract| matches!(contract.target.as_str(), "isa" | "clif-jit"))
        .collect();

    let mut shared_mir_lowerings: u64 = 0;
    let mut validated_no_entry = false;
    let mut clif_lower_only = false;
    let needs_library_proof = applicable_targets
        .iter()
        .any(|contract| library_candidate(contract));
    if !native_targets.is_empty() || needs_library_proof {
        let native_cfg = cfg.clone().with_target(Target::MirClif);
        let ((native_outcome, mir_count), native_counts) = analyze::phase_counts::measure(|| {
            if let Err((class, text)) = view_refusals_for_graph(&graph, Target::MirClif) {
                return (Err(("qualify", Some(class), text)), 0_u64);
            }
            if let Err(diagnostics) = qualify::qualify_program(&mut graph, &native_cfg) {
                return (
                    Err(("qualify", None, render_expanded_diagnostics(&diagnostics))),
                    0_u64,
                );
            }
            let seams = package::mir::faber_mir_seams();
            let mut per_target: Vec<(&TargetContract, TargetPrep, u64, f64)> = Vec::new();
            let lowered_res = radix::program::mir::with_check_lowered_package_mir_qualified(
                &native_cfg,
                graph,
                cache,
                &seams,
                |lowered| {
                    let validated = &lowered.validated;
                    validated_no_entry =
                        validated
                            .validation()
                            .interner
                            .as_interner()
                            .is_some_and(|interner| {
                                radix_mir::names::MirNames::new(
                                    validated.program(),
                                    validated.validation().types.as_table(),
                                    interner,
                                )
                                .explicit_entry_function()
                                .is_none()
                            });
                    for contract in &native_targets {
                        if contract.target == "clif-jit"
                            && validated_no_entry
                            && library_candidate(contract)
                        {
                            clif_lower_only = true;
                            continue;
                        }
                        let branch_start = Instant::now();
                        let (prep, counts) =
                            analyze::phase_counts::measure(|| match contract.target.as_str() {
                                "isa" => {
                                    let (emitted, has_main_entry) = hooks.emit_isa_object(
                                        validated,
                                        contract.setup_timeout,
                                        &config.limits,
                                    );
                                    match emitted {
                                        EmitBytesOutcome::Bytes(bytes) => hooks
                                            .prepare_isa_runnable(
                                                &bytes,
                                                has_main_entry,
                                                contract,
                                                &case_work_dir,
                                                &config.limits,
                                            ),
                                        EmitBytesOutcome::Refused { class, diagnostics } => {
                                            TargetPrep::Refused {
                                                phase: "emit",
                                                class,
                                                diagnostics,
                                            }
                                        }
                                        EmitBytesOutcome::Unavailable(diagnostics) => {
                                            TargetPrep::Refused {
                                                phase: "emit",
                                                class: RefusalClass::Never,
                                                diagnostics,
                                            }
                                        }
                                        EmitBytesOutcome::Failed(diagnostics) => {
                                            TargetPrep::Failed {
                                                phase: "lir",
                                                diagnostics,
                                            }
                                        }
                                    }
                                }
                                "clif-jit" => hooks.prepare_clif_jit(
                                    &canonical_entry,
                                    lowered,
                                    contract,
                                    &case_work_dir,
                                    &config.limits,
                                    &config.device,
                                ),
                                other => TargetPrep::Failed {
                                    phase: "mir",
                                    diagnostics: format!("unexpected native target `{other}`"),
                                },
                            });
                        per_target.push((
                            contract,
                            prep,
                            counts.modules_analyzed,
                            branch_start.elapsed().as_secs_f64() * 1000.0,
                        ));
                    }
                },
            );
            match lowered_res {
                Ok(()) => (Ok(per_target), 1_u64),
                Err(diagnostics) => {
                    validated_no_entry = false;
                    (
                        Err(("mir", None, render_expanded_diagnostics(&diagnostics))),
                        0_u64,
                    )
                }
            }
        });
        shared_mir_lowerings += mir_count;
        dispatched_reanalyses += native_counts.modules_analyzed;

        match native_outcome {
            Ok(results) => {
                if clif_lower_only
                    && let Some(contract) = native_targets
                        .iter()
                        .find(|contract| contract.target == "clif-jit")
                {
                    let (status, refusal_class, reason) = judge_run_against_contract(
                        contract,
                        Some(0),
                        None,
                        &[],
                        &[],
                        Some(&case_work_dir),
                        &[],
                    );
                    let mut report = TargetReport::failed("clif-jit", "lower", String::new());
                    report.status = status;
                    report.refusal_class = refusal_class;
                    report.reason = reason;
                    report.diagnostics = None;
                    target_reports.insert("clif-jit".to_owned(), report);
                }
                for (contract, prep, branch_reanalyses, elapsed_ms) in results {
                    dispatched_reanalyses += branch_reanalyses;
                    record_prep(
                        entry,
                        contract,
                        prep,
                        branch_reanalyses,
                        elapsed_ms,
                        &mut queued,
                        &mut target_reports,
                    );
                }
            }
            Err((phase, default_class, diagnostics)) => {
                for contract in native_targets {
                    let (status, refusal_class, reason, final_phase) =
                        judge_diagnostics_against_contract(
                            contract,
                            &diagnostics,
                            default_class,
                            phase,
                        );
                    target_reports.insert(
                        contract.target.clone(),
                        TargetReport {
                            target: contract.target.clone(),
                            status,
                            phase: final_phase,
                            refusal_class,
                            reason,
                            diagnostics: Some(diagnostics.clone()),
                            exit_code: None,
                            reanalyses: native_counts.modules_analyzed,
                            elapsed_ms: 0.0,
                            controls: None,
                            cleanup: None,
                            tests: None,
                            preflight_note: None,
                        },
                    );
                }
            }
        }
    }

    // Any unknown non-(c|go|isa|clif-jit) target requested via `--targets` refuses explicitly.
    for contract in &applicable_targets {
        if !matches!(contract.target.as_str(), "c" | "go" | "isa" | "clif-jit")
            && !target_reports.contains_key(&contract.target)
        {
            target_reports.insert(
                contract.target.clone(),
                TargetReport::refused(
                    &contract.target,
                    "discover",
                    RefusalClass::Never,
                    Some(format!(
                        "target `{}` is not supported by the unified coordinator",
                        contract.target
                    )),
                    None,
                ),
            );
        }
    }

    let prep_ms = started.elapsed().as_secs_f64() * 1000.0;

    // Step 4: Execute all queued runnable executables through `ResidentSupervisor` +
    // `IsolatedCommandBackend` (private workspace, resource limits, concurrent bounded draining).
    if !queued.is_empty() {
        let mut by_index: BTreeMap<usize, (TargetContract, Option<PathBuf>)> = BTreeMap::new();
        let mut jobs: Vec<JobSpec<IsolatedCommandJob>> = Vec::with_capacity(queued.len());
        for item in queued {
            by_index.insert(item.report_index, (item.contract, item.output_dir));
            jobs.push(item.job);
        }
        let workers = config.max_workers.clamp(1, jobs.len());
        let sup_config = SupervisorConfig::isolated(workers);
        let backend = IsolatedCommandBackend::new(case_work_dir.clone(), config.limits.clone());
        let mut terminals: Vec<TerminalResult> = Vec::with_capacity(jobs.len());
        let (supervisor_error, mut iso_reports) = match ResidentSupervisor::new(sup_config, backend)
        {
            Ok(mut supervisor) => {
                let run_result = supervisor.run(jobs, &mut |terminal| terminals.push(terminal));
                let mut backend = supervisor.into_backend();
                let iso_reports = backend.take_reports();
                let supervisor_error = run_result
                    .err()
                    .map(|error| format!("supervisor error: {error}"));
                (supervisor_error, iso_reports)
            }
            Err(error) => (
                Some(format!("supervisor configuration error: {error}")),
                BTreeMap::new(),
            ),
        };
        for terminal in terminals {
            let Some((contract, output_dir)) = by_index.remove(&terminal.report_index) else {
                continue;
            };
            let (controls, cleanup) = iso_reports
                .remove(&terminal.report_index)
                .map_or((None, None), |(c, cl)| (Some(c), Some(cl)));
            let report = judge_terminal(
                &contract,
                terminal,
                output_dir.as_deref(),
                controls,
                cleanup,
                &config.limits,
                validated_no_entry,
            );
            target_reports.insert(contract.target.clone(), report);
        }
        for (_, (contract, _)) in by_index {
            let reason = supervisor_error
                .clone()
                .unwrap_or_else(|| "supervisor did not produce a terminal result".to_owned());
            target_reports.insert(
                contract.target.clone(),
                TargetReport::failed(&contract.target, "run", reason),
            );
        }
    }

    for contract in &applicable_targets {
        if contract.run_tests
            && let Some(report) = target_reports.get_mut(&contract.target)
            && report.status == "pass"
        {
            fold_test_section(report, entry, contract, config);
        }
    }

    for (target, note) in preflight_notes {
        if let Some(report) = target_reports.get_mut(&target) {
            report.preflight_note = Some(note);
        }
    }
    CaseReport {
        index: entry.index,
        case_id: entry.id.clone(),
        fingerprint: entry.fingerprint.clone(),
        frontend_analyses,
        library_interfaces_analyzed,
        shared_mir_lowerings,
        dispatched_reanalyses,
        cache: cache_telemetry,
        targets: target_reports,
        prep_ms,
        total_ms: started.elapsed().as_secs_f64() * 1000.0,
    }
}

fn library_fallback(
    contract: &TargetContract,
    validated_no_entry: bool,
    exit_code: i32,
    stdout: &[u8],
    stderr: &[u8],
    output_dir: Option<&Path>,
    overflows: &[String],
) -> bool {
    let stderr_text = String::from_utf8_lossy(stderr);
    validated_no_entry
        && library_candidate(contract)
        && exit_code == 70
        && overflows.is_empty()
        && !super::sanitizer_report(&stderr_text)
        && (contract.stdout.is_some() || contract.stdout_contains.is_some() || stdout.is_empty())
        && judge_run_against_contract(
            contract,
            Some(0),
            None,
            stdout,
            stderr,
            output_dir,
            overflows,
        )
        .0 == "pass"
        && stderr_text
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .and_then(|line| line.strip_prefix("error: "))
            == Some(radix_mir::names::NO_ENTRY_FUNCTION)
}

fn library_candidate(contract: &TargetContract) -> bool {
    contract.check_only
        && contract.exit.expects_clean_exit()
        && contract.reject_tokens.is_empty()
        && matches!(contract.outcome, super::manifest::ResolvedOutcome::Pass)
}

fn fold_test_section(
    report: &mut TargetReport,
    entry: &ManifestCase,
    contract: &TargetContract,
    config: &UnifiedConfig,
) {
    let run = std::env::current_exe()
        .map_err(|e| format!("cannot locate faber executable: {e}"))
        .and_then(|faber| {
            super::test_section::run_isolated_input(
                &entry.input,
                &contract.working_dir,
                contract.run_timeout,
                &faber,
                config.library_home.as_deref(),
                &config.workspace_root,
                &entry.id,
                &config.limits,
            )
        });
    let mut row = json!({"status": report.status, "reason": report.reason});
    super::test_section::fold(&mut row, run);
    report.tests = row.get("tests").cloned();
    if row["status"] == "fail" {
        report.status = "fail";
        report.reason = row["reason"].as_str().map(str::to_owned);
    }
}

fn record_prep(
    entry: &ManifestCase,
    contract: &TargetContract,
    prep: TargetPrep,
    reanalyses: u64,
    elapsed_ms: f64,
    queued: &mut Vec<QueuedRun>,
    reports: &mut BTreeMap<String, TargetReport>,
) {
    if reanalyses != 0 {
        reports.insert(
            contract.target.clone(),
            TargetReport {
                target: contract.target.clone(),
                status: "fail",
                phase: "reanalysis",
                refusal_class: None,
                reason: Some(format!(
                    "dispatched branch `{}` triggered {reanalyses} repeated frontend analysis(es)",
                    contract.target
                )),
                diagnostics: None,
                exit_code: None,
                reanalyses,
                elapsed_ms,
                controls: None,
                cleanup: None,
                tests: None,
                preflight_note: None,
            },
        );
        return;
    }
    match prep {
        #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "mir-clif"))]
        TargetPrep::IsolatedIsa { run, output_dir } => {
            let streams = super::supervisor::CapturedStreams {
                stdout: run.stdout,
                stderr: run.stderr,
                stdout_truncated: run.stdout_truncated,
                stderr_truncated: run.stderr_truncated,
                stdout_discarded_bytes: run.stdout_discarded_bytes,
                stderr_discarded_bytes: run.stderr_discarded_bytes,
            };
            let overflows = streams.overflow_reports(super::supervisor::StreamPolicy {
                max_stdout_bytes: run.max_stdout_bytes,
                max_stderr_bytes: run.max_stderr_bytes,
            });
            let (exit_code, signal, failure) = match run.outcome {
                super::isolation::RunOutcome::Exited { code } => (Some(code), None, None),
                super::isolation::RunOutcome::Signaled { signal } => (None, Some(signal), None),
                super::isolation::RunOutcome::TimedOut { limit } => (
                    None,
                    None,
                    Some(format!("timed out after {}ms", limit.as_millis())),
                ),
                super::isolation::RunOutcome::MemoryLimitExceeded {
                    limit_bytes,
                    observed_bytes,
                } => (
                    None,
                    None,
                    Some(format!(
                        "memory limit {limit_bytes} exceeded ({observed_bytes} bytes)"
                    )),
                ),
                super::isolation::RunOutcome::Unknown => {
                    (None, None, Some("unknown child outcome".to_owned()))
                }
            };
            let (status, refusal_class, reason) = match failure {
                Some(reason) => ("fail", None, Some(reason)),
                None => judge_run_against_contract(
                    contract,
                    exit_code,
                    signal,
                    &streams.stdout,
                    &streams.stderr,
                    output_dir.as_deref(),
                    &overflows,
                ),
            };
            reports.insert(
                contract.target.clone(),
                TargetReport {
                    target: contract.target.clone(),
                    status,
                    phase: "run",
                    refusal_class,
                    reason,
                    diagnostics: (!streams.stderr.is_empty())
                        .then(|| String::from_utf8_lossy(&streams.stderr).into_owned()),
                    exit_code,
                    reanalyses: 0,
                    // The measured preparation branch already includes the isolated run.
                    elapsed_ms,
                    controls: Some(run.controls),
                    cleanup: Some(run.cleanup),
                    tests: None,
                    preflight_note: None,
                },
            );
        }
        TargetPrep::Runnable {
            program,
            args,
            env,
            output_dir,
        } => {
            if let Some((status, reason, refusal_class)) =
                super::judge_reject_diagnostic_tokens(&contract.reject_tokens, true, "")
            {
                let mut report = TargetReport::failed(
                    &contract.target,
                    "build",
                    reason.clone().unwrap_or_default(),
                );
                report.status = status;
                report.refusal_class = refusal_class;
                report.reason = reason;
                report.diagnostics = None;
                report.elapsed_ms = elapsed_ms;
                reports.insert(contract.target.clone(), report);
                return;
            }
            let report_index = queued.len();
            let job = JobSpec::from_manifest(
                report_index,
                entry,
                contract,
                1,
                IsolatedCommandJob { program, args, env },
            );
            queued.push(QueuedRun {
                report_index,
                contract: contract.clone(),
                output_dir,
                job,
            });
        }
        TargetPrep::Completed {
            exit_code,
            signal,
            stdout,
            stderr,
            output_dir,
            overflow_reports,
            timed_out,
            elapsed_ms: run_ms,
        } => {
            let (status, refusal_class, reason) = if timed_out {
                (
                    "fail",
                    None,
                    Some(format!(
                        "timed out after {}ms",
                        contract.run_timeout.as_millis()
                    )),
                )
            } else {
                judge_run_against_contract(
                    contract,
                    exit_code,
                    signal,
                    &stdout,
                    &stderr,
                    output_dir.as_deref(),
                    &overflow_reports,
                )
            };
            reports.insert(
                contract.target.clone(),
                TargetReport {
                    target: contract.target.clone(),
                    status,
                    phase: "run",
                    refusal_class,
                    reason,
                    diagnostics: (!stderr.is_empty())
                        .then(|| String::from_utf8_lossy(&stderr).into_owned()),
                    exit_code,
                    reanalyses: 0,
                    elapsed_ms: elapsed_ms + run_ms,
                    controls: None,
                    cleanup: None,
                    tests: None,
                    preflight_note: None,
                },
            );
        }
        TargetPrep::Refused {
            phase,
            class,
            diagnostics,
        } => {
            let (status, refusal_class, reason, final_phase) =
                judge_diagnostics_against_contract(contract, &diagnostics, Some(class), phase);
            reports.insert(
                contract.target.clone(),
                TargetReport {
                    target: contract.target.clone(),
                    status,
                    phase: final_phase,
                    refusal_class,
                    reason,
                    diagnostics: Some(diagnostics),
                    exit_code: None,
                    reanalyses: 0,
                    elapsed_ms,
                    controls: None,
                    cleanup: None,
                    tests: None,
                    preflight_note: None,
                },
            );
        }
        TargetPrep::Failed { phase, diagnostics } => {
            let (status, refusal_class, reason, final_phase) =
                judge_diagnostics_against_contract(contract, &diagnostics, None, phase);
            reports.insert(
                contract.target.clone(),
                TargetReport {
                    target: contract.target.clone(),
                    status,
                    phase: final_phase,
                    refusal_class,
                    reason,
                    diagnostics: Some(diagnostics),
                    exit_code: None,
                    reanalyses: 0,
                    elapsed_ms,
                    controls: None,
                    cleanup: None,
                    tests: None,
                    preflight_note: None,
                },
            );
        }
    }
}

fn judge_terminal(
    contract: &TargetContract,
    terminal: TerminalResult,
    output_dir: Option<&Path>,
    controls: Option<ControlReport>,
    cleanup: Option<CleanupReport>,
    limits: &ResourceLimits,
    validated_no_entry: bool,
) -> TargetReport {
    let elapsed_ms = terminal.elapsed.as_secs_f64() * 1000.0;
    match terminal.status {
        TerminalStatus::Completed(outcome) => {
            let policy = super::supervisor::StreamPolicy {
                max_stdout_bytes: limits.max_stdout_bytes,
                max_stderr_bytes: limits.max_stderr_bytes,
            };
            let overflows = outcome.streams.overflow_reports(policy);
            if library_fallback(
                contract,
                validated_no_entry,
                outcome.exit_code,
                &outcome.streams.stdout,
                &outcome.streams.stderr,
                output_dir,
                &overflows,
            ) {
                let mut report = TargetReport::failed(&contract.target, "lower", String::new());
                report.status = "pass";
                report.reason = None;
                report.diagnostics =
                    Some(String::from_utf8_lossy(&outcome.streams.stderr).into_owned());
                report.exit_code = Some(outcome.exit_code);
                report.elapsed_ms = elapsed_ms;
                report.controls = controls;
                report.cleanup = cleanup;
                return report;
            }
            let (status, refusal_class, reason) = judge_run_against_contract(
                contract,
                Some(outcome.exit_code),
                None,
                &outcome.streams.stdout,
                &outcome.streams.stderr,
                output_dir,
                &overflows,
            );
            TargetReport {
                target: contract.target.clone(),
                status,
                phase: "run",
                refusal_class,
                reason,
                diagnostics: (!outcome.streams.stderr.is_empty())
                    .then(|| String::from_utf8_lossy(&outcome.streams.stderr).into_owned()),
                exit_code: Some(outcome.exit_code),
                reanalyses: 0,
                elapsed_ms,
                controls,
                cleanup,
                tests: None,
                preflight_note: None,
            }
        }
        TerminalStatus::Failed(failure) => TargetReport {
            target: contract.target.clone(),
            status: "fail",
            phase: "run",
            refusal_class: None,
            reason: Some(format!("{failure:?}")),
            diagnostics: Some(format!("{failure:?}")),
            exit_code: None,
            reanalyses: 0,
            elapsed_ms,
            controls,
            cleanup,
            tests: None,
            preflight_note: None,
        },
    }
}

#[cfg(test)]
#[path = "unified_contract_test.rs"]
mod contract_tests;
