//! Whole-case scheduling over isolated resident worker processes.

use super::super::supervisor::{
    DEFAULT_MAX_FRAME_BYTES, JobSpec, ProcessWorkerBackend, ProcessWorkerConfig,
    ResidentSupervisor, StreamPolicy, SupervisorConfig, TerminalResult, TerminalStatus,
    WorkerIsolationConfig,
};
use super::super::unified_targets::{BackendHooks, ProductionBackends};
use super::super::unified_worker::CaseRequest;
use super::{
    CaseManifestSet, CaseReport, ManifestCase, TargetReport, UnifiedConfig, UnifiedRunReport,
    summarize_cases,
};
use std::collections::BTreeSet;

// JSON represents each report byte as a decimal integer in the control frame. Keep the
// report cap below the frame cap even in the worst case of four encoded bytes per byte.
const REPORT_CAP: usize = (DEFAULT_MAX_FRAME_BYTES - 65536) / 4;

pub(super) fn run_manifest(manifest: &CaseManifestSet, config: &UnifiedConfig) -> UnifiedRunReport {
    let mut cases = Vec::with_capacity(manifest.cases.len());
    let (stats, error) = run_ordered(manifest, config, &mut |case| cases.push(case));
    summarize_cases(cases, stats, error)
}

// The callback is deliberately ordered; the JSONL streaming follow-up can consume it directly.
fn run_ordered<F: FnMut(CaseReport)>(
    manifest: &CaseManifestSet,
    config: &UnifiedConfig,
    on_case: &mut F,
) -> (
    Option<super::super::supervisor::SupervisorStats>,
    Option<String>,
) {
    run_ordered_with_support(
        manifest,
        config,
        on_case,
        super::super::supervisor::isolated_sessions_available(),
        &ProductionBackends,
    )
}

fn run_ordered_with_support<H: BackendHooks, F: FnMut(CaseReport)>(
    manifest: &CaseManifestSet,
    config: &UnifiedConfig,
    on_case: &mut F,
    sessions_available: bool,
    hooks: &H,
) -> (
    Option<super::super::supervisor::SupervisorStats>,
    Option<String>,
) {
    if !sessions_available {
        eprintln!("unified corpus: session cleanup unavailable; using serial case execution");
        return run_serial(manifest, config, on_case, hooks);
    }
    let program = match std::env::current_exe() {
        Ok(program) => program,
        Err(error) => {
            for case in &manifest.cases {
                on_case(failed_case(
                    case,
                    &manifest.targets,
                    &format!("worker executable: {error}"),
                ));
            }
            return (None, Some(format!("worker executable: {error}")));
        }
    };
    run_with_worker(
        manifest,
        config,
        on_case,
        program,
        vec!["--internal-corpus-worker".to_owned()],
        None,
    )
}

fn run_serial<H: BackendHooks, F: FnMut(CaseReport)>(
    manifest: &CaseManifestSet,
    config: &UnifiedConfig,
    on_case: &mut F,
    hooks: &H,
) -> (
    Option<super::super::supervisor::SupervisorStats>,
    Option<String>,
) {
    let mut serial_config = config.clone();
    serial_config.max_workers = 1;
    let mut preflight = config
        .static_preflight_helper
        .as_deref()
        .map(super::super::static_preflight::Preflight::new);
    for case in &manifest.cases {
        on_case(super::run_single_case(
            case,
            &manifest.targets,
            &serial_config,
            hooks,
            preflight.as_mut(),
        ));
    }
    (None, None)
}

fn case_timeout(
    case: &ManifestCase,
    targets: &[String],
    base: std::time::Duration,
    preflight_enabled: bool,
) -> std::time::Duration {
    targets
        .iter()
        .filter_map(|target| case.target(target))
        .fold(base, |total, contract| {
            // C may run emitter, compiler version probe, PCH creation, compile and PCH retry;
            // Go may emit and build; ISA may invoke an emitter. Tests run after the program.
            let setup_phases = match contract.target.as_str() {
                "c" => 5,
                "go" => 2,
                "isa" => 1,
                _ => 0,
            };
            let preflight_budget = if preflight_enabled {
                let probes = match contract.target.as_str() {
                    "c" => 3,
                    "go" => 2,
                    _ => 0,
                };
                if probes == 0 {
                    std::time::Duration::ZERO
                } else {
                    // Identity and each tool probe have a five-second cap; checker requests
                    // have their own cap, followed by the already-budgeted ordinary build.
                    std::time::Duration::from_secs(5)
                        .saturating_mul(probes + 1)
                        .saturating_add(
                            contract
                                .setup_timeout
                                .min(std::time::Duration::from_secs(50)),
                        )
                }
            } else {
                std::time::Duration::ZERO
            };
            total
                .saturating_add(contract.setup_timeout.saturating_mul(setup_phases))
                .saturating_add(preflight_budget)
                .saturating_add(contract.run_timeout)
                .saturating_add(if contract.run_tests {
                    contract.run_timeout
                } else {
                    std::time::Duration::ZERO
                })
        })
}

fn run_with_worker<F: FnMut(CaseReport)>(
    manifest: &CaseManifestSet,
    config: &UnifiedConfig,
    on_case: &mut F,
    program: std::path::PathBuf,
    args: Vec<String>,
    timeout_override: Option<std::time::Duration>,
) -> (
    Option<super::super::supervisor::SupervisorStats>,
    Option<String>,
) {
    let encoding_errors = std::cell::RefCell::new(std::collections::BTreeMap::new());
    let jobs = manifest.cases.iter().map(|case| {
        let request = CaseRequest::new(case.clone(), manifest.targets.clone(), config);
        let payload = serde_json::to_vec(&request).unwrap_or_else(|error| {
            encoding_errors
                .borrow_mut()
                .insert(case.index, error.to_string());
            Vec::new()
        });
        let timeout = case_timeout(
            case,
            &manifest.targets,
            config.limits.wall_timeout,
            config.static_preflight_helper.is_some(),
        );
        JobSpec {
            report_index: case.index,
            case_id: case.id.clone(),
            target: "unified".to_owned(),
            attempt: 1,
            fingerprint: case.fingerprint.clone(),
            timeout: timeout_override.unwrap_or(timeout),
            workspace_dir: None,
            payload,
        }
    });
    let mut settings =
        SupervisorConfig::isolated(config.max_workers.max(1).min(manifest.cases.len().max(1)));
    settings.streams = StreamPolicy {
        max_stdout_bytes: REPORT_CAP,
        max_stderr_bytes: config.limits.max_stderr_bytes,
    };
    let backend = ProcessWorkerBackend::new(ProcessWorkerConfig {
        program,
        args,
        max_frame_bytes: settings.max_frame_bytes,
        streams: settings.streams,
    })
    .with_isolation(WorkerIsolationConfig {
        workspace_root: config.workspace_root.clone(),
        limits: resident_limits(&config.limits),
    })
    .with_isolated_session();
    let mut supervisor =
        ResidentSupervisor::new(settings, backend).expect("valid unified worker configuration");
    let mut emitted = 0;
    let mut scheduling_error = None;
    let result = supervisor.run(jobs, &mut |terminal| {
        let case = &manifest.cases[emitted];
        let report = encoding_errors
            .borrow_mut()
            .remove(&case.index)
            .map_or_else(
                || decode_case(case, &manifest.targets, terminal),
                |error| Err(format!("worker request encoding: {error}")),
            )
            .unwrap_or_else(|error| {
                if scheduling_error.is_none() {
                    scheduling_error = Some(format!("case {}: {error}", case.id));
                }
                failed_case(case, &manifest.targets, &error)
            });
        emitted += 1;
        on_case(report);
    });
    match result {
        Ok(stats) => (Some(stats), scheduling_error),
        Err(error) => {
            for case in &manifest.cases[emitted..] {
                on_case(failed_case(
                    case,
                    &manifest.targets,
                    &format!("worker supervisor: {error}"),
                ));
            }
            let detail = format!("worker supervisor: {error}");
            let error =
                scheduling_error.map_or(detail.clone(), |prior| format!("{prior}; {detail}"));
            (Some(supervisor.stats().clone()), Some(error))
        }
    }
}

// Per-job hard rlimits cannot be raised again by descendants and CPU limits accumulate over
// the resident's lifetime. The request carries the original limits for each target instead.
fn resident_limits(
    limits: &super::super::isolation::ResourceLimits,
) -> super::super::isolation::ResourceLimits {
    let mut resident = limits.clone();
    resident.max_file_bytes = None;
    resident.max_cpu_secs = None;
    resident.max_open_files = None;
    resident.max_address_space_bytes = None;
    resident.max_data_bytes = None;
    resident.max_rss_bytes = None;
    resident
}

fn decode_case(
    case: &ManifestCase,
    targets: &[String],
    terminal: TerminalResult,
) -> Result<CaseReport, String> {
    if terminal.report_index != case.index
        || terminal.case_id != case.id
        || terminal.target != "unified"
        || terminal.fingerprint != case.fingerprint
        || terminal.attempt != 1
    {
        return Err("worker terminal identity mismatch".to_owned());
    }
    let output = match terminal.status {
        TerminalStatus::Completed(output) => output,
        TerminalStatus::Failed(error) => return Err(format!("worker failure: {error:?}")),
    };
    if output.exit_code != 0
        || output.streams.stdout_truncated
        || output.streams.stderr_truncated
        || output.streams.stdout.len() > REPORT_CAP
    {
        return Err("worker report failed or was truncated".to_owned());
    }
    let report: CaseReport = serde_json::from_slice(&output.streams.stdout)
        .map_err(|error| format!("invalid worker report: {error}"))?;
    let expected: BTreeSet<_> = targets.iter().collect();
    let actual: BTreeSet<_> = report.targets.keys().collect();
    if report.index != case.index
        || report.case_id != case.id
        || report.fingerprint != case.fingerprint
        || expected.len() != targets.len()
        || expected != actual
        || report.targets.iter().any(|(key, row)| key != &row.target)
    {
        return Err("worker report identity or targets mismatch".to_owned());
    }
    Ok(report)
}

fn failed_case(case: &ManifestCase, targets: &[String], error: &str) -> CaseReport {
    let targets = targets
        .iter()
        .map(|target| {
            (
                target.clone(),
                TargetReport::failed(target, "setup", error.to_owned()),
            )
        })
        .collect();
    CaseReport {
        index: case.index,
        case_id: case.id.clone(),
        fingerprint: case.fingerprint.clone(),
        frontend_analyses: 0,
        library_interfaces_analyzed: 0,
        shared_mir_lowerings: 0,
        dispatched_reanalyses: 0,
        cache: None,
        targets,
        prep_ms: 0.0,
        total_ms: 0.0,
    }
}

#[cfg(test)]
#[path = "unified_scheduler_test.rs"]
mod tests;
