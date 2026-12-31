use super::super::super::manifest;
use super::super::super::supervisor::{CapturedStreams, WorkerFailure, WorkerOutcome};
use super::*;
#[cfg(unix)]
use std::path::PathBuf;

fn fixture() -> CaseManifestSet {
    let root = tempfile::tempdir().expect("tempdir");
    let path = root.path().join("case.fab");
    std::fs::write(&path, "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n").expect("fixture");
    manifest::load_single_manifest(&path, &["clif-jit", "c"])
        .unwrap_or_else(|error| panic!("manifest: {}", error.message))
}

fn terminal(case: &ManifestCase, report: &CaseReport) -> TerminalResult {
    TerminalResult {
        report_index: case.index,
        case_id: case.id.clone(),
        target: "unified".into(),
        attempt: 1,
        worker_generation: 1,
        fingerprint: case.fingerprint.clone(),
        elapsed: std::time::Duration::ZERO,
        status: TerminalStatus::Completed(WorkerOutcome {
            exit_code: 0,
            streams: CapturedStreams {
                stdout: serde_json::to_vec(report).expect("encode"),
                ..CapturedStreams::default()
            },
        }),
    }
}

#[test]
fn report_validation_rejects_missing_wrong_identity_and_truncation() {
    let manifest = fixture();
    let case = &manifest.cases[0];
    let mut report = failed_case(case, &manifest.targets, "example");
    let tests = serde_json::json!({"passed": 2, "failed": 0});
    let target = report.targets.get_mut("clif-jit").expect("target");
    target.tests = Some(tests.clone());
    target.preflight_note = Some("unavailable: missing helper".to_owned());
    let decoded = decode_case(case, &manifest.targets, terminal(case, &report)).expect("report");
    assert_eq!(decoded.targets["clif-jit"].tests, Some(tests));
    assert_eq!(
        decoded.targets["clif-jit"].preflight_note.as_deref(),
        Some("unavailable: missing helper")
    );
    let mut missing = report.clone();
    missing.targets.remove("c");
    assert!(decode_case(case, &manifest.targets, terminal(case, &missing)).is_err());
    let mut mismatch = report.clone();
    mismatch.targets.get_mut("c").expect("target").target = "other".into();
    assert!(decode_case(case, &manifest.targets, terminal(case, &mismatch)).is_err());
    let mut truncated = terminal(case, &report);
    if let TerminalStatus::Completed(output) = &mut truncated.status {
        output.streams.stdout_truncated = true;
    }
    assert!(decode_case(case, &manifest.targets, truncated).is_err());
    let mut wrong = terminal(case, &report);
    wrong.fingerprint = None;
    assert!(decode_case(case, &manifest.targets, wrong).is_err());
    let mut failed = terminal(case, &report);
    failed.status = TerminalStatus::Failed(WorkerFailure::MalformedResponse {
        detail: "bad frame".into(),
    });
    assert!(decode_case(case, &manifest.targets, failed).is_err());
}

// The harness uses the real process backend and FWR1 transport, with only the worker's
// execution behavior substituted. fd 3 remains the protocol pipe while libtest uses stdout.
#[cfg(unix)]
#[test]
fn fake_unified_worker_entry() {
    if std::env::var_os("FABER_TEST_CASE_WORKER").is_none() {
        return;
    }
    use super::super::super::supervisor::{
        ControlRequest, ControlResponse, PROTOCOL_VERSION, encode_frame, read_frame,
    };
    use std::io::Write;
    use std::os::fd::FromRawFd;
    use std::os::unix::process::CommandExt;
    let mut input = std::io::stdin().lock();
    let mut output = unsafe { std::fs::File::from_raw_fd(3) };
    let mut shutdown_marker: Option<PathBuf> = None;
    let mut stubborn_shutdown = false;
    while let Some(message) =
        read_frame::<_, ControlRequest>(&mut input, DEFAULT_MAX_FRAME_BYTES).expect("frame")
    {
        let ControlRequest::Run {
            report_index,
            case_id,
            target,
            attempt,
            worker_generation,
            workspace_dir,
            payload,
            ..
        } = message
        else {
            if stubborn_shutdown {
                std::thread::sleep(std::time::Duration::from_secs(30));
            }
            if let Some(marker) = shutdown_marker {
                std::fs::write(marker, b"shutdown").expect("shutdown marker");
            }
            break;
        };
        let request: CaseRequest = serde_json::from_slice(&payload).expect("request");
        if case_id == "helper-config" {
            assert_eq!(
                request.static_preflight_helper.as_ref(),
                Some(&request.case.input.with_extension("helper"))
            );
        }
        if case_id == "stubborn-shutdown" {
            std::fs::write(&request.case.input, std::process::id().to_string())
                .expect("worker pid");
            stubborn_shutdown = true;
        }
        if case_id == "limits" {
            let artifact = request.case.input.with_extension("artifact");
            std::fs::File::create(&artifact)
                .expect("artifact")
                .set_len(5 * 1024 * 1024)
                .expect("compiler-sized artifact");
            let target_file = request.case.input.with_extension("target");
            let mut command = std::process::Command::new("/bin/sh");
            command
                .args([
                    "-c",
                    "dd if=/dev/zero bs=65536 count=80 of=\"$1\"",
                    "target",
                ])
                .arg(&target_file)
                .stderr(std::process::Stdio::null());
            let mut controls = super::super::super::isolation::ControlReport::default();
            let (mut child, failures) = super::super::super::isolation::spawn_with_controls(
                &mut command,
                &request.limits,
                &mut controls,
            )
            .expect("target spawn");
            assert!(failures.is_empty());
            assert!(!child.wait().expect("target wait").success());
            assert!(
                std::fs::metadata(target_file).expect("target file").len()
                    <= request.limits.max_file_bytes.expect("target limit")
            );
            shutdown_marker = Some(request.case.input.with_extension("shutdown"));
        }
        if case_id == "last-hang" {
            std::thread::sleep(std::time::Duration::from_secs(30));
        }
        let report = if case_id == "slow-phases" {
            let workspace = workspace_dir.expect("case workspace");
            let config = UnifiedConfig::new(1, workspace.clone());
            let hooks = super::super::unified_test::MockBackends::new(workspace.join("scripts"))
                .with_phase_delay(std::time::Duration::from_millis(1800));
            super::super::run_single_case(&request.case, &request.targets, &config, &hooks, None)
        } else {
            match report_index {
                0 => std::thread::sleep(std::time::Duration::from_millis(200)),
                1 => std::process::exit(9),
                2 => {
                    let mut cmd = std::process::Command::new("/bin/sh");
                    cmd.args(["-c", "exec sleep 30"]).process_group(0);
                    let child = cmd.spawn().expect("nested target");
                    std::fs::write(&request.case.input, child.id().to_string())
                        .expect("pid marker");
                    std::thread::sleep(std::time::Duration::from_secs(30));
                }
                _ => {}
            }
            let mut report = failed_case(&request.case, &request.targets, "fixture");
            for row in report.targets.values_mut() {
                row.status = "pass";
                row.reason = None;
                if case_id == "helper-config" {
                    row.preflight_note = Some("unavailable: missing helper".to_owned());
                }
            }
            report
        };
        let truncated = case_id == "truncated";
        let response = ControlResponse::Completed {
            protocol_version: PROTOCOL_VERSION,
            report_index,
            case_id,
            target,
            attempt,
            worker_generation,
            exit_code: 0,
            stdout: serde_json::to_vec(&report).expect("report"),
            stderr: Vec::new(),
            stdout_truncated: truncated,
            stderr_truncated: false,
            released: true,
        };
        output
            .write_all(&encode_frame(&response, DEFAULT_MAX_FRAME_BYTES).expect("encode"))
            .expect("write");
        output.flush().expect("flush");
    }
}

#[cfg(unix)]
#[test]
fn scheduler_orders_replaces_and_cleans_nested_target() {
    let mut manifest = fixture();
    let original = manifest.cases[0].clone();
    let temp = tempfile::tempdir().expect("workspace");
    manifest.cases = (0..4)
        .map(|index| {
            let mut case = original.clone();
            case.index = index;
            case.id = format!("case-{index}");
            case.input = temp.path().join(format!("marker-{index}"));
            case
        })
        .collect();
    let mut config = UnifiedConfig::new(4, temp.path().join("work"));
    config.max_workers = 2;
    let exe = std::env::current_exe().expect("test executable");
    let args = vec!["-c".into(), "exec 3>&1; exec 1>/dev/null; FABER_TEST_CASE_WORKER=1 exec \"$1\" --nocapture fake_unified_worker_entry".into(), "worker".into(), exe.to_string_lossy().into_owned()];
    let mut reports = Vec::new();
    let (stats, error) = run_with_worker(
        &manifest,
        &config,
        &mut |report| reports.push(report),
        "/bin/sh".into(),
        args,
        Some(std::time::Duration::from_secs(2)),
    );
    let stats = stats.expect("supervisor stats");
    assert!(error.is_some());
    assert_eq!(
        reports
            .iter()
            .map(|report| report.index)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert!(stats.peak_active <= 2 && stats.peak_active > 1);
    assert!(stats.peak_in_window <= 8);
    assert!(stats.workers_replaced >= 2 && stats.timeouts >= 1 && stats.traps >= 1);
    assert!(stats.worker_losses >= 2);
    assert_eq!(reports[0].targets.len(), 2);
    assert!(reports[1].targets.values().all(|row| row.status == "fail"));
    assert!(reports[2].targets.values().all(|row| row.status == "fail"));
    assert!(reports[3].targets.values().all(|row| row.status == "pass"));
    let pid: i32 = std::fs::read_to_string(&manifest.cases[2].input)
        .expect("child marker")
        .parse()
        .expect("pid");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let status = std::process::Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .expect("ps");
        let state = String::from_utf8_lossy(&status.stdout);
        if !status.status.success() || state.trim().starts_with('Z') {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "nested target still running: {state}"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(unix)]
#[test]
fn scheduler_counts_final_crash_and_timeout() {
    for last_id in ["last-crash", "last-hang"] {
        let mut manifest = fixture();
        let original = manifest.cases[0].clone();
        let temp = tempfile::tempdir().expect("workspace");
        manifest.cases = (0..2)
            .map(|index| {
                let mut case = original.clone();
                case.index = index;
                case.id = if index == 1 {
                    last_id.to_owned()
                } else {
                    "first".to_owned()
                };
                case
            })
            .collect();
        let mut config = UnifiedConfig::new(2, temp.path().join("work"));
        config.max_workers = 1;
        let exe = std::env::current_exe().expect("test executable");
        let args = vec!["-c".into(), "exec 3>&1; exec 1>/dev/null; FABER_TEST_CASE_WORKER=1 exec \"$1\" --nocapture fake_unified_worker_entry".into(), "worker".into(), exe.to_string_lossy().into_owned()];
        let mut reports = Vec::new();
        let (stats, error) = run_with_worker(
            &manifest,
            &config,
            &mut |report| reports.push(report),
            "/bin/sh".into(),
            args,
            Some(std::time::Duration::from_secs(2)),
        );
        let stats = stats.expect("supervisor stats");
        assert!(error.is_some());
        assert_eq!(reports.len(), 2);
        assert!(reports[1].targets.values().all(|row| row.status == "fail"));
        assert!(stats.worker_losses >= 1);
        if last_id == "last-hang" {
            assert_eq!(stats.timeouts, 1);
        } else {
            assert_eq!(stats.traps, 1);
        }
    }
}

#[cfg(unix)]
#[test]
fn resident_artifacts_and_per_target_file_limit_and_graceful_shutdown() {
    let mut manifest = fixture();
    let temp = tempfile::tempdir().expect("workspace");
    manifest.cases[0].id = "limits".to_owned();
    manifest.cases[0].input = temp.path().join("case");
    let mut config = UnifiedConfig::new(1, temp.path().join("work"));
    config.limits.max_file_bytes = Some(1024 * 1024);
    config.limits.max_cpu_secs = Some(1);
    let resident = resident_limits(&config.limits);
    assert_eq!(resident.max_file_bytes, None);
    assert_eq!(resident.max_cpu_secs, None);
    let exe = std::env::current_exe().expect("test executable");
    let args = vec!["-c".into(), "exec 3>&1; exec 1>/dev/null; FABER_TEST_CASE_WORKER=1 exec \"$1\" --nocapture fake_unified_worker_entry".into(), "worker".into(), exe.to_string_lossy().into_owned()];
    let mut reports = Vec::new();
    let (stats, error) = run_with_worker(
        &manifest,
        &config,
        &mut |report| reports.push(report),
        "/bin/sh".into(),
        args,
        Some(std::time::Duration::from_secs(5)),
    );
    let stats = stats.expect("supervisor stats");
    assert!(error.is_none());
    assert_eq!(stats.worker_losses, 0);
    assert!(reports[0].targets.values().all(|row| row.status == "pass"));
    assert_eq!(
        std::fs::metadata(manifest.cases[0].input.with_extension("artifact"))
            .expect("artifact")
            .len(),
        5 * 1024 * 1024
    );
    assert_eq!(
        std::fs::read(manifest.cases[0].input.with_extension("shutdown"))
            .expect("graceful shutdown"),
        b"shutdown"
    );
}

#[cfg(unix)]
#[test]
fn unresponsive_shutdown_is_bounded_and_reaps_worker() {
    let mut manifest = fixture();
    let temp = tempfile::tempdir().expect("workspace");
    manifest.cases[0].id = "stubborn-shutdown".to_owned();
    manifest.cases[0].input = temp.path().join("worker-pid");
    let config = UnifiedConfig::new(1, temp.path().join("work"));
    let exe = std::env::current_exe().expect("test executable");
    let args = vec!["-c".into(), "exec 3>&1; exec 1>/dev/null; FABER_TEST_CASE_WORKER=1 exec \"$1\" --nocapture fake_unified_worker_entry".into(), "worker".into(), exe.to_string_lossy().into_owned()];
    let start = std::time::Instant::now();
    let mut reports = Vec::new();
    let (stats, error) = run_with_worker(
        &manifest,
        &config,
        &mut |report| reports.push(report),
        "/bin/sh".into(),
        args,
        Some(std::time::Duration::from_secs(5)),
    );
    assert!(stats.is_some());
    assert!(error.is_none());
    assert!(start.elapsed() < std::time::Duration::from_secs(5));
    assert!(reports[0].targets.values().all(|row| row.status == "pass"));
    let pid: i32 = std::fs::read_to_string(&manifest.cases[0].input)
        .expect("pid")
        .parse()
        .expect("valid pid");
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1, "worker must be reaped");
}

#[test]
fn summary_distinguishes_missing_and_partial_scheduler_metrics() {
    let missing = super::super::scheduler_summary(None, Some("worker executable unavailable"));
    assert!(missing["worker_loss"].is_null());
    assert!(missing["peak_active"].is_null());
    assert!(missing["worker_loss_observed"].is_null());
    assert_eq!(missing["scheduling_error"], "worker executable unavailable");

    let stats = super::super::super::supervisor::SupervisorStats {
        worker_losses: 0,
        peak_active: 2,
        ..Default::default()
    };
    let partial = super::super::scheduler_summary(Some(&stats), Some("truncated worker report"));
    assert!(partial["worker_loss"].is_null());
    assert!(partial["peak_active"].is_null());
    assert_eq!(partial["worker_loss_observed"], 0);
    assert_eq!(partial["peak_active_observed"], 2);
    assert_eq!(partial["scheduling_error"], "truncated worker report");

    let complete = super::super::scheduler_summary(Some(&stats), None);
    assert_eq!(complete["worker_loss"], 0);
    assert_eq!(complete["peak_active"], 2);
    assert!(complete["scheduling_error"].is_null());
}

#[cfg(unix)]
#[test]
fn failed_worker_startup_exposes_error_without_claiming_zero_loss() {
    let manifest = fixture();
    let temp = tempfile::tempdir().expect("workspace");
    let config = UnifiedConfig::new(1, temp.path().join("work"));
    let mut reports = Vec::new();
    let (stats, error) = run_with_worker(
        &manifest,
        &config,
        &mut |case| reports.push(case),
        temp.path().join("missing-worker"),
        Vec::new(),
        Some(std::time::Duration::from_secs(1)),
    );
    let summary = super::super::scheduler_summary(stats.as_ref(), error.as_deref());
    assert!(error.is_some());
    assert!(summary["worker_loss"].is_null());
    assert!(summary["peak_active"].is_null());
    assert!(summary["scheduling_error"].is_string());
    assert!(reports[0].targets.values().all(|row| row.status == "fail"));
}

#[cfg(unix)]
#[test]
fn truncated_worker_report_marks_metrics_incomplete() {
    let mut manifest = fixture();
    manifest.cases[0].id = "truncated".to_owned();
    let temp = tempfile::tempdir().expect("workspace");
    let config = UnifiedConfig::new(1, temp.path().join("work"));
    let exe = std::env::current_exe().expect("test executable");
    let args = vec!["-c".into(), "exec 3>&1; exec 1>/dev/null; FABER_TEST_CASE_WORKER=1 exec \"$1\" --nocapture fake_unified_worker_entry".into(), "worker".into(), exe.to_string_lossy().into_owned()];
    let mut reports = Vec::new();
    let (stats, error) = run_with_worker(
        &manifest,
        &config,
        &mut |case| reports.push(case),
        "/bin/sh".into(),
        args,
        Some(std::time::Duration::from_secs(5)),
    );
    let summary = super::super::scheduler_summary(stats.as_ref(), error.as_deref());
    assert!(
        error
            .as_deref()
            .is_some_and(|error| error.contains("truncated"))
    );
    assert!(summary["worker_loss"].is_null());
    assert!(summary["peak_active"].is_null());
    assert!(summary["worker_loss_observed"].is_number());
    assert!(reports[0].targets.values().all(|row| row.status == "fail"));
}

#[cfg(unix)]
#[test]
fn unavailable_sessions_use_serial_target_backend() {
    let root = tempfile::tempdir().expect("workspace");
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let input = repo.join("corpus/reference/concept/keyword-as-ident/print-warning.fab");
    let mut manifest = manifest::load_single_manifest(&input, &["c"])
        .unwrap_or_else(|error| panic!("manifest: {}", error.message));
    let mut second = manifest.cases[0].clone();
    second.index = 1;
    second.id.push_str("-second");
    manifest.cases.push(second);
    let mut config = UnifiedConfig::new(1, root.path().join("work"));
    config.max_workers = 8;
    config.static_preflight_helper = Some(root.path().join("missing-helper"));
    let hooks = super::super::unified_test::MockBackends::new(root.path().join("scripts"));
    let mut reports = Vec::new();
    let mut bytes = Vec::new();
    let mut output = super::super::CaseOutput::new(&mut bytes, &manifest.targets);
    let (stats, error) = run_ordered_with_support(
        &manifest,
        &config,
        &mut |case| {
            output.record(&case);
            reports.push(case);
        },
        false,
        &hooks,
    );
    assert!(output.error.is_none());
    assert_eq!(output.summary.cases, 2);
    drop(output);
    assert_eq!(bytes.iter().filter(|byte| **byte == b'\n').count(), 2);
    assert!(stats.is_none());
    assert!(error.is_none());
    assert_eq!(reports.len(), 2);
    assert!(
        reports
            .iter()
            .all(|report| report.targets["c"].status == "pass")
    );
    let seen = hooks.preflight_addresses();
    assert_eq!(seen.len(), 2);
    assert_eq!(
        seen[0], seen[1],
        "fallback must reuse its checker across cases"
    );
    let summary = super::super::scheduler_summary(stats.as_ref(), error.as_deref());
    assert!(summary["worker_loss"].is_null());
    assert!(summary["peak_active"].is_null());
}

#[test]
fn deadline_includes_cache_retry_and_test_dispatch() {
    let manifest = fixture();
    let mut case = manifest.cases[0].clone();
    let contract = case.targets.get_mut("c").expect("c contract");
    contract.setup_timeout = std::time::Duration::from_secs(7);
    contract.run_timeout = std::time::Duration::from_secs(3);
    contract.run_tests = true;
    assert_eq!(
        case_timeout(
            &case,
            &["c".into()],
            std::time::Duration::from_secs(1),
            false
        ),
        std::time::Duration::from_secs(42)
    );
    assert_eq!(
        case_timeout(&case, &["c".into()], std::time::Duration::MAX, false),
        std::time::Duration::MAX
    );
    assert_eq!(
        case_timeout(
            &case,
            &["c".into()],
            std::time::Duration::from_secs(1),
            true
        ),
        std::time::Duration::from_secs(69)
    );
}

#[cfg(unix)]
#[test]
fn worker_request_and_report_keep_preflight_fallback_note() {
    let mut manifest = fixture();
    let temp = tempfile::tempdir().expect("workspace");
    manifest.cases[0].id = "helper-config".to_owned();
    manifest.cases[0].input = temp.path().join("case");
    let mut config = UnifiedConfig::new(1, temp.path().join("work"));
    config.static_preflight_helper = Some(manifest.cases[0].input.with_extension("helper"));
    let exe = std::env::current_exe().expect("test executable");
    let args = vec!["-c".into(), "exec 3>&1; exec 1>/dev/null; FABER_TEST_CASE_WORKER=1 exec \"$1\" --nocapture fake_unified_worker_entry".into(), "worker".into(), exe.to_string_lossy().into_owned()];
    let mut reports = Vec::new();
    let (stats, error) = run_with_worker(
        &manifest,
        &config,
        &mut |case| reports.push(case),
        "/bin/sh".into(),
        args,
        Some(std::time::Duration::from_secs(5)),
    );
    assert!(stats.is_some());
    assert!(error.is_none());
    assert!(reports[0].targets.values().all(|row| row.status == "pass"
        && row.preflight_note.as_deref() == Some("unavailable: missing helper")));
}

#[cfg(unix)]
#[test]
fn sequential_emission_and_build_fit_the_case_deadline() {
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let input = repo.join("corpus/reference/concept/keyword-as-ident/print-warning.fab");
    let mut manifest = manifest::load_single_manifest(&input, &["go"])
        .unwrap_or_else(|error| panic!("manifest: {}", error.message));
    let contract = manifest.cases[0]
        .targets
        .get_mut("go")
        .expect("go contract");
    contract.setup_timeout = std::time::Duration::from_secs(3);
    contract.run_timeout = std::time::Duration::from_millis(500);
    contract.run_tests = false;
    manifest.cases[0].id = "slow-phases".into();
    let temp = tempfile::tempdir().expect("workspace");
    let mut config = UnifiedConfig::new(1, temp.path().join("work"));
    config.limits.wall_timeout = std::time::Duration::from_millis(10);
    let exe = std::env::current_exe().expect("test executable");
    let args = vec!["-c".into(), "exec 3>&1; exec 1>/dev/null; FABER_TEST_CASE_WORKER=1 exec \"$1\" --nocapture fake_unified_worker_entry".into(), "worker".into(), exe.to_string_lossy().into_owned()];
    let mut reports = Vec::new();
    let (stats, error) = run_with_worker(
        &manifest,
        &config,
        &mut |case| reports.push(case),
        "/bin/sh".into(),
        args,
        None,
    );
    assert!(error.is_none(), "{error:?}");
    assert_eq!(stats.expect("stats").timeouts, 0);
    assert_eq!(reports[0].targets["go"].status, "pass");
}

#[test]
fn unavailable_sessions_run_check_only_case_without_spawning_worker() {
    let root = tempfile::tempdir().expect("workspace");
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let input = repo.join("corpus/reference/concept/generics/prae.fab");
    let manifest = manifest::load_single_manifest(&input, &["clif-jit"])
        .unwrap_or_else(|error| panic!("manifest: {}", error.message));
    let config = UnifiedConfig::new(1, root.path().join("work"));
    let mut reports = Vec::new();
    let (stats, error) = run_ordered_with_support(
        &manifest,
        &config,
        &mut |case| reports.push(case),
        false,
        &ProductionBackends,
    );
    assert!(stats.is_none());
    assert!(error.is_none());
    assert_eq!(reports[0].targets["clif-jit"].status, "pass");
    assert_eq!(reports[0].targets["clif-jit"].phase, "lower");
}

// A separate worker fixture makes the completion order and the first flush observable
// without relying on timing or on a compiler binary.
#[cfg(unix)]
#[test]
fn streaming_worker_entry() {
    use super::super::super::supervisor::{
        ControlRequest, ControlResponse, PROTOCOL_VERSION, encode_frame, read_frame,
    };
    use std::io::{Read, Write};
    use std::os::fd::FromRawFd;
    use std::os::unix::net::UnixStream;
    let Some(socket) = std::env::var_os("FABER_TEST_STREAM_SOCKET") else {
        return;
    };
    let mut input = std::io::stdin().lock();
    let mut output = unsafe { std::fs::File::from_raw_fd(3) };
    while let Some(ControlRequest::Run {
        report_index,
        case_id,
        target,
        attempt,
        worker_generation,
        payload,
        ..
    }) =
        read_frame::<_, ControlRequest>(&mut input, DEFAULT_MAX_FRAME_BYTES).expect("request")
    {
        let request: CaseRequest = serde_json::from_slice(&payload).expect("decode");
        let mut gate = UnixStream::connect(&socket).expect("gate");
        gate.write_all(&[report_index as u8]).expect("identify");
        let mut release = [0];
        gate.read_exact(&mut release).expect("release");
        let mut report = failed_case(&request.case, &request.targets, "fixture");
        if report_index != 1 {
            for row in report.targets.values_mut() {
                row.status = "pass";
                row.reason = None;
            }
        }
        let response = ControlResponse::Completed {
            protocol_version: PROTOCOL_VERSION,
            report_index,
            case_id,
            target,
            attempt,
            worker_generation,
            exit_code: 0,
            stdout: serde_json::to_vec(&report).expect("encode"),
            stderr: Vec::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            released: true,
        };
        output
            .write_all(&encode_frame(&response, DEFAULT_MAX_FRAME_BYTES).expect("frame"))
            .expect("write");
        output.flush().expect("flush");
        if report_index == 1 {
            UnixStream::connect(&socket)
                .expect("completed")
                .write_all(&[3])
                .expect("notify");
        }
    }
}

#[cfg(unix)]
#[test]
fn streams_ordered_prefix_before_last_worker_finishes() {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;
    let mut manifest = fixture();
    let original = manifest.cases[0].clone();
    let temp = tempfile::tempdir().expect("workspace");
    manifest.cases = (0..3)
        .map(|index| {
            let mut case = original.clone();
            case.index = index;
            case.id = format!("case-{index}");
            case
        })
        .collect();
    let listener = UnixListener::bind(temp.path().join("gate.sock")).expect("listen");
    let (flushed_tx, flushed_rx) = std::sync::mpsc::channel();
    let controller = std::thread::spawn(move || {
        let mut gates = std::collections::BTreeMap::new();
        while gates.len() < 2 {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut id = [0];
            stream.read_exact(&mut id).expect("id");
            gates.insert(id[0], stream);
        }
        gates
            .get_mut(&1)
            .expect("worker 1")
            .write_all(&[1])
            .expect("release 1");
        let (mut done, _) = listener.accept().expect("completion");
        let mut id = [0];
        done.read_exact(&mut id).expect("completion id");
        assert_eq!(id[0], 3);
        let (mut last, _) = listener.accept().expect("last worker");
        last.read_exact(&mut id).expect("last id");
        assert_eq!(id[0], 2);
        gates
            .get_mut(&0)
            .expect("worker 0")
            .write_all(&[1])
            .expect("release 0");
        flushed_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("first case flushed before releasing last");
        last.write_all(&[1]).expect("release last");
    });
    let mut config = UnifiedConfig::new(3, temp.path().join("work"));
    config.max_workers = 2;
    let exe = std::env::current_exe().expect("test executable");
    let args = vec!["-c".into(), "exec 3>&1; exec 1>/dev/null; FABER_TEST_STREAM_SOCKET=\"$2\" exec \"$1\" --nocapture streaming_worker_entry".into(), "worker".into(), exe.to_string_lossy().into_owned(), temp.path().join("gate.sock").to_string_lossy().into_owned()];
    let mut bytes = Vec::new();
    let mut output = super::super::CaseOutput::new(&mut bytes, &manifest.targets);
    let mut reports = Vec::new();
    let (stats, scheduling_error) = run_with_worker(
        &manifest,
        &config,
        &mut |report| {
            output.record(&report);
            if report.index == 0 {
                flushed_tx.send(()).expect("signal flush");
            }
            reports.push(report);
        },
        "/bin/sh".into(),
        args,
        Some(std::time::Duration::from_secs(10)),
    );
    assert!(output.error.is_none());
    let streamed_summary = output.summary.clone();
    let exit = super::super::exit_code_for_summary(&output.summary);
    drop(output);
    controller.join().expect("controller");
    assert_eq!(
        reports.iter().map(|r| r.index).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    let buffered = super::super::summarize_cases(reports.clone(), stats, scheduling_error);
    assert_eq!(
        super::super::summary_json(
            &streamed_summary,
            &manifest.targets,
            buffered.scheduler.as_ref(),
            buffered.scheduling_error.as_deref(),
            false
        ),
        super::super::summary_json(
            &buffered.summary,
            &manifest.targets,
            buffered.scheduler.as_ref(),
            buffered.scheduling_error.as_deref(),
            false
        )
    );
    assert_eq!(exit, super::super::exit_code_for_summary(&buffered.summary));
    assert_ne!(exit, 0);
    let mut expected = Vec::new();
    for report in &buffered.cases {
        super::super::write_case(&mut expected, report, &manifest.targets).expect("write buffered");
    }
    assert_eq!(bytes, expected);
}

#[test]
fn streaming_reducer_matches_buffered_success_and_failure_and_stops_writing_on_error() {
    struct Broken;
    impl std::io::Write for Broken {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let manifest = fixture();
    for fail in [false, true] {
        let mut report = failed_case(&manifest.cases[0], &manifest.targets, "fixture");
        if !fail {
            for row in report.targets.values_mut() {
                row.status = "pass";
            }
        }
        let buffered = super::super::summarize_cases(vec![report.clone()], None, None);
        let mut bytes = Vec::new();
        let mut streamed = super::super::CaseOutput::new(&mut bytes, &manifest.targets);
        streamed.record(&report);
        assert_eq!(
            super::super::summary_json(&streamed.summary, &manifest.targets, None, None, false),
            super::super::summary_json(&buffered.summary, &manifest.targets, None, None, false)
        );
        assert_eq!(
            super::super::exit_code_for_summary(&streamed.summary),
            if fail {
                faber_cli_core::exit_status::FAILURE
            } else {
                0
            }
        );
        let mut broken = Broken;
        let mut output = super::super::CaseOutput::new(&mut broken, &manifest.targets);
        output.record(&report);
        output.record(&report);
        assert_eq!(
            output.error.as_ref().map(std::io::Error::kind),
            Some(std::io::ErrorKind::BrokenPipe)
        );
        assert_eq!(output.summary.cases, 2);
    }
}
