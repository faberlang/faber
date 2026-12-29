//! The runner lane's test step: a case's `+++ faber test` section runs through `faber test`.
//!
//! `faber test` owns test semantics (modifiers, reporting); the corpus only orchestrates it, as
//! it already does `faber run`. Tests run on the Cranelift JIT, the way `faber test` always runs
//! them, with the CPU device for kernels; a test the JIT declines is reported blocked, which
//! fails the case. The clif-jit and interpreter lanes both run the section this way, so the
//! tests prove the language's behaviour once while each lane proves the program's own output.
//!
//! The run uses `--forbid-only`, so an `only` (`solum`) test fails instead of silently hiding the
//! others, and `faber test` itself refuses `flaky` and `bench`. A skipped test is counted as
//! skipped, never as a pass. Any failed or blocked test, or a test section that does not run at
//! all, fails the case; the program's own judgement is kept beside it.

use super::Case;
use super::shared::run_bounded;
use serde_json::{Value, json};
use std::path::Path;
use std::process::Stdio;

/// What one `faber test` run of a case reported.
pub(super) struct TestRun {
    passed: u64,
    failed: u64,
    skipped: u64,
    blocked: u64,
    /// The first failed or blocked test, as `test "<name>": <reason>`.
    first_failure: Option<String>,
    argv: Vec<String>,
}

/// Arguments after the `faber` executable for a case's test step.
fn test_args(input: &Path) -> Vec<String> {
    vec![
        "test".to_owned(),
        input.display().to_string(),
        "--json".to_owned(),
        "--forbid-only".to_owned(),
        "--device".to_owned(),
        "cpu".to_owned(),
        "--only-in".to_owned(),
        "clif-jit".to_owned(),
    ]
}

/// Run the case's test section with `faber test`.
///
/// # Errors
///
/// Returns the reason the tests did not run at all: the child failed to start or timed out, or
/// it printed no JSON report (a test section that does not compile, for one).
pub(super) fn run(
    case: &Case,
    faber: &Path,
    library_home: Option<&Path>,
) -> Result<TestRun, String> {
    run_input(&case.input, &case.dir, case.timeout, faber, library_home)
}

pub(super) fn run_input(
    input: &Path,
    dir: &Path,
    timeout: std::time::Duration,
    faber: &Path,
    library_home: Option<&Path>,
) -> Result<TestRun, String> {
    let mut args = test_args(input);
    super::append_library_home_args(&mut args, library_home);
    let mut argv = vec![faber.display().to_string()];
    argv.extend(args.iter().cloned());
    let mut command = crate::cli_command_for(faber);
    command.args(&args).current_dir(dir);
    let output = run_bounded(&mut command, Stdio::null(), timeout)
        .map_err(|error| error.describe("faber test"))?;
    let status = output
        .status
        .code()
        .map_or_else(|| "a signal".to_owned(), |code| format!("exit {code}"));
    parse_report(&output.stdout, &output.stderr, &status, argv)
}

/// Run a unified test step with the same bounded streams and process controls as program runs.
pub(super) fn run_isolated_input(
    input: &Path,
    dir: &Path,
    timeout: std::time::Duration,
    faber: &Path,
    library_home: Option<&Path>,
    workspace: &Path,
    case_id: &str,
    limits: &super::isolation::ResourceLimits,
) -> Result<TestRun, String> {
    let mut args = test_args(input);
    super::append_library_home_args(&mut args, library_home);
    let mut argv = vec![faber.display().to_string()];
    argv.extend(args.iter().cloned());
    let mut command = crate::cli_command_for(faber);
    command.args(&args).current_dir(dir);
    let mut limits = limits.clone();
    limits.wall_timeout = timeout;
    limits.preserve_cwd = true;
    let key = super::isolation::JobKey::new(case_id, "clif-jit-test", 1);
    let output = super::isolation::run_isolated(workspace, &key, &limits, &mut command)
        .map_err(|error| format!("faber test: {error}"))?;
    let overflows = output.overflow_reports();
    if !overflows.is_empty() {
        return Err(format!("faber test: {}", overflows.join("; ")));
    }
    if super::sanitizer_report(&String::from_utf8_lossy(&output.stderr)) {
        return Err("faber test: sanitizer report on stderr".to_owned());
    }
    let code = match output.outcome {
        super::isolation::RunOutcome::Exited { code } => code,
        other => return Err(format!("faber test: {other:?}")),
    };
    let report = parse_report(
        &output.stdout,
        &output.stderr,
        &format!("exit {code}"),
        argv,
    )?;
    if code != 0 && report.failed + report.blocked == 0 {
        return Err(format!(
            "faber test exited {code} without reporting a failure"
        ));
    }
    if report.passed + report.failed + report.skipped + report.blocked == 0 {
        return Err("faber test reported no tests".to_owned());
    }
    Ok(report)
}

fn parse_report(
    stdout: &[u8],
    stderr: &[u8],
    status: &str,
    argv: Vec<String>,
) -> Result<TestRun, String> {
    let report: Value = serde_json::from_slice(stdout).map_err(|_| {
        let stderr = String::from_utf8_lossy(stderr);
        let first = stderr
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("");
        format!("tests did not run ({status}): {first}")
    })?;
    let count = |key: &str| report[key].as_u64().unwrap_or(0);
    let first_failure = report["cases"].as_array().and_then(|cases| {
        cases.iter().find_map(|test| {
            let status = test["status"].as_str()?;
            (status == "failed" || status == "blocked").then(|| {
                format!(
                    "test \"{}\": {}",
                    test["name"].as_str().unwrap_or("?"),
                    test["reason"].as_str().unwrap_or(status)
                )
            })
        })
    });
    Ok(TestRun {
        passed: count("passed"),
        failed: count("failed"),
        skipped: count("skipped"),
        blocked: count("blocked"),
        first_failure,
        argv,
    })
}

/// Record the test step on the case row, and fail the case when a test failed or the tests did
/// not run. A row that already failed keeps its own reason, with the test failure appended.
pub(super) fn fold(row: &mut Value, run: Result<TestRun, String>) {
    let failure = match run {
        Ok(run) => {
            row["tests"] = json!({
                "passed": run.passed,
                "failed": run.failed,
                "skipped": run.skipped,
                "blocked": run.blocked,
                "command": {"argv": run.argv},
            });
            (run.failed + run.blocked > 0).then(|| {
                let first = run.first_failure.unwrap_or_default();
                format!(
                    "tests: {} failed, {} blocked; {first}",
                    run.failed, run.blocked
                )
            })
        }
        Err(reason) => {
            row["tests"] = json!({"error": reason});
            Some(reason)
        }
    };
    let Some(failure) = failure else {
        return;
    };
    match row["status"].as_str() {
        Some("pass" | "refused") => {
            row["status"] = json!("fail");
            row["reason"] = json!(failure);
        }
        _ => {
            let reason = match row["reason"].as_str() {
                Some(own) if !own.is_empty() => format!("{own}; {failure}"),
                _ => failure,
            };
            row["reason"] = json!(reason);
        }
    }
}

#[cfg(test)]
#[path = "test_section_contract_test.rs"]
mod contract_tests;
