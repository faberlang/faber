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
//! skipped, never as a pass; a report with only skipped tests records `status: "skipped"` and
//! `executed: 0` without treating them as executed coverage. Any failed or blocked test,
//! contradictory subprocess status, malformed report, or a test section that does not run at all
//! fails the case; the program's own judgement is kept beside it.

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

impl TestRun {
    fn status(&self) -> &'static str {
        if self.failed > 0 {
            "failed"
        } else if self.blocked > 0 {
            "blocked"
        } else if self.passed > 0 {
            "passed"
        } else {
            "skipped"
        }
    }

    /// Completed executions (`passed + failed`), excluding skipped and blocked entries.
    fn executed(&self) -> u64 {
        self.passed + self.failed
    }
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
    let mut command = faber_package::cli_command_for(faber);
    command.args(&args).current_dir(dir);
    let output = run_bounded(&mut command, Stdio::null(), timeout)
        .map_err(|error| error.describe("faber test"))?;
    parse_report(&output.stdout, &output.stderr, output.status.code(), argv)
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
    let mut command = faber_package::cli_command_for(faber);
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
    parse_report(&output.stdout, &output.stderr, Some(code), argv)
}

fn parse_report(
    stdout: &[u8],
    stderr: &[u8],
    exit_code: Option<i32>,
    argv: Vec<String>,
) -> Result<TestRun, String> {
    let status = exit_code.map_or_else(|| "a signal".to_owned(), |code| format!("exit {code}"));
    let report: Value = serde_json::from_slice(stdout).map_err(|_| {
        let stderr = String::from_utf8_lossy(stderr);
        let first = stderr
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("");
        format!("tests did not run ({status}): {first}")
    })?;
    let malformed = |detail: String| format!("malformed faber test report ({status}): {detail}");
    let object = report
        .as_object()
        .ok_or_else(|| malformed("expected JSON object".to_owned()))?;
    let count = |key: &str| {
        object
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(|| malformed(format!("missing or invalid \"{key}\" count")))
    };
    let passed = count("passed")?;
    let failed = count("failed")?;
    let skipped = count("skipped")?;
    let blocked = count("blocked")?;
    let total = passed
        .checked_add(failed)
        .and_then(|sum| sum.checked_add(skipped))
        .and_then(|sum| sum.checked_add(blocked))
        .ok_or_else(|| malformed("test count overflow".to_owned()))?;
    let (case_counts, first_failure) = parse_cases(object, &malformed)?;
    if case_counts != (passed, failed, skipped, blocked) {
        let (case_passed, case_failed, case_skipped, case_blocked) = case_counts;
        return Err(malformed(format!(
            "case status counts ({case_passed} passed, {case_failed} failed, {case_skipped} skipped, {case_blocked} blocked) do not match summary ({passed} passed, {failed} failed, {skipped} skipped, {blocked} blocked)"
        )));
    }
    if let Some(success_value) = object.get("success") {
        let success = success_value
            .as_bool()
            .ok_or_else(|| malformed("invalid \"success\" flag".to_owned()))?;
        let expected_success = total > 0 && failed + blocked == 0;
        if success != expected_success {
            return Err(malformed(format!(
                "\"success\" is {success} but counts imply {expected_success}"
            )));
        }
    }
    let Some(code) = exit_code else {
        return Err("faber test terminated by a signal".to_owned());
    };
    let unsuccessful = failed + blocked;
    if code != 0 && unsuccessful == 0 {
        return Err(format!(
            "faber test exited {code} without reporting a failure"
        ));
    }
    if code == 0 && unsuccessful > 0 {
        return Err(format!(
            "faber test exited 0 despite reporting {failed} failed, {blocked} blocked"
        ));
    }
    if total == 0 {
        return Err("faber test reported no tests".to_owned());
    }
    Ok(TestRun {
        passed,
        failed,
        skipped,
        blocked,
        first_failure,
        argv,
    })
}

fn parse_cases(
    object: &serde_json::Map<String, Value>,
    malformed: &impl Fn(String) -> String,
) -> Result<((u64, u64, u64, u64), Option<String>), String> {
    let cases = object
        .get("cases")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("missing or invalid \"cases\" array".to_owned()))?;
    let mut passed = 0_u64;
    let mut failed = 0_u64;
    let mut skipped = 0_u64;
    let mut blocked = 0_u64;
    let mut first_failure = None;
    for test in cases {
        let case_obj = test
            .as_object()
            .ok_or_else(|| malformed("case entry must be a JSON object".to_owned()))?;
        let case_status = case_obj
            .get("status")
            .and_then(Value::as_str)
            .ok_or_else(|| malformed("case entry missing string \"status\"".to_owned()))?;
        match case_status {
            "passed" => passed += 1,
            "failed" => {
                failed += 1;
                if first_failure.is_none() {
                    first_failure = Some(format_case_failure(case_obj, case_status));
                }
            }
            "skipped" => skipped += 1,
            "blocked" => {
                blocked += 1;
                if first_failure.is_none() {
                    first_failure = Some(format_case_failure(case_obj, case_status));
                }
            }
            other => {
                return Err(malformed(format!("invalid case status \"{other}\"")));
            }
        }
    }
    Ok(((passed, failed, skipped, blocked), first_failure))
}

fn format_case_failure(case_obj: &serde_json::Map<String, Value>, status: &str) -> String {
    format!(
        "test \"{}\": {}",
        case_obj.get("name").and_then(Value::as_str).unwrap_or("?"),
        case_obj
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or(status)
    )
}

/// Record the test step on the case row, and fail the case when a test failed or the tests did
/// not run. A row that already failed keeps its own reason, with the test failure appended.
pub(super) fn fold(row: &mut Value, run: Result<TestRun, String>) {
    let failure = match run {
        Ok(run) => {
            row["tests"] = json!({
                "status": run.status(),
                "executed": run.executed(),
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
            row["tests"] = json!({"status": "error", "error": reason});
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
