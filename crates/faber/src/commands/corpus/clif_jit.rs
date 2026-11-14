//! Corpus execution through isolated `faber run --target clif-jit` children.
//!
//! This module owns bounded scheduling, compile-refusal classification, and JSON-lines reporting.
//! The parent `corpus` module supplies immutable, resolved `Case` records and the shared output
//! judges. Its loader chooses an explicit `clif-jit` expectation before falling back to `runner`
//! expectations. Actual analysis, validated-MIR lowering, JIT emission, and runtime handoff belong
//! to `faber_cli::package::cmd_run_clif_jit`; this lane never interprets as a fallback.
//!
//! Each applicable case reads its goldens and stdin fixture, then runs this binary at the supplied
//! executable path with the case's working directory and run timeout. The lane normally invokes
//! `--target clif-jit`; a case pinned to an `ENGINE001`/`ENGINE002` refusal uses the default run
//! route, which attempts the same native engine and reports its named refusal instead of the
//! explicit target's code-generation diagnostic. `--device cpu` keeps both routes deterministic and
//! does not require a host GPU. At most four children run concurrently; rows are buffered and
//! restored to input order. This module creates no workspace or object files, but the child reads
//! compiler inputs and the executed program may have effects. A case with file oracles gets a
//! fresh output directory per run: its `{file:<path>}` arguments resolve inside it, and a passing
//! run is then checked against the oracles' SHA-256 digests, exactly as on the runner lane.
//!
//! A closing stderr sentinel is treated as a compile refusal, not as executed program output.
//! A refusal is a failure unless the case's known-results pin is a diagnostic `known-fail` whose
//! fragment the refusal carries (or a tested rejection); run-output pins cannot be satisfied by a
//! refusal. An `ENGINE001`/`ENGINE002` interpreter refusal is judged the same way, never passed.
//! Otherwise the parent's runner judges compare the captured result. A check-only library may
//! use the shared no-entry probe and validated-MIR check; neither probe output nor a successful
//! reference execution can replace a failed native execution of a program with an entry.
//! Fixture, launch, and timeout errors fail their case rather than aborting the suite.
//! Stdout receives case rows and one summary; stderr receives a human summary. A failing or wholly
//! inapplicable run exits 1; a run with only accepted expected failures can still return normally.

use super::fixture::{Fixture, stdin_stream};
use super::{Case, FileOutputs, Judged, ms, run_bounded, summary_status};
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[cfg(test)]
#[path = "clif_jit_test.rs"]
mod clif_jit_test;

/// Closing stderr line emitted by the explicit JIT command's compile-decline path.
///
/// This is a text convention, not a structured diagnostic or reserved program-output channel.
/// ENGINE refusals are identified by their catalog code and unavailable exit status instead.
const REFUSAL_SENTINEL: &str = "compilation failed";

/// Execute resolved cases with the current binary and print ordered case and summary rows.
///
/// `faber` must locate the executable independently of each case's working directory; the command
/// dispatcher supplies `current_exe`. `discover_ms` is already elapsed discovery time in
/// milliseconds, and `started` anchors total suite time. The cases and their expectations must
/// come from the parent's loader; no recipe or compiler side tables are consumed here.
///
/// Workers claim each index once and buffer results until all workers finish. An empty slice, or
/// only not-applicable cases, produces `no-applicable-cases`. Any failed case exits the process
/// with status 1 after reporting; otherwise at least one judged case is needed to return normally.
/// Expected failures and tested rejections count as judged cases, not unexpected failures.
///
/// # Panics
///
/// Resumes a worker panic on the calling thread rather than silently omitting that worker's rows.
pub(super) fn execute(cases: &[Case], faber: &Path, discover_ms: f64, started: Instant) {
    let mut passed = 0;
    let mut rejected = 0;
    let mut expected_failures = 0;
    let mut not_applicable = 0;
    let mut failed = 0;
    // Each child owns its compiler/runtime state. Limit resource contention without letting
    // completion order determine the JSON-lines order consumed by reporting tools.
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4)
        .min(cases.len().max(1));
    let next = AtomicUsize::new(0);
    let mut rows = Vec::with_capacity(cases.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next = &next;
            handles.push(scope.spawn(move || {
                let mut out = Vec::new();
                loop {
                    // The atomic only allocates distinct indices; joining the workers, not this
                    // counter, synchronizes result collection, so relaxed ordering is sufficient.
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(case) = cases.get(index) else {
                        break;
                    };
                    out.push((index, run_case(case, faber)));
                }
                out
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(found) => rows.extend(found),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
    });
    rows.sort_by_key(|(index, _)| *index);
    for (_, result) in rows {
        match result["status"].as_str() {
            Some("pass") => passed += 1,
            Some("rejected") => rejected += 1,
            Some("expected-fail") => expected_failures += 1,
            Some("not-applicable") => not_applicable += 1,
            _ => failed += 1,
        }
        println!("{result}");
    }
    let status = summary_status(passed + rejected, expected_failures, failed);
    // WHY: same contract as the runner lane — harnesses and unit proofs grep
    // leg logs for `failed: <n>`, so the human summary goes to stderr and
    // stdout stays a pure JSON-lines stream.
    eprintln!(
        "corpus clif-jit summary: {} case(s): {passed} passed, {rejected} rejected, {expected_failures} expected-fail, {not_applicable} not-applicable, failed: {failed} [{status}]",
        cases.len()
    );
    println!(
        "{}",
        json!({
            "schema": 1,
            "type": "summary",
            "target": "clif-jit",
            "cases": cases.len(),
            "passed": passed,
            "rejected": rejected,
            "expected_failures": expected_failures,
            "not_applicable": not_applicable,
            "failed": failed,
            "status": status,
            "timing_ms": {"discover": discover_ms, "total": ms(started)}
        })
    );
    if status != "pass" {
        std::process::exit(1);
    }
}

/// Build arguments for the clif-jit corpus lane, adding `--` only when program arguments exist.
///
/// Pin the JIT to the CPU device so this corpus leg is deterministic and does not require a host
/// GPU. A case whose known-failure diagnostic names ENGINE001 or ENGINE002 uses the default engine
/// route: it makes the same native attempt, but names an interpreter refusal with the corresponding
/// ENGINE diagnostic. All other cases use the explicit `clif-jit` command. A pinned `device_mode`
/// is forwarded as `--device-mode`, as the runner lane does; program arguments follow, with any
/// `{file:<path>}` oracle placeholder resolved inside `output_dir`.
fn clif_jit_run_args(case: &Case, output_dir: Option<&Path>) -> Vec<String> {
    let engine_refusal_pin = matches!(&case.target.outcome, super::Outcome::KnownFail)
        && case.target.phase.as_deref() == Some("run")
        && case.target.failure_kind.is_none()
        && case
            .target
            .diagnostic_contains
            .as_deref()
            .is_some_and(|fragment| {
                fragment.contains("ENGINE001") || fragment.contains("ENGINE002")
            });
    let mut args = vec!["run".to_owned()];
    if !engine_refusal_pin {
        args.extend(["--target".to_owned(), "clif-jit".to_owned()]);
    }
    args.extend(["--device".to_owned(), "cpu".to_owned()]);
    super::append_device_mode_args(&mut args, case);
    args.push(case.input.display().to_string());
    if !case.args.is_empty() {
        args.push("--".to_owned());
        args.extend(super::program_args(case, output_dir));
    }
    args
}

/// Recognize either an explicit JIT compile-decline sentinel or the named host/lane engine
/// refusal. The engine diagnostic must be an error line and carry the unavailable exit status;
/// this avoids mistaking program output that happens to contain the same text for a refusal.
fn refused_at_compile(output: &Output) -> bool {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut engine_refusal = false;
    let mut last_line = None;
    for line in stderr.lines().filter(|line| !line.trim().is_empty()) {
        engine_refusal |= output.status.code() == Some(69)
            && (line.starts_with("error[ENGINE001:refused]")
                || line.starts_with("error[ENGINE002:refused]"));
        last_line = Some(line);
    }
    engine_refusal || last_line.is_some_and(|line| line.trim() == REFUSAL_SENTINEL)
}

/// Describe a refusal using the first stderr line beginning exactly with `error`.
///
/// If no such line exists, use the closing sentinel as the diagnostic text. This selects a short
/// explanation for the row, not a structured diagnostic identity or a complete diagnostic stream.
fn refusal_reason(output: &Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let diagnostic = stderr
        .lines()
        .find(|line| line.starts_with("error"))
        .unwrap_or(REFUSAL_SENTINEL);
    format!("clif-jit refuses the program: {diagnostic}")
}

/// Execute one case and return a schema-1 JSON row without printing it.
///
/// Not-applicable cases touch no fixtures and start no child. Applicable cases take both optional
/// goldens from their sections and open optional stdin before launch; an unreadable stdin fixture
/// produces a failing row. The single child makes one native JIT attempt in either explicit or
/// default-engine mode; this lane never retries on the interpreter. It runs in `Case::dir` under
/// `Case::timeout`, including compilation time, and absent stdin becomes a null stream. The row records argv, cwd, optional numeric exit code, and timings
/// when those stages complete; early harness errors carry total time only.
///
/// A refusal goes to `judge_refusal`; all other results use the parent's pass or known-failure
/// judge. A failed check-only library may use the shared library detour: the reference probe
/// must independently report no entry, then `check --lower` must validate its MIR. Program output
/// from that probe never supplies the verdict, and a program with an entry keeps its JIT failure.
fn run_case(case: &Case, faber: &Path) -> Value {
    let started = Instant::now();
    let Some(outcome) = case.target.outcome.judged() else {
        return json!({
            "schema": 1, "type": "case", "case": case.id, "target": "clif-jit",
            "status": "not-applicable", "reason": case.target.reason,
            "timing_ms": {"read": 0.0, "run": 0.0, "compare": 0.0, "total": ms(started)}
        });
    };
    let reading = Instant::now();
    let expected_stdout = case
        .expect
        .as_ref()
        .and_then(|item| item.stdout.as_ref())
        .map(Fixture::read);
    let expected_stderr = case
        .expect
        .as_ref()
        .and_then(|item| item.stderr.as_ref())
        .map(Fixture::read);
    let stdin = match stdin_stream(case.stdin.as_ref()) {
        Ok(stream) => stream,
        Err(error) => {
            return case_error(
                case,
                &format!("cannot read stdin fixture: {error}"),
                started,
            );
        }
    };
    let file_output = match FileOutputs::prepare(case) {
        Ok(outputs) => outputs,
        Err(reason) => return case_error(case, &reason, started),
    };
    let read_ms = ms(reading);
    let run_args = clif_jit_run_args(case, file_output.dir());
    let mut argv = vec![faber.display().to_string()];
    argv.extend(run_args.iter().cloned());
    let mut command = Command::new(faber);
    command.args(&run_args).current_dir(&case.dir);
    let running = Instant::now();
    let output = match run_bounded(&mut command, stdin, case.timeout) {
        Ok(output) => output,
        Err(error) if error.is_timeout() => {
            let (status, reason) = super::judge_run_timeout(case, error.describe("clif-jit"));
            return json!({
                "schema": 1, "type": "case", "case": case.id, "target": "clif-jit",
                "status": status, "phase": "run", "reason": reason,
                "timing_ms": {"read": read_ms, "run": ms(running), "compare": 0.0, "total": ms(started)}
            });
        }
        Err(error) => return case_error(case, &error.describe("clif-jit"), started),
    };
    let run_ms = ms(running);
    let comparing = Instant::now();
    let (status, reason) = if refused_at_compile(&output) {
        judge_refusal(case, outcome, &output)
    } else {
        match outcome {
            Judged::Pass => super::judge_pass(
                case,
                expected_stdout.as_ref(),
                expected_stderr.as_ref(),
                &output,
            ),
            Judged::KnownFail => {
                let (status, reason) =
                    super::judge_known_fail(case, expected_stdout.as_ref(), &output);
                (case.relabel_expected_fail(status), reason)
            }
        }
    };
    let (status, reason) = file_output.judge(case, status, reason);
    let compare_ms = ms(comparing);
    let mut row = json!({
        "schema": 1,
        "type": "case",
        "case": case.id,
        "target": "clif-jit",
        "status": status,
        "reason": reason,
        "command": {"argv": argv, "cwd": case.dir},
        "exit": output.status.code(),
        "timing_ms": {"read": read_ms, "run": run_ms, "compare": compare_ms, "total": ms(started)}
    });
    // Only pass expectations can take this route. A stale expected-failure pin must still fail
    // until it is removed, and an executable program must still run on the native JIT.
    super::external::lower_library_detour(case, faber, &mut row, matches!(outcome, Judged::Pass));
    row["timing_ms"]["total"] = json!(ms(started));
    row
}

/// Judge output classified as a compile refusal, returning status and an optional explanation.
///
/// A refusal never returns `pass`. A diagnostic known-failure must name a fragment present on
/// stderr; a match yields `expected-fail`, or `rejected` for a tested rejection. Missing or changed
/// fragments fail. A run-output or run-exit failure kind fails outright because execution was not
/// observed. A refusal of a pass pin fails: only a recorded known-fail names a native gap.
/// `None` in the returned reason means the diagnostic pin matched; it does not mean execution ran.
fn judge_refusal(case: &Case, outcome: Judged, output: &Output) -> (&'static str, Option<String>) {
    let run_pinned = matches!(
        case.target.failure_kind.as_deref(),
        Some("stdout-mismatch" | "nonzero-exit" | "exit-mismatch" | "timeout")
    );
    if let Some(judged) = super::judge_reject_tokens(case, output) {
        // A header `diagnostics` oracle names its own refusal tokens; they judge
        // this compile refusal exactly as they judge a runner-lane rejection.
        return judged;
    }
    if matches!(outcome, Judged::KnownFail) && !run_pinned {
        // A diagnostic pin must still name the refusal: the compile route is
        // the `clif` leg's, so its fragment oracle carries over.
        return match case.known_fragment() {
            Ok(fragment) if String::from_utf8_lossy(&output.stderr).contains(fragment) => {
                (case.relabel_expected_fail("expected-fail"), None)
            }
            Ok(_) => (
                "fail",
                Some(format!(
                    "refused with a different diagnostic than the pinned failure: {}",
                    refusal_reason(output)
                )),
            ),
            Err(reason) => ("fail", Some(reason)),
        };
    }
    if run_pinned {
        // The pin judges the run's own output or exit; a refusal produced
        // neither, so the pinned divergence was never reached.
        return (
            "fail",
            Some(format!(
                "refused where a run-phase failure was pinned: {}",
                refusal_reason(output)
            )),
        );
    }
    // A pass pin the lane refuses is a failure, not an automatic expected failure: the gap must
    // be recorded as a known-fail pin naming it (operator rule, 2026-11-10: zero fallback).
    (
        "fail",
        Some(format!(
            "refused where the case is pinned to pass: {}",
            refusal_reason(output)
        )),
    )
}

/// A case row for trouble that is a fact about the harness or the
/// environment — a golden that cannot be read, a child that cannot start or
/// overran its bound — not a verdict about the program. Such a row fails the
/// run: ignoring it would let a broken fixture pass as green.
fn case_error(case: &Case, reason: &str, started: Instant) -> Value {
    json!({
        "schema": 1, "type": "case", "case": case.id, "target": "clif-jit",
        "status": "fail", "reason": reason,
        "timing_ms": {"total": ms(started)}
    })
}
