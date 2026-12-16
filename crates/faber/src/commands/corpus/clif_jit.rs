//! Isolated native JIT corpus execution with bounded children and ordered JSON reports.
//!
//! Every case invokes `faber run --target clif-jit --device cpu`; invocation options can
//! supply device admission, arguments, and a timeout but never an outcome. A case carrying a
//! `+++ faber test` section then runs it with `faber test` (also on the JIT); a test-only case
//! runs nothing else. Case stream,
//! exit, and file oracles use the parent's ordinary judges. Diagnostic oracles and named
//! target capability refusals are reported as `refused`; runtime divergences fail.
//! Check-only libraries use this child's own no-entry evidence followed by the shared
//! check/lower standard, never an interpreter execution fallback. A completed run returns zero
//! regardless of its case verdicts.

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
pub(super) fn execute(
    cases: &[Case],
    faber: &Path,
    device: &str,
    library_home: Option<&Path>,
    discover_ms: f64,
    started: Instant,
) {
    let mut passed = 0;
    let mut refusals = super::RefusalTally::default();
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
            let library_home = library_home;
            handles.push(scope.spawn(move || {
                let mut out = Vec::new();
                loop {
                    // The atomic only allocates distinct indices; joining the workers, not this
                    // counter, synchronizes result collection, so relaxed ordering is sufficient.
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(case) = cases.get(index) else {
                        break;
                    };
                    out.push((index, run_case_on(case, faber, device, library_home)));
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
    for (index, mut result) in rows {
        match result["status"].as_str() {
            Some("pass") => passed += 1,
            Some("refused") => refusals.record(&mut result),
            Some("not-applicable") => not_applicable += 1,
            _ => failed += 1,
        }
        result["fingerprint"] = json!(cases[index].fingerprint());
        if let Some(diagnostic) = failed_compile_report(&result) {
            eprintln!("{diagnostic}");
        }
        println!("{result}");
    }
    let refused = refusals.total();
    let status = summary_status(passed, refused, failed);
    // WHY: same contract as the runner lane — harnesses and unit proofs grep
    // leg logs for `failed: <n>`, so the human summary goes to stderr and
    // stdout stays a pure JSON-lines stream.
    eprintln!(
        "corpus clif-jit summary: {} case(s): {passed} passed, {refused} refused ({} designed, {} not-yet, {} never), {not_applicable} not-applicable, failed: {failed} [{status}]",
        cases.len(),
        refusals.designed(),
        refusals.not_yet(),
        refusals.never(),
    );
    println!(
        "{}",
        json!({
            "schema": 1,
            "type": "summary",
            "target": "clif-jit",
            "device": device,
            "cases": cases.len(),
            "passed": passed,
            "refused": refused,
            "refused_designed": refusals.designed(),
            "refused_not_yet": refusals.not_yet(),
            "refused_never": refusals.never(),
            "not_applicable": not_applicable,
            "failed": failed,
            "status": status,
            "timing_ms": {"discover": discover_ms, "total": ms(started)}
        })
    );
}

/// Make unexpected compiler diagnostics visible outside the JSON row, whose long command
/// and escaped newlines can hide the actual error in abbreviated CI logs.
fn failed_compile_report(row: &Value) -> Option<String> {
    if row["status"].as_str() != Some("fail") {
        return None;
    }
    let diagnostics = row["diagnostics"].as_str()?;
    Some(format!(
        "corpus clif-jit case {} compile failure:\n{diagnostics}",
        row["case"].as_str()?
    ))
}

/// Build arguments for the clif-jit corpus lane, adding `--` only when program arguments exist.
///
/// The JIT runs on the CPU device unless the run names another (`--device`), and every named
/// device uses the explicit `clif-jit` target so the corpus exercises the same engine route.
/// A case whose known-failure diagnostic names ENGINE001 or ENGINE002 uses the default engine
/// route: it makes the same native attempt, but names an interpreter refusal with the corresponding
/// ENGINE diagnostic. A pinned `device_mode` is forwarded as `--device-mode`, as the runner lane does;
/// program arguments follow, with any `{file:<path>}` oracle placeholder resolved inside `output_dir`.
#[cfg(test)]
fn clif_jit_run_args(case: &Case, output_dir: Option<&Path>) -> Vec<String> {
    clif_jit_run_args_on(case, output_dir, "cpu")
}

/// `clif_jit_run_args` with the kernels on `device` (`faber corpus --device`; cpu by default).
fn clif_jit_run_args_on(case: &Case, output_dir: Option<&Path>, device: &str) -> Vec<String> {
    let mut args = vec![
        "run".to_owned(),
        "--target".to_owned(),
        "clif-jit".to_owned(),
        "--device".to_owned(),
        device.to_owned(),
    ];
    // The runner goldens record program output, not the legacy print advisory
    // emitted during JIT compilation. Suppress only that advisory for clean
    // cases with empty stderr goldens, without filtering the program stream.
    if device == "cpu"
        && matches!(case.target.outcome.judged(), Some(Judged::Pass))
        && !case.target.rejects
        && case.expect.as_ref().is_some_and(|expected| {
            expected.expects_clean_exit()
                && expected.stderr_contains.is_empty()
                && expected
                    .stderr
                    .as_ref()
                    .is_some_and(|fixture| fixture.read().stderr_matches(b""))
        })
    {
        args.push("--allow".to_owned());
        args.push(
            radix::module::diagnostics::DiagnosticId::IoFormDeprecated
                .code()
                .to_owned(),
        );
    }
    super::append_device_mode_args(&mut args, case);
    args.push(case.input.display().to_string());
    if !case.args.is_empty() {
        args.push("--".to_owned());
        args.extend(super::program_args(case, output_dir));
    }
    args
}

/// Recognize either an explicit JIT compile-decline sentinel, the named host/lane engine
/// refusal, or a device's named capability refusal. The engine diagnostic must be an error line and carry the unavailable exit status;
/// this avoids mistaking program output that happens to contain the same text for a refusal.
fn refused_at_compile(output: &Output) -> bool {
    if output.status.success() {
        return false;
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut engine_refusal = false;
    let mut last_line = None;
    for line in stderr.lines().filter(|line| !line.trim().is_empty()) {
        // A device that lacks what a kernel needs refuses it by name (`needs: float64; missing
        // on metal`): a declared capability, so a refusal, not a failure. A device that is not
        // available at all (E_DEVICE_UNAVAILABLE) stays a failure.
        engine_refusal |= output.status.code() == Some(69)
            && (line.starts_with("error[ENGINE001:refused]")
                || line.starts_with("error[ENGINE002:refused]")
                || line.starts_with("error[PKG001:E_DEVICE_UNSUPPORTED]")
                || line.starts_with("error[PKG001:E_DEVICE_UNSUPPORTED_not_yet]"));
        last_line = Some(line);
    }
    engine_refusal || last_line.is_some_and(|line| line.trim() == REFUSAL_SENTINEL)
}

/// Distinguish the JIT runner's post-compilation no-entry failure from a compiler refusal.
/// The status alone is ambiguous: compile and runtime failures can also exit with SOFTWARE.
pub(super) fn accepted_without_entry(output: &Output) -> bool {
    output.status.code() == Some(faber_cli::exit_status::SOFTWARE)
        && String::from_utf8_lossy(&output.stderr)
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .and_then(|line| line.strip_prefix("error: "))
            == Some(radix_mir::names::NO_ENTRY_FUNCTION)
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

/// The child's complete diagnostic stream, the view a case's own stderr oracle is judged on.
fn refusal_diagnostics(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    )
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
#[cfg(test)]
fn run_case(case: &Case, faber: &Path) -> Value {
    run_case_on(case, faber, "cpu", None)
}

/// `run_case` with the kernels on `device` and optional explicit library home.
fn run_case_on(case: &Case, faber: &Path, device: &str, library_home: Option<&Path>) -> Value {
    let started = Instant::now();
    let Some(outcome) = case.target.outcome.judged() else {
        return json!({
            "schema": 1, "type": "case", "case": case.id, "target": "clif-jit",
            "status": "not-applicable", "reason": case.target.reason,
            "timing_ms": {"read": 0.0, "run": 0.0, "compare": 0.0, "total": ms(started)}
        });
    };
    if case.needs_device_only && device == "cpu" {
        return json!({
            "schema": 1, "type": "case", "case": case.id, "target": "clif-jit",
            "status": "not-applicable", "reason": "no_expected = needs-device on cpu",
            "timing_ms": {"read": 0.0, "run": 0.0, "compare": 0.0, "total": ms(started)}
        });
    }
    // The test step follows a passing pin only: a known-fail pin judges the program's own pinned
    // failure, and a refused case cannot carry tests (refused at load).
    let run_tests = case.has_tests && matches!(outcome, Judged::Pass);
    if case.test_only && run_tests {
        // A test-only case has no program to run: its tests are the whole case.
        let mut row = json!({
            "schema": 1, "type": "case", "case": case.id, "target": "clif-jit",
            "status": "pass", "reason": null, "phase": "test",
        });
        super::test_section::fold(
            &mut row,
            super::test_section::run(case, faber, library_home),
        );
        row["timing_ms"] = json!({"total": ms(started)});
        return row;
    }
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
    let mut run_args = clif_jit_run_args_on(case, file_output.dir(), device);
    super::append_library_home_args(&mut run_args, library_home);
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
    let compile_refusal = refused_at_compile(&output);
    let unconfirmed_reject = !compile_refusal && !case.target.reject_tokens.is_empty();
    let (status, reason, refusal) = if compile_refusal {
        judge_refusal(case, outcome, &output)
    } else if unconfirmed_reject {
        if (output.status.success() || accepted_without_entry(&output))
            && let Some(judged) = super::judge_reject_diagnostics(case, true, "", "")
        {
            judged
        } else {
            // A runtime trap can exit nonzero and print the same tokens as a compiler error.
            // Neither circumstance establishes that the compiler refused the input.
            (
                "fail",
                Some(
                    "diagnostics oracle expected a compilation refusal, but none was reported"
                        .to_owned(),
                ),
                None,
            )
        }
    } else {
        match outcome {
            Judged::Pass => {
                let (status, reason) = super::judge_pass(
                    case,
                    expected_stdout.as_ref(),
                    expected_stderr.as_ref(),
                    &output,
                );
                (status, reason, None)
            }
            Judged::Rejects => super::judge_case_output(case, expected_stdout.as_ref(), &output),
        }
    };
    let (status, reason) = file_output.judge(case, status, reason);
    // A default single-file exit-zero oracle admits a successfully compiled library. The JIT
    // has already compiled it; only the precise no-entry diagnostic identifies this path.
    let (status, reason, exit) = if matches!(outcome, Judged::Pass)
        && case.implicit_library
        && !unconfirmed_reject
        && !compile_refusal
        && accepted_without_entry(&output)
        && output.stdout.is_empty()
    {
        ("pass", None, Some(0))
    } else {
        (status, reason, output.status.code())
    };
    let compare_ms = ms(comparing);
    let mut row = json!({
        "schema": 1,
        "type": "case",
        "case": case.id,
        "target": "clif-jit",
        "status": status,
        "reason": reason,
        "command": {"argv": argv, "cwd": case.dir},
        "exit": exit,
        "timing_ms": {"read": read_ms, "run": run_ms, "compare": compare_ms, "total": ms(started)}
    });
    super::stamp_refusal(&mut row, refusal);
    // The retained harness stderr is one summary line, so a refused row must carry the child's
    // complete diagnostic stream itself: no later artifact can recover these named arguments.
    if row["status"].as_str() == Some("refused") {
        row["diagnostics"] = json!(refusal_diagnostics(&output));
    }
    // Only ordinary cases can take the library detour; a rejection oracle must be judged itself.
    // This lane's own child already carries the compiler's no-entry evidence, so the detour does
    // not need a second runner execution to identify a library-shaped input.
    super::external::lower_library_detour_with_probe(
        case,
        faber,
        &mut row,
        matches!(outcome, Judged::Pass),
        Some(&output),
        library_home,
    );
    if run_tests {
        super::test_section::fold(
            &mut row,
            super::test_section::run(case, faber, library_home),
        );
    }
    // Keep the full compile diagnostic for unexpected failures as well as named refusals.
    // Defer this until after the library detour and test step have their final verdict.
    if matches!(row["status"].as_str(), Some("fail" | "refused")) && compile_refusal {
        row["diagnostics"] = json!(refusal_diagnostics(&output));
    } else if unconfirmed_reject && !output.status.success() {
        // Keep the child's stderr as evidence, not as compiler-refusal diagnostics.
        row["stderr"] = json!(String::from_utf8_lossy(&output.stderr));
    }
    row["timing_ms"]["total"] = json!(ms(started));
    row
}

/// Report a named capability refusal or judge the case diagnostic oracle; unnamed failures fail.
/// A compile-phase rejection that the case's own exit and stderr oracle describes passes.
fn judge_refusal(case: &Case, _outcome: Judged, output: &Output) -> super::Verdict {
    if let Some(judged) = super::judge_reject_tokens(case, output) {
        return judged;
    }
    // The row keeps the short refusal summary, but the case's own oracle sees the whole
    // stream, wherever the fragment it pins was printed.
    if let Some(judged) =
        super::judge_compile_reject_expectation(case, &refusal_diagnostics(output))
    {
        return judged;
    }
    super::judge_compile_failure(case, &refusal_reason(output))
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
