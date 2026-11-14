//! Recipe-driven corpus staging, external-tool execution, and compiler inspection.
//!
//! The parent `corpus` dispatcher sends targets without dedicated executors here. Its loader and
//! `selection` supply ordered, resolved `Case` records and a `SuiteTarget` from `corpus.toml`;
//! this module validates mode-specific recipe requirements, chooses emission routes, stages files,
//! and judges phase results. Parsing cases, selecting them, and bounding child processes live in
//! the parent module. Compiler analysis and HIR/MIR emission remain behind `radix` APIs; product
//! package building remains in `faber build` rather than being recreated by a recipe.
//!
//! Modes determine how far a case is observed:
//!
//! * `external` (the default) emits, optionally builds, and runs the recipe command;
//! * `build` emits and builds, but never runs the resulting program;
//! * `emit` and `mir` stop after emission or MIR inspection, respectively;
//! * `roundtrip` uses the `hir-faber` re-emitter twice and compares the resulting source texts;
//! * `none` permits only not-applicable cases; applicable cases receive a setup failure.
//!
//! A package/product build may replace the emit and recipe-build steps, or return source/modules
//! that still need the recipe build. File API compilation receives coherent analysis internally;
//! no HIR, MIR, or identity side tables cross this module's caller boundary. Phase pins are judged
//! only where execution stops or fails. A known failure pinned beyond the selected mode is reported
//! as expected but unexecuted, not evidence that the pinned failure was reproduced.
//!
//! Recipe cases reaching emission use disjoint `case_NNNN` directories under
//! the suite workspace's `<target>/` (`suite_workspace`); each is cleared before use. One optional prepare command runs
//! first in the shared workspace.
//! At most four workers collect rows, which are restored to input order. Roundtrip instead runs
//! sequentially in process. Stdout receives schema-1 case rows and a summary; the recipe path also
//! writes a human summary to stderr. Failure exits 1; an empty or all-not-applicable summary also
//! exits 1, except for a non-empty roundtrip suite whose group-level target expectation explicitly
//! marks all selected cases not applicable. Success returns.
//!
//! Bad configuration and workspace/write failures terminate through the parent's `fail_*` helpers.
//! Other fixture, compiler, tool, and comparison failures become case rows. A bounded run timeout
//! matches a known-fail timeout pin; without that pin it remains a case failure. In-process API
//! compilation has no such deadline. Recipes can write files, create symlinks, and launch arbitrary
//! tools, so the workspace is not a security sandbox.

use super::fixture::{Fixture, stdin_stream};
use super::{
    Case, Outcome, SUITE_STEP_TIMEOUT, SuiteTarget, is_check_only_library_candidate,
    is_library_shaped, judge_lower_pass, ms, roundtrip_summary_status, run_bounded,
    runner_lower_args, runner_run_args, summary_status,
};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Format a diagnostic for substring matching, preserving its available lookup identity.
///
/// A lookup key contributes `code:issue` (or just `code`) before the rendered message. Without a
/// lookup key, only the message is returned. Callers may pin the stable identity rather than
/// localized prose; this function neither renders diagnostics nor prints or changes them.
pub(super) fn emit_diagnostic_summary(diagnostic: &radix::Diagnostic) -> String {
    match diagnostic.lookup_key() {
        Some(label) => format!("{label}: {}", diagnostic.message),
        None => diagnostic.message.clone(),
    }
}

/// Summarize emitted diagnostics with refusals before advisory warnings.
///
/// Analysis runs before code generation, so its warnings naturally arrive before a later target
/// refusal. Corpus failure reports put errors first so the actionable failure is not obscured by
/// a warning, while retaining the original order within each severity group.
pub(super) fn emit_diagnostic_summaries(diagnostics: &[radix::Diagnostic]) -> String {
    super::diagnostics_error_first(diagnostics)
        .map(emit_diagnostic_summary)
        .collect::<Vec<_>>()
        .join(" | ")
}

/// The path bindings a recipe's `{...}` templates expand against. The same
/// table serves staging (`prepare_files`) and command expansion (`expand`).
/// `suite` and `workspace` are shared by every case of the lane; the other
/// slots point at one case's directory and staged files, except for the
/// prepare step, where every case-relative slot is bound to the workspace
/// itself (prepare runs before any case directory exists).
struct Paths<'a> {
    /// Suite root: the directory holding `corpus.toml`.
    suite: &'a Path,
    /// This target's workspace, the suite workspace's `<target>/`.
    workspace: &'a Path,
    /// The recipe's resolved `runtime` directory; `None` expands to an empty string.
    runtime: Option<&'a Path>,
    /// The per-case directory the recipe commands run in.
    case_dir: &'a Path,
    /// Emitted source (`main.<extension>`), or one original emitted module during module builds.
    source: &'a Path,
    /// Where the recipe build is told to put its artifact.
    artifact: &'a Path,
}

/// Validate a target recipe, prepare once, and execute resolved cases in input order for reporting.
///
/// `suite` is the resolved suite root and `faber` is this binary's executable path, usable from any
/// case working directory. The parent has already resolved fixture/runtime paths and validated
/// case expectations. `discover_ms` is discovery time in ms; `started` anchors total time.
/// Invalid target-name characters, unsupported modes, and missing mode-specific recipe fields exit
/// through usage/configuration helpers before any case runs.
///
/// A workspace is created only if a case is applicable. Roundtrip delegates immediately and never
/// prepares or builds. Otherwise, an optional prepare command runs once in the workspace with the
/// suite-step timeout; its launch or exit failure fails every applicable case without running it.
/// No prepare command runs for an entirely inapplicable selection.
///
/// Between one and four workers claim case indices, bounded by available parallelism and case
/// count. Each owns its case directory; rows are sorted back into input order after joining.
/// Tested rejections are relabeled before counting. Summary `build` time sums per-case recipe
/// build durations, not elapsed wall time or product-build time. A failing or wholly inapplicable
/// summary exits 1; any other summary returns, including one containing only expected failures.
///
/// # Panics
///
/// Resumes a worker panic on the calling thread so that incomplete rows cannot appear successful.
pub(super) fn execute(
    cases: &[Case],
    suite: &Path,
    target: &str,
    recipe: &SuiteTarget,
    group_target_not_applicable: bool,
    faber: &Path,
    discover_ms: f64,
    started: Instant,
) {
    if !target
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_')
    {
        super::fail_usage("target name must contain only letters, digits, '-' or '_'");
    }
    let mode = recipe.mode.as_deref().unwrap_or("external");
    if !matches!(
        mode,
        "external" | "build" | "emit" | "roundtrip" | "mir" | "none"
    ) {
        super::fail_config(&format!("unsupported target mode {mode}"));
    }
    if matches!(mode, "external" | "emit") && recipe.emit.is_none() {
        super::fail_config(&format!("[targets.{target}] requires emit"));
    }
    if recipe.product && recipe.emit.is_none() {
        super::fail_config(&format!("[targets.{target}] product requires emit"));
    }
    if mode == "external" && (recipe.extension.is_none() || recipe.run.is_empty()) {
        super::fail_config(&format!("[targets.{target}] requires extension and run"));
    }
    if mode == "build" && (recipe.extension.is_none() || recipe.build.is_empty()) {
        super::fail_config(&format!("[targets.{target}] requires extension and build"));
    }
    let workspace = super::suite_workspace(suite).join(target);
    if cases
        .iter()
        .any(|case| !matches!(case.target.outcome, Outcome::NotApplicable))
    {
        fs::create_dir_all(&workspace).unwrap_or_else(|error| {
            super::fail_cant_create(&format!("cannot create target workspace: {error}"))
        });
    }
    if mode == "roundtrip" {
        execute_roundtrip(
            cases,
            target,
            group_target_not_applicable,
            discover_ms,
            started,
        );
        return;
    }
    let preparation = Instant::now();
    let prepare_paths = Paths {
        suite,
        workspace: &workspace,
        runtime: recipe.runtime.as_deref(),
        case_dir: &workspace,
        source: &workspace,
        artifact: &workspace,
    };
    let prepare = if recipe.prepare.is_empty()
        || cases
            .iter()
            .all(|case| matches!(case.target.outcome, Outcome::NotApplicable))
    {
        None
    } else {
        Some(run_command(
            &recipe.prepare,
            &prepare_paths,
            &workspace,
            None,
            SUITE_STEP_TIMEOUT,
        ))
    };
    let prepare_ms = ms(preparation);
    let mut passed = 0;
    let mut rejected = 0;
    let mut expected_failures = 0;
    let mut not_applicable = 0;
    let mut failed = 0;
    let mut build_ms = 0.0;
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4)
        .min(cases.len().max(1));
    let next = AtomicUsize::new(0);
    let mut output_rows = Vec::with_capacity(cases.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let next = &next;
            let prepare = prepare.as_ref();
            let workspace = &workspace;
            handles.push(scope.spawn(move || {
                let mut rows = Vec::new();
                loop {
                    // Only index allocation is shared here; joining the workers publishes their
                    // returned rows. No result data depends on ordering through this atomic.
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(case) = cases.get(index) else {
                        break;
                    };
                    let (row, case_build_ms) = run_case_row(
                        case, index, target, mode, recipe, faber, suite, workspace, prepare,
                    );
                    rows.push((index, row, case_build_ms));
                }
                rows
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(rows) => output_rows.extend(rows),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
    });
    output_rows.sort_by_key(|(index, _, _)| *index);
    for (index, mut row, case_build_ms) in output_rows {
        build_ms += case_build_ms;
        if row["status"] == "expected-fail" {
            row["status"] = json!(cases[index].relabel_expected_fail("expected-fail"));
        }
        match row["status"].as_str() {
            Some("pass") => passed += 1,
            Some("rejected") => rejected += 1,
            Some("expected-fail") => expected_failures += 1,
            Some("not-applicable") => not_applicable += 1,
            _ => failed += 1,
        }
        println!("{row}");
    }
    let status = summary_status(passed + rejected, expected_failures, failed);
    // WHY: harnesses and unit proofs grep leg logs for `failed: <n>`; the
    // compact JSON summary cannot carry that literal. stdout is a JSON-lines
    // stream that parsers consume line by line, so the human summary goes to
    // stderr and stdout stays pure JSON.
    eprintln!(
        "corpus {target} summary: {} case(s): {passed} passed, {rejected} rejected, {expected_failures} expected-fail, {not_applicable} not-applicable, failed: {failed} [{status}]",
        cases.len()
    );
    println!(
        "{}",
        json!({
            "schema":1,"type":"summary","target":target,"cases":cases.len(),
            "passed":passed,"rejected":rejected,"expected_failures":expected_failures,
            "not_applicable":not_applicable,"failed":failed,
            "workers":workers,
            "status":status,
            "prepare_command":prepare.as_ref().and_then(|item| item.as_ref().ok())
                .map(|item| json!({"argv":&item.0,"cwd":workspace})),
            "timing_ms":{"discover":discover_ms,"prepare":prepare_ms,"build":build_ms,"total":ms(started)}
        })
    );
    if status != "pass" {
        std::process::exit(1);
    }
}

/// Roundtrip lane in a build without the Faber re-emitter: the lane cannot
/// run at all, which is an availability exit rather than a case failure —
/// no case is judged, so none may pass or fail.
#[cfg(not(feature = "hir-faber"))]
fn execute_roundtrip(
    _cases: &[Case],
    target: &str,
    _group_target_not_applicable: bool,
    _discover_ms: f64,
    _started: Instant,
) {
    super::fail_unavailable(&format!(
        "[targets.{target}] roundtrip requires a faber build with feature `hir-faber`"
    ));
}

/// Judge each case by re-emission stability: compile the source to Faber
/// (pass one), compile that text again (pass two), and require the second
/// text to equal the first.
///
/// Pass one reads the original source through a default session, so a
/// frontmatter reader locale still applies to it; the emitter writes the
/// latin keyword surface. Pass two installs that same pack explicitly (CLI
/// `--locale` semantics, which win over frontmatter), so the re-emitted text
/// is read with the surface it was written in, whatever frontmatter it
/// carries. An original source that trims to nothing fails even if both re-emissions agree;
/// stability alone would otherwise accept an empty fixture.
///
/// The lane executes the `emit` phase only. A known-fail pinned later than
/// `emit` holds when emission succeeds (the pinned phase never runs here);
/// a known-fail pinned at `emit` holds when the failure carries the pinned
/// `diagnostic_contains` fragment, matched against `code:issue` identity
/// summaries rather than bare message prose. Everything else — a pass that
/// fails to emit, a known failure that changed shape, an unexpected pass —
/// is a failing row. A non-empty suite-level group target pin can declare an
/// all-not-applicable roundtrip a successful no-op; per-case all-N/A selections
/// still fail. Cases run in suite order on a single worker, since each is one
/// in-process compile pair. It does not run the program or compare an output golden,
/// and it applies no child-process timeout to either compile. Case rows and the summary go to
/// stdout; unlike the recipe path, this path prints no human summary. It exits 1 for failure or
/// no applicable cases, except for the declared group-level no-op, and otherwise returns.
#[cfg(feature = "hir-faber")]
fn execute_roundtrip(
    cases: &[Case],
    target: &str,
    group_target_not_applicable: bool,
    discover_ms: f64,
    started: Instant,
) {
    use super::Judged;
    use radix::module::driver::reemit_faber;
    use radix::module::driver::{Config, Session};
    use radix::module::locale::latin_locale_pack;

    let first_session = Session::new(Config::default());
    let emit_pack = latin_locale_pack();
    let second_session =
        Session::new(Config::default().with_resolved_locale_pack(emit_pack.clone()));
    let mut passed = 0;
    let mut rejected = 0;
    let mut expected_failures = 0;
    let mut not_applicable = 0;
    let mut failed = 0;
    for case in cases {
        let case_started = Instant::now();
        let (status, phase, reason) = if let Some(outcome) = case.target.outcome.judged() {
            let source = fs::read_to_string(&case.input);
            let first = source.as_ref().map(|source| {
                reemit_faber(
                    &first_session,
                    &emit_pack,
                    &case.input.display().to_string(),
                    source,
                )
            });
            let failure = match first {
                Err(error) => Some(format!("cannot read source: {error}")),
                Ok(first) => match first.output.as_ref() {
                    None => Some(format!(
                        "first Faber compile failed: {}",
                        emit_diagnostic_summaries(&first.diagnostics)
                    )),
                    Some(first_output) => {
                        let first_code = &first_output.code;
                        let second = reemit_faber(
                            &second_session,
                            &emit_pack,
                            &case.input.display().to_string(),
                            first_code,
                        );
                        match second.output.as_ref() {
                            None => Some(format!(
                                "second Faber compile failed: {}",
                                emit_diagnostic_summaries(&second.diagnostics)
                            )),
                            Some(second_output) if first_code != &second_output.code => {
                                Some("faber emit did not stabilize after one round-trip".to_owned())
                            }
                            Some(_)
                                if source.as_ref().is_ok_and(|source| source.trim().is_empty()) =>
                            {
                                Some("source file was unexpectedly empty".to_owned())
                            }
                            Some(_) => None,
                        }
                    }
                },
            };
            let pinned_later = case
                .target
                .phase
                .as_deref()
                .filter(|phase| matches!(outcome, Judged::KnownFail) && *phase != "emit");
            match (outcome, failure) {
                (_, failure) if !case.target.reject_tokens.is_empty() => {
                    let (status, reason) = super::judge_reject_diagnostics(
                        case,
                        failure.is_none(),
                        failure.as_deref().unwrap_or_default(),
                        failure.as_deref().unwrap_or_default(),
                    )
                    .unwrap_or_else(|| {
                        (
                            "fail",
                            Some("reject oracle did not produce a verdict".to_owned()),
                        )
                    });
                    if status == "rejected" {
                        rejected += 1;
                    } else {
                        failed += 1;
                    }
                    (status, Some("emit"), reason)
                }
                (Judged::KnownFail, Some(reason)) if pinned_later.is_some() => {
                    failed += 1;
                    (
                        "fail",
                        Some("emit"),
                        Some(format!(
                            "emit failed before expected {} phase: {reason}",
                            pinned_later.unwrap_or("run")
                        )),
                    )
                }
                (Judged::KnownFail, None) if pinned_later.is_some() => {
                    let status = case.relabel_expected_fail("expected-fail");
                    if status == "rejected" {
                        rejected += 1;
                    } else {
                        expected_failures += 1;
                    }
                    (
                        status,
                        Some("emit"),
                        Some(format!(
                            "known failure pinned at {} phase; roundtrip executes emit only",
                            pinned_later.unwrap_or("run")
                        )),
                    )
                }
                (Judged::Pass, None) => {
                    passed += 1;
                    ("pass", Some("emit"), None)
                }
                (Judged::Pass, Some(reason)) => {
                    failed += 1;
                    ("fail", Some("emit"), Some(reason))
                }
                (Judged::KnownFail, Some(reason))
                    if case
                        .target
                        .diagnostic_contains
                        .as_deref()
                        .is_some_and(|fragment| reason.contains(fragment)) =>
                {
                    let status = case.relabel_expected_fail("expected-fail");
                    if status == "rejected" {
                        rejected += 1;
                    } else {
                        expected_failures += 1;
                    }
                    (status, Some("emit"), None)
                }
                (Judged::KnownFail, Some(reason)) => {
                    failed += 1;
                    (
                        "fail",
                        Some("emit"),
                        Some(format!("known failure changed: {reason}")),
                    )
                }
                (Judged::KnownFail, None) => {
                    failed += 1;
                    (
                        "fail",
                        Some("emit"),
                        Some("unexpected pass; update target expectation".to_owned()),
                    )
                }
            }
        } else {
            not_applicable += 1;
            ("not-applicable", None, case.target.reason.clone())
        };
        println!(
            "{}",
            json!({
                "schema":1,"type":"case","case":case.id,"target":target,
                "status":status,"phase":phase,"reason":reason,
                "timing_ms":{"emit":ms(case_started),"total":ms(case_started)}
            })
        );
    }
    let status = roundtrip_summary_status(
        cases.len(),
        passed + rejected,
        expected_failures,
        not_applicable,
        failed,
        group_target_not_applicable,
    );
    println!(
        "{}",
        json!({
            "schema":1,"type":"summary","target":target,"cases":cases.len(),
            "passed":passed,"rejected":rejected,"expected_failures":expected_failures,
            "not_applicable":not_applicable,"failed":failed,
            "workers":1,
            "status":status,
            "timing_ms":{"discover":discover_ms,"prepare":0.0,"build":0.0,"total":ms(started)}
        })
    );
    if status != "pass" {
        std::process::exit(1);
    }
}

/// Produce one case's row: not-applicable cases short-circuit, a failed
/// prepare step fails every applicable case with the prepare output, and
/// everything else goes through `run_case`. Returns the row together with
/// the milliseconds the case spent in recipe build steps, which the summary
/// folds into its `build` timing.
///
/// Failure or a nonzero exit from the optional preparation short-circuits applicable cases;
/// not-applicable cases always bypass preparation failure. `prepare: None` means no command ran,
/// not failed preparation. A launch failure has no argv, while a completed prepare command is
/// recorded with workspace cwd. Refreshes total time after row construction, including early exits.
#[allow(clippy::too_many_arguments)]
fn run_case_row(
    case: &Case,
    index: usize,
    target: &str,
    mode: &str,
    recipe: &SuiteTarget,
    faber: &Path,
    suite: &Path,
    workspace: &Path,
    prepare: Option<&Result<(Vec<String>, Output), String>>,
) -> (Value, f64) {
    let case_started = Instant::now();
    let mut build_ms = 0.0;
    let mut row = if matches!(case.target.outcome, Outcome::NotApplicable) {
        json!({"schema":1,"type":"case","case":case.id,"target":target,
            "status":"not-applicable","reason":case.target.reason,
            "timing_ms":{"total":ms(case_started)}})
    } else if let Some(Err(reason)) = prepare {
        result(
            case,
            target,
            "fail",
            "prepare",
            Some(reason.clone()),
            None,
            case_started,
        )
    } else if let Some(Ok((argv, output))) = prepare
        .filter(|prepared| matches!(prepared.as_ref(), Ok((_, output)) if !output.status.success()))
    {
        let mut row = result(
            case,
            target,
            "fail",
            "prepare",
            Some(format!(
                "target preparation failed: {}{}",
                String::from_utf8_lossy(&output.stderr),
                String::from_utf8_lossy(&output.stdout)
            )),
            Some(argv),
            case_started,
        );
        row["command"]["cwd"] = json!(workspace);
        row
    } else {
        run_case(
            case,
            index,
            target,
            mode,
            recipe,
            faber,
            suite,
            workspace,
            case_started,
            &mut build_ms,
        )
    };
    row["timing_ms"]["total"] = json!(ms(case_started));
    (row, build_ms)
}

/// Execute one applicable case end to end and return its row.
///
/// The emit step picks one of three routes:
///
/// * a package build (`faber build -t <emit> --out-dir <case_dir>`) in `external` or `build` mode
///   when the input is a directory or the recipe sets `product`. What the build prints
///   decides what remains: a linked binary replaces the recipe build and is
///   what runs; an emitted source file continues as a single-file emit; a
///   directory of modules goes to `build_package_modules` (build-only);
/// * an in-process compile through the compiler API when the input is a
///   single file, the mode is not `mir`, and `external_target` maps the
///   target name to a compiler target. The mapped target decides what compiles, independently of
///   `recipe.emit`, which names the emitter only on the child-command routes;
/// * a `faber emit` child (or `faber mir` in `mir` mode) whose stdout is the
///   emitted code — the route for target names the compiler has no API
///   spelling for.
///
/// After emission, `mir` and `emit` modes stop and judge the emit pin
/// (`judge_unexecuted_pin` covers a pin at a phase this mode never reaches);
/// The regular `external`/`build` path stages source plus recipe `files` and `links`, then runs
/// the optional recipe build. A linked product skips staging and rebuilding; a module set delegates
/// to `build_package_modules`. `external` alone then runs the configured command with case args
/// and stdin and compares the result against goldens. A stale emit pin in `external` mode
/// continues through build and run: emission alone cannot establish an unexpected execution pass.
/// Emit-only modes and rejection pins still stop at emission.
///
/// Timing budgets: child emission and recipe builds use `setup_timeout`; a product/package build
/// uses the suite-step timeout because it also links; program execution uses `timeout`. In-process
/// compilation is measured but not deadline-bounded. Product-build time is recorded as emission;
/// only recipe-build durations accumulate into `build_total_ms`.
///
/// The caller must supply an applicable, loader-validated case and validated mode/recipe. Normal
/// failures return a schema-1 row, never a successful partial artifact. Clearing/creating the case
/// workspace or writing staged files can instead terminate the process through `fail_cant_create`.
#[allow(clippy::too_many_arguments)]
fn run_case(
    case: &Case,
    index: usize,
    target: &str,
    mode: &str,
    recipe: &SuiteTarget,
    faber: &Path,
    suite: &Path,
    workspace: &Path,
    started: Instant,
    build_total_ms: &mut f64,
) -> Value {
    if mode == "none" {
        return result(
            case,
            target,
            "fail",
            "setup",
            Some("applicable case has no target recipe".to_owned()),
            None,
            started,
        );
    }
    let case_dir = workspace.join(format!("case_{index:04}"));
    // WHY: a case dir left by an earlier run (or an earlier suite layout) can hold
    // a built artifact the current case never produced, so a failed step would
    // still find something to run. Every case starts from an empty workspace.
    if let Err(error) = fs::remove_dir_all(&case_dir)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        super::fail_cant_create(&format!("cannot clear case workspace: {error}"));
    }
    if let Err(error) = fs::create_dir_all(&case_dir) {
        super::fail_cant_create(&format!("cannot create case workspace: {error}"));
    }
    let defer_emit_pin = mode == "external"
        && matches!(case.target.outcome, Outcome::KnownFail)
        && case.target.phase.as_deref() == Some("emit")
        && !case.target.rejects;
    let extension = recipe.extension.as_deref().unwrap_or("txt");
    if !extension.chars().all(|ch| ch.is_ascii_alphanumeric()) {
        return result(
            case,
            target,
            "fail",
            "setup",
            Some("invalid source extension".to_owned()),
            None,
            started,
        );
    }
    let source = case_dir.join(format!("main.{extension}"));
    let mut artifact = case_dir.join("program");
    let emitting = Instant::now();
    if case.input.is_file() && !case.target.reject_tokens.is_empty() {
        // The service API and some target-specific emitters accept a test-only
        // source as an empty program, while the CLI check path owns its PKG001
        // refusal. Judge header oracles through that shared front-end path before
        // entering any external target route; a clean check still proceeds to the
        // selected backend, whose target-specific diagnostics remain observable.
        let check_args = vec![
            faber.display().to_string(),
            "check".to_owned(),
            case.input.display().to_string(),
        ];
        let checked = run_bounded(
            Command::new(faber)
                .arg("check")
                .arg(&case.input)
                .current_dir(&case.dir),
            Stdio::null(),
            case.setup_timeout(),
        );
        match checked {
            Ok(output) if !output.status.success() => {
                let check_diagnostics = format!(
                    "{}{}",
                    String::from_utf8_lossy(&output.stderr),
                    String::from_utf8_lossy(&output.stdout)
                );
                let (status, reason) = judge_api_emit_failure(case, &check_diagnostics);
                let mut row = result(
                    case,
                    target,
                    status,
                    "emit",
                    reason,
                    Some(&check_args),
                    started,
                );
                row["emit"] = json!({"input":case.input,"diagnostics_check":true});
                row["timing_ms"]["emit"] = json!(ms(emitting));
                return row;
            }
            Ok(_) => {}
            Err(error) => {
                let mut row = result(
                    case,
                    target,
                    "fail",
                    "emit",
                    Some(error.describe("header diagnostics check")),
                    Some(&check_args),
                    started,
                );
                row["emit"] = json!({"input":case.input,"diagnostics_check":true});
                row["timing_ms"]["emit"] = json!(ms(emitting));
                return row;
            }
        }
    }
    // Binary emit (the `clif` object): the API output carries bytes the text
    // channel cannot, so they travel here and replace the text on write.
    #[allow(unused_mut)]
    let mut object_bytes: Option<Vec<u8>> = None;
    let api_target = (!matches!(mode, "mir") && case.input.is_file())
        .then(|| external_target(target))
        .flatten();
    // A package-directory input has no single source file to emit: `faber build`
    // emits and links the package in one step and prints the artifact path, so the
    // file-shaped emit and the recipe build are both replaced by that command.
    let package_build =
        (case.input.is_dir() || recipe.product) && matches!(mode, "external" | "build");
    // What the package build produced decides which recipe steps still apply: a
    // linked artifact replaces them, an emitted source file or a module set goes
    // through the same recipe build (and run) as a single-file emit.
    let mut package_linked = false;
    let mut package_modules: Vec<PathBuf> = Vec::new();
    let (emitted_code, emit_ms, emit_command) = if package_build {
        let mut build_args = vec![
            faber.display().to_string(),
            "build".to_owned(),
            "-t".to_owned(),
            recipe.emit.as_deref().unwrap_or("").to_owned(),
            case.input.display().to_string(),
            "--out-dir".to_owned(),
            case_dir.display().to_string(),
        ];
        if recipe.release {
            build_args.push("--release".to_owned());
        }
        let built = run_bounded(
            Command::new(faber)
                .args(&build_args[1..])
                .current_dir(&case_dir),
            Stdio::null(),
            // A package build stands in for the recipe build step, so it gets the
            // suite step budget rather than the per-case run budget.
            SUITE_STEP_TIMEOUT,
        );
        let emit_ms = ms(emitting);
        let output = match built {
            Ok(output) => output,
            Err(error) => {
                let mut row = result(
                    case,
                    target,
                    "fail",
                    "build",
                    Some(error.describe("Faber")),
                    Some(&build_args),
                    started,
                );
                row["timing_ms"]["emit"] = json!(emit_ms);
                lower_library_detour(case, faber, &mut row, !defer_emit_pin);
                return row;
            }
        };
        // `faber build` performs emission and linking, so a failure belongs to the
        // phase the case pins when that pin is emission; otherwise it is a build.
        let judged_phase = if case.target.phase.as_deref() == Some("emit") {
            "emit"
        } else {
            "build"
        };
        let printed =
            printed_artifact(&output).map(|path| classify_package_product(path, extension));
        // The package build is the whole build phase only when it links the
        // artifact; an emitted source or module set still has the recipe build to
        // run, so a `build` pin is judged there, not here.
        let build_phase_done =
            judged_phase == "emit" || matches!(printed, Some(PackageProduct::Linked(_)) | None);
        if !output.status.success()
            || (build_phase_done
                && case.target.phase.as_deref() == Some(judged_phase)
                && !defer_emit_pin)
        {
            let (status, reason) = judge_phase(case, judged_phase, &output);
            let mut row = result(
                case,
                target,
                status,
                judged_phase,
                reason,
                Some(&build_args),
                started,
            );
            row["exit"] = json!(output.status.code());
            row["timing_ms"]["emit"] = json!(emit_ms);
            lower_library_detour(case, faber, &mut row, !defer_emit_pin);
            return row;
        }
        let mut package_code = String::new();
        let product = printed.and_then(|product| match product {
            PackageProduct::Source(path) => fs::read_to_string(&path).ok().map(|code| {
                package_code = code;
                PackageProduct::Source(path)
            }),
            PackageProduct::Missing => None,
            other => Some(other),
        });
        match product {
            Some(PackageProduct::Linked(path)) => {
                artifact = path;
                package_linked = true;
            }
            Some(PackageProduct::Modules(modules)) => package_modules = modules,
            Some(_) => {}
            None => {
                let mut row = result(
                    case,
                    target,
                    "fail",
                    "build",
                    Some("package build printed no usable artifact".to_owned()),
                    Some(&build_args),
                    started,
                );
                row["exit"] = json!(output.status.code());
                row["timing_ms"]["emit"] = json!(emit_ms);
                lower_library_detour(case, faber, &mut row, !defer_emit_pin);
                return row;
            }
        }
        (
            package_code,
            emit_ms,
            json!({"argv":build_args,"cwd":case_dir}),
        )
    } else if let Some(api_target) = api_target {
        // A `clif` file input that imports sibling modules compiles through
        // the package-MIR object emitter — the route `faber build -t clif`
        // gives it — because a lone-file object carries no linked sibling
        // code and the imported call would decline as CODEGEN001
        // `external definition call`.
        #[cfg(feature = "mir-clif")]
        let compilation = if api_target == radix::module::Target::MirClif
            && faber_cli::package::use_package_compiler(api_target, &case.input, false)
        {
            faber_cli::package::compile_clif_package_input(&case.input)
        } else {
            radix::services::compile_cli_path(&case.input, false, api_target)
        };
        #[cfg(not(feature = "mir-clif"))]
        let compilation = radix::services::compile_cli_path(&case.input, false, api_target);
        let emit_ms = ms(emitting);
        let diagnostics = emit_diagnostic_summaries(&compilation.diagnostics);
        let emitted_code = match compilation.output {
            Some(output) => {
                #[cfg(feature = "mir-clif")]
                if let radix::module::Output::ClifObject(object) = &output {
                    object_bytes = Some(object.bytes.clone());
                }
                radix::services::output_code(output)
            }
            None => {
                let (status, reason) = judge_api_emit_failure(case, &diagnostics);
                let mut row = result(case, target, status, "emit", reason, None, started);
                row["emit"] = json!({"api_target":api_target.as_str(),"input":case.input});
                row["timing_ms"]["emit"] = json!(emit_ms);
                lower_library_detour(case, faber, &mut row, !defer_emit_pin);
                return row;
            }
        };
        if case.target.phase.as_deref() == Some("emit") && !defer_emit_pin {
            let (status, reason) = judge_api_emit_success(case);
            let mut row = result(case, target, status, "emit", reason, None, started);
            row["emit"] = json!({"api_target":api_target.as_str(),"input":case.input});
            row["timing_ms"]["emit"] = json!(emit_ms);
            return row;
        }
        (
            emitted_code,
            emit_ms,
            json!({"api_target":api_target.as_str(),"input":case.input}),
        )
    } else {
        let emit_args = match mode {
            "mir" => vec![
                faber.display().to_string(),
                "mir".to_owned(),
                case.input.display().to_string(),
            ],
            _ => vec![
                faber.display().to_string(),
                "emit".to_owned(),
                "-t".to_owned(),
                recipe.emit.as_deref().unwrap_or("").to_owned(),
                case.input.display().to_string(),
            ],
        };
        let emitted = run_bounded(
            Command::new(faber)
                .args(&emit_args[1..])
                .current_dir(&case.dir),
            Stdio::null(),
            case.setup_timeout(),
        );
        let emit_ms = ms(emitting);
        let output = match emitted {
            Ok(output) => output,
            Err(error) => {
                let mut row = result(
                    case,
                    target,
                    "fail",
                    "emit",
                    Some(error.describe("Faber")),
                    Some(&emit_args),
                    started,
                );
                lower_library_detour(case, faber, &mut row, !defer_emit_pin);
                return row;
            }
        };
        if (case.target.phase.as_deref() == Some("emit") && mode != "roundtrip" && !defer_emit_pin)
            || !output.status.success()
        {
            let (status, reason) = judge_phase(case, "emit", &output);
            let mut row = result(
                case,
                target,
                status,
                "emit",
                reason,
                Some(&emit_args),
                started,
            );
            row["exit"] = json!(output.status.code());
            row["timing_ms"]["emit"] = json!(emit_ms);
            lower_library_detour(case, faber, &mut row, !defer_emit_pin);
            return row;
        }
        let code = String::from_utf8_lossy(&output.stdout).into_owned();
        (code, emit_ms, json!({"argv":emit_args,"cwd":case.dir}))
    };
    if !package_modules.is_empty() {
        return build_package_modules(
            case,
            target,
            mode,
            recipe,
            &PackageModules {
                suite,
                workspace,
                case_dir: &case_dir,
                modules: &package_modules,
            },
            emit_command,
            emit_ms,
            started,
            build_total_ms,
        );
    }
    if !matches!(mode, "external" | "build") {
        let (status, reason) = match judge_unexecuted_pin(case, "emit") {
            Some((status, reason)) => (status, Some(reason)),
            None => ("pass", None),
        };
        let mut row = result(case, target, status, "emit", reason, None, started);
        row["timing_ms"]["emit"] = json!(emit_ms);
        return row;
    }
    let emitted_code = if target == "go" && !emitted_code.contains("func main()") {
        // Go links no runnable artifact from a package without `main`, and
        // corpus sources are frequently library-shaped; give Go an empty one
        // so the recipe build still produces something to run.
        format!("{emitted_code}\nfunc main() {{}}\n")
    } else if target == "c" {
        c_check_only_library_entry(case, faber, &emitted_code)
    } else {
        emitted_code
    };
    let emitted_bytes = object_bytes.unwrap_or_else(|| emitted_code.clone().into_bytes());
    let paths = Paths {
        suite,
        workspace,
        runtime: recipe.runtime.as_deref(),
        case_dir: &case_dir,
        source: &source,
        artifact: &artifact,
    };
    if !package_linked && let Err(error) = prepare_files(recipe, &paths, &emitted_bytes) {
        return result(case, target, "fail", "setup", Some(error), None, started);
    }
    let mut row = result(case, target, "fail", "build", None, None, started);
    let mut stale_build_pin = false;
    row["emit_command"] = emit_command;
    row["timing_ms"]["emit"] = json!(emit_ms);
    if package_linked {
        // The package build above already emitted and linked the artifact.
    } else if !recipe.build.is_empty() {
        let building = Instant::now();
        let build = run_command(&recipe.build, &paths, &case_dir, None, case.setup_timeout());
        let build_ms = ms(building);
        *build_total_ms += build_ms;
        row["timing_ms"]["build"] = json!(build_ms);
        let (argv, output) = match build {
            Ok(item) => item,
            Err(reason) => {
                row["reason"] = json!(reason);
                lower_library_detour(case, faber, &mut row, !defer_emit_pin);
                return row;
            }
        };
        row["build_command"] = json!({"argv":argv,"cwd":case_dir});
        // A build pin whose build now succeeds is stale: judging it here
        // would read as an unexpected pass. Instead the run that follows
        // decides the row (judge_stale_build_pin), which reports both the
        // stale pin and the run's own outcome.
        stale_build_pin = mode != "build"
            && output.status.success()
            && matches!(case.target.outcome, Outcome::KnownFail)
            && case.target.phase.as_deref() == Some("build");
        if (case.target.phase.as_deref() == Some("build") && !stale_build_pin)
            || !output.status.success()
        {
            let (status, reason) = if defer_emit_pin {
                (
                    "fail",
                    Some(format!(
                        "emit pin is stale: emission now succeeds; build phase failed: {}{}",
                        String::from_utf8_lossy(&output.stderr),
                        String::from_utf8_lossy(&output.stdout)
                    )),
                )
            } else {
                judge_phase(case, "build", &output)
            };
            row["status"] = json!(status);
            row["reason"] = json!(reason);
            row["exit"] = json!(output.status.code());
            lower_library_detour(case, faber, &mut row, !defer_emit_pin);
            return row;
        }
    } else if case.target.phase.as_deref() == Some("build") {
        row["reason"] = json!("case expects build failure but target has no build step");
        return row;
    }
    if mode == "build" {
        let (status, reason) = match judge_unexecuted_pin(case, "build") {
            Some((status, reason)) => (status, json!(reason)),
            None => ("pass", Value::Null),
        };
        row["status"] = json!(status);
        row["phase"] = json!("build");
        row["reason"] = reason;
        return row;
    }
    row["phase"] = json!("run");
    let running = Instant::now();
    // A linked package artifact is a binary, not a source file the recipe's
    // `run` command understands, so it runs through `package_run` when the
    // recipe provides one.
    let mut run_recipe = if package_linked && !recipe.package_run.is_empty() {
        recipe.package_run.clone()
    } else {
        recipe.run.clone()
    };
    let file_output = match super::FileOutputs::prepare(case) {
        Ok(outputs) => outputs,
        Err(reason) => {
            row["reason"] = json!(reason);
            return row;
        }
    };
    run_recipe.extend(file_output.args(case));
    let run = run_command_with_error(
        &run_recipe,
        &paths,
        &case_dir,
        case.stdin.as_ref(),
        case.timeout,
    );
    row["timing_ms"]["run"] = json!(ms(running));
    let (argv, mut output) = match run {
        Ok(item) => item,
        Err(error) => {
            record_run_error(case, error, &mut row);
            return row;
        }
    };
    normalize_stdout_lines(&mut output, &recipe.stdout_lines);
    row["command"] = json!({"argv":argv,"cwd":case_dir});
    row["exit"] = json!(output.status.code());
    let comparing = Instant::now();
    let (status, reason) = if defer_emit_pin {
        judge_stale_emit_pin(case, &output)
    } else if stale_build_pin {
        judge_stale_build_pin(case, &output)
    } else {
        judge_phase(case, "run", &output)
    };
    let (status, reason) = file_output.judge(case, status, reason);
    row["status"] = json!(status);
    row["reason"] = json!(reason);
    lower_library_detour(case, faber, &mut row, !defer_emit_pin && !stale_build_pin);
    row["timing_ms"]["compare"] = json!(ms(comparing));
    row
}

fn record_run_error(case: &Case, error: RecipeCommandError, row: &mut Value) {
    if error.timed_out {
        let (status, reason) = super::judge_run_timeout(case, error.reason);
        row["status"] = json!(status);
        row["reason"] = json!(reason);
    } else {
        row["reason"] = json!(error.reason);
    }
}

/// Give a library-shaped C corpus case the same empty executable entry used by the Go and Rust
/// corpus lanes. The C emitter deliberately emits a trapping `main` for ordinary no-entry
/// programs; only check-only corpus cases whose runner route independently confirms the absence
/// of an entry are changed here, because their contract is to build and lower rather than execute
/// a source entry.
fn c_check_only_library_entry(case: &Case, faber: &Path, code: &str) -> String {
    if !is_check_only_library_candidate(case) {
        return code.to_owned();
    }
    let Some(adjusted) = replace_c_no_entry_main_with_empty(code) else {
        return code.to_owned();
    };
    let args = runner_run_args(case);
    let mut probe = Command::new(faber);
    probe.args(&args).current_dir(&case.dir);
    let Ok(output) = run_bounded(&mut probe, Stdio::null(), case.timeout) else {
        return code.to_owned();
    };
    if is_library_shaped(case, &output) {
        adjusted
    } else {
        code.to_owned()
    }
}

/// Replace only the C emitter's known no-entry trap statement, preserving any emitted setup and
/// declarations around it. This runs only after the runner has confirmed the input is library-shaped.
fn replace_c_no_entry_main_with_empty(code: &str) -> Option<String> {
    const TRAP: &str = "    faber_trap_class(\"no entry function in MIR program\", ";
    let start = code.find(TRAP)?;
    let statement_end = code[start..].find(");")? + start + 2;
    let mut adjusted = String::with_capacity(code.len());
    adjusted.push_str(&code[..start]);
    adjusted.push_str("    return 0;");
    adjusted.push_str(&code[statement_end..]);
    Some(adjusted)
}

/// Re-judge a native or external result as library-shaped when the target pin says that successful checks
/// suffice, but only after the runner independently refuses the source for lacking an entry.
/// Target emitters/build tools do not reliably preserve that MIR diagnostic; the runner's refusal
/// is compiler-originated and precedes program execution for entry-less inputs. For inputs with
/// an entry it may execute the runner route, but its output is never used as the corpus verdict.
/// The actual verdict always comes from `check --lower`. An explicit target-level `check_only`
/// pin also opts a successful external run into the detour; case-wide `check_only` keeps the
/// failure-only fallback so unrelated compile-only cases are not probed after every successful
/// execution.
pub(super) fn lower_library_detour(case: &Case, faber: &Path, row: &mut Value, allowed: bool) {
    let target_scoped_check_only = case
        .target
        .expect
        .as_ref()
        .is_some_and(|expect| expect.check_only == Some(true));
    let should_probe =
        row["status"] == "fail" || (target_scoped_check_only && row["status"] == "pass");
    if !allowed || !should_probe || !is_check_only_library_candidate(case) {
        return;
    }
    let probe_args = runner_run_args(case);
    let mut probe = Command::new(faber);
    probe.args(&probe_args).current_dir(&case.dir);
    let Ok(probe_output) = run_bounded(&mut probe, Stdio::null(), case.timeout) else {
        return;
    };
    if !is_library_shaped(case, &probe_output) {
        return;
    }

    let lower_args = runner_lower_args(case);
    let mut lower = Command::new(faber);
    lower.args(&lower_args).current_dir(&case.dir);
    let mut lower_argv = vec![faber.display().to_string()];
    lower_argv.extend(lower_args.iter().cloned());
    row["phase"] = json!("lower");
    row["lower_command"] = json!({"argv": lower_argv, "cwd": case.dir});
    match run_bounded(&mut lower, Stdio::null(), case.timeout) {
        Ok(lowered) => {
            row["lower_exit"] = json!(lowered.status.code());
            let (status, reason) = judge_lower_pass(&lowered);
            row["status"] = json!(status);
            row["reason"] = json!(reason);
        }
        Err(error) => {
            row["lower_exit"] = Value::Null;
            row["status"] = json!("fail");
            row["reason"] = json!(error.describe("lower"));
        }
    }
}

/// Find the last nonblank stdout line naming an existing path, or `None` if none exists.
///
/// The caller checks command success separately and classifies the path as source, modules, or a
/// linked product. Existence is checked in this process, not relative to the build child's cwd;
/// the product command is expected to print a path usable here. No executable-bit check is made.
fn printed_artifact(output: &Output) -> Option<PathBuf> {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .rev()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(PathBuf::from)
        .find(|path| path.exists())
}

/// What a package build left behind, judged against the recipe's source extension.
#[derive(Debug, PartialEq)]
enum PackageProduct {
    /// A linked artifact (native binary): it replaces the recipe build and is run.
    Linked(PathBuf),
    /// One emitted source file in the recipe's language: build and run it as a
    /// single-file emit.
    Source(PathBuf),
    /// A directory of emitted modules in the recipe's language, one build each.
    Modules(Vec<PathBuf>),
    /// A directory with no readable matching module set; individual unreadable entries are skipped.
    Missing,
}

/// Classify an existing printed product path using the recipe's source extension.
///
/// The caller obtains `path` from `printed_artifact`, which checks existence. A directory supplies
/// only immediate files with the exact extension, sorted by path; traversal is not recursive.
/// An unreadable/empty directory becomes `Missing`. A matching nondirectory path is source; every
/// other nondirectory path is treated as linked, without proving that it can execute.
fn classify_package_product(path: PathBuf, extension: &str) -> PackageProduct {
    let has_extension = |path: &Path| path.extension().is_some_and(|ext| ext == extension);
    if path.is_dir() {
        let mut modules = fs::read_dir(&path)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .filter(|path| path.is_file() && has_extension(path))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        modules.sort();
        return if modules.is_empty() {
            PackageProduct::Missing
        } else {
            PackageProduct::Modules(modules)
        };
    }
    if has_extension(&path) {
        PackageProduct::Source(path)
    } else {
        PackageProduct::Linked(path)
    }
}

/// One package's emitted module set: the module paths plus the directories
/// the recipe build needs, gathered while the parent case still owns the row.
struct PackageModules<'a> {
    /// Suite root, for `{suite}` expansion.
    suite: &'a Path,
    /// The target workspace, for `{workspace}` expansion.
    workspace: &'a Path,
    /// The case's own directory; every module builds here.
    case_dir: &'a Path,
    /// The emitted module files, sorted by path by the classifier so the
    /// build order is stable.
    modules: &'a [PathBuf],
}

/// Build a classified package module set sequentially, returning one case row.
///
/// Only `build` mode is accepted: these modules do not identify a single runnable program. Each
/// attempted module binds `{source}` to its emitted path and `{artifact}` to `program-<stem>` in
/// the shared case directory. The recipe command gets a fresh setup timeout per module. Builds
/// stop at the first tool/launch failure or explicit build-phase pin; a pin is therefore judged
/// from that module's result, not from every module collectively. Otherwise every module builds.
/// Attempted commands are recorded in order; recipe-build time is added to `build_total_ms`.
/// This path does not call `prepare_files` for additional recipe files or links.
#[allow(clippy::too_many_arguments)]
fn build_package_modules(
    case: &Case,
    target: &str,
    mode: &str,
    recipe: &SuiteTarget,
    set: &PackageModules<'_>,
    emit_command: Value,
    emit_ms: f64,
    started: Instant,
    build_total_ms: &mut f64,
) -> Value {
    let mut row = result(case, target, "fail", "build", None, None, started);
    row["emit_command"] = emit_command;
    row["timing_ms"]["emit"] = json!(emit_ms);
    if mode != "build" {
        row["reason"] = json!(
            "package build produced a directory of modules, which an executing recipe cannot run"
        );
        return row;
    }
    let mut commands = Vec::new();
    for module in set.modules {
        let artifact = set.case_dir.join(format!(
            "program-{}",
            module
                .file_stem()
                .map_or_else(|| "module".into(), |stem| stem.to_string_lossy())
        ));
        let paths = Paths {
            suite: set.suite,
            workspace: set.workspace,
            runtime: recipe.runtime.as_deref(),
            case_dir: set.case_dir,
            source: module,
            artifact: &artifact,
        };
        let building = Instant::now();
        // Distinct source stems receive distinct artifacts, avoiding accidental reuse of one
        // module's output for another. Preserve the classifier's stable module order.
        let build = run_command(
            &recipe.build,
            &paths,
            set.case_dir,
            None,
            case.setup_timeout(),
        );
        *build_total_ms += ms(building);
        let (argv, output) = match build {
            Ok(item) => item,
            Err(reason) => {
                row["reason"] = json!(reason);
                return row;
            }
        };
        commands.push(json!({"argv":argv,"cwd":set.case_dir}));
        if case.target.phase.as_deref() == Some("build") || !output.status.success() {
            let (status, reason) = judge_phase(case, "build", &output);
            row["status"] = json!(status);
            row["reason"] = json!(reason);
            row["exit"] = json!(output.status.code());
            row["build_command"] = json!(commands);
            return row;
        }
    }
    row["build_command"] = json!(commands);
    let (status, reason) = match judge_unexecuted_pin(case, "build") {
        Some((status, reason)) => (status, json!(reason)),
        None => ("pass", Value::Null),
    };
    row["status"] = json!(status);
    row["reason"] = reason;
    row
}

/// Map a corpus target name to the compiler target the in-process emit route
/// compiles for. Unmapped names — a recipe target the compiler has no API
/// spelling for — return `None`, and those cases take the `faber emit`
/// child route, which accepts any `-t` value the CLI supports. This mapping is routing only:
/// a returned enum value does not establish compiled-in backend availability or target support.
fn external_target(target: &str) -> Option<radix::module::Target> {
    use radix::module::Target;

    Some(match target {
        "go" => Target::HirGo,
        "ts" => Target::HirTypeScript,
        "swift" => Target::HirSwift,
        "wasm" => Target::MirWasm,
        "llvm" => Target::MirLlvm,
        "clif" => Target::MirClif,
        "c" => Target::HirC,
        "sexp" => Target::MirSexp,
        _ => return None,
    })
}

/// Judge an in-process emit that produced no output. A case pinned later
/// than `emit` fails outright (the failure arrived too early); a known-fail
/// pinned at `emit` holds when the pinned fragment appears in the diagnostic
/// summaries, which carry `code:issue` identity rather than bare prose;
/// anything else fails with the diagnostics inline. Returned statuses use `expected-fail` even
/// for tested rejections; `execute` applies the `rejected` label when collecting rows. A pass pin
/// always fails here, including a pass pin that expected an emit rejection; this API judge does
/// not compare a process exit code or emit stdout golden.
fn judge_api_emit_failure(case: &Case, diagnostics: &str) -> (&'static str, Option<String>) {
    if !case.target.reject_tokens.is_empty() {
        // A header `diagnostics` oracle judges the refusal by its tokens alone,
        // before the pin's own phase is consulted.
        let missing: Vec<&str> = case
            .target
            .reject_tokens
            .iter()
            .map(String::as_str)
            .filter(|token| !diagnostics.contains(*token))
            .collect();
        return if missing.is_empty() {
            (case.relabel_expected_fail("expected-fail"), None)
        } else {
            (
                "fail",
                Some(format!(
                    "reject diagnostic token(s) missing: {}",
                    missing.join(", ")
                )),
            )
        };
    }
    if case
        .target
        .phase
        .as_deref()
        .is_some_and(|phase| phase != "emit")
    {
        return (
            "fail",
            Some(format!(
                "emit failed before expected {} phase: {diagnostics}",
                case.target.phase.as_deref().unwrap_or("run")
            )),
        );
    }
    if matches!(case.target.outcome, Outcome::KnownFail) {
        let fragment = match case.known_fragment() {
            Ok(fragment) => fragment,
            Err(reason) => return ("fail", Some(reason)),
        };
        return if diagnostics.contains(fragment) {
            ("expected-fail", None)
        } else {
            (
                "fail",
                Some(format!("known failure diagnostic changed: {diagnostics}")),
            )
        };
    }
    (
        "fail",
        Some(format!("compiler produced no target output: {diagnostics}")),
    )
}

/// Judge an in-process emit that produced output: a pass unless an emit known-failure went stale.
///
/// The caller uses this only for an emit-phase pin. Other pass-pin exit, diagnostic, and output
/// assertions are not checked here; the API result supplies presence of output, not a child exit.
fn judge_api_emit_success(case: &Case) -> (&'static str, Option<String>) {
    if case.target.phase.as_deref() == Some("emit")
        && matches!(case.target.outcome, Outcome::KnownFail)
    {
        return (
            "fail",
            Some("unexpected pass; update target expectation".to_owned()),
        );
    }
    ("pass", None)
}

/// Judge one executed phase — `emit`, `build` or `run` — against the case's
/// pin, from the child or tool output of that phase.
///
/// Any explicit phase pin must equal `phase`; a mismatch fails before examining output or oracles.
/// The reason labels it as failure before the expected phase. For a known failure, the shared
/// run-kind oracles are consulted first (including sanitizer checks); otherwise a successful step
/// is unexpected and a failed step must carry the pinned diagnostic fragment in stderr plus stdout.
///
/// Passing cases at `emit` must match the expected exit (or succeed), still
/// print any pinned `diagnostic_contains`, and — only when the expected exit
/// is nonzero, since a successful emit prints the program rather than
/// diagnostics — match an emit stdout golden byte for byte. At `build`, a
/// failed build fails with the tool's output. `run` defers to
/// `judge_run_output`. Returned expected failures are relabeled for rejection pins by `execute`;
/// these judges do not update counters or print rows.
fn judge_phase(case: &Case, phase: &str, output: &Output) -> (&'static str, Option<String>) {
    if let Some(judged) = super::judge_reject_tokens(case, output) {
        // A header `diagnostics` oracle judges any refusal that carries its tokens,
        // whichever phase produced it, before the pin's own phase is consulted.
        return judged;
    }
    if case
        .target
        .phase
        .as_deref()
        .is_some_and(|expected| expected != phase)
    {
        return (
            "fail",
            Some(format!(
                "{phase} failed before expected {} phase",
                case.target.phase.as_deref().unwrap_or("run")
            )),
        );
    }
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    if matches!(case.target.outcome, Outcome::KnownFail) {
        if let Some(judged) = super::judge_known_run_kind(case, output) {
            return judged;
        }
        if output.status.success() {
            return (
                "fail",
                Some("unexpected pass; update target expectation".to_owned()),
            );
        }
        let fragment = match case.known_fragment() {
            Ok(fragment) => fragment,
            Err(reason) => return ("fail", Some(reason)),
        };
        return if diagnostics.contains(fragment) {
            ("expected-fail", None)
        } else {
            (
                "fail",
                Some(format!("known failure diagnostic changed: {diagnostics}")),
            )
        };
    }
    let expected = case.expect.as_ref();
    if phase == "emit" {
        if let Some(expected) = expected {
            if !super::exit_matches(expected, &output.status) {
                return (
                    "fail",
                    Some(format!(
                        "emit exit mismatch: {}: {diagnostics}",
                        super::render_exit_mismatch(expected, &output.status)
                    )),
                );
            }
        } else if !output.status.success() {
            return ("fail", Some(format!("emit failed: {diagnostics}")));
        }
        if let Some(fragment) = case.target.diagnostic_contains.as_deref()
            && !diagnostics.contains(fragment)
        {
            return ("fail", Some("expected emit diagnostic changed".to_owned()));
        }
        if let Some(fixture) = expected
            .filter(|item| item.exit != 0)
            .and_then(|item| item.stdout.as_ref())
            && fixture.read().bytes() != output.stdout
        {
            return ("fail", Some("emit stdout mismatch".to_owned()));
        }
        return ("pass", None);
    }
    if phase == "build" {
        return if output.status.success() {
            (
                "fail",
                Some("unexpected pass; update target expectation".to_owned()),
            )
        } else {
            ("fail", Some(format!("build failed: {diagnostics}")))
        };
    }
    judge_run_output(case, output)
}

/// Compare a program run against the case's expected exit, goldens and
/// fragments, whatever phase the case pins.
///
/// The exit must match the expectation (`exit`, or any nonzero when
/// `exit_nonzero`). A stdout golden compares after newline normalization
/// (CRLF folded, trailing newlines trimmed) so goldens stay portable across
/// platforms; a stderr golden compares byte for byte, since stderr is not
/// line-normalized output. A golden that came from a `text` section follows the section
/// whitespace rule on both streams instead. For a nonzero expected exit, stderr wording is
/// target-specific: the `text stderr` section documents the runner's wording, while
/// `stderr_contains` pins the target's trap diagnostic. The `stdout_contains`/`stderr_contains`
/// fragments compare lossily decoded text. A missing expectation is a case failure,
/// never a panic.
fn judge_run_output(case: &Case, output: &Output) -> (&'static str, Option<String>) {
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let expected = match case.expected() {
        Ok(expected) => expected,
        Err(reason) => return ("fail", Some(reason)),
    };
    if !super::exit_matches(expected, &output.status) {
        return (
            "fail",
            Some(format!(
                "exit mismatch: {}: {diagnostics}",
                super::render_exit_mismatch(expected, &output.status)
            )),
        );
    }
    for (name, fixture, actual) in [
        ("stdout", expected.stdout.as_ref(), output.stdout.as_slice()),
        ("stderr", expected.stderr.as_ref(), output.stderr.as_slice()),
    ] {
        // Trap wording belongs to the selected target. As on the runner lane, a nonzero expected
        // exit uses stderr_contains for the target's diagnostic and keeps the source's stderr
        // section as the reference wording, rather than demanding byte-for-byte equality.
        if name == "stderr" && expected.exit != 0 {
            continue;
        }
        if let Some(fixture) = fixture {
            let golden = fixture.read();
            let mismatch = if name == "stdout" {
                golden.stdout_mismatch(actual)
            } else {
                golden.stderr_mismatch(actual)
            };
            if let Some(reason) = mismatch {
                return ("fail", Some(reason));
            }
        }
    }
    if expected
        .stdout_contains
        .as_ref()
        .is_some_and(|fragment| !String::from_utf8_lossy(&output.stdout).contains(fragment))
    {
        return ("fail", Some("stdout diagnostic mismatch".to_owned()));
    }
    if expected
        .stderr_contains
        .as_ref()
        .is_some_and(|fragment| !String::from_utf8_lossy(&output.stderr).contains(fragment))
    {
        return ("fail", Some("stderr diagnostic mismatch".to_owned()));
    }
    ("pass", None)
}

/// A known-fail pinned at a phase the target mode never executes cannot be judged
/// there: the executed phases all succeeded, so retain an expected-failure status with a reason
/// naming the unchecked phase, instead of claiming success or reproduction of that failure.
/// Returns `None` for pass pins, absent phases, and pins at or before `executed`. Callers supply
/// the ordered vocabulary `emit`, `build`, `run`; this helper does not validate phase spellings.
fn judge_unexecuted_pin(case: &Case, executed: &str) -> Option<(&'static str, String)> {
    let pinned = case.target.phase.as_deref()?;
    let rank = |phase: &str| ["emit", "build", "run"].iter().position(|p| *p == phase);
    if matches!(case.target.outcome, Outcome::KnownFail) && rank(pinned) > rank(executed) {
        return Some((
            "expected-fail",
            format!(
                "known failure pinned at {pinned} phase; this mode executes through {executed} only"
            ),
        ));
    }
    None
}

/// A successful emit is only a stale pin, not proof that the program works. Report an
/// unexpected pass only after execution matches the full oracle; a missing oracle or a failing
/// run keeps the row failed without inviting an automatic unpin.
fn judge_stale_emit_pin(case: &Case, run: &Output) -> (&'static str, Option<String>) {
    match judge_run_output(case, run) {
        ("pass", _) => (
            "fail",
            Some("unexpected pass; update target expectation".to_owned()),
        ),
        (_, reason) => (
            "fail",
            Some(format!(
                "emit pin is stale: emission now succeeds; run phase failed: {}",
                reason.unwrap_or_default()
            )),
        ),
    }
}

/// A known-fail pinned at `build` whose build now succeeds: the pin is stale. Judge
/// the run that follows to explain the divergence. Both a matching run and a failing run return
/// `fail`: a stale build pin is never accepted as an expected run failure. If no output oracle is
/// available, the run is checked for successful exit only.
fn judge_stale_build_pin(case: &Case, run: &Output) -> (&'static str, Option<String>) {
    let judged = if case.expect.is_some() {
        judge_run_output(case, run)
    } else if run.status.success() {
        ("pass", None)
    } else {
        (
            "fail",
            Some(format!(
                "exit {}: {}{}",
                run.status,
                String::from_utf8_lossy(&run.stderr),
                String::from_utf8_lossy(&run.stdout)
            )),
        )
    };
    match judged {
        ("pass", _) => (
            "fail",
            Some("unexpected pass; update target expectation".to_owned()),
        ),
        (_, reason) => (
            "fail",
            Some(format!(
                "build pin is stale: build now succeeds; run phase failed: {}; re-pin at phase run",
                reason.unwrap_or_default()
            )),
        ),
    }
}

#[cfg(test)]
#[path = "external_test.rs"]
mod test;

/// One case row for the lane's JSON-lines stream. `argv`, when given, is the
/// command the row's phase ran, recorded with the case's own directory as
/// its working directory (callers overwrite `cwd` where the command really
/// ran elsewhere, such as a failed prepare in the workspace). `reason: None` and `argv: None`
/// become JSON null; absent argv means no command metadata is available, not successful execution.
/// Initializes total time only; callers add stage timings and exit status when available.
fn result(
    case: &Case,
    target: &str,
    status: &str,
    phase: &str,
    reason: Option<String>,
    argv: Option<&Vec<String>>,
    started: Instant,
) -> Value {
    json!({"schema":1,"type":"case","case":case.id,"target":target,
        "status":status,"phase":phase,"reason":reason,
        "command":argv.map(|argv| json!({"argv":argv,"cwd":case.dir})),
        "timing_ms":{"total":ms(started)}})
}

/// Stage one case's directory before the recipe commands run: write the
/// emitted bytes as the source file, then every recipe `files` entry and
/// every `links` entry under the case directory, path templates expanded.
///
/// Recipe destination paths must pass the parent's lexical `relative_path` check; emitted bytes
/// can be text or an object file. This is staging for trusted recipes, not symlink-safe sandboxing.
/// Writing uses `write_if_changed`, so repeated staging preserves unchanged file contents. The
/// normal case runner clears the workspace first; idempotence matters when this helper is reused.
/// A missing link destination or an occupied nonsymlink path returns an error. An existing symlink
/// is kept if its stored destination matches and replaced otherwise. Unix uses a generic symlink;
/// Windows uses a directory symlink.
///
/// # Errors
///
/// Returns path-validation, destination, metadata, and link errors as strings. Directory creation,
/// file writing, and several Unix link mutations instead terminate through `fail_cant_create`;
/// callers must not assume every I/O failure is recoverable through this result.
fn prepare_files(recipe: &SuiteTarget, paths: &Paths<'_>, bytes: &[u8]) -> Result<(), String> {
    write_if_changed(paths.source, bytes)?;
    for (relative, template) in &recipe.files {
        let path = super::relative_path(paths.case_dir, relative)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| -> String {
                super::fail_cant_create(&format!("cannot create {}: {error}", parent.display()))
            })?;
        }
        write_if_changed(&path, expand(template, paths).as_bytes())?;
    }
    for (relative, template) in &recipe.links {
        let path = super::relative_path(paths.case_dir, relative)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| -> String {
                super::fail_cant_create(&format!("cannot create {}: {error}", parent.display()))
            })?;
        }
        let destination = PathBuf::from(expand(template, paths));
        if !destination.exists() {
            return Err(format!(
                "runtime link target is missing: {}",
                destination.display()
            ));
        }
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                let old = fs::read_link(&path).map_err(|error| error.to_string())?;
                if old == destination {
                    continue;
                }
                fs::remove_file(&path).map_err(|error| -> String {
                    super::fail_cant_create(&format!("cannot replace {}: {error}", path.display()))
                })?;
            }
            Ok(_) => {
                return Err(format!(
                    "runtime link path is not a symlink: {}",
                    path.display()
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.to_string()),
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(&destination, &path).map_err(|error| -> String {
            super::fail_cant_create(&format!("cannot link {}: {error}", path.display()))
        })?;
        #[cfg(windows)]
        std::os::windows::fs::symlink_dir(&destination, &path)
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

/// Write a staged case file unless it already holds `bytes`. A file that
/// cannot be written is an infrastructure failure of the corpus run, not a
/// case outcome: it exits `exit_status::CANT_CREATE`. Read failure is treated as a reason to try
/// writing; a successful write still returns `Ok(())`. The result type supports the staging
/// caller's `?` chain, but write errors terminate rather than returning `Err`.
fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<(), String> {
    match fs::read(path) {
        Ok(old) if old == bytes => Ok(()),
        _ => fs::write(path, bytes).map_err(|error| -> String {
            super::fail_cant_create(&format!("cannot write {}: {error}", path.display()))
        }),
    }
}

/// Apply the recipe's `stdout_lines` substitutions to a run's stdout before
/// comparison: each line — final line without a newline included — is
/// replaced by its mapped text when the table names it, line endings are
/// preserved, unmapped lines pass through, and stdout that is not valid
/// UTF-8 is left untouched for the downstream judges. Keys match the bytes before `\n`, so a CRLF
/// line includes `\r` in its lookup key; this function performs no newline normalization itself.
/// The table maps whole lines whose content cannot be pinned (it varies between runs or hosts)
/// onto stable text. Replacements apply once, not recursively.
fn normalize_stdout_lines(
    output: &mut Output,
    replacements: &std::collections::BTreeMap<String, String>,
) {
    if replacements.is_empty() {
        return;
    }
    let Ok(stdout) = std::str::from_utf8(&output.stdout) else {
        return;
    };
    let mut result = String::with_capacity(stdout.len());
    for segment in stdout.split_inclusive('\n') {
        let (line, ending) = segment
            .strip_suffix('\n')
            .map_or((segment, ""), |line| (line, "\n"));
        result.push_str(replacements.get(line).map_or(line, String::as_str));
        result.push_str(ending);
    }
    output.stdout = result.into_bytes();
}

/// Expand the recipe's path templates — `{suite}`, `{workspace}`, `{runtime}`,
/// `{case_dir}`, `{source}`, `{artifact}` — against one binding. `{runtime}`
/// expands to the empty string when the recipe declares no runtime; any
/// other `{...}` sequence is left as written. Substitution is sequential in the listed order:
/// inserted path text is not escaped against later substitutions or interpreted as shell syntax.
fn expand(template: &str, paths: &Paths<'_>) -> String {
    let runtime = paths
        .runtime
        .map(|path| path.display().to_string())
        .unwrap_or_default();
    template
        .replace("{suite}", &paths.suite.display().to_string())
        .replace("{workspace}", &paths.workspace.display().to_string())
        .replace("{runtime}", &runtime)
        .replace("{case_dir}", &paths.case_dir.display().to_string())
        .replace("{source}", &paths.source.display().to_string())
        .replace("{artifact}", &paths.artifact.display().to_string())
}

/// Expand and run one recipe command in `cwd`, optionally feeding a stdin
/// fixture, under `limit` via `run_bounded` (process-group termination on Unix timeouts).
///
/// Expansion produces argv directly: there is no implicit shell, quoting parser, environment
/// substitution, or general globbing. A recipe must name a shell explicitly to use shell syntax.
/// After path expansion, the final `/*<suffix>` in an argument expands to sorted immediate files
/// whose names end with `<suffix>`. An argument can yield several argv entries; none are joined.
/// Directory scans and stdin opening happen in the harness, while only the child uses `cwd`.
/// `stdin: None` attaches a null stream rather than inheriting the harness's stdin.
///
/// Returns expanded argv with captured output even for a nonzero exit; the caller judges status.
///
/// # Errors
///
/// Returns strings for empty commands, unreadable glob directories, globs without matches,
/// unreadable stdin fixtures, launch/poll errors, or timeout. Individual directory-entry errors
/// during glob expansion are skipped. This helper does not write staged files.
fn run_command(
    argv: &[String],
    paths: &Paths<'_>,
    cwd: &Path,
    stdin: Option<&Fixture>,
    limit: Duration,
) -> Result<(Vec<String>, Output), String> {
    run_command_with_error(argv, paths, cwd, stdin, limit).map_err(|error| error.reason)
}

#[derive(Debug)]
struct RecipeCommandError {
    reason: String,
    timed_out: bool,
}

fn run_command_with_error(
    argv: &[String],
    paths: &Paths<'_>,
    cwd: &Path,
    stdin: Option<&Fixture>,
    limit: Duration,
) -> Result<(Vec<String>, Output), RecipeCommandError> {
    let other = |reason: String| RecipeCommandError {
        reason,
        timed_out: false,
    };
    let mut expanded = Vec::new();
    for arg in argv {
        let value = expand(arg, paths);
        if let Some((parent, suffix)) = value.rsplit_once("/*") {
            let mut matches = fs::read_dir(parent)
                .map_err(|error| other(format!("cannot expand {value}: {error}")))?
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| {
                    path.is_file()
                        && path
                            .file_name()
                            .is_some_and(|name| name.to_string_lossy().ends_with(suffix))
                })
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>();
            matches.sort();
            if matches.is_empty() {
                return Err(other(format!("no files match {value}")));
            }
            expanded.extend(matches);
        } else {
            expanded.push(value);
        }
    }
    let Some(program) = expanded.first() else {
        return Err(other("empty target command".to_owned()));
    };
    let input = stdin_stream(stdin)
        .map_err(|error| other(format!("cannot read stdin fixture: {error}")))?;
    let output = run_bounded(
        Command::new(program).args(&expanded[1..]).current_dir(cwd),
        input,
        limit,
    )
    .map_err(|error| RecipeCommandError {
        reason: error.describe(program),
        timed_out: error.is_timeout(),
    })?;
    Ok((expanded, output))
}
